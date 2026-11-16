"""PQBLT: fixed 768d replacement query input, three queries and learned fusion.

The sixteen byte stages have independent weights. Previous-block latents enter
only K/V; the three queries are feature slots, not temporal byte positions.
"""

import torch
from torch import nn
from torch.nn import functional as F
from nanochat.gpt import Linear
from .config import BASE_VOCAB, EOB, LM_VOCAB, MAX_BLOCK_BYTES
from .host import host_tensor
from .initialization import initialize_p3_decoder
from .layers import initialize_linear, rms, unit_prediction

BYTE_WIDTH, LATENT_WIDTH, READOUT_WIDTH = 48, 768, 256


def depth_layout(lengths_host, device):
    order_host = sorted(range(len(lengths_host)), key=lengths_host.__getitem__, reverse=True)
    order = host_tensor(order_host, device=device, dtype=torch.long)
    counts = [0] * (MAX_BLOCK_BYTES + 1)
    for length in lengths_host:
        counts[length] += 1
    for length in range(MAX_BLOCK_BYTES - 1, 0, -1):
        counts[length] += counts[length + 1]
    return order, counts


class StateRead(nn.Module):
    heads, head_width, slot_count, slot_width = 2, 64, 3, 256

    def __init__(self):
        super().__init__()
        self.query_heads = 2 * self.heads
        kv_width = self.heads * self.head_width
        self.query = Linear(READOUT_WIDTH, self.query_heads * self.head_width, bias=False)
        self.key_value = Linear(READOUT_WIDTH, 2 * kv_width, bias=False)
        self.mix = Linear(READOUT_WIDTH, self.heads, bias=False)
        self.output = Linear(kv_width, READOUT_WIDTH, bias=False)
        for layer in (self.query, self.key_value, self.mix, self.output):
            if layer is not None:
                initialize_linear(layer)

    def forward(self, features, state, previous_latent):
        slots = torch.cat((previous_latent.unflatten(-1, (3, 256)),
                           state.unflatten(-1, (3, 256))), dim=1)
        key, value = self.key_value(slots).reshape(
            slots.size(0), 6, 2, self.heads, self.head_width
        ).unbind(2)
        query = self.query(features).unflatten(-1, (self.query_heads, self.head_width))
        read = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            enable_gqa=True,
        ).transpose(1, 2)
        weight = self.mix(features).sigmoid().unsqueeze(-1)
        read = read[:, :, 0::2] - weight * read[:, :, 1::2]
        return self.output(read.flatten(-2))


class DepthStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.differential = StateRead()
        self.post_read_up = Linear(256, 512, bias=False)
        self.post_read_down = Linear(256, 256, bias=False)
        self.q3_up = Linear(768, 1536, bias=False)
        self.q3_down = Linear(768, 768, bias=False)
        self.q3_merge = Linear(768, 256, bias=False)

    def forward(self, state, previous_latent, current_memory):
        gate, value = self.q3_up(rms(state)).chunk(2, dim=-1)
        features = rms(state + self.q3_down(F.silu(gate) * value))
        features = features.unflatten(-1, (3, READOUT_WIDTH))
        features = features + self.differential(features, current_memory, previous_latent)
        features = self.q3_merge(features.flatten(1))
        gate, value = self.post_read_up(rms(features)).chunk(2, dim=-1)
        return rms(features + self.post_read_down(F.silu(gate) * value))


class DepthByteDecoder(nn.Module):
    width = LATENT_WIDTH
    hidden_widths = readout_widths = (256,) * 16
    diff_stages = attention_stages = decode_stages = 16
    latent_memory_slots = 3
    cross_key_value_projection = [256, 256]

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(DepthStage() for _ in range(16))
        initialize_p3_decoder(self.stages)
        symbols = torch.arange(LM_VOCAB)
        self.register_buffer("forbidden", torch.stack(
            (symbols == EOB, (symbols >= 256) & (symbols < BASE_VOCAB))
        ), persistent=False)
        self.train_stage = torch.compile(DepthStage.forward, dynamic=True)

    def stage_features(self, stage, state, previous_latent, current_memory):
        if self.training:
            return self.train_stage(stage, state, previous_latent, current_memory)
        return stage(state, previous_latent, current_memory)

    def scores(self, features, lm_logits, position):
        return lm_logits(features).masked_fill(self.forbidden[int(position > 0)], -torch.inf)

    def forward(self, latent, previous, targets, lengths, lengths_host,
                embed, lm_logits, embed_history, history_size, previous_latent=None):
        # Keep the shared packet-cost adapter interface. P3 never uses previous
        # byte features to construct Q; its only history source is latent K/V.
        order, counts = depth_layout(lengths_host, lengths.device)
        offsets = lengths.cumsum(0) - lengths
        previous_latent = unit_prediction(previous_latent.index_select(0, order))
        pending = unit_prediction(latent.index_select(0, order))
        current_memory = rms(pending)
        targets = targets.index_select(0, order)
        ordered_offsets = offsets.index_select(0, order)
        prefix = pending[:, :0]
        logits, destinations = [], []
        for position, stage in enumerate(self.stages):
            active = counts[position + 1]
            if not active:
                break
            state = torch.cat((prefix, pending), dim=-1)
            features = self.stage_features(stage, state, previous_latent[:active], current_memory[:active])
            logits.append(self.scores(features, lm_logits, position))
            destinations.append(ordered_offsets[:active] + position)
            if position + 1 < MAX_BLOCK_BYTES:
                survivors = counts[position + 2]
                if survivors:
                    prefix = torch.cat((prefix[:survivors], embed(targets[:survivors, position])), dim=-1)
                    pending = pending[:survivors, BYTE_WIDTH:]
        if self.training and not hasattr(self, "first_active_rows"):
            self.first_active_rows = counts[1:]
        flat = torch.cat(logits)
        ordered = torch.empty_like(flat).index_copy_(0, torch.cat(destinations), flat)
        return ordered, offsets, None, 0

    @torch.no_grad()
    def sample_block(self, latent, embed, lm_logits, temperature, previous_latent):
        previous_latent = unit_prediction(previous_latent)
        pending = unit_prediction(latent)
        current_memory = rms(pending)
        prefix = pending[:, :0]
        symbols = []
        for position, stage in enumerate(self.stages):
            features = self.stage_features(stage, torch.cat((prefix, pending), -1),
                                           previous_latent, current_memory)
            logits = self.scores(features, lm_logits, position)[0]
            selected = (logits.argmax().reshape(1) if temperature == 0 else
                        torch.multinomial((logits / temperature).softmax(-1), 1))
            token = int(selected)
            if token == EOB:
                return symbols, "eob"
            if token >= 256:
                return [token], "native"
            symbols.append(token)
            if position + 1 < self.decode_stages:
                prefix = torch.cat((prefix, embed(selected)), dim=-1)
                pending = pending[:, BYTE_WIDTH:]
        return symbols, "cap16"
