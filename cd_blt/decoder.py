"""Sixteen independent shrinking-latent byte prediction stages."""

import torch

from torch import nn

from torch.nn import functional as F

from nanochat.gpt import Linear

from .config import BASE_VOCAB, EOB, LM_VOCAB, MAX_BLOCK_BYTES

from .host import host_tensor

from .layers import initialize_linear, rms, unit_prediction

BYTE_WIDTH = 48

LATENT_WIDTH = 768

READOUT_WIDTH = 256


def depth_layout(lengths_host, device):
    order_host = sorted(
        range(len(lengths_host)), key=lengths_host.__getitem__, reverse=True
    )
    order = host_tensor(order_host, device=device, dtype=torch.long)
    counts = [0] * (MAX_BLOCK_BYTES + 1)
    for length in lengths_host:
        counts[length] += 1
    for length in range(MAX_BLOCK_BYTES - 1, 0, -1):
        counts[length] += counts[length + 1]
    return (order, counts)


class StateRead(nn.Module):
    heads = 2
    head_width = 64

    def __init__(
        self,
        differential,
        readout_width,
        *,
        slot_width=BYTE_WIDTH,
        slot_count=MAX_BLOCK_BYTES
    ):
        super().__init__()
        self.differential = differential
        self.slot_width = slot_width
        self.slot_count = slot_count
        self.query_heads = (2 if differential else 1) * self.heads
        kv_width = self.heads * self.head_width
        self.query = Linear(
            readout_width, self.query_heads * self.head_width, bias=False
        )
        self.key_value = Linear(slot_width, 2 * kv_width, bias=False)
        self.mix = (
            Linear(readout_width, self.heads, bias=False) if differential else None
        )
        self.output = Linear(kv_width, readout_width, bias=False)
        for layer in (self.query, self.key_value):
            initialize_linear(layer)
        if self.mix is not None:
            initialize_linear(self.mix)
        initialize_linear(self.output)

    def forward(self, features, state, previous_latent=None):
        singleton = features.ndim == 2
        if singleton:
            features = features[:, None, :]
        query = self.query(features).unflatten(-1, (self.query_heads, self.head_width))
        slots = state.unflatten(-1, (self.slot_count, self.slot_width))
        if previous_latent is not None:
            previous_slots = previous_latent.unflatten(
                -1, (self.slot_count, self.slot_width)
            )
            slots = torch.cat((previous_slots, slots), dim=1)
        key, value = (
            self.key_value(slots)
            .reshape(slots.size(0), slots.size(1), 2, self.heads, self.head_width)
            .unbind(2)
        )
        read = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            enable_gqa=self.differential,
        ).transpose(1, 2)
        if self.mix is not None:
            weight = self.mix(features).sigmoid().unsqueeze(-1)
            read = read[:, :, 0::2] - weight * read[:, :, 1::2]
        output = self.output(read.flatten(-2))
        return output[:, 0] if singleton else output


class PrePredictionTokenMix(nn.Module):
    """Three predicted queries read six known slots without emitting a byte."""

    def __init__(self):
        super().__init__()
        self.read = StateRead(
            False, READOUT_WIDTH, slot_width=READOUT_WIDTH, slot_count=3
        )
        nn.init.zeros_(self.read.output.weight)

    def forward(self, pending, previous_latent):
        queries = rms(pending.unflatten(-1, (3, READOUT_WIDTH)))
        mixed = self.read(queries, rms(pending), previous_latent)
        return pending + mixed.flatten(1)


class DepthStage(nn.Module):

    def __init__(self, pending_width):
        super().__init__()
        self.readout_width = 256
        self.up = Linear(768, 512, bias=False)
        self.down = Linear(256, 256, bias=False)
        initialize_linear(self.up)
        initialize_linear(self.down)
        self.differential = StateRead(True, 256)
        self.compress = None
        if pending_width > 48:
            self.compress = Linear(pending_width, pending_width - 48, bias=False)
            nn.init.zeros_(self.compress.weight)
            nn.init.eye_(self.compress.weight[:, 48:])

    def forward(
        self,
        state,
        history,
        history_lengths=None,
        previous_latent=None,
        current_memory=None,
    ):
        state = rms(state)
        memory = state if current_memory is None else current_memory
        gate, value = self.up(state).chunk(2, dim=-1)
        width = self.readout_width
        shortcut = state.reshape(-1, LATENT_WIDTH // width, width).mean(1)
        ffn = self.down(F.silu(gate) * value)
        features = shortcut + history[:, :width] + ffn
        features = features + self.differential(rms(features), memory, previous_latent)
        return rms(features)


class DepthByteDecoder(nn.Module):
    width = LATENT_WIDTH

    def __init__(self, token_mixing_layers=0):
        super().__init__()
        self.hidden_widths = self.readout_widths = (256,) * 16
        self.diff_stages = self.attention_stages = self.decode_stages = 16
        self.token_history = self.shared_loop = self.local_byte_query = False
        self.wenc_history = self.fixed_current_kv = True
        self.stages = nn.ModuleList(
            (DepthStage(768 - position * 48) for position in range(16))
        )
        symbols = torch.arange(LM_VOCAB)
        self.register_buffer(
            "forbidden",
            torch.stack((symbols == EOB, (symbols >= 256) & (symbols < BASE_VOCAB))),
            persistent=False,
        )
        self.pre_token_mix = None
        self.token_mixing_layers = token_mixing_layers
        self.train_stage = torch.compile(DepthStage.forward, dynamic=True)

    def install_token_mixing(self, layers):
        self.pre_token_mix = (
            PrePredictionTokenMix()
            if layers == 1
            else (
                nn.ModuleList((PrePredictionTokenMix() for _ in range(layers)))
                if layers
                else None
            )
        )
        if layers:
            self.pre_token_mix.cuda()
            self.train_pre_token_mix = torch.compile(self._mix_impl, dynamic=True)

    def _mix_impl(self, pending, previous_latent):
        if self.token_mixing_layers == 1:
            return self.pre_token_mix(pending, previous_latent)
        for layer in self.pre_token_mix:
            pending = layer(pending, previous_latent)
        return pending

    def mix_pending(self, pending, previous_latent):
        if self.pre_token_mix is None:
            return pending
        return (
            self.train_pre_token_mix(pending, previous_latent)
            if self.training
            else self._mix_impl(pending, previous_latent)
        )

    def history_features(self, previous, embed, embed_history, history_size):
        last = previous.gather(1, previous[:, :1]).squeeze(1)
        return rms(embed_history(last))

    def stage_features(
        self, stage, state, history, history_lengths, previous_latent, current_memory
    ):
        return (
            self.train_stage(
                stage, state, history, history_lengths, previous_latent, current_memory
            )
            if self.training
            else stage(state, history, history_lengths, previous_latent, current_memory)
        )

    def query_context(self, history, previous_byte, embed_history):
        if previous_byte is not None:
            history = history + rms(embed_history(previous_byte))
        return history

    def scores(self, features, lm_logits, position):
        logits = lm_logits(features)
        return logits.masked_fill(self.forbidden[int(position > 0)], -torch.inf)

    def advance_pending(self, stage, pending):
        return stage.compress(pending)

    def forward(
        self,
        latent,
        previous,
        targets,
        lengths,
        lengths_host,
        embed,
        lm_logits,
        embed_history,
        history_size,
        previous_latent=None,
    ):
        order, counts = depth_layout(lengths_host, lengths.device)
        offsets = lengths.cumsum(0) - lengths
        pending = unit_prediction(latent.index_select(0, order))
        history = self.history_features(previous, embed, embed_history, history_size)
        history = history.index_select(0, order)
        history_lengths = None
        previous_latent = unit_prediction(previous_latent.index_select(0, order))
        pending = self.mix_pending(pending, previous_latent)
        current_memory = rms(pending)
        targets = targets.index_select(0, order)
        prefix = pending[:, :0]
        ordered_offsets = offsets.index_select(0, order)
        logits, destinations = ([], [])
        for position in range(self.decode_stages):
            stage = self.stages[position % len(self.stages)]
            active = counts[position + 1]
            if active == 0:
                break
            state = torch.cat((prefix, pending), dim=-1)
            active_history_lengths = (
                None if history_lengths is None else history_lengths[:active]
            )
            active_wenc = None if previous_latent is None else previous_latent[:active]
            active_memory = None if current_memory is None else current_memory[:active]
            local_byte = None
            context = self.query_context(history[:active], local_byte, embed_history)
            features = self.stage_features(
                stage,
                state,
                context,
                active_history_lengths,
                active_wenc,
                active_memory,
            )
            logits.append(self.scores(features, lm_logits, position))
            destinations.append(ordered_offsets[:active] + position)
            if position + 1 < MAX_BLOCK_BYTES:
                survivors = counts[position + 2]
                if survivors:
                    emitted = embed(targets[:survivors, position])
                    prefix = torch.cat((prefix[:survivors], emitted), dim=-1)
                    pending = self.advance_pending(stage, pending[:survivors])
        if self.training and (not hasattr(self, "first_active_rows")):
            self.first_active_rows = counts[1:]
        flat = torch.cat(logits)
        ordered = torch.empty_like(flat).index_copy_(0, torch.cat(destinations), flat)
        return (ordered, offsets, None, 0)

    @torch.no_grad()
    def sample_block(
        self,
        latent,
        previous,
        embed,
        lm_logits,
        temperature,
        embed_history,
        history_size,
        previous_latent=None,
    ):
        history = self.history_features(previous, embed, embed_history, history_size)
        history_lengths = None
        previous_latent = unit_prediction(previous_latent)
        pending = unit_prediction(latent)
        pending = self.mix_pending(pending, previous_latent)
        current_memory = rms(pending)
        prefix = pending[:, :0]
        symbols = []
        local_byte = None
        for position in range(self.decode_stages):
            stage = self.stages[position % len(self.stages)]
            state = torch.cat((prefix, pending), dim=-1)
            context = self.query_context(history, local_byte, embed_history)
            features = self.stage_features(
                stage, state, context, history_lengths, previous_latent, current_memory
            )
            logits = self.scores(features, lm_logits, position)[0]
            selected = (
                logits.argmax().reshape(1)
                if temperature == 0
                else torch.multinomial((logits / temperature).softmax(-1), 1)
            )
            token = int(selected)
            if token == EOB:
                return (symbols, "eob")
            if token >= 256:
                return ([token], "native")
            symbols.append(token)
            if position + 1 < self.decode_stages and stage.compress is not None:
                prefix = torch.cat((prefix, embed(selected)), dim=-1)
                pending = self.advance_pending(stage, pending)
        return (symbols, "cap16")
