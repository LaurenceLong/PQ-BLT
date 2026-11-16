"""Packed Main and generative byte/EOB cost accounting."""

import importlib
import sys
from functools import partial
import torch
from torch.nn import functional as F
from fla.utils import tensor_cache
from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import norm, apply_rotary_emb
from .config import EOB, LM_VOCAB
from .credit import PackedCredit
from .host import host_tensor
from .packet_tables import packet_tables


def install_vector_chunk_indices():
    """Replace only FLA's Python per-sequence index construction, not kernels."""
    mod = importlib.import_module("fla.ops.utils.index")
    original = mod.prepare_chunk_indices

    @tensor_cache
    def vector_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
        offsets_source = cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu
        counts = (
            (offsets_source[1:] - offsets_source[:-1] + chunk_size - 1) // chunk_size
        ).tolist()
        counts = [n for n in counts if n]
        repeats = torch.tensor(counts, dtype=torch.long)
        offsets = torch.cat((torch.zeros(1, dtype=torch.long), repeats.cumsum(0)))
        sequence = torch.repeat_interleave(torch.arange(len(counts)), repeats)
        indices = torch.arange(sum(counts)) - offsets[sequence]
        table = torch.stack((sequence, indices), 1)
        if cu_seqlens_cpu is not None:
            return table.to(
                device=cu_seqlens.device, dtype=cu_seqlens.dtype, non_blocking=True
            )
        return table.to(cu_seqlens)

    aliases = []
    for name, module in list(sys.modules.items()):
        if name.startswith("fla.") and module is not None:
            for key, value in list(vars(module).items()):
                if value is original:
                    setattr(module, key, vector_chunk_indices)
                    aliases.append(name + "." + key)
    return aliases


def packet_costs(
    self, predicted, packets, censored, previous, history_lengths, previous_latent=None,
    *, embed=None, lm_logits=None, embed_history=None
):
    device = predicted.device
    lengths, raw_targets, lengths_host = packet_tables(self, packets, device)
    targets = raw_targets.clone()
    ends = [
        packet[0] < 256 and (not tail) and (length < self.max_block_bytes)
        for packet, tail, length in zip(packets, censored, lengths_host)
    ]
    append_end = host_tensor(ends, device=device, dtype=torch.bool)
    observed_lengths = [length + end for length, end in zip(lengths_host, ends)]
    rows = torch.arange(len(packets), device=device)
    column = lengths.clamp_max(self.max_block_bytes - 1)
    targets[rows, column] = torch.where(append_end, EOB, targets[rows, column])
    observed = lengths + append_end.to(lengths.dtype)
    logits, offsets, _, _ = self.decoder(
        predicted,
        previous,
        targets,
        observed,
        observed_lengths,
        self.embed if embed is None else embed,
        self.lm_logits if lm_logits is None else lm_logits,
        self.embed_decoder if embed_history is None else embed_history,
        max(history_lengths),
        previous_latent=previous_latent,
    )
    score_indices = torch.arange(logits.size(0), device=device)
    owner = torch.searchsorted(offsets + observed, score_indices, right=True)
    column = score_indices - offsets[owner]
    targets = targets[owner, column]
    symbol_nll = -logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
    token_nll = torch.segment_reduce(symbol_nll, "sum", lengths=observed, unsafe=True)
    scores = PackedCredit(symbol_nll.detach(), offsets, observed)
    byte_mask = targets < 256
    eob_mask = targets == EOB
    native_mask = (targets >= 256) & (targets < EOB)
    best = logits.argmax(-1)
    byte_loss = symbol_nll * byte_mask
    parts = dict(
        byte_nats=byte_loss.sum(),
        native_nats=(symbol_nll * native_mask).sum(),
        eob_nats=(symbol_nll * eob_mask).sum(),
        byte_hits=((best == targets) & byte_mask).sum(),
        eob_hits=((best == targets) & eob_mask).sum(),
        eob_targets=eob_mask.sum(),
    )
    if not self.training:
        parts["byte_nats_by_position"] = byte_loss.new_zeros(
            self.max_block_bytes, dtype=torch.float64
        ).index_add_(0, column, byte_loss.double())
        parts["byte_count_by_position"] = column.new_zeros(
            self.max_block_bytes
        ).index_add_(0, column, byte_mask.long())
    return (token_nll, parts, scores)


def packed_main_forward(
    trunk, latent, cu_seqlens=None, positions=None, max_length=None,
    return_prefix_cache=False,
):
    if cu_seqlens is None:
        return trunk(latent)
    x = norm(latent.to(COMPUTE_DTYPE))
    index = torch.arange(len(x), device=x.device)
    previous = x[(index - 1).clamp_min(0)]
    previous = torch.where((positions > 0)[:, None], previous, 0.0)
    gate = trunk.smear_lambda.to(x.dtype) * torch.sigmoid(trunk.smear_gate(x[:, :24]))
    x = x + gate * previous
    x0 = x
    cos = trunk.cos[:, positions]
    sin = trunk.sin[:, positions]
    backout_layer = trunk.config.n_layer // 2
    backout = None
    prefix_cache = []
    for i, block in enumerate(trunk.transformer.h):
        x = trunk.resid_lambdas[i] * x + trunk.x0_lambdas[i] * x0
        a = block.attn
        source = norm(x)
        q = a.c_q(source).view(1, len(x), a.n_head, a.head_dim)
        k = a.c_k(source).view(1, len(x), a.n_kv_head, a.head_dim)
        v = a.c_v(source).view(len(x), a.n_kv_head, a.head_dim)
        q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
        k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
        if return_prefix_cache:
            # Live clean activations; auxiliary gradients use a Main-only VJP.
            prefix_cache.append((k[0], v))
        left, right = trunk.window_sizes[i]
        window = (None if left < 0 else left, None if right < 0 else right)
        y = torch.ops.aten._flash_attention_forward.default(
            q[0],
            k[0],
            v,
            cu_seqlens,
            cu_seqlens,
            max_length,
            max_length,
            0.0,
            True,
            False,
            window_size_left=window[0],
            window_size_right=window[1],
        )[0]
        x = x + a.c_proj(y.contiguous().view(len(x), -1))
        x = x + block.mlp(norm(x))
        if i == backout_layer:
            backout = x
    if backout is not None:
        x = x - trunk.backout_lambda.to(x.dtype) * backout
    result = norm(x)
    return (result, tuple(prefix_cache)) if return_prefix_cache else result


def cached_main_forward(trunk, latent, previous_latent, positions, prefix_cache):
    """Batch independent one-position forks over ONE shared original document.

    Prefix K/V is reused once per layer, not copied/replayed for every query.
    Other fragment queries are masked even though their K/V is batched.
    """
    x = norm(latent.to(COMPUTE_DTYPE))
    previous = norm(previous_latent.to(COMPUTE_DTYPE))
    gate = trunk.smear_lambda.to(x.dtype) * torch.sigmoid(trunk.smear_gate(x[:, :24]))
    x = x + gate * previous
    x0 = x
    cos, sin = trunk.cos[:, positions], trunk.sin[:, positions]
    backout_layer = trunk.config.n_layer // 2
    backout = None
    own = torch.eye(len(x), device=x.device, dtype=torch.bool)
    key_positions = torch.arange(len(prefix_cache[0][0]), device=x.device)
    for i, block in enumerate(trunk.transformer.h):
        x = trunk.resid_lambdas[i] * x + trunk.x0_lambdas[i] * x0
        a = block.attn
        source = norm(x)
        q = a.c_q(source).view(1, len(x), a.n_head, a.head_dim)
        k = a.c_k(source).view(1, len(x), a.n_kv_head, a.head_dim)
        v = a.c_v(source).view(len(x), a.n_kv_head, a.head_dim)
        q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
        k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
        historical_k, historical_v = prefix_cache[i]
        visible = key_positions[None, :] < positions[:, None]
        left, _ = trunk.window_sizes[i]
        if left >= 0:
            visible = visible & (key_positions[None, :] >= positions[:, None] - left)
        mask = torch.cat((visible, own), dim=1)
        keys = torch.cat((historical_k, k[0]), dim=0)
        values = torch.cat((historical_v, v), dim=0)
        # Explicit ancestry/window mask. is_causal=False avoids a wrong
        # rectangular-matrix alignment; True means permitted in SDPA masks.
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys.transpose(0, 1)[None],
            values.transpose(0, 1)[None], attn_mask=mask[None, None],
            dropout_p=0.0, is_causal=False,
        )
        x = x + a.c_proj(y[0].transpose(0, 1).contiguous().view(len(x), -1))
        x = x + block.mlp(norm(x))
        if i == backout_layer:
            backout = x
    if backout is not None:
        x = x - trunk.backout_lambda.to(x.dtype) * backout
    return norm(x)


def install_aten(model):
    model.packed_main = True
    model.main_call = torch.compile(
        partial(packed_main_forward, model.main), dynamic=True
    )
    if model.split_probability:
        model.cached_main_call = torch.compile(
            partial(cached_main_forward, model.main), dynamic=True
        )
