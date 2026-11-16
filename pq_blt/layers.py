"""Causal segmenter layers and fixed-I plus SwiGLU block encoder."""

import math

import torch

from torch import nn

import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE

from nanochat.gpt import Linear

from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule

from .config import LM_VOCAB, MAX_BLOCK_BYTES, DECODER_DEPTH

from .initialization import advance_uniform, seeded


def rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-05)


def unit(x):
    return x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-06)


def initialize_linear(layer, scale=1.0):
    nn.init.uniform_(
        layer.weight,
        -scale * math.sqrt(3 / layer.weight.shape[1]),
        scale * math.sqrt(3 / layer.weight.shape[1]),
    )


def unit_prediction(value):
    return F.rms_norm(value.float(), (768,), eps=1e-06).to(value.dtype)


class CausalGDNLayer(nn.Module):

    def __init__(self, first=False, width=256):
        super().__init__()
        if first:
            advance_uniform([(width, 8)])
            self.lift = nn.Identity()
        else:
            self.lift = Linear(width, width, bias=False)
        for name in (
            "q",
            "k",
            "v",
            "forget",
            "output_gate",
            "output",
            "erase",
            "write",
        ):
            setattr(self, name, Linear(width, width, bias=False))
        self.decay_log = nn.Parameter(torch.empty(1))
        self.dt_bias = nn.Parameter(torch.empty(width))
        with torch.no_grad():
            self.decay_log.copy_(torch.empty(1).uniform_(1, 16).log())
            dt = torch.empty(width).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        if first:
            advance_uniform([(width, 8)])
        for layer in self.children():
            if isinstance(layer, Linear):
                initialize_linear(layer)

    def forward(self, codes, cu_seqlens=None):
        x = rms(self.lift(codes.to(COMPUTE_DTYPE)))
        q, k, v = [F.silu(layer(x)) for layer in (self.q, self.k, self.v)]
        q, k = [unit(a).to(COMPUTE_DTYPE) for a in (q, k)]
        g = -self.decay_log.float().exp() * F.softplus(
            self.forget(x).float() + self.dt_bias.float()
        )
        erase = self.erase(x).sigmoid().float()
        write = self.write(x).sigmoid()
        a = (g.exp() * erase * k.float()).to(COMPUTE_DTYPE)
        output, _ = chunk_dplr_delta_rule(
            q=q[None, :, None],
            k=k[None, :, None],
            v=(write * v)[None, :, None],
            a=a[None, :, None],
            b=(-k)[None, :, None],
            gk=g[None, :, None],
            scale=1.0,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
        )
        o = rms(output[0, :, 0]).to(x.dtype) * self.output_gate(x).sigmoid()
        return self.output(o)


class CausalGDNStack(nn.Module):

    def __init__(self, width=256):
        super().__init__()
        self.width, self.depth = (width, 4)
        self.layers = nn.ModuleList([CausalGDNLayer(first=True, width=width)])
        with seeded(20261121):
            for _ in range(3):
                layer = CausalGDNLayer(width=width)
                nn.init.eye_(layer.lift.weight)
                nn.init.zeros_(layer.output.weight)
                self.layers.append(layer)

    def embedding_parameters(self):
        return [p for layer in self.layers for p in (layer.decay_log, layer.dt_bias)]

    def forward(self, codes, cu_seqlens=None, cu_seqlens_cpu=None):
        metadata = dict(cu_seqlens=cu_seqlens)
        if cu_seqlens_cpu is not None:
            metadata["cu_seqlens_cpu"] = cu_seqlens_cpu
        hidden = self.layers[0](codes, **metadata)
        for layer in self.layers[1:]:
            hidden = hidden + layer(hidden, **metadata)
        return hidden


class ConcatBlockEncoder(nn.Module):
    width, depth = (48, 0)

    def forward(self, embedded, lengths):
        visible = (
            torch.arange(MAX_BLOCK_BYTES, device=embedded.device)[None]
            < lengths[:, None]
        )
        padded = torch.where(visible[:, :, None], embedded, torch.zeros_like(embedded))
        return padded.reshape(-1, MAX_BLOCK_BYTES * self.width).to(COMPUTE_DTYPE)


class BlockEncoder(ConcatBlockEncoder):
    depth = 2

    def __init__(self):
        super().__init__()
        self.projection = nn.Identity()
        with seeded(20261106):
            self.residual_gate = Linear(768, 768, bias=False)
            self.residual_value = Linear(768, 768, bias=False)
            self.residual_output = Linear(768, 768, bias=False)
            for layer in (
                self.residual_gate,
                self.residual_value,
                self.residual_output,
            ):
                nn.init.normal_(layer.weight, std=768 ** (-0.5))
            nn.init.zeros_(self.residual_output.weight)

    def forward(self, embedded, lengths):
        flat = super().forward(embedded, lengths)
        residual = self.residual_output(
            F.silu(self.residual_gate(flat)) * self.residual_value(flat)
        )
        return self.projection(flat) + residual
