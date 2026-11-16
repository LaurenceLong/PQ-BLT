"""Native NanoChat Transformer trunk on continuous latent inputs.

Block/attention/MLP and window/RoPE methods are imported without modification.
Value embeddings are disabled; attention receives None for that input.
"""

import math
import torch
from torch import nn
from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import Block, GPT, GPTConfig, Linear, norm


class NanoChatLatentTrunk(nn.Module):

    def __init__(self, sequence_len=2048, width=768, depth=12, head_dim=128):
        super().__init__()
        self.config = GPTConfig(
            sequence_len=sequence_len,
            n_layer=depth,
            n_embd=width,
            n_head=width // head_dim,
            n_kv_head=width // head_dim,
            window_pattern="SSSL",
        )
        self.window_sizes = GPT._compute_window_sizes(self, self.config)
        self.transformer = nn.ModuleDict(
            {"h": nn.ModuleList([Block(self.config, i) for i in range(depth)])}
        )
        for block in self.transformer.h:
            block.attn.ve_gate = None
        self.resid_lambdas = nn.Parameter(torch.ones(depth))
        self.x0_lambdas = nn.Parameter(torch.zeros(depth))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        self.rotary_seq_len = sequence_len * 10
        cos, sin = GPT._precompute_rotary_embeddings(
            self, self.rotary_seq_len, head_dim, device=self.resid_lambdas.device
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        width = self.config.n_embd
        s = math.sqrt(3) * width ** (-0.5)
        for block in self.transformer.h:
            for layer in (block.attn.c_q, block.attn.c_k, block.attn.c_v):
                nn.init.uniform_(layer.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.ve_gate is not None:
                nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        depth = self.config.n_layer
        for i in range(depth):
            self.resid_lambdas[i] = 1.15 - 0.1 * i / max(depth - 1, 1)
            self.x0_lambdas[i] = 0.2 - 0.15 * i / max(depth - 1, 1)
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

    def forward(self, latent, kv_cache=None):
        length = latent.shape[1]
        offset = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = (
            self.cos[:, offset : offset + length],
            self.sin[:, offset : offset + length],
        )
        x = norm(latent.to(COMPUTE_DTYPE))
        if kv_cache is None:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(
                self.smear_gate(x[:, 1:, :24])
            )
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if length > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(
                    self.smear_gate(x[:, 1:, :24])
                )
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(
                    self.smear_gate(x[:, :, :24])
                )
                x = x + gate * x_pre_smear
        x0 = x
        backout_layer = self.config.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            x = block(x, None, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        return norm(x)
