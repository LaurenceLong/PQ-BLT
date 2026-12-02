"""D head and candidate scores shared by P3 training and prompt partitioning."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import BASE_VOCAB
from .host import host_tensor


D_VARIANT = "residual272-bottleneck64-pair64"
D_TRAIN_TEMPERATURE = 4.0


class DContentHead(nn.Module):
    def __init__(self, initial_head):
        super().__init__()
        self.bottleneck = nn.Linear(272, 64, bias=False)
        self.gate = nn.Linear(64, 272)
        self.value = nn.Linear(64, 272, bias=False)
        self.linear = nn.Linear(272, 1, bias=False)
        self.query = nn.Linear(256, 64, bias=False)
        self.key = nn.Linear(256, 64, bias=False)

        initial_gate_rows = initial_head.gate.out_features
        with torch.no_grad():
            self.gate.weight.zero_()
            self.bottleneck.weight[:initial_gate_rows].zero_()
            self.bottleneck.weight[:initial_gate_rows, :257].copy_(initial_head.gate.weight)
            self.gate.weight[:initial_gate_rows, :initial_gate_rows].copy_(
                torch.eye(initial_gate_rows, device=self.gate.weight.device)
            )
            self.gate.bias.fill_(1.2784645427610738)
            self.gate.bias[:initial_gate_rows].copy_(initial_head.gate.bias)
            self.linear.weight.zero_()
            self.linear.weight[:, :257].copy_(initial_head.linear.weight)
            self.value.weight.zero_()
            self.key.weight.zero_()

    def forward(self, features, endpoints, previous, has_previous):
        state = features[:, :256]
        projected = self.bottleneck(features)
        residual = F.silu(self.gate(projected)) * self.value(projected)
        content = self.linear(features + residual).squeeze(-1)[endpoints]
        query = self.query(state[previous]).masked_fill(~has_previous[:, None], 0.0)
        key = self.key(state)[endpoints]
        interaction = torch.bmm(key, query.unsqueeze(-1)).squeeze(-1) / 8
        return content + interaction


def candidate_content(model, features, offsets, endpoints):
    head = model.segmenter.boundary_head
    device = features.device
    doc_starts = host_tensor(
        [a for a, b in zip(offsets[:-1], offsets[1:]) for _ in range(b - a)],
        device=device,
        dtype=torch.long,
    )
    positions = torch.arange(len(features), device=device)
    locations = positions[:, None] - torch.arange(1, 16, device=device)
    older = features[locations.clamp_min(0), -1]
    older = torch.where(locations == doc_starts[:, None] - 1, math.log2(BASE_VOCAB), older)
    older = torch.where(locations >= doc_starts[:, None] - 1, older, 0.0)
    endpoint_features = torch.cat((features, older), dim=-1)
    return head(endpoint_features, endpoints, (positions - 1).clamp_min(0), positions > doc_starts)
