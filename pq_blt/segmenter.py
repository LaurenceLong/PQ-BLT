"""One GDN/LM pass; a normalized categorical length proposal at each start.

The causal byte predictor runs once over the supplied text. A window then
compares at most 16 endpoints. Generation ends blocks through the shared LM head EOB output.
Sampling/argmax uses the actual GPU categorical distribution, never a second
host softmax approximation or counterfactual Main evaluation.
"""

import math
from functools import partial
from types import MethodType

import torch
from torch import nn

from .host import host_tensor
from .layers import rms
from .config import BOS, BASE_VOCAB
from .initialization import seeded
import torch.nn.functional as F


class SwiGLUEndpointScorer(nn.Module):
    """One start-independent score from detached GDN state and entropy.

    Linear score starts at entropy; the nonlinear correction starts at zero.
    Gate/value/output registration and seed order are part of initialization.
    SiLU(gate bias)=1 in real arithmetic; no numerical parity is implied.
    """

    def __init__(self, state_width=256):
        hidden = 24
        input_width = state_width + 1
        super().__init__()
        with seeded(20261105):
            self.gate = nn.Linear(input_width, hidden, bias=True)
            self.value = nn.Linear(input_width, hidden, bias=False)
            self.output = nn.Linear(hidden, 1, bias=False)
            self.linear = nn.Linear(input_width, 1, bias=False)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(1.2784645427610738)
            self.value.weight[0].zero_()
            self.value.weight[0, -1] = 1.0
            self.output.weight.zero_()
            self.linear.weight.zero_()
            self.linear.weight[0, -1] = 1.0

    def forward(self, features):
        score = self.output(F.silu(self.gate(features)) * self.value(features))
        score = score + self.linear(features)
        return score


class SwiGLUWindowSegmenter(nn.Module):
    def __init__(self, context_encoder):
        super().__init__()
        self.context_encoder = context_encoder
        self.boundary_head = SwiGLUEndpointScorer(context_encoder.width)


def byte_lm_pass(segmenter, lm_head, codes, raw, cu, complete):
    states = segmenter.context_encoder(codes, cu_seqlens=cu)
    features = rms(states)
    if features.size(-1) == lm_head.in_features:
        logits = lm_head(features)
    else:
        weight = lm_head.weight[:, : features.size(-1)]
        logits = F.linear(features, weight.to(features.dtype))
    logits = logits[..., :BASE_VOCAB].float()
    logp = logits.log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    last = cu[1:].long() - 1
    labels = torch.roll(raw, -1).index_copy(
        0, last, torch.where(complete, BOS, -100).to(raw.dtype)
    )
    nll = F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")
    # Reuse the existing shared-head log probabilities. The supervised
    # summed CE above is unchanged; this detached vector is training credit
    # metadata only, not a second LM readout or a second GDN forward.
    reference = -logp.gather(1, labels.clamp_min(0)[:, None]).squeeze(1)
    reference = torch.where(labels != -100, reference, 0.0).detach()
    return states, entropy, nll, (labels != -100).sum(), reference


def install_window_segmenter(model):
    original_forward = model.forward_documents
    model.score_batch_call = torch.compile(
        partial(byte_lm_pass, model.segmenter, model.lm_head), dynamic=True
    )
    ready = []

    def score(self, docs, sample):
        lengths = [len(payload) for payload, _ in docs]
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        raw = host_tensor(
            list(b"".join(p for p, _ in docs)), device=self.device, dtype=torch.long
        )
        cu = host_tensor(offsets, device=self.device, dtype=torch.int32)
        complete = host_tensor(
            [c for _, c in docs], device=self.device, dtype=torch.bool
        )
        if self.training:
            self.history_layout_raw = raw
        codes = self.embed_decoder(raw)
        states, entropy, nll, count, reference = self.score_batch_call(
            codes, raw, cu, complete
        )

        # Compute candidate probabilities for every possible block start in
        # parallel, then keep only rows actually reached by the partition scan.
        start = torch.arange(len(raw), device=self.device)[:, None]
        relative = torch.arange(1, self.max_block_bytes + 1, device=self.device)[None]
        doc_end = host_tensor(
            [b for a, b in zip(offsets[:-1], offsets[1:]) for _ in range(b - a)],
            device=self.device,
        )
        end = start + relative - 1
        valid = end < doc_end[:, None]
        features = torch.cat((rms(states).float(), entropy[:, None] / math.log(2)), 1)
        features = features.detach()
        # Score each byte once, then gather its scalar for overlapping windows.
        # Do not materialize a separate feature tensor for every candidate end.
        content_score = self.segmenter.boundary_head(features).flatten()
        logits = content_score[end.clamp_max(len(raw) - 1)]
        candidate_length = (relative / self.max_block_bytes).expand_as(logits)
        logits = logits + self.boundary_rate_bias * candidate_length
        logp = logits.masked_fill(~valid, -torch.inf).log_softmax(-1)
        probability = logp.exp()
        actions = (
            torch.multinomial(probability, 1).squeeze(1)
            if sample
            else logits.masked_fill(~valid, -torch.inf).argmax(-1)
        )
        choices = actions.detach().tolist()
        action_entropy = -(probability * torch.where(valid, logp, 0.0)).sum(-1)

        layouts, records = [], []
        for a, b in zip(offsets[:-1], offsets[1:]):
            spans, indices, cursor = [], [], a
            while cursor < b:
                end_position = cursor + choices[cursor] + 1
                spans.append((cursor - a, end_position - a))
                if b - cursor > 1:
                    indices.append(cursor)
                cursor = end_position
            index = host_tensor(indices, device=self.device, dtype=torch.long)
            records.append(
                dict(
                    # The first-byte LM prediction depends only on earlier blocks,
                    # not this choice of end. Excluding it from return-to-go is a
                    # valid action-independent control variate. Current selected
                    # length/call costs and later bytes stay.
                    indices=[i - a for i in indices],
                    log_probability=logp[index]
                    .gather(1, actions[index, None])
                    .squeeze(1),
                    entropy_nats=action_entropy[index],
                )
            )
            layouts.append(spans)
        totals = getattr(self, "position_entropy_totals", None)
        observe_entropy = getattr(self, "observe_position_entropy", None)
        if totals is not None or observe_entropy is not None:
            sources, positions = [], []
            previous_lengths = []
            block_lengths = []
            for offset, spans in zip(offsets, layouts):
                previous_length = 0
                for left, right in spans:
                    first = max(1, left)
                    sources.extend(range(offset + first - 1, offset + right - 1))
                    positions.extend(range(first - left, right - left))
                    if observe_entropy is not None:
                        previous_lengths.extend([previous_length] * (right - first))
                        block_lengths.extend([right - left] * (right - first))
                        previous_length = right - left
            source, position = host_tensor(
                [sources, positions], device=entropy.device, dtype=torch.long
            )
            values = entropy.detach()[source].double() / math.log(2)
            if totals is not None:
                totals[0].index_add_(0, position, values)
                totals[1].index_add_(0, position, torch.ones_like(values))
            if observe_entropy is not None:
                observe_entropy(
                    position, values, previous_lengths, raw[source], block_lengths
                )
        means = [v.mean() for v in entropy.split(lengths)]
        return layouts, means, records, nll, count, reference.split(lengths)

    def segment(self, payload, sample=True):
        if ready:
            spans, entropy = ready.pop(0)
        else:
            layouts, means, _, _, _, _ = score(self, [(payload, False)], sample)
            spans, entropy = layouts[0], means[0]
        return spans, entropy.new_zeros(()), entropy

    def forward(self, docs, *args, **kwargs):
        layouts, means, records, nll, count, reference = score(
            self, docs, self.training
        )
        self.boundary_records, self.boundary_reference_costs = records, reference
        self.segmenter_lm_nats, self.segmenter_lm_targets = nll, count
        # The full primary path remains clean, including policy credit and
        # the rate-controller observations. Auxiliary forks are added only
        # after the original clean objective has been computed.
        self.split_group_metrics = dict(
                split_original_blocks=sum(map(len, layouts)),
                split_eligible_blocks=sum(
                    right-left >= 2 for spans in layouts for left, right in spans
                ) if self.training and self.split_probability else 0,
                split_added_blocks=0,
                split_original_documents=len(layouts),
                split_selected_documents=0,
                split_augmented_documents=0,
        )
        ready.extend(zip(layouts, means))
        try:
            return original_forward(docs, *args, **kwargs)
        finally:
            ready.clear()
            self.history_layout_raw = None
            self.boundary_records = self.boundary_reference_costs = None
            self.segmenter_lm_nats = self.segmenter_lm_targets = None

    model.segment = MethodType(segment, model)
    model.score_document_batch = MethodType(score, model)
    model.forward_documents = MethodType(forward, model)
