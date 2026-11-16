"""PQBLT next-block likelihood, Segmenter CE and discounted policy credit."""

import torch
import math
import torch.nn.functional as F
from .host import host_tensor
from .config import BOS
from .metrics import scalar
from .history import audit_history_policy, previous_block_history
from .runtime import packet_costs
from .writer_target_tables import seed
from .credit import boundary_objective
from .statistics import statistics


def forward_documents(self, docs, details=False):
    packets = []
    targets = []
    censored = []
    input_indices = []
    target_indices = []
    counts = []
    entropies = []
    all_spans = []
    histories = []
    device_history = self.training
    for payload, complete in docs:
        spans, _, entropy = self.segment(payload, sample=True)
        all_spans.append(spans)
        entropies.append(entropy)
        base = len(packets)
        blocks = (
            [payload[a:b] for a, b in spans]
            if device_history
            else [list(payload[a:b]) for a, b in spans]
        )
        packets.extend([[BOS]] + blocks)
        k = len(blocks)
        input_indices.extend(range(base, base + k))
        target_indices.extend(range(base + 1, base + k + 1))
        targets.extend(blocks)
        censored.extend([False] * (k - 1) + [not complete])
        if complete:
            input_indices.append(base + k)
            target_indices.append(base)
            targets.append([BOS])
            censored.append(False)
        if not device_history:
            for prefix in ([BOS], *blocks[: k - 1 + int(complete)]):
                padding = [0] * (self.max_block_bytes - len(prefix))
                histories.append([len(prefix), *prefix, *padding])
        counts.append(k + int(complete))
    self._writer_layout_source = (packets, docs, all_spans) if device_history else None
    try:
        z = self.encode_blocks(packets)
    finally:
        self._writer_layout_source = None
    if self.training:
        target_rows = host_tensor(target_indices, device=z.device)
        seed(self, packets, targets, target_indices, target_rows)
    input_rows = host_tensor(input_indices, device=z.device)
    inputs = z[input_rows]
    maximum = max(counts)
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    cu = host_tensor(offsets, device=inputs.device, dtype=torch.int32)
    position = host_tensor(
        [j for count in counts for j in range(count)],
        device=inputs.device,
        dtype=torch.long,
    )
    self._split_auxiliary_plan = None
    if self.training and self.split_probability:
        from .split_auxiliary import prepare_auxiliary

        self._split_auxiliary_plan = prepare_auxiliary(self, docs, all_spans, z)
    if self._split_auxiliary_plan is not None:
        h, prefix_cache = self.main_call(
            inputs, cu_seqlens=cu, positions=position, max_length=maximum,
            return_prefix_cache=True,
        )
        self._split_auxiliary_plan['prefix_cache'] = prefix_cache
    else:
        h = self.main_call(inputs, cu_seqlens=cu, positions=position, max_length=maximum)
    predicted = self.prediction(h)
    if device_history:
        previous, history_lengths = previous_block_history(
            self, packets, input_rows, input_indices
        )
        audit_history_policy(self, docs, all_spans, previous, history_lengths)
    else:
        history_lengths = [row[0] for row in histories]
        previous = host_tensor(histories, device=z.device, dtype=torch.long)
    previous_latent = inputs
    costs, parts, scores = packet_costs(
        self,
        predicted,
        targets,
        censored,
        previous,
        history_lengths,
        previous_latent=previous_latent,
    )
    policy_loss, policy_metrics = boundary_objective(
        self, docs, all_spans, costs, scores, targets, censored
    )
    B = sum((len(payload) for payload, _ in docs))
    paid = sum(counts) - len(docs)
    alignment_sum = alignment_bytes = 0
    alignment_weight = self.training_alignment_weight if self.training else 0.0
    measure_alignment = alignment_weight != 0.0 or not self.training
    if measure_alignment:
        target = z.detach()[host_tensor(target_indices, device=z.device)]
        shape = (predicted.size(-1),)
        unit_predicted = F.rms_norm(predicted.float(), shape, eps=1e-06)
        unit_target = F.rms_norm(target.float(), shape, eps=1e-06)
        relative = (unit_predicted - unit_target).square().mean(-1)
        weights = host_tensor(
            [
                len(v) if v[0] < 256 and (not c) else 0
                for v, c in zip(targets, censored)
            ],
            device=z.device,
        )
        alignment_sum = (relative * weights).sum()
        alignment_bytes = weights.sum()
    segmenter_nll = self.segmenter_lm_nats
    value = costs.sum() + segmenter_nll
    if alignment_weight:
        value = value + math.log(2) * alignment_weight * alignment_sum
    objective = value / B
    if self.training:
        objective = objective + policy_loss
    hist, cuts, interior, white, pieces = statistics(
        docs, all_spans, details=details, max_block_bytes=self.max_block_bytes
    )
    metrics = dict(
        bytes=B,
        segmenter_lm_nats=scalar(self, segmenter_nll),
        segmenter_lm_targets=scalar(self, self.segmenter_lm_targets, integer=True),
        byte_nats=scalar(self, parts["byte_nats"]),
        native_nats=scalar(self, parts["native_nats"]),
        eob_nats=scalar(self, parts["eob_nats"]),
        eob_hits=scalar(self, parts["eob_hits"], integer=True),
        eob_targets=scalar(self, parts["eob_targets"], integer=True),
        latent_sum=scalar(self, alignment_sum) if measure_alignment else 0,
        alignment_bytes=scalar(self, alignment_bytes) if measure_alignment else 0,
        calls=paid,
        blocks=sum((len(v) for v in all_spans)),
        byte_hits=scalar(self, parts["byte_hits"], integer=True),
        actual_main_positions=sum(counts),
        padded_main_positions=len(docs) * maximum,
        logical_attention_pairs=sum((n * n for n in counts)),
        padded_attention_pairs=len(docs) * maximum * maximum,
        objective_nats=scalar(self, value),
        next_byte_entropy_bits=scalar(self, torch.stack(entropies).mean())
        / math.log(2),
        histogram=hist,
        boundaries=cuts,
        word_interior=interior,
        whitespace_adjacent=white,
    )
    if not self.training:
        metrics["byte_nats_by_position"] = parts["byte_nats_by_position"].tolist()
        metrics["byte_count_by_position"] = parts["byte_count_by_position"].tolist()
        history_counts = [0] * self.max_block_bytes
        for length in history_lengths:
            history_counts[length - 1] += 1
        metrics["history_length_counts"] = history_counts
    metrics.update(
        {
            k: scalar(self, v) if isinstance(v, torch.Tensor) else v
            for k, v in policy_metrics.items()
        }
    )
    metrics["policy_surrogate"] = scalar(self, policy_loss)
    if details:
        metrics["pieces"] = pieces
    auxiliary_metrics = dict(auxiliary_byte_nats=0, auxiliary_eob_nats=0,
                             auxiliary_latent_sum=0, auxiliary_alignment_bytes=0,
                             auxiliary_main_positions=0, auxiliary_target_bytes=0,
                             auxiliary_reused_prefix_positions=0,
                             auxiliary_prefix_vjp_calls=0)
    metrics.update(auxiliary_metrics)
    metrics.update(self.split_group_metrics)
    return (objective, metrics)
