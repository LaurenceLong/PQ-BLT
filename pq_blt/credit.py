"""Byte-discounted selected-path credit; all rewards/baselines are detached.

The current byte is excluded. EOB likelihood is charged at its observed block end,
since changing that boundary
changes the EOB label. Byte continuation probabilities remain byte costs. Alignment is not a policy reward. Existing GDN
future-symbol costs and a leave-one-document-out residual baseline are
independent of the current document's actions, conditional on observed
documents and model parameters. No learned critic or extra forward is used.
"""

from typing import NamedTuple

import torch
from .host import host_tensor
from .credit_layout import credit_layout
from .config import POLICY_DISCOUNT_GAMMA
from .device_credit import discounted_tails


class PackedCredit(NamedTuple):
    nll: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor


def packed_rewards(scores, sizes, byte_rows, byte_columns, native, costs):
    byte_costs = scores.nll[scores.offsets[byte_rows] + byte_columns]
    # Native rows are charged in full below; they have no payload byte cost.
    byte_sizes = torch.where(native, 0, sizes)
    raw_costs = torch.segment_reduce(byte_costs, "sum", lengths=byte_sizes, unsafe=True)
    charge = torch.where(native, costs, costs - raw_costs)
    return byte_costs, charge


def audit_packed_rewards(
    model, scores, sizes, byte_rows, byte_columns, native, costs, byte_costs, charge
):
    # Only the first real group materializes a scalar NLL table for comparison.
    columns = torch.arange(model.max_block_bytes, device=costs.device)[None]
    indices = scores.offsets[:, None] + columns
    dense_nll = torch.where(
        columns < scores.lengths[:, None],
        scores.nll[indices.clamp_max(scores.nll.numel() - 1)],
        0.0,
    )
    dense_costs = dense_nll.sum(-1)
    dense_raw = (dense_nll * (columns < sizes[:, None])).sum(-1)
    dense_charge = torch.where(native, dense_costs, dense_costs - dense_raw)
    model.packed_loss_credit_audit = dict(
        rows=costs.numel(),
        scored_symbols=scores.nll.numel(),
        dense_slots=dense_nll.numel(),
        byte_nll_exact=bool(
            torch.equal(byte_costs, dense_nll[byte_rows, byte_columns])
        ),
        row_nll_max_abs=float((costs - dense_costs).abs().max()),
        event_charge_max_abs=float((charge - dense_charge).abs().max()),
        native_rows=int(native.sum()),
        eob_rows=int((scores.lengths > sizes).sum()),
    )


def discounted_suffix(values, gamma):
    """Stable host-double metadata scan; no model pass or differentiable path.

    Avoid powers of gamma**(-position), which overflow on long documents.
    Transfer detached input arrays once per physical group, not once per byte;
    include all overhead in real step timing.
    """
    output = [0.0] * len(values)
    carry = 0.0
    for i in range(len(values) - 1, -1, -1):
        carry = values[i] + gamma * carry
        output[i] = carry
    return output


def boundary_objective(model, docs, spans_by_doc, costs, scores, targets, censored):
    device = costs.device
    (
        B,
        labels,
        sizes,
        byte_rows,
        byte_columns,
        event_positions,
        event_rows,
        event_calls,
    ) = credit_layout(model, docs, spans_by_doc, targets, censored, device)
    with torch.no_grad():
        # Native-only targets have no byte positions and are entirely future costs.
        native = labels[:, 0] >= 256
        if isinstance(scores, PackedCredit):
            byte_costs, charge = packed_rewards(
                scores, sizes, byte_rows, byte_columns, native, costs.detach()
            )
            if model.training and not hasattr(model, "packed_loss_credit_audit"):
                audit_packed_rewards(
                    model,
                    scores,
                    sizes,
                    byte_rows,
                    byte_columns,
                    native,
                    costs.detach(),
                    byte_costs,
                    charge,
                )
        else:
            symbol_costs = (
                -scores.detach()
                .log_softmax(-1)
                .gather(-1, labels[:, :, None])
                .squeeze(-1)
            )
            valid = (
                torch.arange(model.max_block_bytes, device=device)[None]
                < sizes[:, None]
            )
            lm_costs = (symbol_costs * valid).sum(-1)
            byte_costs = symbol_costs[byte_rows, byte_columns]
            charge = torch.where(native, costs.detach(), costs.detach() - lm_costs)
        event_costs = torch.zeros(B, device=device)
        event_costs.index_add_(
            0,
            event_positions,
            charge[event_rows] + model.boundary_call_cost * event_calls,
        )
        lengths = [len(p) for p, _ in docs]
        byte_parts, event_parts = byte_costs.split(lengths), event_costs.split(lengths)
        doc_costs = torch.stack(
            [b.sum() + e.sum() for b, e in zip(byte_parts, event_parts)]
        )
        total_cost = doc_costs.sum()
        reference_parts = model.boundary_reference_costs
        reference_totals = torch.stack([v.sum() for v in reference_parts])
        total_reference = reference_totals.sum()
        gamma = POLICY_DISCOUNT_GAMMA
        fields = torch.stack((byte_costs, event_costs, torch.cat(reference_parts)))
        tails = discounted_tails(fields, lengths, gamma)
        if model.training and not hasattr(model, "credit_suffix_audit"):
            expected = [[], [], []]
            offset = 0
            for length in lengths:
                for dest, values in zip(
                    expected, fields[:, offset : offset + length].cpu().tolist()
                ):
                    dest.extend(discounted_suffix(values, gamma))
                offset += length
            original = torch.tensor(expected, dtype=torch.float64)
            actual = tails.cpu()
            model.credit_suffix_audit = dict(
                values=actual.numel(),
                max_abs_fp64=float((actual - original).abs().max()),
                exact_after_fp32=bool(torch.equal(actual.float(), original.float())),
            )
    reference_loss = None
    if model.training and not hasattr(model, "credit_vector_audit"):
        loss = costs.new_zeros(())
        entropy_sum, advantage_square = costs.new_zeros(()), costs.new_zeros(())
        loo_advantage_square = costs.new_zeros(())
        decisions = 0
        offset = 0
        for j, (byte, event, record) in enumerate(
            zip(byte_parts, event_parts, model.boundary_records)
        ):
            index = host_tensor(record["indices"], device=device, dtype=torch.long)
            with torch.no_grad():
                byte_tail, event_tail, ref_tail = tails[
                    :, offset : offset + len(byte)
                ].unbind(0)
                # Shift the byte term only. Boundary events start at the current byte.
                future = (
                    event_tail + torch.cat((byte_tail[1:], byte_tail.new_zeros(1)))
                ).float()
                reference_future = ref_tail.float()
                if len(docs) > 1:
                    other_rate = (total_cost - doc_costs[j]) / (B - len(byte))
                    residual_rate = (
                        total_cost
                        - doc_costs[j]
                        - total_reference
                        + reference_totals[j]
                    ) / (B - len(byte))
                else:
                    other_rate = residual_rate = 0.0
                remaining = len(byte) - 1 - index
                remaining = (1.0 - gamma**remaining) / (1.0 - gamma)
                old_baseline = other_rate * remaining
                # Reference entry i already predicts the NEXT symbol. Include it
                # and all later reference entries; complete EOS is included and
                # censored final labels are zero. Future target use is confined to
                # this detached, action-independent training baseline.
                baseline = reference_future[index] + residual_rate * remaining
                advantage = future[index] - baseline
                loo_advantage_square = (
                    loo_advantage_square + (future[index] - old_baseline).square().sum()
                )
            loss = loss + (advantage * record["log_probability"]).sum() / B
            entropy_sum = entropy_sum + record["entropy_nats"].detach().sum()
            advantage_square = advantage_square + advantage.square().sum()
            decisions += len(record["indices"])
            offset += len(byte)
        reference_loss = loss
    records = model.boundary_records
    offsets = ([], [], [])
    cursor = 0
    for doc, (length, record) in enumerate(zip(lengths, records)):
        positions, owners, remaining = offsets
        selected = record["indices"]
        positions.extend(cursor + index for index in selected)
        owners.extend([doc] * len(selected))
        remaining.extend(length - 1 - index for index in selected)
        cursor += length
    position, owner, remaining = host_tensor(offsets, device=device, dtype=torch.long)
    decisions = position.numel()
    with torch.no_grad():
        next_position = (position + 1).clamp_max(B - 1)
        next_byte_tail = torch.where(remaining > 0, tails[0, next_position], 0.0)
        future = (tails[1, position] + next_byte_tail).float()
        reference_future = tails[2, position].float()
        if len(docs) > 1:
            other_length = host_tensor(
                [B - length for length in lengths], device=device
            )
            other_rate = (total_cost - doc_costs) / other_length
            residual_rate = (
                total_cost - doc_costs - total_reference + reference_totals
            ) / other_length
        else:
            other_rate = residual_rate = doc_costs.new_zeros((1,))
        remaining = (1.0 - gamma**remaining) / (1.0 - gamma)
        advantage = future - (reference_future + residual_rate[owner] * remaining)
        advantage_square = advantage.square().sum()
        loo_advantage_square = (future - other_rate[owner] * remaining).square().sum()
        entropy_sum = torch.cat([r["entropy_nats"].detach() for r in records]).sum()
    chosen_logp = tuple(r["log_probability"] for r in records)
    loss = (advantage * torch.cat(chosen_logp)).sum() / B
    if reference_loss is not None:
        original_grad = torch.autograd.grad(
            reference_loss, chosen_logp, retain_graph=True
        )
        candidate_grad = torch.autograd.grad(loss, chosen_logp, retain_graph=True)
        difference = torch.cat(
            [x - y for x, y in zip(original_grad, candidate_grad)]
        ).abs()
        model.credit_vector_audit = dict(
            decisions=decisions,
            loss_abs=float((loss - reference_loss).detach().abs()),
            max_abs_selected_logp_grad=float(difference.max()) if decisions else 0.0,
        )
    return loss, dict(
        policy_entropy_nats=entropy_sum,
        policy_decisions=decisions,
        policy_advantage_square=advantage_square,
        policy_loo_advantage_square=loo_advantage_square,
        boundary_task_cost=total_cost,
    )
