"""Exact boundary-credit integer layout from cached raw packet tables."""

import torch

from .host import host_tensor
from .packet_tables import packet_tables


def _derive_layout(labels, sizes, censored, payload_bytes):
    ordinary = labels[:, 0] < 256
    byte_sizes = torch.where(ordinary, sizes, 0)
    ends = byte_sizes.cumsum(0)
    byte_positions = torch.arange(payload_bytes, device=labels.device)
    # Native rows have zero byte length and duplicate the preceding end.
    # right=True selects the first strictly greater end, skipping those rows.
    byte_rows = torch.searchsorted(ends, byte_positions, right=True)
    starts = ends - byte_sizes
    byte_columns = byte_positions - starts[byte_rows]
    event_positions = ends - 1
    event_rows = torch.arange(labels.size(0), device=labels.device)
    event_calls = (ordinary & ~censored).to(torch.float32)
    return byte_rows, byte_columns, event_positions, event_rows, event_calls


derive_layout = torch.compile(_derive_layout, dynamic=True)


def credit_layout(model, docs, spans_by_doc, targets, censored, device):
    """Retain target order and one event per ordinary or native target row."""
    sizes, labels, _ = packet_tables(model, targets, device)
    payload_bytes = sum(len(payload) for payload, _ in docs)
    flags = host_tensor(censored, device=device, dtype=torch.bool)
    layout = derive_layout(labels, sizes, flags, payload_bytes)
    if model.training and not hasattr(model, "credit_layout_audit"):
        # First real group only: independently reconstruct the reference lists.
        # This audit is observational and does not rerun any model or sampling.
        byte_rows, byte_columns, event_positions, event_rows, event_calls = (
            [],
            [],
            [],
            [],
            [],
        )
        row, offset = 0, 0
        for (payload, complete), spans in zip(docs, spans_by_doc):
            for j, (a, b) in enumerate(spans):
                byte_rows.extend([row] * (b - a))
                byte_columns.extend(range(b - a))
                event_positions.append(offset + b - 1)
                event_rows.append(row)
                event_calls.append(float(j + 1 < len(spans) or complete))
                row += 1
            if complete:
                event_positions.append(offset + len(payload) - 1)
                event_rows.append(row)
                event_calls.append(0.0)
                row += 1
            offset += len(payload)
        width = model.max_block_bytes
        expected = (
            host_tensor(
                [list(p) + [0] * (width - len(p)) for p in targets], device=device
            ),
            host_tensor([len(p) for p in targets], device=device),
            host_tensor(byte_rows, device=device, dtype=torch.long),
            host_tensor(byte_columns, device=device, dtype=torch.long),
            host_tensor(event_positions, device=device, dtype=torch.long),
            host_tensor(event_rows, device=device, dtype=torch.long),
            host_tensor(event_calls, device=device, dtype=torch.float32),
        )
        actual = (labels, sizes, *layout)
        names = (
            "labels",
            "sizes",
            "byte_rows",
            "byte_columns",
            "event_positions",
            "event_rows",
            "event_calls",
        )
        comparison = {}
        for name, candidate, original in zip(names, actual, expected):
            shape_equal = candidate.shape == original.shape
            comparison[name] = dict(
                shape_equal=shape_equal,
                exact=bool(torch.equal(candidate, original)),
                max_abs=(
                    float((candidate - original).abs().max())
                    if shape_equal and candidate.numel()
                    else 0.0 if shape_equal else None
                ),
            )
        model.credit_layout_audit = dict(
            scope="first_real_group_all_credit_metadata",
            payload_bytes=payload_bytes,
            documents=len(docs),
            target_rows=len(targets),
            complete_documents=sum(int(complete) for _, complete in docs),
            censored_rows=sum(bool(flag) for flag in censored),
            comparison=comparison,
        )
    return payload_bytes, labels, sizes, *layout
