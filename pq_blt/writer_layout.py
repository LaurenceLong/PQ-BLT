"""Exact writer tables gathered from the current physical group's byte tensor."""

import torch

from .config import BOS
from .host import host_tensor


def _gather_writer(raw, coordinates):
    starts, lengths = coordinates.unbind(0)
    column = torch.arange(16, device=raw.device)[None]
    symbols = raw[(starts[:, None] + column).clamp(0, raw.numel() - 1)]
    ordinary = starts[:, None] >= 0
    ids = torch.where(ordinary & (column < lengths[:, None]), symbols, 0)
    ids = torch.where(~ordinary & (column == 0), BOS, ids)
    return lengths, ids


gather_writer = torch.compile(_gather_writer, dynamic=True)


def device_writer_table(model, packets, docs, spans_by_doc, original_build):
    """Build a writer-cache entry that retains its source buffers."""
    starts, lengths_host = [], []
    offset = 0
    for (payload, _), spans in zip(docs, spans_by_doc):
        # Exactly one BOS writer row precedes each document's ordinary blocks.
        # Complete-document native targets later reuse this existing BOS row.
        starts.append(-1)
        lengths_host.append(1)
        starts.extend(offset + left for left, _ in spans)
        lengths_host.extend(right - left for left, right in spans)
        offset += len(payload)
    coordinates = host_tensor(
        [starts, lengths_host], device=model.device, dtype=torch.long
    )
    lengths, ids = gather_writer(model.history_layout_raw, coordinates)
    if not hasattr(model, "writer_layout_audit"):
        # First actual group only. The reference builder retains its CPU owners
        # until the existing update sync. Its temporary cache entry is replaced
        # below only after observation; no floating encoder pass is repeated.
        expected_lengths, expected_ids, expected_host = original_build(
            model, packets, model.device, "writer"
        )
        shape_equal = ids.shape == expected_ids.shape
        model.writer_layout_audit = dict(
            scope="first_real_group_all_writer_rows_typed_build",
            documents=len(docs),
            writer_rows=len(packets),
            bos_rows=len(docs),
            ids_shape_equal=shape_equal,
            ids_equal=bool(torch.equal(ids, expected_ids)),
            lengths_equal=bool(torch.equal(lengths, expected_lengths)),
            host_lengths_equal=lengths_host == expected_host,
            max_abs_id_difference=(
                int((ids - expected_ids).abs().max())
                if shape_equal and ids.numel()
                else 0 if shape_equal else None
            ),
        )
    model.typed_packet_statistics["writer_builds"] += 1
    if getattr(model, "reuse_writer_targets", False):
        cache = getattr(model, "_packet_tables", None)
        if cache is not None:
            cache[("writer", id(packets), str(model.device))] = (
                packets,
                lengths,
                ids,
                lengths_host,
            )
    return lengths, ids, lengths_host
