"""Reuse immutable int64 packet labels within one physical forward only.

No embeddings, masks, floating activations or autograd graphs are cached.
Writer packets include a distinct BOS layout and do not use this table.
"""

from types import MethodType
import torch
from .host import host_tensor


def packet_tables(model, packets, device):
    cache = getattr(model, "_packet_tables", None)
    key = (id(packets), str(device))
    if cache is not None and key in cache:
        model.packet_table_statistics["hits"] += 1
        return cache[key][1:]
    if getattr(model, "typed_packet_tables", False) and model.training:
        from .typed_packet_tables import build

        lengths, targets, lengths_host = build(model, packets, device, "target")
    else:
        lengths_host = [len(p) for p in packets]
        lengths = host_tensor(lengths_host, device=device, dtype=torch.long)
        targets = host_tensor(
            [list(p) + [0] * (model.max_block_bytes - len(p)) for p in packets],
            device=device,
            dtype=torch.long,
        )
    values = (lengths, targets, lengths_host)
    if cache is not None:
        # Keep the original list alive so its object identity cannot be reused.
        cache[key] = (packets,) + values
        stats = model.packet_table_statistics
        stats["builds"] += 1
        stats["rows"] += len(packets)
    return values


def install(model):
    original = model.forward_documents
    model.reuse_packet_tables = True
    model.packet_table_statistics = dict(builds=0, hits=0, rows=0)

    def forward(self, *args, **kwargs):
        self._packet_tables = {}
        try:
            return original(*args, **kwargs)
        finally:
            # Released even on a natural real-row failure. No cross-group cache.
            del self._packet_tables

    model.forward_documents = MethodType(forward, model)
