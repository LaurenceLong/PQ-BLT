"""Construct exact integer packet tables through fresh typed CPU buffers.

Only the block encoder and cached target labels use this path. No float,
embedding, mask, activation, gradient, random draw or protocol change.
"""

from array import array
from types import MethodType
import torch
from .writer_layout import device_writer_table


def build(model, packets, device, kind):
    lengths_host = []
    flat = array("q")
    width = model.max_block_bytes
    padding = (0,) * width
    for packet in packets:
        size = len(packet)
        lengths_host.append(size)
        flat.extend(packet)
        flat.extend(padding[: width - size])
    lengths_buffer = array("q", lengths_host)
    ids_cpu = torch.frombuffer(flat, dtype=torch.int64).reshape(len(packets), width)
    lengths_cpu = torch.frombuffer(lengths_buffer, dtype=torch.int64)
    # Explicitly retain both owners and views until the existing update sync.
    # No host buffer is mutated or recycled while any transfer is pending.
    model._typed_host_sources.append((flat, lengths_buffer, ids_cpu, lengths_cpu))
    stats = model.typed_packet_statistics
    stats[kind + "_builds"] += 1
    stats["retained_host_bytes"] += (ids_cpu.numel() + lengths_cpu.numel()) * 8
    stats["peak_retained_host_bytes"] = max(
        stats["peak_retained_host_bytes"], stats["retained_host_bytes"]
    )
    lengths = lengths_cpu.to(device=device, non_blocking=True)
    ids = ids_cpu.to(device=device, non_blocking=True)
    if kind == "writer" and getattr(model, "reuse_writer_targets", False):
        cache = getattr(model, "_packet_tables", None)
        if cache is not None:
            # Packet ownership prevents object-ID reuse; auxiliary encodes get
            # their own keys and cannot replace the initial writer table.
            cache[("writer", id(packets), str(device))] = (
                packets,
                lengths,
                ids,
                lengths_host,
            )
    return lengths, ids, lengths_host


def release_after_sync(model):
    model._typed_host_sources.clear()
    model.typed_packet_statistics["retained_host_bytes"] = 0
    model.typed_packet_statistics["sync_releases"] += 1


def install(model):
    original = model.encode_blocks
    model.typed_packet_tables = True
    model._typed_host_sources = []
    model.typed_packet_statistics = dict(
        writer_builds=0,
        target_builds=0,
        retained_host_bytes=0,
        peak_retained_host_bytes=0,
        sync_releases=0,
    )

    def encode(self, packets):
        if not self.training:
            return original(packets)
        source = getattr(self, "_writer_layout_source", None)
        if source is not None and source[0] is packets:
            lengths, ids, lengths_host = device_writer_table(
                self, packets, source[1], source[2], build
            )
        else:
            lengths, ids, lengths_host = build(self, packets, self.device, "writer")
        return self.encode_from_table(ids, lengths, lengths_host)

    model.encode_blocks = MethodType(encode, model)
