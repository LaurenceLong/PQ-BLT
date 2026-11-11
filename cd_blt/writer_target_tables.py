"""Seed target labels from the exact initial writer integer table.

The cache contains integer labels. The generative Decoder receives the
predicted latent through its separate memory input.
"""


def seed(model, writer_packets, target_packets, indices_host, indices):
    cache = model._packet_tables
    _, lengths, ids, lengths_host = cache[
        ("writer", id(writer_packets), str(indices.device))
    ]
    target_lengths = lengths.index_select(0, indices)
    target_ids = ids.index_select(0, indices)
    target_lengths_host = [lengths_host[i] for i in indices_host]
    cache[(id(target_packets), str(indices.device))] = (
        target_packets,
        target_lengths,
        target_ids,
        target_lengths_host,
    )
    model.packet_table_statistics["builds"] += 1
    model.packet_table_statistics["rows"] += len(target_packets)
    model.writer_target_statistics["seeded_tables"] += 1
    model.writer_target_statistics["seeded_rows"] += len(target_packets)
