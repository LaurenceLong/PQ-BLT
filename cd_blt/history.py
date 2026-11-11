"""Previous-block context tables for byte decoding."""

import torch

import torch.nn.functional as F

from .config import BASE_VOCAB, BOS, EOB, LM_VOCAB

from .host import host_tensor

from .layers import rms


def previous_block_history(model, packets, input_rows, input_indices):
    """Gather previous-block bytes and lengths, including document BOS."""
    _, writer_lengths, writer_ids, host_lengths = model._packet_tables[
        "writer", id(packets), str(model.device)
    ]
    previous_lengths = writer_lengths.index_select(0, input_rows)
    previous_ids = writer_ids.index_select(0, input_rows)
    previous = torch.cat((previous_lengths[:, None], previous_ids), dim=1)
    return (previous, [host_lengths[i] for i in input_indices])


def audit_history_policy(model, docs, spans_by_doc, previous, history_lengths):
    """Check the first training group against the previous-block context policy."""
    if hasattr(model, "history_policy_audit"):
        return
    width = model.max_block_bytes
    expected, expected_lengths = ([], [])
    for (payload, complete), spans in zip(docs, spans_by_doc):
        for index in range(len(spans) + int(complete)):
            if index:
                left, right = spans[index - 1]
                prefix = list(payload[left:right])
            else:
                prefix = [BOS]
            expected_lengths.append(len(prefix))
            expected.append([len(prefix), *prefix, *[0] * (width - len(prefix))])
    reference = host_tensor(expected, device=previous.device, dtype=torch.long)
    model.history_policy_audit = dict(
        scope="first_real_group_all_history_rows",
        history_policy="previous_completed_block",
        maximum_history_bytes=width,
        documents=len(docs),
        rows=len(expected),
        bos_rows=len(docs),
        native_terminal_rows=sum((int(complete) for _, complete in docs)),
        histories_equal=bool(torch.equal(previous, reference)),
        lengths_equal=history_lengths == expected_lengths,
    )
