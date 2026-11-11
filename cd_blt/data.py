"""Unchanged native BOS bestfit payload slicing."""


def document_slices(x, y, payloads, bos):
    """Native bestfit only crops the last document in a packing row.

    A following BOS inside the row proves the previous document is complete.
    The last slice is conservatively right-censored, even if it happened to fit.
    """
    ids = [int(x[0, 0])] + y[0].tolist()
    result, current = [], bytearray()
    for token in ids:
        if token == bos:
            if current:
                result.append((bytes(current), True))
                current.clear()
        else:
            current.extend(payloads[token])
    if current:
        result.append((bytes(current), False))
    return result
