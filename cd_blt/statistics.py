"""Preserve packet diagnostics with fewer Python calls and unused decodes."""

from collections import Counter


WORD = bytes(
    int(48 <= v <= 57 or 65 <= v <= 90 or 97 <= v <= 122 or v == 95) for v in range(256)
)
SPACE = bytes(int(bytes([v]).isspace()) for v in range(256))


def statistics(docs, all_spans, details=False, max_block_bytes=16):
    counts = Counter(end - begin for spans in all_spans for begin, end in spans)
    histogram = [counts[length] for length in range(1, max_block_bytes + 1)]
    cuts = 0
    interior = 0
    white = 0
    pieces = []
    for (payload, _), spans in zip(docs, all_spans):
        starts = [start for start, _ in spans[1:]]
        cuts += len(starts)
        word = payload.translate(WORD)
        space = payload.translate(SPACE)
        interior += sum(word[start - 1] & word[start] for start in starts)
        white += sum(space[start - 1] | space[start] for start in starts)
        if details:
            pieces.append(
                [
                    payload[a:b].decode("utf8", errors="backslashreplace")
                    for a, b in spans
                ]
            )
    return histogram, cuts, interior, white, pieces
