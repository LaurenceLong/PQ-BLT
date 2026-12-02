"""Supply BPE token endpoints to the learned byte-block selector."""

from functools import lru_cache
import os
from pathlib import Path
import pickle


class NativeBPEPayload(bytes):
    def __new__(cls, payload, token_ends):
        value = super().__new__(cls, payload)
        value.token_ends = tuple(token_ends)
        return value


def document_slices(x, y, payloads, bos):
    docs, raw, ends = [], bytearray(), []
    guide_override = os.environ.get("PQBLT_GUIDE_TOKENIZER_DIR")

    def annotate(complete):
        payload = bytes(raw)
        guides = guide_ends(payload, Path(guide_override)) if guide_override else ends
        return NativeBPEPayload(payload, guides), complete

    for token in [int(x[0, 0]), *y[0].tolist()]:
        if token == bos:
            if raw:
                docs.append(annotate(True))
                raw.clear()
                ends.clear()
        else:
            piece = payloads[token]
            if piece:
                raw.extend(piece)
                ends.append(len(raw))
    if raw:
        docs.append(annotate(False))
    return docs


def guide_directory():
    override = os.environ.get("PQBLT_GUIDE_TOKENIZER_DIR")
    if override:
        return Path(override)
    from nanochat.common import get_base_dir
    return Path(get_base_dir()) / "tokenizer"


@lru_cache(maxsize=1)
def guide_encoding(directory):
    with (directory / "tokenizer.pkl").open("rb") as stream:
        return pickle.load(stream)


def guide_ends(payload, directory):
    encoding = guide_encoding(directory)
    ends, count = [], 0
    for token in encoding._encode_bytes(payload):
        count += len(encoding.decode_single_token_bytes(token))
        ends.append(count)
    if count != len(payload):
        raise RuntimeError("Guide tokenizer changed the payload byte count")
    return ends


def token_ends(payload):
    if isinstance(payload, NativeBPEPayload):
        return payload.token_ends
    return guide_ends(payload, guide_directory())


def reference_main_positions(docs, cap):
    """Count fixed BPE Main positions, including the native terminal target."""
    count = 0
    for payload, complete in docs:
        previous = 0
        for end in token_ends(payload):
            count += (end - previous + cap - 1) // cap
            previous = end
        count += int(complete)
    return count
