"""Strict PQ-BLT checkpoint loading; no legacy format adapters."""

import hashlib
from pathlib import Path
from .settings import MODEL_PRESET


def resolve_model_config(saved):
    """Read the current checkpoint metadata without importing an ML runtime."""
    config = saved["model_config"]
    if config.get("architecture") != "pq-blt" or config.get("preset") != MODEL_PRESET:
        raise ValueError("Expected a PQ-BLT BPE Guided D12 checkpoint from this release")
    return config


def packing_tokenizer_sha256():
    from nanochat.common import get_base_dir

    path = Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guide_tokenizer_sha256():
    from .native_bpe_boundaries import guide_directory

    return hashlib.sha256((guide_directory() / "tokenizer.pkl").read_bytes()).hexdigest()


def load_checkpoint(path):
    import torch
    from .model import PQBLT

    saved = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)
    resolve_model_config(saved)
    active_guide = guide_tokenizer_sha256()
    model = PQBLT()
    model.load_state_dict(saved["model"], strict=True)
    meta = {k: saved[k] for k in ("step", "model_config", "model_preset")}
    meta.update(training_guide_tokenizer_sha256=saved["guide_tokenizer_sha256"],
                guide_tokenizer_sha256=active_guide)
    return model, meta
