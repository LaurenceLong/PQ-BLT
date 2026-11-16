"""Strict PQ-BLT checkpoint loading; no legacy format adapters."""

from pathlib import Path


def resolve_model_config(saved):
    """Read the current checkpoint metadata without importing an ML runtime."""
    config = saved["model_config"]
    if config["architecture"] != "pq-blt":
        raise ValueError("Checkpoint architecture must be pq-blt; use the original release for historical checkpoints")
    return dict(split_probability=config["split_probability"],
                split_seed=config["split_seed"])


def load_checkpoint(path):
    import torch
    from .model import PQBLT

    saved = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)
    model = PQBLT(**resolve_model_config(saved))
    model.load_state_dict(saved["model"], strict=True)
    return model, {k: v for k, v in saved.items()
                   if k in ("step", "model_config", "model_preset")}
