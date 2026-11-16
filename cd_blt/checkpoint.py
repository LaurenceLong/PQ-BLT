"""Strict DV13 loading, including the original P3 parameter names."""

from pathlib import Path


def resolve_model_config(saved):
    """Read metadata without importing torch or inspecting tensor values."""
    config = saved.get("model_config", {})
    weights = saved.get("model", saved)
    architecture = config.get("architecture")
    if architecture is not None and architecture != "dv13":
        raise ValueError("Checkpoint architecture is not DV13")
    mode = config.get("history_ablation")
    if mode is not None and mode != "progressive-768-q3":
        raise ValueError("Only original P3 checkpoints can be loaded as DV13")
    if not any(k.startswith("decoder.stages.") and ".q3_merge." in k for k in weights):
        raise ValueError("Checkpoint is missing P3 learned-fusion weights")
    if any(".q3_pool." in k for k in weights):
        raise ValueError("P3L pooling checkpoints are not DV13")
    # Recognize retired architecture identities without dropping trained weights.
    if int(config.get("token_mixing_layers", 0) or 0) != 0 or any(
        k.startswith("decoder.pre_token_mix.") for k in weights
    ):
        raise ValueError("Mixing checkpoints require their original frozen implementation; current DV13 has no mixing layer")
    return dict(split_probability=config.get("split_probability", 0.0),
                split_seed=config.get("split_seed", 2026111302))


def load_checkpoint(path):
    import torch
    from .model import DV13

    saved = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)
    config = resolve_model_config(saved)
    model = DV13(**config)
    model.load_state_dict(saved.get("model", saved), strict=True)
    return model, {k: v for k, v in saved.items()
                   if k in ("step", "model_config", "model_preset")}
