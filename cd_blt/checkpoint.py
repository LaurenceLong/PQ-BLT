"""Strictly load model parameters and infer the configured mixing depth."""

from pathlib import Path


def load_checkpoint(path, token_mixing_layers=None):
    import torch
    from .model import CDBLT

    saved = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)
    weights = saved.get("model", saved)
    if token_mixing_layers is None:
        configured = saved.get("model_config", {}).get("token_mixing_layers")
        if configured is not None:
            token_mixing_layers = int(configured)
        elif any(k.startswith("decoder.pre_token_mix.read.") for k in weights):
            token_mixing_layers = 1
        else:
            indices = {
                int(k.split(".")[2])
                for k in weights
                if k.startswith("decoder.pre_token_mix.") and k.split(".")[2].isdigit()
            }
            token_mixing_layers = max(indices) + 1 if indices else 0
    model = CDBLT(token_mixing_layers=token_mixing_layers)
    model.load_state_dict(weights, strict=True)
    return model, {
        k: v for k, v in saved.items() if k in ("step", "model_config", "model_preset")
    }
