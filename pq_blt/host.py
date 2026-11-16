"""Fresh immutable CPU metadata copied on the current CUDA stream."""

import torch
from .settings import PINNED_METADATA


def configure_pinned_metadata(enabled):
    """Process-wide cost candidate; choose before creating a model."""
    global PINNED_METADATA
    PINNED_METADATA = bool(enabled)


def host_tensor(data, *, device, **kwargs):
    # The direct-pinned candidate is retained as an opt-in, not an established
    # speed improvement. Default allocation matches the successful P3 run.
    return torch.tensor(data, device="cpu",
                        pin_memory=PINNED_METADATA and torch.device(device).type == "cuda",
                        **kwargs).to(
        device=device, non_blocking=True
    )
