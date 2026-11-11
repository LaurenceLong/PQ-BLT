"""Fresh immutable CPU metadata copied on the current CUDA stream."""

import torch


def host_tensor(data, *, device, **kwargs):
    return torch.tensor(data, device="cpu", **kwargs).to(
        device=device, non_blocking=True
    )
