"""BPE Guided length rewards over the complete legal D window."""

import torch

from .host import host_tensor
from .native_bpe_boundaries import token_ends


def linear_reward(payloads, offsets, endpoints):
    """Return linear BPE rewards for each candidate in a packed batch.

    Endpoint indices are zero-based and are clamped within their documents.
    Token ends are exclusive. In particular, a BPE knot beyond the candidate
    cap retains its true length for interpolation.
    """
    ends = [offset + end for offset, payload in zip(offsets, payloads)
            for end in token_ends(payload)]
    cuts = host_tensor(ends, device=endpoints.device, dtype=torch.long)
    positions = torch.arange(offsets[-1], device=endpoints.device)
    token = torch.searchsorted(cuts, positions, right=True)
    right = token[endpoints]
    rank = right - token[:, None] + 1
    first = rank == 1
    left = torch.where(first, positions[:, None] + 1, cuts[(right - 1).clamp_min(0)])
    width = cuts[right] - left
    low = torch.where(first, 0.0, (rank - 1).clamp_min(1).float().reciprocal())
    high = rank.float().reciprocal()
    fraction = torch.where(width == 0, 1.0, (endpoints + 1 - left).float() / width.clamp_min(1))
    return low + fraction * (high - low)
