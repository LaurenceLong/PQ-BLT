"""Stable per-document discounted suffixes on the current CUDA stream."""

from itertools import accumulate

import torch
import triton
import triton.language as tl

from .host import host_tensor


@triton.jit
def compose_prefix(left_value, left_discount, right_value, right_discount):
    return right_value + right_discount * left_value, left_discount * right_discount


@triton.jit
def suffix_kernel(
    values, output, offsets, width, gamma: tl.constexpr, size: tl.constexpr
):
    doc = tl.program_id(0)
    field = tl.program_id(1)
    start = tl.load(offsets + doc)
    end = tl.load(offsets + doc + 1)
    # Scan forward over reversed document bytes to accumulate a causal suffix.
    position = end - 1 - tl.arange(0, size)
    valid = position >= start
    payload = tl.load(values + field * width + position, valid, 0).to(tl.float64)
    discount = tl.full((size,), gamma, tl.float64)
    tail, _ = tl.associative_scan((payload, discount), 0, compose_prefix)
    tl.store(output + field * width + position, tail, valid)


def discounted_tails(fields, lengths, gamma):
    offsets = host_tensor(
        [0, *accumulate(lengths)], device=fields.device, dtype=torch.int32
    )
    output = torch.empty_like(fields, dtype=torch.float64)
    size = triton.next_power_of_2(max(lengths))
    suffix_kernel[(len(lengths), fields.size(0))](
        fields,
        output,
        offsets,
        fields.size(1),
        gamma,
        size,
        num_warps=4 if size <= 2048 else 16,
        enable_fp_fusion=False,
    )
    return output
