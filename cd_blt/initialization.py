"""Deterministic initialization streams.

Component seeds and random-draw offsets define a reproducible initialization
schedule. Draw shapes and order matter because the random generator advances
for each draw; offset buffers are temporary and do not become model parameters.
"""

from contextlib import contextmanager
import torch


@contextmanager
def seeded(seed):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        yield


def advance_uniform(shapes):
    for shape in shapes:
        torch.empty(shape).uniform_(0, 1)


def projection_offset():
    advance_uniform([(48, 8), (48, 8)])
    for _ in range(2):
        advance_uniform([(768, 768)] * 6)


def decoder_offset():
    shapes = [(256, 768), (8, 256), (256, 94), (1, 256)]
    advance_uniform(shapes + shapes)
    torch.empty(16, 256).normal_(0, 0.01)
    advance_uniform([(256, 2)])


def make_lm_head():
    """Initialize the shared readout from its deterministic random substream."""
    from nanochat.gpt import Linear
    from torch import nn
    from .config import LM_VOCAB

    with seeded(20261124):
        decoder_offset()
        shapes = [(768, 256), (256, 256), (512, 256), (256, 512)]
        for _ in range(3):
            advance_uniform(shapes)
            advance_uniform(shapes)
        torch.empty(32, 256).normal_(0, 0.01)
        torch.empty(256).normal_(0, 0.1)
        advance_uniform([(256, 2)])
        head = Linear(256, LM_VOCAB, bias=False)
        nn.init.normal_(head.weight, std=0.001)
    return head
