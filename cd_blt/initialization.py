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


def initialize_p3_decoder(stages):
    """Retain P3's seeded streams without constructing discarded ablations.

    Uniform offsets reproduce the default Linear constructor draws and the
    removed operators' initialization draws. These are CPU initialization
    buffers only, never trainable parameters or executable decoder branches.
    Numerical initialization parity still requires remote validation.
    """
    from torch import nn
    from .layers import initialize_linear

    with seeded(2026110901):
        for position, stage in enumerate(stages):
            advance_uniform([(512, 768), (256, 256)] * 2)
            advance_uniform([(256, 256), (256, 48), (2, 256), (256, 128)])
            initialize_linear(stage.differential.query)
            advance_uniform([(256, 48)])
            initialize_linear(stage.differential.mix)
            initialize_linear(stage.differential.output)
            pending = 768 - 48 * position
            if pending > 48:
                advance_uniform([(pending - 48, pending)])
    with seeded(2026111203):
        for stage in stages:
            advance_uniform([(256, 256)])
            initialize_linear(stage.differential.key_value)
    with seeded(2026111204):
        for stage in stages:
            advance_uniform([(512, 256), (256, 256)])
            initialize_linear(stage.post_read_up)
            nn.init.zeros_(stage.post_read_down.weight)
    with seeded(2026111501):
        for stage in stages:
            advance_uniform([(1536, 768), (768, 768), (256, 768)])
            initialize_linear(stage.q3_up)
            nn.init.zeros_(stage.q3_down.weight)
            with torch.no_grad():
                identity = torch.eye(256, dtype=stage.q3_merge.weight.dtype)
                stage.q3_merge.weight.copy_(torch.cat((identity,) * 3, dim=1) / 3)
