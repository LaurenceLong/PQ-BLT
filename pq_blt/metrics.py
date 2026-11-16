"""Delay scalar telemetry transfers; preserve Python aggregation order.

Only detached0d observations are retained. No loss/gradient/optimizer/RNG value
is deferred or recomputed. All copies and materialization remain in step timing.
"""

import torch


def scalar(model, value, integer=False):
    if model.training and getattr(model, "defer_training_metrics", False):
        return value.detach()
    return int(value) if integer else float(value.detach())


def materialize(records):
    slots = []

    def visit(container):
        iterator = (
            container.items() if isinstance(container, dict) else enumerate(container)
        )
        for key, value in iterator:
            if isinstance(value, torch.Tensor):
                slots.append(
                    (container, key, value.detach(), not value.is_floating_point())
                )
            elif isinstance(value, (dict, list)):
                visit(value)

    visit(records)
    if slots:
        # Promote toFP64 to preserve every FP32 observation before Python serial addition.
        values = (
            torch.stack([slot[2].to(torch.float64) for slot in slots]).cpu().tolist()
        )
        for (container, key, _, integer), value in zip(slots, values):
            container[key] = int(value) if integer else value
