# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The learning rate: a linear warm-up, then constant, linear or cosine down to min_lr_ratio * lr."""
import math


def lr_at(step, optim, total_steps):
    """Of optimizer step `step` (from 1). The warm-up reaches optim["lr"] at step warmup_steps; the decay runs from there to total_steps."""
    base, warm, kind, floor = float(optim["lr"]), int(optim["warmup_steps"]), optim["schedule"], float(optim["min_lr_ratio"])
    if step <= warm:
        return base * step / warm
    if kind == "constant":
        return base
    p = min(1.0, (step - warm) / max(1, total_steps - warm))
    if kind == "linear":
        return base * (1.0 - (1.0 - floor) * p)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * p)))
