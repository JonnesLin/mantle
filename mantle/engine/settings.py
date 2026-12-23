# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The run's configuration, and what follows from it alone. The knobs are described in mantle/knobs.py."""
import os

# Hardware queues (read by the driver when CUDA starts; a caller's own setting stays). A stream with work queued behind a
# wait occupies one, and when all are taken, unrelated work waits as well: with the default of 8 the compute stream stands
# still as soon as 7 or 8 other streams wait, and this program has about twenty (gathers, reductions, transfers between the
# groups, the experts' token rows). The copy queues keep the default number: with more of them every cudaMalloc takes longer.
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
os.environ.setdefault("CUDA_DEVICE_MAX_COPY_CONNECTIONS", "8")

import math
import sys
from pathlib import Path

from mantle import knobs, models
from mantle.config import rank_config

CFG = rank_config()  # the run's resolved configuration (config.py)
knobs.check(CFG.get("engine"))


def knob(name):
    return knobs.value(name, CFG.get("engine"))


out = Path(CFG["out"])
MODEL_PATH = CFG["model"]["path"]
FAMILY = models.family(CFG["model"])  # what kind of model it is (models/)
CUDA = CFG["launch"]["device"] == "cuda"
GROUP_SIZE = knob("group_size")
if GROUP_SIZE == "auto":
    raise SystemExit("mantle: engine.group_size is still auto; `mantle train` finds it, a program that starts the ranks itself sets it")
MICRO_TOKENS = 0 if knob("micro_tokens") == "auto" else knob("micro_tokens")  # 0: memory.resolve_micro decides
PREFETCH = knob("prefetch")
IN_FLIGHT = knob("in_flight") or PREFETCH + 1
assert IN_FLIGHT > PREFETCH, "a prefetched gather may wait for a release only the main thread can issue"
RECOMPUTE = knob("recompute")
EVERY_MICRO = knob("exchange") == "micro"
# Moments in bf16: the update itself still runs in fp32. Halves AdamW's state on the GPUs. An approximation: bf16 resolves
# relative changes of 0.4%, fine for betas of (0.9, 0.95) (10% and 5% per step), but with beta2 = 0.999 the second moment
# would stop moving.
MOMENTS = knob("moments")
SPECULATE = knob("update") == "speculative"  # update.py
TIME_PHASES = knob("time_phases")

_optim = CFG["optim"]
BETAS, WEIGHT_DECAY, EPS = tuple(float(b) for b in _optim["betas"]), float(_optim["weight_decay"]), float(_optim["eps"])
CLIP = float(_optim["clip"]) if _optim["clip"] else math.inf  # global gradient norm; 0 / null: no clipping
DECAY_1D = bool(_optim.get("decay_1d", False))

# The main thread hands work to the worker and publisher threads thousands of times per step; with CPython's default switch
# interval of 5 ms a thread that becomes runnable can wait that long for the interpreter.
sys.setswitchinterval(50e-6)
