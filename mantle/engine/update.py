# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The update: AdamW on the slices that this rank owns, as early as it can be.

A unit's gradient is final long before the backward pass is over, but whether it will be clipped is only known when every
unit's is. So (engine.update = speculative) the new weights are computed at once as if the step will not be clipped, rounded,
and sent on their way, while master weights, moments and gradient stay as they are (speculate). Once the norm is known and
below the threshold, these weights are the step's: the next forward pass has begun with them already, and the optimizer's
state follows behind it (keep_all). If not, everything is done again with the real coefficient (update_all). Either way the
result is AdamW with exact global clipping. Speculation pauses after a step that was clipped. (Leaving clipping out is no
alternative: a first step's gradient that is hundreds of times too large then sits in the second moment for a hundred steps.)
"""
import time

import torch

from mantle.engine import cross
from mantle.engine.counters import WEIGHTS, pub_weights_in
from mantle.engine.load import MOMENTS_SINCE
from mantle.engine.machine import STATE, WIDE, dev, event, s_update, s_weights_in, use_stream, wait
from mantle.engine.settings import BETAS, CUDA, EPS, SPECULATE, TIME_PHASES, knob
from mantle.engine.units import ALL, TIED, TIED_LEN, TRAINED, units
from mantle.engine.workers import updater, weights_in

if CUDA:
    from mantle.kernels.common import adamw_step

ALWAYS = knob("always_speculate")  # tests
SPECULATION = {"on": SPECULATE and ALWAYS, "tried": 0, "kept": 0}  # on: the running step speculates
ONE = torch.ones((), dtype=WIDE, device=dev)
# Device scalars that kernels queued on other streams read after the function that made them has returned: the clip coefficient
# of the latest update and the gradient scale of the latest step. As locals they would be freed and their memory handed to the
# next allocation. Held here until their successors exist, by which time every unit of that update has been gathered again;
# "prev" keeps the scale of the step before, whose state updates may still be queued when the next step begins.
HELD = {"clip": None, "scale": ONE, "prev": None}
NORMS = torch.zeros(len(ALL), dtype=WIDE, device=dev)  # of every unit's gradient on this rank's slice
TIED_NORM = {"norm": None}  # the same of the tied tensor's (tie_grads)
TIMED = []  # time_phases: the update's first and last moment on the GPU
# Which units' speculative weights wait until the step is decided before they cross to the twins. In the last backward pass the
# link has to carry the gradients, and with the new weights on top (as much again) it cannot keep up: the gradients fall
# behind, and the step ends with waiting for them. The upper layers' weights are the first to be ready and the last to be
# needed, half of the next forward pass later, while the link has nothing else to do. The lowest layers' go at once: the next
# step starts with them.
LATE_FROM = knob("late_from")
for _u in ALL:
    _u.norm = NORMS[_u.idx]
    _u.late = _u.layer >= LATE_FROM if _u.layer is not None else _u.kind == "head" and not TIED


def _reference(p, g, m, v, wd, t, lr):
    """The formulas of kernels.common.adamw_step as plain tensor operations (CPU)."""
    p.mul_(1 - lr * wd)
    m.lerp_(g, 1 - BETAS[0])
    v.mul_(BETAS[1]).addcmul_(g, g, value=1 - BETAS[1])
    denom = (v / (1 - BETAS[1] ** t)).sqrt_().add_(EPS)
    p.addcdiv_(m, denom, value=-lr / (1 - BETAS[0] ** t))


def adamw(u, clip, step, lr, mode="full"):
    """The update of step `step` on this rank's slice of unit u with the gradient clip * u.grad (clip: a 0-d tensor on the device).
    full: master weights, moments, the rounded weights (u.mine), and the gradient's sum emptied. dry: u.mine alone, all else
    stays. state: all but u.mine."""
    t = step - MOMENTS_SINCE
    for a, b, wd in u.runs:  # one run per stretch of equal weight decay
        p, g, m, v, w = (x[a:b] for x in (u.master, u.grad, u.m, u.v, u.mine))
        if CUDA:
            adamw_step(p, g, m, v, w, clip, t, lr, BETAS, EPS, wd, mode=mode)
            continue
        if mode == "dry":
            p, m, v = p.clone(), m.clone(), v.clone()
        _reference(p, g * clip, m, v, wd, t, lr)
        if mode != "state":
            w.copy_(p)
        if mode != "dry":
            g.zero_()


def tie_grads():
    """TIED: both units' sums of the tied tensor's gradient get the sum of the two (the gradient of the one tensor). Leaves the norm
    of that on this rank's slice in TIED_NORM: the units' norms count it twice."""
    ge, gh = units[0].grad[:TIED_LEN], units[-1].grad[:TIED_LEN]
    ge.add_(gh)
    gh.copy_(ge)
    TIED_NORM["norm"] = torch.linalg.vector_norm(ge)


# ----------------------------------------------------------------------------------------------- inside the backward pass
def gradient_ready(u, step):
    """On worker reducer (sums_in with exchange=micro): the unit's gradient of step `step` is final."""
    if not SPECULATION["on"]:
        return
    if TIED and u.kind in ("embed", "head"):
        # The head's gradient is the first of the backward and the embedding's the last: the pair is updated when the
        # embedding's is there (both on the same worker, in this order).
        if u.kind == "head":
            return
        with use_stream(s_update):
            wait(s_update, units[0].grad_final)
            wait(s_update, units[-1].grad_final)
            tie_grads()
        speculate(units[-1], step)
    speculate(u, step)


def speculate(u, step):
    """The weights (version 2 step - 1) that the update makes if the step is not clipped."""
    with use_stream(s_update):
        wait(s_update, u.grad_final)
        torch.linalg.vector_norm(u.grad, out=u.norm)
        adamw(u, HELD["scale"], step, STATE["lr"], "dry")
        u.speculated = event(s_update)
    if not u.late:  # else keep_all sends them on
        cross.publish(u, u.speculated, 2 * step - 1)


# ----------------------------------------------------------------------------------------------- after the norm
# Launched by the worker updater: for a model of 122 units that is 6 to 10 ms of host time, in which the main thread already
# launches the next step's first forward pass. What the tasks need of the step is passed to them: the next one changes it.
def _emptied(u):
    """(on stream s_update) The sums of the slices that the twins update are empty too: everything is ready for new gradients."""
    if u.grad_twins is not None:
        u.grad_twins.zero_()
    u.updated = event(s_update)


def keep_all(step, scale, lr):
    """The speculation holds. New weights that have not crossed yet are sent, then every unit's state follows. It is needed by the next
    backward pass, and the main thread is launching the next forward's first layers right now: the updates are launched with
    pauses between them, not in one go, in which the two threads would take turns."""
    for u in TRAINED:
        if u.late:
            cross.publish(u, u.speculated, 2 * step - 1)
    for u in TRAINED:
        with use_stream(s_update):
            wait(s_update, u.sums_sent)
            adamw(u, scale, step, lr, "state")
            _emptied(u)
        # the weights are at version 2 step too: behind the arrival of the twins' slices
        weights_in.submit(lambda u=u: pub_weights_in.put(event(s_weights_in), WEIGHTS + u.idx, 2 * step))
        if CUDA:
            time.sleep(2e-4)


def update_all(step, clip, lr, after):
    """Every unit's update with clip coefficient `clip`, once the event `after` (the norm) has happened. In forward order: the
    next step's forward pass, which starts at once, only waits for the unit it is about to gather."""
    wait(s_update, after)
    if TIME_PHASES and CUDA:
        TIMED[:] = [torch.cuda.Event(enable_timing=True)]
        TIMED[0].record(s_update)
    for u in TRAINED:
        with use_stream(s_update):
            wait(s_update, u.grad_final)
            wait(s_update, u.sums_sent)  # grad_twins is emptied below: it must have been sent
            adamw(u, clip, step, lr)
            _emptied(u)
        cross.publish(u, u.updated, 2 * step)
    if TIME_PHASES and CUDA:
        TIMED.append(torch.cuda.Event(enable_timing=True))
        TIMED[1].record(s_update)


def settle():
    """This thread goes on when the updates of the last step have been launched (their kernels may still be running)."""
    updater.drain()
