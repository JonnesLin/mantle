# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Weights on their way in.

A unit's weights are put together from the group's shards right before it runs and dropped right after, for the forward and
again for the backward pass; only 1/GROUP_SIZE of the model stays on a GPU. The worker `gatherer` does that a few units ahead
of the computation (engine.prefetch), so that in the ordinary case they are there when the unit's turn comes.
"""
import queue
import time

import torch

from mantle.engine.counters import WEIGHTS, wait_for
from mantle.engine.group import THEIRS, sum_into
from mantle.engine.machine import BACKWARD_BUFFERS, DTYPE, STATE, WAITED, compute, dev, event, hold, my_group, peers, place, rank, s_gather, wait
from mantle.engine.settings import GROUP_SIZE, IN_FLIGHT, PREFETCH, TIME_PHASES
from mantle.engine.units import FIRST_BACKWARD, N_UNITS, units
from mantle.engine.workers import gatherer

# Gathered weights live in a fixed set of buffers: IN_FLIGHT of a layer's size and one of the largest unit's size (embedding and
# head are never gathered at the same time). This keeps the CPU from running units ahead of the GPU, and the gathers never call
# the allocator, which near the device's limit would move memory between the streams' pools in every step.
RELEASED = queue.SimpleQueue()  # (compute-stream event after a gathered buffer's last reader, the buffer), in the order they were gathered
assert sum(u.kind != "layer" for u in units) == 2
_size = lambda big: max(u.n_pad + u.n_frozen_pad for u in units if (u.kind != "layer") == big)
FREE = {False: [torch.empty(_size(False), dtype=DTYPE, device=dev) for _ in range(IN_FLIGHT)],
        True: [torch.empty(_size(True), dtype=DTYPE, device=dev)]}
_BIG = {id(b) for b in FREE[True]}
READY_AT = {}  # time_phases: when the step's first forward pass had each unit's weights


def gather(u, version, base=None):
    """On worker gatherer: unit u's weights at `version` in one buffer, the trainable flat vector and then the frozen one. Returns
    (buffer, the event after which it is complete, the pool's buffer). base: a buffer of the caller's instead of the pool's."""
    for p in peers + [rank]:  # every shard of the group, this rank's included, is at that version
        wait_for(p, WEIGHTS + u.idx, version, f"weights[{u.idx}]")
    big = u.kind != "layer"
    while base is None and not FREE[big]:  # the oldest released buffer, once the GPU has finished with it
        e, old = RELEASED.get()
        hold(e)
        FREE[id(old) in _BIG].append(old)
    if base is None:
        base = FREE[big].pop()
    buf = base[:u.n_pad + u.n_frozen_pad]
    n, nf, f0 = u.shard_len, u.frozen_len, u.n_pad
    pairs = []
    for q in range(GROUP_SIZE):
        p = my_group * GROUP_SIZE + q
        if q != place and n:
            pairs.append((buf[q * n:(q + 1) * n], p, THEIRS[p]["shard"][u.shard_at: u.shard_at + n]))
        if q != place and nf:
            pairs.append((buf[f0 + q * nf: f0 + (q + 1) * nf], p, THEIRS[p]["frozen"][u.frozen_at: u.frozen_at + nf]))
    gatherer.pull(pairs)
    # (a kernel: copies inside the GPU, too, take turns at the copy engines with the transfers between the groups)
    if n:
        sum_into(buf[place * n:(place + 1) * n], [u.shard], add=False)
    if nf:
        sum_into(buf[f0 + place * nf: f0 + (place + 1) * nf], [u.frozen], add=False)
    return buf, event(s_gather), base


def issue_gather(u, slot):
    """slot: fwd, bwd, or exp (state.iter_params)."""
    if getattr(u, slot) is None:
        setattr(u, slot, gatherer.submit(gather, u, STATE["version"]))


def gathered(u, slot):
    """The unit's buffer; the compute stream goes on when it is complete."""
    issue_gather(u, slot)
    fut = getattr(u, slot)
    if not fut.done():
        t = time.time()
        fut.result()
        WAITED["gather"] += time.time() - t
    buf, ev, _ = fut.result()
    wait(compute, ev)
    if TIME_PHASES and slot == "fwd" and STATE["micro"] == 0:
        READY_AT[u.idx] = time.time()
    if slot == "bwd":
        BACKWARD_BUFFERS[buf.untyped_storage().data_ptr()] = u.idx
    return buf


def release(u, slot):
    """The computation queued so far is the last to read the unit's buffer."""
    fut = getattr(u, slot)
    if fut is not None:
        if slot == "bwd":
            BACKWARD_BUFFERS.pop(fut.result()[0].untyped_storage().data_ptr(), None)
        setattr(u, slot, None)
        RELEASED.put((event(), fut.result()[2]))


def first_gathers():
    """The first units of the next forward pass, now."""
    for j in range(PREFETCH + 1):
        issue_gather(units[j], "fwd")


def prefetch_bwd(i):
    if FIRST_BACKWARD <= i < N_UNITS and units[i].kind == "layer":
        issue_gather(units[i], "bwd")
