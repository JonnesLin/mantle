# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Gradients on their way out.

A unit's backward pass writes its weight gradients into one flat vector in a ring (grad_flat); most of them are written there
by the matrix product itself (direct_dst), so they are never copied. As soon as the vector is complete, every GPU of the
group takes its part of everybody's and adds them up in fp32 (reduce, on the worker reducer, while the backward pass goes on);
after the step's last micro-batch the sums of the groups are added (cross.py). Then the unit's gradient is final, and its
update can start (update.gradient_ready) long before the backward pass is over.
"""
import time

import torch

from mantle.engine.counters import FLATS, FLATS_READ, pub_reduce, wait_for
from mantle.engine.cross import PIECE, begin_exchange, places, receive_sums, send_sums, sum_slot
from mantle.engine.group import RING, THEIRS, Ring, sum_into
from mantle.engine.machine import BACKWARD_BUFFERS, COUNTS, DTYPE, WAITED, dev, event, my_group, n_groups, peers, place, rank, s_reduce, twins, wait
from mantle.engine.settings import EVERY_MICRO
from mantle.engine.units import units
from mantle.engine.update import gradient_ready
from mantle.engine.workers import reducer, sums_in


# ----------------------------------------------------------------------------------------------- into the flat vector
def _wait_read(seq):
    t = time.time()
    for p in peers + [rank]:
        wait_for(p, FLATS_READ, seq + 1, "a flat gradient to be read")
    WAITED["ring"] += time.time() - t


ring = Ring(RING.numel(), _wait_read)


def grad_flat(u):
    """The flat gradient of the unit whose backward runs."""
    if u.flat_at is None:
        u.flat_seq, u.flat_at = ring.alloc(u.n_pad)
        u.flat_filled = set()
    return RING[u.flat_at: u.flat_at + u.n_pad]


def direct_dst(weight, span=1):
    """Where the gradient of `weight` (a parameter with two or more dimensions restored from a unit's backward gather) lives in that
    unit's flat gradient: a tensor of the weight's shape for the caller to fill (it counts as written from now on). span > 1
    (2-D only): of `weight` and the span - 1 parameters behind it in the unit's layout, all of its shape, their rows stacked.
    None when it does not apply (the caller then returns the gradient to autograd)."""
    if weight.dim() < 2 or weight.dtype != DTYPE or (span > 1 and weight.dim() != 2):
        return None
    idx = BACKWARD_BUFFERS.get(weight.untyped_storage().data_ptr())
    if idx is None:
        return None
    u, off, k = units[idx], weight.storage_offset(), weight.numel()
    offs = [off + j * k for j in range(span)]
    if any(u.by_off.get(o) != (k, tuple(weight.shape)) or (u.flat_filled is not None and o in u.flat_filled) for o in offs):
        return None
    flat = grad_flat(u)
    u.flat_filled.update(offs)
    COUNTS["direct"] += span
    if weight.dim() != 2:
        return flat[off: off + k].view(weight.shape)
    return flat[off: off + span * k].view(span * weight.shape[0], weight.shape[1])


def direct_weight_grad(weight, a, b, alpha=1.0, span=1):
    """The gradient alpha * a @ b of `weight` written straight into its unit's flat gradient (direct_dst). False when it does not
    apply."""
    if a.dtype != DTYPE or b.dtype != DTYPE:
        return False
    dst = direct_dst(weight, span)
    if dst is None:
        return False
    if alpha == 1.0:
        torch.mm(a, b, out=dst)
    else:
        dst.addmm_(a, b, beta=0, alpha=alpha)  # beta 0: what dst held is ignored
    return True


# ----------------------------------------------------------------------------------------------- the sums
_PULLED = [torch.empty(PIECE, dtype=DTYPE, device=dev) for _ in peers]  # pieces of the peers' gradients (cross.py: why once)


def reduce(u, seq, start, done, last, local=None):
    """On worker reducer: this rank's part of a unit's gradient of one micro-batch, summed over the group, into the unit's sums (u.grad:
    the slice this rank updates; u.grad_twins: those of the twins, or with exchange=micro straight on their way there). After the
    step's last micro-batch (last: the step's number, else 0) also the exchange with the twins.

    seq, start: the flat gradient's number and place in the rings, the same on every GPU of the group; it is complete at the
    event `done`. local: the group's sum is there already, in this tensor (an expert unit: nothing in the ring to pull)."""
    for p in peers if local is None else ():
        wait_for(p, FLATS, seq + 1, "a flat gradient")
    wait(s_reduce, done)
    wait(s_reduce, u.updated)  # the last update has emptied the sums
    at_once, sums = EVERY_MICRO and bool(twins), []
    if at_once:
        if u.exchange is not None:  # the previous micro-batch's exchange, which adds into the same sums
            wait(s_reduce, u.exchange.result())
        j = begin_exchange()
    a = 0 if local is not None else start + place * u.shard_len
    for g in range(n_groups):  # the slice of the shard that group g updates
        if g == my_group:
            acc = u.grad
        elif at_once:
            acc = None
        else:
            acc = u.grad_twins[(g - (g > my_group)) * u.slice_len: (g - (g > my_group) + 1) * u.slice_len]
        for b in range(0, u.slice_len, PIECE):  # in pieces: the head's and the embedding's slices are large
            n = min(PIECE, u.slice_len - b)
            c = a + g * u.slice_len + b
            if local is not None:
                srcs = [local[c: c + n]]
            else:
                tmps = [t[:n] for t in _PULLED]
                reducer.pull([(tmp, p, THEIRS[p]["ring"][c: c + n]) for tmp, p in zip(tmps, peers)])
                srcs = [RING[c: c + n]] + tmps
            if acc is not None:
                sum_into(acc[b: b + n], srcs)
            else:
                t, k = sum_slot(n, s_reduce)
                sum_into(t, srcs, add=False)
                sums.append((u.shard_at + g * u.slice_len + b, t, k))
    summed = event(s_reduce)
    if local is None:
        pub_reduce.put(summed, FLATS_READ, seq + 1)
    if at_once:
        send_sums(j, summed, sums)
        u.exchange = sums_in.submit(_receive, u, j, summed, last)
        return
    if not last:
        return
    if twins:
        j = begin_exchange()
        u.sums_sent = send_sums(j, summed, [(at, u.grad_twins[t: t + u.slice_len]) for at, t in places(u)])
        u.grad_final = receive_sums(u, j, summed)
    else:
        u.grad_final = summed
    gradient_ready(u, last)


def _receive(u, j, summed, last):
    """On worker sums_in (exchange=micro)."""
    done = receive_sums(u, j, summed)
    if last:
        u.grad_final = done
        gradient_ready(u, last)
    return done
