# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Deliberate errors (engine.plant=plants:<name>): the comparisons have to notice them. Each is a change to the engine of a rank before its
first step."""
import torch


def no_exchange(rt):
    """Every group trains on its own gradients: the twins' sums are read, and thrown away."""
    from mantle.engine import cross

    right = cross.sum_into
    cross.sum_into = lambda dst, srcs, add=True: right(dst, [torch.zeros_like(t) for t in srcs], add)


def recomputation(rt):
    """What the backward pass computes again is off by a thousandth."""
    from mantle.engine import graph

    right = graph.recomputable

    def wrong(ys, fn, srcs, weights=(), extra=()):
        def off(*args):
            y = fn(*args)
            return y * 1.001 if torch.is_tensor(y) else tuple(t * 1.001 for t in y)
        right(ys, off, srcs, weights, extra)
    rt.recomputable = wrong


def no_router_gradient(rt):
    """The routers learn nothing."""
    from mantle.models import moe

    right = moe._Experts.backward
    moe._Experts.backward = staticmethod(lambda ctx, g: (lambda r: (r[0], None, *r[2:]))(right(ctx, g)))


def experts_without_tokens(rt):
    """An expert that no token goes to keeps what the flat gradient held before."""
    from mantle.kernels import operators

    right = operators.grouped_weight

    def wrong(a, b, sec, out=None):
        res = right(a, b, sec, out)
        for e in range(res.shape[0]):
            if sec[e + 1] == sec[e]:
                res[e] = 1e-3
        return res
    operators.grouped_weight = wrong


def an_owners_rows(rt):
    """Expert parallelism: the down projections' gradient is lost."""
    from mantle.kernels import operators

    right = operators.act_backward2

    def wrong(*args):
        dgu, hw, dw = right(*args)
        return dgu, hw * 0, dw
    operators.act_backward2 = wrong


def update_before_the_exchange(rt):
    """The speculative update does not wait for the twins' sums."""
    from mantle.engine import gradients

    right, receive = gradients.gradient_ready, gradients.receive_sums
    gradients.receive_sums = lambda u, j, ready: (right(u, rt.STATE["step"]), receive(u, j, ready))[1]
    gradients.gradient_ready = lambda u, step: None


def a_rank_that_stops(rt):
    """Rank 1 never hands a gradient to the group."""
    import time

    if rt.rank == 1:
        from mantle.engine import graph

        graph.hand_over = lambda u, grads: time.sleep(1000)
