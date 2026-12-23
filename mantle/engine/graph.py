# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""A unit inside autograd.

run_unit runs a unit's module on its gathered weights. Autograd must not keep those: what it saves of them is replaced by a
token (pack_for), and when the backward pass asks for it the unit is gathered again (unpack). Outputs that one cheap kernel
reproduces from tensors that are kept anyway are not kept either (recomputable). The unit's parameters are the outputs of one
autograd node (_Gather); when its backward runs, all of their gradients exist, and the unit's flat gradient is handed to the
reduction.
"""
import time

import torch
import torch.nn.functional as F

from mantle import lora as _lora
from mantle.engine.counters import FLATS, pub_compute
from mantle.engine.gradients import direct_weight_grad, grad_flat, reduce
from mantle.engine.machine import COUNTS, FORWARD, STATE, dev, event
from mantle.engine.settings import PREFETCH, RECOMPUTE, TIME_PHASES
from mantle.engine.units import FIRST_BACKWARD, LORA, N_UNITS, units
from mantle.engine.weights import gathered, issue_gather, prefetch_bwd, release
from mantle.engine.workers import reducer


class _Gather(torch.autograd.Function):
    """Forward: unit u's parameters as views of its gathered buffer. Backward: hand_over."""

    @staticmethod
    def forward(ctx, idx, anchor):
        u = units[idx]
        buf = gathered(u, "fwd")
        u.buffer = FORWARD["buffer"] = buf.untyped_storage().data_ptr()
        FORWARD["unit"] = ctx.idx = idx
        # A parameter whose gradient was written straight into the flat gradient gets None from its consumers. With
        # materialization on, autograd would hand backward() a zero tensor of the weight's size for it, and hand_over would add
        # those zeros: a fill and an addition over every weight in every micro-batch.
        ctx.set_materialize_grads(False)
        frozen = tuple(buf[u.n_pad + off: u.n_pad + off + k].view(shape) for _, off, k, shape in u.frozen_layout)
        if frozen:
            ctx.mark_non_differentiable(*frozen)
        return tuple(buf[off: off + k].view(shape) for _, off, k, shape in u.layout) + frozen

    @staticmethod
    def backward(ctx, *grads):
        hand_over(units[ctx.idx], grads)
        return None, None


ANCHOR = torch.zeros((), device=dev, requires_grad=True)  # makes a node's backward run although none of its inputs needs a gradient


# ----------------------------------------------------------------------------------------------- activations that are not kept
# (engine.recompute) Of what a layer keeps per token, some tensors are the output of one elementwise kernel on tensors the graph
# keeps anyway: a norm's output (the norm keeps its input), the product before a projection (its factors are kept). The
# producer registers its output while the unit's forward runs; a node that saves the output, or a view of it, gets a token, and
# the backward pass computes it once more from the kept inputs and the re-gathered weight: the same kernel on the same bits,
# so the same values.
_outputs = {}  # while a unit's forward runs: storage pointer of a registered output -> (recipe, which output)
_alive = []  # those outputs, alive until the forward ends: a storage pointer cannot name another tensor meanwhile
_recipes, _made = {}, {}  # recipe -> (function, inputs, weights as tokens, other arguments), and its outputs once made again
_of_unit = {}  # unit -> its recipes
_next = {"recipe": 0}


def recomputable(ys, fn, srcs, weights=(), extra=()):
    """ys = fn(*srcs, *weights, *extra) (one tensor or a tuple) was just produced in the forward of the running unit, also from inside a
    Function's forward (where autograd is off: FORWARD["graph"] says whether the unit is differentiated). weights: those that
    are views of its gathered buffer are gathered again in the backward pass, any other is kept as it is."""
    if not RECOMPUTE or FORWARD["buffer"] is None or not FORWARD["graph"]:
        return
    recipe = _next["recipe"]
    _next["recipe"] += 1
    single = torch.is_tensor(ys)
    for i, y in enumerate((ys,) if single else ys):
        _outputs[y.untyped_storage().data_ptr()] = (recipe, None if single else i)
        _alive.append(y)
    tokens = tuple(_token("W", FORWARD["unit"], w) if w.untyped_storage().data_ptr() == FORWARD["buffer"] else w.detach() for w in weights)
    _recipes[recipe] = (fn, tuple(t.detach() for t in srcs), tokens, tuple(extra))
    _of_unit.setdefault(FORWARD["unit"], []).append(recipe)


def _token(kind, of, t):
    return kind, of, t.storage_offset(), tuple(t.shape), tuple(t.stride())


# ----------------------------------------------------------------------------------------------- what autograd saves
def pack_for(u):
    """The saved-tensor hook of unit u's forward."""
    def pack(t):
        if t.device == dev:
            ptr = t.untyped_storage().data_ptr()
            if u.buffer is not None and ptr == u.buffer:
                if u.kind == "head" and t.numel() <= 1 << 20:
                    # The output matrix is done with after the forward (_FusedHead); only the final norm's weight is read again.
                    # A copy of it, or the backward pass would begin with gathering the whole unit for these few numbers.
                    return t.clone()
                return _token("W", u.idx, t)
            made = _outputs.get(ptr)
            if made is not None:
                COUNTS["tokens"] += 1
                return _token("R", made, t)
        return t
    return pack


def unpack(x):
    if not (isinstance(x, tuple) and len(x) == 5 and x[0] in ("W", "R")):
        return x
    kind, of, offset, shape, stride = x
    if kind == "W":
        return gathered(units[of], "bwd").as_strided(shape, stride, offset)
    recipe, which = of
    y = _made.get(recipe)
    if y is None:
        fn, srcs, tokens, extra = _recipes[recipe]
        with torch.no_grad():
            y = fn(*srcs, *(unpack(w) for w in tokens), *extra)
        _made[recipe] = y
        COUNTS["recomputed"] += 1
    return (y if which is None else y[which]).as_strided(shape, stride, offset)


def pre_backward_hook(u):
    def hook(grad):
        for j in range(0, PREFETCH + 1):
            prefetch_bwd(u.idx - j)
    return hook


# ----------------------------------------------------------------------------------------------- linear layers
class _FlatLinear(torch.autograd.Function):
    """F.linear(x, weight[, bias]) whose weight gradient goes through direct_weight_grad."""

    @staticmethod
    def forward(ctx, x, weight, bias=None):
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        g2, x2 = g.reshape(-1, g.shape[-1]), x.reshape(-1, x.shape[-1])
        gx = (g2 @ weight).view(x.shape) if ctx.needs_input_grad[0] else None
        gb = g2.sum(0) if ctx.needs_input_grad[2] else None
        if direct_weight_grad(weight, g2.t(), x2):
            return gx, None, gb
        return gx, g2.t() @ x2, gb


def linear(x, w, bias=None):
    """x @ w^T [+ bias], the matrix product of a layer."""
    if FORWARD["buffer"] is not None and w.requires_grad and x.dtype == w.dtype and w.untyped_storage().data_ptr() == FORWARD["buffer"]:
        return _FlatLinear.apply(x, w, bias)
    return F.linear(x, w, bias)


# ----------------------------------------------------------------------------------------------- the unit
def hand_over(u, grads):
    """All gradients of unit u's parameters exist: complete its flat gradient and pass it on. grads: those that were not written
    there directly."""
    flat, filled = grad_flat(u), u.flat_filled
    seq, start = u.flat_seq, u.flat_at
    u.flat_at = u.flat_filled = None
    for (_, off, k, _), g in zip(u.layout, grads):
        if g is None:
            if off not in filled:
                flat[off: off + k].zero_()
        elif off in filled:
            flat[off: off + k].add_(g.reshape(-1))
        else:
            flat[off: off + k].copy_(g.reshape(-1))
    if u.n_pad > u.n:
        flat[u.n:].zero_()
    backward_done(u)
    done = event()
    pub_compute.put(done, FLATS, seq + 1)
    reducer.submit(reduce, u, seq, start, done, STATE["step"] if STATE["last_micro"] else 0)


def backward_done(u):
    """Nothing reads the unit's weights or kept activations any more in this micro-batch."""
    for recipe in _of_unit.pop(u.idx, ()):
        _recipes.pop(recipe, None)
        _made.pop(recipe, None)
    release(u, "bwd")


LAUNCHED_AT = {}  # time_phases: when the step's first forward pass had launched each unit


def run_unit(u, *args, **kwargs):
    """The output of unit u's module; the next units' gathers are on their way when this returns."""
    if u.kind == "layer" and u.idx < FIRST_BACKWARD:  # below the first trained layer: no graph, nothing kept for a backward
        with torch.no_grad():
            y = _run_unit(u, *args, **kwargs)
    else:
        y = _run_unit(u, *args, **kwargs)
    if TIME_PHASES and STATE["micro"] == 0:
        LAUNCHED_AT[u.idx] = time.time()
    return y


def _run_unit(u, *args, **kwargs):
    with torch.autograd.graph.saved_tensors_hooks(pack_for(u), unpack):
        FORWARD["graph"] = torch.is_grad_enabled()
        params = _Gather.apply(u.idx, ANCHOR)
        for j in range(1, PREFETCH + 1):
            if u.idx + j < N_UNITS:
                issue_gather(units[u.idx + j], "fwd")
        y = torch.func.functional_call(u.module, dict(zip(u.names, params)), args, kwargs, strict=True)
    u.buffer = FORWARD["buffer"] = None
    if LORA is not None:
        _lora.flush()
    _outputs.clear()
    _alive.clear()
    release(u, "fwd")
    if y.requires_grad and u.kind != "head":
        y.register_hook(pre_backward_hook(u))
    return y
