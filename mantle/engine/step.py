# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One optimizer step.

    step_begin    counters and statistics
    step_micros   forward and backward passes. The units' gathers, reductions and speculative updates ride on them
    step_end      the global norm, and with it the decision about the updates; the next step's first gathers
"""
import json
import math
import time

import torch
import torch.distributed as dist

from mantle.engine.counters import share
from mantle.engine.graph import backward_done, run_unit
from mantle.engine.loss import LOSS, STATS
from mantle.engine.machine import STATE, WAITED, WIDE, compute, dev, event, rank, wait
from mantle.engine.memory import ARENA, make_arena
from mantle.engine.settings import CLIP, CUDA, EVERY_MICRO, FAMILY, PREFETCH, SPECULATE, knob
from mantle.engine.staging import read_back, upload
from mantle.engine.units import ENGINE, N_UNITS, TIED, TRAINED, units
from mantle.engine.update import ALWAYS, HELD, NORMS, ONE, SPECULATION, TIED_NORM, keep_all, settle, tie_grads, update_all
from mantle.engine.watch import GC, freeze_garbage, phases, trace, watchdog
from mantle.engine.weights import first_gathers, issue_gather, prefetch_bwd, release
from mantle.engine.workers import reducer, updater

STEP = {}  # the running step (step_begin .. step_end)
DONE = {"steps": 0}  # steps of this process (a resumed run starts at 0 again)
# Set by this rank's loop before a step; every rank sees the same answers after it (stop: the run ends with this step; save: a
# checkpoint is due).
ASK = {"stop": False, "save": False}

# ----------------------------------------------------------------------------------------------- micro-batches
INPUTS = {"now": None, "next": None}  # micro-batches on the device: the running step_micros call's; stage's


def micro_inputs(seqs, labels, refs=None):
    """Conversations (token ids, labels, reference log-probabilities per token) as one packed row on the device."""
    ref = None if refs is None else upload(torch.cat(refs).to(torch.float32 if CUDA else WIDE))
    return upload(torch.cat(seqs))[None], upload(torch.cat(labels)), ref, FAMILY.row(ENGINE, [len(s) for s in seqs])


def stage(micros):
    """The micro-batches of the next step_micros call, to the device ahead of time: called when the last backward pass of a step has
    been launched, it takes some milliseconds off the time between two steps."""
    INPUTS["next"] = micros, [micro_inputs(m[0], m[1], m[3] if len(m) > 3 else None) for m in micros]


def forward_micro(inputs, scale):
    """A micro-batch (micro_inputs) through all units: scale * summed token loss."""
    ids, labels, ref, row = inputs
    assert (ref is None) == (LOSS["mode"] == "ce"), "loss mode pg_k1 needs reference log-probabilities, ce takes none"
    return FAMILY.forward(run_unit, units, ids, row, (labels, scale, ref))


def eval_micro(seqs, labels, refs=None):
    """Summed token loss over the target tokens of one micro-batch at the current weights, without gradients (a 0-d tensor on the
    device). Independent of the other ranks, but for expert parallelism: each evaluates its own share between two steps."""
    with torch.no_grad():
        return forward_micro(micro_inputs(seqs, labels, refs), None)


# ----------------------------------------------------------------------------------------------- the step
def train_step(step, micros, n_targets, lr, more=True, my_tokens=0, ahead=None):
    """One optimizer step over this rank's micro-batches. ahead: called when the last backward pass has been launched and the GPU still
    has some of it to do (the caller prepares the next step, see stage)."""
    step_begin(step, lr)
    step_micros(micros, n_targets)
    if ahead is not None:
        ahead()
    return step_end(more, my_tokens)


def step_begin(step, lr):
    """Start optimizer step `step` (1-based, global: a resumed run continues the count) at learning rate lr."""
    DONE["steps"] += 1
    n = DONE["steps"]
    watchdog()
    if ARENA and n == 2:
        settle()
        make_arena()
    if n == 3:
        freeze_garbage()
    GC["ms"], GC["full"] = 0.0, 0
    trace.begin(n)
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    STATE.update(step=step, lr=float(lr), micro=0, last_micro=False)  # (the version of the weights was set at the end of the last step)
    HELD["prev"], HELD["scale"] = HELD["scale"], ONE
    wide = torch.float32 if CUDA else WIDE
    scalar = lambda v, dt: torch.full((), v, dtype=dt, device=dev)
    STATS.update(abs=scalar(0, wide), n=scalar(0, torch.int64), logp=scalar(0, wide if CUDA else torch.float64),
                 min=scalar(torch.finfo(wide).max, wide), max=scalar(-torch.finfo(wide).max, wide))
    STEP.clear()
    STEP.update(speculated=SPECULATION["on"], micros=0, scale=1.0, loss=scalar(0, WIDE))
    WAITED.update(dict.fromkeys(WAITED, 0.0))
    phases.begin(first=n == 1)


def step_micros(micros, n_norm, final=True, grad_scale=1.0):
    """Forward and backward of micro-batches of the running step; may be called several times (gradients add up).

    micros: this rank's micro-batches, [(seqs, labels, weight[, refs]), ...]; every rank passes the same number in every call.
    weight is 1, or 0 for a filler when the rank has nothing in that micro-batch (it still runs every unit: each unit's
    gradient reduction needs all ranks). n_norm: what the summed loss is divided by, normally the target tokens of the whole
    step over all ranks (the loss is their mean). final: the last micro-batch of this call is the last of the step (the exchange
    between the groups and the speculative update ride on its backward). grad_scale (with final): a factor on the step's whole
    gradient, for callers that had to pick n_norm before the step's token count was known: n_norm / true count."""
    # Every micro-batch's token ids and tables go to the GPU before the first forward pass (stage has done it, or here).
    if INPUTS["next"] is None or INPUTS["next"][0] is not micros:
        stage(micros)
    INPUTS["now"], INPUTS["next"] = INPUTS["next"][1], None
    if final and grad_scale != 1.0:
        STEP["scale"] = float(grad_scale)
        HELD["scale"] = torch.full((), float(grad_scale), dtype=WIDE, device=dev)
    for k, m in enumerate(micros):
        i = STATE["micro"] = STEP["micros"]
        last = STATE["last_micro"] = final and k == len(micros) - 1
        loss = forward_micro(INPUTS["now"][k], m[2] / float(n_norm))
        phases.mark(f"fwd{i}")
        if i == 0:
            settle()  # the last step's updates empty the sums that this backward's gradients go into
        for j in range(2, PREFETCH + 2):
            prefetch_bwd(N_UNITS - j)
        loss.backward()
        for u in units:
            if not u.n:  # no gradient of its own, so nothing was handed over
                backward_done(u)
        STEP["loss"] += loss.detach()
        del loss  # drop the graph's nodes (and anything Python code left on their ctx)
        if not last:
            first_gathers()  # the next micro-batch uses the same weights: while the GPU still runs the end of this backward
        phases.mark(f"bwd{i}", last=last)
        STEP["micros"] += 1


def _gradients_final(speculated, more):
    """Everything that leads to the step's gradient has been queued. Returns the square of its norm on this rank's slices."""
    t = time.time()
    reducer.drain()
    if EVERY_MICRO:
        for u in TRAINED:
            if u.exchange is not None:
                u.grad_final = u.exchange.result()
    WAITED["join"] += time.time() - t
    if speculated:  # the workers took the norms on the way
        if more:  # the next step begins with the speculative weights, before it is known whether they are the ones
            STATE["version"] = 2 * STATE["step"] - 1
            for u in units[: PREFETCH + 1]:
                if u.late:  # (late_from < prefetch: sent after the decision only)
                    break
                issue_gather(u, "fwd")
        for u in TRAINED:
            wait(compute, u.speculated)
    else:
        for u in TRAINED:
            wait(compute, u.grad_final)
        if TIED:
            tie_grads()
        for u in TRAINED:  # one reduction kernel per unit (pow(2).sum() writes a temporary of the sums' size first)
            torch.linalg.vector_norm(u.grad, out=u.norm)
    if knob("unit_norms") and DONE["steps"] == 1:
        per = torch.stack([u.norm.pow(2) for u in TRAINED])
        dist.all_reduce(per)
        if rank == 0:
            names = [u.kind if u.layer is None else f"layer{u.layer}" if u.kind == "layer" else f"experts{u.idx - N_UNITS}" for u in TRAINED]
            print("UNIT_NORMS", json.dumps({n: round(float(v.sqrt()), 4) for n, v in zip(names, per)}), flush=True)
    sq = NORMS.pow(2).sum()
    return sq - TIED_NORM["norm"].pow(2) if TIED else sq  # the tied tensor's gradient is in both units' sums


def step_end(more=True, my_tokens=0):
    """The update of the running step: global gradient norm, clipping, AdamW. more: another step follows (its first weight gathers
    are issued early). Returns the step's record (loss, grad_norm, memory, token statistics, ...; stop / save: some rank had set
    ASK["stop"] / ASK["save"], the same answers on every rank)."""
    step, speculated, scale = STATE["step"], STEP["speculated"], STEP["scale"]
    sq = _gradients_final(speculated, more)
    sq, loss, *stats = read_back([sq, STEP["loss"]] + [STATS[k] for k in ("abs", "min", "max", "n", "logp")])  # waits for the GPU
    phases.own_rows(my_tokens)
    rows = share(step, [sq, loss, float(ASK["stop"]) + 2 * float(ASK["save"]), *stats])
    # the same sums, in rank order, on every rank
    sq, loss, asked, absolute, low, high, count, logp = zip(*rows)
    norm, loss, n_tok = math.sqrt(sum(sq)) * scale, sum(loss) * scale, sum(count)
    stop, save = (any(int(a) & bit for a in asked) for bit in (1, 2))
    phases.norm_known()
    within = min(1.0, CLIP / (norm + 1e-6))
    kept = speculated and within == 1.0
    if kept:
        updater.submit(keep_all, step, HELD["scale"], STATE["lr"])
    else:
        if speculated and more:  # not the ones
            for u in units[: PREFETCH + 1]:
                release(u, "fwd")
        HELD["clip"] = torch.full((), within * scale, dtype=WIDE, device=dev)  # what the summed gradient is multiplied by
        updater.submit(update_all, step, HELD["clip"], STATE["lr"], event())
        if more:
            STATE["version"] = 2 * step
            first_gathers()  # they wait for the new weights
    # What the next step (or an eval_micro before it) gathers. Speculative weights that were kept are the final ones: nobody has to
    # wait until every unit's counter says so.
    STATE["version"] = 2 * step - kept
    SPECULATION["tried"] += speculated
    SPECULATION["kept"] += kept
    SPECULATION["on"] = SPECULATE and (ALWAYS or norm < CLIP)
    phases.mark("opt")
    trace.end(DONE["steps"])
    watchdog(False)
    mem = torch.cuda.memory_stats() if CUDA else {}
    gb = lambda name: mem[name] / 1e9 if CUDA else None
    return dict(peak_gb=gb("allocated_bytes.all.peak"), loss=loss, grad_norm=norm, micro=STEP["micros"], reserved_gb=gb("reserved_bytes.all.peak"),
                alloc_retries=mem.get("num_alloc_retries"), gc_ms=round(GC["ms"], 1), gc_full=GC["full"], stop=stop, save=save,
                targets=int(n_tok), tok_abs_mean=sum(absolute) / max(n_tok, 1.0), tok_min=min(low), tok_max=max(high),
                logp_mean=sum(logp) / max(n_tok, 1.0), **phases.record(my_tokens))
