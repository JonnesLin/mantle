# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Looking at the running step: the watchdog, the interpreter's garbage collector, where the time goes (time_phases), kernel
traces (trace_step).

A trace synchronises the GPU before it starts and so hides what one step leaves for the next to wait for; time_phases times
every phase of every step without that.
"""
import faulthandler
import gc
import os
import sys
import threading
import time

import numpy as np
import torch

from mantle.engine import counters
from mantle.engine.counters import COUNTERS, RAISED_AT, SLICES, SUMS, SUMS_READ, WEIGHTS
from mantle.engine.gradients import ring
from mantle.engine.graph import LAUNCHED_AT
from mantle.engine.machine import STATE, WAITED, compute, rank, world
from mantle.engine.settings import CUDA, GROUP_SIZE, TIME_PHASES, knob, out
from mantle.engine.units import ALL, N_UNITS
from mantle.engine.update import TIMED, settle
from mantle.engine.weights import FREE, READY_AT, RELEASED
from mantle.engine.workers import WORKERS

# ----------------------------------------------------------------------------------------------- watchdog
WATCHDOG_S = knob("watchdog_s")  # a step taking longer dumps the protocol state and all stacks, and ends the run
_dog = {"t": time.time(), "on": True}


def watchdog(arm=True):
    _dog["t"], _dog["on"] = time.time(), arm


def _counters(r):
    row, n = COUNTERS[r], len(ALL)
    counted = " ".join(f"{name.lower()}={row[getattr(counters, name)]}" for name in ("FLATS", "FLATS_READ", "SUMS", "SUMS_READ", "REQUESTS"))
    answers = row[counters.ANSWERS:counters.ANSWERS + GROUP_SIZE].tolist()
    return f"{counted} answers={answers} weights={row[WEIGHTS:WEIGHTS + n].tolist()} slices={row[SLICES:SLICES + n].tolist()}"


def report():
    """Everything a rank knows about why it does not get on: its queues, every rank's counters (rank 0), its threads."""
    lines = [f"WATCHDOG rank{rank} {STATE} gradients begun={ring.seq} free buffers={[len(FREE[False]), len(FREE[True])]}+{RELEASED.qsize()} "
             f"queued {' '.join(f'{w.name}={w.q.qsize()}' for w in WORKERS)} {' '.join(f'{p.name}={p.q.qsize()}' for p in counters.PUBLISHERS)}"
             + (f" memory allocated {torch.cuda.memory_allocated() / 1e9:.1f} reserved {torch.cuda.memory_reserved() / 1e9:.1f}"
                f" retries {torch.cuda.memory_stats().get('num_alloc_retries')}" if CUDA else "")]
    names = {t.ident: t.name for t in threading.enumerate()}
    for tid, frame in sys._current_frames().items():  # one line per thread: its frames in this package
        stack = []
        while frame is not None:
            if "/mantle/" in frame.f_code.co_filename:
                stack.append(f"{frame.f_code.co_name}:{frame.f_lineno}")
            frame = frame.f_back
        if stack and tid != threading.get_ident():
            lines.append(f"WATCHDOG rank{rank} thread {names.get(tid, hex(tid))}: " + " < ".join(stack[:6]))
    return lines + ([f"WATCHDOG   rank{r}: {_counters(r)}" for r in range(world)] if rank == 0 else [])


def _watchdog_thread():
    while True:
        time.sleep(1.0)
        if _dog["on"] and time.time() - _dog["t"] > WATCHDOG_S:
            print("\n".join(report()), flush=True)
            faulthandler.dump_traceback(all_threads=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(14)


threading.Thread(target=_watchdog_thread, name="watchdog", daemon=True).start()

# ----------------------------------------------------------------------------------------------- garbage collection
# A full collection walks every tracked object of the process (torch, transformers, triton: millions) with the interpreter lock
# held, so the publisher and worker threads of this rank stop too, and the ranks waiting for its counters with them. After the
# warm-up steps everything alive moves to the permanent generation (freeze_garbage): collections keep running (the graphs of a
# step can have cycles) but only look at what was created since. The pauses are in the step's record (gc_ms; gc_full: full ones).
GC = {"t": 0.0, "ms": 0.0, "full": 0}


def _gc_callback(phase, info):
    if phase == "start":
        GC["t"] = time.time()
    else:
        GC["ms"] += (time.time() - GC["t"]) * 1e3
        GC["full"] += info["generation"] == 2


gc.callbacks.append(_gc_callback)


def freeze_garbage():
    gc.collect()
    gc.freeze()


# ----------------------------------------------------------------------------------------------- where the time goes
_stall = {"longest": 0.0, "at": 0.0}  # the longest stretch a 0.5 ms sleeper thread did not get to run (interpreter or machine stall)


def _heartbeat():
    while True:
        t = time.time()
        time.sleep(5e-4)
        d = time.time() - t
        if d > _stall["longest"]:
            _stall["longest"], _stall["at"] = d, t


class Phases:
    """time_phases. In a step's record (ms): gpu_ms, cpu_ms (between the marks fwd0, bwd0, fwd1, ..., norm, opt), wait_ms (WAITED), tail
    (after the last backward: the last gradient sums sent, those from the twins added, the norm known), refresh (after the last
    update: when units' slices lay ready, when their weights were complete, when the first forward had them), and two tables
    with a row per rank: ranks, the start of the step after the last update: [stall, at, weights there 0-7, launched 0-7, slice 8,
    weights 8], and ranks2: [own tokens, waits for gathers, ring, join, allocator retries, reserved GB, stall, host time of fwd0,
    bwd0, ...]: which rank was slow and which waited."""

    def __init__(self):
        self.marks, self.t_update = [], 0.0
        if TIME_PHASES:
            self.start_of_step, self.step = counters.table("_phases_start", np.float64, 20), counters.table("_phases_step", np.float64, 16)
            threading.Thread(target=_heartbeat, name="heartbeat", daemon=True).start()

    def begin(self, first):
        self.first, self.marks = first, []
        self.mark("start")

    def mark(self, name, last=False):
        """The host is here, and so will be the GPU when it has done what is queued. last: of the step's backward passes."""
        if not TIME_PHASES:
            return
        e = None
        if CUDA:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
        self.marks.append((name, e, time.time()))
        if last:
            counters.pub_compute.put(e, counters.LAST_BACKWARD, STATE["step"])

    def _since_update(self, t):
        return (t - self.t_update) * 1e3 if t else -1.0

    def own_rows(self, my_tokens):
        """This rank's rows, before the ranks exchange their sums (counters.share)."""
        if not TIME_PHASES:
            return
        host = [(b[2] - a[2]) * 1e3 for a, b in zip(self.marks, self.marks[1:])][:9]
        mem = (torch.cuda.memory_stats().get("num_alloc_retries", 0), torch.cuda.memory_reserved() / 1e9) if CUDA else (0, 0.0)
        self.step[rank] = [my_tokens, *(WAITED[k] * 1e3 for k in ("gather", "ring", "join")), *mem, _stall["longest"] * 1e3] + host + [0.0] * (9 - len(host))
        if not self.first:
            ms, at = self._since_update, min(8, N_UNITS - 1)
            self.start_of_step[rank] = ([_stall["longest"] * 1e3, ms(_stall["at"])] + [ms(READY_AT.get(i, 0)) for i in range(8)]
                                        + [ms(LAUNCHED_AT.get(i, 0)) for i in range(8)] + [ms(RAISED_AT.get(SLICES + at, 0)), ms(RAISED_AT.get(WEIGHTS + at, 0))])

    def norm_known(self):
        """After that exchange: everybody's rows, and how the step ended."""
        if not TIME_PHASES:
            return
        self.extra = {"ranks2": np.round(self.step, 1).tolist()}
        self.mark("norm")
        if not self.first:
            self.extra["ranks"] = np.round(self.start_of_step, 1).tolist()
            shown = [i for i in (0, 1, 2, 4, 8, 16, 32, 48, 64, N_UNITS - 1) if i < N_UNITS]
            self.extra["refresh"] = {name: [round((when.get(base + i, 0) - self.t_update) * 1e3, 1) for i in shown]
                                     for name, when, base in (("slices", RAISED_AT, SLICES), ("weights", RAISED_AT, WEIGHTS), ("fwd", READY_AT, 0))}
            if len(TIMED) == 2:
                TIMED[1].synchronize()
                self.extra["refresh"]["update_ms"] = round(TIMED[0].elapsed_time(TIMED[1]), 1)
        end = RAISED_AT.get(counters.LAST_BACKWARD, 0)
        self.extra["tail"] = {"sent": round((RAISED_AT.get(SUMS, 0) - end) * 1e3, 1), "received": round((RAISED_AT.get(SUMS_READ, 0) - end) * 1e3, 1),
                              "norm": round((time.time() - end) * 1e3, 1)}
        self.t_update = time.time()
        _stall["longest"] = 0.0

    def record(self, my_tokens):
        """What goes into the step's record."""
        if not TIME_PHASES:
            return {}
        pairs = list(zip(self.marks, self.marks[1:]))
        res = {"cpu_ms": {b[0]: round((b[2] - a[2]) * 1e3, 1) for a, b in pairs}, "wait_ms": {k: round(v * 1e3, 1) for k, v in WAITED.items()},
               "my_tokens": my_tokens, **self.extra}
        if CUDA:
            compute.synchronize()
            res["gpu_ms"] = {b[0]: round(a[1].elapsed_time(b[1]), 1) for a, b in pairs}
        return res


phases = Phases()


# ----------------------------------------------------------------------------------------------- traces
class Trace:
    """trace_step=n: a kernel trace of this process's n-th step (and the trace_steps - 1 after it: a step's first forward pass waits
    for the end of the one before), as <out>.trace_rank<r>.json."""

    def __init__(self):
        ranks = {"group": range(GROUP_SIZE), "all": range(world), "first": (0, GROUP_SIZE)}[knob("trace_ranks")]
        self.at = knob("trace_step") if CUDA and rank in ranks else 0
        self.until = self.at + knob("trace_steps") - 1
        self.prof = None

    def begin(self, n):
        if self.at and n == self.at:
            from torch.profiler import ProfilerActivity, profile

            settle()
            torch.cuda.synchronize()
            self.prof = profile(activities=[ProfilerActivity.CUDA])
            self.prof.__enter__()

    def end(self, n):
        if self.prof is not None and n >= self.until:
            settle()
            torch.cuda.synchronize()
            self.prof.__exit__(None, None, None)
            self.prof.export_chrome_trace(str(out.parent / f"{out.name}.trace_rank{rank}.json"))
            self.prof = None


trace = Trace()
