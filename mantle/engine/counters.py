# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""How far every rank is: counters in shared memory, one row per rank, written only by that rank.

This is all the synchronisation there is between the ranks inside a step. A rank raises a counter when the GPU has finished
the work it stands for (a publisher thread waits for the CUDA event); who needs the result waits for the counter and only
then queues its copy, so no GPU ever waits for another. A buffer is written again only after its readers have counted
themselves off (FLATS_READ, SUMS_READ) or, where a step's own order implies it, without asking.
"""
import os
import queue
import tempfile
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from mantle.engine.machine import dev, die, rank, world
from mantle.engine.settings import CUDA, GROUP_SIZE, TIME_PHASES
from mantle.engine.units import ALL

_shm = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
# what the names of all files shared by the ranks of this run begin with (the launcher removes what a crashed run leaves behind)
BASE = os.path.join(_shm, "mantle_" + (os.getenv("MANTLE_TAG") or f"{os.getenv('TORCHELASTIC_RUN_ID', 'x')}_{os.getenv('MASTER_PORT', '0')}"))
FILES = []  # those this rank has made and removes in the end (state.close)


def shared_file(name):
    """The path of a shared file that this rank makes."""
    FILES.append(BASE + name)
    return FILES[-1]


def table(name, dtype, columns):
    """An array with a row per rank in shared memory. Every rank calls this at the same point."""
    if rank == 0:
        np.memmap(shared_file(name), dtype=dtype, mode="w+", shape=(world, columns)).flush()
    dist.barrier()
    return np.memmap(BASE + name, dtype=dtype, mode="r+", shape=(world, columns))


# The columns. Inside a group:
#   WEIGHTS + u    the version of unit u's weights that this rank's shard holds
#   FLATS          flat gradients put into this rank's ring, counted; FLATS_READ: taken out of the group's rings
# between the groups, from twin to twin:
#   SLICES + u     the version of this rank's slice of unit u that lies ready
#   SUMS           gradient sums that lie ready, counted; SUMS_READ: those this rank has taken
# everybody:
#   SHARED         the step whose sums this rank has put into the table (share)
# experts.py:
#   REQUESTS       requests this rank has posted; ROUTINGS: those with their routing; ROWS: those with their row counts;
#   ANSWERS + i    requests of place i of its group that this rank has answered
_n = len(ALL)
WEIGHTS, SLICES = 0, _n
FLATS, FLATS_READ, SUMS, SUMS_READ, SHARED, REQUESTS, ROUTINGS, ROWS, LAST_BACKWARD, ANSWERS = range(2 * _n, 2 * _n + 10)  # (LAST_BACKWARD: only its time)
COUNTERS = table("_counters", np.int64, ANSWERS + GROUP_SIZE)
RAISED_AT = {}  # time_phases: when each of this rank's counters was last raised


def wait_for(r, counter, target, what, timeout=600.0):
    """This thread goes on when a counter of rank r has reached target."""
    if COUNTERS[r, counter] >= target:
        return
    t0 = time.time()
    while COUNTERS[r, counter] < target:
        time.sleep(2e-5)
        if time.time() - t0 > timeout:
            raise RuntimeError(f"rank{rank}: timed out waiting for {what} of rank{r} >= {target} (now {COUNTERS[r, counter]})")


class Publisher(threading.Thread):
    """Raises this rank's counters when the CUDA event that completes the work has happened. One per stream whose events it
    waits for, so that the queue's order is the order of completion."""

    def __init__(self, name):
        super().__init__(name=name, daemon=True)
        self.q = queue.SimpleQueue()
        if CUDA:
            self.start()

    def put(self, ev, counter, value):
        if ev is None:
            self._raise(counter, value)
        else:
            self.q.put((ev, counter, value))

    @staticmethod
    def _raise(counter, value):
        COUNTERS[rank, counter] = value
        if TIME_PHASES:
            RAISED_AT[counter] = time.time()

    def run(self):
        try:
            torch.cuda.set_device(dev)
            while True:
                ev, counter, value = self.q.get()
                ev.synchronize()
                self._raise(counter, value)
        except Exception:
            die(self.name)


PUBLISHERS = pub_compute, pub_weights_in, pub_reduce, pub_sums_out, pub_weights_out, pub_sums_in = tuple(Publisher("pub_" + n) for n in (
    "compute", "weights_in", "reduce", "sums_out", "weights_out", "sums_in"))

_ROWS = table("_sums", np.float64, 8)


def share(step, row):
    """The rows of all ranks for step `step`, once each has given its own: a sum over the ranks without a collective. (An NCCL
    kernel occupies the compute stream of every rank that arrives early until the last one has arrived.)"""
    _ROWS[rank, : len(row)] = row
    COUNTERS[rank, SHARED] = step
    for r in range(world):
        wait_for(r, SHARED, step, "the step's sums")
    return _ROWS[:, : len(row)].tolist()
