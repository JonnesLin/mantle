# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The machine as the engine sees it: groups of GPUs, with fast links inside a group and a slow one between the groups.

`world` ranks, one per GPU, in n_groups groups of GROUP_SIZE. A group holds the whole model, every GPU a share of it. The GPUs
at the same place of the other groups hold the same share: they are this rank's twins. What a rank needs from its peers,
the others of its group, goes over the fast links (group.py); only what has to agree between the groups goes over the slow
one, from twin to twin (cross.py).
"""
import os
import sys
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

from mantle.engine.settings import CUDA, GROUP_SIZE, knob

dist.init_process_group("nccl" if CUDA else "gloo")  # only between steps: barriers, small sums
rank, world = dist.get_rank(), dist.get_world_size()
if world % GROUP_SIZE:
    raise SystemExit(f"mantle: {world} ranks are not a multiple of engine.group_size = {GROUP_SIZE}")
n_groups = world // GROUP_SIZE
my_group, place = rank // GROUP_SIZE, rank % GROUP_SIZE
peers = [my_group * GROUP_SIZE + p for p in range(GROUP_SIZE) if p != place]
twins = [g * GROUP_SIZE + place for g in range(n_groups) if g != my_group]
PINNED = "off"  # what pin_cpus did
if CUDA:
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    DTYPE = torch.bfloat16
    # Before any thread or host buffer exists: the pinned host buffers of cross.py are placed by first touch. Ranks that landed on
    # the CPUs far from their GPU lost 60-150 ms at the start of every step.
    if knob("pin_cpus"):
        try:
            prop = torch.cuda.get_device_properties(local)
            addr = f"{prop.pci_domain_id:04x}:{prop.pci_bus_id:02x}:{prop.pci_device_id:02x}.0"
            node = int(Path(f"/sys/bus/pci/devices/{addr}/numa_node").read_text())
            cpus = set()
            for part in Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(","):
                a, _, b = part.partition("-")
                cpus.update(range(int(a), int(b or a) + 1))
            allowed = os.sched_getaffinity(0)
            mine = allowed & cpus
            if len(mine) >= 4:
                os.sched_setaffinity(0, mine)
            PINNED = f"gpu {addr} node {node}: {len(mine)} of the job's {len(allowed)} CPUs" + ("" if len(mine) >= 4 else " (not pinned)")
        except Exception as e:  # no sysfs entry, node -1, an older torch: run unpinned
            PINNED = f"not pinned ({type(e).__name__}: {e})"
else:
    dev = torch.device("cpu")
    DTYPE = getattr(torch, knob("cpu_dtype"))
WIDE = torch.float32 if CUDA else DTYPE  # gradient sums, master weights, AdamW's moments
CROSS_DTYPE = torch.bfloat16 if CUDA and knob("exchange_dtype") == "bf16" else WIDE  # gradients between the groups

# Where this rank is. version: of the weights that the next gathers ask for (2 t after step t, 2 t - 1 for the weights that step t
# computed speculatively); micro: the micro-batch of the step; cap: tokens per micro-batch (memory.resolve_micro)
STATE = {"step": 0, "micro": 0, "last_micro": False, "version": 0, "lr": 0.0, "cap": 0}
# the unit whose forward runs, the storage pointer of its gathered weights, and whether a backward pass follows
FORWARD = {"unit": None, "buffer": None, "graph": False}
BACKWARD_BUFFERS = {}  # storage pointer of a buffer gathered for a backward pass -> the unit
WAITED = {"gather": 0.0, "ring": 0.0, "join": 0.0, "experts": 0.0}  # seconds this rank's host spent waiting in this step
COUNTS = {"direct": 0, "tokens": 0, "recomputed": 0}  # weight gradients written in place, activations not kept, computed again


# ----------------------------------------------------------------------------------------------- streams and events
class _NoStream:
    def wait_event(self, e):
        pass


def new_stream(device=None):
    return torch.cuda.Stream(device=device) if CUDA else _NoStream()


def event(stream=None):
    """It happens when `stream` (default: the current one) has done what is queued on it now. None on CPU."""
    if not CUDA:
        return None
    e = torch.cuda.Event()
    e.record(stream or torch.cuda.current_stream())
    return e


def wait(stream, e):
    """`stream` goes on when event e has happened."""
    if CUDA and e is not None:
        stream.wait_event(e)


def hold(e):
    """This thread goes on when event e has happened."""
    if e is not None:
        e.synchronize()


class use_stream:
    def __init__(self, s):
        self.ctx = torch.cuda.stream(s) if CUDA else None

    def __enter__(self):
        if self.ctx:
            self.ctx.__enter__()

    def __exit__(self, *a):
        if self.ctx:
            self.ctx.__exit__(*a)


compute = torch.cuda.current_stream() if CUDA else _NoStream()
s_gather, s_reduce, s_update, s_weights_in, s_sums_out, s_weights_out, s_sums_in = (new_stream() for _ in range(7))


def die(where):
    traceback.print_exc()
    print(f"FATAL rank{rank} in {where}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(13)
