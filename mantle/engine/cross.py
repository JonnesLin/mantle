# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Between the groups: the slow link, and all that crosses it.

Two things have to agree between the groups, and they are of a fixed size, whatever the number of tokens: a step's gradients
(once, as the group's sums; with exchange=micro once per micro-batch) and the new weights (once). A rank exchanges both with
its twins only, 1/n_groups of its share of the model with each. Then there are the step's few scalars (counters.share).

The way across is host memory that sender and receiver both map: WEIGHTS_OUT holds the slices that this rank has updated,
SUMS_OUT the group's sums of the slices that its twins update. The sender copies from its GPU and raises a counter (SLICES,
SUMS), the receiver copies to its own. Where two groups of four H200 share a machine without NVLink between them, that is 25 -
38 GB/s per GPU with all eight busy, against 10 GB/s from GPU to GPU.

Nothing outside this file and counters.py knows how the groups are connected. For groups on different machines these two would
have to be written again for a network, everything else stays. The same code runs on CPU, over plain shared files.
"""
from collections import deque

import torch
import torch.distributed as dist

from mantle.engine.counters import BASE, SLICES, SUMS, SUMS_READ, WEIGHTS, pub_sums_in, pub_sums_out, pub_weights_in, pub_weights_out, shared_file, wait_for
from mantle.engine.group import sum_into
from mantle.engine.machine import (
    CROSS_DTYPE,
    DTYPE,
    dev,
    event,
    hold,
    my_group,
    n_groups,
    rank,
    s_sums_in,
    s_sums_out,
    s_weights_in,
    s_weights_out,
    twins,
    use_stream,
    wait,
)
from mantle.engine.settings import CUDA, EVERY_MICRO, GROUP_SIZE, knob
from mantle.engine.units import ALL, SHARD_LEN, TRAINED
from mantle.engine.workers import weights_in, weights_out

PIECE = min(knob("piece"), max(u.slice_len for u in ALL))  # elements a reduction moves at a time: bounds its temporaries

if CUDA and twins:
    import ctypes

    torch.zeros(1, device=dev)  # (loads the library)
    _cuda = ctypes.CDLL(next(line.split()[-1] for line in open("/proc/self/maps") if "libcudart" in line))
    _cuda.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    _cuda.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]


def _host(path, dtype):
    """A buffer in shared host memory, laid out like the shard, for the GPU to address (torch does not know that it is pinned)."""
    t = torch.from_file(path, shared=True, size=SHARD_LEN, dtype=dtype)
    if CUDA:
        err = _cuda.cudaHostRegister(t.data_ptr(), -(-SHARD_LEN * t.element_size() // 4096) * 4096, 0)
        assert err == 0, f"cudaHostRegister({path}) failed: {err}"
    return t


def host_copy(dst, src, stream):
    """Queues a copy between one of these buffers and a tensor of this rank (same dtype and size) on `stream`."""
    assert dst.dtype == src.dtype and dst.numel() == src.numel()
    if not CUDA:
        dst.copy_(src)
        return
    assert dst.is_cuda != src.is_cuda
    err = _cuda.cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), dst.numel() * dst.element_size(), 1 if dst.is_cuda else 2, stream.cuda_stream)
    assert err == 0, f"cudaMemcpyAsync failed: {err}"


WEIGHTS_OUT = SUMS_OUT = None
TWINS = {}  # the same buffers of the twins
if twins:
    WEIGHTS_OUT, SUMS_OUT = _host(shared_file(f"_w{rank}"), DTYPE), _host(shared_file(f"_g{rank}"), CROSS_DTYPE)  # the owner first: pages on its NUMA node
    dist.barrier()
    TWINS = {p: {"weights": _host(BASE + f"_w{p}", DTYPE), "sums": _host(BASE + f"_g{p}", CROSS_DTYPE)} for p in twins}
dist.barrier()


class InFlight:
    """At most two copies under way on a stream that only copies. More than that and the driver is in the way: cudaMemcpyAsync does
    not return before the copies in front of it are done and holds a lock meanwhile, so that no thread of the process
    launches anything."""

    def __init__(self):
        self.events = deque()

    def room(self):
        while len(self.events) >= 2:
            hold(self.events.popleft())

    def add(self, stream):
        self.events.append(event(stream))
        return self.events[-1]


SENT, RECEIVED = InFlight(), InFlight()


# ----------------------------------------------------------------------------------------------- new weights
def publish(u, updated, version):
    """This rank's slice of unit u's weights is at `version` once the event `updated` has happened: on to the twins with it, and
    theirs to here. The unit is at that version when both are done."""
    if twins:
        weights_out.submit(send_weights, u, updated, version)
    weights_in.submit(receive_weights, u, updated, version)


def send_weights(u, updated, version):
    """On worker weights_out. That keeps at most two copies under way: at the end of a step every unit is ready at once, and with all
    of them queued the streams that share this one's hardware queue stand still until the last is through, the next step's
    first gathers and the slices coming in among them."""
    hold(updated)
    SENT.room()
    a = u.shard_at + u.slice_at
    host_copy(WEIGHTS_OUT[a: a + u.slice_len], u.mine, s_weights_out)
    pub_weights_out.put(SENT.add(s_weights_out), SLICES + u.idx, version)


def receive_weights(u, updated, version):
    """On worker weights_in. A worker and a stream of its own: queued behind the gathers, the next step's first gather would wait for
    all units' new weights."""
    done = updated
    for p in twins:
        wait_for(p, SLICES + u.idx, version, f"new weights[{u.idx}]")
    if twins:
        hold(updated)
        for p in twins:
            RECEIVED.room()
            a = (p // GROUP_SIZE) * u.slice_len
            host_copy(u.shard[a: a + u.slice_len], TWINS[p]["weights"][u.shard_at + a: u.shard_at + a + u.slice_len], s_weights_in)
            RECEIVED.add(s_weights_in)
        done = event(s_weights_in)
    pub_weights_in.put(done, WEIGHTS + u.idx, version)


# ----------------------------------------------------------------------------------------------- gradients
# Temporaries, allocated once. torch's caching allocator keeps one pool per stream, and a thread that frees a tensor waits for
# the allocator's lock with the interpreter lock held: allocating per piece in the workers grows pools that the compute stream
# cannot use, and whenever one thread is in the allocator's slow path every Python thread of the rank stands still.
_RECEIVED = [torch.empty(PIECE, dtype=CROSS_DTYPE, device=dev) for _ in twins]
# With exchange=micro: sums on their way to the host. A slot is written again after its last copy; one more slot than a unit
# fills at once (its copies are queued after all of its sums).
_slots = (n_groups - 1) * -(-max(u.slice_len for u in ALL) // PIECE) + 1
_SLOTS = {"i": 0, "ring": [torch.empty(PIECE, dtype=CROSS_DTYPE, device=dev) for _ in range(_slots)] if EVERY_MICRO and twins else [], "free": [None] * _slots}
_BEGUN = {"n": 0}


def begin_exchange():
    """The number of the next exchange of gradient sums. The units go round in the same order in every backward pass, so its place
    in SUMS_OUT was last written len(TRAINED) exchanges ago: until the twins have read that."""
    j = _BEGUN["n"]
    _BEGUN["n"] += 1
    if j >= len(TRAINED):
        for p in twins:
            wait_for(p, SUMS_READ, j - len(TRAINED) + 1, "gradient sums to be read")
    return j


def sum_slot(n, stream):
    """(a temporary of n elements for a sum that will be sent, its number), free once `stream` gets there."""
    k = _SLOTS["i"] % len(_SLOTS["ring"])
    _SLOTS["i"] += 1
    wait(stream, _SLOTS["free"][k])
    return _SLOTS["ring"][k][:n], k


def send_sums(j, ready, sums):
    """Exchange j: `sums` [(place in SUMS_OUT, tensor[, slot])], complete at event `ready`, to where the twins read them. A stream of
    its own: these copies must not hold up the group's next sums. Returns the event after which the tensors are free."""
    with use_stream(s_sums_out):
        wait(s_sums_out, ready)
        for at, t, *slot in sums:
            host_copy(SUMS_OUT[at: at + t.numel()], t, s_sums_out)
            if slot:
                _SLOTS["free"][slot[0]] = event(s_sums_out)
        sent = event(s_sums_out)
        pub_sums_out.put(sent, SUMS, j + 1)
    return sent


def receive_sums(u, j, ready):
    """Exchange j: the twins' sums of the slice of unit u that this rank updates, added to its own (complete at `ready`). Returns
    the event of the last addition."""
    for p in twins:
        wait_for(p, SUMS, j + 1, "gradient sums")
    with use_stream(s_sums_in):  # not behind the sends of the next units
        wait(s_sums_in, ready)
        for b in range(0, u.slice_len, PIECE):
            n = min(PIECE, u.slice_len - b)
            tmps = [t[:n] for t in _RECEIVED]
            for tmp, p in zip(tmps, twins):
                a = u.shard_at + u.slice_at + b
                host_copy(tmp, TWINS[p]["sums"][a: a + n], s_sums_in)
            sum_into(u.grad[b: b + n], tmps)
        done = event(s_sums_in)
    pub_sums_in.put(done, SUMS_READ, j + 1)
    return done


def places(u):
    """[(its place in SUMS_OUT, its place in u.grad_twins)] of every slice of unit u that a twin updates."""
    return [(u.shard_at + g * u.slice_len, (g - (g > my_group)) * u.slice_len) for g in range(n_groups) if g != my_group]
