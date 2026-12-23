# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Inside a group: the memory its GPUs open to each other, and copies out of it.

Every rank exports three buffers with CUDA IPC: its share of the weights (SHARD; FROZEN for frozen ones) and a ring for the flat
gradients of the running backward pass (RING). Its peers open them once, and from then on a transfer is a copy that the
receiver issues (Puller.pull). On CPU (tests) the buffers are shared files.

Not NCCL: its kernels occupy compute units, and every matrix product that overlaps one takes about twice as long (668 TFLOP/s
alone, 300-536 under an NCCL all-gather, 666 under these copies, which only use the copy engines).
"""
import pickle
from pathlib import Path

import torch
import torch.distributed as dist

from mantle.engine.counters import BASE, shared_file
from mantle.engine.machine import DTYPE, dev, event, new_stream, peers, rank
from mantle.engine.settings import CUDA, knob
from mantle.engine.units import ALL, FROZEN_LEN, SHARD_LEN, units

if CUDA:
    from mantle.kernels.common import sum_into
else:
    def sum_into(dst, srcs, add=True):
        """dst += the sum of srcs (add=False: dst = it)."""
        if not add:
            dst.copy_(srcs[0])
            srcs = srcs[1:]
        for src in srcs:
            dst.add_(src)

# The ring of flat gradients: a unit's backward cannot start before its flat gradient fits in, and a flat leaves when every GPU of
# the group has taken its part. 4.5 GB holds five layers of a 27B model; a mixture-of-experts layer's flat is larger, and with
# room for fewer than three of them the backward pass spends half of the step waiting.
_layer, _bytes = max(u.n_pad for u in units if u.kind == "layer"), torch.empty(0, dtype=DTYPE).element_size()
_gb = knob("gradient_ring_gb") or (max(4.5, round(5.4 * _layer * _bytes / 1e9, 1)) if CUDA else 0)
RING_LEN = max(max(u.n_pad for u in units) + _layer, min(int(_gb * 1e9 / _bytes), sum(u.n_pad for u in units)))
_SIZES = {"shard": SHARD_LEN, "frozen": max(FROZEN_LEN, 1), "ring": RING_LEN}

if CUDA:
    from multiprocessing.reduction import ForkingPickler

    _mine = {name: torch.empty(n, dtype=DTYPE, device=dev) for name, n in _SIZES.items()}
    Path(shared_file(f"_handles{rank}")).write_bytes(bytes(ForkingPickler.dumps(_mine)))
    dist.barrier()
    THEIRS = {p: pickle.loads(Path(BASE + f"_handles{p}").read_bytes()) for p in peers}  # the same buffers of every peer
else:
    def _file(path, n):
        return torch.from_file(path, shared=True, size=n, dtype=DTYPE)

    _mine = {name: _file(shared_file(f"_{name}{rank}"), n) for name, n in _SIZES.items()}
    dist.barrier()
    THEIRS = {p: {name: _file(BASE + f"_{name}{p}", n) for name, n in _SIZES.items()} for p in peers}
dist.barrier()
SHARD, FROZEN, RING = _mine["shard"], _mine["frozen"], _mine["ring"]
for _u in ALL:
    _u.shard, _u.frozen = SHARD[_u.shard_at: _u.shard_at + _u.shard_len], FROZEN[_u.frozen_at: _u.frozen_at + _u.frozen_len]
    _u.mine = _u.shard[_u.slice_at: _u.slice_at + _u.slice_len]


class Ring:
    """Sequential allocation in a ring of `cap` elements; a region is reused only after `wait_read(seq)` of every earlier
    allocation it overlaps. All ranks allocate the same sizes in the same order, so the offsets agree."""

    def __init__(self, cap, wait_read):
        self.cap, self.pos, self.live, self.wait_read, self.seq = cap, 0, [], wait_read, 0

    def alloc(self, n):
        assert n <= self.cap, (n, self.cap)
        start = self.pos if self.pos + n <= self.cap else 0
        end = start + n
        keep = []
        for seq, a, b in self.live:
            if a < end and start < b:
                self.wait_read(seq)
            else:
                keep.append((seq, a, b))
        seq = self.seq
        self.seq += 1
        self.live = keep + [(seq, start, end)]
        self.pos = end
        return seq, start


class Puller:
    """Copies from the peers onto one stream.

    One landing stream per peer: torch's cross-device copy makes the destination's current stream wait for the copy, and the
    next copy wait for the destination stream, so pulls from different peers issued on one stream run one after the
    other. On streams of their own they are independent; the caller's stream then waits for all of them."""

    def __init__(self, stream):
        self.stream = stream
        self.land = {p: new_stream() for p in peers}

    def pull(self, pairs):
        """pairs of (local destination, peer, remote source): the copies run concurrently, after everything queued so
        far on the caller's stream (the destinations may be recycled memory that work on it still reads); the stream
        goes on when all of them are done."""
        if not CUDA:
            for dst, _, src in pairs:
                dst.copy_(src)
            return
        gate = event(self.stream)
        evs = []
        for dst, p, src in pairs:
            with torch.cuda.stream(self.land[p]):
                self.land[p].wait_event(gate)
                dst.copy_(src, non_blocking=True)
                evs.append(event(self.land[p]))
        for e in evs:
            self.stream.wait_event(e)

    def adopt(self):
        """Called once by the thread that will pull: its own stream on every peer's device (a copy between two GPUs also uses
        the calling thread's current stream of the other one)."""
        self.peer_streams = [torch.cuda.Stream(device=THEIRS[p]["shard"].device) for p in peers]
        for st in self.peer_streams:
            torch.cuda.set_stream(st)
        torch.cuda.set_device(dev)
