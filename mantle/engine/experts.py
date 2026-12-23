# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Expert parallelism: for a mixture-of-experts layer the tokens travel, not the weights (engine.expert_parallel).

Streamed like every other weight, a layer's experts are gathered by each GPU for the forward and again for the backward pass
of every micro-batch, with a gradient for all of them that the group reduces, while a token only goes through a few. That
traffic is proportional to the parameters and the computation is not.

Here the experts stay where they are. A layer's two expert tensors are units of their own (units.EXPERT_UNITS) whose shard is
the weights of a contiguous range of experts, so the GPU at place p of the group holds experts [p E / GROUP_SIZE, (p + 1) E /
GROUP_SIZE) and nobody else needs them. What travels is the tokens, once per GPU and not once per expert (with 8 experts per
token and 4 GPUs nine tokens in ten have an expert on a given GPU):

    begin          every rank puts x into its lane before its router runs, and every rank starts to copy the others' x
    send_routing   then its choice of experts. The shared expert runs while the rows travel
    serve          each rank sorts the pairs that fall on its experts, of all ranks of the group together, by expert, runs its
                   experts on the peers' rows, sums each token's rows and pushes one partial sum per token into the
                   requester's lanes; its own rows come last, while those sums travel
    result         the requester adds the GROUP_SIZE partial sums

The same in the backward pass with the output's gradient (and x again: the server keeps only gate | up per row): begin_backward
sends it, the shared expert's backward runs while it travels, serve_backward does the rest in one pass over all rows; there
the weight gradients of a server's experts are computed while the results travel. They go into the unit's sums through the
reduction every unit uses (gradients.reduce with a local source): the exchange between the groups, the norm, clipping and
AdamW do not know the difference.

Ordering between the GPUs is on the GPUs: a request and an answer are CUDA events shared between the processes. The producer
records its event and raises a counter; the consumer waits for the counter on the CPU, which says that the event has been
recorded, not that the work is done, and makes its stream wait for the event. The one place where the CPU has to wait for the
GPU is the number of rows each owner gets, once per layer and forward. An event or a lane is reused only for the next request,
which a rank posts after it has queued its waits for all answers to the last one; an answer's event comes after every read of
the requester's lanes.

The ranks of a group run the same sequence of forward and backward passes (training steps do anyway; an evaluation pads with
fillers, trainer.py), so requests are numbered by a counter that agrees between them, and serving happens on the requester's
own thread and stream: no service thread, no second stream computing.

Lanes (exported with CUDA IPC like the shards; files on CPU), per rank: x (tokens, hidden), g (tokens, hidden; the output's
gradient), idx and w (tokens, k; the routing), y (GROUP_SIZE, tokens, hidden) and dw (GROUP_SIZE, tokens, k; the partial
results of the owners).
"""
import ctypes
import pickle
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from mantle.engine import gradients
from mantle.engine.counters import ANSWERS, BASE, COUNTERS, REQUESTS, ROUTINGS, ROWS, WEIGHTS, shared_file, table, wait_for
from mantle.engine.group import sum_into
from mantle.engine.machine import DTYPE, STATE, WAITED, WIDE, compute, dev, event, my_group, new_stream, peers, place, rank, s_reduce, wait
from mantle.engine.settings import CUDA, GROUP_SIZE, knob
from mantle.engine.units import EXPERT_LAYERS, EXPERT_UNITS
from mantle.engine.weights import gather
from mantle.engine.workers import gatherer, reducer
from mantle.kernels import operators

if CUDA:
    from mantle.kernels.common import to_host

SITES = []
MINE, THEIRS = {}, {}  # this rank's lanes, by name; those of its peers, by rank and name
FAR = {}  # the peers' idx and w lanes as kernels on this GPU address them
# requests so far; the tokens that a forward pass and one with a backward pass may have; the row counts of every rank (init_lanes)
LANES = {"seq": 0, "forward": 0, "backward": 0, "ready": False, "counts": None}
# One stream per peer, for the pulls from it and the pushes to it. They take turns by themselves (a layer's request comes in, its
# answer goes out, then the next layer's), and streams are scarce: every one that has work queued behind a wait occupies a
# hardware queue (settings.py).
LINK = {}
# shared events. This rank's: its request, its routing, its answer to each peer; the peers': their request and routing, their answer to
# this rank
MY_EVENTS, MY_ANSWERS, THEIR_EVENTS, THEIR_ANSWERS = {}, {}, {}, {}
# Weight gradients on their way into the sums (futures of the event after which their memory is free). The reduction can fall
# behind the backward pass (it waits for the other group), and without a bound the gradients of all layers pile up.
PENDING = deque()
THREAD = threading.local()
PROBE = {"on": False}  # balance: count the rows of every expert
LOAD = {"max": 0, "sum": 0, "layers": {}}  # rows of the busiest owner and of all owners, over the training forwards


# ----------------------------------------------------------------------------------------------- what other processes can reach
class _EventHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class SharedEvent:
    """A CUDA event of this process that others can wait for, or (handle given) another process's. Straight from the CUDA runtime:
    waiting for an event opened with torch.cuda.Event.from_ipc_handle crashes the process in torch 2.14."""
    lib = None

    def __init__(self, handle=None):
        if SharedEvent.lib is None:
            path = next(line.split()[-1] for line in open("/proc/self/maps") if "libcudart" in line)
            lib, ptr = ctypes.CDLL(path), ctypes.c_void_p
            SharedEvent.lib = lib
            lib.cudaEventCreateWithFlags.argtypes = [ptr, ctypes.c_uint]
            lib.cudaIpcGetEventHandle.argtypes = [ptr, ptr]
            lib.cudaIpcOpenEventHandle.argtypes = [ptr, _EventHandle]
            lib.cudaEventRecord.argtypes = [ptr, ptr]
            lib.cudaStreamWaitEvent.argtypes = [ptr, ptr, ctypes.c_uint]
        self.ev = ctypes.c_void_p()
        if handle is None:
            self._ok(self.lib.cudaEventCreateWithFlags(ctypes.byref(self.ev), 2 | 4))  # no timing | interprocess
        else:
            h = _EventHandle()
            ctypes.memmove(ctypes.byref(h), handle, 64)
            self._ok(self.lib.cudaIpcOpenEventHandle(ctypes.byref(self.ev), h))

    @staticmethod
    def _ok(err):
        if err:
            raise RuntimeError(f"expert parallelism: CUDA runtime error {err} on a shared event")

    def handle(self):
        h = _EventHandle()
        self._ok(self.lib.cudaIpcGetEventHandle(ctypes.byref(h), self.ev))
        return bytes(ctypes.string_at(ctypes.byref(h), 64))

    def record(self, stream):
        self._ok(self.lib.cudaEventRecord(self.ev, stream.cuda_stream))

    def hold(self, stream):
        """`stream` goes on when the work before the latest record is done."""
        self._ok(self.lib.cudaStreamWaitEvent(stream.cuda_stream, self.ev, 0))


class Far:
    """n elements of another process's memory on another GPU, as an argument of a kernel on this GPU. torch opens a CUDA IPC handle under
    the GPU that owns the memory: copies work, kernels of this GPU cannot read there, not even after
    cudaDeviceEnablePeerAccess. Opened once more under this GPU, as NCCL does, a kernel reads it over NVLink, 0.5 MB in 8 us
    (the copy engine: 22 us, and behind whatever it is doing)."""

    def __init__(self, ptr, dtype, n=0):
        self.ptr, self.dtype, self.n = ptr, dtype, n

    @staticmethod
    def handle(t):
        """What the others need to open tensor t: the runtime's handle (torch puts two bytes of its own in front) and t's place."""
        st = t.untyped_storage()._share_cuda_()
        return st[1][-64:], st[3] + t.storage_offset() * t.element_size(), t.dtype

    @classmethod
    def open(cls, handle, offset, dtype):
        lib, h, ptr = SharedEvent.lib, _EventHandle(), ctypes.c_void_p()  # (both kinds of handle are 64 bytes)
        lib.cudaIpcOpenMemHandle.argtypes = [ctypes.c_void_p, _EventHandle, ctypes.c_uint]
        ctypes.memmove(ctypes.byref(h), handle, 64)
        err = lib.cudaIpcOpenMemHandle(ctypes.byref(ptr), h, 1)  # cudaIpcMemLazyEnablePeerAccess
        if err:
            raise RuntimeError(f"expert parallelism: cudaIpcOpenMemHandle failed ({err})")
        return cls(ptr.value + offset, dtype)

    def first(self, n):
        return Far(self.ptr, self.dtype, n)

    def numel(self):
        return self.n

    def data_ptr(self):
        return self.ptr


# ----------------------------------------------------------------------------------------------- where the experts are
class Site:
    """The routed experts of one layer: the two expert units and their shapes."""

    def __init__(self, layer, gate_up, down, gu, dn, top_k):
        self.layer, self.gate_up, self.down, self.k = layer, gate_up, down, top_k
        self.experts, self.two_inter, self.hidden = gu.shape
        self.own = self.experts // GROUP_SIZE
        self.trained = bool(gate_up.n)
        self.saved = None  # between a forward and its backward: what the server keeps per requester
        self.asked = None  # between the two halves of a backward: the request
        self.count = None  # between send_routing and serve: the rows every owner gets, on their way to the host
        self.host = torch.empty(GROUP_SIZE, dtype=torch.int64, pin_memory=CUDA)
        self.my_part = None  # between serve and result: this rank's part of its own answer
        self.parts = None  # between serve_backward and _Fan's backward: the partial sums of x's gradient
        self.probe = None  # rows per expert (balance)
        self.arrange(gate_up.order)

    def arrange(self, order):
        """order[i]: the expert at place i of the units (None: in their own order). The owners know places only."""
        self.slot = torch.argsort(torch.tensor(order, dtype=torch.int64, device=dev)) if order else None

    def weights(self):
        """This rank's experts, (own, 2 inter, hidden) and (own, hidden, inter): views of the shards, at the version that the running
        forward uses."""
        res = []
        for u, shape in ((self.gate_up, (self.own, self.two_inter, self.hidden)), (self.down, (self.own, self.hidden, self.two_inter // 2))):
            wait_for(rank, WEIGHTS + u.idx, STATE["version"], f"expert weights[{u.idx}]")
            res.append((u.shard if u.n else u.frozen).view(shape))
        return res


for _i, (_layer, _, _mod, _gu, _dn, _k) in enumerate(EXPERT_LAYERS):
    _mod.site = Site(_layer, EXPERT_UNITS[2 * _i], EXPERT_UNITS[2 * _i + 1], _gu, _dn, _k)
    SITES.append(_mod.site)
if CUDA and SITES:
    for _p in peers:
        LINK[_p] = new_stream()


def balance(micro):
    """Decide which experts live together, before the first step of a fresh run: a layer lasts as long as the GPU with the most rows
    takes, and a router sends some experts many times the rows of others. micro: a micro-batch of this rank's training data as
    eval_micro takes it (every rank calls this); its forward counts the rows of every expert, summed over all ranks, and
    each layer's experts are dealt out from the busiest down, always to the GPU with the fewest rows so far that has a place
    left. The weights move accordingly. A resumed run keeps its checkpoint's arrangement."""
    if any(site.gate_up.order for site in SITES):
        return
    from mantle.engine.step import eval_micro

    PROBE["on"] = True
    eval_micro(*micro)
    PROBE["on"] = False
    counts = torch.stack([site.probe for site in SITES])
    dist.all_reduce(counts)
    before, after = [], []
    for site, c in zip(SITES, counts.tolist()):
        site.probe = None
        owner, rows = [[] for _ in range(GROUP_SIZE)], [0] * GROUP_SIZE
        for e in sorted(range(site.experts), key=lambda e: (-c[e], e)):
            q = min((q for q in range(GROUP_SIZE) if len(owner[q]) < site.own), key=lambda q: (rows[q], q))
            owner[q].append(e)
            rows[q] += c[e]
        mean = max(sum(c) / GROUP_SIZE, 1)
        before.append(max(sum(c[q * site.own: (q + 1) * site.own]) for q in range(GROUP_SIZE)) / mean)
        after.append(max(rows) / mean)
        _move(site, [e for part in owner for e in sorted(part)])
    if rank == 0:
        f = lambda v: f"{sum(v) / len(v):.2f} (worst layer {max(v):.2f})"
        print(f"expert parallelism: experts dealt out by the rows of {int(counts[0].sum()) // SITES[0].k} tokens; the busiest GPU over the mean "
              f"{f(before)} -> {f(after)}", flush=True)


def _move(site, order):
    """The site's units (weights as loaded, moments zero) into the order `order`."""
    for u in (site.gate_up, site.down):
        flat, ev, _ = gatherer.submit(gather, u, STATE["version"], torch.empty(u.n_pad + u.n_frozen_pad, dtype=DTYPE, device=dev)).result()
        wait(compute, ev)
        lo = place * site.own
        mine = flat.view(site.experts, -1)[torch.tensor(order[lo: lo + site.own], device=dev)].reshape(-1)
        if CUDA:
            torch.cuda.synchronize()
        dist.barrier()  # every rank has read the old arrangement
        (u.shard if u.n else u.frozen).copy_(mine)
        if u.n:
            u.master.copy_(mine[u.slice_at: u.slice_at + u.slice_len])
        u.order = list(order)
        if CUDA:
            torch.cuda.synchronize()
        dist.barrier()  # and has written the new one
    site.arrange(order)


# ----------------------------------------------------------------------------------------------- lanes
def _widest():
    return max(site.k for site in SITES), max(site.hidden for site in SITES)


def bytes_per_token():
    """What expert parallelism costs per token of the micro-batch (engine.micro_tokens = auto): the lanes (x and y for forwards of up to twice
    as many, an evaluation; g), and in the backward pass of a layer the group's x and g and the rows made of them, one per expert."""
    k, h = _widest()
    return h * (2 + 1 + 2 * GROUP_SIZE + 2 * GROUP_SIZE + 3 * k) * torch.empty(0, dtype=DTYPE).element_size()


def init_lanes(cap):
    """Allocate and exchange the lanes for micro-batches of at most `cap` tokens (an evaluation's: engine.eval_tokens). Called by every
    rank at the same point (memory.resolve_micro)."""
    if LANES["ready"]:
        return
    k, h = _widest()
    fwd = max(cap, knob("eval_tokens") or 2 * cap)
    LANES.update(forward=fwd, backward=cap)
    spec = {"x": (fwd * h, DTYPE), "g": (cap * h, DTYPE), "idx": (fwd * k, torch.int32), "w": (fwd * k, DTYPE),
            "y": (GROUP_SIZE * fwd * h, DTYPE), "dw": (GROUP_SIZE * cap * k, WIDE)}
    if CUDA:
        _exchange_gpu(spec)
    else:
        def shared(name, path):
            return torch.from_file(path, shared=True, size=spec[name][0], dtype=spec[name][1])

        MINE.update({name: shared(name, shared_file(f"_lane_{name}{rank}")) for name in spec})
        dist.barrier()
        THEIRS.update({p: {name: shared(name, BASE + f"_lane_{name}{p}") for name in spec} for p in peers})
    dist.barrier()
    LANES["counts"] = table("_expert_rows", np.int64, GROUP_SIZE + 1)  # the rows each rank has for every owner; its tokens
    LANES["ready"] = True
    if rank == 0:
        nbytes = sum(n * torch.empty(0, dtype=dt).element_size() for n, dt in spec.values())
        print(f"expert parallelism: {len(SITES)} layers, {SITES[0].experts} experts in shards of {SITES[0].own}; lanes {nbytes / 1e9:.2f} GB per GPU "
              f"({fwd} tokens forward, {cap} backward)", flush=True)


def _exchange_gpu(spec):
    from multiprocessing.reduction import ForkingPickler

    from mantle.kernels import moe as kernels

    MINE.update({name: torch.empty(n, dtype=dt, device=dev) for name, (n, dt) in spec.items()})
    MY_EVENTS.update(request=SharedEvent(), routing=SharedEvent())
    MY_ANSWERS.update({p: SharedEvent() for p in peers})
    handles = {name: e.handle() for name, e in MY_EVENTS.items()}, {p: e.handle() for p, e in MY_ANSWERS.items()}
    far = {name: Far.handle(MINE[name]) for name in ("idx", "w")}
    Path(shared_file(f"_lanes{rank}")).write_bytes(bytes(ForkingPickler.dumps((dict(MINE), handles, far))))
    dist.barrier()
    for p in peers:
        THEIRS[p], (events, answers), far = pickle.loads(Path(BASE + f"_lanes{p}").read_bytes())
        FAR[p] = {name: Far.open(*f) for name, f in far.items()}
        THEIR_EVENTS[p] = {name: SharedEvent(h) for name, h in events.items()}
        THEIR_ANSWERS[p] = SharedEvent(answers[rank])
    # what the kernels read there is what the peer wrote
    MINE["idx"][:4].copy_(torch.arange(10 * rank, 10 * rank + 4, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    dist.barrier()
    for p in peers:
        seen = kernels.collect([FAR[p]["idx"].first(4), MINE["idx"][:0]], [FAR[p]["w"].first(4), MINE["w"][:0]], 10 * p, 8)[0].tolist()
        if seen != [0, 1, 2, 3]:
            raise RuntimeError(f"expert parallelism: GPU {rank} does not see what GPU {p} wrote ({seen})")


def report():
    """How uneven the routing left the owners: rows of the busiest over the mean, all training forwards together and the worst layer."""
    if LOAD["sum"]:
        f = lambda d: d["max"] * GROUP_SIZE / d["sum"]
        worst = max(LOAD["layers"], key=lambda i: f(LOAD["layers"][i]))
        print(f"expert parallelism: rows of the busiest GPU over the mean {f(LOAD):.2f} (layer {worst}: {f(LOAD['layers'][worst]):.2f})", flush=True)


def close():
    PENDING.clear()
    for d in (MINE, THEIRS, FAR, THEIR_EVENTS, THEIR_ANSWERS):
        d.clear()


# ----------------------------------------------------------------------------------------------- transport
def _spin(r, counter, target, what):
    """Wait for a counter of another rank. These waits are short and happen twice per layer and pass: give the interpreter away (this
    rank's publishers raise the counters that the others wait for) without sleeping at first."""
    if COUNTERS[r, counter] >= target:
        return
    t0, n = time.time(), 0
    while COUNTERS[r, counter] < target:
        n += 1
        time.sleep(0 if n < 2000 else 2e-5)
        if n % 4096 == 0 and time.time() - t0 > 600:
            raise RuntimeError(f"rank{rank}: timed out waiting for {what} of rank{r} >= {target} (now {COUNTERS[r, counter]})")
    WAITED["experts"] += time.time() - t0


def _peer_streams():
    """A copy between two GPUs also uses the calling thread's current stream of the other device, by default that device's null stream,
    which waits for every other stream that this process has there (the gathers' and the reductions' copies) and holds them up
    in turn. Give each thread that gets here (the forward's, autograd's) streams of its own on the peers."""
    if not getattr(THREAD, "ready", False):
        THREAD.streams = [torch.cuda.Stream(device=THEIRS[p]["x"].device) for p in peers]
        for st in THREAD.streams:
            torch.cuda.set_stream(st)
        torch.cuda.set_device(dev)
        THREAD.ready = True


def _put(name, t):
    """t into the front of this rank's lane `name`, by a kernel: a copy inside the GPU goes through the copy engines, too, and the
    stream would now and then stand still behind a transfer from another GPU."""
    sum_into(MINE[name][: t.numel()], [t.reshape(-1)], add=False)


def _turn():
    """The group's places in the order in which this rank lays their tokens end to end: itself last."""
    return [(place + 1 + j) % GROUP_SIZE for j in range(GROUP_SIZE)]


def _peer(i):
    return my_group * GROUP_SIZE + i


def _fetch(name, width, sizes, what):
    """Lane `name` (rows of `width` elements) of the peers in _turn's order, sizes[j] rows each, as one local tensor; the copies run
    concurrently, one stream per peer, after the peer's event `what`. Returns the tensor and the events of the copies
    (_await)."""
    buf = torch.empty(sum(sizes[:-1]), width, dtype=MINE[name].dtype, device=dev)
    if CUDA:
        _peer_streams()
    gate, evs, a = event(), [], 0  # buf may be recycled memory that the current stream still reads
    for i, n in zip(_turn()[:-1], sizes):
        q, dst = _peer(i), buf[a: a + n]
        a += n
        src = THEIRS[q][name][: n * width].view(n, width)
        if not CUDA:
            dst.copy_(src)
        else:
            with torch.cuda.stream(LINK[q]):
                LINK[q].wait_event(gate)
                THEIR_EVENTS[q][what].hold(LINK[q])
                dst.copy_(src, non_blocking=True)
                evs.append(event(LINK[q]))
    return buf, evs


def _await(evs):
    for e in evs:
        torch.cuda.current_stream().wait_event(e)


def _deliver(sizes, seq, y, dw=None, reads=()):
    """The answers to request seq: every peer's rows of y (one per token, in _turn's order) and dw into its lanes, then its event and
    counter. reads: events of copies out of the requesters' lanes that y does not depend on (an answer allows the requester
    to write its lanes again). The copy runs on a stream of its own per peer, on the copy engines."""
    if CUDA:
        _peer_streams()
    done, a = event(), 0
    for i, n in zip(_turn()[:-1], sizes):
        q = _peer(i)
        parts = [("y", y[a: a + n], LANES["forward"])] + ([] if dw is None else [("dw", dw[a: a + n], LANES["backward"])])
        a += n

        def copy(lanes):
            for name, t, cap in parts:
                w = t.shape[1]
                # (a copy that converts is a kernel of this GPU, and those cannot write there: Far)
                assert t.dtype == lanes[name].dtype, f"lane {name}: {t.dtype} for {lanes[name].dtype}"
                lanes[name][place * cap * w: (place * cap + n) * w].view(n, w).copy_(t, non_blocking=True)

        if not CUDA:
            copy(THEIRS[q])
        else:
            with torch.cuda.stream(LINK[q]):
                LINK[q].wait_event(done)
                for ev in reads:
                    LINK[q].wait_event(ev)
                copy(THEIRS[q])
                MY_ANSWERS[q].record(LINK[q])
        COUNTERS[rank, ANSWERS + i] = seq
    if CUDA:
        for st in LINK.values():
            y.record_stream(st)
            if dw is not None:
                dw.record_stream(st)


def _post(what, counter, seq):
    """This rank's lanes will hold what the event `what` stands for when the work queued so far has run."""
    if CUDA:
        MY_EVENTS[what].record(torch.cuda.current_stream())
    COUNTERS[rank, counter] = seq


def _posted(counter, seq, what):
    """Wait until every rank of the group has posted."""
    for p in peers:
        _spin(p, counter, seq, what)


def _next():
    LANES["seq"] += 1
    return LANES["seq"]


def _parts(name, n, seq, own):
    """The group's partial results in lane `name`, n rows each, flat; the current stream goes on when they are there. own: this rank's.
    They stay where they are until this rank's next request."""
    for p in peers:
        _spin(p, ANSWERS + place, seq, "expert results")
        if CUDA:
            THEIR_ANSWERS[p].hold(torch.cuda.current_stream())
    cap = LANES["forward" if name == "y" else "backward"]
    w = MINE[name].numel() // (GROUP_SIZE * cap)
    return [own.reshape(-1) if i == place else MINE[name][i * cap * w: (i * cap + n) * w] for i in range(GROUP_SIZE)]


# ----------------------------------------------------------------------------------------------- the two passes
# K: the backend of the products and tables (kernels.moe or kernels.operators)
def begin(site, x, keep):
    """x (tokens, hidden) of this rank on its way to the group, the group's on its way here. keep: a backward pass follows."""
    if not LANES["ready"]:
        raise RuntimeError("expert parallelism: the lanes are not set up (memory.resolve_micro comes first)")
    n, cap = x.shape[0], LANES["backward" if keep else "forward"]
    if n > cap:
        raise SystemExit(f"mantle: a micro-batch of {n} tokens is larger than the experts' lanes ({cap}); engine.micro_tokens and "
                         "engine.eval_tokens bound them")
    seq = _next()
    _put("x", x)
    LANES["counts"][rank, GROUP_SIZE] = n
    _post("request", REQUESTS, seq)
    _posted(REQUESTS, seq, "expert request")
    sizes = [int(LANES["counts"][_peer(i), GROUP_SIZE]) for i in _turn()]
    return seq, sizes, *_fetch("x", site.hidden, sizes, "request")


def send_routing(site, ticket, w, idx, K):
    """This rank's routing (tokens, k) into its lanes."""
    n = idx.numel()
    if PROBE["on"]:
        c = torch.zeros(site.experts, dtype=torch.int64, device=dev).scatter_add_(0, idx.reshape(-1), torch.ones_like(idx).reshape(-1))
        site.probe = c if site.probe is None else site.probe + c
    count = K.place(idx, site.slot, site.own, GROUP_SIZE, MINE["idx"][:n], w, MINE["w"][:n])
    _post("routing", ROUTINGS, ticket[0])
    if CUDA:  # the rows every owner gets: the one thing the host has to know
        to_host(site.host, count)
        site.count = site.host, event()
    else:
        site.count = count, None


def serve(site, ticket, x, keep, K):
    """Run this rank's experts for the group and send the partial sums; x: this rank's own rows, whose turn comes when the peers'
    answers are on their way."""
    seq, sizes, xs, e_x = ticket
    k, turn, counts = site.k, _turn(), LANES["counts"]
    T = K if site.own < 256 else operators  # the kernels' sort keys are bytes
    _posted(ROUTINGS, seq, "routing")
    if CUDA:
        for p in peers:
            THEIR_EVENTS[p]["routing"].hold(torch.cuda.current_stream())
    # the pairs on this rank's experts, by expert; the others behind them
    if T is operators:
        lane = lambda name, i, n: (MINE if i == place else THEIRS[_peer(i)])[name][:n]
    else:
        lane = lambda name, i, n: MINE[name][:n] if i == place else FAR[_peer(i)][name].first(n)
    key, ws = T.collect(*([lane(name, i, n * k) for i, n in zip(turn, sizes)] for name in ("idx", "w")), place * site.own, site.own)
    key, order = torch.sort(key, stable=True)
    peer_tokens = sum(sizes[:-1])
    grp = T.groups(key, order, peer_tokens * k, site.own)
    (count, ready), site.count = site.count, None
    if ready is not None:
        ready.synchronize()
    counts[rank, : GROUP_SIZE] = count.numpy()
    COUNTERS[rank, ROWS] = seq
    _posted(ROWS, seq, "row counts")
    loads = counts[my_group * GROUP_SIZE: (my_group + 1) * GROUP_SIZE, : GROUP_SIZE].sum(0)  # rows of each owner
    total = int(loads[place])
    n_peer = total - int(counts[rank, place])
    if keep:  # every layer lasts as long as its busiest owner takes
        for d in (LOAD, LOAD["layers"].setdefault(site.layer, {"max": 0, "sum": 0})):
            d["max"] += int(loads.max())
            d["sum"] += int(loads.sum())
    m = T.row_maps(key, order, ws, grp, k, peer_tokens * k, total, n_peer, keep)
    if T is not K:  # the kernels read int32 indices
        m = {name: t.to(torch.int32) if t.dtype == torch.int64 else t for name, t in m.items()}
    finv = m["finv"].view(-1, k)
    w_gu, w_d = site.weights()

    def run(src, a, b, ends, inv):
        """Rows a .. b of the forward's order, whose tokens are rows of src: (gate | up, the sums per token)."""
        if a == b:  # no token goes to these experts
            return src.new_empty(0, site.two_inter), torch.zeros(inv.shape[0], site.hidden, dtype=src.dtype, device=src.device)
        sec = K.sections(ends)
        gu = K.grouped_rows(K.pick(src, m["ftok"][a:b]), w_gu, sec, False)
        return gu, K.gather_sum(K.grouped_rows(K.act_forward(gu, m["fwr"][a:b]), w_d, sec, False), inv)

    _await(e_x)
    gu_peer, y = run(xs, 0, n_peer, grp[1], finv[:peer_tokens])
    _deliver(sizes, seq, y)
    gu_own, site.my_part = run(x, n_peer, total, grp[2], finv[peer_tokens:])
    site.saved = (sizes, gu_peer, gu_own, m, K.sections(grp[0]) if total else None, total) if keep else None
    return seq


def result(site, seq, n):
    """The requester's output (tokens, hidden) as the owners' partial sums."""
    own, site.my_part = site.my_part, None
    return _parts("y", n, seq, own)


def begin_backward(site, x, g, K, s=None, v=None):
    """The requester's side: g (tokens, hidden), the gradient of the output, and x go to the group, the group's are on their way here when
    this returns. s, v: the shared expert's gate and output; returns the gradients of v and s (None without)."""
    sizes, total = site.saved[0], site.saved[-1]
    n, h = x.shape
    seq = _next()
    dv = ds = None
    if v is None:
        _put("g", g)
    else:
        dv, ds = K.split(g, s, v, MINE["g"][: n * h])
    _put("x", x)
    _post("request", REQUESTS, seq)
    _posted(REQUESTS, seq, "expert request")
    gs, e_g = _fetch("g", h, sizes, "request")
    xs, e_x = _fetch("x", h, sizes, "request") if site.trained and total else (None, [])  # needed last, lands meanwhile
    site.asked = seq, n, gs, g, e_g, xs, x, e_x
    return dv, ds


def serve_backward(site, K):
    """The server's side, after begin_backward. Returns the gradient of x as the owners' partial sums and that of the routing weights
    (tokens, k)."""
    sizes, gu_peer, gu_own, m, sec, total = site.saved
    seq, n, gs, g, e_g, xs, x, e_x = site.asked
    site.saved = site.asked = None
    k, peer_tokens = site.k, sum(sizes[:-1])
    w_gu, w_d = site.weights()
    _await(e_g)
    if total:
        gs = K.gather2(gs, g, m["tok"])
        dgu, hw, dw = K.act_backward2(gu_peer, gu_own, m["perm"], K.grouped_rows(gs, w_d, sec, True), m["wr"])
        del gu_peer, gu_own
        inv = m["inv"].view(-1, k)
        dx = K.gather_sum(K.grouped_rows(dgu, w_gu, sec, True), inv)
        dw = K.take(dw, inv)
    else:
        dx = torch.zeros(peer_tokens + n, site.hidden, dtype=x.dtype, device=x.device)
        dw = torch.zeros(peer_tokens + n, k, dtype=WIDE, device=dev)
    _deliver(sizes, seq, dx, dw, e_x)
    if site.trained:  # while the results travel: the weight gradients
        while len(PENDING) >= 2 * knob("expert_pending"):
            ev = PENDING.popleft().result()
            if ev is not None:
                ev.synchronize()
        if total:
            _await(e_x)
            d_down = K.grouped_weight(gs, hw, sec)
            d_gate_up = K.grouped_weight(dgu, K.gather2(xs, x, m["tok"]), sec)
        else:
            d_down = torch.zeros(site.own, site.hidden, site.two_inter // 2, dtype=DTYPE, device=dev)
            d_gate_up = torch.zeros(site.own, site.two_inter, site.hidden, dtype=DTYPE, device=dev)
        for u, d in ((site.down, d_down), (site.gate_up, d_gate_up)):
            d = d.reshape(-1)
            if CUDA:
                d.record_stream(s_reduce)
            PENDING.append(reducer.submit(_reduce, u, event(), STATE["step"] if STATE["last_micro"] else 0, d))
    dx, dws = _parts("y", n, seq, dx[peer_tokens:]), _parts("dw", n, seq, dw[peer_tokens:])
    dw = torch.empty(n * k, dtype=dws[0].dtype, device=dev)
    sum_into(dw, dws, add=False)
    return [t.view(n, site.hidden) for t in dx], dw.view(n, k)


def _reduce(u, done, last, flat):
    """On the worker reducer: the group's gradient of an expert unit into its sums. It was launched two layers ahead of the GPU: this
    thread waits for it, not its stream, which would hold a hardware queue all the time."""
    if done is not None:
        done.synchronize()
    gradients.reduce(u, None, None, done, last, flat)
    return event(s_reduce)
