# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""A pretend GPU: the engine's CUDA branches on a machine without one.

    RANK=.. WORLD_SIZE=.. ... PRETEND_DIR=.. python tests/pretend_gpu.py      one rank; test_pretend_gpu.py starts them

Everything that only exists with CUDA is replaced: streams and events (all work is done at once, an event remembers whether it was
recorded), the calls to the CUDA runtime library that the engine makes through ctypes, memory exchanged by IPC handles (shared CPU
memory), flash-attn, and the Triton kernels (kernels/operators.py, the same functions in PyTorch operators). Tensors are ordinary CPU
tensors, in bf16 as on a GPU. Then the trainer runs with launch.device=cuda. That finds wiring errors: names, arguments, shapes, a
counter that is never raised, an event waited for before it was recorded. It says nothing about ordering between streams, speed, or
the kernels.
"""
import builtins
import contextlib
import ctypes
import io
import os
import pickle
import sys
import threading
import time
import types
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing

CPU = torch.device("cpu")
HOST = []  # address ranges of pinned and shared host memory; everything else counts as device memory
FAR = {}  # pretended address of another process's memory -> its storage here
USED = set()  # what of all this was called


# ----------------------------------------------------------------------------------------------- streams, events, memory
class Stream:
    def __init__(self, device=None, priority=0):
        self.device, self.cuda_stream = device or CPU, id(self) & 0x7FFFFFFF

    def wait_event(self, e):
        assert e.t is not None, "a stream waits for an event that was never recorded"

    def synchronize(self):
        pass


class Event:
    def __init__(self, enable_timing=False):
        self.t, self.timing = None, enable_timing

    def record(self, stream=None):
        self.t = time.time()

    def synchronize(self):
        assert self.t is not None, "the host waits for an event that was never recorded"

    def elapsed_time(self, other):
        assert self.timing and other.timing and self.t is not None and other.t is not None
        return (other.t - self.t) * 1e3


NOW, DEFAULT = threading.local(), Stream()


@contextlib.contextmanager
def stream(s):
    old, NOW.s = getattr(NOW, "s", DEFAULT), s
    try:
        yield
    finally:
        NOW.s = old


def set_stream(s):
    NOW.s = s


def is_host(t):
    p = t.untyped_storage().data_ptr()
    return any(a <= p < b for a, b in HOST)


def host(t):
    p = t.untyped_storage().data_ptr()
    HOST.append((p, p + max(t.untyped_storage().nbytes(), 1)))
    return t


class _DeviceMeta(type):
    def __instancecheck__(cls, x):
        return isinstance(x, _device)

    def __call__(cls, *a, **k):
        return CPU if a and str(a[0]).startswith("cuda") else _device(*a, **k)


_device, _empty, _from_file, _open, _CDLL = torch.device, torch.empty, torch.from_file, builtins.open, ctypes.CDLL


class FakeDevice(metaclass=_DeviceMeta):
    pass


def empty(*a, pin_memory=False, **k):
    t = _empty(*a, **k)
    return host(t) if pin_memory else t


def fake_open(path, *a, **k):
    return io.StringIO("7f00 r-xp /pretend/libcudart.so.13\n") if str(path) == "/proc/self/maps" else _open(path, *a, **k)


# ----------------------------------------------------------------------------------------------- the CUDA runtime library
class _Fn:
    def __init__(self, name, fn):
        self.name, self.fn, self.argtypes = name, fn, None

    def __call__(self, *a):
        USED.add(self.name)
        assert self.argtypes is None or len(a) == len(self.argtypes), (self.name, len(a), self.argtypes)
        return self.fn(*a) or 0


def _memcpy(dst, src, n, kind, _stream):
    on_host = lambda p: any(a <= p < b for a, b in HOST)
    assert (kind == 1 and on_host(src) and not on_host(dst)) or (kind == 2 and on_host(dst) and not on_host(src)), "the copy's direction"
    ctypes.memmove(dst, src, n)


def _new_event(ref, *_):
    ref._obj.value = 4096 + len(USED)


def _handle_file(name):
    return Path(os.environ["PRETEND_DIR"]) / name


def _share_cuda(storage):
    """(device, handle, size, offset): the handle names a file that says where the memory is."""
    name = uuid.uuid4().hex * 2
    _handle_file(name).write_bytes(pickle.dumps(storage._share_filename_cpu_()))
    return 0, b"\0\0" + name.encode(), storage.nbytes(), 0


def _open_memory(ref, handle, flags):
    where = _handle_file(ctypes.string_at(ctypes.byref(handle), 64).decode()).read_bytes()
    ref._obj.value = base = (len(FAR) + 1) << 44
    FAR[base] = torch.UntypedStorage._new_shared_filename_cpu(*pickle.loads(where))


_lib = types.SimpleNamespace(**{name: _Fn(name, fn) for name, fn in {
    "cudaHostRegister": lambda p, n, f: None, "cudaMemcpyAsync": _memcpy, "cudaEventCreateWithFlags": _new_event, "cudaIpcGetEventHandle": lambda h, e: None,
    "cudaIpcOpenEventHandle": _new_event, "cudaEventRecord": lambda e, s: None, "cudaStreamWaitEvent": lambda s, e, f: None, "cudaIpcOpenMemHandle": _open_memory}.items()})


class FakeProfile:
    def __init__(self, activities):
        self.open = False

    def __enter__(self):
        self.open = True

    def __exit__(self, *a):
        self.open = False

    def export_chrome_trace(self, path):
        assert not self.open
        Path(path).write_text("{}")


# ----------------------------------------------------------------------------------------------- the kernels
def common():
    """kernels/common.py in PyTorch."""
    def adamw_step(p, g, m, v, w, clip, step, lr, betas, eps, weight_decay, mode="full"):
        assert clip.dim() == 0 and mode in ("full", "dry", "state")
        gg = g.float() * clip
        pp, mm, vv = p * (1 - lr * weight_decay), m.float(), v.float()
        mm = mm + (gg - mm) * (1 - betas[0])
        vv = vv * betas[1] + gg * gg * (1 - betas[1])
        pp = pp - lr / (1 - betas[0] ** step) * mm / (vv.sqrt() / (1 - betas[1] ** step) ** 0.5 + eps)
        if mode != "dry":
            p.copy_(pp), m.copy_(mm), v.copy_(vv), g.zero_()
        if mode != "state":
            w.copy_(pp)

    def sum_into(dst, srcs, add=True):
        total = sum(s.float() for s in srcs)
        dst.copy_(dst.float() + total if add else total)

    def ce_lse(logits, labels):
        x = logits.float()
        m = x.max(-1).values
        return m, (x - m[:, None]).exp().sum(-1), x.gather(1, labels[:, None])[:, 0]

    def ce_grad_(logits, labels, m, s, weight):
        p = (logits.float() - m[:, None]).exp() / s[:, None]
        p.scatter_add_(1, labels[:, None], torch.full((len(labels), 1), -1.0))
        return logits.copy_(p * weight[:, None])

    def to_host(dst, src):
        assert dst.is_pinned() and not src.is_pinned() and dst.dtype == src.dtype and dst.numel() == src.numel() <= 256
        dst.copy_(src)

    def from_host(dst, src):
        assert src.is_pinned() and not dst.is_pinned() and dst.dtype == src.dtype and dst.numel() == src.numel()
        dst.copy_(src.view(dst.shape))
    return dict(adamw_step=adamw_step, sum_into=sum_into, ce_lse=ce_lse, ce_grad_=ce_grad_, to_host=to_host, from_host=from_host)


def near(x):
    """A tensor over what experts.Far points to."""
    if torch.is_tensor(x):
        return x
    base = max(b for b in FAR if b <= x.ptr)
    return _empty(0, dtype=x.dtype).set_(FAR[base], (x.ptr - base) // _empty(0, dtype=x.dtype).element_size(), (x.n,))


def collect(idxs, ws, lo, n_own):
    from mantle.kernels import operators

    USED.add("kernels.moe.collect")
    assert n_own < 256 and all(i.dtype == torch.int32 for i in idxs)
    key, w = operators.collect([near(i) for i in idxs], [near(w) for w in ws], lo, n_own)
    return key.to(torch.uint8), w


def rule_forward(q, k, v, g, beta, row, heads):
    """The tables that flash-linear-attention's kernels read are the row's conversations and their chunks."""
    from mantle.kernels import operators

    USED.add("kernels.delta_net.rule_forward")
    assert row.bounds.tolist() == torch.tensor([0, *row.lens]).cumsum(0).tolist()
    assert row.chunks.tolist() == [[i, j] for i, n in enumerate(row.lens) for j in range((n + 63) // 64)]
    return operators.rule_forward(q, k, v, g, beta, row, heads)


def flash_attn_varlen_func(q, k, v, cu_q, cu_k, longest_q, longest_k, causal=False):
    from mantle.models.layers import attention_ref

    USED.add("flash_attn")
    assert causal and cu_q is cu_k and cu_q.dtype == torch.int32 and cu_q[-1] == len(q) and longest_q == longest_k == int(cu_q.diff().max())
    seg = torch.repeat_interleave(torch.arange(len(cu_q) - 1), cu_q.diff())
    return attention_ref(q, k, v, (seg[:, None] == seg[None, :]).tril())


def install_kernels():
    import mantle.kernels as package
    from mantle.kernels import operators

    def module(name, **functions):
        m = types.ModuleType(name)
        vars(m).update(functions)
        sys.modules[name] = m
        if name.startswith("mantle."):
            setattr(package, name.rpartition(".")[2], m)

    ops = {n: f for n, f in vars(operators).items() if isinstance(f, types.FunctionType)}
    module("flash_attn", flash_attn_varlen_func=flash_attn_varlen_func)
    module("mantle.kernels.common", **common())
    module("mantle.kernels.decoder", MAX_COLS=8192, **ops)
    module("mantle.kernels.lora", **ops)
    module("mantle.kernels.moe", **{**ops, "collect": collect})
    module("mantle.kernels.delta_net", **{**ops, "rule_forward": rule_forward, "check": lambda heads: None})


def install():
    c = torch.cuda
    c.Stream, c.Event, c.stream, c.set_stream = Stream, Event, stream, set_stream
    c.current_stream = lambda *a: getattr(NOW, "s", DEFAULT)
    c.set_device, c.current_device = (lambda d: None), (lambda: CPU.index)
    c.synchronize = c.empty_cache = c.reset_peak_memory_stats = lambda *a: None
    c.memory_stats = lambda *a: {"allocated_bytes.all.peak": 7, "reserved_bytes.all.peak": 9, "num_alloc_retries": 0}
    c.memory_allocated = c.memory_reserved = lambda *a: 0
    c.mem_get_info = lambda *a: (int(5e9), int(6e9))  # (what the arena then "takes" is lazily mapped)
    c.get_device_properties = lambda d: types.SimpleNamespace(pci_domain_id=0, pci_bus_id=1, pci_device_id=0)
    torch.device, torch.empty, torch.from_file = FakeDevice, empty, lambda *a, **k: host(_from_file(*a, **k))
    torch.Tensor.is_cuda = property(lambda t: not is_host(t))
    torch.Tensor.is_pinned = lambda t, *a: is_host(t)
    torch.Tensor.pin_memory = lambda t, *a: host(t.clone())
    torch.Tensor.record_stream = lambda t, s: None
    torch.UntypedStorage._share_cuda_ = _share_cuda
    builtins.open, ctypes.CDLL = fake_open, lambda path, *a, **k: _lib if "libcudart" in str(path) else _CDLL(path, *a, **k)
    init = dist.init_process_group
    dist.init_process_group = lambda backend=None, *a, **k: init("gloo", *a, **k)
    torch.multiprocessing.set_sharing_strategy("file_system")
    from torch import profiler

    profiler.profile = FakeProfile
    install_kernels()


if __name__ == "__main__":
    install()
    from mantle import trainer

    trainer.main()
    if os.environ["RANK"] == "0":
        print("PRETEND called", " ".join(sorted(USED)), flush=True)
