# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""An interpreter for the part of Triton's language that mantle/kernels uses, in numpy: the kernels' own source runs, one program after the
other, on a machine without a GPU.

It checks more than a GPU would: a load or store outside the tensor it belongs to, a register that is used after a masked load without
`other` (NaN), two programs storing to the same place, a tile whose size is not a power of two, a launch without a constant or with an
unknown argument. It does not check that the kernel compiles, nor anything about speed.
"""
import functools
import inspect
import itertools
import sys
import types

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------- types
class DType:
    def __init__(self, name, np_type):
        self.name, self.np, self.element_ty = name, np_type, self

    def __repr__(self):
        return self.name


DTYPES = {n: DType(n, t) for n, t in dict(bfloat16=np.float32, float32=np.float32, float64=np.float64, int32=np.int32, int64=np.int64, uint8=np.uint8, uint32=np.uint32,
                                          int1=np.bool_).items()}
OF_NUMPY = {np.dtype(d.np): d for n, d in DTYPES.items() if n != "bfloat16"}
OF_TORCH = {getattr(torch, n): d for n, d in DTYPES.items() if n not in ("int1",)}


def round_bf16(x):
    """float32 -> the nearest bf16, as float32 (ties to even)."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32) if np.ndim(x) else np.array([x], dtype=np.float32).view(np.uint32)
    out = (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
    return out if np.ndim(x) else out[0]


# ----------------------------------------------------------------------------------------------- registers
class Reg:
    """A tile of values. bf16 ones are float32 numbers that bf16 can represent."""
    __array_priority__ = 100

    def __init__(self, a, dtype=None):
        self.a = np.asarray(a)
        self.dtype = dtype or OF_NUMPY[self.a.dtype]

    shape = property(lambda self: self.a.shape)

    def to(self, dtype, bitcast=False):
        if bitcast:
            return Reg(self.a.view(dtype.np) if self.a.ndim else self.a.reshape(1).view(dtype.np)[0], dtype)
        if dtype.name == "bfloat16":
            return Reg(round_bf16(self.a.astype(np.float32)), dtype)
        return Reg(self.a.astype(dtype.np), dtype)

    def __getitem__(self, i):
        return Reg(self.a[i], self.dtype)

    def __bool__(self):
        assert self.a.ndim == 0, "a branch on a tile"
        return bool(self.a)

    def __index__(self):
        assert self.a.ndim == 0
        return int(self.a)

    __int__ = __index__

    def __neg__(self):
        return Reg(-self.a)

    def __invert__(self):
        return Reg(~self.a)


def raw(x):
    return x.a if isinstance(x, Reg) else x


def _operator(name):
    fn = getattr(np.ndarray, name)

    def op(self, other):
        if isinstance(other, Ptr):
            return NotImplemented
        with np.errstate(all="ignore"):
            res = getattr(self.a, name)(raw(other)) if self.a.ndim else fn(np.asarray(self.a), raw(other))
        assert res is not NotImplemented, (name, self.a.dtype, raw(other))
        return Reg(res)
    return op


for _n in ("add", "sub", "mul", "truediv", "floordiv", "mod", "and", "or", "xor", "rshift", "lshift"):
    setattr(Reg, f"__{_n}__", _operator(f"__{_n}__"))
    setattr(Reg, f"__r{_n}__", _operator(f"__r{_n}__"))
for _n in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Reg, f"__{_n}__", _operator(f"__{_n}__"))
Reg.__hash__ = None


# ----------------------------------------------------------------------------------------------- memory
class Memory:
    """The tensor a kernel was given, from its first element to the end of its storage, and who stored where."""

    def __init__(self, t):
        self.dtype = OF_TORCH[t.dtype]
        flat = torch.empty(0, dtype=t.dtype).set_(t.untyped_storage(), t.storage_offset(), (t.untyped_storage().nbytes() // t.element_size() - t.storage_offset(),))
        # the last element that belongs to the tensor: what lies behind it in the storage is somebody else's
        self.end = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride())) if t.numel() else 0
        self.a = (flat.view(torch.uint16) if t.dtype == torch.bfloat16 else flat).numpy()
        self.program, self.writer = 0, np.zeros(self.end, dtype=np.int32)  # the program that stored an element, from 1

    def read(self, i):
        x = self.a[i]
        return (x.astype(np.uint32) << 16).view(np.float32) if self.dtype.name == "bfloat16" else x

    def write(self, i, x):
        before = self.writer[i]
        assert ((before == 0) | (before == self.program)).all(), "two programs store to the same element"
        self.writer[i] = self.program
        self.a[i] = (round_bf16(x.astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16) if self.dtype.name == "bfloat16" else x.astype(self.dtype.np)


class Ptr:
    def __init__(self, memory, offset=0):
        self.memory, self.offset = memory, offset
        self.dtype = types.SimpleNamespace(element_ty=memory.dtype)

    def __add__(self, x):
        return Ptr(self.memory, raw(Reg(np.asarray(self.offset)) + x))

    def __sub__(self, x):
        return self + -x

    def places(self, mask, shape=None):
        at = np.asarray(self.offset)
        shape = np.broadcast_shapes(at.shape, np.shape(raw(mask)) if mask is not None else (), shape or ())
        at, on = np.broadcast_to(at, shape), np.broadcast_to(True if mask is None else raw(mask), shape)
        inside = at[on] if shape else (at.reshape(1) if on else at.reshape(1)[:0])
        assert not inside.size or (inside.min() >= 0 and inside.max() < self.memory.end), f"outside the tensor: {inside.min()} .. {inside.max()} of {self.memory.end}"
        return at, on


# ----------------------------------------------------------------------------------------------- the language
def _elementwise(fn):
    def op(self, x, *more):
        with np.errstate(all="ignore"):
            return Reg(fn(raw(x), *map(raw, more)))
    return op


class Language(types.ModuleType):
    constexpr = "constexpr"

    def __init__(self):
        super().__init__("triton.language")
        vars(self).update(DTYPES)
        self.at, self.grid = None, None

    # programs
    def program_id(self, axis):
        return Reg(np.int32(self.at[axis] if axis < len(self.at) else 0))

    def num_programs(self, axis):
        return Reg(np.int32(self.grid[axis] if axis < len(self.grid) else 1))

    # tiles
    def arange(self, a, b):
        assert (b - a) & (b - a - 1) == 0, f"a tile of {b - a}"
        return Reg(np.arange(a, b, dtype=np.int32))

    def zeros(self, shape, dtype):
        return self.full(shape, 0, dtype)

    def full(self, shape, value, dtype):
        return Reg(np.full(tuple(map(int, shape)), value, dtype=dtype.np), dtype)

    static_range = staticmethod(range)

    def cdiv(self, a, b):
        return Reg(-(np.asarray(raw(a)) * -1 // np.asarray(raw(b)))) if isinstance(a, Reg) or isinstance(b, Reg) else -(-a // b)

    # memory
    def load(self, ptr, mask=None, other=None, **hints):
        at, on = ptr.places(mask)
        t = ptr.memory.dtype
        nothing = np.nan if t.np in (np.float32, np.float64) else np.iinfo(t.np).max if t.np is not np.bool_ else True
        out = np.full(at.shape, raw(other) if other is not None else nothing, dtype=t.np)
        if out.ndim:
            out[on] = ptr.memory.read(at[on])
        elif on:
            out = ptr.memory.read(at.reshape(1))[0]
        return Reg(out, t)

    def store(self, ptr, value, mask=None, **hints):
        value = np.asarray(raw(value))
        at, on = ptr.places(mask, value.shape)
        value = np.broadcast_to(value, at.shape)
        if at.ndim:
            at, value = at[on], value[on]
        else:
            at, value = (at.reshape(1), value.reshape(1)) if on else (at.reshape(1)[:0], value.reshape(1)[:0])
        assert value.dtype.kind != "f" or not np.isnan(value).any(), "NaN is stored: a masked load without `other`?"
        ptr.memory.write(at, value)

    def atomic_add(self, ptr, value):
        at, _ = ptr.places(None)
        np.add.at(ptr.memory.a, at, raw(value))

    # elementwise
    def where(self, c, a, b):
        return Reg(np.where(raw(c), raw(a), raw(b)) if isinstance(a, Reg) or isinstance(b, Reg) else np.where(raw(c), np.int32(a), np.int32(b)))

    sqrt, exp, maximum, minimum = map(_elementwise, (np.sqrt, np.exp, np.maximum, np.minimum))

    # over an axis
    def sum(self, x, axis):
        return Reg(np.sum(x.a, axis=axis, dtype=np.int32 if x.a.dtype == np.bool_ else x.a.dtype))

    def cumsum(self, x, axis):
        return Reg(np.cumsum(x.a, axis=axis, dtype=x.a.dtype))

    def max(self, x, axis, return_indices=False):
        m = Reg(np.max(x.a, axis=axis), x.dtype)
        return (m, Reg(np.argmax(x.a, axis=axis).astype(np.int32))) if return_indices else m

    def trans(self, x):
        return Reg(x.a.T, x.dtype)

    def dot(self, a, b):
        return Reg((a.a.astype(np.float32) @ b.a.astype(np.float32)).astype(np.float32))


tl = Language()


# ----------------------------------------------------------------------------------------------- kernels
def _range(*a):
    for i in range(*(int(x) if isinstance(x, Reg) else x for x in a)):
        yield Reg(np.int32(i))


class Kernel:
    OPTIONS = {"num_warps", "num_stages", "enable_fp_fusion"}

    def __init__(self, fn):
        functools.update_wrapper(self, fn)
        self.fn, self.signature = fn, inspect.signature(fn)
        self.constants = {n for n, p in self.signature.parameters.items() if p.annotation == "constexpr"}

    def __call__(self, *a, **k):
        """From another kernel; loop variables are registers there."""
        fn = types.FunctionType(self.fn.__code__, {**self.fn.__globals__, "range": _range}, self.fn.__name__, self.fn.__defaults__, self.fn.__closure__)
        return fn(*a, **k)

    def __getitem__(self, grid):
        def launch(*a, **k):
            k = {n: v for n, v in k.items() if n not in self.OPTIONS}
            bound = self.signature.bind(*a, **k)
            for n, v in bound.arguments.items():
                assert n not in self.constants or isinstance(v, (int, bool)), f"{self.fn.__name__}: the constant {n} is {v!r}"
            memory = {}
            for v in filter(torch.is_tensor, bound.arguments.values()):
                key, m = (v.data_ptr(), v.dtype), Memory(v)
                if key not in memory or memory[key].end < m.end:
                    memory[key] = m
            args = {n: Ptr(memory[v.data_ptr(), v.dtype]) if torch.is_tensor(v) else v for n, v in bound.arguments.items()}
            before = tl.at, tl.grid
            tl.grid = tuple(map(int, grid))
            for number, at in enumerate(itertools.product(*map(range, tl.grid)), 1):
                tl.at = at
                for m in memory.values():
                    m.program = number
                self(**args)
            tl.at, tl.grid = before
        return launch


def install():
    """`import triton` gives this from now on."""
    module = types.ModuleType("triton")
    module.jit, module.language, module.__version__ = Kernel, tl, "pretended"
    module.cdiv = lambda a, b: -(-a // b)
    module.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length() if n > 1 else 1
    sys.modules["triton"], sys.modules["triton.language"] = module, tl
