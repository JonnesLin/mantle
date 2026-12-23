# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The first weights: from the base model's files, or the state of a checkpoint (whatever topology wrote it). Every rank reads only
its own shard of each unit."""
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from mantle import checkpoint
from mantle import lora as _lora
from mantle.engine.counters import COUNTERS, SLICES, WEIGHTS
from mantle.engine.group import RING
from mantle.engine.machine import CROSS_DTYPE, DTYPE, PINNED, STATE, WIDE, dev, place, rank, world
from mantle.engine.settings import CFG, CUDA, EVERY_MICRO, MODEL_PATH, MOMENTS, knob
from mantle.engine.units import ALL, EXPERT_UNITS, LORA, N_UNITS

_t0 = time.time()


def unit_meta():
    """The units as a checkpoint's meta.json describes them."""
    return [{"kind": u.kind, "n": u.n, "n_pad": u.n_pad, "shard_len": u.shard_len, "slice_len": u.slice_len,
             "layout": [[name, off, k, list(shape), key] for (name, off, k, shape), key in zip(u.layout, u.keys)],
             **({"order": u.order} if u.order else {})} for u in ALL]


_reader = checkpoint.StateReader(CFG["resume_dir"]) if CFG.get("resume_dir") else None
START_STEP = _reader.step if _reader else 0  # optimizer steps behind us; the versions of the weights continue from there
# AdamW's bias correction counts the updates since its moments were zero: a resume without stored moments restarts that count.
MOMENTS_SINCE = (_reader.meta.get("moments_since", 0) if _reader.has("m") and _reader.has("v") else START_STEP) if _reader else 0
if _reader is not None:
    _reader.check(unit_meta())
    for _u in EXPERT_UNITS:
        _u.order = _reader.units[_u.idx].get("order")
_index = checkpoint.tensor_files(MODEL_PATH)  # (a resumed run reads its frozen parameters from the base model again)
_adapters = _lora.Initial(CFG["lora"], LORA) if LORA is not None and _reader is None else None  # their starting values
_frozen_shape = {key: shape for u in ALL for (_, _, _, shape), key in zip(u.frozen_layout, u.frozen_keys)}
_open = {}


def _file(name):
    if name not in _open:
        _open[name] = safe_open(str(Path(MODEL_PATH) / name), "pt", device="cpu")
    return _open[name]


def read_flat(key, a, b, shape):
    """Elements [a, b) of the row-major flattening of checkpoint tensor `key` (reads only the rows needed); of an adapter tensor: its
    starting values."""
    if _adapters is not None and _adapters.from_base(key):  # a DoRA magnitude: the base weight's row norms
        base_key = key[: -len(_lora.MAG)] + ".weight"
        cols = _frozen_shape[base_key][1]
        rows = read_flat(base_key, a * cols, b * cols, _frozen_shape[base_key]).view(b - a, cols)
        wide = torch.float64 if rows.dtype == torch.float64 else torch.float32
        return torch.linalg.vector_norm(rows.to(torch.float64), dim=1).to(wide)
    if _adapters is not None and _adapters.has(key):
        return _adapters.flat(key, shape)[a:b]
    row = math.prod(shape[1:])
    if key not in _index and checkpoint.per_expert(key, _index):
        # A mixture-of-experts checkpoint that stores every expert's three matrices as tensors of their own
        # (...experts.<e>.gate_proj.weight; the model has them stacked, (experts, 2 inter, hidden) = gate over up and
        # (experts, hidden, inter)): the experts that [a, b) touches, put together.
        e0, e1 = a // row, (b - 1) // row + 1
        parts = [_file(_index[name]).get_tensor(name).reshape(-1) for e in range(e0, e1) for name in checkpoint.per_expert(key, _index, e)]
        return torch.cat(parts)[a - e0 * row: b - e0 * row]
    if key not in _index:
        raise SystemExit(f"mantle: {MODEL_PATH} has no tensor {key}")
    stored = _file(_index[key]).get_slice(key)
    if len(shape) <= 1:
        return stored[a:b].reshape(-1)
    r0, r1 = a // row, (b - 1) // row + 1
    return stored[r0:r1].reshape(-1)[a - r0 * row: b - r0 * row]


def _in_order(u, read, a, b):
    """Elements [a, b) of unit u's flat vector from read(a, b), which knows the model's order (u.order: experts)."""
    return checkpoint.rearranged(read, u.order, (u.n + u.n_frozen) // len(u.order), a, b) if u.order else read(a, b)


def _shard(u, layout, keys, length):
    """This rank's shard of a flat vector, from the base model."""
    lo, hi = place * length, (place + 1) * length
    res = torch.zeros(length, dtype=DTYPE)
    for (_, off, k, shape), key in zip(layout, keys):
        a, b = max(off, lo), min(off + k, hi)
        if a < b:
            res[a - lo: b - lo] = _in_order(u, lambda x, y: read_flat(key, x, y, shape), a - off, b - off).to(DTYPE)
    return res


for _u in ALL:
    _lo = place * _u.shard_len
    if _reader is None:
        _u.shard.copy_(_shard(_u, _u.layout, _u.keys, _u.shard_len))
        _mine = _u.mine.to(WIDE)
    else:
        _full = torch.from_numpy(_in_order(_u, lambda x, y: _reader.read("master", _u.idx, x, y), _lo, _lo + _u.shard_len))  # as stored
        _u.shard.copy_(_full.to(DTYPE))
        _mine = _full[_u.slice_at: _u.slice_at + _u.slice_len]
        del _full
    if _u.n_frozen:
        _u.frozen.copy_(_shard(_u, _u.frozen_layout, _u.frozen_keys, _u.frozen_len))
    # The gradient's sums over the shard: the slice this rank updates in fp32; those of the twins in the exchange's dtype (bf16
    # on GPUs: that is how they cross anyway; half the memory of fp32).
    _u.grad = torch.zeros(_u.slice_len, dtype=WIDE, device=dev)
    _u.grad_twins = None if EVERY_MICRO else torch.zeros(_u.shard_len - _u.slice_len, dtype=CROSS_DTYPE, device=dev)
    _u.master = torch.empty(_u.slice_len, dtype=WIDE, device=dev).copy_(_mine)
    del _mine
    for _name in ("m", "v"):
        _t = torch.zeros(_u.slice_len, dtype=torch.bfloat16 if CUDA and MOMENTS == "bf16" else WIDE, device=dev)
        if _reader is not None and _reader.has(_name):
            _a = _lo + _u.slice_at
            _t.copy_(torch.from_numpy(_in_order(_u, lambda x, y: _reader.read(_name, _u.idx, x, y), _a, _a + _u.slice_len)))
        setattr(_u, _name, _t)
_open.clear()
_reader = None
STATE["version"] = 2 * START_STEP  # what this rank's shard and slices are at
for _u in ALL:
    COUNTERS[rank, WEIGHTS + _u.idx] = COUNTERS[rank, SLICES + _u.idx] = 2 * START_STEP if _u.n else 1 << 60  # (nothing to update: any version)
if CUDA:
    torch.cuda.synchronize()
dist.barrier()  # every rank's shard is loaded before anybody pulls
load_seconds = time.time() - _t0
if rank == 0:
    _n, _nf = sum(u.n for u in ALL), sum(u.n_frozen for u in ALL)
    print(f"loaded in {load_seconds:.0f}s" + (f" from {CFG['resume_dir']} (step {START_STEP})" if CFG.get("resume_dir") else "")
          + f": {N_UNITS} units" + (f" + {len(EXPERT_UNITS)} of experts" if EXPERT_UNITS else "") + f", {(_n + _nf) / 1e9:.3f}B parameters"
          + (f" ({_n / 1e6:.1f}M trainable: LoRA r={LORA['r']} on {', '.join(LORA['targets'])}"
             + (f" of layers {LORA['first_layer']}..{LORA['n_layers'] - 1}" if LORA.get("first_layer") else "") + ")" if LORA else "")
          + f"; gradient ring {RING.numel() * RING.element_size() / 1e9:.1f} GB; memory {torch.cuda.memory_allocated() / 1e9 if CUDA else 0:.1f} GB", flush=True)
if CUDA and rank in (0, world - 1):
    print(f"rank{rank} CPUs: {PINNED}", flush=True)


def state_sums():
    """engine.state_sums: sums of |x| over this rank's slices of the master weights and moments and over its shard (printed by rank 0
    after loading and at every save: what a resume must reproduce)."""
    return {kind: float(sum(getattr(u, kind).double().abs().sum() for u in ALL)) for kind in ("master", "m", "v", "shard")}


if knob("state_sums") and rank == 0:
    print("STATE_SUM load", START_STEP, json.dumps(state_sums()), flush=True)
