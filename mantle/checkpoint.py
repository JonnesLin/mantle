# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Checkpoints and exports. Every rank writes the slices that it owns; any number of GPUs, in groups of any size, can read them.

A checkpoint directory:

    meta.json                  the step, the ranks and their group size, per unit its sizes and the layout of its parameters
    rank000.master.bin         rank 0's slices of the master weights, unit after unit (raw little-endian)
    rank000.m.bin, .v.bin      AdamW's moments (absent with checkpoint.moments = none)
    ...

A unit's trainable parameters are one flat vector of n elements, padded to n_pad = group_size * shard_len; place q of a group holds
[q * shard_len, (q + 1) * shard_len), and of that the rank in group i updates slice_len elements from i * slice_len on.
StateReader.read returns any range of the flat vector, whatever the topology that wrote it. Frozen parameters (the base model
under LoRA) are not in a checkpoint: they are read from the base model again.

Written into <name>.tmp and renamed when every rank is done: a directory without the suffix is complete.
"""
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

STORED = {"float32": np.float32, "float64": np.float64, "bfloat16": np.uint16}  # as numpy types; bf16: the raw 16 bits
ITEM = {name: np.dtype(t).itemsize for name, t in STORED.items()}
FORMAT = 1


# ----------------------------------------------------------------------------------------------- space
def free_bytes(path):
    """Bytes that can still be written under `path`: the file system's free space and, on CephFS, what is left of the tightest directory
    quota above it. `df` does not show such a quota, and a full one fails the writes of every job that shares it.
    MANTLE_FREE_BYTES (tests): the answer, or "first,later" for the first and all later calls."""
    fake = os.environ.get("MANTLE_FREE_BYTES")
    if fake:
        vals = [int(float(v)) for v in fake.split(",")]
        free_bytes.calls = getattr(free_bytes, "calls", 0) + 1
        return vals[min(free_bytes.calls, len(vals)) - 1]
    d = Path(path).resolve()
    while not d.exists():
        d = d.parent
    st = os.statvfs(d)
    free = st.f_bavail * st.f_frsize
    while True:
        try:
            quota = int(os.getxattr(d, "ceph.quota.max_bytes"))
            if quota > 0:
                free = min(free, quota - int(os.getxattr(d, "ceph.dir.rbytes")))
        except (OSError, AttributeError, ValueError):  # not CephFS, no quota here, or no xattrs on this platform
            pass
        if d.parent == d:
            return max(free, 0)
        d = d.parent


def variants(c):
    """(master, moments) that a save tries in turn when the free space shrinks: the configured contents, then without the moments, then the
    weights in bf16."""
    return list(dict.fromkeys([(c["master"], c["moments"]), (c["master"], "none"), ("bf16", "none")]))


# ----------------------------------------------------------------------------------------------- directories
def step_dir(root, step):
    return Path(root) / f"step_{step:08d}"


def complete(path):
    path = Path(path)
    return path.is_dir() and not path.name.endswith(".tmp") and (path / "meta.json").exists()


def latest(root):
    """The complete checkpoint with the highest step under root, or None."""
    return max((p for p in Path(root).glob("step_*") if complete(p)), default=None)


def rotate(root, keep):
    """Delete all but the `keep` newest complete checkpoints (0: none), and the leftovers of interrupted saves."""
    root = Path(root)
    done = sorted(p for p in root.glob("step_*") if complete(p))
    for p in (done[:-keep] if keep > 0 else []) + [p for p in root.glob("step_*.tmp") if done and p.name < done[-1].name]:
        shutil.rmtree(p, ignore_errors=True)


# ----------------------------------------------------------------------------------------------- writing and reading the state
class RankWriter:
    """One rank's files; write() is called per kind, in the order of the units."""

    def __init__(self, path, rank, kinds):
        self.files = {k: open(Path(path) / f"rank{rank:03d}.{k}.bin", "wb") for k in kinds}
        self.bytes = 0

    def write(self, kind, array):
        data = np.ascontiguousarray(array)
        if data.size:  # (a unit may have no trainable parameters)
            self.files[kind].write(memoryview(data).cast("B"))
            self.bytes += data.nbytes

    def close(self):
        for f in self.files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()


def write_meta(path, step, world, group_size, units, kinds, extra):
    """units: [{"kind", "n", "n_pad", "shard_len", "slice_len", "layout": [[name, offset, numel, shape, checkpoint key], ...]}]; kinds:
    {"master": dtype name, ...}."""
    meta = {"format": FORMAT, "step": step, "world": world, "group_size": group_size, "units": units, "kinds": kinds, "time": time.time(), **extra}
    tmp = Path(path) / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, Path(path) / "meta.json")


def rearranged(read, order, chunk, a, b):
    """Elements [a, b) of a vector that is another one's chunks in the order `order`: chunk i is read(order[i] * chunk, (order[i] + 1) *
    chunk). For numpy arrays and torch tensors."""
    parts = []
    while a < b:
        i, o = divmod(a, chunk)
        n = min(chunk - o, b - a)
        parts.append(read(order[i] * chunk + o, order[i] * chunk + o + n))
        a += n
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts)
    import torch

    return torch.cat(parts)


class StateReader:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        if self.meta["format"] != FORMAT:
            raise SystemExit(f"checkpoint {path}: format {self.meta['format']}, this version reads {FORMAT}")
        self.step, self.world, self.group_size = self.meta["step"], self.meta["world"], self.meta["group_size"]
        self.units, self.kinds = self.meta["units"], self.meta["kinds"]
        self.at, self.rank_len = [], 0  # element offset of each unit in a rank's files, and their length
        for u in self.units:
            self.at.append(self.rank_len)
            self.rank_len += u["slice_len"]
        self._files = {}

    def has(self, kind):
        return kind in self.kinds

    def _file(self, kind, r):
        if (kind, r) not in self._files:
            f, dt = self.path / f"rank{r:03d}.{kind}.bin", STORED[self.kinds[kind]]
            assert f.stat().st_size == self.rank_len * np.dtype(dt).itemsize, f"{f}: wrong size"
            self._files[kind, r] = np.memmap(f, dtype=dt, mode="r")
        return self._files[kind, r]

    def read(self, kind, idx, a, b):
        """Elements [a, b) of unit idx's flat vector (zeros in the padding), as float32 or float64. An expert unit that was trained with its
        experts in another order ("order": which expert each place holds; engine/experts.py, balance) comes in the
        model's."""
        order = self.units[idx].get("order")
        if not order or a >= b:
            return self._read(kind, idx, a, b)
        place = [0] * len(order)
        for i, e in enumerate(order):
            place[e] = i
        return rearranged(lambda x, y: self._read(kind, idx, x, y), place, self.units[idx]["n"] // len(order), a, b)

    def _read(self, kind, idx, a, b):
        u, name = self.units[idx], self.kinds[kind]
        out = np.zeros(b - a, dtype=np.float64 if name == "float64" else np.float32)
        for r in range(self.world):
            group, place = divmod(r, self.group_size)
            begin = place * u["shard_len"] + group * u["slice_len"]
            lo, hi = max(a, begin), min(b, begin + u["slice_len"])
            if lo < hi:
                piece = self._file(kind, r)[self.at[idx] + lo - begin: self.at[idx] + hi - begin]
                if name == "bfloat16":  # the upper half of the float32 with the same value
                    piece = (piece.astype(np.uint32) << 16).view(np.float32)
                out[lo - a: hi - a] = piece
        return out

    def check(self, units):
        """The model of this checkpoint is the model of `units`: the same parameters in the same order."""
        mine, theirs = ([(u["kind"], u["n"], [(e[0], e[1], e[2]) for e in u["layout"]]) for u in us] for us in (self.units, units))
        if mine != theirs:
            here, there = (any(u["kind"] == "expert" for u in us) for us in (self.units, units))
            raise SystemExit(f"checkpoint {self.path} was written for a different model" + (
                f" layout: {'with' if here else 'without'} expert parallelism (engine.expert_parallel = {'on' if here else 'off'}, or auto)" if here != there else ""))

    def tensors(self, idx):
        """(checkpoint key, tensor as stored: float32 or float64) of unit idx's trainable parameters."""
        import torch

        u = self.units[idx]
        flat = torch.from_numpy(self.read("master", idx, 0, u["n"]))
        for _, off, k, shape, key in u["layout"]:
            yield key, flat[off: off + k].view(shape)


# ----------------------------------------------------------------------------------------------- the base model's files
def tensor_files(model_dir):
    """{tensor name: file} of a Hugging Face checkpoint directory: its index, or, without one (a single model.safetensors), what the
    headers of its safetensors files list."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    res = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as h:
            header = json.loads(h.read(int.from_bytes(h.read(8), "little")))
        res.update({k: f.name for k in header if k != "__metadata__"})
    return res


_EXPERT = re.compile(r"(.*\.experts)\.\d+\.(gate_proj|up_proj|down_proj)\.weight")
_STACKED = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}


def per_expert(key, index, e=None):
    """Mixture-of-experts checkpoints come in two layouts: the experts' matrices stacked, as the model has them (...experts.gate_up_proj,
    ...experts.down_proj), or one tensor per expert and matrix (...experts.<e>.gate_proj.weight). For a stacked key that `index`
    does not have: whether it has the tensors per expert (e None), or the names of expert e's, in the order they are
    stacked in."""
    stem, _, leaf = key.rpartition(".")
    names = _STACKED.get(leaf) if stem.endswith(".experts") else None
    if e is None:
        return names is not None and f"{stem}.0.{names[0]}.weight" in index
    return tuple(f"{stem}.{e}.{n}.weight" for n in names or ())


# ----------------------------------------------------------------------------------------------- exports
class _Shards:
    """Safetensors files of about 5 GB, and the index over them."""

    def __init__(self, out, log, limit=5 << 30):
        self.out, self.log, self.limit = Path(out), log, limit
        self.out.mkdir(parents=True, exist_ok=True)
        self.files, self.current, self.nbytes, self.total, self.keys = [], {}, 0, 0, {}

    def add(self, key, tensor):
        n = tensor.numel() * tensor.element_size()
        if self.current and self.nbytes + n > self.limit:
            self._write()
        self.current[key] = tensor.contiguous().clone()
        self.keys[key] = len(self.files)
        self.nbytes += n
        self.total += n

    def _write(self):
        from safetensors.torch import save_file

        name = f"part{len(self.files)}.safetensors"
        save_file(self.current, str(self.out / name), metadata={"format": "pt"})
        self.log(f"export: {len(self.current)} tensors, {self.nbytes / 1e9:.2f} GB")
        self.files.append(name)
        self.current, self.nbytes = {}, 0

    def close(self):
        self._write()
        names = [f"model-{i + 1:05d}-of-{len(self.files):05d}.safetensors" for i in range(len(self.files))]
        for old, new in zip(self.files, names):
            os.replace(self.out / old, self.out / new)
        index = {"metadata": {"total_size": self.total}, "weight_map": {k: names[i] for k, i in self.keys.items()}}
        (self.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))


def export_hf(ckpt, out, base=None, dtype="bf16", log=print):
    """The checkpoint's weights as a Hugging Face model directory: safetensors files with the original names, and every other file of the
    base model (config, tokenizer, templates). dtype: bf16 | fp32 | keep (as stored). A LoRA run's adapters are merged into
    the weights they adapt, summed in the checkpoint's precision."""
    import torch
    from safetensors import safe_open

    reader = StateReader(ckpt)
    base, lora = base or reader.meta["model"]["path"], reader.meta.get("lora")
    if not Path(base).is_dir():
        raise SystemExit(f"export: the base model {base} is not here (--base)")
    stored = reader.kinds["master"]
    wide = torch.float64 if stored == "float64" else torch.float32
    target = {"bf16": torch.bfloat16, "fp32": torch.float32, "keep": wide if lora else getattr(torch, stored)}[dtype]
    shards, trained = _Shards(out, log), {}
    if lora:  # small: all at once
        trained = {key: t.clone() for idx, u in enumerate(reader.units) if u["n"] for key, t in reader.tensors(idx)}
    else:
        for idx in range(len(reader.units)):
            for key, t in reader.tensors(idx):
                if key not in shards.keys:  # (a tied tensor is in two units)
                    shards.add(key, t.to(target))
    # The tensors of the base model that were not trained (of a LoRA run: nearly all) are carried over. But not the second copy of a tied
    # output matrix that some checkpoints store: next to the trained embedding it is the old one, and a library that finds
    # that the two differ does not tie them and runs with the old matrix.
    tied = any(name == "lm_head.weight" and not key.endswith("lm_head.weight") for u in reader.units if u["kind"] == "head" for name, _, _, _, key in u["layout"])
    files = {}
    for key, f in tensor_files(base).items():
        m = _EXPERT.fullmatch(key)  # an expert's own tensor: the export has that expert in a stacked one
        if key in shards.keys or (tied and key.endswith("lm_head.weight")) or (
                m and f"{m.group(1)}.{'down_proj' if m.group(2) == 'down_proj' else 'gate_up_proj'}" in shards.keys):
            continue
        files.setdefault(f, []).append(key)
    merged = 0
    for f, keys in sorted(files.items()):
        with safe_open(str(Path(base) / f), "pt", device="cpu") as h:
            for key in keys:
                t = trained.pop(key).to(wide) if key in trained else h.get_tensor(key)  # (a module trained in full)
                parts = {name: trained.pop(key[: -len("weight")] + name, None) for name in ("lora_A.weight", "lora_B.weight", "lora_magnitude_vector")}
                if parts["lora_A.weight"] is not None:
                    a, b, m = (None if x is None else x.to(wide) for x in parts.values())
                    t = t.to(wide) + lora["scale"] * (b @ a)
                    if m is not None:  # DoRA: rows renormalised and scaled by the magnitude
                        t = t * (m / torch.linalg.vector_norm(t, dim=1))[:, None]
                    merged += 1
                shards.add(key, t.to(target) if lora and t.is_floating_point() else t)
    if trained:
        raise SystemExit(f"export: the base model {base} has no weight for {sorted(trained)[:3]} ...")
    shards.close()
    if lora:
        log(f"export: {merged} adapters merged into their weights")
    _other_files(Path(out), base, target)
    _note(out, ckpt, reader, base, dtype=str(target), **({"lora_merged": lora} if lora else {}))
    return Path(out)


def export_adapter(ckpt, out, base=None, log=print):
    """A LoRA checkpoint's adapters as a PEFT adapter directory (adapter_config.json, adapter_model.safetensors), for
    PeftModel.from_pretrained and for inference servers that take PEFT adapters. In fp32, as PEFT keeps adapters of
    half-precision models (float64 for a float64 checkpoint: PEFT leaves an fp32 file's tensors out of a float64 model
    without a word)."""
    import torch
    from safetensors.torch import save_file

    from mantle import lora

    reader, out = StateReader(ckpt), Path(out)
    info, base = reader.meta.get("lora"), base or reader.meta["model"]["path"]
    if not info:
        raise SystemExit(f"{ckpt} is not a LoRA checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    dt = torch.float64 if reader.kinds["master"] == "float64" else torch.float32
    tensors = {lora.PREFIX + key: t.to(dt).clone() for idx, u in enumerate(reader.units) if u["n"] for key, t in reader.tensors(idx)}
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps(lora.adapter_config(info, base), indent=1))
    _note(out, ckpt, reader, base, lora=info)
    log(f"export: adapter_model.safetensors ({len(tensors)} tensors, r = {info['r']}, targets {', '.join(info['targets'])})")
    return out


def _other_files(out, base, dtype):
    """The base model's files that are not weights, with the export's dtype in config.json."""
    for f in Path(base).iterdir():
        if f.is_file() and f.suffix not in (".safetensors", ".bin", ".pt", ".pth") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out / f.name)
    path = out / "config.json"
    if path.exists():
        cfg = json.loads(path.read_text())
        cfg.update({k: str(dtype).replace("torch.", "") for k in ("torch_dtype", "dtype") if k in cfg})
        path.write_text(json.dumps(cfg, indent=1))


def _note(out, ckpt, reader, base, **more):
    (Path(out) / "mantle_export.json").write_text(json.dumps({"checkpoint": str(ckpt), "step": reader.step, "base": str(base), **more}, indent=1))
