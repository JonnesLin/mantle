# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Between two steps: the parameters for others, checkpoints; and the end of the run."""
import json
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist

from mantle import checkpoint
from mantle import lora as _lora
from mantle.engine import experts
from mantle.engine.counters import FILES, WEIGHTS, wait_for
from mantle.engine.cross import TWINS
from mantle.engine.group import THEIRS
from mantle.engine.load import MOMENTS_SINCE, state_sums, unit_meta
from mantle.engine.machine import COUNTS, DTYPE, STATE, WIDE, compute, dev, rank, wait, world
from mantle.engine.settings import CFG, CUDA, GROUP_SIZE, MOMENTS, knob
from mantle.engine.units import ALL, EXPERT_UNITS, LORA, units
from mantle.engine.update import SPECULATION, settle
from mantle.engine.watch import watchdog
from mantle.engine.weights import first_gathers, gather, gathered, issue_gather, release
from mantle.engine.workers import gatherer, weights_in


def iter_params(kind="all"):
    """(state-dict key, tensor) for every parameter at the current weights, in the forward's dtype (bf16 on GPUs) on this rank's
    device, between two steps: for handing the model to an inference engine without touching the disk. Every rank can iterate
    (each gathers the units from its group); the order is the same everywhere. The tensors are copies and stay valid. Of a LoRA
    run, kind selects:
        "adapter"   the adapters alone (and the modules trained in full), under PEFT's names: what an engine that holds the
                    base model installs
        "base"      the frozen parameters alone
        "merged"    the model with the adapters merged in: W + scale B A (summed in fp32) for the adapted weights
        "all"       the adapters (under the checkpoint's keys) and the frozen parameters"""
    seen = set()
    assert kind == "all" or LORA is not None, f"iter_params({kind!r}) is for LoRA runs"

    def params(u, buf):
        trained = [e for e in zip(u.layout, u.keys) if kind in ("all", "adapter") or (kind == "merged" and not _lora.is_adapter(e[1]))]
        frozen = [] if kind == "adapter" else [((n, u.n_pad + off, k, shape), key) for (n, off, k, shape), key in zip(u.frozen_layout, u.frozen_keys)]
        adapters = {n: buf[off: off + k].view(shape) for n, off, k, shape in u.layout} if kind == "merged" else {}
        for (name, off, k, shape), key in trained + frozen:
            if key in seen:  # a tied tensor is in two units: handed out once
                continue
            seen.add(key)
            t = buf[off: off + k].view(shape)
            stem = name[: -len("weight")]
            if stem + "lora_A.weight" in adapters:
                A, B = adapters[stem + "lora_A.weight"], adapters[stem + "lora_B.weight"]
                merged = torch.addmm(t.to(WIDE), B.to(WIDE), A.to(WIDE), alpha=LORA["scale"])
                if stem + "lora_magnitude_vector" in adapters:  # DoRA
                    merged *= (adapters[stem + "lora_magnitude_vector"].to(WIDE) / torch.linalg.vector_norm(merged, dim=1))[:, None]
                yield key, merged.to(DTYPE)
            else:
                yield (_lora.PREFIX + key if kind == "adapter" else key), t.clone()

    early = [u for u in units if u.fwd is not None]
    for u in early:  # gathers already issued for the next forward hold pool buffers: use and return them first
        yield from params(u, gathered(u, "fwd"))
        release(u, "fwd")
    done = {u.idx for u in early}
    todo = [u for u in units if u.idx not in done]
    for i, u in enumerate(todo):
        for coming in todo[i: i + 2]:
            issue_gather(coming, "exp")
        yield from params(u, gathered(u, "exp"))
        release(u, "exp")
    for u in EXPERT_UNITS:  # never gathered for the forward: all shards into a buffer of its own
        buf, ev, _ = gatherer.submit(gather, u, STATE["version"], torch.empty(u.n_pad + u.n_frozen_pad, dtype=DTYPE, device=dev)).result()
        wait(compute, ev)
        if u.order:  # handed out in the model's order
            back = torch.argsort(torch.tensor(u.order, device=dev))
            buf = buf.view(len(u.order), -1)[back].reshape(-1)
        yield from params(u, buf)
    if early:
        first_gathers()


# ----------------------------------------------------------------------------------------------- checkpoints
def _host_array(t, name):
    if name == "bfloat16":  # numpy has no bf16: the raw bits
        return t.to(torch.bfloat16).cpu().view(torch.int16).numpy()
    return t.to(getattr(torch, name)).cpu().numpy()


def state_kinds(master=None, moments=None):
    """{"master": dtype name[, "m": ..., "v": ...]}: what a checkpoint with these settings (default: the configuration's) stores."""
    c = CFG["checkpoint"]
    names = {"fp32": str(WIDE).replace("torch.", ""), "bf16": "bfloat16"}
    kinds = {"master": names[master or c.get("master", "fp32")]}
    moments = moments or c.get("moments", "fp32")
    if moments != "none":
        kinds["m"] = kinds["v"] = "bfloat16" if MOMENTS == "bf16" else names[moments]
    return kinds


def state_bytes(kinds):
    """The size of such a checkpoint over all ranks."""
    return sum(u.n_pad for u in ALL) * sum(checkpoint.ITEM[name] for name in kinds.values())


def save_state(path, step, extra=None, master=None, moments=None):
    """This rank's part of the checkpoint `path` of the state after optimizer step `step` (checkpoint.py): its slices of the master
    weights and, per checkpoint.moments, of AdamW's moments. Called by every rank between two steps. The files go to <path>.tmp;
    rank 0 writes meta.json and renames it when all ranks are done. Returns the bytes this rank wrote."""
    path, tmp = Path(path), Path(str(path) + ".tmp")
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    dist.barrier()
    settle()
    if CUDA:
        torch.cuda.synchronize()  # the step's updates of the master weights and moments are done
    if knob("state_sums") and rank == 0:
        print("STATE_SUM save", step, json.dumps(state_sums()), flush=True)
    kinds = state_kinds(master, moments)
    w = checkpoint.RankWriter(tmp, rank, kinds)
    for u in ALL:
        for kind, name in kinds.items():
            w.write(kind, _host_array(getattr(u, kind), name))
    w.close()
    dist.barrier()
    if rank == 0:
        checkpoint.write_meta(tmp, step, world, GROUP_SIZE, unit_meta(), kinds,
                              {"model": CFG["model"], "moments_since": MOMENTS_SINCE, **({"lora": LORA} if LORA else {}), **(extra or {})})
        shutil.rmtree(path, ignore_errors=True)
        os.replace(tmp, path)
    dist.barrier()
    return w.bytes


# ----------------------------------------------------------------------------------------------- the end
def finish(last_step):
    """Everything issued has completed on every rank, the arrival of the last new weights included."""
    watchdog()
    settle()
    gatherer.drain()
    weights_in.drain()
    for u in ALL:
        wait_for(rank, WEIGHTS + u.idx, 2 * last_step, "final weights")
    if CUDA:
        torch.cuda.synchronize()
    dist.barrier()
    watchdog(False)
    if rank == 0:
        print(f"finished: {COUNTS['direct']} weight gradients written in place; {COUNTS['tokens']} saved activations replaced by tokens, "
              f"{COUNTS['recomputed']} recomputations; {SPECULATION['tried']} steps updated speculatively, {SPECULATION['kept']} kept", flush=True)
        experts.report()


def close():
    """Leave the process group and remove this rank's shared files. Peers pull from this rank's buffers until finish() has returned
    on every rank."""
    dist.barrier()
    watchdog(False)
    THEIRS.clear()
    TWINS.clear()
    experts.close()
    for path in FILES:
        try:
            os.remove(path)
        except OSError:
            pass
