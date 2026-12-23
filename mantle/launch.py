# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""`mantle train`: resolve the configuration, find the groups of GPUs, start one process per GPU and wait for them.

Not torchrun, which answers SIGTERM by killing its workers: a batch system that takes the job away signals every process; the ranks
then finish their step and write a checkpoint (trainer.py), and this process only waits for them. A rank that fails takes the
others with it.
"""
import argparse
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)


def train(argv):
    p = argparse.ArgumentParser(prog="mantle train")
    p.add_argument("config", help="a YAML or JSON file")
    p.add_argument("overrides", nargs="*", help="key=value, e.g. optim.lr=2e-5 engine.micro_tokens=8192")
    p.add_argument("--print", action="store_true", help="show the resolved configuration and stop")
    a = p.parse_args(argv)
    cfg, how = resolve(a.config, a.overrides)
    if a.print:
        print(json.dumps(cfg, indent=1))
        return 0
    out, procs = Path(cfg["out"]), cfg["launch"]["procs"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"mantle: {procs} ranks in groups of {cfg['engine']['group_size']} ({how}), out {out}"
          + (f", resuming {cfg['resume_dir']}" if cfg.get("resume_dir") else ""), flush=True)
    return run(cfg, out)


def resolve(path, overrides=()):
    """(the configuration with everything that depends on this machine and on <out> filled in, how the group size was found)."""
    from mantle import checkpoint, config, knobs

    cfg = config.load(path, overrides)
    cfg["engine"].update({name: knobs.convert(name, value) for name, value in knobs.from_environment().items()})
    resume = cfg["resume"]
    if resume == "auto":
        found = checkpoint.latest(Path(cfg["out"]) / "checkpoints")
        cfg["resume_dir"] = str(found) if found else None
    elif resume:
        if not checkpoint.complete(resume):
            raise SystemExit(f"resume: {resume} is not a complete checkpoint")
        cfg["resume_dir"] = str(resume)
    cpu = cfg["launch"]["device"] == "cpu"
    procs = cfg["launch"]["procs"] = int(cfg["launch"]["procs"]) or (8 if cpu else _count_gpus())
    if not procs:
        raise SystemExit("mantle: no GPU is visible")
    size, how = cfg["engine"].get("group_size", "auto"), "engine.group_size"
    if size == "auto":  # the GPUs' NVLink groups when they are equal and divide the ranks, else 4 or all
        size, how = None if cpu else fast_groups(procs), "NVLink"
        if not size:
            size, how = 4 if procs % 4 == 0 else procs, "by default"
    if procs % size:
        raise SystemExit(f"{procs} ranks are not a multiple of engine.group_size = {size}")
    cfg["engine"]["group_size"] = size
    return cfg, how


def gpus():
    """This run's GPUs in the order of its ranks, by nvidia-smi's numbers: all, or those that CUDA_VISIBLE_DEVICES names (nvidia-smi does not
    look at it)."""
    text = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    ids, named = re.findall(r"^GPU \d+:.*\(UUID: (GPU-[^)]+)\)", text, re.MULTILINE), os.environ.get("CUDA_VISIBLE_DEVICES")
    if named is None:
        return list(range(len(ids)))
    found = []
    for name in map(str.strip, named.split(",")):
        match = [i for i, u in enumerate(ids) if name == str(i) or (name.startswith("GPU-") and u.startswith(name))]
        if len(match) != 1:  # CUDA ignores the list, too, from the first entry on that names no GPU
            break
        found += match
    return found


def _count_gpus():
    try:
        return len(gpus())
    except (OSError, subprocess.SubprocessError):
        import torch

        return torch.cuda.device_count()


def fast_groups(procs):
    """GPUs per NVLink group when `nvidia-smi topo -m` shows the GPUs of the first `procs` ranks as equal groups of neighbours joined by NVLink,
    with more than one GPU per group; else None."""
    try:
        mine = gpus()[:procs]
        text = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = {}
    for line in text.splitlines():
        cells = line.split()
        if cells and cells[0].startswith("GPU") and cells[0][3:].isdigit():
            rows[int(cells[0][3:])] = cells[1:]
    if len(mine) < procs or any(g not in rows or len(rows[g]) <= max(mine) for g in mine):
        return None
    first = [next(j for j in range(procs) if j == i or rows[mine[i]][mine[j]].startswith("NV")) for i in range(procs)]  # of i's group
    size = first.count(first[0])
    if size < 2 or procs % size or first != [i // size * size for i in range(procs)]:
        return None
    return size


def environment(tag, port, world):
    """What a rank's process needs besides RANK and LOCAL_RANK. tag: of the names of the ranks' shared files."""
    env = dict(os.environ, MANTLE_TAG=tag, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(world),
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False")  # CUDA IPC cannot export memory of expandable segments
    env.pop("MANTLE_GROUP_SIZE", None)  # (in the configuration by now)
    for name in ("GROUP_RANK", "ROLE_RANK", "TORCHELASTIC_RUN_ID"):
        env.pop(name, None)
    env.setdefault("OMP_NUM_THREADS", "1")  # a rank's work is on its GPU; its host threads must not fight those of the others
    return env


def on_loopback(env):
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    return env


def run(cfg, out):
    """One process per rank on the configuration <out>/config.json. Returns the first exit code that is not 0."""
    procs, tag = cfg["launch"]["procs"], uuid.uuid4().hex[:12]
    with socket.socket() as sock:
        sock.bind(("", 0))  # free on every interface: torch's store listens on all of them
        port = sock.getsockname()[1]
    env = dict(environment(tag, port, procs), MANTLE_CONFIG=str(out / "config.json"))
    if cfg["launch"]["device"] == "cpu":
        on_loopback(env)
    seen = []

    def on_signal(num, frame):
        seen.append(num)
        if len(seen) == 1:
            print(f"mantle: {signal.Signals(num).name}: stopping after the running step, with a checkpoint", flush=True)
            try:
                (out / "STOP").touch()  # for a signal that reached this process alone
            except OSError:
                pass

    old = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    ranks = [subprocess.Popen([sys.executable, "-m", "mantle.trainer"], env=dict(env, RANK=str(r), LOCAL_RANK=str(r))) for r in range(procs)]
    try:
        code = 0
        while ranks and not code:
            time.sleep(0.2)
            for pr in list(ranks):
                rc = pr.poll()
                if rc is not None:
                    ranks.remove(pr)
                    code = code or rc
        return code
    finally:
        for pr in ranks:  # a rank failed, or this process is going down: the others must not wait for it forever
            pr.kill()
        for pr in ranks:
            pr.wait()
        for sig, handler in old.items():
            signal.signal(sig, handler)
        if seen:
            (out / "STOP").unlink(missing_ok=True)
        shm = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        for f in glob.glob(os.path.join(shm, f"mantle_{tag}_*")):  # what a crashed run leaves behind
            try:
                os.remove(f)
            except OSError:
                pass
