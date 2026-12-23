# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The engine's CUDA branches on a pretend GPU (pretend_gpu.py), for machines without one: wiring only, no kernels, no speed.

Eight ranks train tiny models in bf16 with fp32 master weights, as on GPUs. The runs have to end, with the losses of the same training on
CPU in fp32 up to bf16's rounding, and what does not change the numbers on a CPU does not change them here, bit for bit."""
import ast
import json
import subprocess
import sys

import pytest
from lab import ROOT, same_bits

from mantle import launch

KEEP = "optim.clip=1e9"
TOLERANCE = {"qwen3": 5e-3, "qwen3_5": 5e-3, "qwen3_5_moe": 2e-2}  # of the losses; rounding sends some tokens to other experts
EP = {"qwen3": [], "qwen3_5": [], "qwen3_5_moe": ["engine.expert_parallel=on"]}
MODELS = list(EP)


@pytest.fixture(scope="module")
def pretend(lab):
    """pretend(model, out, *overrides): the training on the pretend GPU; returns rank 0's log."""
    handles = lab.tmp / "handles"
    handles.mkdir()

    def run(name, out, *over, procs=8, gpu=True):
        settings = ["optim.lr=2e-3", "optim.eps=1e-3", "optim.weight_decay=0.01", "eval.at_start=true", "engine.gradient_ring_gb=0.001", "engine.cpu_dtype=float32",
                    f"launch.procs={procs}", *EP[name], *over]
        if not gpu:
            return lab.train(name, out, *settings, "engine.kernels=manual")
        path = lab.command(name, out)[4]
        cfg, _ = launch.resolve(path, [f"out={lab.tmp / out}", *settings, "launch.device=cuda"])
        (lab.tmp / out).mkdir(exist_ok=True)
        import socket
        import uuid

        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        env = lab.environment(**{k: v for k, v in launch.on_loopback(launch.environment(uuid.uuid4().hex[:12], port, procs)).items() if k != "PYTHONPATH"},
                              MANTLE_CONFIG_JSON=json.dumps(cfg), PRETEND_DIR=str(handles))
        ranks = [subprocess.Popen([sys.executable, str(ROOT / "tests" / "pretend_gpu.py")], env=dict(env, RANK=str(r), LOCAL_RANK=str(r)), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) for r in range(procs)]
        text = [""] * procs
        try:
            for r, p in enumerate(ranks):
                text[r] = p.communicate(timeout=300)[0]
        except subprocess.TimeoutExpired:  # ranks waiting for each other
            for p in ranks:
                p.kill()
            text = [p.communicate()[0] for p in ranks]
        bad = [r for r, p in enumerate(ranks) if p.returncode]
        first = next((r for r in bad if "Error" in text[r]), bad[0] if bad else 0)
        assert not bad, f"{out}: ranks {bad}\n{text[first][-4000:]}"
        return text[0]
    return run


def losses(lab, out):
    return [r["loss"] for r in lab.rows(out)] + [r["eval_loss"] for r in lab.rows(out, "eval_loss")]


@pytest.fixture(scope="module")
def first(lab, pretend):
    """model -> the log of its run with updates that are computed speculatively and kept."""
    done = {}

    def of(name):
        if name not in done:
            done[name] = pretend(name, f"gpu_{name}", KEEP)
        return done[name]
    return of


@pytest.mark.parametrize("name", MODELS)
def test_losses_of_the_run_on_cpu(lab, pretend, first, name):
    log = first(name)
    pretend(name, f"cpu_{name}", KEEP, gpu=False)
    a, b = losses(lab, f"gpu_{name}"), losses(lab, f"cpu_{name}")
    assert len(a) == len(b) == 8 and max(abs(x - y) for x, y in zip(a, b)) < TOLERANCE[name], (a, b)
    called = next(x for x in log.splitlines() if x.startswith("PRETEND called"))
    need = ["cudaHostRegister", "cudaMemcpyAsync", "flash_attn"]
    need += ["cudaIpcOpenEventHandle", "cudaEventRecord", "cudaStreamWaitEvent", "cudaIpcOpenMemHandle", "kernels.moe.collect"] if EP[name] else []
    need += ["kernels.delta_net.rule_forward"] if "3_5" in name else []
    assert all(n in called for n in need), called
    assert "arena" in log and "5 kept" in log


@pytest.mark.parametrize("name", MODELS)
def test_what_changes_nothing(lab, pretend, first, name):
    first(name)
    want = lab.exported(f"gpu_{name}")
    pretend(name, f"gpu_{name}_after", KEEP, "engine.update=after_norm")
    assert same_bits(want, lab.exported(f"gpu_{name}_after"))
    pretend(name, f"gpu_{name}_cut", KEEP, "train.stop_at_step=3")
    pretend(name, f"gpu_{name}_cut", KEEP, "resume=auto")
    assert same_bits(want, lab.exported(f"gpu_{name}_cut"))
    out = f"gpu_{name}_look"
    pretend(name, out, KEEP, "engine.time_phases=true", "engine.trace_step=2", "engine.trace_steps=2", "engine.recompute=1")
    assert same_bits(want, lab.exported(out)) and all("gpu_ms" in r for r in lab.rows(out))
    assert sorted(p.name for p in lab.tmp.glob(f"{out}.trace_rank*.json")) == [f"{out}.trace_rank0.json", f"{out}.trace_rank4.json"]


OTHERS = {
    "clipped": ["engine.exchange=micro", "engine.group_size=2", "optim.clip=0.5"],
    "auto": ["engine.moments=bf16", "engine.exchange_dtype=fp32", "engine.micro_tokens=auto"],
    "lora": ["lora.r=4", "engine.expert_parallel=off", "checkpoint.export=fp32"],
}


@pytest.mark.parametrize("what", OTHERS)
@pytest.mark.parametrize("name", MODELS)
def test_other_settings(lab, pretend, name, what):
    over = OTHERS[what]
    pretend(name, f"gpu_{name}_{what}", *over)
    pretend(name, f"cpu_{name}_{what}", *(o for o in over if not o.endswith("auto")), gpu=False)
    a, b = losses(lab, f"gpu_{name}_{what}"), losses(lab, f"cpu_{name}_{what}")
    assert len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) < 2 * TOLERANCE[name], (a, b)


def test_the_kernels_take_what_their_stand_ins_take():
    """Every function of kernels/operators.py has a kernel of the same name with the same arguments (which may have a tile more)."""
    def functions(name):
        tree = ast.parse((ROOT / "mantle" / "kernels" / f"{name}.py").read_text())
        return {f.name: [a.arg for a in f.args.args if a.arg != "tile"] for f in tree.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")}

    kernels = {}
    for name in ("decoder", "delta_net", "lora", "moe"):
        kernels.update(functions(name))
    stand_ins = functions("operators")
    assert set(stand_ins) == set(kernels) - {"check"}, set(stand_ins) ^ set(kernels)
    different = {n: (a, kernels[n]) for n, a in stand_ins.items() if [x.lower() for x in a] != [x.lower() for x in kernels[n]]}
    assert not different, different
