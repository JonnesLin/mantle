# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The engine on real GPUs: what the CPU tests cannot see.

    python tests/gpu/check_engine.py <directory for the runs> [model ...]        on 2, 4 or 8 GPUs, in two groups

Small random models (a decoder, one with Gated DeltaNets, a mixture of experts) are trained for a few steps in bf16 with the Triton
kernels, flash-attn and flash-linear-attention. The losses have to be those of the same training on CPU in fp32, up to bf16's
rounding. What does not change the numbers on a CPU (when an update is computed, stopping and resuming, timing) must not change them
here by more than two runs with the same settings differ: some of the libraries' kernels do not give the same bits twice. The other
ways of running have to stay close. A line per check; the exit code is the number of failures.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab as tiny  # noqa: E402

GROW = {"hidden_size": 512, "intermediate_size": 1536, "num_hidden_layers": 4, "num_attention_heads": 8, "vocab_size": 8192, "max_position_embeddings": 8192,
        "head_dim": 64, "num_key_value_heads": 4, "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_num_key_heads": 4, "linear_num_value_heads": 8,
        "num_experts": 32, "num_experts_per_tok": 4, "moe_intermediate_size": 256, "shared_expert_intermediate_size": 512}
KEEP = "optim.clip=1e9"


def grown(name):
    c = {k: GROW.get(k, v) for k, v in tiny.MODELS[name].items()}
    if "3_5" in name:
        c["rope_parameters"] = dict(c["rope_parameters"], mrope_section=[4, 2, 2])
    return c


class GpuLab(tiny.Lab):
    def __init__(self, tmp, gpus):
        self.gpus = gpus
        super().__init__(tmp)
        rng = np.random.default_rng(1)
        for name, n in (("train", 64), ("val", 16)):
            lens = [int(x) for x in np.exp(rng.normal(6.0, 0.8, size=n)).clip(2, 3000)]
            # something to learn: tokens in runs
            docs = [np.repeat(rng.integers(3, 8192, size=m), 2)[:m].astype(np.int32) for m in lens]
            self.docs[name] = [(d, np.ones(len(d), dtype=np.uint8), np.full(len(d), -5.0, dtype=np.float32)) for d in docs]
            self.store(name, self.docs[name])

    def run(self, name, out, *over, cpu=False):
        """(losses of the steps, evaluation losses, the log)."""
        base = ["data.batch_docs=16", "data.max_seq_len=0", f"launch.procs={self.gpus}", f"engine.group_size={self.gpus // 2}", "engine.micro_tokens=4096",
                "optim.lr=3e-4", "optim.eps=1e-6", "optim.weight_decay=0.01", "eval.at_start=true", "checkpoint.min_free_gb=1", "engine.piece=67108864"]
        where = ["launch.device=cpu", "engine.cpu_dtype=float32", "engine.kernels=torch"] if cpu else ["launch.device=cuda"]
        r = subprocess.run(self.command(name, out, *base, *where, *over), env=self.environment(), capture_output=True, text=True, timeout=1800)
        (self.tmp / f"{out}.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise AssertionError(f"exit code {r.returncode}: " + " | ".join([x for x in (r.stdout + r.stderr).splitlines() if x.strip()][-12:])[-1500:])
        return [x["loss"] for x in self.rows(out)], [x["eval_loss"] for x in self.rows(out, "eval_loss")], r.stdout


def apart(a, b):
    return max(abs(x - y) / abs(y) for x, y in zip(a[0] + a[1], b[0] + b[1]))


def main():
    gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.strip().splitlines())
    lab, failures = None, 0
    names = sys.argv[2:] or ["qwen3", "qwen3_5", "qwen3_5_moe"]
    for name in names:
        tiny.MODELS[name] = grown(name)
    lab = GpuLab(Path(sys.argv[1]), gpus)

    def check(what, fn):
        nonlocal failures
        t = time.time()
        try:
            print(f"ok   {what} ({fn() or ''}; {time.time() - t:.0f} s)", flush=True)
        except Exception as e:
            failures += 1
            print(f"FAIL {what}: {type(e).__name__}: {str(e)[:1500]}", flush=True)

    for name in names:
        ep = ["engine.expert_parallel=on"] if "moe" in name else []
        limit = 1e-2 if "moe" in name else 4e-3
        first = {}

        def plain(name=name, ep=ep, first=first, limit=limit):
            first["gpu"], first["cpu"] = lab.run(name, f"{name}", KEEP, *ep), lab.run(name, f"{name}_cpu", KEEP, *ep, cpu=True)
            a, b = first["gpu"], first["cpu"]
            assert apart(a, b) < limit and a[0][-1] < a[0][0], (a[:2], b[:2])
            assert "0 kept" not in a[2] and (not ep or "experts in shards of" in a[2])
            return f"loss {a[0][0]:.4f} -> {a[0][-1]:.4f}, at most {apart(a, b):.1e} from the run on CPU in fp32"

        def same(tag, *steps, name=name, ep=ep, first=first):
            """Of the runs with the overrides `steps`, one after the other, against the first run."""
            for over in steps:
                lab.run(name, f"{name}_{tag}", KEEP, *ep, *over)
            out = f"{name}_{tag}"
            got = [x["loss"] for x in lab.rows(out)], []
            far, bits = apart(got, (first["gpu"][0], [])), tiny.same_bits(lab.exported(name), lab.exported(out))
            if tag == "again":
                first["noise"] = far
                assert far < 2e-3, far
            assert far <= max(5 * first["noise"], 0 if bits else 1e-6), (f"{far:.1e} apart, two equal runs {first['noise']:.1e}", first["gpu"][0], got[0])
            return "the same bits" if bits else f"the losses {far:.1e} apart, two equal runs {first['noise']:.1e}"

        def near(tag, *over, name=name, first=first, limit=limit, against="gpu"):
            got = lab.run(name, f"{name}_{tag}", *over)
            assert apart(got, first[against]) < limit, (got[:2], first[against][:2])
            return f"{apart(got, first[against]):.1e}"

        def lora(name=name):
            got = lab.run(name, f"{name}_lora", "lora.r=16", "optim.lr=3e-3", "checkpoint.export=adapter", "engine.expert_parallel=off")
            other = lab.run(name, f"{name}_lora_cpu", "lora.r=16", "optim.lr=3e-3", "checkpoint.export=adapter", "engine.expert_parallel=off", cpu=True)
            assert apart(got, other) < 2 * limit and got[0][-1] < got[0][0], (got[:2], other[:2])
            return f"loss {got[0][0]:.4f} -> {got[0][-1]:.4f}, at most {apart(got, other):.1e} from CPU"

        check(f"{name}: the training on CPU", plain)
        if "gpu" not in first:
            continue
        first["noise"] = 0.0
        check(f"{name}: once more", lambda: same("again", []))  # noqa: B023
        check(f"{name}: updates after the norm", lambda: same("after", ["engine.update=after_norm"]))  # noqa: B023
        check(f"{name}: stopped and resumed", lambda: same("cut", ["train.stop_at_step=3"], ["resume=auto"]))  # noqa: B023
        check(f"{name}: timed, nothing recomputed", lambda: same("timed", ["engine.time_phases=true", "engine.recompute=0"]))  # noqa: B023
        check(f"{name}: one group", lambda: near("one", KEEP, *ep, f"engine.group_size={gpus}"))  # noqa: B023
        check(f"{name}: an exchange per micro-batch, bf16 moments", lambda: near("micro", KEEP, *ep, "engine.exchange=micro", "engine.moments=bf16"))  # noqa: B023
        check(f"{name}: PyTorch's operators instead of the kernels", lambda: near("torch", KEEP, *ep, "engine.kernels=torch"))  # noqa: B023
        if ep:
            check(f"{name}: experts gathered like any weights", lambda: near("gathered", KEEP, "engine.expert_parallel=off"))  # noqa: B023
        check(f"{name}: LoRA", lora)
    print("PASS" if not failures else f"FAIL: {failures}", flush=True)
    (Path(sys.argv[1]) / "failures.json").write_text(json.dumps(failures))
    return failures


if __name__ == "__main__":
    sys.exit(main())
