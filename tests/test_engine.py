# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The engine on CPU: 8 ranks over gloo and shared files, in float64, against the same training by transformers' model class and
torch.optim.AdamW in one process (lab.py): packed rows, a target mask, warm-up and cosine, weight decay on matrices only, clipping,
the export, the evaluation. Then every way a step can run, stopping and resuming, and what surrounds the training."""
import json
import os
import shutil
import signal
import subprocess
import time

import numpy as np
import pytest
import torch
from lab import MODELS, OPT, Q35, STEPS, pg_k1, same_bits

from mantle import checkpoint, data, schedule

KEEP = "optim.clip=1e9"  # no step is clipped: the speculative updates are kept


@pytest.fixture(scope="module")
def plain(lab):
    """name -> the output directory of the uninterrupted run with the default settings (its log in .log)."""
    done = {}

    def of(name):
        if name not in done:
            done[name] = lab.train(name, f"{name}_plain")
        return f"{name}_plain"
    of.log = done
    return of


# ----------------------------------------------------------------------------------------------- the same training
@pytest.mark.parametrize("name", MODELS)
def test_equals_transformers_and_adamw(lab, plain, name):
    out = plain(name)
    got = lab.exported(out)
    lab.same_training(name, got)  # (and no second copy of a tied output matrix in the export)
    assert lab.result(out)["eval_loss"] == pytest.approx(lab.plain_eval(lab.model(name), got), rel=1e-9)
    steps = lab.rows(out)
    assert [r["lr"] for r in steps] == [schedule.lr_at(s, OPT, STEPS) for s in range(1, STEPS + 1)]
    masks = [lab.docs["train"][d][1] for d in data.Batches(48, 16, 1).at(1)]
    assert steps[0]["targets"] == sum(int(m[1:].sum()) for m in masks)


@pytest.mark.parametrize("name", MODELS)
def test_hand_written_backward_passes(lab, name):
    """The kernels' formulas, wired into the engine as the kernels are."""
    log = lab.train(name, f"{name}_manual", "engine.kernels=manual")
    lab.same_training(name, lab.exported(f"{name}_manual"))
    made = [int(w) for line in log.splitlines() if line.startswith("finished:") for w in line.split() if w.isdigit()]
    assert made[0] > 0 and made[1] > made[2] > 0, made  # gradients written in place; activations as tokens, fewer recomputations


WAYS = {
    "after_norm": (["engine.update=after_norm"], 1.0),
    "kept": ([KEEP], 1e9),
    "redone": (["optim.clip=0.5", "engine.always_speculate=true"], 0.5),
    "no_clipping": (["optim.clip=0"], 0),
    "every_micro": (["engine.exchange=micro", "engine.group_size=2"], 1.0),
    "every_micro_kept": (["engine.exchange=micro", "engine.group_size=1", KEEP], 1e9),
    "four_ranks": (["launch.procs=4", "engine.group_size=2", "engine.update=after_norm"], 1.0),
    "one_group": (["engine.group_size=8"], 1.0),
    "groups_of_one": (["engine.group_size=1"], 1.0),
    "in_two_calls": (["engine.step_calls=2", "engine.micro_tokens=40"], 1.0),
    "nothing_recomputed": (["engine.recompute=0", "engine.kernels=manual"], 1.0),
    "less_recomputed": (["engine.recompute=1", "engine.kernels=manual"], 1.0),
    "one_ahead": (["engine.prefetch=1", "engine.late_from=0", KEEP], 1e9),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", ["qwen3", "qwen3_5"])  # tied: the first and the last unit's gradients are one
def test_ways_a_step_can_run(lab, name, way):
    over, clip = WAYS[way]
    log = lab.train(name, f"{name}_{way}", *over)
    lab.same_training(name, lab.exported(f"{name}_{way}"), clip=clip)
    if way in ("kept", "redone"):
        # the first step does not speculate unless told to
        want = f"{STEPS} steps updated speculatively, 0 kept" if way == "redone" else f"{STEPS - 1} steps updated speculatively, {STEPS - 1} kept"
        assert want in log


@pytest.mark.parametrize("plant, over", [("recomputation", []), ("recomputation", ["engine.kernels=manual"]), ("no_exchange", []), ("no_exchange", ["engine.exchange=micro"]),
                                         ("update_before_the_exchange", [KEEP, "engine.always_speculate=true"])])
def test_planted_errors_are_noticed(lab, plant, over):
    out = f"plant_{plant}_{len(over)}"
    lab.train("qwen3", out, f"engine.plant=plants:{plant}", *over)
    lab.told_apart("qwen3", lab.exported(out), clip=1e9 if KEEP in over else 1.0)


@pytest.mark.parametrize("wrong", ["optim.decay_1d=true", "optim.warmup_steps=0", "data.seed=2"])
def test_other_settings_are_noticed(lab, wrong):
    out = "wrong_" + wrong.split("=")[0]
    lab.train("qwen3", out, wrong)
    lab.told_apart("qwen3", lab.exported(out))


def test_two_tensors_are_not_one(lab, plain):
    """A reference that trains input embedding and output matrix as two tensors is told apart from the tied model."""
    def untie(m):
        m.lm_head.weight = torch.nn.Parameter(m.model.embed_tokens.weight.detach().clone())

    want, reverse = lab.reference("qwen3", prepare=untie)
    want, reverse = ({k: v for k, v in d.items() if k != "lm_head.weight"} for d in (want, reverse))
    assert lab.distance(lab.exported(plain("qwen3")), lab.made["qwen3"], want, reverse)[0] > 10


def test_distillation_loss(lab):
    """pg_k1 with a temperature and an active clamp."""
    over, loss = ["loss.mode=pg_k1", "loss.clamp=1.5", "loss.temperature=0.8"], pg_k1(1.5, 0.8)
    lab.train("llama", "pg", *over)
    got = lab.exported("pg")
    lab.same_training("llama", got, loss=loss)
    assert lab.result("pg")["eval_loss"] == pytest.approx(lab.plain_eval(lab.model("llama"), got, loss), rel=1e-9)
    first = lab.rows("pg")[0]
    assert first["tok_max"] > 1.5 and first["tok_min"] < -1.5 and first["tok_abs_mean"] > 0
    refs = np.concatenate([r for _, _, r in lab.docs["train"]])
    shifted = lab.store("train_shifted", lab.docs["train"], ref=np.roll(refs, 1))
    lab.train("llama", "pg_shifted", *over, f"data.train={shifted}")
    lab.told_apart("llama", lab.exported("pg_shifted"), loss=loss)


# ----------------------------------------------------------------------------------------------- stopping and resuming
@pytest.mark.parametrize("name", ["qwen3", "qwen3_5"])
def test_resumed_run_has_the_same_bits(lab, plain, name):
    whole, out = plain(name), f"{name}_cut"
    lab.train(name, out, "train.stop_at_step=3")
    at3 = checkpoint.latest(lab.tmp / out / "checkpoints")
    assert at3.name == "step_00000003" and not (lab.tmp / out / "export").exists()
    assert "resuming" in lab.train(name, out, "resume=auto")
    assert same_bits(lab.exported(whole), lab.exported(out))
    assert [(r["step"], r["loss"]) for r in lab.rows(out)] == [(r["step"], r["loss"]) for r in lab.rows(whole)]
    # by another number of GPUs, in other groups: the same up to the summation order
    lab.train(name, f"{name}_other", f"resume={at3}", "engine.group_size=2", "launch.procs=4")
    lab.same_training(name, lab.exported(f"{name}_other"))


def test_both_copies_of_a_tied_tensor(lab, plain):
    rd = checkpoint.StateReader(checkpoint.latest(lab.tmp / plain("qwen3") / "checkpoints"))
    last = len(rd.units) - 1
    n = rd.units[0]["layout"][0][2]
    assert [rd.units[i]["layout"][0][:3] for i in (0, last)] == [["weight", 0, n], ["lm_head.weight", 0, n]]
    for kind in ("master", "m", "v"):
        assert np.array_equal(rd.read(kind, 0, 0, n), rd.read(kind, last, 0, n))


def test_resume_without_moments_differs(lab, plain):
    lab.train("qwen3", "no_moments", "train.stop_at_step=3", "checkpoint.moments=none")
    lab.train("qwen3", "no_moments", "resume=auto")
    lab.told_apart("qwen3", lab.exported("no_moments"))


def test_what_happens_between_steps_changes_nothing(lab, plain):
    lab.train("qwen3", "between", "eval.every_steps=2", "checkpoint.every_steps=2", "checkpoint.keep_last=1", "eval.at_start=true")
    assert same_bits(lab.exported("between"), lab.exported(plain("qwen3")))
    evals = lab.rows("between", "eval_loss")
    assert [r["eval_step"] for r in evals] == [0, 2, 4, 6] and len({r["eval_loss"] for r in evals}) == 4
    assert evals[-1]["eval_loss"] == lab.result(plain("qwen3"))["eval_loss"]
    assert [p.name for p in (lab.tmp / "between" / "checkpoints").iterdir()] == ["step_00000006"]
    lab.train("qwen3", "clock", "checkpoint.every_minutes=0.0005", "checkpoint.keep_last=2")
    assert same_bits(lab.exported("clock"), lab.exported(plain("qwen3")))
    assert len(lab.rows("clock", "checkpoint")) >= 3 and len(list((lab.tmp / "clock" / "checkpoints").iterdir())) == 2


def test_stop_file(lab, plain):
    (lab.tmp / "stopped").mkdir()
    (lab.tmp / "stopped" / "STOP").touch()
    assert "stopping after step 1" in lab.train("qwen3", "stopped")
    assert checkpoint.latest(lab.tmp / "stopped" / "checkpoints").name == "step_00000001" and not (lab.tmp / "stopped" / "STOP").exists()
    lab.train("qwen3", "stopped", "resume=auto")
    assert same_bits(lab.exported("stopped"), lab.exported(plain("qwen3")))


def test_a_signal_to_the_whole_process_group(lab):
    """What a batch system does before it takes a job away: the ranks finish their step, write a checkpoint and leave with exit code 0. (Many
    steps, so that plans are still asked for when the signal comes: the planner process gets it, too, and must outlive it.)"""
    lab.train("qwen3", "undisturbed", "train.epochs=8")
    proc = subprocess.Popen(lab.command("qwen3", "signalled", "train.epochs=8"), env=lab.environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    log, t0 = lab.tmp / "signalled" / "steps.jsonl", time.time()
    while proc.poll() is None and time.time() - t0 < 120 and not (log.exists() and '"step": 2,' in log.read_text()):
        time.sleep(0.005)
    os.killpg(proc.pid, signal.SIGTERM)
    text = proc.communicate(timeout=120)[0]
    last = [r["step"] for r in lab.rows("signalled")][-1]
    assert proc.returncode == 0 and "stopping after step" in text and 2 <= last < 24, text[-2000:]
    assert checkpoint.latest(lab.tmp / "signalled" / "checkpoints").name == f"step_{last:08d}" and not (lab.tmp / "signalled" / "export").exists()
    lab.train("qwen3", "signalled", "resume=auto", "train.epochs=8")
    assert same_bits(lab.exported("signalled"), lab.exported("undisturbed"))


# ----------------------------------------------------------------------------------------------- space
def test_no_space(lab, plain):
    """Faked here: the free space of the file system and of its quotas."""
    said = lab.train("qwen3", "full", "checkpoint.min_free_gb=0", fails=True, MANTLE_FREE_BYTES="1000")
    assert "not enough space" in said and not (lab.tmp / "full" / "steps.jsonl").exists()
    # it shrinks before the save: the weights only
    size = sum(f.stat().st_size for f in checkpoint.latest(lab.tmp / plain("qwen3") / "checkpoints").glob("rank*.bin"))
    lab.train("qwen3", "shrunk", "checkpoint.min_free_gb=0", MANTLE_FREE_BYTES=f"1e15,{size // 2}")
    (saved,) = lab.rows("shrunk", "checkpoint")
    assert saved["moments"] == "none" and "reduced" in saved
    assert list(checkpoint.StateReader(checkpoint.latest(lab.tmp / "shrunk" / "checkpoints")).kinds) == ["master"]
    assert same_bits(lab.exported("shrunk"), lab.exported(plain("qwen3")))
    # none at all: no checkpoint, but the training is complete
    lab.train("qwen3", "none", "checkpoint.min_free_gb=0", MANTLE_FREE_BYTES="1e15,0")
    assert lab.rows("none", "checkpoint_skipped") and [r["loss"] for r in lab.rows("none")] == [r["loss"] for r in lab.rows(plain("qwen3"))]
    assert not (lab.tmp / "none" / "checkpoints").exists() and not (lab.tmp / "none" / "export").exists()


# ----------------------------------------------------------------------------------------------- weights in and out
def test_a_multimodal_checkpoint(lab, plain):
    """The language model under another prefix, next to tensors that are not trained; and what iter_params hands out between two steps."""
    mm, own = lab.tmp / "model_mm", lab.made["qwen3_5"] if lab.model("qwen3_5") else None
    mm.mkdir()
    (mm / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": Q35, "tie_word_embeddings": False}))
    others = {"model.visual.dummy.weight": torch.randn(7, 5, dtype=torch.float64), "mtp.dummy": torch.randn(3, dtype=torch.float64)}
    there = lambda k: k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
    lab.write(mm, {**{there(k): v for k, v in own.items()}, **others})
    lab.train(str(mm), "mm", "engine.dump_params=3")
    got, text = lab.exported("mm"), lab.exported(plain("qwen3_5"))
    assert set(got) == {there(k) for k in text} | set(others)
    assert all(torch.equal(got[there(k)], text[k]) for k in text) and all(torch.equal(got[k], v) for k, v in others.items())
    # after step 3: every rank hands out the weights of that step, in the same order
    lab.train("qwen3_5", "to_three", "train.stop_at_step=3")
    rd = checkpoint.StateReader(checkpoint.latest(lab.tmp / "to_three" / "checkpoints"))
    at3 = {there(k): t for i in range(len(rd.units)) for k, t in rd.tensors(i)}
    ranks = [torch.load(lab.tmp / "mm" / f"params_step3_rank{r}.pt") for r in range(8)]
    assert all(list(d) == list(ranks[0]) and same_bits(d, at3) for d in ranks)


def test_command_line(lab, plain):
    """export, info."""
    ck = checkpoint.latest(lab.tmp / plain("qwen3") / "checkpoints")
    run = lambda *a: subprocess.run([*lab.command("qwen3", "x")[:3], *map(str, a)], env=lab.environment(), capture_output=True, text=True, check=True).stdout
    told = json.loads(run("info", ck))
    assert (told["step"], told["ranks"], told["group_size"], told["units"]) == (STEPS, 8, 4, 5)
    run("export", ck, lab.tmp / "again", "--dtype", "bf16")
    want = lab.exported(plain("qwen3"))
    assert same_bits(lab.tensors(lab.tmp / "again"), {k: v.to(torch.bfloat16) for k, v in want.items()})
    assert json.loads((lab.tmp / "again" / "config.json").read_text())["torch_dtype"] == "bfloat16"


# ----------------------------------------------------------------------------------------------- looking inside
def test_time_phases(lab, plain):
    lab.train("qwen3", "timed", "engine.time_phases=true")
    assert same_bits(lab.exported("timed"), lab.exported(plain("qwen3")))
    steps = lab.rows("timed")
    assert list(steps[1]["cpu_ms"]) == [f"{p}{i}" for i in range(steps[1]["micro"]) for p in ("fwd", "bwd")] + ["norm", "opt"]
    assert all(len(r["ranks2"]) == 8 and set(r["tail"]) == {"sent", "received", "norm"} for r in steps)
    assert all(len(r["ranks"]) == 8 and set(r["refresh"]) == {"slices", "weights", "fwd"} for r in steps[1:])


def test_the_watchdog(lab):
    """A rank that never answers: the others say what they wait for and end the run."""
    said = lab.train("qwen3", "stuck", "engine.watchdog_s=3", "engine.plant=plants:a_rank_that_stops", fails=True)
    assert "WATCHDOG rank0" in said and "weights=" in said and "wait_for" in said


def test_shared_files_are_gone(lab):
    """After runs that ended well and runs that did not."""
    import tempfile
    from pathlib import Path

    shm = Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
    before = set(shm.glob("mantle_*"))
    lab.train("qwen3", "files", "train.max_steps=1", "train.epochs=0")
    lab.train("qwen3", "files_stuck", "engine.watchdog_s=2", "engine.plant=plants:a_rank_that_stops", fails=True)
    assert set(shm.glob("mantle_*")) <= before
    shutil.rmtree(lab.tmp / "files_stuck")
