# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The pieces that run without an engine: configuration, knobs, data, plans, schedule, checkpoint files, the chat template's targets."""
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mantle import checkpoint, config, data, knobs, launch, planning, prepare, schedule

NEEDED = ["out=x", "model.path=m", "data.train=d"]


# ----------------------------------------------------------------------------------------------- configuration
def test_overrides():
    c = config.load(None, [*NEEDED, "optim.lr=3e-4", "engine.group_size=2", "optim.betas=[0.8, 0.9]", "engine.update=after_norm"])
    assert c["optim"]["lr"] == 3e-4 and c["optim"]["betas"] == [0.8, 0.9]
    assert c["engine"] == {"group_size": 2, "update": "after_norm"}
    assert c["checkpoint"]["export"] == "bf16"
    assert config.load(None, [*NEEDED, "lora.r=8"])["checkpoint"]["export"] == "adapter"


@pytest.mark.parametrize("wrong, says", [
    ("optim.lrr=1", "optim.lrr"), ("engine.micro_token=1", "did you mean micro_tokens"), ("engine.micro_tokens=many", "auto or a whole number"),
    ("engine.update=late", "speculative or after_norm"), ("optim.lr=fast", "a number"), ("optim.schedule=step", "optim.schedule"),
    ("checkpoint.export=adapter", "lora.r > 0"), ("lora.dropout=1.5", "lora.dropout"), ("engine=3", "engine must be a mapping"), ("optim", "not key=value")])
def test_wrong_settings_are_refused(wrong, says):
    with pytest.raises(SystemExit) as e:
        config.load(None, [*NEEDED, wrong])
    assert says in str(e.value), e.value


def test_missing_settings_are_refused():
    for left_out in NEEDED:
        with pytest.raises(SystemExit):
            config.load(None, [x for x in NEEDED if x != left_out])


def test_knobs(monkeypatch):
    assert knobs.convert("prefetch", "3") == 3 and knobs.convert("micro_tokens", "auto") == "auto" and knobs.convert("micro_tokens", 4096.0) == 4096
    # YAML reads on and off as booleans
    assert knobs.convert("expert_parallel", True) == "on" and knobs.convert("expert_parallel", False) == "off"
    assert knobs.convert("arena", "off") is False and knobs.convert("in_flight", None) is None
    monkeypatch.setenv("MANTLE_PREFETCH", "4")
    assert knobs.value("prefetch", {"prefetch": 1}) == 4 and knobs.value("in_flight", {"in_flight": 5}) == 5
    for name in knobs.KNOBS:  # every default is a value of its kind, and in the table
        assert knobs.convert(name, knobs.KNOBS[name].default) == knobs.KNOBS[name].default
        assert f"  {name} " in knobs.table()


def test_what_the_launcher_resolves(monkeypatch, tmp_path):
    """The configuration that the ranks get, and that <out>/config.json shows, has everything filled in: also what the environment set."""
    monkeypatch.setenv("MANTLE_UPDATE", "after_norm")
    f = tmp_path / "c.yaml"
    f.write_text("model: {path: m}\ndata: {train: d}\nengine: {prefetch: 1, update: speculative}\n")
    over = [f"out={tmp_path}", "launch.device=cpu", "resume=auto"]
    cfg, how = launch.resolve(f, over)
    assert cfg["engine"] == {"prefetch": 1, "update": "after_norm", "group_size": 4} and how == "by default"
    assert cfg["launch"]["procs"] == 8 and cfg["resume_dir"] is None
    monkeypatch.setenv("MANTLE_GROUP_SIZE", "2")
    assert launch.resolve(f, [*over, "launch.procs=6"])[0]["engine"]["group_size"] == 2
    with pytest.raises(SystemExit, match="not a multiple"):
        launch.resolve(f, [*over, "launch.procs=5"])
    with pytest.raises(SystemExit, match="not a complete checkpoint"):
        launch.resolve(f, [*over[:2], f"resume={tmp_path}"])


def test_groups_from_the_topology(monkeypatch):
    def topology(cells):
        head = "\t" + "\t".join(f"GPU{i}" for i in range(len(cells))) + "\tCPU Affinity\n"
        text = {"topo": head + "".join(f"GPU{i}\t" + "\t".join(row) + "\t0-31\n" for i, row in enumerate(cells)),
                "-L": "".join(f"GPU {i}: NVIDIA H200 NVL (UUID: GPU-{i}a{i}b-55)\n" for i in range(len(cells)))}
        monkeypatch.setattr(launch.subprocess, "run", lambda command, **k: type("R", (), {"stdout": text[command[1]]}))

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def machine(n, size, fast="NV18", slow="SYS"):
        return [["X" if i == j else fast if i // size == j // size else slow for j in range(n)] for i in range(n)]

    for n, size in ((8, 4), (8, 8), (4, 2), (2, 2)):
        topology(machine(n, size))
        assert launch.fast_groups(n) == size
    topology(machine(8, 1))
    assert launch.fast_groups(8) is None  # no NVLink
    topology(machine(8, 4))
    assert launch.fast_groups(6) is None and launch.fast_groups(4) == 4  # the first ranks only
    topology([["X" if i == j else "NV18" if (i - j) % 2 == 0 else "SYS" for j in range(4)] for i in range(4)])
    assert launch.fast_groups(4) is None  # 0 with 2 and 1 with 3: not neighbours
    topology(machine(8, 4))
    assert launch.gpus() == list(range(8)) and launch._count_gpus() == 8
    for named, want, size in (("4,5,6,7", [4, 5, 6, 7], 4), ("2, 3,4,5", [2, 3, 4, 5], 2), ("GPU-5a,GPU-1a1b-55", [5, 1], None), ("0,9,1", [0], None), ("", [], None)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", named)
        assert launch.gpus() == want and launch._count_gpus() == len(want)
        assert launch.fast_groups(len(want)) == size if want else True


def test_memory_per_token(tmp_path):
    """What the family counts for engine.micro_tokens = auto, against the peaks measured on H200 GPUs, in MB per token."""
    spec = importlib.util.spec_from_file_location("random_model", Path(__file__).resolve().parents[1] / "bench" / "random_model.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    for name, layers, measured in (("qwen3.5-27b", 64, 9.26), ("qwen3.5-27b", 16, 2.42), ("qwen3.5-9b", 8, 0.92), ("qwen3-14b", 40, 4.77), ("qwen3-32b", 64, 10.74),
                                   ("qwen3-32b", 16, 2.78), ("qwen3.5-35b-a3b", 40, 2.71), ("qwen3-30b-a3b", 48, 2.59)):
        config = dict(bench.SHAPES[name], num_hidden_layers=layers)
        (tmp_path / "config.json").write_text(json.dumps(config))
        counted = [bench.FAMILIES[config["model_type"]]({"path": str(tmp_path)}).act_bytes_per_token(level) / 1e6 for level in (0, 1, 2)]
        assert abs(counted[2] / measured - 1) < 0.04, (name, layers, counted[2], measured)
        assert counted[0] > counted[1] > counted[2]


# ----------------------------------------------------------------------------------------------- data
def test_batches_are_a_function_of_seed_and_step():
    want = []
    for epoch in range(2):
        order = np.random.default_rng(1 + epoch).permutation(900)
        want += [order[s * 64:(s + 1) * 64].tolist() for s in range(900 // 64)]
    b = data.Batches(900, 64, 1)
    assert [b.at(s) for s in (28, 1, 15, 14, 2)] == [want[s - 1] for s in (28, 1, 15, 14, 2)]
    with pytest.raises(SystemExit):
        data.Batches(10, 11, 0)


def test_token_store(tmp_path):
    np.save(tmp_path / "ids.npy", np.arange(10, 22, dtype=np.int32))
    np.save(tmp_path / "lens.npy", np.array([5, 1, 6], dtype=np.int32))
    s = data.TokenStore(tmp_path)
    assert (s.n, s.truncated, s.targets.tolist()) == (3, 0, [4, 0, 5])
    assert [x.tolist() for x in s.seq(0)] == [[10, 11, 12, 13, 14], [11, 12, 13, 14, -100]] and [x.tolist() for x in s.seq(1)] == [[15], [-100]]
    np.save(tmp_path / "mask.npy", np.array([1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1], dtype=np.uint8))
    np.save(tmp_path / "ref.npy", -np.arange(12, dtype=np.float32))
    s = data.TokenStore(tmp_path, max_len=4)
    assert (s.truncated, s.lens.tolist(), s.targets.tolist()) == (2, [4, 1, 4], [2, 0, 1])
    assert s.seq(0)[1].tolist() == [-100, 12, 13, -100] and s.seq(2)[1].tolist() == [-100, -100, 19, -100]
    assert s.refs(2).tolist() == [-7, -8, -9, 0]
    s.check_vocabulary(22)  # the largest token is 21
    with pytest.raises(SystemExit) as e:
        s.check_vocabulary(21)
    assert "token 21" in str(e.value) and "tokenizer" in str(e.value)


# ----------------------------------------------------------------------------------------------- plans
LENS = {d: 5 + (d * 37) % 90 for d in range(64)}


def test_planner_process():
    p = data.Planner(8, 4, 120, 0.001)
    try:
        for step in (1, 2, 3):
            p.request(step, list(range(64)), [LENS[d] for d in range(64)])
        assert [p.get(step) for step in (1, 2, 3)] == [planning.plan(list(range(64)), LENS, 8, 4, 120, seed=step, square=0.001) for step in (1, 2, 3)]
    finally:
        p.close()


def cost_of(plans, lens, group_size):
    """(what plan minimises, the mean per rank, the heaviest cell), in tokens."""
    T = [[sum(lens[d] for d in cell) for cell in p] for p in plans]
    groups = [sum(max(row) for row in zip(*T[i: i + group_size])) for i in range(0, len(T), group_size)]
    return max(groups), sum(map(sum, T)) / len(T), max(map(max, T))


@pytest.mark.parametrize("world, group_size, cap, square", list(itertools.product((1, 4, 8), (1, 4), (100, 400), (0.0, 0.002))))
def test_plans(world, group_size, cap, square):
    if world % group_size:
        return
    plans = planning.plan(list(range(64)), LENS, world, group_size, cap, square=square)
    assert sorted(d for r in plans for cell in r for d in cell) == list(range(64))  # everything once
    assert len(plans) == world and len({len(r) for r in plans}) == 1  # as many micro-batches on every rank
    cost, mean, heaviest = cost_of(plans, LENS, group_size)
    assert heaviest <= cap and mean <= cost
    if world * len(plans[0]) <= 16 and not square:  # with four conversations per cell and more
        assert cost < 1.03 * mean


def test_a_conversation_longer_than_the_cap_runs_alone():
    plans = planning.plan([0, 1, 2, 3], {0: 500, 1: 10, 2: 10, 3: 10}, 2, 2, 100)
    assert [0] in plans[0] + plans[1]
    assert planning.pack([0, 1, 2, 3], {0: 500, 1: 60, 2: 30, 3: 50}, 100) == [[0], [1, 2], [3]]


# ----------------------------------------------------------------------------------------------- schedule
def test_schedule():
    o = {"lr": 2.0, "warmup_steps": 4, "schedule": "cosine", "min_lr_ratio": 0.1}
    at = lambda s, **k: schedule.lr_at(s, dict(o, **k), 20)
    assert [at(1), at(4)] == [0.5, 2.0] and at(7, schedule="constant") == 2.0
    assert at(20) == pytest.approx(0.2) and at(12) == pytest.approx(2.0 * 0.55) == at(12, schedule="linear")
    assert at(8) > at(8, schedule="linear") > at(16, schedule="linear") > at(16)


# ----------------------------------------------------------------------------------------------- checkpoint files
def test_state_files(tmp_path):
    """Written by 8 ranks in groups of 4, with bf16 moments, read back as flat vectors."""
    units = [{"kind": "embed", "n": 1000, "n_pad": 1024, "shard_len": 256, "slice_len": 128, "layout": [["w", 0, 1000, [1000], "w"]]},
             {"kind": "expert", "n": 3072, "n_pad": 3072, "shard_len": 768, "slice_len": 384, "layout": [["a", 0, 3072, [8, 384], "L.a"]], "order": [3, 1, 0, 2, 7, 5, 6, 4]}]
    torch.manual_seed(1)
    flat, kinds = [torch.randn(u["n_pad"]) for u in units], {"master": "float32", "m": "bfloat16"}
    ck = tmp_path / "step_00000007"
    ck.mkdir()
    for r in range(8):
        w = checkpoint.RankWriter(ck, r, kinds)
        for u, f in zip(units, flat):
            begin = (r % 4) * u["shard_len"] + (r // 4) * u["slice_len"]
            mine = f[begin: begin + u["slice_len"]]
            w.write("master", mine.numpy())
            w.write("m", mine.to(torch.bfloat16).view(torch.int16).numpy())
        w.close()
    assert not checkpoint.complete(ck)
    checkpoint.write_meta(ck, 7, 8, 4, units, kinds, {})
    rd = checkpoint.StateReader(ck)
    assert (rd.step, rd.has("m"), rd.has("v"), checkpoint.latest(tmp_path)) == (7, True, False, ck)
    padded = np.concatenate([flat[0].numpy(), np.zeros(100, np.float32)])
    for a, b in ((0, 1024), (100, 900), (250, 260), (1000, 1100)):
        assert np.array_equal(rd.read("master", 0, a, b), padded[a:b])
    # an expert unit: place i held expert order[i]
    stacked = torch.empty(8, 384)
    stacked[units[1]["order"]] = flat[1].view(8, 384)
    for a, b in ((0, 3072), (380, 2700)):
        assert np.array_equal(rd.read("master", 1, a, b), stacked.reshape(-1).numpy()[a:b])
        assert np.array_equal(rd.read("m", 1, a, b), stacked.reshape(-1).to(torch.bfloat16).float().numpy()[a:b])


def test_rotation(tmp_path):
    for step in (1, 2, 3, 4):
        d = checkpoint.step_dir(tmp_path, step)
        d.mkdir()
        (d / "meta.json").write_text("{}")
    for left_over in ("step_00000002.tmp", "step_00000009.tmp"):
        (tmp_path / left_over).mkdir()
    checkpoint.rotate(tmp_path, 0)
    assert len(list(tmp_path.iterdir())) == 5
    checkpoint.rotate(tmp_path, 2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step_00000003", "step_00000004", "step_00000009.tmp"]  # the last one is being written
    assert checkpoint.latest(tmp_path).name == "step_00000004" and checkpoint.latest(tmp_path / "none") is None


def test_free_bytes(tmp_path):
    assert 0 < checkpoint.free_bytes(tmp_path / "not" / "yet" / "there") < 1 << 60


# ----------------------------------------------------------------------------------------------- the chat template's targets
class Template:
    """<role> content... <end>. The generation prompt is the assistant's header plus a token that the history does not have (as a template that
    opens a thinking block only when prompting)."""
    think, closing, prompt = [], [], [11, 5, 99]

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
        out = [1]
        for i, m in enumerate(msgs):
            last = m["role"] == "assistant" and i == len(msgs) - 1
            out += [10 if m["role"] == "user" else 11, 5] + (self.think if last else []) + list(m["content"]) + [2]
        return out + (self.prompt if add_generation_prompt else self.closing)


class Decorating(Template):
    """As Qwen3's: the last turn of what is rendered opens with an empty thinking block; earlier ones have none."""
    think, prompt = [50, 51], [11, 5]


class Closing(Decorating):
    """And a rendering ends with one more token."""
    closing = [3]


MESSAGES = [{"role": "user", "content": [20, 21]}, {"role": "assistant", "content": [30, 31, 32]}, {"role": "user", "content": [22]}, {"role": "assistant", "content": [33]}]


@pytest.mark.parametrize("template, want", [(Template, [30, 31, 32, 2, 33, 2]), (Decorating, [30, 31, 32, 2, 50, 51, 33, 2]), (Closing, [30, 31, 32, 2, 50, 51, 33, 2, 3])])
def test_assistant_turns(template, want):
    """What the assistant said and its end-of-turn token are targets, the header is not."""
    ids = template().apply_chat_template(MESSAGES)
    mask = prepare.assistant_mask(template(), MESSAGES, ids)
    assert [t for t, m in zip(ids, mask) if m] == want


def test_a_turn_that_is_not_in_the_rendering():
    other = MESSAGES[:1] + [{"role": "assistant", "content": [77, 78, 79]}] + MESSAGES[2:]
    assert prepare.assistant_mask(Template(), MESSAGES, Template().apply_chat_template(other)) is None
