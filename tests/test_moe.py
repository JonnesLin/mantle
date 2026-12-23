# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Mixtures of experts: the block by itself against transformers' loop over the experts; the engine with the experts gathered like any other
weights (test_engine.py has that against the reference) and under expert parallelism, where they stay on their GPU and the tokens travel."""
import json

import pytest
import torch
from lab import MODELS, STEPS, same_bits

from mantle import checkpoint
from mantle.kernels import operators

ON, KEEP, NAME = "engine.expert_parallel=on", "optim.clip=1e9", "qwen3_5_moe"


# ----------------------------------------------------------------------------------------------- the block
def test_the_products(monkeypatch):
    """_Experts against autograd through the loop, with an expert that no token goes to."""
    from mantle.models import moe
    from mantle.models.backend import on

    class Engine:
        rank = 0
        direct_dst = staticmethod(lambda w: None)
        knob = staticmethod(lambda name: 0)

    monkeypatch.setattr(on, "rt", Engine)
    monkeypatch.setattr(on, "experts", operators)
    monkeypatch.setattr(on, "layer", None)
    torch.manual_seed(1)
    T, E, k, h, inter = 37, 9, 3, 16, 10
    new = lambda *shape: torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    x, w_gu, w_d, logits, probe = new(T, h), new(E, 2 * inter, h), new(E, h, inter), new(T, E), torch.randn(T, h, dtype=torch.float64)
    logits.data[:, 4] -= 50.0
    w, idx = moe.route(logits, k, True)

    def loop():
        out = torch.zeros_like(x)
        for e in range(E):
            pos, tok = torch.where((idx == e).t())
            gate, up = (x[tok] @ w_gu[e].t()).chunk(2, dim=-1)
            out = out.index_add(0, tok, (torch.nn.functional.silu(gate) * up) @ w_d[e].t() * w[tok, pos, None])
        return out

    leaves = x, logits, w_gu, w_d
    want, got = loop(), moe._Experts.apply(x, w, idx, w_gu, w_d)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12)
    dgot = torch.autograd.grad((got * probe).sum(), leaves, retain_graph=True)
    for a, b in zip(dgot, torch.autograd.grad((want * probe).sum(), leaves, retain_graph=True)):
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)
    assert not dgot[2][4].any() and not dgot[3][4].any() and all(dgot[2][e].any() for e in range(E) if e != 4)
    # the router's own backward pass
    monkeypatch.setattr(on, "layer", operators)
    w2, idx2 = moe.route(logits, k, True)
    assert torch.allclose(w, w2, rtol=1e-12) and torch.equal(idx, idx2)
    d = torch.randn(T, k, dtype=torch.float64)
    assert torch.allclose(*(torch.autograd.grad(v, logits, d, retain_graph=True)[0] for v in (w, w2)), rtol=1e-10, atol=1e-13)


def test_the_result_types_in_bf16():
    """What a GPU sends to the others has the type of the lane it travels through: the gradient of the routing weights is fp32."""
    gu, q, w = (torch.randn(shape, dtype=torch.bfloat16) for shape in ((6, 8), (6, 4), (6,)))
    dgu, h, dw = operators.act_backward(gu, q, w)
    assert (dgu.dtype, h.dtype, dw.dtype) == (torch.bfloat16, torch.bfloat16, torch.float32)
    assert torch.allclose(dw.double(), operators.act_backward(gu.double(), q.double(), w.double())[2], rtol=0.05, atol=0.05)


@pytest.mark.parametrize("parts", [[0.3, 0.7], [0.2, 0.0, 0.5, 0.3], [0.5, 0.25, 0.0]])
def test_the_servers_tables(parts):
    """What a server makes of its group's pairs: every pair on its experts once, by expert, the peers' rows and its own apart."""
    torch.manual_seed(2)
    T, E, k, own = 90, 12, 3, 4
    idx, ws = torch.rand(T, E).topk(k, dim=-1).indices, torch.rand(T * k, dtype=torch.float64)
    cut = [round(T * sum(parts[:i])) for i in range(len(parts))] + [T]
    key, w = operators.collect([idx[a:b].reshape(-1) for a, b in zip(cut, cut[1:])], [ws[k * a: k * b] for a, b in zip(cut, cut[1:])], own, own)
    key, order = torch.sort(key, stable=True)
    own_pair, total = k * cut[-2], int((key < own).sum())
    grp = operators.groups(key, order, own_pair, own)
    n_peer = int((order[:total] < own_pair).sum())
    m = operators.row_maps(key, order, w, grp, k, own_pair, total, n_peer, True)
    mine = torch.where((idx.reshape(-1) >= own) & (idx.reshape(-1) < 2 * own))[0]  # the pairs on experts 4 .. 7
    assert total == len(mine) and grp[0, -1] == total and grp[1, -1] == n_peer and grp[2, -1] == total - n_peer
    # the backward's order: row i belongs to token tok[i], with the weight wr[i]; pair p is row inv[p], or none
    assert torch.equal(torch.where(m["inv"] < total)[0], mine) and torch.equal(m["tok"][m["inv"][mine]], mine // k) and torch.equal(m["wr"][m["inv"][mine]], ws[mine])
    # the forward's: the peers' rows first, their tokens counted from the first requester, then this rank's own, counted from its first
    tokens = torch.where(torch.arange(total) < n_peer, m["ftok"], m["ftok"] + cut[-2])
    assert torch.equal(tokens[m["perm"]], m["tok"]) and torch.equal(m["fwr"][m["perm"]], m["wr"])
    for a, b, ends in ((0, n_peer, grp[1]), (n_peer, total, grp[2])):  # and each part is sorted by expert
        first = [0, *ends.tolist()]
        rows = torch.empty(total, dtype=torch.long)
        rows[m["perm"]] = key[:total].long()
        assert all((rows[a:b][first[e]: first[e + 1]] == e).all() for e in range(own))


# ----------------------------------------------------------------------------------------------- expert parallelism
WAYS = {
    "plain": ([], 1.0),
    "manual": (["engine.kernels=manual"], 1.0),
    "after_norm": (["engine.update=after_norm"], 1.0),
    "kept": ([KEEP], 1e9),
    "redone": (["optim.clip=0.5", "engine.always_speculate=true"], 0.5),
    "groups_of_two": (["engine.group_size=2"], 1.0),
    "every_micro": (["engine.exchange=micro", "engine.group_size=2"], 1.0),
    "one_group": (["launch.procs=4"], 1.0),
    "four_ranks": (["launch.procs=4", "engine.group_size=2", "engine.recompute=0"], 1.0),
    "as_loaded": (["engine.expert_balance=false"], 1.0),
    "one_pending": (["engine.expert_pending=1"], 1.0),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", [NAME, "qwen3_moe"])  # a mixture in every layer and a shared expert; in two of three, without one
def test_expert_parallelism_is_the_same_training(lab, name, way):
    out, (over, clip) = f"ep_{name}_{way}", WAYS[way]
    log = lab.train(name, out, ON, *over)
    lab.same_training(name, lab.exported(out), clip=clip)
    assert "experts in shards of" in log and ("dealt out" in log) == (way != "as_loaded")
    assert lab.result(out)["eval_loss"] == pytest.approx(lab.plain_eval(lab.model(name), lab.exported(out)), rel=1e-9)


@pytest.mark.parametrize("plant, over", [("an_owners_rows", [ON]), ("no_router_gradient", []), ("experts_without_tokens", [])])
def test_planted_errors_are_noticed(lab, plant, over):
    lab.train(NAME, f"plant_{plant}", f"engine.plant=plants:{plant}", *over)
    lab.told_apart(NAME, lab.exported(f"plant_{plant}"))


def test_stop_resume_and_the_experts_arrangement(lab):
    """Which experts share a GPU is chosen from the first batches; the checkpoint remembers it."""
    lab.train(NAME, "ep_whole", ON)
    lab.train(NAME, "ep_cut", ON, "train.stop_at_step=3")
    at3 = checkpoint.latest(lab.tmp / "ep_cut" / "checkpoints")
    orders = [u["order"] for u in json.loads((at3 / "meta.json").read_text())["units"] if u["kind"] == "expert"]
    layers, n = MODELS[NAME]["num_hidden_layers"], MODELS[NAME]["num_experts"]
    assert len(orders) == 2 * layers and all(sorted(o) == list(range(n)) for o in orders) and any(o != sorted(o) for o in orders)
    lab.train(NAME, "ep_cut", ON, "resume=auto")
    assert same_bits(lab.exported("ep_cut"), lab.exported("ep_whole"))
    # auto goes on as the checkpoint was written, here in other groups; off is refused
    lab.train(NAME, "ep_other", f"resume={at3}", "engine.expert_parallel=auto", "engine.group_size=2")
    lab.same_training(NAME, lab.exported("ep_other"))
    assert "expert parallelism" in lab.train(NAME, "ep_off", f"resume={at3}", "engine.expert_parallel=off", fails=True)


def test_when_it_is_on(lab):
    """auto: not for layers with this few weights. And experts that do not split into whole shards are gathered, which is said."""
    assert "expert parallelism" not in lab.train(NAME, "ep_auto", "engine.expert_parallel=auto", "train.max_steps=1", "train.epochs=0")
    assert "expert parallelism: off" in lab.train(NAME, "ep_eight", ON, "engine.group_size=8")
    lab.same_training(NAME, lab.exported("ep_eight"))


def test_an_evaluation_with_uneven_shares(lab):
    """10 conversations over 8 ranks: ranks with nothing left answer the others' requests with fillers."""
    lab.train(NAME, "ep_eval", ON, "eval.max_docs=10", "train.epochs=0", "train.max_steps=2")
    assert lab.result("ep_eval")["eval_loss"] == pytest.approx(lab.plain_eval(lab.model(NAME), lab.exported("ep_eval"), docs=10), rel=1e-9)


def test_parameters_handed_out(lab):
    """Between two steps every rank gets every tensor, the experts in the model's order: those of the run without expert parallelism."""
    for out, over in (("ep_params", [ON]), ("params", [])):
        lab.train(NAME, out, "train.epochs=0", "train.max_steps=2", "checkpoint.at_end=false", "checkpoint.export=none", "engine.dump_params=1", *over)
    ranks = [torch.load(lab.tmp / "ep_params" / f"params_step1_rank{r}.pt") for r in range(8)]
    want = torch.load(lab.tmp / "params" / "params_step1_rank0.pt")
    assert all(same_bits(p, ranks[0]) for p in ranks) and set(want) == set(lab.made[NAME])
    for k, w in want.items():
        assert (ranks[0][k] - w).abs().max() <= 1e-7 * (w - lab.made[NAME][k]).abs().max(), k


def test_one_tensor_per_expert(lab):
    """Checkpoints that store every expert's matrices as tensors of their own; the export has them stacked. And a vision tower next to the
    language model, carried over."""
    d, made = lab.tmp / "model_split", dict(lab.made[NAME]) if lab.model(NAME) else None
    d.mkdir()
    tensors = {"model.visual.x": torch.randn(4, dtype=torch.float64)}
    for k, t in made.items():
        k = k.replace("model.", "model.language_model.", 1)
        if k.endswith("experts.gate_up_proj") or k.endswith("experts.down_proj"):
            names = ("gate_proj", "up_proj") if "gate_up" in k else ("down_proj",)
            for e in range(t.shape[0]):
                tensors.update({f"{k.rpartition('.')[0]}.{e}.{n}.weight": part.clone() for n, part in zip(names, t[e].chunk(len(names)))})
        else:
            tensors[k] = t
    lab.write(d, tensors)
    text = {k: v for k, v in MODELS[NAME].items() if k != "architectures"}
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"], "text_config": text}))
    lab.train(NAME, "stacked", "engine.group_size=4")
    lab.train(str(d), "split")
    got, want = lab.exported("split"), lab.exported("stacked")
    assert set(got) == {k.replace("model.", "model.language_model.", 1) if k != "lm_head.weight" else k for k in want} | {"model.visual.x"}
    assert all(torch.equal(got[k.replace("model.", "model.language_model.", 1) if k != "lm_head.weight" else k], v) for k, v in want.items())
    assert torch.equal(got["model.visual.x"], tensors["model.visual.x"]) and len(lab.rows("split")) == STEPS
