# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""LoRA against PEFT: adapters on tiny random models, trained by 8 ranks in float64 from a given adapter (B not zero) with the base model
frozen, against PEFT's adapters on transformers' model trained by torch.optim.AdamW in one process. Then the files: PEFT loads the
exported adapter, a plain model loads the merged export, and both give the engine's evaluation loss."""
import json
import re

import pytest
import torch
from lab import MODELS, STEPS, hf_model, same_bits

from mantle import checkpoint, lora

peft = pytest.importorskip("peft")

MLP, ATTENTION = ["gate_proj", "up_proj", "down_proj"], ["q_proj", "k_proj", "v_proj", "o_proj"]
DELTA = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]
CASES = {  # model, settings, adapted layers in the whole model
    "all": ("qwen3", dict(r=4, alpha=8, targets=ATTENTION + MLP), 21),
    "two": ("qwen2", dict(r=2, alpha=6, targets=["q_proj", "v_proj"]), 6),
    "rslora": ("llama", dict(r=3, alpha=5, targets=ATTENTION + MLP, rslora=True), 21),
    # the norms, the embedding and the output matrix trained in full
    "saved": ("llama", dict(r=3, alpha=6, targets=ATTENTION, modules_to_save=["input_layernorm", "post_attention_layernorm", "norm", "embed_tokens", "lm_head"]), 12),
    "dora": ("llama", dict(r=3, alpha=6, targets=ATTENTION + MLP, dora=True), 21),
    "delta": ("qwen3_5", dict(r=4, alpha=8, targets=ATTENTION + MLP + DELTA), 31),
    # adapters on the token mixers, the shared expert and its gate; the routed experts and the routers stay frozen
    "moe": ("qwen3_5_moe", dict(r=4, alpha=8, targets=ATTENTION + MLP + DELTA + ["shared_expert_gate"]), 35),
}


class Case:
    """A model, a starting adapter in PEFT's format (B random), and PEFT's training from it."""

    def __init__(self, lab, name):
        self.lab, self.name = lab, name
        self.model, self.settings, self.count = CASES[name]
        self.base, self.init = lab.model(self.model), lab.tmp / f"init_{name}"
        m = self.wrap(self._plain())
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.05)
                elif "modules_to_save" in n:  # what is trained in full does not start at the base model's values
                    p.add_(torch.randn_like(p) * 0.02)
                elif "lora_magnitude_vector" in n:  # nor the magnitudes at the row norms
                    p.mul_(1 + 0.05 * torch.randn_like(p))
        m.save_pretrained(str(self.init))
        self.start = self.adapter(self.init)

    def _plain(self, weights=None):
        m = hf_model(self.base)
        m.load_state_dict(weights or self.lab.made[self.model], strict=False)
        return m

    def wrap(self, m, layers=None, alpha=None):
        s = self.settings
        return peft.get_peft_model(m, peft.LoraConfig(r=s["r"], lora_alpha=alpha or s["alpha"], target_modules=s["targets"], lora_dropout=0.0, bias="none",
                                                      task_type="CAUSAL_LM", use_rslora=s.get("rslora", False), use_dora=s.get("dora", False), layers_to_transform=layers,
                                                      modules_to_save=s.get("modules_to_save")))

    @staticmethod
    def file_key(n):
        """A PEFT model's parameter name -> its key in an adapter file."""
        return n.replace(".default.weight", "") if "lora_magnitude_vector" in n else n.replace(".modules_to_save.default", "").replace(".default", "")

    def adapter(self, d):
        return {k: t.double() for k, t in self.lab.tensors(d).items()}

    def reference(self, layers=None, alpha=None, clip=1.0):
        """(trained adapter, the same with the conversations summed in the opposite order), by an adapter file's keys."""
        key = "lora", self.name, tuple(layers or ()), alpha, clip
        if key not in self.lab.references:
            def prepare(m):
                m = self.wrap(m, layers, alpha)
                with torch.no_grad():
                    for n, p in m.named_parameters():
                        if p.requires_grad:
                            p.copy_(self.start[self.file_key(n)])
                return m
            self.lab.references[key] = [{self.file_key(n): p for n, p in d.items()} for d in self.lab.reference(self.model, clip=clip, prepare=prepare)]
        return self.lab.references[key]

    def train(self, out, *over, init=True):
        s = self.settings
        given = [f"lora.{k}={json.dumps(v)}" for k, v in s.items()] + ([f"lora.init={self.init}"] if init else [])
        return self.lab.train(self.model, out, *given, "checkpoint.export=adapter", *over)

    def trained(self, out):
        return self.adapter(self.lab.tmp / out / "export")

    def same(self, out, apart=False, **reference):
        d, where = self.lab.distance(self.trained(out), self.start, *self.reference(**reference))
        assert (d > 10 if apart else d <= 1), (d, where)

    def evaluated(self, weights=None, adapter=None):
        """The validation loss of a plain model, or of the base model with an adapter directory loaded by PEFT."""
        m = self._plain(weights)
        if adapter is not None:
            m = peft.PeftModel.from_pretrained(m, str(adapter))
        m.eval()
        from lab import ce, labels_of

        total = count = 0
        with torch.no_grad():
            for ids, mask, _ in self.lab.docs["val"]:
                ids, labels = labels_of(ids, mask)
                total, count = total + float(ce(m(input_ids=ids[None]).logits[0], labels)), count + int((labels != -100).sum())
        return total / count


@pytest.fixture(scope="module")
def case(lab):
    made = {}
    return lambda name: made.setdefault(name, None) or made.update({name: Case(lab, name)}) or made[name]


# ----------------------------------------------------------------------------------------------- the same training, the same files
@pytest.mark.parametrize("kernels", ["torch", "manual"])
@pytest.mark.parametrize("name", CASES)
def test_equals_peft(lab, case, name, kernels):
    c, out = case(name), f"lora_{name}_{kernels}"
    c.train(out, f"engine.kernels={kernels}")
    c.same(out)
    if kernels == "manual":
        return
    got, loss = c.trained(out), lab.result(out)["eval_loss"]
    assert c.evaluated(adapter=lab.tmp / out / "export") == pytest.approx(loss, rel=1e-9)
    # merged into the base model
    ck = checkpoint.latest(lab.tmp / out / "checkpoints")
    checkpoint.export_hf(ck, lab.tmp / f"{out}_merged", dtype="keep", log=lambda *a: None)
    merged, base = lab.tensors(lab.tmp / f"{out}_merged"), lab.made[c.model]
    if MODELS[c.model]["tie_word_embeddings"]:
        assert torch.equal(merged.pop("lm_head.weight"), base["model.embed_tokens.weight"])  # carried over: nothing trained it
    assert set(merged) == set(base) and c.evaluated(weights=merged) == pytest.approx(loss, rel=1e-9)
    changed = {k for k in base if not torch.equal(merged[k], base[k])}
    adapted = {k.removeprefix(lora.PREFIX).replace(".lora_A.weight", ".weight") for k in got if k.endswith("lora_A.weight")}
    full = {k.removeprefix(lora.PREFIX) for k in got if "lora_" not in k}
    assert changed == adapted | full and len(adapted) == c.count and len(full) == (9 if name == "saved" else 0)
    # the checkpoint holds what is trained and nothing else: weights and two moments, padded
    state, n = sum(f.stat().st_size for f in ck.glob("rank*.bin")), sum(t.numel() for t in got.values())
    assert n * 24 <= state < n * 24 + 24 * 1024 * len(MODELS[c.model]) and checkpoint.StateReader(ck).meta["lora"]["r"] == c.settings["r"]
    conf = json.loads((lab.tmp / out / "export" / "adapter_config.json").read_text())
    assert conf["use_dora"] == (name == "dora") and conf["use_rslora"] == (name == "rslora") and conf["modules_to_save"] == c.settings.get("modules_to_save")


WAYS = {
    "after_norm": (["engine.update=after_norm"], 1.0),
    "kept": (["optim.clip=1e9"], 1e9),
    "redone": (["optim.clip=0.05", "engine.always_speculate=true"], 0.05),
    "every_micro": (["engine.exchange=micro", "engine.group_size=2"], 1.0),
    "four_ranks": (["launch.procs=4", "engine.group_size=2", "engine.recompute=0"], 1.0),
    "one_group": (["engine.group_size=8"], 1.0),
    "groups_of_one": (["engine.group_size=1"], 1.0),
    "separate_products": (["engine.lora_fused_mlp=false", "engine.kernels=manual"], 1.0),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", ["all", "delta"])
def test_ways_a_step_can_run(case, name, way):
    over, clip = WAYS[way]
    case(name).train(f"lora_{name}_{way}", *over)
    case(name).same(f"lora_{name}_{way}", clip=clip)


def test_another_alpha_is_noticed(case):
    case("all").train("lora_alpha")
    case("all").same("lora_alpha", apart=True, alpha=9)


@pytest.mark.parametrize("name, over", [("all", []), ("saved", []), ("dora", []), ("delta", []), ("moe", []), ("all", ["lora.dropout=0.25"]), ("all", ["lora.layers=2"])])
def test_resumed_run_has_the_same_bits(case, name, over):
    c, out = case(name), f"lora_{name}_{len(over)}{over[0][5:9] if over else ''}"
    c.train(out, *over)
    c.train(out + "_cut", *over, "train.stop_at_step=3")
    c.train(out + "_cut", *over, "resume=auto")
    assert same_bits(c.trained(out), c.trained(out + "_cut"))


# ----------------------------------------------------------------------------------------------- the last layers only
@pytest.mark.parametrize("name, top, over", [("all", [1, 2], []), ("all", [1, 2], ["engine.update=after_norm", "launch.procs=4", "engine.group_size=2"]),
                                             ("all", [1, 2], ["engine.kernels=manual"]), ("delta", [2, 3], []), ("moe", [2, 3], []),
                                             ("moe", [2, 3], ["engine.expert_parallel=on"])])
def test_the_last_layers(lab, case, name, top, over):
    """Adapters on the last two layers only: PEFT's layers_to_transform. The layers below run without a backward pass."""
    c, out = case(name), f"lora_top_{name}_{len(over)}"
    log = c.train(out, "lora.layers=2", *over)
    c.same(out, layers=top)
    got = c.trained(out)
    assert {int(re.search(r"layers\.(\d+)", k)[1]) for k in got} == set(top)
    conf = json.loads((lab.tmp / out / "export" / "adapter_config.json").read_text())
    assert conf["layers_to_transform"] == top
    assert c.evaluated(adapter=lab.tmp / out / "export") == pytest.approx(lab.result(out)["eval_loss"], rel=1e-9)
    if name == "all" and not over:
        whole = c.train("lora_whole")
        in_place = [int(line.split()[1]) for text in (log, whole) for line in text.splitlines() if line.startswith("finished:")]
        assert in_place[0] * 3 == in_place[1] * 2  # two of three layers have a backward pass


# ----------------------------------------------------------------------------------------------- expert parallelism, dropout, the start
def test_frozen_experts_that_stay_on_their_gpu(lab, case):
    c = case("moe")
    assert "expert parallelism" not in c.train("lora_moe_auto", "engine.expert_parallel=auto", "train.max_steps=1", "train.epochs=0")
    assert "experts in shards of" in c.train("lora_moe_on", "engine.expert_parallel=on")
    c.same("lora_moe_on")


def test_dropout(lab, case):
    c = case("all")
    for out, over in (("drop", []), ("drop_again", []), ("drop_manual", ["engine.kernels=manual"])):
        c.train(out, "lora.dropout=0.25", *over)
    c.train("undropped")
    a, again, manual, without = (c.trained(o) for o in ("drop", "drop_again", "drop_manual", "undropped"))
    far = lambda x, y: max((x[k] - y[k]).abs().max().item() for k in x)
    assert same_bits(a, again) and far(a, manual) < 1e-10 and far(a, without) > 1e-5
    assert json.loads((lab.tmp / "drop" / "export" / "adapter_config.json").read_text())["lora_dropout"] == 0.25
    assert c.evaluated(adapter=lab.tmp / "drop" / "export") == pytest.approx(lab.result("drop")["eval_loss"], rel=1e-9)  # (evaluated without)


def test_dropouts_gradients(monkeypatch):
    """The Function against autograd through the formula with the same mask."""
    from mantle.models.backend import on

    monkeypatch.setattr(on, "rt", type("Engine", (), {"direct_weight_grad": staticmethod(lambda *a, **k: False)}))
    gen = torch.Generator().manual_seed(11)
    x, W, A, B, G = (torch.randn(*s, generator=gen, dtype=torch.float64) for s in ((2, 5, 6), (4, 6), (3, 6), (4, 3), (2, 5, 4)))
    leaves = [t.requires_grad_() for t in (x, A, B)]
    mask = lora._mask((10, 6), 0.3, 77, W)
    got = torch.autograd.grad((lora._LoraDrop.apply(x, 1.5, 0.3, 77, W, None, A, B) * G).sum(), leaves)
    want = torch.autograd.grad(((x @ W.t() + 1.5 * ((x.view(-1, 6) * mask) @ A.t() @ B.t()).view(2, 5, 4)) * G).sum(), leaves)
    assert all(torch.allclose(a, b, rtol=1e-12) for a, b in zip(got, want))
    big = lora._mask((400, 50), 0.3, 5, W)
    assert set(big.unique().tolist()) == {0.0, 1 / 0.7} and float((big > 0).double().mean()) == pytest.approx(0.7, abs=0.02)
    assert not torch.equal(big, lora._mask((400, 50), 0.3, 6, W))


def test_the_default_start(lab, case):
    """B = 0: before training the model is the base model, with DoRA too (the magnitudes start at the row norms). Then it learns."""
    for name in ("all", "dora"):
        c, out = case(name), f"fresh_{name}"
        c.train(out, "eval.at_start=true", init=False)
        assert lab.rows(out, "eval_loss")[0]["eval_loss"] == pytest.approx(c.evaluated(), rel=1e-9)
        assert len(lab.rows(out)) == STEPS and all(t.abs().max() > 0 for t in c.trained(out).values())
    start = lora.Initial({"seed": 3, "init": None}, {"r": 4})
    a = [start.flat(f"model.layers.{i}.mlp.up_proj.lora_A.weight", (4, 2500)) for i in (0, 0, 1)]
    assert torch.equal(a[0], a[1]) and not torch.equal(a[0], a[2]) and 0.99 / 50 < a[0].abs().max() <= 1 / 50
    assert float(a[0].std()) == pytest.approx((1 / 50) / 3 ** 0.5, abs=2e-4) and not start.flat("x.lora_B.weight", (7, 4)).any()


def test_a_multimodal_models_adapter_config():
    """One regular expression that takes the language model's adapted layers only."""
    conf = lora.adapter_config({"r": 4, "alpha": 8, "rslora": False, "targets": ["q_proj", "up_proj"], "layers_prefix": "model.language_model.layers.", "first_layer": 2,
                                "n_layers": 4}, None)
    match = lambda n: re.fullmatch(conf["target_modules"], n)
    assert "layers_to_transform" not in conf
    assert match("base_model.model.model.language_model.layers.2.self_attn.q_proj") and match("model.language_model.layers.3.mlp.up_proj")
    assert not any(map(match, ("model.language_model.layers.1.self_attn.q_proj", "model.visual.blocks.2.attn.q_proj", "model.language_model.layers.2.self_attn.k_proj",
                               "model.language_model.layers.22.mlp.up_proj")))
