# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""What the tests share: tiny random models of every kind, token stores, runs of the engine on CPU, and the same training by
transformers' model class and torch.optim.AdamW in one process, everything in float64.

The reference is transformers' own source with its fp32 detours (norms, the rotary embedding, the delta rule, the router's softmax)
turned into float64, so that a difference is a difference in the mathematics.
"""
import functools
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mantle import data, schedule  # noqa: E402

COMMON = {"hidden_size": 48, "intermediate_size": 80, "num_hidden_layers": 3, "num_attention_heads": 4, "vocab_size": 256, "rms_norm_eps": 1e-6,
          "hidden_act": "silu", "max_position_embeddings": 512, "bos_token_id": 1, "eos_token_id": 2, "attention_dropout": 0.0, "torch_dtype": "float32"}
Q35 = dict(COMMON, model_type="qwen3_5_text", architectures=["Qwen3_5ForCausalLM"], hidden_size=64, intermediate_size=96, num_hidden_layers=4,
           num_key_value_heads=2, head_dim=32, attention_bias=False, attn_output_gate=True, full_attention_interval=4,
           layer_types=["linear_attention"] * 3 + ["full_attention"], linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2,
           linear_num_value_heads=4, linear_value_head_dim=16, tie_word_embeddings=False, mamba_ssm_dtype="float32",
           rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"})
ROPE = {"rope_theta": 1000000.0, "rope_type": "default"}
MODELS = {
    # per-head norms of q and k, a head dimension that is not hidden / heads, tied embeddings
    "qwen3": dict(COMMON, model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_key_value_heads=2, head_dim=16, tie_word_embeddings=True, rope_parameters=ROPE),
    "qwen2": dict(COMMON, model_type="qwen2", architectures=["Qwen2ForCausalLM"], num_key_value_heads=2, tie_word_embeddings=True, rope_parameters=ROPE),
    "llama": dict(COMMON, model_type="llama", architectures=["LlamaForCausalLM"], num_key_value_heads=1, tie_word_embeddings=False, attention_bias=True, mlp_bias=True,
                  rope_parameters=ROPE),
    "mistral": dict(COMMON, model_type="mistral", architectures=["MistralForCausalLM"], num_key_value_heads=4, tie_word_embeddings=False, sliding_window=None,
                    rope_parameters=ROPE),
    # a mixture of experts in layers 0 and 2; the routing weights are not scaled to sum 1
    "qwen3_moe": dict(COMMON, model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], num_key_value_heads=2, head_dim=16, tie_word_embeddings=False, num_experts=16,
                      num_experts_per_tok=3, moe_intermediate_size=24, norm_topk_prob=False, decoder_sparse_step=1, mlp_only_layers=[1], rope_parameters=ROPE),
    # three Gated DeltaNet layers and one of attention
    "qwen3_5": Q35,
    "qwen3_5_tied": dict(Q35, tie_word_embeddings=True, linear_num_key_heads=4, linear_key_head_dim=8, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]),
    # the same with a mixture of 12 experts and a shared one in every layer
    "qwen3_5_moe": dict({k: v for k, v in Q35.items() if k != "intermediate_size"}, model_type="qwen3_5_moe_text", architectures=["Qwen3_5MoeForCausalLM"],
                        num_experts=12, num_experts_per_tok=3, moe_intermediate_size=24, shared_expert_intermediate_size=40, router_aux_loss_coef=0.001),
}
OPT = {"lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-2, "weight_decay": 0.1, "decay_1d": False, "clip": 1.0, "warmup_steps": 2, "schedule": "cosine", "min_lr_ratio": 0.1}
STEPS = 6


# ----------------------------------------------------------------------------------------------- transformers in float64
@functools.cache
def modeling(kind):
    """The modeling module of a model type, its arithmetic in float64."""
    name = kind.removesuffix("_text")
    path = f"transformers.models.{name}.modeling_{name}"
    original = importlib.import_module(path)
    source = Path(original.__file__).read_text()
    for a, b in ((".float()", ".double()"), ("torch.float32", "torch.float64"), ("dtype=torch.float,", "dtype=torch.float64,"), ("dtype=torch.float)", "dtype=torch.float64)")):
        source = source.replace(a, b)
    module = types.ModuleType(path)
    module.__package__, module.__file__ = path.rpartition(".")[0], original.__file__
    exec(compile(source, original.__file__, "exec"), module.__dict__)
    return module


def hf_model(path):
    """transformers' model for the checkpoint directory `path`, freshly initialised."""
    from transformers import AutoConfig

    conf = AutoConfig.from_pretrained(path)
    conf = getattr(conf, "text_config", conf)
    conf._attn_implementation = "sdpa"
    if "moe" in conf.model_type:
        conf._experts_implementation = "eager"
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        module = modeling(conf.model_type)
        return next(getattr(module, c) for c in vars(module) if c.endswith("ForCausalLM"))(conf)
    finally:
        torch.set_default_dtype(old)


def labels_of(ids, mask):  # independent of data.TokenStore.seq
    ids = torch.from_numpy(ids).long()
    lab = torch.full_like(ids, -100)
    for i in range(len(ids) - 1):
        if mask[i + 1]:
            lab[i] = ids[i + 1]
    return ids, lab


def ce(logits, lab, ref=None):
    return torch.nn.functional.cross_entropy(logits, lab, ignore_index=-100, reduction="sum")


def pg_k1(clamp, temperature):
    """The k1 policy-gradient distillation loss, summed: k1 = clamp(log p_student - log p_teacher) without gradient, times the importance
    ratio exp(log p - stop_gradient(log p)), whose value is 1 and whose gradient is that of log p."""
    def loss(logits, lab, ref):
        logp = torch.log_softmax(logits / temperature, dim=-1).gather(1, lab.clamp_min(0)[:, None])[:, 0]
        teacher = torch.cat([torch.from_numpy(ref[1:]).double(), torch.zeros(1, dtype=torch.float64)])  # of the token at i + 1
        k1 = (logp - teacher).clamp(-clamp, clamp).detach()
        return (k1 * torch.exp(logp - logp.detach()))[lab != -100].sum()
    return loss


# ----------------------------------------------------------------------------------------------- the lab
class Lab:
    def __init__(self, tmp):
        self.tmp, self.made, self.references = Path(tmp), {}, {}
        rng = np.random.default_rng(0)
        self.docs = {}
        for name, n in (("train", 48), ("val", 12)):
            docs = [rng.integers(3, 256, size=int(rng.integers(6, 40))).astype(np.int32) for _ in range(n)]
            masks = [(rng.random(len(d)) < 0.7).astype(np.uint8) for d in docs]
            refs = [(-np.abs(rng.normal(5.0, 2.5, size=len(d)))).astype(np.float32) for d in docs]
            self.docs[name] = list(zip(docs, masks, refs))
            self.store(name, self.docs[name])

    def store(self, name, docs, **replace):
        d = self.tmp / name
        d.mkdir(exist_ok=True)
        arrays = {"ids": [x for x, _, _ in docs], "mask": [m for _, m, _ in docs], "ref": [r for _, _, r in docs]}
        for key, parts in arrays.items():
            np.save(d / f"{key}.npy", replace.get(key, np.concatenate(parts)))
        np.save(d / "lens.npy", np.array([len(x) for x, _, _ in docs], dtype=np.int32))
        return str(d)

    def model(self, name):
        """Checkpoint directory of a random model, every parameter away from its initial value; the routers spread out."""
        if name not in self.made:
            d = self.tmp / f"model_{name}"
            d.mkdir()
            (d / "config.json").write_text(json.dumps(MODELS[name]))
            torch.manual_seed(len(name))
            m = hf_model(d)
            with torch.no_grad():
                for key, p in m.named_parameters():
                    p.add_(torch.randn_like(p) * (0.5 if key.endswith("mlp.gate.weight") else 0.05))
            tied = MODELS[name]["tie_word_embeddings"]
            assert (m.lm_head.weight is m.model.embed_tokens.weight) == tied
            self.made[name] = {k: p.detach().clone().contiguous() for k, p in m.named_parameters()}
            self.write(d, self.made[name], split=not tied)
        return self.tmp / f"model_{name}"

    def write(self, d, tensors, split=True):
        """As safetensors: a file per layer and an index, or one file without."""
        from safetensors.torch import save_file

        if not split:  # and, as some published checkpoints do, a tied output matrix stored a second time
            save_file(dict(tensors, **{"lm_head.weight": tensors["model.embed_tokens.weight"].clone()}), str(d / "model.safetensors"))
            return
        files = {}
        for k, t in tensors.items():
            files.setdefault(f"layers-{k.split('layers.')[1].split('.')[0]}.safetensors" if "layers." in k else "outside.safetensors", {})[k] = t
        for f, ts in files.items():
            save_file(ts, str(d / f))
        (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: f for f, ts in files.items() for k in ts}}))

    # ------------------------------------------------------------------------------------------- the engine
    def command(self, name, out, *overrides):
        """The same settings for every run; overrides come behind them."""
        base = {"model": {"path": str(self.model(name) if name in MODELS else name)},
                "data": {"train": str(self.tmp / "train"), "val": str(self.tmp / "val"), "batch_docs": 16, "max_seq_len": 64, "seed": 1},
                "train": {"epochs": 2}, "optim": OPT, "eval": {"at_end": True}, "checkpoint": {"at_end": True, "keep_last": 0, "export": "keep"},
                "launch": {"device": "cpu", "procs": 8},
                "engine": {"group_size": 4, "micro_tokens": 64, "cpu_dtype": "float64", "piece": 1000, "expert_parallel": "off"}}
        f = self.tmp / f"{out}.json"
        f.write_text(json.dumps(base))
        return [sys.executable, "-m", "mantle", "train", str(f), f"out={self.tmp / out}", *overrides]

    def environment(self, **env):
        return dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "tests"))), **env)

    def train(self, name, out, *overrides, fails=False, **env):
        """What the run printed. fails: it has to."""
        r = subprocess.run(self.command(name, out, *overrides), env=self.environment(**env), capture_output=True, text=True, timeout=600)
        assert bool(r.returncode) == fails, f"{out}: exit code {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
        return r.stdout + (r.stderr if fails else "")

    def tensors(self, d):
        from safetensors.torch import load_file

        return {k: t for f in sorted(Path(d).glob("*.safetensors")) for k, t in load_file(str(f)).items()}

    def exported(self, out):
        return self.tensors(self.tmp / out / "export")

    def rows(self, out, key="step"):
        return [r for r in map(json.loads, open(self.tmp / out / "steps.jsonl")) if key in r]

    def result(self, out):
        return json.loads((self.tmp / out / "result.json").read_text())

    # ------------------------------------------------------------------------------------------- the reference
    def reference(self, name, clip=OPT["clip"], loss=ce, prepare=None):
        """The trained weights, from the same steps in one process, twice: the conversations summed in the opposite order show how much the order
        alone changes. prepare(model): changes to the model before the training; what is then trainable is trained."""
        key = name, clip, loss, prepare
        if key not in self.references:
            self.references[key] = [self._reference(name, clip, loss, prepare, reverse) for reverse in (False, True)]
        return self.references[key]

    def _reference(self, name, clip, loss, prepare, reverse):
        m = hf_model(self.model(name))
        m.load_state_dict(self.made[name], strict=False)
        if prepare is not None:
            m = prepare(m) or m
        m.train()
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": [p for p in params if p.dim() > 1], "weight_decay": OPT["weight_decay"]},
                                 {"params": [p for p in params if p.dim() <= 1], "weight_decay": 0.0}],
                                lr=OPT["lr"], betas=tuple(OPT["betas"]), eps=OPT["eps"], foreach=False)
        docs, batches = self.docs["train"], data.Batches(len(self.docs["train"]), 16, 1)
        for step in range(1, STEPS + 1):
            batch = [(*labels_of(ids, mask), ref) for ids, mask, ref in (docs[d] for d in batches.at(step))]
            n_targets = float(sum(int((lab != -100).sum()) for _, lab, _ in batch))
            for g in opt.param_groups:
                g["lr"] = schedule.lr_at(step, OPT, STEPS)
            opt.zero_grad()
            for ids, lab, ref in reversed(batch) if reverse else batch:
                (loss(m(input_ids=ids[None]).logits[0], lab, ref) / n_targets).backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
        return {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}

    def distance(self, got, start, want, reverse):
        """The largest error in units of what counts as equal: three times what the summation order changes, or 1e-7 of the update."""
        assert set(got) == set(want), sorted(set(got) ^ set(want))[:4]
        worst = 0.0, ""
        for key, w in want.items():
            moved, err, floor = ((a - w).abs().max().item() for a in (start[key], got[key], reverse[key]))
            worst = max(worst, (err / max(3 * floor, 1e-7 * moved, 1e-15), f"{key}: error {err:.1e}, update {moved:.1e}, order {floor:.1e}"))
        return worst

    def same_training(self, name, got, **reference):
        d, where = self.distance(got, self.made[name], *self.reference(name, **reference))
        assert d <= 1.0, (d, where)

    def told_apart(self, name, got, **reference):
        d, where = self.distance(got, self.made[name], *self.reference(name, **reference))
        assert d > 10.0, (d, where)

    def plain_eval(self, path, weights, loss=ce, docs=None):
        """The mean loss per target of data.val by a plain forward of transformers' model."""
        m = hf_model(path)
        m.load_state_dict(weights, strict=False)
        m.eval()
        total = count = 0
        with torch.no_grad():
            for ids, mask, ref in self.docs["val"][:docs]:
                ids, lab = labels_of(ids, mask)
                total += float(loss(m(input_ids=ids[None]).logits[0], lab, ref))
                count += int((lab != -100).sum())
        return total / count


def same_bits(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
