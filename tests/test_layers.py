# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The models' layers against transformers' (its source in float64, lab.py): logits and the gradient of every parameter, for a packed
row of conversations against one conversation at a time. No engine."""
import pytest
import torch
from lab import MODELS, hf_model
from standalone import Standalone, reference

LENGTHS = 130, 2, 37, 64, 1  # over two chunks of the delta rule, shorter than its convolution, exactly a chunk, a single token


def conversations():
    torch.manual_seed(3)
    return [torch.randint(3, 256, (n,)) for n in LENGTHS]


@pytest.fixture(scope="module")
def want(lab):
    """name -> (probe, transformers' logits, its gradients)."""
    done = {}

    def of(name):
        if name not in done:
            path, probe = lab.model(name), torch.randn(sum(LENGTHS), 256, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
            done[name] = probe, *reference(path, lab.made[name], conversations(), probe)
        return done[name]
    return of


def worst(got, want):
    return max(((got[k] - w).abs().max() / w.abs().max().clamp_min(1e-30)).item() for k, w in want.items())


@pytest.mark.parametrize("kernels", ["torch", "manual"])
@pytest.mark.parametrize("name", MODELS)
def test_packed_row_equals_transformers(lab, want, name, kernels):
    """torch: autograd through the reference operators; manual: the kernels' hand-written backward passes."""
    probe, logits, grads = want(name)
    ours = Standalone(lab.model(name), lab.made[name], kernels)
    got = ours.logits(conversations())
    assert (got - logits).abs().max() < 1e-10 * logits.abs().max()
    (got * probe).sum().backward()
    assert set(ours.params) == set(grads)
    error = worst({k: p.grad for k, p in ours.params.items()}, grads)
    assert error < 1e-8, error


@pytest.mark.parametrize("name", ["qwen3", "llama", "qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("kernels", ["torch", "manual"])
def test_what_is_offered_for_recomputation_is_reproduced(lab, name, kernels):
    """rt.recomputable(ys, fn, srcs, weights, extra) promises that fn gives ys again, bit for bit."""
    ours = Standalone(lab.model(name), lab.made[name], kernels)
    ours.logits(conversations())
    layers, q35 = MODELS[name]["num_hidden_layers"], name.startswith("qwen3_5")
    assert len(ours.offers) >= (4 if q35 else 5) * layers
    for ys, fn, srcs, weights, extra in ours.offers:
        with torch.no_grad():
            again = fn(*srcs, *weights, *extra)
        for a, b in zip(*((t,) if torch.is_tensor(t) else t for t in (ys, again))):
            assert torch.equal(a, b), fn


@pytest.mark.parametrize("name, tolerance", [("qwen3", 0.1), ("qwen3_5", 0.1), ("qwen3_5_moe", 0.3)])
def test_bf16(lab, want, name, tolerance):
    """The dtypes of a run on GPUs: bf16 activations and weights, sums in fp32. The hand-written backward passes and autograd agree with
    float64 to bf16's precision (of a mixture less closely: rounding sends some tokens to other experts)."""
    class Half(Standalone):
        DTYPE, WIDE = torch.bfloat16, torch.float32

    probe, logits, grads = want(name)
    for kernels in ("torch", "manual"):
        ours = Half(lab.model(name), {k: w.to(torch.bfloat16) for k, w in lab.made[name].items()}, kernels)
        got = ours.logits(conversations())
        assert got.dtype == torch.bfloat16
        assert (got.double() - logits).norm() < 0.05 * logits.norm()
        (got.double() * probe).sum().backward()
        a, b = (torch.cat([g[k].double().reshape(-1) for k in sorted(grads)]) for g in ({k: p.grad for k, p in ours.params.items()}, grads))
        assert (a - b).norm() < tolerance * b.norm(), (kernels, ((a - b).norm() / b.norm()).item())


def test_a_wrong_formula_is_noticed(lab, want, monkeypatch):
    """The comparison above has to see an error of the kind it is for: a gradient that ignores the conversation's start."""
    from mantle.kernels import operators

    right = operators.qkv_backward
    monkeypatch.setattr(operators, "qkv_backward", lambda x, w, start, dqkv, heads: right(x, w, torch.zeros_like(start), dqkv, heads))
    probe, _, grads = want("qwen3_5")
    ours = Standalone(lab.model("qwen3_5"), lab.made["qwen3_5"], "manual")
    (ours.logits(conversations()) * probe).sum().backward()
    assert worst({k: p.grad for k, p in ours.params.items()}, grads) > 1e-4


def test_costs(lab):
    """flops_per_token counts the parameters of the matrix products."""
    for name, c in MODELS.items():
        f = Standalone(lab.model(name), lab.made[name]).family
        products = {k: w.numel() for k, w in lab.made[name].items() if w.dim() >= 2 and "conv1d" not in k and not k.endswith("embed_tokens.weight")}
        if c["tie_word_embeddings"]:
            products["head"] = lab.made[name]["model.embed_tokens.weight"].numel()
        expected = sum(n * c["num_experts_per_tok"] / c["num_experts"] if ".experts." in k else n for k, n in products.items())
        flops, matmul = f.flops_per_token(0)
        assert matmul == expected and flops == 6 * matmul, name
        assert f.flops_per_token(100)[0] > flops
        assert f.backward_flops_below(0, 100) == 0 < f.backward_flops_below(1, 100) < flops


def test_reference_is_transformers(lab):
    """The float64 source gives what the installed model gives, up to fp32."""
    from transformers import AutoModelForCausalLM

    path = lab.model("qwen3_5")
    theirs = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float64, attn_implementation="sdpa")
    mine = hf_model(path)
    mine.load_state_dict(lab.made["qwen3_5"], strict=False)
    ids = conversations()[0][None]
    with torch.no_grad():
        a, b = theirs(input_ids=ids).logits, mine(input_ids=ids).logits
    assert 0 < (a - b).abs().max() < 1e-4
