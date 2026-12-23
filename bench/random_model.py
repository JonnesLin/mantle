# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""A checkpoint directory with random weights, for measuring speed without a real model: of the shape of one, or of its config.json with
another number of layers. The routers of a mixture of experts are spread out, so that the experts' loads are as uneven as a trained
router makes them.

    python bench/random_model.py <out dir> --like <a name in SHAPES>|<config.json> [--layers n]
        [--tokenizer <model dir>]        copy its tokenizer files
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mantle.models import FAMILIES  # noqa: E402

Q35 = {"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"], "vocab_size": 248320, "hidden_act": "silu", "rms_norm_eps": 1e-6, "head_dim": 256,
       "attention_bias": False, "attn_output_gate": True, "full_attention_interval": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
       "tie_word_embeddings": False, "max_position_embeddings": 262144, "bos_token_id": 248044, "eos_token_id": 248044, "dtype": "bfloat16", "mamba_ssm_dtype": "float32",
       "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}}
Q3 = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "vocab_size": 151936, "head_dim": 128, "hidden_act": "silu", "rms_norm_eps": 1e-6,
      "attention_bias": False, "tie_word_embeddings": False, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "max_position_embeddings": 40960,
      "dtype": "bfloat16"}
SHAPES = {
    "qwen3.5-9b": dict(Q35, hidden_size=4096, intermediate_size=12288, num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4, linear_num_key_heads=16,
                       linear_num_value_heads=32),
    "qwen3.5-27b": dict(Q35, hidden_size=5120, intermediate_size=17408, num_hidden_layers=64, num_attention_heads=24, num_key_value_heads=4, linear_num_key_heads=16,
                        linear_num_value_heads=48),
    "qwen3.5-35b-a3b": dict(Q35, model_type="qwen3_5_moe_text", architectures=["Qwen3_5MoeForCausalLM"], hidden_size=2048, num_hidden_layers=40, num_attention_heads=16,
                            num_key_value_heads=2, linear_num_key_heads=16, linear_num_value_heads=32, num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
                            shared_expert_intermediate_size=512, router_aux_loss_coef=0.001),
    "qwen3-1.7b": dict(Q3, hidden_size=2048, intermediate_size=6144, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8, tie_word_embeddings=True),
    "qwen3-14b": dict(Q3, hidden_size=5120, intermediate_size=17408, num_hidden_layers=40, num_attention_heads=40, num_key_value_heads=8),
    "qwen3-32b": dict(Q3, hidden_size=5120, intermediate_size=25600, num_hidden_layers=64, num_attention_heads=64, num_key_value_heads=8),
    "qwen3-30b-a3b": dict(Q3, model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], hidden_size=2048, intermediate_size=6144, num_hidden_layers=48,
                          num_attention_heads=32, num_key_value_heads=4, num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768, decoder_sparse_step=1,
                          mlp_only_layers=[], norm_topk_prob=True, router_aux_loss_coef=0.001),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--like", required=True)
    p.add_argument("--layers", type=int, default=0)
    p.add_argument("--tokenizer", default=None)
    a = p.parse_args()
    from safetensors.torch import save_file

    cfg = SHAPES.get(a.like) or json.loads(Path(a.like).read_text())
    cfg = dict(cfg.get("text_config", cfg))
    cfg.pop("layer_types", None)
    if a.layers:
        cfg["num_hidden_layers"] = a.layers
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    class Shapes:  # the modules are only asked for their parameters
        CUDA, DTYPE, dev, CFG, rank = False, torch.bfloat16, torch.device("cpu"), {}, 0
        knob = staticmethod(lambda name: "torch" if name == "kernels" else 0)

    model = FAMILIES[cfg["model_type"]]({"path": str(out)})
    model.build(Shapes)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev).manual_seed(0)

    def value(name, p):
        std, mean = 0.02, 0.0
        if name.endswith("mlp.gate.weight"):
            std = 0.05
        elif "conv1d" in name:
            std = 0.3
        elif name.endswith("A_log"):
            std, mean = 0.5, 1.5
        elif name.endswith("dt_bias") or (p.dim() == 1 and (not model.shape.centred or name.endswith("linear_attn.norm.weight"))):
            mean = 1.0  # a scale; the other norms of Qwen3.5 are stored as offsets from one
        return (torch.randn(tuple(p.shape), generator=gen, device=dev) * std + mean).to(torch.bfloat16).cpu()

    weight_map, total = {}, 0

    def write(file, module, kind, i=None):
        nonlocal total
        tensors = {model.checkpoint_key(kind, i, n): value(n, p) for n, p in module.named_parameters()}
        tensors = {k: t for k, t in tensors.items() if k not in weight_map}  # (a tied output matrix)
        save_file(tensors, str(out / file), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, file))
        total += sum(2 * t.numel() for t in tensors.values())

    write("embedding.safetensors", model.embed, "embed")
    for i, layer in enumerate(model.layers):
        write(f"layer-{i:03d}.safetensors", layer, "layer", i)
    write("head.safetensors", torch.nn.ModuleDict({"norm": model.norm, "lm_head": model.lm_head}), "head")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}))
    for f in Path(a.tokenizer).iterdir() if a.tokenizer else ():
        if f.is_file() and f.suffix not in (".safetensors", ".bin") and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(f, out / f.name)
    print(f"{out}: {a.like}, {len(model.layers)} layers, {total / 2e9:.2f}B parameters, {total / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
