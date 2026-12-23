# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The pre-norm decoder: Llama, Mistral, Qwen2 / 2.5, Qwen3, Qwen3-MoE, Qwen3.5 and its mixture-of-experts models.

They are one architecture with switches. A layer normalises, mixes the tokens (attention, or in three of four layers of
Qwen3.5 a Gated DeltaNet), normalises again and applies a SwiGLU MLP (or a mixture of them). This file reads the switches from
config.json (Shape) and does what the engine asks of a family (models/__init__.py); the layers are in layers.py, delta_net.py
and moe.py, their kernels in mantle/kernels.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from mantle import checkpoint
from mantle.models import backend, delta_net, layers, moe
from mantle.models.layers import RMSNorm

MODEL_TYPES = ("llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")


@dataclass
class Shape:
    hidden: int
    layers: int
    vocab: int
    eps: float
    # Qwen3.5: the norms' weights are stored as offsets from one, and a norm rounds its result once; the others round wherever
    # transformers' operators do
    centred: bool
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int  # how many of a head's values are rotated
    theta: float
    qk_norm: bool
    gated: bool  # Qwen3.5: attention's output times sigmoid(gate), the gate from a q projection of twice the width
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    inter: int  # of the MLP
    # Gated DeltaNet: which layers, and its heads (delta_net.Heads)
    delta_layers: frozenset = frozenset()
    delta: object = None
    # mixture of experts: which layers; experts, experts per token, their MLPs' width, the shared expert's (0: none)
    moe_layers: frozenset = frozenset()
    experts: int = 0
    top_k: int = 0
    expert_inter: int = 0
    shared_inter: int = 0
    norm_topk: bool = True  # whether the k routing weights are scaled to sum 1


def read_shape(c, kind):
    """The Shape that config.json (of the text model) describes; a SystemExit names what is not supported."""
    q35, q3 = kind.startswith("qwen3_5"), kind in ("qwen3", "qwen3_moe")
    rope = c.get("rope_parameters") or {}
    problems = []
    if c.get("hidden_act", "silu") != "silu":
        problems.append(f"hidden_act {c['hidden_act']!r} (only silu)")
    if rope.get("rope_type", "default") != "default" or c.get("rope_scaling"):
        problems.append("a rotary embedding other than the default one")
    if c.get("use_sliding_window"):
        problems.append("sliding-window attention")
    if problems:
        raise SystemExit("mantle: this model has " + "; ".join(problems) + ", which is not supported")
    n, hidden, heads, bias = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], bool(c.get("attention_bias", False))
    head_dim = c.get("head_dim") or (128 if q3 else hidden // heads)
    s = Shape(hidden=hidden, layers=n, vocab=c["vocab_size"], eps=float(c.get("rms_norm_eps", 1e-6)), centred=q35,
              heads=heads, kv_heads=c.get("num_key_value_heads") or heads, head_dim=head_dim,
              rotary_dim=int(head_dim * rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25 if q35 else 1.0))),
              theta=float(rope.get("rope_theta") or c.get("rope_theta") or 10000.0), qk_norm=q3 or q35, gated=q35,
              qkv_bias=kind == "qwen2" or (bias and kind != "mistral"), o_bias=bias and kind not in ("mistral", "qwen2"),
              mlp_bias=kind == "llama" and bool(c.get("mlp_bias", False)), inter=c.get("intermediate_size") or 0)
    if q35:
        every = c.get("full_attention_interval", 4)  # without layer_types: attention in every fourth layer
        types = c.get("layer_types") or ["full_attention" if (i + 1) % every == 0 else "linear_attention" for i in range(n)]
        s.delta_layers = frozenset(i for i, t in enumerate(types) if t == "linear_attention")
        s.delta = delta_net.Heads(c["linear_num_key_heads"], c["linear_key_head_dim"], c["linear_num_value_heads"], c["linear_value_head_dim"],
                                  c.get("linear_conv_kernel_dim", 4))
    if c.get("num_experts"):
        step, only = c.get("decoder_sparse_step", 1), set(c.get("mlp_only_layers") or ())
        s.moe_layers = frozenset(i for i in range(n) if q35 or (i not in only and (i + 1) % step == 0))
        s.experts, s.top_k, s.expert_inter = c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
        s.shared_inter, s.norm_topk = c.get("shared_expert_intermediate_size") or 0, q35 or bool(c.get("norm_topk_prob", False))
    assert s.heads % s.kv_heads == 0 and s.rotary_dim % 2 == 0, s
    return s


class Row:
    """A packed row: conversations end to end, as the layers' kernels want to know them. All on the device but lens."""

    def __init__(self, lens):
        self.lens = lens  # tokens of every conversation
        self.pos = None  # (tokens,): a token's position in its conversation
        self.cos = self.sin = None  # (tokens, rotary_dim): the rotary embedding's factors, in the activations' dtype
        self.cu, self.longest = None, max(lens)  # flash-attn: where the conversations begin, and the end (int32)
        self.mask = None  # without it: (tokens, tokens), who sees whom
        self.start = None  # Gated DeltaNet: (tokens,) int32, the first token of a token's conversation
        self.bounds = self.chunks = None  # its kernels: cu as int64; (conversation, number) of every chunk of 64 tokens


class Layer(torch.nn.Module):
    def __init__(self, s, i, dtype):
        super().__init__()
        self.delta, self.sparse = i in s.delta_layers, i in s.moe_layers
        if self.delta:
            self.linear_attn = delta_net.DeltaNet(s, dtype)
        else:
            self.self_attn = layers.Attention(s, dtype)
        self.mlp = moe.MoE(s, dtype) if self.sparse else layers.MLP(s, s.inter, dtype)
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(s.hidden, s, dtype), RMSNorm(s.hidden, s, dtype)

    def forward(self, x, row):
        """x (1, tokens, hidden)."""
        x, y = layers.norm_keep(x, self.input_layernorm)
        m = (self.linear_attn if self.delta else self.self_attn)(y, row)
        h, y = layers.add_norm(x, m, self.post_attention_layernorm)
        return self.mlp(y, residual=h) if self.sparse else h + self.mlp(y)


class Decoder:
    def __init__(self, model):
        self.path = model["path"]
        top = json.loads((Path(self.path) / "config.json").read_text())
        self.kind, c = top["model_type"], top.get("text_config", top)
        self.shape = read_shape(c, self.kind)
        # A multimodal checkpoint (a vision tower, a language model, an output head): the language model and the head are
        # trained, everything else stays as it is in the checkpoint.
        self.prefix = "model.language_model." if "text_config" in top else "model."
        # One tensor for the input embedding and the output matrix: what the config says; one that does not say is tied when the
        # checkpoint stores no output matrix.
        tied = top.get("tie_word_embeddings", c.get("tie_word_embeddings"))
        self.tied = bool(tied) if tied is not None else "lm_head.weight" not in checkpoint.tensor_files(self.path)
        # Mistral's sliding window is a mask: without effect as long as no conversation is longer
        self.window = c.get("sliding_window") if self.kind == "mistral" else None

    # ------------------------------------------------------------------------------------------- modules
    def build(self, rt):
        s, r = self.shape, self.shape.rotary_dim
        backend.choose(rt, s)
        with torch.device("meta"):
            self.embed = torch.nn.Embedding(s.vocab, s.hidden, dtype=rt.DTYPE)
            self.layers = [Layer(s, i, rt.DTYPE) for i in range(s.layers)]
            self.norm = RMSNorm(s.hidden, s, rt.DTYPE)
            self.lm_head = layers.Linear(s.hidden, s.vocab, bias=False, dtype=rt.DTYPE)
        # in fp32 (float64 in a run of that dtype), whatever the activations' dtype
        wide = torch.promote_types(rt.DTYPE, torch.float32)
        self.inv_freq = (1.0 / (s.theta ** (torch.arange(0, r, 2, dtype=wide) / r))).to(rt.dev)

    def checkpoint_key(self, kind, i, name):
        if kind == "embed":
            return self.prefix + "embed_tokens." + name
        if kind == "head":
            return {"norm.weight": self.prefix + "norm.weight",
                    "lm_head.weight": self.prefix + "embed_tokens.weight" if self.tied else "lm_head.weight"}[name]
        return f"{self.prefix}layers.{i}.{name}"

    # ------------------------------------------------------------------------------------------- forward
    def row(self, rt, lens):
        """Built on the host and uploaded (rt.upload) before the first layer runs: a layer that derives a table on the device and looks
        at it from the host makes the host wait for everything the GPU has queued."""
        if self.window and max(lens) > self.window:
            raise SystemExit(f"mantle: a conversation of {max(lens)} tokens is longer than the model's sliding window ({self.window}); "
                             "set data.max_seq_len")
        row, n = Row(lens), sum(lens)
        cu = torch.tensor([0] + lens).cumsum(0)
        start = torch.repeat_interleave(cu[:-1], cu.diff())
        row.pos = rt.upload(torch.arange(n) - start)
        if backend.on.flash is not None:
            row.cu = rt.upload(cu.to(torch.int32))
        else:
            row.mask = ((start[:, None] == start[None, :]) & torch.ones(n, n, dtype=torch.bool).tril_()).to(rt.dev)
        if self.shape.delta_layers:
            row.start = rt.upload(start.to(torch.int32))
            row.bounds = rt.upload(cu)
            row.chunks = rt.upload(torch.tensor([(i, j) for i, m in enumerate(lens) for j in range(-(-m // delta_net.CHUNK))]))
        return row

    def forward(self, run, units, ids, row, head):
        h = run(units[0], ids)
        angle = row.pos.to(self.inv_freq.dtype)[:, None] * self.inv_freq[None, :]
        angle = torch.cat((angle, angle), dim=-1)
        row.cos, row.sin = angle.cos().to(h.dtype), angle.sin().to(h.dtype)
        for u in units[1:-1]:
            h = run(u, h, row)
        return run(units[-1], h, *head)

    def final_norm(self, norm, h):
        return layers.final_norm(h, norm)

    # ------------------------------------------------------------------------------------------- what it costs
    def _matmul(self, i):
        """Parameters in matrix products that a token goes through in layer i. Of a mixture's experts, its own k."""
        s, h = self.shape, self.shape.hidden
        if i in s.delta_layers:
            d = s.delta
            key, value = d.key_heads * d.key_dim, d.value_heads * d.value_dim
            n = h * (2 * key + value) + 2 * h * value + 2 * h * d.value_heads  # q | k | v; z and the output; a and b
        else:
            n = h * s.head_dim * ((3 if s.gated else 2) * s.heads + 2 * s.kv_heads)
        if i not in s.moe_layers:
            return n + 3 * h * s.inter
        return n + 3 * h * s.expert_inter * s.top_k + h * s.experts + (3 * h * s.shared_inter + h if s.shared_inter else 0)

    def _attention(self, i, mean_len):
        """FLOPs per token of layer i's two products between the tokens (Q K^T and P V), the causal half, forward. The Gated
        DeltaNet's recurrence is small and left out."""
        s = self.shape
        return 0.0 if i in s.delta_layers else 2 * 2 * s.heads * s.head_dim * mean_len / 2

    def flops_per_token(self, mean_len):
        """(FLOPs of a training step per token, parameters in matrix products). A product costs 2 FLOPs per parameter forward and 4
        backward; the embedding is none, the output head is one. Recomputation does not count: this is useful work."""
        n = self.shape.layers
        matmul = sum(self._matmul(i) for i in range(n)) + self.shape.hidden * self.shape.vocab
        return 6 * matmul + 3 * sum(self._attention(i, mean_len) for i in range(n)), matmul

    def backward_flops_below(self, first, mean_len):
        """The backward pass through the first `first` layers with frozen weights."""
        return sum(2 * self._matmul(i) + 2 * self._attention(i, mean_len) for i in range(first))

    def act_bytes_per_token(self, recompute):
        """The tensors that a layer's backward pass reads, counted per token, in bf16: the two inputs of its norms; the projections of
        the MLP (of a mixture those of the token's k experts, those of the shared one and its output); q, k, v and the output of
        attention, with Qwen3.5's gate; a Gated DeltaNet's q, k, v, gate, output and what its recurrence keeps per chunk of 64
        tokens. And once the temporaries of the layer that is being run. Within 4% of the peaks of ten models on H200s."""
        s, total, widest = self.shape, 0, 0
        for i in range(s.layers):
            inter = s.top_k * s.expert_inter if i in s.moe_layers else s.inter
            kept = 2 * s.hidden + 2 * inter + (2 * s.shared_inter + s.hidden if i in s.moe_layers and s.shared_inter else 0)
            again = {1: 2 * s.hidden + (0 if i in s.moe_layers else inter), 2: 0}  # recompute = n: what is computed again from this level on
            if i in s.delta_layers:
                q, _, v = s.delta.split
                kept += 2 * q + 3 * v + 68 * s.delta.value_heads
                again[1] += v
                again[2] += 2 * q + v
            else:
                q, k = s.heads * s.head_dim, s.kv_heads * s.head_dim
                kept += (3 if s.gated else 2) * q + 2 * k
                again[2] += (2 if s.gated else 1) * q + k
            total += kept + sum(n for level, n in again.items() if recompute < level)
            widest = max(widest, inter)
        return 2 * (total + 4 * widest + s.hidden)
