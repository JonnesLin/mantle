# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The parts of a decoder layer, for a packed row: several conversations in one row of tokens (decoder.Row).

    x, y = norm_keep(x)                      input_layernorm; x passes through, so that its two gradients meet there
    m = mixer(y)                             attention (here) or a Gated DeltaNet (delta_net.py)
    h, y = add_norm(x, m)                    post_attention_layernorm of the sum
    out = h + mlp(y)                         SwiGLU (here) or a mixture of experts (moe.py)

The parameters have transformers' names, so a checkpoint's keys map one to one. Between two matrix products there is one
elementwise piece, and each is a Function with one kernel forward and one backward (backend.py: or the reference
operators). A piece whose output one kernel can compute again from tensors that are kept anyway says so to the engine
(rt.recomputable): the backward pass then recomputes it instead of the graph keeping it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mantle.models.backend import on


def half(x):
    return x.dtype in (torch.bfloat16, torch.float16)


def wide(x):
    """x in the dtype that sums are carried in."""
    return x.to(torch.float32) if half(x) else x


# ----------------------------------------------------------------------------------------------- the reference
# transformers' operators in transformers' order, so its roundings
def norm_ref(x, w, eps, centred):
    h = wide(x)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + wide(w))).to(x.dtype) if centred else w * h.to(x.dtype)


def rotary_ref(x, cos, sin, w, eps, centred):
    """x (tokens, heads, head_dim) -> [its RMSNorm with weight w, then] its first rotary_dim values rotated; cos, sin (tokens,
    rotary_dim)."""
    if w is not None:
        x = norm_ref(x, w, eps, centred)
    r = cos.shape[-1]
    a, b = x[..., : r // 2], x[..., r // 2: r]
    y = x[..., :r] * cos[:, None, :] + torch.cat((-b, a), dim=-1) * sin[:, None, :]
    return y if r == x.shape[-1] else torch.cat((y, x[..., r:]), dim=-1)


def silu_mul_ref(gate, up, centred):
    return F.silu(gate) * up


def attention_ref(q, k, v, mask):
    """q (tokens, heads, head_dim), k, v (tokens, kv heads, head_dim); mask (tokens, tokens): who sees whom."""
    n = q.shape[1] // k.shape[1]
    q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
    if n > 1:
        k, v = k.repeat_interleave(n, dim=1), v.repeat_interleave(n, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(0, 1)


# ----------------------------------------------------------------------------------------------- the Functions
class _Norm(torch.autograd.Function):
    """(x, m or None, w) -> (h = x + m, RMSNorm(h)). h goes on along the residual stream, so it has two gradients: they are added
    inside the norm's backward kernel, one pass and one rounding."""

    @staticmethod
    def forward(ctx, x, m, w, eps, centred):
        h, y = on.layer.norm_forward(x, m, w, eps, centred)
        ctx.save_for_backward(h, w)
        ctx.args = eps, centred, m is not None
        ctx.set_materialize_grads(False)
        return h if m is not None else x.view_as(x), y

    @staticmethod
    def backward(ctx, grad_h, grad_y):
        h, w = ctx.saved_tensors
        eps, centred, added = ctx.args
        if grad_y is None:
            return grad_h, grad_h if added else None, None, None, None
        grad, grad_w = on.layer.norm_backward(h, w, grad_y, grad_h, eps, centred)
        return grad, grad if added else None, grad_w.to(w.dtype), None, None


class _Rotary(torch.autograd.Function):
    """(x, w or None) -> rotary_ref by a kernel. shared (a gated attention): x holds 2 head_dim values per head, only the first half
    is meant, and the gradient of x is one tensor that _Gate's backward has begun."""

    @staticmethod
    def forward(ctx, x, w, cos, sin, eps, centred, shared):
        ctx.save_for_backward(x, cos, sin, *(() if w is None else (w,)))
        ctx.args = eps, centred, shared
        return _rotary_of(x, cos, sin, *(() if w is None else (w,)), eps, centred, shared is not None)

    @staticmethod
    def backward(ctx, grad):
        x, cos, sin, *w = ctx.saved_tensors
        (eps, centred, shared), w = ctx.args, w[0] if w else None
        if shared is None:
            whole = torch.empty_like(x)
            dst, src = whole, x
        else:
            whole = shared.pop() if shared else torch.zeros_like(x)  # (the gate had no gradient)
            dst, src = (t[..., : x.shape[-1] // 2] for t in (whole, x))
        grad_w = on.layer.rotary_backward(grad, src, cos, sin, w, eps, centred, dst)
        return whole, None if w is None else grad_w.to(w.dtype), None, None, None, None, None


class _Gate(torch.autograd.Function):
    """(o, qg) -> o * sigmoid(gate), the gate the second half of qg's values per head. Its backward runs before _Rotary's and hands it
    the gradient of qg with that half filled (shared, a list): autograd would add two tensors that are half zero."""

    @staticmethod
    def forward(ctx, o, qg, shared):
        ctx.save_for_backward(o, qg)
        ctx.shared = shared
        return on.layer.gate_forward(o, qg[..., o.shape[-1]:])

    @staticmethod
    def backward(ctx, grad):
        o, qg = ctx.saved_tensors
        whole, d = torch.empty_like(qg), o.shape[-1]
        grad_o = on.layer.gate_backward(grad, o, qg[..., d:], whole[..., d:])
        ctx.shared.append(whole)
        return grad_o, None, None


class _SiluMul(torch.autograd.Function):
    """(gate, up) -> silu(gate) * up."""

    @staticmethod
    def forward(ctx, gate, up, centred):
        ctx.save_for_backward(gate, up)
        return on.layer.silu_mul(gate, up, centred)

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        return *on.layer.silu_mul_backward(grad.to(gate.dtype), gate, up), None


# ----------------------------------------------------------------------------------------------- the pieces
def _norm_of(x, w, eps, centred):
    return norm_ref(x, w, eps, centred) if on.layer is None else on.layer.norm_forward(x, None, w, eps, centred)[1]


def _rotary_of(x, cos, sin, *rest):  # rest: [w,] eps, centred, whether only the first half of x's values is meant
    *w, eps, centred, first = rest
    fn = rotary_ref if on.layer is None else on.layer.rotary_forward
    return fn(x[..., : x.shape[-1] // 2] if first else x, cos, sin, w[0] if w else None, eps, centred)


def _gate_of(o, qg):
    return on.layer.gate_forward(o, qg[..., o.shape[-1]:])


def _silu_mul_of(gate, up, centred):
    return (silu_mul_ref if on.layer is None else on.layer.silu_mul)(gate, up, centred)


def norm_keep(x, norm):
    """(x, norm(x))."""
    w, args = norm.weight, (norm.eps, norm.centred)
    x, y = (x, norm_ref(x, w, *args)) if on.layer is None else _Norm.apply(x, None, w, *args)
    on.rt.recomputable(y, _norm_of, (x,), (w,), args)
    return x, y


def add_norm(x, m, norm):
    """(x + m, norm(x + m))."""
    w, args = norm.weight, (norm.eps, norm.centred)
    if on.layer is None:
        h = x + m
        y = norm_ref(h, w, *args)
    else:
        h, y = _Norm.apply(x, m, w, *args)
    on.rt.recomputable(y, _norm_of, (h,), (w,), args)
    return h, y


def final_norm(x, norm):
    args = norm.weight, norm.eps, norm.centred
    return norm_ref(x, *args) if on.layer is None else _Norm.apply(x, None, *args)[1]


def rotary(x, row, norm, eps, centred, shared=None):
    w = None if norm is None else norm.weight
    if on.layer is None:
        y = rotary_ref(x, row.cos, row.sin, w, eps, centred)
    else:
        y = _Rotary.apply(x, w, row.cos, row.sin, eps, centred, shared)
    if on.rt.RECOMPUTE >= 2:
        on.rt.recomputable(y, _rotary_of, (x, row.cos, row.sin), () if w is None else (w,), (eps, centred, shared is not None))
    return y


def silu_mul(gate, up, centred):
    p = silu_mul_ref(gate, up, centred) if on.layer is None else _SiluMul.apply(gate, up, centred)
    on.rt.recomputable(p, _silu_mul_of, (gate, up), (), (centred,))
    return p


# ----------------------------------------------------------------------------------------------- the modules
class Linear(nn.Linear):
    """A matrix product whose weight gradient the engine writes where the reduction reads it."""

    def forward(self, x):
        return on.rt.linear(x, self.weight, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, n, s, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, dtype=dtype))
        self.eps, self.centred = s.eps, s.centred


class Attention(nn.Module):
    """Grouped-query attention, causal within each conversation."""

    def __init__(self, s, dtype):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim, self.gated, self.eps, self.centred = s.heads, s.kv_heads, s.head_dim, s.gated, s.eps, s.centred
        linear = lambda a, b, bias: Linear(a, b, bias=bias, dtype=dtype)
        self.q_proj = linear(s.hidden, s.heads * s.head_dim * (2 if s.gated else 1), s.qkv_bias)
        self.k_proj = linear(s.hidden, s.kv_heads * s.head_dim, s.qkv_bias)
        self.v_proj = linear(s.hidden, s.kv_heads * s.head_dim, s.qkv_bias)
        self.o_proj = linear(s.heads * s.head_dim, s.hidden, s.o_bias)
        self.q_norm, self.k_norm = (RMSNorm(s.head_dim, s, dtype) if s.qk_norm else None for _ in range(2))

    def forward(self, y, row):
        tokens, args = y.shape[-2], (self.eps, self.centred)
        q = self.q_proj(y).view(tokens, self.heads, -1)
        k = self.k_proj(y).view(tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(y).view(tokens, self.kv_heads, self.head_dim)
        qg, gate, shared = q, None, None
        if self.gated and on.layer is None:
            q, gate = q.chunk(2, dim=-1)
        elif self.gated:
            shared = []
        q, k = rotary(q, row, self.q_norm, *args, shared), rotary(k, row, self.k_norm, *args)
        if on.flash is not None:
            o = on.flash(q, k, v, row.cu, row.cu, row.longest, row.longest, causal=True)
        else:
            o = attention_ref(q, k, v, row.mask)
        if gate is not None:
            o = o * torch.sigmoid(gate)
        elif self.gated:
            o = o.contiguous()
            y = _Gate.apply(o, qg, shared)
            if on.rt.RECOMPUTE >= 2:
                on.rt.recomputable(y, _gate_of, (o, qg))
            o = y
        return self.o_proj(o.reshape(1, tokens, self.heads * self.head_dim))


class MLP(nn.Module):
    """down(silu(gate(x)) * up(x))."""

    def __init__(self, s, inter, dtype):
        super().__init__()
        self.gate_proj = Linear(s.hidden, inter, bias=s.mlp_bias, dtype=dtype)
        self.up_proj = Linear(s.hidden, inter, bias=s.mlp_bias, dtype=dtype)
        self.down_proj = Linear(inter, s.hidden, bias=s.mlp_bias, dtype=dtype)
        self.centred = s.centred

    def forward(self, x):
        if on.lora is not None:
            from mantle import lora

            y = lora.fused_mlp(self, x, on.lora, half(x) and not self.centred)
            if y is not None:
                return y
        return self.down_proj(silu_mul(self.gate_proj(x), self.up_proj(x), self.centred))
