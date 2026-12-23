# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The Gated DeltaNet of Qwen3-Next and Qwen3.5: a linear attention whose state is written by the delta rule.

Per value head the state is a matrix S (key_dim, value_dim). A token first lets it decay, then corrects what S says about its key
towards its value, then reads with its query:

    S <- exp(g_t) S;    d_t = beta_t (v_t - S^T k_t);    S <- S + k_t d_t^T;    o_t = S^T q_t / sqrt(key_dim)

q, k, v come from one projection through a causal depthwise convolution over the conversation's last few tokens and SiLU, q and k
normalised to length one per head; the decay and beta per value head from two small projections. The output goes through an
RMSNorm per head times silu(z), z a projection of its own, and the output projection. Value head i reads key head
i // (value_heads / key_heads).

The rule is computed in chunks of 64 tokens: within a chunk all corrections d are the solution of one triangular system, so the
recurrence only steps from chunk to chunk. On GPUs by flash-linear-attention's kernels (kernels/delta_net.py), whose steps the
convolution and the normalisation in front are fused with; delta_rule_ref is the same in PyTorch operators.
"""
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mantle.models.backend import on
from mantle.models.layers import Linear, RMSNorm, wide

CHUNK = 64
UNIT_EPS = 1e-6  # of the normalisation of q and k


class Heads(NamedTuple):
    key_heads: int
    key_dim: int  # of a head's q and k
    value_heads: int
    value_dim: int  # of a head's v
    conv: int  # tokens the convolution sees

    @property
    def split(self):
        """Widths of q, k and v in their projection."""
        return self.key_heads * self.key_dim, self.key_heads * self.key_dim, self.value_heads * self.value_dim


# ----------------------------------------------------------------------------------------------- the reference
def qkv_ref(x, w, start, heads):
    """x (tokens, channels) the projection, w (channels, conv), start (tokens,): q, k (tokens, key heads, key_dim) of length one, v
    (tokens, value heads, value_dim)."""
    t, z = torch.arange(x.shape[0], device=x.device), 0
    for tap in range(heads.conv):
        src = t - (heads.conv - 1) + tap
        z = z + torch.where((src >= start)[:, None], x[src.clamp_min(0)], 0) * w[:, tap]
    q, k, v = F.silu(z).split(heads.split, dim=-1)
    q, k = (wide(u.reshape(-1, heads.key_heads, heads.key_dim)) for u in (q, k))
    q, k = (u * torch.rsqrt((u * u).sum(-1, keepdim=True) + UNIT_EPS) for u in (q, k))
    return q, k, v.reshape(-1, heads.value_heads, heads.value_dim)


def delta_rule_ref(q, k, v, g, beta, lens):
    """q, k (tokens, key heads, key_dim), v (tokens, value heads, value_dim), g, beta (tokens, value heads), lens: the
    conversations. Returns o like v."""
    ratio, dtype = v.shape[1] // k.shape[1], v.dtype
    q, k = (wide(t).repeat_interleave(ratio, dim=1) for t in (q, k))
    q, k, v, g, beta = (wide(t).transpose(0, 1) for t in (q, k, v, g, beta))  # (value heads, tokens, ...)
    outs, begin = [], 0
    for n in lens:
        s = v.new_zeros(v.shape[0], k.shape[2], v.shape[2])  # the state
        for a in range(begin, begin + n, CHUNK):
            c = slice(a, min(a + CHUNK, begin + n))
            Q, K, V, G, B = q[:, c], k[:, c], v[:, c], g[:, c].cumsum(1), beta[:, c, None]
            A = G.exp()[..., None]  # how much of the chunk's initial state is left at each token
            # and of token j's correction at token t. (tril first, too: above the diagonal the exponential can overflow, and
            # infinity times zero is what the backward pass would make of that)
            left = (G[:, :, None] - G[:, None, :]).tril().exp().tril()
            # d_t + beta_t sum over j < t of left_tj (k_t . k_j) d_j = beta_t (v_t - A_t s^T k_t)
            system = torch.eye(G.shape[1], dtype=s.dtype, device=s.device) + B * (left * (K @ K.mT)).tril(-1)
            d = torch.linalg.solve_triangular(system, B * (V - A * (K @ s)), upper=False, unitriangular=True)
            outs.append(A * (Q @ s) + (left * (Q @ K.mT)) @ d)
            s = A[:, -1:] * s + (left[:, -1, :, None] * K).mT @ d
        begin += n
    return (torch.cat(outs, 1).transpose(0, 1) * k.shape[2] ** -0.5).to(dtype)


def gated_norm_ref(x, gate, w, eps):
    """x, gate (rows, value_dim): w * RMSNorm(x) * silu(gate)."""
    h = wide(x)
    h = w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return (h * F.silu(wide(gate))).to(x.dtype)


# ----------------------------------------------------------------------------------------------- the Functions
class _Core(torch.autograd.Function):
    """(projection x, convolution w, g, beta) -> o. One Function, so that the rule's gradients of q and k reach the kernel behind them
    per value head, where they are added up on the way."""

    @staticmethod
    def forward(ctx, x, w, g, beta, row, heads):
        q, k, v = on.delta.qkv_forward(x, w, row.start, heads)
        if on.rt.RECOMPUTE >= 2:
            on.rt.recomputable((q, k, v), on.delta.qkv_forward, (x,), (w,), (row.start, heads))
        o, *kept = on.delta.rule_forward(q, k, v, g, beta, row, heads)
        ctx.save_for_backward(x, w, q, k, v, beta, *kept)
        ctx.row, ctx.heads = row, heads
        return o

    @staticmethod
    def backward(ctx, grad):
        x, w, q, k, v, beta, *kept = ctx.saved_tensors
        dqkv, dg, dbeta = on.delta.rule_backward(grad, q, k, v, beta, kept, ctx.row, ctx.heads)
        dx, dw = on.delta.qkv_backward(x, w, ctx.row.start, dqkv, ctx.heads)
        return dx, dw.to(w.dtype), dg, dbeta, None, None


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, w, eps):
        ctx.save_for_backward(x, gate, w)
        ctx.eps = eps
        return on.delta.gated_norm_forward(x, gate, w, eps)

    @staticmethod
    def backward(ctx, grad):
        x, gate, w = ctx.saved_tensors
        dx, dgate, dw = on.delta.gated_norm_backward(grad, x, gate, w, ctx.eps)
        return dx, dgate, dw.to(w.dtype), None


def core(x, w, g, beta, row, heads):
    if on.delta is None:
        return delta_rule_ref(*qkv_ref(x, w, row.start, heads), g, beta, row.lens)
    return _Core.apply(x, w, g, beta, row, heads)


def _gated_norm_of(x, gate, w, eps):
    return (gated_norm_ref if on.delta is None else on.delta.gated_norm_forward)(x, gate, w, eps)


def gated_norm(x, gate, w, eps):
    y = gated_norm_ref(x, gate, w, eps) if on.delta is None else _GatedNorm.apply(x, gate, w, eps)
    on.rt.recomputable(y, _gated_norm_of, (x, gate), (w,), (eps,))
    return y


# ----------------------------------------------------------------------------------------------- the module
class _Conv(nn.Module):
    def __init__(self, channels, width, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, width, dtype=dtype))


class DeltaNet(nn.Module):
    def __init__(self, s, dtype):
        super().__init__()
        d = self.heads = s.delta
        value, linear = d.value_heads * d.value_dim, lambda a, b: Linear(a, b, bias=False, dtype=dtype)
        self.conv1d = _Conv(sum(d.split), d.conv, dtype)
        self.dt_bias, self.A_log = (nn.Parameter(torch.empty(d.value_heads, dtype=dtype)) for _ in range(2))
        self.norm = RMSNorm(d.value_dim, s, dtype)
        self.out_proj = linear(value, s.hidden)
        self.in_proj_qkv, self.in_proj_z = linear(s.hidden, sum(d.split)), linear(s.hidden, value)
        self.in_proj_b, self.in_proj_a = linear(s.hidden, d.value_heads), linear(s.hidden, d.value_heads)

    def forward(self, y, row):
        tokens, dim = y.shape[-2], self.heads.value_dim
        # (views, not [0]: the backward pass of an index fills a tensor with zeros and copies into it)
        x, z, b, a = (p(y).view(-1, n) for p, n in ((self.in_proj_qkv, sum(self.heads.split)), (self.in_proj_z, dim),
                                                    (self.in_proj_b, self.heads.value_heads), (self.in_proj_a, self.heads.value_heads)))
        beta = b.sigmoid()
        g = -wide(self.A_log).exp() * F.softplus(wide(a) + self.dt_bias)
        o = core(x, self.conv1d.weight.squeeze(1), g, beta, row, self.heads)
        o = gated_norm(o.reshape(-1, dim), z, self.norm.weight, self.norm.eps)
        return self.out_proj(o.view(1, tokens, -1))
