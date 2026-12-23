# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The sparse mixture of experts (Qwen3-MoE, Qwen3.5-MoE): a router picks k of E experts for every token, each a small SwiGLU
MLP; Qwen3.5 adds a shared expert behind a sigmoid gate.

The (token, expert) pairs are sorted by expert once per call (plan), and every product of all experts is one call:

    gu   = x[tok] W_gu[e]^T            (pairs, 2 inter)
    hw   = weight * silu(gate) * up    (pairs, inter)      the routing weight goes in before the down projection, which is
    y    = hw W_d[e]^T                 (pairs, hidden)     linear, so that the sum over a token's experts is a plain sum
    out  = sum of a token's k rows     (tokens, hidden)

The backward pass keeps x, the routing weights and gu (the only activation that the experts add) and rebuilds the rest. The
gradient of a pair's routing weight is <g[tok], W_d[e] h> = <g[tok] W_d[e], h>, whose first factor the pass needs anyway. The
two weight gradients, a matrix per expert, are written where the reduction reads them (rt.direct_dst); an expert without
tokens gets zeros. Products and sums are carried in fp32 and rounded once per stored tensor, which is not the chain of roundings
that transformers' loop over the experts makes in bf16.

Under expert parallelism (engine/experts.py) the experts are not this layer's parameters: the tokens go to the GPUs that own
them. The three Functions _Fan, _Serve and _Result put the messages into the right places of the backward pass.
"""
import torch
import torch.nn as nn

from mantle.models.backend import on
from mantle.models.layers import MLP, Linear


class _Experts(torch.autograd.Function):
    """(x (tokens, hidden), routing weights w (tokens, k), expert indices (tokens, k), W_gu (E, 2 inter, hidden), W_d (E, hidden,
    inter)) -> (tokens, hidden)."""

    @staticmethod
    def forward(ctx, x, w, idx, w_gu, w_d):
        K = on.experts
        _count(idx, w_gu.shape[0])
        order, tok, inv, sections = K.plan(idx, w_gu.shape[0])
        wrow = w.reshape(-1)[order].to(x.dtype)
        gu = K.grouped_rows(K.pick(x, tok), w_gu, sections, False)
        y = K.grouped_rows(K.act_forward(gu, wrow), w_d, sections, False)
        ctx.save_for_backward(x, gu, w_gu, w_d)
        ctx.plan = tok, inv, sections, wrow
        ctx.set_materialize_grads(False)
        return K.gather_sum(y, inv)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * 5
        K, need = on.experts, ctx.needs_input_grad
        x, gu, w_gu, w_d = ctx.saved_tensors
        tok, inv, sections, wrow = ctx.plan
        gs = K.pick(g.contiguous(), tok)  # the output gradient's rows in the sorted order: two products read them
        q = K.grouped_rows(gs, w_d, sections, True)  # g[tok] W_d[e], the gradient of h before the routing weight
        dgu, hw, dw = K.act_backward(gu, q, wrow)

        def weight_grad(w, a, b):
            dst = on.rt.direct_dst(w)
            res = K.grouped_weight(a, b, sections, dst)
            return res if dst is None else None

        d_d = weight_grad(w_d, gs, hw) if need[4] else None
        del gs
        d_gu = weight_grad(w_gu, dgu, K.pick(x, tok)) if need[3] else None
        dx = K.gather_sum(K.grouped_rows(dgu, w_gu, sections, True), inv) if need[0] else None
        return dx, K.take(dw, inv).to(wrow.dtype) if need[1] else None, None, d_gu, d_d


_calls = {"n": 0}


def _count(idx, n_experts):
    """engine.expert_stats."""
    if _calls["n"] < on.rt.knob("expert_stats") and on.rt.rank == 0:
        c = torch.bincount(idx.reshape(-1), minlength=n_experts).float()
        top = c.sort(descending=True).values[: max(1, n_experts // 10)]
        print(f"experts, call {_calls['n']}: {idx.shape[0]} tokens x {idx.shape[1]}; rows per expert: mean {c.mean():.0f}, max {c.max():.0f}, min "
              f"{c.min():.0f}, {int((c == 0).sum())} without; the busiest tenth takes {top.sum() / c.sum() * 100:.0f}%", flush=True)
    _calls["n"] += 1


# ----------------------------------------------------------------------------------------------- expert parallelism
class _Fan(torch.autograd.Function):
    """x for its readers: the router, the shared expert's gate, the shared expert, and an empty tensor that stands for x at the
    experts (_Serve). In the backward pass their gradients, the experts' as one partial sum per owner, are added up in one
    pass over the memory instead of one per reader."""

    @staticmethod
    def forward(ctx, x, site):
        ctx.site = site
        ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x), x.view_as(x), x.new_empty(0)

    @staticmethod
    def backward(ctx, *grads):
        parts, ctx.site.parts = ctx.site.parts or [], None
        parts = parts + [g.contiguous() for g in grads[:3] if g is not None]
        return on.experts.add_up(parts) if parts else None, None


class _Serve(torch.autograd.Function):
    """The experts' part of the block, together with _Result: two nodes, because autograd runs the node that was created last first
    and the shared expert's nodes are created between them. The backward pass sends the output's gradient to the group
    (_Result), runs the shared expert's backward while it travels, and then needs what the others have sent (this node). The
    nodes are tied by an empty tensor, as this one is to _Fan, which finds the partial sums of x's gradient at the site.
    anchor: a scalar that requires a gradient, so that the backward pass, which also serves the other ranks, runs whatever
    x and the routing weights depend on."""

    @staticmethod
    def forward(ctx, tie, w, anchor, site):
        ctx.site, ctx.dtype = site, w.dtype
        return tie.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        parts, dw = on.rt.experts.serve_backward(ctx.site, on.experts)
        ctx.site.parts = parts if ctx.needs_input_grad[0] else None
        return (parts[0].new_empty(0) if ctx.needs_input_grad[0] else None, dw.to(ctx.dtype) if ctx.needs_input_grad[1] else None, None, None)


class _Result(torch.autograd.Function):
    """The block's output, residual + sigmoid(s) v + the experts' sum (s, v: the shared expert's gate and output); in the backward pass
    its gradient goes to the group."""

    @staticmethod
    def forward(ctx, tie, x, s, v, residual, site, seq, keep):
        ys = [y.view(x.shape) for y in on.rt.experts.result(site, seq, x.shape[0])]
        out = on.experts.finish(ys, residual, s, v)
        if keep:
            ctx.save_for_backward(x, *(() if v is None else (s, v)))
            ctx.site = site
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, g):
        x, *shared = ctx.saved_tensors
        if g is None:  # nothing depends on the output: the group's requests are still answered
            g = torch.zeros_like(x)
        dv, ds = on.rt.experts.begin_backward(ctx.site, x, g.contiguous(), on.experts, *shared)
        need = ctx.needs_input_grad
        return x.new_empty(0), None, ds if need[2] else None, dv if need[3] else None, g if need[4] else None, None, None, None


# ----------------------------------------------------------------------------------------------- the router
class _Route(torch.autograd.Function):
    """Logits (tokens, experts) -> weights (tokens, k), expert indices (tokens, k)."""

    @staticmethod
    def forward(ctx, logits, k):
        ctx.w, ctx.idx = w, idx = on.experts.route(logits, k)
        ctx.n = logits.shape[1]
        ctx.mark_non_differentiable(idx)
        ctx.set_materialize_grads(False)
        return w, idx  # (fp32: the users round it with what they do anyway)

    @staticmethod
    def backward(ctx, dw, _):
        w, idx = ctx.w, ctx.idx
        ctx.w = ctx.idx = None  # the node itself lives until the micro-batch's graph is dropped
        return None if dw is None else on.experts.route_backward(w, idx, dw, ctx.n), None


def route(logits, k, norm):
    """Softmax over all experts, in fp32; its k largest, scaled to sum 1 (norm)."""
    if norm and on.layer is not None:
        return _Route.apply(logits, k)
    top, idx = torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float if logits.dtype != torch.float64 else None), k, dim=-1)
    if norm:
        top = top / top.sum(dim=-1, keepdim=True)
    return top.to(logits.dtype), idx


# ----------------------------------------------------------------------------------------------- the modules
class _Router(nn.Module):
    def __init__(self, s, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(s.experts, s.hidden, dtype=dtype))
        self.top_k, self.norm = s.top_k, s.norm_topk


class _Weights(nn.Module):
    def __init__(self, s, dtype):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(s.experts, 2 * s.expert_inter, s.hidden, dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty(s.experts, s.hidden, s.expert_inter, dtype=dtype))
        self.site = None  # expert parallelism: where the experts are (engine/experts.py)


class MoE(nn.Module):
    def __init__(self, s, dtype):
        super().__init__()
        self.gate, self.experts = _Router(s, dtype), _Weights(s, dtype)
        self.shared_expert = self.shared_expert_gate = None
        if s.shared_inter:
            self.shared_expert, self.shared_expert_gate = MLP(s, s.shared_inter, dtype), Linear(s.hidden, 1, bias=False, dtype=dtype)

    def forward(self, x, residual):
        """residual + the mixture's output for x, both (1, tokens, hidden)."""
        x2, res2, site = x.view(-1, x.shape[-1]), residual.view(-1, x.shape[-1]), self.experts.site
        if site is not None:
            return self._parallel(x2, res2, site).view(x.shape)
        w, idx = route(on.rt.linear(x2, self.gate.weight), self.gate.top_k, self.gate.norm)
        out = _Experts.apply(x2, w, idx, self.experts.gate_up_proj, self.experts.down_proj)
        if self.shared_expert is not None:
            out = out + torch.sigmoid(self.shared_expert_gate(x2)) * self.shared_expert(x2)
        return (res2 + out).view(x.shape)

    def _parallel(self, x, residual, site):
        """x is on its way to the experts' GPUs while the router runs, and the shared expert runs while the rows travel."""
        ep, K, keep, s, v = on.rt.experts, on.experts, torch.is_grad_enabled(), None, None
        x_router, x_gate, x_shared, tie = _Fan.apply(x, site)
        with torch.no_grad():
            ticket = ep.begin(site, x, keep)
        w, idx = route(on.rt.linear(x_router, self.gate.weight), self.gate.top_k, self.gate.norm)
        with torch.no_grad():
            ep.send_routing(site, ticket, w, idx, K)
        tie = _Serve.apply(tie, w, on.rt.ANCHOR, site)
        if self.shared_expert is not None:
            s = self.shared_expert_gate(x_gate)
            v = self.shared_expert(x_shared)
        with torch.no_grad():
            seq = ep.serve(site, ticket, x, keep, K)
        return _Result.apply(tie, x, s, v, residual, site, seq, keep)
