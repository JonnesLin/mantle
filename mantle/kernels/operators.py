# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""What the kernels compute, in PyTorch operators: the same functions with the same formulas, for any dtype and device.

This is how a run on CPU does what has no reference in plain autograd (a mixture's products per expert, expert parallelism), how
the CPU tests check the hand-written backward passes and their wiring into the engine (engine.kernels = manual), and, in
float64, what the GPU checks compare every kernel with (tests/gpu).
"""
import torch
import torch.nn.functional as F


def _wide(x):
    return x.to(torch.float32) if x.dtype in (torch.bfloat16, torch.float16) else x


# ----------------------------------------------------------------------------------------------- kernels/decoder.py
def _rstd(x, eps):
    return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _norm_grads(x, w, grad_y, eps, centred):
    """The gradients of x and (per row) of w of y = x rstd(x) w, w plus one if centred."""
    rstd = _rstd(x, eps)
    normed, gn = x * rstd, grad_y * (1.0 + w if centred else w)
    return rstd * (gn - normed * (gn * normed).mean(-1, keepdim=True)), grad_y * normed


def norm_forward(x, m, w, eps, centred):
    from mantle.models.layers import norm_ref

    h = x if m is None else x + m
    return h, norm_ref(h, w, eps, centred)


def norm_backward(x, w, grad_y, grad_extra, eps, centred):
    grad_x, grad_w = _norm_grads(_wide(x), _wide(w), _wide(grad_y), eps, centred)
    if grad_extra is not None:
        grad_x = grad_x + _wide(grad_extra)
    return grad_x.to(x.dtype), grad_w.reshape(-1, x.shape[-1]).sum(0)


def rotary_forward(x, cos, sin, w, eps, centred):
    from mantle.models.layers import rotary_ref

    return rotary_ref(x, cos, sin, w, eps, centred)


def rotary_backward(grad, x, cos, sin, w, eps, centred, out):
    g, r = _wide(grad), cos.shape[-1]
    gs = g[..., :r] * _wide(sin)[:, None, :]
    dn = g[..., :r] * _wide(cos)[:, None, :] + torch.cat((gs[..., r // 2:], -gs[..., : r // 2]), dim=-1)
    if r < x.shape[-1]:
        dn = torch.cat((dn, g[..., r:]), dim=-1)
    if w is None:
        out.copy_(dn)
        return None
    dx, dw = _norm_grads(_wide(x), _wide(w), dn, eps, centred)
    out.copy_(dx)
    return dw.sum((0, 1))


def gate_forward(o, gate):
    return (o * torch.sigmoid(gate)).reshape(o.shape[0], -1)


def gate_backward(grad, o, gate, out):
    g, s = _wide(grad).view(o.shape), torch.sigmoid(_wide(gate))
    out.copy_(g * _wide(o) * s * (1 - s))
    return (g * s).to(o.dtype)


def silu_mul(gate, up, centred):
    return F.silu(gate) * up


def silu_mul_backward(grad, gate, up):
    g, x = _wide(grad), _wide(gate)
    s = torch.sigmoid(x)
    return (g * _wide(up) * (s * (1 + x * (1 - s)))).to(gate.dtype), (g * (x * s)).to(up.dtype)


# ----------------------------------------------------------------------------------------------- kernels/delta_net.py
def qkv_forward(x, w, start, heads):
    from mantle.models.delta_net import qkv_ref

    return tuple(t.to(x.dtype) for t in qkv_ref(x, w, start, heads))


def qkv_backward(x, w, start, dqkv, heads):
    from mantle.models.delta_net import UNIT_EPS

    x0, w, t = x, _wide(w), torch.arange(x.shape[0], device=x.device)
    x, taps = _wide(x), []
    for tap in range(heads.conv):  # the token each tap of the window reads, and whether it is in the conversation
        src = t - (heads.conv - 1) + tap
        taps.append((src.clamp_min(0), (src >= start)[:, None]))
    z = sum(torch.where(ok, x[src], 0) * w[:, tap] for tap, (src, ok) in enumerate(taps))
    y, grads = F.silu(z).split(heads.split, dim=-1), []
    for part, d in zip(y, dqkv):
        d = _wide(d)
        if len(grads) < 2:  # q and k: through the normalisation
            u = part.reshape(-1, heads.key_heads, heads.key_dim)
            rstd = torch.rsqrt((u * u).sum(-1, keepdim=True) + UNIT_EPS)
            n = u * rstd
            d = rstd * (d - n * (d * n).sum(-1, keepdim=True))
        grads.append(d.reshape(part.shape))
    s = torch.sigmoid(z)
    dz = torch.cat(grads, dim=-1) * (s * (1 + z * (1 - s)))
    dx, dw = torch.zeros_like(x), torch.empty_like(w)
    for tap, (src, ok) in enumerate(taps):
        dw[:, tap] = (dz * torch.where(ok, x[src], 0)).sum(0)
        dx.index_add_(0, src, torch.where(ok, dz * w[:, tap], 0))
    return dx.to(x0.dtype), dw


def rule_forward(q, k, v, g, beta, row, heads):
    from mantle.models.delta_net import delta_rule_ref

    return delta_rule_ref(q, k, v, g, beta, row.lens), g


def rule_backward(grad, q, k, v, beta, kept, row, heads):
    """((dq, dk, dv), dg, dbeta), by autograd through the reference."""
    from mantle.models.delta_net import delta_rule_ref

    with torch.enable_grad():
        leaves = [t.detach().requires_grad_() for t in (q, k, v, *kept, beta)]
        dq, dk, dv, dg, dbeta = torch.autograd.grad(delta_rule_ref(*leaves, row.lens), leaves, grad)
    return (dq, dk, dv), dg, dbeta


def gated_norm_forward(x, gate, w, eps):
    from mantle.models.delta_net import gated_norm_ref

    return gated_norm_ref(x, gate, w, eps)


def gated_norm_backward(grad, x, gate, w, eps):
    xw, z, ww, g = (_wide(t) for t in (x, gate, w, grad))
    s, normed = torch.sigmoid(z), xw * _rstd(xw, eps)
    dgate = g * (normed * ww) * (s * (1 + z * (1 - s)))
    dx, dw = _norm_grads(xw, ww, g * (z * s), eps, False)
    return dx.to(x.dtype), dgate.to(gate.dtype), dw.sum(0)


# ----------------------------------------------------------------------------------------------- kernels/lora.py
def _gate_up(gate0, up0, xa, bg, bu, scale):
    r = bg.shape[1]
    return torch.addmm(gate0, xa[:, :r], bg.t(), alpha=scale), torch.addmm(up0, xa[:, r:], bu.t(), alpha=scale)


def swiglu_forward(gate0, up0, xa, bg, bu, ad, scale, round_act):
    gate, up = _gate_up(gate0, up0, xa, bg, bu, scale)
    p = F.silu(gate) * up
    return p, p @ ad.t()


def swiglu_backward(gate0, up0, gp0, xa, gbd, bg, bu, ad, scale, round_act, d_bg, d_bu, d_ad):
    r = bg.shape[1]
    gate, up = _gate_up(gate0, up0, xa, bg, bu, scale)
    ggate, gup = silu_mul_backward(torch.addmm(gp0, gbd, ad, alpha=scale), gate, up)
    d_bg.addmm_(ggate.t(), xa[:, :r], beta=0, alpha=scale)
    d_bu.addmm_(gup.t(), xa[:, r:], beta=0, alpha=scale)
    d_ad.addmm_(gbd.t(), F.silu(gate) * up, beta=0, alpha=scale)
    return ggate, gup


# ----------------------------------------------------------------------------------------------- kernels/moe.py
def route(logits, k):
    top, idx = torch.topk(torch.softmax(_wide(logits), dim=-1), k, dim=-1)
    return top / top.sum(-1, keepdim=True), idx


def route_backward(w, idx, dw, n_experts):
    dw = _wide(dw)
    return torch.zeros(w.shape[0], n_experts, dtype=dw.dtype, device=w.device).scatter_(1, idx, (w * (dw - (w * dw).sum(-1, keepdim=True))).to(dw.dtype))


def plan(idx, n_experts):
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    return order, torch.div(order, idx.shape[1], rounding_mode="floor"), inv.view(idx.shape), sections(torch.bincount(flat, minlength=n_experts).cumsum(0))


def sections(ends):
    return [0] + ends.tolist()


def grouped_rows(a, w, sec, transposed):
    out = a.new_empty(sec[-1], w.shape[2] if transposed else w.shape[1])
    for e in range(w.shape[0]):
        if sec[e + 1] > sec[e]:
            out[sec[e]: sec[e + 1]] = a[sec[e]: sec[e + 1]] @ (w[e] if transposed else w[e].t())
    return out


def grouped_weight(a, b, sec, out=None):
    out = a.new_empty(len(sec) - 1, a.shape[1], b.shape[1]) if out is None else out
    for e in range(out.shape[0]):
        if sec[e + 1] > sec[e]:
            torch.mm(a[sec[e]: sec[e + 1]].t(), b[sec[e]: sec[e + 1]], out=out[e])
        else:
            out[e].zero_()
    return out


def act_forward(gu, wrow):
    gate, up = gu.chunk(2, dim=-1)
    return wrow[:, None] * (F.silu(gate) * up)


def act_backward(gu, q, wrow):
    gate, up = gu.chunk(2, dim=-1)
    sig = torch.sigmoid(gate)
    silu = gate * sig
    h, dh = silu * up, wrow[:, None] * q
    return torch.cat([dh * up * (sig * (1 + gate * (1 - sig))), dh * silu], dim=-1), wrow[:, None] * h, (_wide(q) * _wide(h)).sum(-1)


def act_backward2(ga, gb, perm, q, wrow):
    return act_backward(torch.cat([ga, gb])[perm.long()], q, wrow)


def gather_sum(y, inv):
    return torch.cat([y, y.new_zeros(1, y.shape[1])])[inv.long().clamp_max(y.shape[0])].sum(1)


def pick(a, tok):
    return a[tok.long()]


def gather2(a, b, tok):
    return torch.cat([a, b])[tok.long()]


def take(a, inv):
    return torch.cat([a, a.new_zeros(1)])[inv.long().clamp_max(a.numel())]


def finish(ys, residual, s, v):
    like = residual if residual is not None else v if v is not None else ys[-1]
    res = sum(y.reshape(like.shape) for y in ys)
    res = res if v is None else res + torch.sigmoid(s) * v
    return res if residual is None else residual + res


def add_up(ts):
    return sum(t.reshape(ts[-1].shape) for t in ts)


def split(g, s, v, lane):
    lane.copy_(g.reshape(-1))
    sig = torch.sigmoid(s)
    return g * sig, (g * v).sum(-1, keepdim=True) * sig * (1 - sig)


def place(idx, slot, n_own, owners, out, w, w_out):
    idx = (idx if slot is None else slot[idx]).reshape(-1)
    out.copy_(idx)
    w_out.copy_(w.reshape(-1))
    return torch.bincount(torch.div(idx, n_own, rounding_mode="floor"), minlength=owners)


def collect(idxs, ws, lo, n_own):
    dev = ws[-1].device
    local = torch.cat([i.to(dev) for i in idxs]).long() - lo
    return torch.where((local >= 0) & (local < n_own), local, n_own), torch.cat([w.to(dev) for w in ws])


def groups(key, order, own_pair, n_own):
    ends = torch.searchsorted(key, torch.arange(n_own, dtype=key.dtype, device=key.device), right=True)
    first = lambda c: torch.cat([c.new_zeros(1), c[:-1]])
    end_mine = torch.cat([ends.new_zeros(1), (order >= own_pair).cumsum(0)])[ends]
    end_peer = ends - end_mine
    middle = first(ends) + end_peer - first(end_peer)
    return torch.stack([ends, end_peer, end_mine, first(end_peer) - first(ends), first(end_mine) - middle])


def row_maps(key, order, ws, grp, k, own_pair, total, n_peer, keep):
    i, p = torch.arange(total, device=key.device), order[:total]
    own, e = p >= own_pair, key[:total].long()
    j = i + torch.where(own, grp[4][e], grp[3][e])
    perm = torch.where(own, n_peer + j, j)
    t = torch.div(p, k, rounding_mode="floor")
    absent = lambda: torch.full((key.numel(),), total, device=key.device)
    m = dict(ftok=torch.empty_like(i), fwr=ws.new_empty(total), finv=absent())
    m["ftok"][perm] = torch.where(own, t - own_pair // k, t)
    m["fwr"][perm] = ws[p]
    m["finv"][p] = j
    if keep:
        m.update(tok=t, wr=ws[p], inv=absent(), perm=perm)
        m["inv"][p] = i
    return m
