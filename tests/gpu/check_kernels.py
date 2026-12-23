# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Every kernel of mantle/kernels on one GPU, against its formulas in float64 (kernels/operators.py) or PyTorch's own operators.

    python tests/gpu/check_kernels.py [--time] [--emulate] [name ...]

A line per check; the exit code is the number of failures. Each family of checks also plants an error, which must be noticed. --time:
what the kernels cost on a 27B model's shapes, next to the same in PyTorch operators. --emulate: on the CPU, the kernels' source
executed by tests/pretend_triton.py, on fewer rows; without the delta rule, whose kernels are flash-linear-attention's.
"""
import sys
import time
import types
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
EMULATE = "--emulate" in sys.argv or __name__ != "__main__"
if EMULATE:
    import pretend_triton

    pretend_triton.install()
from mantle.kernels import common, decoder, delta_net, lora, moe, operators  # noqa: E402
from mantle.models import delta_net as model_delta  # noqa: E402
from mantle.models import layers  # noqa: E402

if EMULATE:
    decoder._sm_count = lambda device: 4
DEV = torch.device("cpu" if EMULATE else "cuda")
BF = torch.bfloat16
CHECKS = {}


def check(fn):
    CHECKS[fn.__name__] = fn
    return fn


def rows(n):
    """n rows on a GPU; about a thirtieth, and an odd number still, where every program is a loop in Python."""
    return n if not EMULATE else max(1, n // 30) | 1


def rand(*shape, scale=1.0, dtype=BF):
    return (torch.randn(*shape, device=DEV) * scale).to(dtype)


def d(x):
    return x.double() if torch.is_tensor(x) and x.is_floating_point() else x


def rel(got, want):
    """The error's norm over the result's."""
    return float((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-300))


def close(limit, **pairs):
    errors = {name: rel(*p) for name, p in pairs.items()}
    assert all(e < limit for e in errors.values()), {n: f"{e:.1e}" for n, e in errors.items()}


def same_values(got, want, scale=None, share=0.999):
    """The forward kernels give the operators' bf16 values, but for a few that land on a neighbour (another order of a sum, 1 / sqrt for rsqrt):
    at most two steps away, in units of `scale` where the result is a sum that can cancel."""
    unit = (want.float().abs() if scale is None else scale.float()).clamp_min(1e-30) * 2.0 ** -7
    equal, worst = float((got == want).double().mean()), float(((got.float() - want.float()).abs() / unit).max())
    assert equal > share and worst <= 2.0, (equal, worst)


def noticed(fn):
    """fn is a check of something wrong: it has to fail."""
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError("a planted error was not noticed")


# ----------------------------------------------------------------------------------------------- common
@check
def adamw():
    n, betas = 30 * rows(33_333) + 13, (0.9, 0.95)
    for wd in (0.0, 0.01):
        for dtype in (torch.float32, BF):
            p, g = rand(n, scale=0.02, dtype=torch.float32), None
            m, v, w = torch.zeros(n, device=DEV, dtype=dtype), torch.zeros(n, device=DEV, dtype=dtype), torch.empty(n, device=DEV, dtype=BF)
            for step in range(1, 5):
                g, clip = rand(n, scale=1e-3, dtype=torch.float32), torch.tensor(0.37 if step % 2 else 1.0, device=DEV)
                rp, rm, rv = d(p) * (1 - 1e-3 * wd), d(m), d(v)
                rg = d(g) * float(clip)
                rm, rv = rm + (rg - rm) * (1 - betas[0]), rv * betas[1] + rg * rg * (1 - betas[1])
                rp = rp - 1e-3 / (1 - betas[0] ** step) * rm / ((rv / (1 - betas[1] ** step)).sqrt() + 1e-8)
                common.adamw_step(p, g, m, v, w, clip, step, 1e-3, betas, 1e-8, wd)
                assert float((d(p) - rp).abs().max()) < 2e-4 * 1e-3 and not g.any() and torch.equal(w, p.to(BF))
                close(1e-5 if dtype == torch.float32 else 5e-3, m=(m, rm), v=(v, rv))
    # dry and state together are the full update, bit for bit: the speculative update relies on it
    one, args = torch.ones((), device=DEV), (7, 1e-3, betas, 1e-8, 0.0)
    for dtype in (torch.float32, BF):
        p, g = rand(n, scale=0.02, dtype=torch.float32), rand(n, scale=1e-3, dtype=torch.float32)
        m, v = rand(n, scale=1e-4, dtype=dtype), rand(n, scale=1e-7, dtype=dtype).abs()
        full, two = ([t.clone() for t in (p, g, m, v)] for _ in range(2))
        wf, wd_, keep = (torch.full((n,), 3.0, device=DEV, dtype=BF) for _ in range(3))
        common.adamw_step(*full, wf, one, *args)
        common.adamw_step(*two, wd_, one, *args, mode="dry")
        assert all(torch.equal(a, b) for a, b in zip(two, (p, g, m, v))) and torch.equal(wf, wd_)
        common.adamw_step(*two, keep, one, *args, mode="state")
        assert all(torch.equal(a, b) for a, b in zip(two, full)) and bool((keep == 3.0).all())


@check
def sums():
    for n in (1, 4096, 30 * rows(33_333) + 13):
        for k in range(1, 7):
            for dst_type in (torch.float32, BF):
                srcs, dst = [rand(n, dtype=BF if i % 2 else torch.float32) for i in range(k)], rand(n, dtype=dst_type)
                for add in (True, False):
                    got = dst.clone()
                    common.sum_into(got, srcs, add)
                    close(1e-5 if dst_type == torch.float32 else 8e-3, sum=(got, sum(map(d, srcs)) + (d(dst) if add else 0)))
    parts = rand(77, 1000, dtype=torch.float32)
    close(1e-6, columns=(common.column_sums(parts), d(parts).sum(0)))


@check
def cross_entropy():
    n, vocab = 96, 248320
    logits, labels = rand(n, vocab, scale=2.5), torch.randint(0, vocab, (n,), device=DEV)
    logits[torch.arange(0, n, 3, device=DEV), labels[::3]] = 30.0  # confident rows: the label's probability is next to 1
    weight = torch.full((n,), 3.1e-5, device=DEV)
    weight[5] = 0
    want = torch.softmax(d(logits), -1)
    want.scatter_add_(1, labels[:, None], torch.full((n, 1), -1.0, device=DEV, dtype=torch.float64))
    want *= d(weight)[:, None]
    m, s, tgt = common.ce_lse(logits, labels)
    assert float((m + s.log() - torch.logsumexp(d(logits), -1)).abs().max()) < 1e-4 and torch.equal(tgt, logits.float().gather(1, labels[:, None])[:, 0])
    bound = want.abs() * 2.0 ** -8 + 3.1e-5 * 2.5e-7  # half a step of bf16, and fp32's noise of the softmax

    def right(lab):
        got = common.ce_grad_(logits.clone(), lab, m, s, weight)
        assert not got[5].any() and float(((d(got) - want).abs() / bound).max()) < 1.0
    right(labels)
    noticed(lambda: right((labels + 1) % vocab))


@check
def small_transfers():
    if EMULATE:
        return  # (no pinned memory)
    pin = lambda t: t.pin_memory()
    for dtype in (torch.int64, torch.int32, torch.float32):
        for n in (1, 5, 37):
            src, dst = (torch.arange(n, device=DEV) * 3 + 1).to(dtype), pin(torch.full((64,), -7, dtype=dtype))
            common.to_host(dst[:n], src)
            torch.cuda.synchronize()
            assert dst[:n].tolist() == src.tolist() and set(dst[n:].tolist()) == {-7}
        for n in (1, 1024, 13437, 200_000):
            src, dst = pin((torch.arange(n) * 3 + 1).to(dtype)), torch.full((n + 3,), -7, dtype=dtype, device=DEV)
            common.from_host(dst[:n], src)
            assert torch.equal(dst[:n].cpu(), src) and set(dst[n:].tolist()) == {-7}
            torch.cuda.synchronize()
            src.fill_(9)  # the same memory with new content: nothing of an earlier read may be seen again
            common.from_host(dst[:n], src)
            assert set(dst[:n].tolist()) == {9}


# ----------------------------------------------------------------------------------------------- decoder
@check
def norm():
    eps = 1e-6
    for hidden in (896, 1024, 2048, 3584, 4096, 5120, 8192):
        for centred in (False, True):
            shape = 1, rows(1501), hidden
            x, m, gy, extra = rand(*shape), rand(*shape, scale=0.5), rand(*shape), rand(*shape)
            w = rand(hidden, scale=0.2) if centred else (1 + 0.2 * torch.randn(hidden, device=DEV)).to(BF)
            h, y = decoder.norm_forward(x, m, w, eps, centred)
            assert torch.equal(h, x + m)
            same_values(y, layers.norm_ref(h, w, eps, centred))
            same_values(decoder.norm_forward(x, None, w, eps, centred)[1], layers.norm_ref(x, w, eps, centred))
            for e in (None, extra):
                got, want = decoder.norm_backward(x, w, gy, e, eps, centred), operators.norm_backward(d(x), d(w), d(gy), d(e), eps, centred)
                close(4e-3, gx=(got[0], want[0]))
                close(1e-5, gw=(got[1], want[1]))
    noticed(lambda: close(4e-3, gx=(decoder.norm_backward(x, w, gy, None, eps, centred)[0], want[0])))  # without the second gradient


def angles(tokens, rotary_dim):
    a = (torch.arange(tokens, device=DEV) % 1000).float()[:, None] / 10000.0 ** (torch.arange(0, rotary_dim, 2, device=DEV).float() / rotary_dim)[None, :]
    a = torch.cat((a, a), -1)
    return a.cos().to(BF), a.sin().to(BF)


@check
def rotary():
    eps, tokens = 1e-6, rows(1777)
    for heads, dim, part, kind in ((16, 128, 128, "scaled"), (8, 128, 128, None), (12, 64, 64, None), (6, 96, 96, "scaled"), (4, 256, 64, "centred"), (40, 128, 32, "centred")):
        cos, sin = angles(tokens, part)
        for apart in (False, True):  # the first half of a projection twice as wide
            whole = rand(tokens, heads, dim * (2 if apart else 1))
            x, centred = whole[..., :dim], kind == "centred"
            w = None if kind is None else rand(dim, scale=0.2) if centred else (1 + 0.2 * torch.randn(dim, device=DEV)).to(BF)
            got, want = decoder.rotary_forward(x, cos, sin, w, eps, centred), layers.rotary_ref(x, cos, sin, w, eps, centred)
            n = x if w is None else layers.norm_ref(x, w, eps, centred)
            same_values(got, want, scale=n.abs() + torch.cat((n[..., part // 2: part], n[..., : part // 2], n[..., part:]), -1).abs())
            g, out, right = rand(tokens, heads, dim), torch.full_like(whole, 7.0), torch.empty(tokens, heads, dim, device=DEV, dtype=torch.float64)
            dw = decoder.rotary_backward(g, x, cos, sin, w, eps, centred, out[..., :dim])
            want = operators.rotary_backward(d(g), d(x), d(cos), d(sin), d(w), eps, centred, right)
            close(4e-3, gx=(out[..., :dim], right))
            assert bool((out[..., dim:] == 7.0).all())  # what lies between the rows is not touched
            if w is not None:
                close(1e-5, gw=(dw, want))
    noticed(lambda: same_values(decoder.rotary_forward(x, sin, cos, w, eps, centred), layers.rotary_ref(x, cos, sin, w, eps, centred)))


@check
def gate():
    for heads, dim in ((40, 128), (16, 256)):
        T = rows(1501)
        qg, o, g = rand(T, heads, 2 * dim), rand(T, heads, dim), rand(T, heads * dim)
        same_values(decoder.gate_forward(o, qg[..., dim:]), operators.gate_forward(o, qg[..., dim:]), share=0.99)
        out, right = torch.full_like(qg, 7.0), torch.empty(T, heads, dim, device=DEV, dtype=torch.float64)
        got = decoder.gate_backward(g, o, qg[..., dim:], out[..., dim:])
        want = operators.gate_backward(d(g), d(o), d(qg[..., dim:]), right)
        close(5e-3, go=(got, want), ggate=(out[..., dim:], right))
        assert bool((out[..., :dim] == 7.0).all())
    noticed(lambda: close(5e-3, go=(decoder.gate_backward(g, o, qg[..., :dim], out[..., dim:]), want)))


@check
def silu_mul():
    for shape in ((1, rows(3001), 6144), (1, rows(777), 13824)):
        gate, up, g = (rand(*shape) for _ in range(3))
        same_values(decoder.silu_mul(gate, up, False), layers.silu_mul_ref(gate, up, False), share=0.95)
        close(3e-3, once=(decoder.silu_mul(gate, up, True), layers.silu_mul_ref(d(gate), d(up), True)))
        got, want = decoder.silu_mul_backward(g, gate, up), operators.silu_mul_backward(d(g), d(gate), d(up))
        close(4e-3, ggate=(got[0], want[0]), gup=(got[1], want[1]))
    noticed(lambda: close(4e-3, ggate=(decoder.silu_mul_backward(g, up, gate)[0], want[0])))


# ----------------------------------------------------------------------------------------------- the Gated DeltaNet
def packed_row(lens):
    cu = torch.tensor([0, *lens]).cumsum(0)
    chunks = torch.tensor([(i, j) for i, n in enumerate(lens) for j in range((n + 63) // 64)])
    return types.SimpleNamespace(lens=lens, start=torch.repeat_interleave(cu[:-1], cu.diff()).to(torch.int32).to(DEV), bounds=cu.to(DEV), chunks=chunks.to(DEV))


HEADS = [model_delta.Heads(*h) for h in ((8, 128, 16, 128, 4), (4, 128, 12, 128, 4), (16, 64, 16, 64, 4), (4, 32, 16, 64, 3))]


@check
def delta_qkv():
    row = packed_row([rows(700), 3, 1, 64, 2, rows(311)])
    for heads in HEADS:
        x, w = rand(sum(row.lens), sum(heads.split)), rand(sum(heads.split), heads.conv, scale=0.5)
        got, want = delta_net.qkv_forward(x, w, row.start, heads), operators.qkv_forward(d(x), d(w), row.start, heads)
        close(6e-3, **{n: (a, b) for n, a, b in zip("qkv", got, want)})
        group = heads.value_heads // heads.key_heads
        shape = sum(row.lens), heads.key_heads * group, heads.key_dim
        dq, dk, dk2, dv = rand(*shape), rand(*shape), rand(*shape), rand(sum(row.lens), heads.value_heads, heads.value_dim)
        summed = lambda *ts: sum(d(t).view(shape[0], heads.key_heads, group, heads.key_dim).sum(2) for t in ts)
        want = operators.qkv_backward(d(x), d(w), row.start, (summed(dq), summed(dk, dk2), d(dv)), heads)
        got = delta_net.qkv_backward(x, w, row.start, (dq, dk, group, dk2, group, dv), heads)
        close(6e-3, gx=(got[0], want[0]))
        close(3e-3, gw=(got[1], want[1]))
        noticed(lambda: close(6e-3, gx=(delta_net.qkv_backward(x, w, row.start * 0, (dq, dk, group, dk2, group, dv), heads)[0], want[0])))  # noqa: B023


@check
def delta_rule():
    """The rule with the kernels in front of it, forward and backward, against the reference: the whole of _Core."""
    if EMULATE:
        return
    row = packed_row([700, 3, 1, 64, 2, 311, 129])
    for heads in HEADS:
        T = sum(row.lens)
        x, w = rand(T, sum(heads.split)), rand(sum(heads.split), heads.conv, scale=0.5)
        beta, g = torch.sigmoid(rand(T, heads.value_heads, dtype=torch.float32)).to(BF), -torch.rand(T, heads.value_heads, device=DEV) * 0.1
        grad = rand(T, heads.value_heads, heads.value_dim)

        def run(K, x, w, g, beta, grad):
            q, k, v = K.qkv_forward(x, w, row.start, heads)
            o, *kept = K.rule_forward(q, k, v, g, beta, row, heads)
            dqkv, dg, dbeta = K.rule_backward(grad, q, k, v, beta, kept, row, heads)
            dx, dw = K.qkv_backward(x, w, row.start, dqkv, heads)
            return dict(o=o, dx=dx, dw=dw, dg=dg, dbeta=dbeta)

        got, want = run(delta_net, x, w, g, beta, grad), run(operators, *map(d, (x, w, g, beta, grad)))
        errors = {n: rel(got[n], want[n]) for n in want}
        assert all(e < 2e-2 for e in errors.values()), (heads, errors)
        noticed(lambda: close(2e-2, dbeta=(run(delta_net, x, w, g * 1.5, beta, grad)["dbeta"], want["dbeta"])))  # noqa: B023


@check
def gated_norm():
    for dim in (128, 64, 96):
        x, z, g, w = *(rand(rows(9001), dim) for _ in range(3)), (1 + 0.2 * torch.randn(dim, device=DEV)).to(BF)
        close(4e-3, y=(delta_net.gated_norm_forward(x, z, w, 1e-6), operators.gated_norm_forward(d(x), d(z), d(w), 1e-6)))
        got, want = (K.gated_norm_backward(*map(t, (g, x, z, w)), 1e-6) for K, t in ((delta_net, lambda t: t), (operators, d)))
        close(5e-3, gx=(got[0], want[0]), gz=(got[1], want[1]))
        close(1e-5, gw=(got[2], want[2]))
    noticed(lambda: close(5e-3, gx=(delta_net.gated_norm_backward(g, x, z * 0, w, 1e-6)[0], want[0])))


# ----------------------------------------------------------------------------------------------- mixture of experts
@check
def experts():
    for T, E, k, h, o in ((rows(700), 12, 3, 256, 192), (rows(333), 7, 2, 128, 320), (rows(1500), 40, 4, 512, 128), (50, 16, 4, 64, 64)):
        idx = (torch.randn(T, E, device=DEV) + torch.randn(E, device=DEV)).topk(k, dim=-1).indices  # uneven
        order, tok, inv, sec = moe.plan(idx, E)
        assert torch.equal(tok[inv.long()].long(), torch.arange(T, device=DEV)[:, None].expand(T, k)) and bool((idx.reshape(-1)[order].diff() >= 0).all())
        right = operators.plan(idx, E)[3]
        n, x, w, wt = T * k, rand(T, h), rand(E, o, h, scale=0.05), rand(E, h, o, scale=0.05)
        a, g = rand(n, h), rand(n, o)
        assert torch.equal(moe.pick(x, tok), x[tok.long()])
        close(1e-2, up=(moe.grouped_rows(a, w, sec, False), operators.grouped_rows(d(a), d(w), right, False)),
              down=(moe.grouped_rows(a, wt, sec, True), operators.grouped_rows(d(a), d(wt), right, True)),
              weight=(moe.grouped_weight(g, a, sec, torch.full((E, o, h), 7.0, dtype=BF, device=DEV)), operators.grouped_weight(d(g), d(a), right)))
        gu, wrow, q = rand(n, 2 * o), rand(n).abs(), rand(n, o, scale=0.1)
        close(1e-2, act=(moe.act_forward(gu, wrow), operators.act_forward(d(gu), d(wrow))))
        got, want = moe.act_backward(gu.clone(), q.clone(), wrow), operators.act_backward(d(gu), d(q), d(wrow))
        close(1e-2, dgu=(got[0], want[0]), hw=(got[1], want[1]), dw=(got[2], want[2]))
        holes = inv.clone()
        holes[::3, 1] = n  # pairs that are not there
        close(1e-2, sums=(moe.gather_sum(a, holes), operators.gather_sum(d(a), holes)))
        assert torch.equal(moe.take(got[2], holes), operators.take(got[2], holes))
        noticed(lambda: close(1e-2, sums=(moe.gather_sum(a, inv), operators.gather_sum(d(a), holes))))  # noqa: B023


@check
def router():
    for T, E, k in ((rows(700), 128, 8), (rows(333), 256, 8), (50, 7, 2)):
        logits, dw = rand(T, E, scale=3.0), rand(T, k)
        (w, idx), (rw, ridx) = moe.route(logits, k), operators.route(d(logits), k)
        close(1e-5, weights=(w, rw))
        # equal logits may be taken in another order: the taken values are the same, and none is taken twice
        assert torch.equal(logits.gather(1, idx), logits.gather(1, ridx)) and bool((idx.sort(-1).values.diff(dim=-1) > 0).all())
        close(4e-3, dlogits=(moe.route_backward(w, idx, dw, E), operators.route_backward(d(w), idx, d(dw), E)))
        noticed(lambda: close(4e-3, dlogits=(moe.route_backward(w, idx, dw * 1.1, E), operators.route_backward(d(w), idx, d(dw), E))))  # noqa: B023


@check
def expert_parallelism():
    """The bookkeeping of a server for 2 to 6 requesters, itself the last."""
    T, E, k, h, o = 10 * rows(70), 24, 3, 128, 96
    logits = rand(T, E, scale=3.0)
    w, idx = moe.route(logits, k)
    slot, own = torch.randperm(E, device=DEV), E // 4
    where, sent = torch.empty(T * k, dtype=torch.int32, device=DEV), torch.empty(T * k, dtype=BF, device=DEV)
    count = moe.place(idx, slot, own, 4, where, w, sent)
    assert torch.equal(where.long(), slot[idx].reshape(-1)) and torch.equal(sent, w.to(BF).reshape(-1))
    assert torch.equal(count, torch.stack([(where // own == q).sum() for q in range(4)]))
    x = rand(T, h)
    for parts in ([0.3, 0.7], [0.2, 0.0, 0.5, 0.3], [0.5, 0.25, 0.0], [0.1, 0.2, 0.1, 0.3, 0.2, 0.1]):
        cut = [round(T * sum(parts[:i])) for i in range(len(parts))] + [T]
        lanes = [[t[k * a: k * b] for a, b in zip(cut, cut[1:])] for t in (where, sent)]
        own_pair, tables = k * cut[-2], []
        for K in (moe, operators):
            key, ws = K.collect(*lanes, own, own)
            key, order = torch.sort(key, stable=True)
            grp, total = K.groups(key, order, own_pair, own), int((key < own).sum())
            n_peer = int((order[:total] < own_pair).sum())
            tables.append([key, ws, order, grp] + [t for keep in (False, True) for _, t in sorted(K.row_maps(key, order, ws, grp, k, own_pair, total, n_peer, keep).items())])
            if K is moe:
                m = K.row_maps(key, order, ws, grp, k, own_pair, total, n_peer, True)
        assert all(torch.equal(d(a), d(b)) if a.is_floating_point() else torch.equal(a.long(), b.long()) for a, b in zip(*tables)), parts
        a, b = x[: cut[-2]], x[cut[-2]:]
        assert torch.equal(moe.gather2(a, b, m["tok"]), operators.gather2(a, b, m["tok"]))
        gu, q = rand(total, 2 * o), rand(total, o, scale=0.1)
        got = moe.act_backward2(gu[:n_peer], gu[n_peer:], m["perm"], q.clone(), m["wr"].contiguous())
        want = operators.act_backward2(d(gu[:n_peer]), d(gu[n_peer:]), m["perm"], d(q), d(m["wr"]))
        close(1e-2, dgu=(got[0], want[0]), hw=(got[1], want[1]), dw=(got[2], want[2]))
    ys, residual, s, v, lane = [rand(T, h) for _ in range(6)], rand(T, h), rand(T, 1), rand(T, h), torch.empty(T * h, dtype=BF, device=DEV)
    for n, r_, s_, v_ in ((4, residual, s, v), (2, residual, None, None), (6, None, s, v), (1, None, None, None), (0, residual, s, v)):
        close(1e-2, finish=(moe.finish(ys[:n], r_, s_, v_), operators.finish([d(y) for y in ys[:n]], d(r_), d(s_), d(v_))))
    close(1e-2, add_up=(moe.add_up(ys), sum(map(d, ys))))
    got, want = moe.split(residual, s, v, lane), operators.split(d(residual), d(s), d(v), torch.empty(T * h, dtype=torch.float64, device=DEV))
    close(1e-2, dv=(got[0], want[0]), ds=(got[1], want[1]))
    assert torch.equal(lane, residual.reshape(-1))
    noticed(lambda: close(1e-2, dv=(moe.split(residual, s * 0, v, lane)[0], want[0])))


# ----------------------------------------------------------------------------------------------- an adapted MLP
@check
def adapted_mlp():
    for T, inter, r in ((rows(3000), 1100, 16), (rows(333), 777, 8), (rows(2100), 1536, 24)):
        gate0, up0, gp0, xa, gbd = rand(T, inter), rand(T, inter), rand(T, inter, scale=1e-2), rand(T, 2 * r), rand(T, r, scale=1e-2)
        bg, bu, ad = rand(inter, r, scale=0.05), rand(inter, r, scale=0.05), rand(r, inter, scale=0.02)
        for round_act in (True, False):
            got, want = lora.swiglu_forward(gate0, up0, xa, bg, bu, ad, 2.0, round_act), operators.swiglu_forward(*map(d, (gate0, up0, xa, bg, bu, ad)), 2.0, round_act)
            close(1e-2, p=(got[0], want[0]), xad=(got[1], want[1]))
            grads, right = ([torch.empty_like(t(w)) for w in (bg, bu, ad)] for t in (lambda w: w, d))
            got = lora.swiglu_backward(gate0, up0, gp0.clone(), xa, gbd, bg, bu, ad, 2.0, round_act, *grads)
            want = operators.swiglu_backward(*map(d, (gate0, up0, gp0, xa, gbd, bg, bu, ad)), 2.0, round_act, *right)
            close(1e-2, ggate=(got[0], want[0]), gup=(got[1], want[1]), dbg=(grads[0], right[0]), dbu=(grads[1], right[1]), dad=(grads[2], right[2]))
    noticed(lambda: close(1e-2, p=(lora.swiglu_forward(gate0, up0, xa, bg, bu, ad, 1.0, round_act)[0], operators.swiglu_forward(*map(d, (gate0, up0, xa, bg, bu, ad)), 2.0, 0)[0])))


# ----------------------------------------------------------------------------------------------- what they cost
def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def times():
    """Milliseconds per call for 13,000 tokens of a 27B model: the kernels, and the same in PyTorch operators."""
    T, hidden, inter, heads, dim, eps = 13000, 5120, 17408, 24, 256, 1e-6
    h48 = model_delta.Heads(16, 128, 48, 128, 4)
    row = packed_row([1300] * 10)
    x, m, g, w = rand(1, T, hidden), rand(1, T, hidden), rand(1, T, hidden), rand(hidden, scale=0.1)
    gate, up = rand(1, T, inter), rand(1, T, inter)
    qg, wq, (cos, sin) = rand(T, heads, 2 * dim), rand(dim, scale=0.1), angles(T, 64)
    mixed, conv = rand(T, sum(h48.split)), rand(sum(h48.split), 4, scale=0.5)
    q, k, v = delta_net.qkv_forward(mixed, conv, row.start, h48)
    beta, decay = torch.sigmoid(rand(T, 48)), -torch.rand(T, 48, device=DEV) * 0.1
    o, *kept = delta_net.rule_forward(q, k, v, decay, beta, row, h48)
    dqkv = delta_net.rule_backward(o, q, k, v, beta, kept, row, h48)[0]
    flat, z, wv = o.reshape(-1, 128), rand(T * 48, 128), rand(128)
    for name, fn, plain in (
            ("norm of a sum", lambda K: K.norm_forward(x, m, w, eps, True), decoder), ("  backward", lambda K: K.norm_backward(x, w, g, m, eps, True), decoder),
            ("rotary of q", lambda K: K.rotary_forward(qg[..., :dim], cos, sin, wq, eps, True), decoder),
            ("  backward", lambda K: K.rotary_backward(qg[..., :dim].contiguous(), qg[..., :dim], cos, sin, wq, eps, True, torch.empty_like(qg)[..., :dim]), decoder),
            ("gate", lambda K: K.gate_forward(qg[..., :dim], qg[..., dim:]), decoder), ("SwiGLU", lambda K: K.silu_mul(gate, up, True), decoder),
            ("  backward", lambda K: K.silu_mul_backward(gate, gate, up), decoder), ("q, k, v", lambda K: K.qkv_forward(mixed, conv, row.start, h48), delta_net),
            ("  backward", lambda K: K.qkv_backward(mixed, conv, row.start, dqkv, h48), delta_net), ("delta rule", lambda K: K.rule_forward(q, k, v, decay, beta, row, h48), delta_net),
            ("  backward", lambda K: K.rule_backward(o, q, k, v, beta, kept, row, h48), delta_net),
            ("gated norm", lambda K: K.gated_norm_forward(flat, z, wv, eps), delta_net), ("  backward", lambda K: K.gated_norm_backward(flat, flat, z, wv, eps), delta_net)):
        alone = "" if name in ("delta rule",) or (plain is delta_net and "backward" in name and "gated" not in name) else f"   operators {timed(lambda: fn(operators), 5):8.3f}"  # noqa: B023
        print(f"TIME {name:<16} {timed(lambda: fn(plain)):8.3f}{alone}", flush=True)  # noqa: B023


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(CHECKS)
    print(torch.__version__, "emulated" if EMULATE else f"{torch.cuda.get_device_name(0)}, triton {__import__('triton').__version__}", flush=True)
    failed = 0
    for name in names:
        torch.manual_seed(0)
        t = time.time()
        try:
            CHECKS[name]()
            print(f"ok   {name} ({time.time() - t:.0f} s)", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {str(e)[:600]}", flush=True)
    if "--time" in sys.argv and not EMULATE:
        torch.manual_seed(0)
        times()
    print("PASS" if not failed else f"FAIL: {failed} of {len(names)}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
