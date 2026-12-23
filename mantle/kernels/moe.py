# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Triton kernels of a mixture of experts (models/moe.py), CUDA and bf16 only.

Every token goes to k of E experts, each a small SwiGLU MLP with its own weights (E, 2 inter, hidden) and (E, hidden, inter). The
(token, expert) pairs are sorted by expert, and a product of all experts is one call.

    plan, sections                  the sorted order
    grouped_rows, grouped_weight    the products: activations with each row's expert; the weight gradients, a matrix per expert
    act_forward / act_backward      the SwiGLU between the two projections with the routing weight folded in
    gather_sum                      out[t] = the sum of token t's k rows, in fp32, rounded once
    pick, gather2, take             rows by index: from one table, from two, single elements
    route / route_backward          the k largest of a token's E router logits and their softmax among themselves
    finish / split                  the block's end in one pass: residual + sigmoid(s) v + the sum of the owners' partial results;
                                    backward: the output's gradient into the lane, the gradients of v and of s
    add_up                          the sum of up to 8 tensors, rounded once

and the bookkeeping of expert parallelism (engine/experts.py):

    place                           where every pair goes, and how many go to each GPU
    collect                         the group's pairs as one-byte sort keys and weights
    groups, row_maps                the experts' row ranges in the sorted order; the index tables of the forward and backward pass
"""
import torch
import triton
import triton.language as tl

ACT = 16, 128, 4  # rows, columns, warps of the SwiGLU's tiles
SUM = 8, 256, 4  # of a sum over a token's rows
GATHER = 16, 256, 4  # of a selection of rows


@triton.jit
def _act_fwd_kernel(gu_ptr, w_ptr, out_ptr, n_rows, n_inter, BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    rmask = rows < n_rows
    mask = rmask[:, None] & (cols < n_inter)[None, :]
    w = tl.load(w_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
    offs = rows[:, None] * (2 * n_inter) + cols[None, :]
    gate = tl.load(gu_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gu_ptr + offs + n_inter, mask=mask, other=0.0).to(tl.float32)
    h = gate / (1.0 + tl.exp(-gate)) * up * w[:, None]
    tl.store(out_ptr + rows[:, None] * n_inter + cols[None, :], h.to(tl.bfloat16), mask=mask)


@triton.jit
def _act_bwd_kernel(gu_ptr, q_ptr, w_ptr, dw_ptr, n_rows, n_inter, n_tiles, BR: tl.constexpr, BC: tl.constexpr):
    """Program i: rows i BR .., all columns. gu becomes its gradient, q becomes weight * h, dw (fp32) = <q, h>."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < n_rows
    w = tl.load(w_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
    acc = tl.zeros([BR], dtype=tl.float32)
    for t in range(0, n_tiles):
        cols = t * BC + tl.arange(0, BC)
        mask = rmask[:, None] & (cols < n_inter)[None, :]
        offs = rows[:, None] * (2 * n_inter) + cols[None, :]
        qoffs = rows[:, None] * n_inter + cols[None, :]
        gate = tl.load(gu_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + offs + n_inter, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(q_ptr + qoffs, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        silu = gate * sig
        h = silu * up
        acc += tl.sum(q * h, axis=1)
        dh = q * w[:, None]
        tl.store(gu_ptr + offs, (dh * up * (sig * (1.0 + gate * (1.0 - sig)))).to(tl.bfloat16), mask=mask)
        tl.store(gu_ptr + offs + n_inter, (dh * silu).to(tl.bfloat16), mask=mask)
        tl.store(q_ptr + qoffs, (h * w[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(dw_ptr + rows, acc, mask=rmask)


@triton.jit
def _gather_sum_kernel(y_ptr, inv_ptr, out_ptr, n_tok, n_cols, n_rows, K: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    toks = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    tmask = toks < n_tok
    mask = tmask[:, None] & (cols < n_cols)[None, :]
    acc = tl.zeros([BR, BC], dtype=tl.float32)
    for j in range(0, K):
        r = tl.load(inv_ptr + toks * K + j, mask=tmask, other=0).to(tl.int64)
        there = mask & (r < n_rows)[:, None]  # a row index past the end: nothing to add
        acc += tl.load(y_ptr + r[:, None] * n_cols + cols[None, :], mask=there, other=0.0).to(tl.float32)
    tl.store(out_ptr + toks[:, None] * n_cols + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _route_kernel(l_ptr, w_ptr, i_ptr, n_tok, n_exp, K: tl.constexpr, K2: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    """K rounds of "largest element, then strike it out" over a token's logits; the weights are the softmax over the K
    found (dividing the softmax over all experts by the sum of its K largest gives the same)."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < n_tok
    e = tl.arange(0, BE)
    x = tl.load(l_ptr + rows[:, None] * n_exp + e[None, :], mask=rmask[:, None] & (e < n_exp)[None, :], other=float("-inf")).to(tl.float32)
    js = tl.arange(0, K2)
    top = tl.full([BR, K2], float("-inf"), tl.float32)
    idx = tl.zeros([BR, K2], dtype=tl.int32)
    largest = tl.max(x, axis=1)
    for j in tl.static_range(K):
        m, i = tl.max(x, axis=1, return_indices=True)
        here = js[None, :] == j
        top = tl.where(here, m[:, None], top)
        idx = tl.where(here, i[:, None], idx)
        x = tl.where(e[None, :] == i[:, None], float("-inf"), x)
    p = tl.exp(top - largest[:, None])
    p = p / tl.sum(p, axis=1)[:, None]
    mask = rmask[:, None] & (js < K)[None, :]
    tl.store(w_ptr + rows[:, None] * K + js[None, :], p, mask=mask)
    tl.store(i_ptr + rows[:, None] * K + js[None, :], idx.to(tl.int64), mask=mask)


@triton.jit
def _route_bwd_kernel(w_ptr, i_ptr, d_ptr, out_ptr, n_tok, n_exp, K: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    """The gradient of the logits from dw, the gradient of the K weights: w_j (dw_j - sum_i w_i dw_i) at the K chosen
    experts, zero at the others (the weights do not depend on them)."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < n_tok
    mean = tl.zeros([BR], dtype=tl.float32)
    for j in tl.static_range(K):
        mean += tl.load(w_ptr + rows * K + j, mask=rmask, other=0.0) * tl.load(d_ptr + rows * K + j, mask=rmask, other=0.0).to(tl.float32)
    e = tl.arange(0, BE)
    out = tl.zeros([BR, BE], dtype=tl.float32)
    for j in tl.static_range(K):
        w = tl.load(w_ptr + rows * K + j, mask=rmask, other=0.0)
        d = tl.load(d_ptr + rows * K + j, mask=rmask, other=0.0).to(tl.float32)
        i = tl.load(i_ptr + rows * K + j, mask=rmask, other=0).to(tl.int32)
        out = tl.where(e[None, :] == i[:, None], (w * (d - mean))[:, None], out)
    tl.store(out_ptr + rows[:, None] * n_exp + e[None, :], out.to(tl.bfloat16), mask=rmask[:, None] & (e < n_exp)[None, :])


@triton.jit
def _place_kernel(i_ptr, slot_ptr, out_ptr, cnt_ptr, w_ptr, wout_ptr, n, n_own, G: tl.constexpr, SLOT: tl.constexpr, B: tl.constexpr):
    offs = tl.program_id(0) * B + tl.arange(0, B)
    mask = offs < n
    place = tl.load(i_ptr + offs, mask=mask, other=0)
    if SLOT:
        place = tl.load(slot_ptr + place, mask=mask, other=0)
    place = place.to(tl.int32)
    tl.store(out_ptr + offs, place, mask=mask)
    tl.store(wout_ptr + offs, tl.load(w_ptr + offs, mask=mask, other=0.0).to(wout_ptr.dtype.element_ty), mask=mask)
    owner = place // n_own
    for g in tl.static_range(G):
        tl.atomic_add(cnt_ptr + g, tl.sum((mask & (owner == g)).to(tl.int64), axis=0))


@triton.jit
def _collect_kernel(i0, i1, i2, i3, w0, w1, w2, w3, b1, b2, b3, n, key_ptr, ws_ptr, lo, n_own, N: tl.constexpr, B: tl.constexpr):
    """The pairs of N <= 4 lists laid end to end (list j covers b_j .. b_(j + 1)); the lists may be in other GPUs' memory."""
    offs = tl.program_id(0) * B + tl.arange(0, B)
    mask = offs < n
    m = mask & (offs < b1)
    i = tl.load(i0 + offs, mask=m, other=0)
    w = tl.load(w0 + offs, mask=m, other=0.0).to(tl.float32)
    if N > 1:
        m = mask & (offs >= b1) & (offs < b2)
        i += tl.load(i1 + offs - b1, mask=m, other=0)
        w += tl.load(w1 + offs - b1, mask=m, other=0.0).to(tl.float32)
    if N > 2:
        m = mask & (offs >= b2) & (offs < b3)
        i += tl.load(i2 + offs - b2, mask=m, other=0)
        w += tl.load(w2 + offs - b2, mask=m, other=0.0).to(tl.float32)
    if N > 3:
        m = mask & (offs >= b3)
        i += tl.load(i3 + offs - b3, mask=m, other=0)
        w += tl.load(w3 + offs - b3, mask=m, other=0.0).to(tl.float32)
    i -= lo
    tl.store(key_ptr + offs, tl.where((i >= 0) & (i < n_own), i, n_own).to(tl.uint8), mask=mask)
    tl.store(ws_ptr + offs, w.to(ws_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _groups_kernel(key_ptr, ord_ptr, out_ptr, n, own_pair, n_own, STEPS: tl.constexpr, BE: tl.constexpr):
    """One program. Where each expert's rows end in the sorted keys, and where in between this rank's own begin (the sort
    is stable and the own pairs are the last of the unsorted list): two binary searches for all experts at once.
    out: 5 tables of n_own, see groups()."""
    e = tl.arange(0, BE)
    there = e < n_own
    lo = tl.zeros([BE], tl.int32)
    hi = tl.full([BE], n, tl.int32)
    for _ in tl.static_range(STEPS):
        open_ = lo < hi
        mid = (lo + hi) // 2
        right = tl.load(key_ptr + mid, mask=open_ & there, other=0).to(tl.int32) <= e
        lo = tl.where(open_ & right, mid + 1, lo)
        hi = tl.where(open_ & ~right, mid, hi)
    end = lo
    start = tl.sum(tl.where(e[None, :] + 1 == e[:, None], end[None, :], 0), axis=1)
    lo, hi = start, end
    for _ in tl.static_range(STEPS):
        open_ = lo < hi
        mid = (lo + hi) // 2
        right = tl.load(ord_ptr + mid, mask=open_ & there, other=0) < own_pair
        lo = tl.where(open_ & right, mid + 1, lo)
        hi = tl.where(open_ & ~right, mid, hi)
    n_peer = tl.where(there, lo - start, 0)
    n_mine = tl.where(there, end - lo, 0)
    end_peer = tl.cumsum(n_peer, axis=0)
    end_mine = tl.cumsum(n_mine, axis=0)
    tl.store(out_ptr + e, end, mask=there)
    tl.store(out_ptr + n_own + e, end_peer, mask=there)
    tl.store(out_ptr + 2 * n_own + e, end_mine, mask=there)
    tl.store(out_ptr + 3 * n_own + e, end_peer - n_peer - start, mask=there)
    tl.store(out_ptr + 4 * n_own + e, end_mine - n_mine - lo, mask=there)


@triton.jit
def _row_maps_kernel(key_ptr, ord_ptr, ws_ptr, shift_ptr, tok_ptr, wr_ptr, inv_ptr, perm_ptr, ftok_ptr, fwr_ptr, finv_ptr,
                     n, total, n_peer, own_pair, own_tok, n_own, K: tl.constexpr, KEEP: tl.constexpr, B: tl.constexpr):  # fmt: skip
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < n
    mine = i < total
    p = tl.load(ord_ptr + i, mask=mask, other=0).to(tl.int32)
    e = tl.load(key_ptr + i, mask=mine, other=0).to(tl.int32)
    own = p >= own_pair
    j = i + tl.load(shift_ptr + tl.where(own, n_own + e, e), mask=mine, other=0)
    jj = tl.where(own, n_peer + j, j)
    t = p // K
    w = tl.load(ws_ptr + p, mask=mine, other=0.0)
    tl.store(finv_ptr + p, tl.where(mine, j, total), mask=mask)
    tl.store(ftok_ptr + jj, tl.where(own, t - own_tok, t), mask=mine)
    tl.store(fwr_ptr + jj, w, mask=mine)
    if KEEP:
        tl.store(inv_ptr + p, tl.where(mine, i, total), mask=mask)
        tl.store(tok_ptr + i, t, mask=mine)
        tl.store(wr_ptr + i, w, mask=mine)
        tl.store(perm_ptr + i, jj, mask=mine)


@triton.jit
def _gather2_kernel(a_ptr, b_ptr, tok_ptr, out_ptr, n, n_a, n_cols, BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    rmask = rows < n
    mask = rmask[:, None] & (cols < n_cols)[None, :]
    t = tl.load(tok_ptr + rows, mask=rmask, other=0).to(tl.int64)
    second = (t >= n_a)[:, None]
    a = tl.load(a_ptr + t[:, None] * n_cols + cols[None, :], mask=mask & ~second, other=0.0)
    b = tl.load(b_ptr + (t - n_a)[:, None] * n_cols + cols[None, :], mask=mask & second, other=0.0)
    tl.store(out_ptr + rows[:, None] * n_cols + cols[None, :], tl.where(second, b, a), mask=mask)


@triton.jit
def _act_bwd2_kernel(ga_ptr, gb_ptr, perm_ptr, q_ptr, w_ptr, out_ptr, dw_ptr, n_rows, n_a, n_inter, n_tiles, BR: tl.constexpr, BC: tl.constexpr):
    """_act_bwd_kernel with row i's gate | up at row perm[i] of the two tables ga (n_a rows) and gb; their gradient goes
    to row i of out."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < n_rows
    w = tl.load(w_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
    s = tl.load(perm_ptr + rows, mask=rmask, other=0).to(tl.int64)
    second = (s >= n_a)[:, None]
    acc = tl.zeros([BR], dtype=tl.float32)
    for t in range(0, n_tiles):
        cols = t * BC + tl.arange(0, BC)
        mask = rmask[:, None] & (cols < n_inter)[None, :]
        oa = s[:, None] * (2 * n_inter) + cols[None, :]
        ob = (s - n_a)[:, None] * (2 * n_inter) + cols[None, :]
        gate = tl.where(second, tl.load(gb_ptr + ob, mask=mask & second, other=0.0), tl.load(ga_ptr + oa, mask=mask & ~second, other=0.0)).to(tl.float32)
        up = tl.where(second, tl.load(gb_ptr + ob + n_inter, mask=mask & second, other=0.0), tl.load(ga_ptr + oa + n_inter, mask=mask & ~second, other=0.0)).to(tl.float32)
        qoffs = rows[:, None] * n_inter + cols[None, :]
        q = tl.load(q_ptr + qoffs, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        silu = gate * sig
        h = silu * up
        acc += tl.sum(q * h, axis=1)
        dh = q * w[:, None]
        offs = rows[:, None] * (2 * n_inter) + cols[None, :]
        tl.store(out_ptr + offs, (dh * up * (sig * (1.0 + gate * (1.0 - sig)))).to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + offs + n_inter, (dh * silu).to(tl.bfloat16), mask=mask)
        tl.store(q_ptr + qoffs, (h * w[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(dw_ptr + rows, acc, mask=rmask)


@triton.jit
def _finish_kernel(out_ptr, r_ptr, v_ptr, s_ptr, y0, y1, y2, y3, y4, y5, y6, y7, n_rows, n_cols, N: tl.constexpr, RESIDUAL: tl.constexpr,
                   SHARED: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    rmask = rows < n_rows
    mask = rmask[:, None] & (cols < n_cols)[None, :]
    offs = rows[:, None] * n_cols + cols[None, :]
    acc = tl.zeros([BR, BC], dtype=tl.float32)
    if N > 0:
        acc += tl.load(y0 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 1:
        acc += tl.load(y1 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 2:
        acc += tl.load(y2 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 3:
        acc += tl.load(y3 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 4:
        acc += tl.load(y4 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 5:
        acc += tl.load(y5 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 6:
        acc += tl.load(y6 + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 7:
        acc += tl.load(y7 + offs, mask=mask, other=0.0).to(tl.float32)
    if SHARED:
        s = 1.0 / (1.0 + tl.exp(-tl.load(s_ptr + rows, mask=rmask, other=0.0).to(tl.float32)))
        acc += s[:, None] * tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if RESIDUAL:
        acc += tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _split_kernel(g_ptr, v_ptr, s_ptr, lane_ptr, dv_ptr, ds_ptr, n_rows, n_cols, n_tiles, BR: tl.constexpr, BC: tl.constexpr):
    """Program i: rows i BR .., all columns."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rmask = rows < n_rows
    s = 1.0 / (1.0 + tl.exp(-tl.load(s_ptr + rows, mask=rmask, other=0.0).to(tl.float32)))
    acc = tl.zeros([BR], dtype=tl.float32)
    for t in range(0, n_tiles):
        cols = t * BC + tl.arange(0, BC)
        mask = rmask[:, None] & (cols < n_cols)[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(lane_ptr + offs, g, mask=mask)
        g = g.to(tl.float32)
        acc += tl.sum(g * v, axis=1)
        tl.store(dv_ptr + offs, (g * s[:, None]).to(dv_ptr.dtype.element_ty), mask=mask)
    tl.store(ds_ptr + rows, (acc * s * (1.0 - s)).to(ds_ptr.dtype.element_ty), mask=rmask)


@triton.jit
def _take_kernel(a_ptr, inv_ptr, out_ptr, n, n_a, B: tl.constexpr):
    offs = tl.program_id(0) * B + tl.arange(0, B)
    mask = offs < n
    i = tl.load(inv_ptr + offs, mask=mask, other=0)
    tl.store(out_ptr + offs, tl.load(a_ptr + i, mask=mask & (i < n_a), other=0.0), mask=mask)


def route(logits, k):
    """logits (tokens, experts) bf16 -> weights (tokens, k) fp32 summing to 1, largest first, and expert indices (int64)."""
    n, n_e = logits.shape
    assert logits.dtype == torch.bfloat16 and logits.is_contiguous() and k <= n_e
    w, idx = torch.empty(n, k, dtype=torch.float32, device=logits.device), torch.empty(n, k, dtype=torch.int64, device=logits.device)
    _route_kernel[(triton.cdiv(n, 32),)](logits, w, idx, n, n_e, K=k, K2=triton.next_power_of_2(k), BR=32, BE=triton.next_power_of_2(n_e), num_warps=4)
    return w, idx


def route_backward(w, idx, dw, n_experts):
    """The gradient of route's logits, bf16, from dw (tokens, k), the gradient of its weights."""
    n, k = w.shape
    assert w.dtype == torch.float32 and idx.dtype == torch.int64 and w.is_contiguous() and idx.is_contiguous()
    out = torch.empty(n, n_experts, dtype=torch.bfloat16, device=w.device)
    _route_bwd_kernel[(triton.cdiv(n, 32),)](w, idx, dw.contiguous(), out, n, n_experts, K=k, BR=32, BE=triton.next_power_of_2(n_experts), num_warps=4)
    return out


def place(idx, slot, n_own, owners, out, w, w_out):
    """out (pairs,) int32: every pair's expert, renumbered by slot when given; w_out: the routing weights w; returns how many
    pairs fall on each of `owners` owners of n_own consecutive experts, (owners,) int64 on the device."""
    flat = idx.reshape(-1)
    n = flat.numel()
    assert flat.dtype == torch.int64 and out.dtype == torch.int32 and out.numel() == w.numel() == w_out.numel() == n and w.is_contiguous()
    counts = torch.zeros(owners, dtype=torch.int64, device=flat.device)
    _place_kernel[(triton.cdiv(n, 4096),)](flat, flat if slot is None else slot, out, counts, w, w_out, n, n_own, G=owners, SLOT=slot is not None, B=4096, num_warps=8)
    return counts


def collect(idxs, ws, lo, n_own):
    """The pairs of several requesters laid end to end: uint8 sort keys (the expert's number among lo .. lo + n_own - 1, n_own < 256;
    n_own for every other pair) and the routing weights. idxs (int32), ws (bf16): flat tensors, or memory of another process on
    another GPU (experts.Far; the last requester is this rank), which the kernel reads there: a copy would wait at the copy
    engine behind the token rows that travel at the same time."""
    n, dev = sum(i.numel() for i in idxs), ws[-1].device
    assert n_own < 256 and all(i.dtype == torch.int32 and w.dtype == torch.bfloat16 and w.numel() == i.numel() for i, w in zip(idxs, ws))
    key, out = torch.empty(n, dtype=torch.uint8, device=dev), torch.empty(n, dtype=torch.bfloat16, device=dev)
    a = 0
    for s in range(0, len(idxs), 4):
        i4, w4 = list(idxs[s: s + 4]), list(ws[s: s + 4])
        N, ends = len(i4), []
        for i in i4:
            ends.append((ends[-1] if ends else 0) + i.numel())
        i4, w4, b = i4 + i4[:1] * (4 - N), w4 + w4[:1] * (4 - N), (ends + ends[-1:] * 3)[:3]
        if ends[-1]:
            _collect_kernel[(triton.cdiv(ends[-1], 4096),)](*i4, *w4, *b, ends[-1], key[a:], out[a:], lo, n_own, N=N, B=4096, num_warps=8)
        a += ends[-1]
    return key, out


def groups(key, order, own_pair, n_own):
    """key (sorted), order: the stable sort of the group's pairs by expert, this rank's own pairs (from own_pair on) the last
    in the unsorted list. (5, n_own) int32: the end of each expert's rows; the end of its peer rows when those of all
    experts are laid end to end; the same for the own rows; and what to add to a row's place in the sorted order to get
    its place among the peer rows / among the own rows."""
    n = key.numel()
    assert key.dtype == torch.uint8 and order.dtype == torch.int64
    out = torch.empty(5 * n_own, dtype=torch.int32, device=key.device)
    _groups_kernel[(1,)](key, order, out, n, own_pair, n_own, STEPS=max(1, n.bit_length()), BE=triton.next_power_of_2(n_own), num_warps=4)
    return out.view(5, n_own)


def row_maps(key, order, ws, grp, k, own_pair, total, n_peer, keep):
    """The index tables of a server's pass over its `total` rows, n_peer of which belong to the peers."""
    n, dev, n_own = key.numel(), key.device, grp.shape[1]
    i32 = lambda m: torch.empty(m, dtype=torch.int32, device=dev)
    m = dict(ftok=i32(total), fwr=torch.empty(total, dtype=ws.dtype, device=dev), finv=i32(n))
    if keep:
        m.update(tok=i32(total), wr=torch.empty(total, dtype=ws.dtype, device=dev), inv=i32(n), perm=i32(total))
    q = m if keep else dict(m, tok=m["ftok"], wr=m["fwr"], inv=m["finv"], perm=m["ftok"])
    _row_maps_kernel[(triton.cdiv(n, 1024),)](key, order, ws, grp[3:].contiguous(), q["tok"], q["wr"], q["inv"], q["perm"], m["ftok"], m["fwr"], m["finv"],
                                              n, total, n_peer, own_pair, own_pair // k, n_own, K=k, KEEP=bool(keep), B=1024, num_warps=4)  # fmt: skip
    return m


def pick(a, tok, tile=GATHER):
    """Row i = row tok[i] of a (torch.index_select takes 1.4 times as long)."""
    return gather2(a[:0], a, tok, tile)


def gather2(a, b, tok, tile=GATHER):
    """Row i = row tok[i] of a, or row tok[i] - len(a) of b."""
    br, bc, warps = tile
    n, cols = tok.numel(), b.shape[1]
    assert a.dtype == b.dtype == torch.bfloat16 and a.is_contiguous() and b.is_contiguous() and tok.dtype == torch.int32
    out = torch.empty(n, cols, dtype=b.dtype, device=b.device)
    _gather2_kernel[(triton.cdiv(n, br), triton.cdiv(cols, bc))](a if a.numel() else b, b, tok, out, n, a.shape[0], cols, BR=br, BC=bc, num_warps=warps)
    return out


def act_backward2(ga, gb, perm, q, wrow, tile=ACT):
    """act_backward for gate | up rows that lie in two tables (row i of the others is row perm[i] of ga over gb)."""
    br, bc, warps = tile
    n, inter = q.shape
    assert ga.dtype == gb.dtype == q.dtype == wrow.dtype == torch.bfloat16 and perm.dtype == torch.int32 and all(t.is_contiguous() for t in (ga, gb, q, wrow))
    dgu, dw = torch.empty(n, 2 * inter, dtype=q.dtype, device=q.device), torch.empty(n, dtype=torch.float32, device=q.device)
    a, b = (ga if ga.numel() else gb), (gb if gb.numel() else ga)
    _act_bwd2_kernel[(triton.cdiv(n, br),)](a, b, perm, q, wrow, dgu, dw, n, ga.shape[0], inter, triton.cdiv(inter, bc), BR=br, BC=bc, num_warps=warps)
    return dgu, q, dw


def finish(ys, residual, s, v, tile=SUM):
    """residual + sigmoid(s) v + the sum of ys, in fp32, rounded once. ys: up to 8 tensors of (rows, cols) elements; residual, v
    (rows, cols) and s (rows, 1) or None."""
    br, bc, warps = tile
    like = residual if residual is not None else v if v is not None else ys[-1]
    n, cols = like.shape
    assert len(ys) <= 8 and all(t.dtype == torch.bfloat16 and t.numel() == n * cols and t.is_contiguous() for t in list(ys) + [t for t in (residual, v) if t is not None])
    out, pad = torch.empty(n, cols, dtype=torch.bfloat16, device=like.device), list(ys) + [like] * (8 - len(ys))
    _finish_kernel[(triton.cdiv(n, br), triton.cdiv(cols, bc))](out, like if residual is None else residual, like if v is None else v, like if v is None else s,
                                                                *pad, n, cols, N=len(ys), RESIDUAL=residual is not None, SHARED=v is not None,
                                                                BR=br, BC=bc, num_warps=warps)  # fmt: skip
    return out


def add_up(ts):
    """The sum of up to 8 tensors (rows, cols), in fp32, rounded once."""
    return finish(ts[1:], ts[0], None, None) if len(ts) > 1 else ts[0]


def split(g, s, v, lane, tile=ACT):
    """The backward pass of finish: g, the gradient of its result, is copied into lane; returns the gradients of v and of s."""
    br, bc, warps = tile
    n, cols = g.shape
    assert g.dtype == v.dtype == s.dtype == lane.dtype == torch.bfloat16 and g.is_contiguous() and v.is_contiguous() and s.numel() == n and lane.numel() == n * cols
    dv, ds = torch.empty_like(g), torch.empty(s.shape, dtype=s.dtype, device=s.device)
    _split_kernel[(triton.cdiv(n, br),)](g, v, s, lane, dv, ds, n, cols, triton.cdiv(cols, bc), BR=br, BC=bc, num_warps=warps)
    return dv, ds


def take(a, inv):
    """a[inv] with 0 where the index is past the end."""
    out = torch.empty(inv.numel(), dtype=a.dtype, device=a.device)
    _take_kernel[(triton.cdiv(inv.numel(), 4096),)](a, inv.reshape(-1), out, inv.numel(), a.numel(), B=4096, num_warps=4)
    return out.view(inv.shape)


def act_forward(gu, wrow, tile=ACT):
    """gu (rows, 2 inter) = gate | up, wrow (rows,): weight * silu(gate) * up, (rows, inter)."""
    br, bc, warps = tile
    n, inter = gu.shape[0], gu.shape[1] // 2
    assert gu.dtype == wrow.dtype == torch.bfloat16 and gu.is_contiguous() and wrow.is_contiguous()
    out = torch.empty(n, inter, dtype=gu.dtype, device=gu.device)
    _act_fwd_kernel[(triton.cdiv(n, br), triton.cdiv(inter, bc))](gu, wrow, out, n, inter, BR=br, BC=bc, num_warps=warps)
    return out


def act_backward(gu, q, wrow, tile=ACT):
    """q (rows, inter) = g[tok] W_d[e]. Returns (the gradient of gu, in gu's memory; weight * h, in q's memory; the
    gradient of the routing weight of each row, fp32)."""
    br, bc, warps = tile
    n, inter = q.shape
    assert gu.dtype == q.dtype == wrow.dtype == torch.bfloat16 and gu.is_contiguous() and q.is_contiguous() and wrow.is_contiguous()
    dw = torch.empty(n, dtype=torch.float32, device=gu.device)
    _act_bwd_kernel[(triton.cdiv(n, br),)](gu, q, wrow, dw, n, inter, triton.cdiv(inter, bc), BR=br, BC=bc, num_warps=warps)
    return gu, q, dw


def gather_sum(y, inv, tile=SUM):
    """y (rows, cols), inv (tokens, k) int32: out[t] = sum over j of y[inv[t, j]]; indices >= rows add nothing."""
    br, bc, warps = tile
    n_tok, k = inv.shape
    assert y.dtype == torch.bfloat16 and inv.dtype == torch.int32 and y.is_contiguous() and inv.is_contiguous()
    out = torch.empty(n_tok, y.shape[1], dtype=y.dtype, device=y.device)
    _gather_sum_kernel[(triton.cdiv(n_tok, br), triton.cdiv(y.shape[1], bc))](y, inv, out, n_tok, y.shape[1], y.shape[0], K=k, BR=br, BC=bc, num_warps=warps)
    return out


def plan(idx, n_experts):
    """The (token, expert) pairs of idx (tokens, k) sorted by expert, without waiting for the device: each sorted row's pair, its token
    (int32), each pair's sorted row (tokens, k; int32), and the experts' sections."""
    flat = idx.reshape(-1)
    n = flat.numel()
    order = torch.argsort(flat, stable=True)
    tok = torch.div(order, idx.shape[1], rounding_mode="floor").to(torch.int32)
    inv = torch.empty(n, dtype=torch.int32, device=flat.device)
    inv[order] = torch.arange(n, dtype=torch.int32, device=flat.device)
    # (torch.bincount looks at the largest and the smallest value on the host: two waits for the device)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))
    return order, tok, inv.view(idx.shape), sections(counts.cumsum(0))


# ----------------------------------------------------------------------------------------------- the products
# PyTorch's grouped matrix product: one library kernel over all experts, whatever the number of rows of each.
def sections(ends):
    """What the products want to know of the sorted rows: where each expert's end."""
    return ends.to(torch.int32).contiguous()


def grouped_rows(a, w, sec, transposed):
    """Row r of a, which belongs to expert e, times the transpose of w[e] (transposed: times w[e])."""
    return torch.nn.functional.grouped_mm(a, w if transposed else w.transpose(-2, -1), offs=sec)


def grouped_weight(a, b, sec, out=None):
    """(experts, columns of a, columns of b): a^T b over each expert's rows; zeros for an expert without any."""
    res = torch.nn.functional.grouped_mm(a.t(), b, offs=sec)
    return res if out is None else out.copy_(res)
