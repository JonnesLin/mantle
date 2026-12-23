# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Triton kernels of an adapted SwiGLU MLP (mantle/lora.py, _LoraSwiGLU), CUDA and bf16 only.

With adapters on gate_proj, up_proj and down_proj the MLP is

    gate = x Wg^T + s (x Ag^T) Bg^T      up = x Wu^T + s (x Au^T) Bu^T      p = silu(gate) * up
    y    = p Wd^T + s (p Ad^T) Bd^T

and every low-rank term that touches a (tokens, inter) tensor is a pass over it when it is a product of its own. The elementwise
kernel between the projections reads and writes those tensors anyway, so the low-rank terms are computed there, in registers, as
small products per tile:

    forward    reads gate0 = x Wg^T, up0 = x Wu^T and x A^T (tokens, 2 r); adds the low-rank terms, stores p and sums p Ad^T
               (tokens, r). gate and up themselves are never stored
    backward   reads gate0, up0, the gradient g Wd and g Bd (tokens, r); rebuilds gate, up and p, adds s (g Bd) Ad to the
               gradient of p, stores the gradients of gate and up and sums the three adapter gradients that run over the
               tokens: d Bg = s dgate^T (x Ag^T), d Bu, d Ad = s (g Bd)^T p

A forward program owns a block of rows and a run of column tiles (its part of p Ad^T goes to a buffer that is summed over the
runs); a backward program owns a block of columns and a run of row tiles, likewise. The runs keep the number of programs in the
thousands whatever the shape.

round_act: silu(gate) rounded to bf16 before the product (kernels/decoder.py: the two conventions). gate and up are rounded to
bf16 as a stored tensor would be.
"""
import torch
import triton
import triton.language as tl

from mantle.kernels.common import round_bf16

# rows per tile, columns per tile, tiles per program, warps
FWD = 64, 64, 16, 4
BWD = 64, 64, 8, 4


@triton.jit
def _fwd_kernel(gate_ptr, up_ptr, xa_ptr, bg_ptr, bu_ptr, ad_ptr, p_ptr, part_ptr, n_rows, n_cols, n_tiles, scale,
                R: tl.constexpr, RP: tl.constexpr, ROUND_ACT: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
                RUN: tl.constexpr):  # fmt: skip
    """Program (i, j): rows i BR .., column tiles j RUN .. (j + 1) RUN - 1. part (runs, rows, RP) fp32: its p Ad^T."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    run = tl.program_id(1)
    rmask = rows < n_rows
    k = tl.arange(0, RP)
    kmask = k < R
    xmask = rmask[:, None] & kmask[None, :]
    xa_g = tl.load(xa_ptr + rows[:, None] * (2 * R) + k[None, :], mask=xmask, other=0.0)
    xa_u = tl.load(xa_ptr + rows[:, None] * (2 * R) + R + k[None, :], mask=xmask, other=0.0)
    acc = tl.zeros([BR, RP], dtype=tl.float32)
    for t in range(run * RUN, tl.minimum((run + 1) * RUN, n_tiles)):
        cols = t.to(tl.int64) * BC + tl.arange(0, BC)
        cmask = cols < n_cols
        mask = rmask[:, None] & cmask[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]
        bmask = cmask[:, None] & kmask[None, :]
        bg = tl.load(bg_ptr + cols[:, None] * R + k[None, :], mask=bmask, other=0.0)
        bu = tl.load(bu_ptr + cols[:, None] * R + k[None, :], mask=bmask, other=0.0)
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32) + scale * tl.dot(xa_g, tl.trans(bg))
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32) + scale * tl.dot(xa_u, tl.trans(bu))
        gate = round_bf16(gate)
        up = round_bf16(up)
        act = gate / (1.0 + tl.exp(-gate))
        if ROUND_ACT:
            act = round_bf16(act)
        p = (act * up).to(tl.bfloat16)
        tl.store(p_ptr + offs, p, mask=mask)
        ad = tl.load(ad_ptr + k[:, None].to(tl.int64) * n_cols + cols[None, :], mask=kmask[:, None] & cmask[None, :], other=0.0)
        acc += tl.dot(p, tl.trans(ad))
    tl.store(part_ptr + (run.to(tl.int64) * n_rows + rows)[:, None] * RP + k[None, :], acc, mask=rmask[:, None])


@triton.jit
def _bwd_kernel(gate_ptr, up_ptr, gp_ptr, xa_ptr, gbd_ptr, bg_ptr, bu_ptr, ad_ptr, ggate_ptr, gup_ptr, part_ptr,
                n_rows, n_cols, n_tiles, scale, R: tl.constexpr, RP: tl.constexpr, ROUND_ACT: tl.constexpr,
                BR: tl.constexpr, BC: tl.constexpr, RUN: tl.constexpr):  # fmt: skip
    """Program (j, i): columns j BC .., row tiles i RUN .. (i + 1) RUN - 1. part (runs, 3, cols, RP) fp32: its
    scale dgate^T xa_g, scale dup^T xa_u, scale p^T (g Bd)."""
    cols = tl.program_id(0).to(tl.int64) * BC + tl.arange(0, BC)
    run = tl.program_id(1)
    cmask = cols < n_cols
    k = tl.arange(0, RP)
    kmask = k < R
    bmask = cmask[:, None] & kmask[None, :]
    bg = tl.load(bg_ptr + cols[:, None] * R + k[None, :], mask=bmask, other=0.0)
    bu = tl.load(bu_ptr + cols[:, None] * R + k[None, :], mask=bmask, other=0.0)
    ad = tl.load(ad_ptr + k[:, None].to(tl.int64) * n_cols + cols[None, :], mask=kmask[:, None] & cmask[None, :], other=0.0)
    acc_bg = tl.zeros([BC, RP], dtype=tl.float32)
    acc_bu = tl.zeros([BC, RP], dtype=tl.float32)
    acc_ad = tl.zeros([BC, RP], dtype=tl.float32)
    for t in range(run * RUN, tl.minimum((run + 1) * RUN, n_tiles)):
        rows = t.to(tl.int64) * BR + tl.arange(0, BR)
        rmask = rows < n_rows
        mask = rmask[:, None] & cmask[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]
        xmask = rmask[:, None] & kmask[None, :]
        xa_g = tl.load(xa_ptr + rows[:, None] * (2 * R) + k[None, :], mask=xmask, other=0.0)
        xa_u = tl.load(xa_ptr + rows[:, None] * (2 * R) + R + k[None, :], mask=xmask, other=0.0)
        gbd = tl.load(gbd_ptr + rows[:, None] * R + k[None, :], mask=xmask, other=0.0)
        gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32) + scale * tl.dot(xa_g, tl.trans(bg))
        up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32) + scale * tl.dot(xa_u, tl.trans(bu))
        gate = round_bf16(gate)
        up = round_bf16(up)
        grad = tl.load(gp_ptr + offs, mask=mask, other=0.0).to(tl.float32) + scale * tl.dot(gbd, ad)
        sigmoid = 1.0 / (1.0 + tl.exp(-gate))
        silu = gate * sigmoid
        ggate = (grad * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))).to(tl.bfloat16)
        gup = (grad * silu).to(tl.bfloat16)
        tl.store(ggate_ptr + offs, ggate, mask=mask)
        tl.store(gup_ptr + offs, gup, mask=mask)
        if ROUND_ACT:
            silu = round_bf16(silu)
        p = (silu * up).to(tl.bfloat16)
        acc_bg += tl.dot(tl.trans(ggate), xa_g)
        acc_bu += tl.dot(tl.trans(gup), xa_u)
        acc_ad += tl.dot(tl.trans(p), gbd)
    base = run.to(tl.int64) * 3 * n_cols + cols
    tl.store(part_ptr + base[:, None] * RP + k[None, :], acc_bg * scale, mask=cmask[:, None])
    tl.store(part_ptr + (base + n_cols)[:, None] * RP + k[None, :], acc_bu * scale, mask=cmask[:, None])
    tl.store(part_ptr + (base + 2 * n_cols)[:, None] * RP + k[None, :], acc_ad * scale, mask=cmask[:, None])


def _check(*ts):
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in ts), "contiguous bf16 tensors"


def swiglu_forward(gate0, up0, xa, Bg, Bu, Ad, scale, round_act, tile=FWD):
    """gate0, up0 (tokens, inter); xa (tokens, 2r) = x [Ag; Au]^T; Bg, Bu (inter, r); Ad (r, inter). Returns
    p = silu(gate0 + scale xa_g Bg^T) * (up0 + scale xa_u Bu^T) and p Ad^T (tokens, r)."""
    _check(gate0, up0, xa, Bg, Bu, Ad)
    n_rows, n_cols = gate0.shape
    r = Bg.shape[1]
    rp = max(16, -(-r // 16) * 16)
    br, bc, run, warps = tile
    n_tiles = triton.cdiv(n_cols, bc)
    runs = triton.cdiv(n_tiles, run)
    p = torch.empty_like(gate0)
    part = torch.empty(runs, n_rows, rp, dtype=torch.float32, device=gate0.device)
    _fwd_kernel[(triton.cdiv(n_rows, br), runs)](gate0, up0, xa, Bg, Bu, Ad, p, part, n_rows, n_cols, n_tiles, float(scale),
                                                 R=r, RP=rp, ROUND_ACT=bool(round_act), BR=br, BC=bc, RUN=run, num_warps=warps)  # fmt: skip
    xad = (part[0] if runs == 1 else part.sum(0))[:, :r].to(gate0.dtype)
    return p, xad


def swiglu_backward(gate0, up0, gp0, xa, gbd, Bg, Bu, Ad, scale, round_act, d_bg, d_bu, d_ad, tile=BWD):
    """gp0 (tokens, inter) = g Wd^T's transpose product g Wd; gbd (tokens, r) = g Bd. Returns the gradients of gate
    and up (the first in gp0's memory) and writes scale dgate^T xa_g, scale dup^T xa_u, scale gbd^T p into d_bg, d_bu
    (inter, r) and d_ad (r, inter)."""
    _check(gate0, up0, gp0, xa, gbd, Bg, Bu, Ad)
    n_rows, n_cols = gate0.shape
    r = Bg.shape[1]
    rp = max(16, -(-r // 16) * 16)
    br, bc, run, warps = tile
    n_tiles = triton.cdiv(n_rows, br)
    runs = triton.cdiv(n_tiles, run)
    gup = torch.empty_like(up0)
    part = torch.empty(runs, 3, n_cols, rp, dtype=torch.float32, device=gate0.device)
    _bwd_kernel[(triton.cdiv(n_cols, bc), runs)](gate0, up0, gp0, xa, gbd, Bg, Bu, Ad, gp0, gup, part, n_rows, n_cols, n_tiles,
                                                 float(scale), R=r, RP=rp, ROUND_ACT=bool(round_act), BR=br, BC=bc, RUN=run,
                                                 num_warps=warps)  # fmt: skip
    tot = part[0] if runs == 1 else part.sum(0)
    d_bg.copy_(tot[0, :, :r])
    d_bu.copy_(tot[1, :, :r])
    d_ad.copy_(tot[2, :, :r].t())
    return gp0, gup
