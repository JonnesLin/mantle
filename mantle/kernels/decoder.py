# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Triton kernels of a decoder layer (models/layers.py), CUDA only: every elementwise piece as one pass forward and one backward.

Written with PyTorch operators these pieces are chains of passes over (tokens, hidden) tensors with changes of dtype in between,
and autograd mirrors each of them. Here a value is read in the activations' dtype, the arithmetic is done in fp32 registers and
the result is stored once.

    norm_forward / norm_backward        RMSNorm, optionally of h = x + m; the backward adds a second gradient of h (the residual
                                        stream's, past the norm) and rounds the sum once
    rotary_forward / rotary_backward    per head: [an RMSNorm, then] the rotary embedding of the first rotary_dim values
    gate_forward / gate_backward        o * sigmoid(gate)
    silu_mul / silu_mul_backward        silu(gate) * up

Two conventions (Shape.centred). Llama's: the norm's result is rounded to bf16 before the weight is applied, and silu(gate) before
the product, because transformers' operators do so. Qwen3.5's: the weight is stored as its distance from one, and a result is
rounded once. The forward results are the operators' up to the last fp32 bit of 1 / sqrt and exp; the backward kernels compute
the exact derivatives of the unrounded functions.
"""
import functools

import torch
import triton
import triton.language as tl

from mantle.kernels.common import column_sums, round_bf16

ELEMENTS = 4096  # per program of the kernels without a sum
MAX_COLS = 8192  # the widest row the norm kernels take


# ----------------------------------------------------------------------------------------------- hidden-size norm
@triton.jit
def _norm_fwd_kernel(x_ptr, m_ptr, w_ptr, h_ptr, y_ptr, n_rows, n_cols, eps, HAS_ADD: tl.constexpr, CENTRED: tl.constexpr,
                     ROUND: tl.constexpr, BLOCK_R: tl.constexpr, CHUNK: tl.constexpr, TILES: tl.constexpr):  # fmt: skip
    """Program p takes the block p of BLOCK_R rows; a row is TILES tiles of CHUNK columns, which stay in registers between the sum of
    squares and the output."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = (rows < n_rows)[:, None]
    row_offsets = rows[:, None] * n_cols
    sum_xx = tl.zeros([BLOCK_R, CHUNK], dtype=tl.float32)
    xs = ()
    for t in tl.static_range(TILES):
        cols = t * CHUNK + tl.arange(0, CHUNK)
        mask = row_mask & (cols < n_cols)[None, :]
        offsets = row_offsets + cols[None, :]
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        if HAS_ADD:
            m = tl.load(m_ptr + offsets, mask=mask, other=0.0)
            x = (x.to(tl.float32) + m.to(tl.float32)).to(h_ptr.dtype.element_ty)
            tl.store(h_ptr + offsets, x, mask=mask)
        x = x.to(tl.float32)
        sum_xx += x * x
        xs = xs + (x,)
    rstd = 1.0 / tl.sqrt(tl.sum(sum_xx, axis=1) / n_cols + eps)
    for t in tl.static_range(TILES):
        cols = t * CHUNK + tl.arange(0, CHUNK)
        mask_c = cols < n_cols
        w = tl.load(w_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
        if CENTRED:
            w = 1.0 + w
        normed = xs[t] * rstd[:, None]
        if ROUND:
            normed = round_bf16(normed)
        y = normed * w[None, :]
        tl.store(y_ptr + row_offsets + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=row_mask & mask_c[None, :])


@triton.jit
def _norm_bwd_kernel(x_ptr, w_ptr, grad_y_ptr, grad_extra_ptr, grad_x_ptr,
                     partial_ptr,  # fp32 (programs, n_cols): program p's part of the weight's gradient
                     n_rows, n_cols, eps, HAS_EXTRA: tl.constexpr, CENTRED: tl.constexpr, BLOCK_R: tl.constexpr, CHUNK: tl.constexpr,
                     TILES: tl.constexpr):  # fmt: skip
    """With normed = x rstd and gn = grad_y w: grad_x = rstd (gn - normed mean(gn normed)) (+ grad_extra), grad_w = the sum over the rows
    of grad_y normed. Program p takes the blocks of BLOCK_R rows p, p + programs, ... and sums grad_w over them in registers.
    grad_extra is read before grad_x is stored: they may be the same memory."""
    pid = tl.program_id(0)
    n_blocks = tl.cdiv(n_rows, BLOCK_R)
    partial_row = partial_ptr + pid.to(tl.int64) * n_cols
    grad_ws = ()
    for _ in tl.static_range(TILES):
        grad_ws = grad_ws + (tl.zeros([CHUNK], dtype=tl.float32),)
    for block in range(pid, n_blocks, tl.num_programs(0)):
        rows = block.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = (rows < n_rows)[:, None]
        row_offsets = rows[:, None] * n_cols
        sum_xx = tl.zeros([BLOCK_R, CHUNK], dtype=tl.float32)
        sum_gx = tl.zeros([BLOCK_R, CHUNK], dtype=tl.float32)
        xs = ()
        grad_ys = ()
        extras = ()
        for t in tl.static_range(TILES):
            cols = t * CHUNK + tl.arange(0, CHUNK)
            mask_c = cols < n_cols
            mask = row_mask & mask_c[None, :]
            offsets = row_offsets + cols[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            if HAS_EXTRA:
                extras = extras + (tl.load(grad_extra_ptr + offsets, mask=mask, other=0.0),)
            w = tl.load(w_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
            if CENTRED:
                w = 1.0 + w
            sum_xx += x * x
            sum_gx += grad_y * w[None, :] * x
            xs = xs + (x,)
            grad_ys = grad_ys + (grad_y,)
        rstd = 1.0 / tl.sqrt(tl.sum(sum_xx, axis=1) / n_cols + eps)
        projection = tl.sum(sum_gx, axis=1) * rstd / n_cols  # mean(gn normed)
        summed = ()
        for t in tl.static_range(TILES):
            cols = t * CHUNK + tl.arange(0, CHUNK)
            mask_c = cols < n_cols
            w = tl.load(w_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
            if CENTRED:
                w = 1.0 + w
            normed = xs[t] * rstd[:, None]
            grad_x = rstd[:, None] * (grad_ys[t] * w[None, :] - normed * projection[:, None])
            if HAS_EXTRA:
                grad_x += extras[t].to(tl.float32)
            tl.store(grad_x_ptr + row_offsets + cols[None, :], grad_x.to(grad_x_ptr.dtype.element_ty), mask=row_mask & mask_c[None, :])
            summed = summed + (grad_ws[t] + tl.sum(grad_ys[t] * normed, axis=0),)
        grad_ws = summed
    for t in tl.static_range(TILES):
        cols = t * CHUNK + tl.arange(0, CHUNK)
        tl.store(partial_row + cols, grad_ws[t], mask=cols < n_cols)


# (rows per block, warps) of (the forward, the backward, the backward with a second gradient), from sweeps on an H200
_TUNED = {4096: ((1, 8), (2, 8), (1, 8)), 5120: ((1, 4), (1, 8), (1, 8))}


def _tile(n_cols, which):
    """dict(CHUNK, TILES, BLOCK_R, num_warps): tiles of up to 2048 columns, about 32 values of a block per thread."""
    assert n_cols <= MAX_COLS, f"rows of {n_cols} columns (the norm kernels take up to {MAX_COLS})"
    chunk = min(triton.next_power_of_2(n_cols), 2048)
    tiles = triton.cdiv(n_cols, chunk)
    if n_cols in _TUNED:
        rows, warps = _TUNED[n_cols][which]
    else:
        rows = max(1, min(16, (4096 if which == 1 else 2048) // (tiles * chunk)))
        warps = 1 << max(0, min(4, (rows * tiles * chunk // 1024).bit_length() - 1))
    return dict(CHUNK=chunk, TILES=tiles, BLOCK_R=rows, num_warps=warps)


@functools.cache
def _sm_count(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _is_bf16(x):
    return x.dtype == torch.bfloat16


def norm_forward(x, m, w, eps, centred):
    """(h, y): h = x + m in x's dtype (h = x when m is None), y = RMSNorm(h) with weight w."""
    x = x.contiguous()
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    y, h = torch.empty_like(x), x if m is None else torch.empty_like(x)
    tile = _tile(n_cols, 0)
    # without FMA contraction: which of two products goes into the FMA could differ between the kernel with and without m
    _norm_fwd_kernel[(triton.cdiv(n_rows, tile["BLOCK_R"]),)](
        x, x if m is None else m.contiguous(), w, h, y, n_rows, n_cols, eps, HAS_ADD=m is not None, CENTRED=centred,
        ROUND=_is_bf16(x) and not centred, enable_fp_fusion=False, **tile)  # fmt: skip
    return h, y


def norm_backward(x, w, grad_y, grad_extra, eps, centred):
    """(grad_x in x's dtype, grad_w in fp32) of y = RMSNorm(x); with grad_extra, a second gradient of x, the sum of the two."""
    x, grad_y = x.contiguous(), grad_y.contiguous()
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    grad_x = torch.empty_like(x)
    tile = _tile(n_cols, 1 if grad_extra is None else 2)
    programs = max(1, min(triton.cdiv(n_rows, tile["BLOCK_R"]), 2 * _sm_count(x.device.index)))
    partial = torch.empty((programs, n_cols), dtype=torch.float32, device=x.device)
    _norm_bwd_kernel[(programs,)](x, w, grad_y, x if grad_extra is None else grad_extra.contiguous(), grad_x, partial, n_rows, n_cols, eps,
                                  HAS_EXTRA=grad_extra is not None, CENTRED=centred, **tile)  # fmt: skip
    return grad_x, column_sums(partial)


# ----------------------------------------------------------------------------------------------- per head: norm and rotary embedding
@triton.jit
def _rotary_fwd_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, n_tokens, n_heads, stride_t, stride_h, eps, D: tl.constexpr, R: tl.constexpr,
                       HAS_NORM: tl.constexpr, CENTRED: tl.constexpr, ROUND: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):  # fmt: skip
    """out (tokens, heads, D): n cos + rotate_half(n) sin in the first R columns, n behind them, with n = x[t, h] or its norm. Program
    (block of tokens, head)."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    half = R // 2
    partner = tl.where(d < half, d + half, tl.where(d < R, d - half, d))
    mask_d = d < D
    mask = (t < n_tokens)[:, None] & mask_d[None, :]
    rows = (t.to(tl.int64) * stride_t + head * stride_h)[:, None]
    n = tl.load(x_ptr + rows + d[None, :], mask=mask, other=0.0).to(tl.float32)
    npart = tl.load(x_ptr + rows + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_NORM:
        rstd = 1.0 / tl.sqrt(tl.sum(n * n, axis=1) / D + eps)
        w = tl.load(w_ptr + d, mask=mask_d, other=0.0).to(tl.float32)
        wpart = tl.load(w_ptr + partner, mask=mask_d, other=0.0).to(tl.float32)
        n = n * rstd[:, None]
        npart = npart * rstd[:, None]
        if CENTRED:
            w = 1.0 + w
            wpart = 1.0 + wpart
        elif ROUND:
            n = round_bf16(n)
            npart = round_bf16(npart)
        n = n * w[None, :]
        npart = npart * wpart[None, :]
        if ROUND:
            n = round_bf16(n)
            npart = round_bf16(npart)
    rot = tl.where((d < half)[None, :], -npart, npart)
    rotated = (d < R)[None, :]
    factors = (t.to(tl.int64) * R)[:, None] + d[None, :]
    cos = tl.load(cos_ptr + factors, mask=mask & rotated, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + factors, mask=mask & rotated, other=0.0).to(tl.float32)
    a = n * cos
    b = rot * sin
    if ROUND:
        a = round_bf16(a)
        b = round_bf16(b)
    out = tl.where(rotated, a + b, n)
    tl.store(out_ptr + ((t.to(tl.int64) * n_heads + head) * D)[:, None] + d[None, :], out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rotary_bwd_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, grad_ptr, grad_x_ptr,
                       partial_ptr,  # fp32 (token blocks, heads, D): each program's part of the norm weight's gradient
                       n_tokens, n_heads, stride_t, stride_h, out_t, out_h, eps, D: tl.constexpr, R: tl.constexpr, HAS_NORM: tl.constexpr,
                       CENTRED: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):  # fmt: skip
    block = tl.program_id(0)
    t = block * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    half = R // 2
    partner = tl.where(d < half, d + half, tl.where(d < R, d - half, d))
    mask_d = d < D
    mask = (t < n_tokens)[:, None] & mask_d[None, :]
    grads = ((t.to(tl.int64) * n_heads + head) * D)[:, None]
    g = tl.load(grad_ptr + grads + d[None, :], mask=mask, other=0.0).to(tl.float32)
    gp = tl.load(grad_ptr + grads + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    rotated = (d < R)[None, :]
    factors = (t.to(tl.int64) * R)[:, None]
    cos = tl.load(cos_ptr + factors + d[None, :], mask=mask & rotated, other=1.0).to(tl.float32)
    sinp = tl.load(sin_ptr + factors + partner[None, :], mask=mask & rotated, other=0.0).to(tl.float32)
    # out[j] = n[j] cos[j] + rot[j] sin[j], rot[j] = -n[j + half] (j < half), n[j - half] (half <= j < R)
    #   => dn[j] = g[j] cos[j] + (j < half ? g[j + half] sin[j + half] : -g[j - half] sin[j - half])
    dn = tl.where(rotated, g * cos + tl.where((d < half)[None, :], gp * sinp, -gp * sinp), g)
    if HAS_NORM:
        x = tl.load(x_ptr + (t.to(tl.int64) * stride_t + head * stride_h)[:, None] + d[None, :], mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + d, mask=mask_d, other=0.0).to(tl.float32)
        if CENTRED:
            w = 1.0 + w
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
        normed = x * rstd[:, None]
        tl.store(partial_ptr + (block.to(tl.int64) * n_heads + head) * D + d, tl.sum(dn * normed, axis=0), mask=mask_d)
        gn = dn * w[None, :]
        dn = rstd[:, None] * (gn - normed * (tl.sum(gn * normed, axis=1) / D)[:, None])
    tl.store(grad_x_ptr + (t.to(tl.int64) * out_t + head * out_h)[:, None] + d[None, :], dn.to(grad_x_ptr.dtype.element_ty), mask=mask)


def _heads(x):
    """The launch grid (token blocks, heads) and the tile of kernels over x (tokens, heads, D), whose rows may lie apart (stride)."""
    assert x.stride(2) == 1, x.stride()
    tokens, heads, dim = x.shape
    block_d = triton.next_power_of_2(dim)
    block_t = max(16, 2048 // block_d)
    return (triton.cdiv(tokens, block_t), heads), dict(D=dim, BLOCK_T=block_t, BLOCK_D=block_d)


def rotary_forward(x, cos, sin, w, eps, centred):
    """x (tokens, heads, head_dim), cos and sin (tokens, rotary_dim); w: the norm's weight, or None."""
    grid, tile = _heads(x)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rotary_fwd_kernel[grid](x, x if w is None else w, cos, sin, out, x.shape[0], x.shape[1], x.stride(0), x.stride(1), eps, R=cos.shape[1],
                             HAS_NORM=w is not None, CENTRED=centred, ROUND=_is_bf16(x), enable_fp_fusion=False, **tile)  # fmt: skip
    return out


def rotary_backward(grad, x, cos, sin, w, eps, centred, out):
    """The gradient of x goes to out (x's shape and dtype, its rows may lie apart); returns that of w in fp32, or None."""
    grid, tile = _heads(x)
    partial = torch.empty((*grid, x.shape[2]), dtype=torch.float32, device=x.device) if w is not None else x
    _rotary_bwd_kernel[grid](x, x if w is None else w, cos, sin, grad.contiguous(), out, partial, x.shape[0], x.shape[1], x.stride(0), x.stride(1),
                             out.stride(0), out.stride(1), eps, R=cos.shape[1], HAS_NORM=w is not None, CENTRED=centred, **tile)  # fmt: skip
    return None if w is None else partial.sum(0).sum(0)


# ----------------------------------------------------------------------------------------------- attention's gate
@triton.jit
def _gate_fwd_kernel(o_ptr, gate_ptr, y_ptr, n, stride_h, D: tl.constexpr, ROUND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    o = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + (offs // D) * stride_h + offs % D, mask=mask, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-gate))
    if ROUND:
        s = round_bf16(s)
    tl.store(y_ptr + offs, (o * s).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_bwd_kernel(grad_ptr, o_ptr, gate_ptr, grad_o_ptr, grad_gate_ptr, n, stride_h, out_h, D: tl.constexpr, ROUND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + (offs // D) * stride_h + offs % D, mask=mask, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-gate))
    rounded = s
    if ROUND:
        rounded = round_bf16(s)
    tl.store(grad_o_ptr + offs, (g * rounded).to(grad_o_ptr.dtype.element_ty), mask=mask)
    tl.store(grad_gate_ptr + (offs // D) * out_h + offs % D, (g * o * s * (1.0 - s)).to(grad_gate_ptr.dtype.element_ty), mask=mask)


def _rows_apart(t):
    """The heads' rows of t (tokens, heads, D) are evenly spaced: elements between two of them."""
    assert t.stride(2) == 1 and t.stride(0) == t.shape[1] * t.stride(1), t.stride()
    return t.stride(1)


def gate_forward(o, gate):
    """o, gate (tokens, heads, D), gate's rows may lie apart -> (tokens, heads D)."""
    tokens, heads, dim = o.shape
    y = torch.empty(tokens, heads * dim, dtype=o.dtype, device=o.device)
    _gate_fwd_kernel[(triton.cdiv(o.numel(), ELEMENTS),)](o.contiguous(), gate, y, o.numel(), _rows_apart(gate), D=dim, ROUND=_is_bf16(o), BLOCK=ELEMENTS)
    return y


def gate_backward(grad, o, gate, out):
    """Returns the gradient of o; that of gate goes to out."""
    grad_o = torch.empty(o.shape, dtype=o.dtype, device=o.device)
    _gate_bwd_kernel[(triton.cdiv(o.numel(), ELEMENTS),)](grad.contiguous(), o.contiguous(), gate, grad_o, out, o.numel(), _rows_apart(gate),
                                                          _rows_apart(out), D=o.shape[2], ROUND=_is_bf16(o), BLOCK=ELEMENTS)  # fmt: skip
    return grad_o


# ----------------------------------------------------------------------------------------------- SwiGLU
@triton.jit
def _silu_mul_fwd_kernel(gate_ptr, up_ptr, out_ptr, n, ROUND: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    act = gate / (1.0 + tl.exp(-gate))
    if ROUND:
        act = round_bf16(act)
    tl.store(out_ptr + offs, (act * up).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _silu_mul_bwd_kernel(grad_ptr, gate_ptr, up_ptr, grad_gate_ptr, grad_up_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    grad = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    grad_gate = grad * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
    grad_up = grad * (gate * sigmoid)
    tl.store(grad_gate_ptr + offs, grad_gate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    tl.store(grad_up_ptr + offs, grad_up.to(grad_up_ptr.dtype.element_ty), mask=mask)


def silu_mul(gate, up, centred):
    gate, up = gate.contiguous(), up.contiguous()
    out, n = torch.empty_like(gate), gate.numel()
    _silu_mul_fwd_kernel[(triton.cdiv(n, ELEMENTS),)](gate, up, out, n, ROUND=_is_bf16(gate) and not centred, BLOCK=ELEMENTS)
    return out


def silu_mul_backward(grad, gate, up):
    grad, gate, up = grad.contiguous(), gate.contiguous(), up.contiguous()
    grad_gate, grad_up, n = torch.empty_like(gate), torch.empty_like(up), gate.numel()
    _silu_mul_bwd_kernel[(triton.cdiv(n, ELEMENTS),)](grad, gate, up, grad_gate, grad_up, n, BLOCK=ELEMENTS)
    return grad_gate, grad_up
