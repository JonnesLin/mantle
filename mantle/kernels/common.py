# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Triton kernels that every model needs: the update, the loss, sums, small transfers. CUDA only.

    adamw_step          the whole update of a slice in one pass: clipping, moments, weight decay, master weights, the rounded weights,
                        emptying the gradient's sum. PyTorch's formulas (decoupled weight decay, bias correction, eps outside the
                        square root) in fp32; five of its kernels and as many passes otherwise
    ce_lse, ce_grad_    the output head's softmax and its gradient on a chunk of bf16 logits, in two passes instead of eight over an
                        fp32 copy
    sum_into            the sum of tensors onto another, carried in fp32
    to_host, from_host  small tensors to and from pinned host memory. A copy, however small, queues at the copy engine behind the
                        transfers of a hundred megabytes between the groups; a kernel does not
"""
import torch
import triton
import triton.language as tl


@triton.jit
def round_bf16(x):
    """fp32 -> nearest bf16 (ties to even) -> fp32, in integer arithmetic: a float round trip can be folded away by the compiler."""
    bits = x.to(tl.uint32, bitcast=True)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return rounded.to(tl.float32, bitcast=True)


# ----------------------------------------------------------------------------------------------- AdamW
@triton.jit
def _adamw_kernel(p_ptr, g_ptr, m_ptr, v_ptr, w_ptr, n, clip_ptr, decay, w1, b2, w2, step_size, inv_bc2_sqrt, eps, STATE: tl.constexpr,
                  WEIGHTS: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32) * tl.load(clip_ptr)
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    p = p * decay
    m = m + (g - m) * w1
    v = v * b2 + g * g * w2
    p = p - step_size * m / (tl.sqrt(v) * inv_bc2_sqrt + eps)
    if STATE:
        tl.store(p_ptr + offs, p, mask=mask)
        tl.store(m_ptr + offs, m.to(m_ptr.dtype.element_ty), mask=mask)
        tl.store(v_ptr + offs, v.to(v_ptr.dtype.element_ty), mask=mask)
        tl.store(g_ptr + offs, tl.zeros([BLOCK], g_ptr.dtype.element_ty), mask=mask)
    if WEIGHTS:
        tl.store(w_ptr + offs, p.to(w_ptr.dtype.element_ty), mask=mask)


def adamw_step(p, g, m, v, w, clip, step, lr, betas, eps, weight_decay, mode="full"):
    """p (fp32 master weights), m, v (fp32 or bf16): updated in place from g * clip. g: the fp32 sum of the gradient, emptied. clip: a 0-d
    fp32 tensor on the device (the kernel reads it, so nobody waits for its value). w: the new weights, rounded to its dtype.
    step: the number of this update, from 1. mode dry: only w is written; state: everything but w."""
    n, bc1, bc2 = p.numel(), 1 - betas[0] ** step, 1 - betas[1] ** step
    _adamw_kernel[(triton.cdiv(n, 4096),)](p, g, m, v, w, n, clip, 1 - lr * weight_decay, 1 - betas[0], betas[1], 1 - betas[1], lr / bc1,
                                           1 / bc2 ** 0.5, eps, STATE=mode != "dry", WEIGHTS=mode != "state", BLOCK=4096)  # fmt: skip


# ----------------------------------------------------------------------------------------------- sums
@triton.jit
def _sum_kernel(dst_ptr, a_ptr, b_ptr, c_ptr, d_ptr, n, N: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    total = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 1:
        total += tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 2:
        total += tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if N > 3:
        total += tl.load(d_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if ADD:
        total += tl.load(dst_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dst_ptr + offs, total.to(dst_ptr.dtype.element_ty), mask=mask)


def sum_into(dst, srcs, add=True):
    """dst += the sum of srcs (add=False: dst = it), summed in fp32, one pass per four sources. fp32 or bf16 tensors."""
    n = dst.numel()
    for i in range(0, len(srcs), 4):
        part = list(srcs[i: i + 4])
        _sum_kernel[(triton.cdiv(n, 4096),)](dst, *part, *part[:1] * (4 - len(part)), n, N=len(part), ADD=add or i > 0, BLOCK=4096)


@triton.jit
def _column_sum_kernel(parts_ptr, out_ptr, n_parts, n_cols, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_c = cols < n_cols
    acc = tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32)
    for start in range(0, n_parts, BLOCK_P):
        rows = start + tl.arange(0, BLOCK_P)
        mask = (rows < n_parts)[:, None] & mask_c[None, :]
        acc += tl.load(parts_ptr + rows.to(tl.int64)[:, None] * n_cols + cols[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + cols, tl.sum(acc, axis=0), mask=mask_c)


def column_sums(parts):
    """parts.sum(0) of an fp32 matrix."""
    n_parts, n_cols = parts.shape
    if n_parts == 1:
        return parts[0]
    out = torch.empty(n_cols, dtype=torch.float32, device=parts.device)
    _column_sum_kernel[(triton.cdiv(n_cols, 64),)](parts, out, n_parts, n_cols, BLOCK_P=32, BLOCK_N=64)
    return out


# ----------------------------------------------------------------------------------------------- small transfers
@triton.jit
def _to_host_kernel(dst_ptr, src_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=offs < n, other=0), mask=offs < n)


def to_host(dst, src):
    """dst (pinned host memory, which the GPU can address) = src (a small tensor of the same type), on the current stream; valid once an
    event recorded behind it has happened."""
    n = src.numel()
    assert dst.dtype == src.dtype and dst.numel() == n <= 256 and dst.is_pinned() and src.is_contiguous()
    _to_host_kernel[(1,)](dst, src, n, BLOCK=triton.next_power_of_2(n), num_warps=1)


@triton.jit
def _from_host_kernel(dst_ptr, src_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=offs < n, other=0), mask=offs < n)


def from_host(dst, src):
    """dst (a device tensor) = src (pinned host memory, same type), on the current stream; src may be written again once an event
    recorded behind it has happened. For small tensors: the GPU's compute units read them over PCIe."""
    n = src.numel()
    assert dst.dtype == src.dtype and dst.numel() == n and src.is_pinned() and src.is_contiguous() and dst.is_contiguous()
    if n:
        _from_host_kernel[(triton.cdiv(n, 1024),)](dst, src, n, BLOCK=1024, num_warps=4)


# ----------------------------------------------------------------------------------------------- the loss
@triton.jit
def _ce_lse_kernel(x_ptr, lab_ptr, max_ptr, sum_ptr, tgt_ptr, V, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * stride
    mx = tl.full([BLOCK], -float("inf"), tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mx = tl.maximum(mx, tl.load(base + offs, mask=offs < V, other=-float("inf")).to(tl.float32))
    m = tl.max(mx, axis=0)
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.exp(tl.load(base + offs, mask=offs < V, other=-float("inf")).to(tl.float32) - m)
    tl.store(max_ptr + row, m)
    tl.store(sum_ptr + row, tl.sum(acc, axis=0))
    tl.store(tgt_ptr + row, tl.load(base + tl.load(lab_ptr + row)).to(tl.float32))


@triton.jit
def _ce_grad_kernel(x_ptr, lab_ptr, max_ptr, sum_ptr, w_ptr, V, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < V
    ptr = x_ptr + row * stride + offs
    # exp(x - max) / sum, not exp(x - logsumexp): for a label of probability 1 - 5e-7 the logsumexp is the maximum plus 5e-7,
    # below fp32's resolution at 30 (2e-6), while 1 / (1 + 5e-7) is exact to 6e-8
    p = tl.exp(tl.load(ptr, mask=mask, other=0.0).to(tl.float32) - tl.load(max_ptr + row)) / tl.load(sum_ptr + row)
    p = tl.where(offs == tl.load(lab_ptr + row), p - 1.0, p)  # the label's entry in fp32, before any rounding
    tl.store(ptr, (p * tl.load(w_ptr + row)).to(x_ptr.dtype.element_ty), mask=mask)


def ce_lse(logits, labels):
    """Per row of logits (rows, vocabulary; contiguous, bf16), in fp32: the maximum m, s = the sum of exp(x - m), the label's logit. The
    row's cross entropy is log(s) + m - the label's logit."""
    C, V = logits.shape
    m, s, tgt = (torch.empty(C, dtype=torch.float32, device=logits.device) for _ in range(3))
    _ce_lse_kernel[(C,)](logits, labels, m, s, tgt, V, V, BLOCK=4096)
    return m, s, tgt


def ce_grad_(logits, labels, m, s, weight):
    """In place: logits[r, c] <- weight[r] * (softmax(logits[r])[c] - [c == labels[r]]), from ce_lse's m and s, rounded once."""
    C, V = logits.shape
    _ce_grad_kernel[(C, triton.cdiv(V, 4096))](logits, labels, m, s, weight, V, V, BLOCK=4096)
    return logits
