# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Triton kernels of the Gated DeltaNet (models/delta_net.py), CUDA only.

    qkv_forward / qkv_backward      the causal depthwise convolution, SiLU, the split into q, k, v and the normalisation of q and
                                    k. A program covers one head of a block of tokens, so the norm's sum stays in registers;
                                    windows stop at the first token of a conversation
    rule_forward / rule_backward    the delta rule: flash-linear-attention's chunk kernels (Triton and TileLang), called as its own
                                    wrapper calls them, but with q and k normalised already and with a key head for several
                                    value heads
    gated_norm_forward / _backward  w * RMSNorm(x) * silu(gate) per value head

The rule's kernels leave the gradients of q and k per value head, and k's in two parts; the wrapper would add them up with four
passes in bf16. Here qkv_backward reads them where they are and adds in fp32.
"""
import torch
import triton
import triton.language as tl

from mantle.models.delta_net import CHUNK, UNIT_EPS

BLOCK_T = 32  # tokens per program of the qkv kernels
CONV_C = 128  # channels per program of the convolution's backward pass
NORM_ROWS = 32  # rows (token, head) per program of the gated norm


def check(heads):
    """A SystemExit that says why these kernels cannot run a model with these heads, or not here."""
    if heads.key_dim not in (16, 32, 64, 128, 256) or heads.split[2] % heads.key_dim or heads.value_heads % heads.key_heads:
        raise SystemExit(f"mantle: the Gated DeltaNet kernels do not cover {heads}: engine.kernels=torch")
    try:
        _fla()
    except ImportError as e:
        raise SystemExit(f"mantle: the Gated DeltaNet kernels need flash-linear-attention ({e}); engine.kernels=torch runs without") from None


# ----------------------------------------------------------------------------------------------- q, k, v
@triton.jit
def _conv_silu_tile(x_ptr, w_ptr, start, t, c, mask_t, mask_c, stride_x, K: tl.constexpr):
    """(z, silu(z)) of a (tokens, channels) tile, fp32, z the convolution."""
    z = tl.zeros((t.shape[0], c.shape[0]), dtype=tl.float32)
    for k in tl.static_range(K):
        src = t - (K - 1) + k
        ok = mask_t & (src >= start)
        offsets = src.to(tl.int64)[:, None] * stride_x + c[None, :]
        x = tl.load(x_ptr + offsets, mask=ok[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c * K + k, mask=mask_c, other=0.0).to(tl.float32)
        z += x * w[None, :]
    return z, z / (1.0 + tl.exp(-z))


@triton.jit
def _qkv_fwd_kernel(x_ptr, w_ptr, start_ptr, q_ptr, k_ptr, v_ptr, num_tokens, stride_x, key_dim, value_dim, eps, K: tl.constexpr,
                    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c0 = tl.program_id(1) * BLOCK_C
    c = c0 + tl.arange(0, BLOCK_C)
    mask_t = t < num_tokens
    mask_c = c < 2 * key_dim + value_dim
    mask = mask_t[:, None] & mask_c[None, :]
    start = tl.load(start_ptr + t, mask=mask_t, other=0)
    _, y = _conv_silu_tile(x_ptr, w_ptr, start, t, c, mask_t, mask_c, stride_x, K)
    y = y.to(q_ptr.dtype.element_ty).to(tl.float32)
    rows = t.to(tl.int64)[:, None]
    if c0 < 2 * key_dim:
        rstd = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) + eps)
        out = y * rstd[:, None]
        if c0 < key_dim:
            tl.store(q_ptr + rows * key_dim + c[None, :], out.to(q_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(k_ptr + rows * key_dim + (c - key_dim)[None, :], out.to(k_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(v_ptr + rows * value_dim + (c - 2 * key_dim)[None, :], y.to(v_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qkv_bwd_kernel(x_ptr, w_ptr, start_ptr,
                    dq_ptr,  # (tokens, key heads * GQ, head dim): GQ > 1 per value head, summed over the group here
                    dk_ptr,  # likewise
                    dk2_ptr,  # a second part of dk, GK2 per key head
                    dv_ptr,
                    grad_z_ptr,  # fp32 (tokens, channels)
                    grad_w_ptr,  # fp32 (token blocks, channels, K): one partial sum per program
                    num_tokens, num_channels, stride_x, key_dim, value_dim, eps, K: tl.constexpr, BLOCK_T: tl.constexpr,
                    BLOCK_C: tl.constexpr, GQ: tl.constexpr, GK2: tl.constexpr):  # fmt: skip
    block = tl.program_id(0)
    t = block * BLOCK_T + tl.arange(0, BLOCK_T)
    c0 = tl.program_id(1) * BLOCK_C
    c = c0 + tl.arange(0, BLOCK_C)
    mask_t = t < num_tokens
    mask_c = c < num_channels
    mask = mask_t[:, None] & mask_c[None, :]
    start = tl.load(start_ptr + t, mask=mask_t, other=0)
    z, y = _conv_silu_tile(x_ptr, w_ptr, start, t, c, mask_t, mask_c, stride_x, K)
    rows = t.to(tl.int64)[:, None]
    if c0 < 2 * key_dim:
        y = y.to(dq_ptr.dtype.element_ty).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) + eps)
        normed = (y * rstd[:, None]).to(dq_ptr.dtype.element_ty).to(tl.float32)
        dcol = tl.arange(0, BLOCK_C)[None, :]
        dn = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if c0 < key_dim:
            head = c0 // BLOCK_C
            for g in tl.static_range(GQ):
                dn += tl.load(dq_ptr + rows * (key_dim * GQ) + (head * GQ + g) * BLOCK_C + dcol, mask=mask, other=0.0).to(tl.float32)
        else:
            head = (c0 - key_dim) // BLOCK_C
            for g in tl.static_range(GQ):
                dn += tl.load(dk_ptr + rows * (key_dim * GQ) + (head * GQ + g) * BLOCK_C + dcol, mask=mask, other=0.0).to(tl.float32)
            for g in tl.static_range(GK2):
                dn += tl.load(dk2_ptr + rows * (key_dim * GK2) + (head * GK2 + g) * BLOCK_C + dcol, mask=mask, other=0.0).to(tl.float32)
        dy = dn * rstd[:, None] - tl.sum(dn * normed, axis=1)[:, None] * normed * rstd[:, None]
        dy = dy.to(dq_ptr.dtype.element_ty).to(tl.float32)
    else:
        dy = tl.load(dv_ptr + rows * value_dim + (c - 2 * key_dim)[None, :], mask=mask, other=0.0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-z))
    grad_z = dy * sigmoid * (1.0 + z * (1.0 - sigmoid))
    tl.store(grad_z_ptr + rows * num_channels + c[None, :], grad_z, mask=mask)
    for k in tl.static_range(K):
        src = t - (K - 1) + k
        ok = mask_t & (src >= start)
        offsets = src.to(tl.int64)[:, None] * stride_x + c[None, :]
        x = tl.load(x_ptr + offsets, mask=ok[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        partial = tl.sum(grad_z * x, axis=0)
        tl.store(grad_w_ptr + (block.to(tl.int64) * num_channels + c) * K + k, partial, mask=mask_c)


@triton.jit
def _conv_bwd_kernel(grad_z_ptr, w_ptr, start_ptr, grad_x_ptr, num_tokens, num_channels, K: tl.constexpr, BLOCK_T: tl.constexpr,
                     BLOCK_C: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_t = t < num_tokens
    mask_c = c < num_channels
    start = tl.load(start_ptr + t, mask=mask_t, other=0)
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for k in tl.static_range(K):
        # x[t] entered z[dst] through tap k when dst = t + (K - 1) - k lies in the same conversation
        dst = t + (K - 1) - k
        ok = mask_t & (dst < num_tokens)
        dst_start = tl.load(start_ptr + dst, mask=ok, other=-1)
        ok = ok & (dst_start == start)
        offsets = dst.to(tl.int64)[:, None] * num_channels + c[None, :]
        grad_z = tl.load(grad_z_ptr + offsets, mask=ok[:, None] & mask_c[None, :], other=0.0)
        w = tl.load(w_ptr + c * K + k, mask=mask_c, other=0.0).to(tl.float32)
        acc += grad_z * w[None, :]
    tl.store(grad_x_ptr + t.to(tl.int64)[:, None] * num_channels + c[None, :], acc.to(grad_x_ptr.dtype.element_ty), mask=mask_t[:, None] & mask_c[None, :])


def qkv_forward(x, w, start, heads):
    """x (tokens, channels), w (channels, conv), start (tokens,) int32: q, k (tokens, key heads, key_dim), v (tokens, value heads,
    value_dim), rounded once from fp32."""
    tokens, channels = x.shape
    key, _, value = heads.split
    q, k = (torch.empty(tokens, heads.key_heads, heads.key_dim, dtype=x.dtype, device=x.device) for _ in range(2))
    v = torch.empty(tokens, heads.value_heads, heads.value_dim, dtype=x.dtype, device=x.device)
    _qkv_fwd_kernel[(triton.cdiv(tokens, BLOCK_T), channels // heads.key_dim)](
        x, w.contiguous(), start, q, k, v, tokens, x.stride(0), key, value, UNIT_EPS, K=heads.conv, BLOCK_T=BLOCK_T, BLOCK_C=heads.key_dim)
    return q, k, v


def qkv_backward(x, w, start, dqkv, heads):
    """The gradients of x and (fp32) of w. dqkv: what rule_backward returns, (dq, dk, how many of each per key head, dk's other part
    or None, how many of it per key head, dv)."""
    dq, dk, group, dk2, group2, dv = dqkv
    tokens, channels = x.shape
    key, _, value = heads.split
    w = w.contiguous()
    blocks = triton.cdiv(tokens, BLOCK_T)
    dz = torch.empty(tokens, channels, dtype=torch.float32, device=x.device)
    partial = torch.empty(blocks, channels, heads.conv, dtype=torch.float32, device=x.device)
    _qkv_bwd_kernel[(blocks, channels // heads.key_dim)](
        x, w, start, dq.contiguous(), dk.contiguous(), dk if dk2 is None else dk2.contiguous(), dv.contiguous(), dz, partial, tokens, channels,
        x.stride(0), key, value, UNIT_EPS, K=heads.conv, BLOCK_T=BLOCK_T, BLOCK_C=heads.key_dim, GQ=group, GK2=group2)  # fmt: skip
    dx = torch.empty(tokens, channels, dtype=x.dtype, device=x.device)
    _conv_bwd_kernel[(blocks, triton.cdiv(channels, CONV_C))](dz, w, start, dx, tokens, channels, K=heads.conv, BLOCK_T=BLOCK_T, BLOCK_C=CONV_C)
    return dx, partial.sum(0)


# ----------------------------------------------------------------------------------------------- the rule
_FLA = {}


def _fla():
    """flash-linear-attention's kernels, by what they do."""
    if not _FLA:
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
        from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
        from fla.ops.utils import chunk_local_cumsum
        from fla.ops.utils.constant import RCP_LN2

        _FLA.update(states=chunk_gated_delta_rule_fwd_h, states_bwd=chunk_gated_delta_rule_bwd_dhu, dqkwg=chunk_bwd_dqkwg, dv_local=chunk_bwd_dv_local,
                    read=chunk_fwd_o, intra=chunk_gated_delta_rule_fwd_intra, factors=recompute_w_u_fwd, cumsum=chunk_local_cumsum, log2=RCP_LN2)
    return _FLA


def rule_forward(q, k, v, g, beta, row, heads):
    """(o, and what the backward pass needs besides its inputs: the decay summed within each chunk, the chunks' triangular
    inverses)."""
    fla, at = _fla(), dict(cu_seqlens=row.bounds, chunk_indices=row.chunks)
    q, k, v, g, beta = (t.contiguous()[None] for t in (q, k, v, g, beta))
    g = fla["cumsum"](g, chunk_size=CHUNK, scale=fla["log2"], **at)
    w, u, inverse = fla["intra"](k=k, v=v, g=g, beta=beta, chunk_size=CHUNK, **at)
    h, v_new, _ = fla["states"](k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False, state_v_first=False, chunk_size=CHUNK, **at)
    o = fla["read"](q=q, k=k, v=v_new, h=h, g=g, scale=heads.key_dim ** -0.5, state_v_first=False, chunk_size=CHUNK, **at)
    return o.to(q.dtype)[0], g, inverse


def rule_backward(grad, q, k, v, beta, kept, row, heads):
    """((dq, dk, ... for qkv_backward), dg, dbeta)."""
    fla, at, scale = _fla(), dict(cu_seqlens=row.bounds, chunk_indices=row.chunks), heads.key_dim ** -0.5
    g, inverse = kept
    q, k, v, beta, do = (t.contiguous()[None] for t in (q, k, v, beta, grad))
    w, u = fla["factors"](k=k, v=v, beta=beta, A=inverse, g=g, **at)
    h, v_new, _ = fla["states"](k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False, state_v_first=False, chunk_size=CHUNK, **at)
    dv = fla["dv_local"](q=q, k=k, g=g, do=do, scale=scale, chunk_size=CHUNK, **at)
    dh, _, dv = fla["states_bwd"](q=q, k=k, w=w, g=g, h0=None, dht=None, do=do, dv=dv, scale=scale, state_v_first=False, chunk_size=CHUNK, **at)
    ratio = heads.value_heads // heads.key_heads
    if _tilelang_takes(q, k, v_new, do, h, dh, w, g, dv, scale, at):
        dq, dk, dw, dg, group = *_dqkwg(q, k, v_new, do, h, dh, w, g, dv, scale, at), ratio
    else:  # the library's own path, summed over the value heads already
        dq, dk, dw, dg = fla["dqkwg"](q=q, k=k, v=v_new, w=w, g=g, h=h, dv=dv, do=do, dh=dh, scale=scale, state_v_first=False, chunk_size=CHUNK, **at)
        group = 1
    dk2, dv, dbeta, dg2 = _factors_backward(k, v, beta, inverse, dw, dv, g, at)
    dg = fla["cumsum"](dg.add_(dg2), chunk_size=CHUNK, reverse=True, **at)
    return (dq[0], dk[0], group, dk2[0], ratio, dv[0]), dg[0].to(g.dtype), dbeta[0].to(beta.dtype)


def _tilelang_takes(q, k, v, do, h, dh, w, g, dv, scale, at):
    """Whether the library would run chunk_bwd_dqkwg on its TileLang backend for these tensors."""
    import os

    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1":
        return False
    try:
        from fla.ops.common.backends.tilelang import TileLangBackend
    except Exception:
        return False
    return TileLangBackend.can_use() and TileLangBackend().chunk_bwd_dqkwg_verifier(q, k, v, do, h, dh, w=w, g=g, dv=dv, scale=scale, **at)[0]


def _blocks(K, V):
    from fla.utils import check_shared_mem

    most = 64 if check_shared_mem() else 32
    return (min(max(triton.next_power_of_2(n), 16), most) for n in (K, V))


def _dqkwg(q, k, v, do, h, dh, w, g, dv, scale, at):
    """The library's chunk_bwd_dqkwg_tilelang without its last step: dq and dk stay per value head."""
    from fla.ops.common.backends.tilelang.chunk_bwd import _build_kernel

    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BK, BV = _blocks(K, V)
    NK = triton.cdiv(K, BK)
    dq, dk = (torch.empty(B, T, HV, K, dtype=t.dtype, device=t.device) for t in (q, k))
    dw, dg = torch.empty_like(w), torch.zeros(NK, B, T, HV, dtype=torch.float32, device=q.device)
    h, dh = h.reshape(-1, h.shape[-2], h.shape[-1]), dh.reshape(-1, dh.shape[-2], dh.shape[-1])
    kernel = _build_kernel(B, H, HV, K, V, CHUNK, BK, BV, NK, h.shape[-2], h.shape[-1], str(q.dtype).replace("torch.", ""), True, True, False, True,
                           num_warps=4 if min(K, V) >= 64 else 2)  # fmt: skip
    kernel(q, k, v, g, h, do, dh, dq, dk, dw, dv, dg, at["cu_seqlens"].int(), at["chunk_indices"].int(), scale)
    return dq, dk, dw, dg.sum(0)


def _factors_backward(k, v, beta, inverse, dw, du, g, at):
    """The library's prepare_wy_repr_bwd without its last step: dk stays per value head."""
    from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd_kernel

    B, T, H, K, HV, V = *k.shape, *v.shape[2:]
    BK, BV = _blocks(K, V)
    dk = k.new_empty(B, T, HV, K)
    dv, dg, db = torch.empty_like(v), torch.empty_like(g), torch.empty_like(beta)
    prepare_wy_repr_bwd_kernel[(len(at["chunk_indices"]), B * HV)](
        k=k, v=v, beta=beta, g=g, A=inverse, dw=dw, du=du, dk=dk, dv=dv, db=db, dg=dg, T=T, H=H, HV=HV, K=K, V=V, BT=inverse.shape[-1], BK=BK, BV=BV, **at)
    return dk, dv, db, dg


# ----------------------------------------------------------------------------------------------- the gated norm
@triton.jit
def _gated_norm_fwd_kernel(x_ptr, gate_ptr, w_ptr, y_ptr, n_rows, n_cols, eps, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_N)
    mask_c = cols < n_cols
    mask = (rows < n_rows)[:, None] & mask_c[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / n_cols + eps)
    scaled = x * rstd[:, None] * w[None, :]
    y = scaled * (gate / (1.0 + tl.exp(-gate)))
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gated_norm_bwd_kernel(x_ptr, gate_ptr, w_ptr, grad_y_ptr, grad_x_ptr, grad_gate_ptr, grad_w_ptr,  # grad_w: fp32 (programs, n_cols)
                           n_rows, n_cols, eps, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):  # fmt: skip
    block = tl.program_id(0).to(tl.int64)
    rows = block * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_N)
    mask_c = cols < n_cols
    mask = (rows < n_rows)[:, None] & mask_c[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / n_cols + eps)
    normed = x * rstd[:, None]
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    grad_gate = grad_y * (normed * w[None, :]) * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
    tl.store(grad_gate_ptr + offsets, grad_gate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    grad_scaled = grad_y * (gate * sigmoid)
    tl.store(grad_w_ptr + block * n_cols + cols, tl.sum(grad_scaled * normed, axis=0), mask=mask_c)
    grad_normed = grad_scaled * w[None, :]
    projection = tl.sum(grad_normed * normed, axis=1) / n_cols
    grad_x = rstd[:, None] * (grad_normed - normed * projection[:, None])
    tl.store(grad_x_ptr + offsets, grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask)


def gated_norm_forward(x, gate, w, eps):
    """x, gate (rows, value_dim)."""
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    _gated_norm_fwd_kernel[(triton.cdiv(n_rows, NORM_ROWS),)](x.contiguous(), gate.contiguous(), w, y, n_rows, n_cols, eps, BLOCK_R=NORM_ROWS,
                                                              BLOCK_N=triton.next_power_of_2(n_cols))  # fmt: skip
    return y


def gated_norm_backward(grad, x, gate, w, eps):
    """The gradients of x, of gate and (fp32) of w."""
    n_rows, n_cols = x.shape
    dx, dgate = torch.empty_like(x), torch.empty_like(gate)
    programs = triton.cdiv(n_rows, NORM_ROWS)
    partial = torch.empty(programs, n_cols, dtype=torch.float32, device=x.device)
    _gated_norm_bwd_kernel[(programs,)](x.contiguous(), gate.contiguous(), w, grad.contiguous(), dx, dgate, partial, n_rows, n_cols, eps,
                                        BLOCK_R=NORM_ROWS, BLOCK_N=triton.next_power_of_2(n_cols))  # fmt: skip
    return dx, dgate, partial.sum(0)
