# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The losses and the output head.

The head computes the loss and all of its gradients in one pass over chunks of the tokens (_FusedHead), so the logits of a
micro-batch never exist at once and the gradient of the output matrix is written straight to where the reduction reads it.
"""
import torch
import torch.nn.functional as F

from mantle.engine.machine import COUNTS, WIDE
from mantle.engine.settings import CFG, CUDA, FAMILY, knob

if CUDA:
    from mantle.kernels.common import ce_grad_, ce_lse

# The loss is a sum over the target tokens of a value v_t whose gradient goes through log p_t, the log-probability the
# model gives the target at temperature T, with a coefficient c_t that is treated as a constant:
#   ce     v_t = -log p_t, c_t = -1                       cross entropy
#   pg_k1  v_t = c_t = clamp(log p_t - ref_t, +-clamp)    on-policy distillation: the k1 estimate of the reverse KL as a
#          policy-gradient reward with importance ratio 1; ref_t is the teacher's log-probability of the sampled
#          token: d loss / d theta = sum_t c_t d log p_t / d theta
MODES = ("ce", "pg_k1")
_cfg = CFG.get("loss") or {}
LOSS = {"mode": _cfg.get("mode", "ce"), "clamp": float(_cfg.get("clamp", 10.0)), "inv_t": 1.0 / float(_cfg.get("temperature", 1.0))}
assert LOSS["mode"] in MODES, LOSS

HEAD_CHUNK = knob("head_chunk")
# The last chunk is filled up to a multiple of this many rows. cuBLAS picks a kernel by the exact shape, and loading one that the
# process has not used before waits for everything the GPU has queued (CUDA programming guide, lazy loading). With a new
# number of rows in every micro-batch the host stood still for the whole head and began every backward pass without a lead.
HEAD_ROWS = 128
STATS = {}  # of the running step's target tokens on this rank (step.step_begin)


def set_loss(mode, clamp=10.0, temperature=1.0):
    """Choose the loss after start-up (a trainer that drives the engine through sidecar.py learns it with its first batch)."""
    assert mode in MODES, mode
    LOSS.update(mode=mode, clamp=float(clamp), inv_t=1.0 / float(temperature))


def token_terms(logp, ref):
    """(v, c, raw) for target log-probabilities logp, all without gradient; raw is v before any clamp (what the step's statistics
    are taken of)."""
    if LOSS["mode"] == "ce":
        return -logp, torch.full_like(logp, -1.0), -logp
    raw = logp - ref
    k1 = raw.clamp(-LOSS["clamp"], LOSS["clamp"])
    return k1, k1, raw


def token_stats(v, valid, logp):
    """Adds to STATS: the sum of |v|, the smallest, the largest and the number of the (unclamped) token values, and the sum of the
    targets' log-probabilities."""
    if STATS:
        big = torch.finfo(v.dtype).max
        STATS["logp"] += (logp * valid).sum()
        STATS["abs"] += (v.abs() * valid).sum()
        STATS["min"] = torch.minimum(STATS["min"], torch.where(valid, v, big).min())
        STATS["max"] = torch.maximum(STATS["max"], torch.where(valid, v, -big).max())
        STATS["n"] += valid.sum()


class _FusedHead(torch.autograd.Function):
    """scale * summed token loss of h @ W^T, in chunks of HEAD_CHUNK tokens, forward and gradients in one pass: logits (one
    product), softmax and loss in fp32 (two passes over the bf16 logits, kernels.common), d loss / d h (one product), and d
    loss / d W (one product) written straight into the head unit's flat gradient. A chunk of a thousand tokens keeps the three
    products at full speed; the 64 that fused heads elsewhere derive from the vocabulary's size ran at a fifth of it. The
    gradients are scaled already, so backward() must start at this loss. d loss / d logits = (softmax - onehot) * (-c_t / T) * scale."""

    @staticmethod
    def forward(ctx, h, W, labels, scale, ref):
        from mantle.engine.gradients import grad_flat  # (both are built on top of this module)
        from mantle.engine.units import units

        u, inv_t = units[-1], LOSS["inv_t"]
        entry = next(((off, k, shape) for name, off, k, shape in u.layout if name == "lm_head.weight"), None)
        gw = None  # a frozen output matrix: no gradient for it
        if entry is not None:
            off, k, shape = entry
            gw = grad_flat(u)[off: off + k].view(shape)  # the head is the first unit of this micro-batch's backward: same ring order on all ranks
        gh = torch.empty_like(h)
        loss = torch.zeros((), dtype=torch.float32, device=h.device)
        for start in range(0, h.shape[0], HEAD_CHUNK):
            hc, lab = h[start: start + HEAD_CHUNK], labels[start: start + HEAD_CHUNK]
            rc = None if ref is None else ref[start: start + HEAD_CHUNK]
            n, fill = hc.shape[0], -hc.shape[0] % HEAD_ROWS
            if fill:  # rows without a target: loss and gradient 0
                hc, lab = F.pad(hc, (0, 0, 0, fill)), F.pad(lab, (0, fill), value=-100)
                rc = None if rc is None else F.pad(rc, (0, fill))
            valid, idx = lab != -100, lab.clamp_min(0)
            g = hc @ W.t()
            if inv_t != 1.0:
                g.mul_(inv_t)
            m, s, tgt = ce_lse(g, idx)
            logp = tgt - m - s.log()
            v, c, raw = token_terms(logp, rc)
            loss += (v * valid).sum()
            token_stats(raw, valid, logp)
            ce_grad_(g, idx, m, s, c * valid * (-scale * inv_t))
            gh[start: start + n] = (g @ W)[:n]
            if gw is None:
                continue
            if start == 0:
                torch.mm(g.t(), hc, out=gw)
            else:
                gw.addmm_(g.t(), hc)
        if gw is not None:
            u.flat_filled.add(off)
            COUNTS["direct"] += 1
        ctx.save_for_backward(gh)
        return loss * scale

    @staticmethod
    def backward(ctx, grad_output):
        (gh,) = ctx.saved_tensors
        return gh, None, None, None, None


class Head(torch.nn.Module):
    """Final norm + output matrix + scale * summed token loss. ref: per-token reference log-probabilities (pg_k1) or None."""

    def __init__(self, norm, lm_head, head_first=False):
        super().__init__()
        if head_first:  # the parameters' order is the unit's layout: a tied head starts at offset 0, as the embedding
            self.lm_head, self.norm = lm_head, norm
        else:
            self.norm, self.lm_head = norm, lm_head

    def forward(self, h, labels, scale, ref=None):
        h = FAMILY.final_norm(self.norm, h).view(-1, h.shape[-1])
        if torch.is_grad_enabled() and CUDA:
            return _FusedHead.apply(h, self.lm_head.weight, labels, scale, ref)
        valid, idx = labels != -100, labels.clamp_min(0)[:, None]
        loss = torch.zeros((), dtype=WIDE, device=h.device)
        for start in range(0, h.shape[0], HEAD_CHUNK):  # step.eval_micro (the summed token values only), and training on CPU
            sl = slice(start, start + HEAD_CHUNK)
            lg = (h[sl] @ self.lm_head.weight.t()).to(WIDE) * LOSS["inv_t"]
            logp = torch.log_softmax(lg, dim=-1).gather(1, idx[sl])[:, 0]
            v, c, raw = token_terms(logp.detach(), None if ref is None else ref[sl])
            if torch.is_grad_enabled():
                token_stats(raw, valid[sl], logp.detach())
                loss = loss + ((v + c * (logp - logp.detach())) * valid[sl]).sum()  # value v, gradient c d log p
            else:
                loss += (v * valid[sl]).sum()
        return loss if scale is None else scale * loss
