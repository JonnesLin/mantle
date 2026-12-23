# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Small tensors between host and GPU, by kernels that read and write pinned host memory.

Not by copies: a copy, however small, queues at the copy engine behind the transfers between the groups, gigabytes of new
weights at the start of a step. The upload of a step's token ids then waits for the whole refresh, and the GPU with it.
"""
from collections import deque

import torch

from mantle.engine.machine import dev, event, hold
from mantle.engine.settings import CUDA

if CUDA:
    from mantle.kernels.common import from_host, to_host


class _Staging:
    """A ring of pinned memory. (Pinning each tensor by itself now and then allocates pinned memory, and what is launched after
    that does not overlap with anything launched before: CUDA programming guide, implicit synchronization.)"""

    def __init__(self, nbytes=64 << 20):
        self.buf, self.pos, self.live = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True), 0, deque()

    def upload(self, t):
        t = t.contiguous()
        n, res = t.numel() * t.element_size(), torch.empty(t.shape, dtype=t.dtype, device=dev)
        if n > self.buf.numel() // 8:  # not small
            return res.copy_(t.pin_memory(), non_blocking=True)
        start = self.pos if self.pos + n <= self.buf.numel() else 0
        self.pos = end = start + -(-n // 256) * 256
        while self.live and (len(self.live) > 512 or any(a < end and start < b for a, b, _ in self.live)):
            hold(self.live.popleft()[2])  # oldest first: long done, but for a ring that is too small
        slot = self.buf[start: start + n].view(t.dtype).view(t.shape)
        slot.copy_(t)
        from_host(res, slot)
        self.live.append((start, end, event()))
        return res


_RING = _Staging() if CUDA else None
_BACK = torch.empty(16, dtype=torch.float64, pin_memory=CUDA)


def upload(t):
    """A host tensor on this rank's device."""
    return _RING.upload(t) if CUDA else t


def read_back(ts):
    """0-d device tensors as Python floats, with one wait for all of them."""
    if not CUDA:
        return [float(t) for t in ts]
    to_host(_BACK[: len(ts)], torch.stack([t.to(torch.float64) for t in ts]))
    hold(event())
    return _BACK[: len(ts)].tolist()
