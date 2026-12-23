# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The memory of the activations: how many tokens fit, and one block to put them in."""
import gc
import time

import torch
import torch.distributed as dist

from mantle.engine import experts
from mantle.engine.machine import STATE, dev, rank
from mantle.engine.settings import CUDA, FAMILY, MICRO_TOKENS, RECOMPUTE, knob
from mantle.engine.units import EXPERT_UNITS

# After the first step (every lazy allocation has happened by then: cuBLAS handles, kernel modules, the peers' contexts on this
# device) the allocator's cache is emptied and the rest of the device's memory is taken as one block and handed back to the
# caching allocator. The activations of every micro-batch are then carved out of this one cached block and merge back into it
# when the backward has freed them. Without it the allocator grows by need, each large block is its own cudaMalloc, blocks of
# different micro-batch sizes never merge, and near the device's limit every step unmaps and remaps gigabytes.
# What is left outside the block: 1.25 x the small pool's peak of the first step plus arena_margin_gb. (Not at start-up: buffers
# that stay for good would be cut out of it in the first step.)
ARENA = CUDA and knob("arena")


def make_arena():
    gc.collect()  # the first step's graph, should cycles keep parts of it
    torch.cuda.synchronize()
    small = torch.cuda.memory_stats().get("reserved_bytes.small_pool.peak", 0)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    n = free - int(1.25 * small) - int(knob("arena_margin_gb") * 2 ** 30)
    t = time.time()
    torch.empty(n, dtype=torch.uint8, device=dev)  # freed at once: stays cached
    if rank == 0:
        print(f"arena {n / 1e9:.1f} GB in {time.time() - t:.1f}s (small pool peak {small / 1e9:.2f} GB, device free "
              f"{free / 1e9:.1f} GB); allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB, reserved "
              f"{torch.cuda.memory_reserved() / 1e9:.1f} GB", flush=True)


def resolve_micro():
    """The tokens per micro-batch (STATE["cap"]), and with them the buffers that depend on it. micro_tokens=auto: from the device
    memory that is free once the weights, the optimizer state and the buffers are in place (the smallest over the ranks) and
    what a token keeps for the backward pass. 5 GB are left to what the first step allocates for good (weights and gradients in
    flight, the libraries), and 8% of the rest stay free."""
    cap = MICRO_TOKENS or 5500  # (auto on CPU)
    if not MICRO_TOKENS and CUDA:
        torch.cuda.synchronize()
        free = torch.tensor(float(torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()), device=dev)
        dist.all_reduce(free, op=dist.ReduceOp.MIN)
        per = FAMILY.act_bytes_per_token(RECOMPUTE)
        if EXPERT_UNITS:
            per += experts.bytes_per_token()
        cap = int(max(1024, min(65536, (float(free) - 5e9) * 0.92 / per))) // 256 * 256
        if rank == 0:
            print(f"micro_tokens auto: {cap} ({float(free) / 1e9:.1f} GB free per GPU after loading, about {per / 1e6:.1f} MB "
                  f"kept per token)", flush=True)
    STATE["cap"] = cap
    if EXPERT_UNITS:
        experts.init_lanes(cap)
    return cap
