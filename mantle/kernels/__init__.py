# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The GPU code written here: one kernel wherever PyTorch would make several passes over the same memory.

A training step's work is its matrix products, and those are the vendor library's. All else is reading activations, gradients or
weights from memory to do a few operations on each element, and each such pass costs what the memory's bandwidth makes it cost.
So between two products there is one kernel, not one per operation.

    common      AdamW, the loss, sums of gradients, small transfers from and to the host
    decoder     norms, rotary embedding, gate, SwiGLU
    delta_net   the Gated DeltaNet's convolution, delta rule and gated norm
    moe         routing, the experts' activation and sums, expert parallelism's bookkeeping
    lora        a SwiGLU MLP with the adapters' low-rank terms inside
    operators   what all of them compute, in PyTorch operators

tests/gpu checks every kernel against the operators or autograd in float64, sees that a planted error is noticed, and times them.
"""
