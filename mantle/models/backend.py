# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""What the layers run on, chosen once, when the model is built (engine.kernels).

Every elementwise piece of a layer exists three times: as PyTorch operators in transformers' order, differentiated by autograd
(the *_ref functions; engine.kernels = torch); as a Triton kernel with a hand-written backward pass (mantle/kernels, triton);
and that kernel's formulas as PyTorch operators (kernels/operators.py, manual), with which the CPU tests check the backward
formulas and their wiring. The matrix products are the same in all of them.
"""
from types import SimpleNamespace

on = SimpleNamespace(
    rt=None,  # the engine
    layer=None,  # norms, rotary embedding, gate, SwiGLU: kernels.decoder or operators; None: the reference operators
    delta=None,  # the Gated DeltaNet's: kernels.delta_net or operators; None: the reference
    experts=None,  # a mixture of experts' products and bookkeeping: kernels.moe or operators
    lora=None,  # an adapted MLP's kernels with the low-rank terms inside: kernels.lora or operators; None: separate products
    flash=None,  # flash_attn_varlen_func; None: scaled_dot_product_attention under a mask
)


def choose(rt, shape):
    which = rt.knob("kernels")
    if which == "auto":
        which = "triton" if rt.CUDA else "torch"
    from mantle.kernels import operators

    on.rt, on.experts = rt, operators
    on.layer = on.delta = on.lora = None if which == "torch" else operators
    if which == "triton":
        from mantle.kernels import decoder, lora

        if shape.hidden > decoder.MAX_COLS:
            raise SystemExit(f"mantle: the norm kernels take hidden sizes of up to {decoder.MAX_COLS}, this model's is {shape.hidden}: engine.kernels=torch")
        on.layer, on.lora = decoder, lora
        if shape.delta_layers:
            from mantle.kernels import delta_net

            delta_net.check(shape.delta)
            on.delta = delta_net
        if shape.moe_layers:
            from mantle.kernels import moe

            on.experts = moe
    if not (rt.CFG.get("lora") or {}).get("r") or not rt.knob("lora_fused_mlp"):
        on.lora = None
    on.flash = None
    if rt.CUDA:
        try:
            from flash_attn import flash_attn_varlen_func

            on.flash = flash_attn_varlen_func
        except ImportError:
            if rt.rank == 0:
                print("flash-attn is not installed: attention through a (tokens x tokens) mask", flush=True)
