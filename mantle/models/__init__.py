# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The models. The engine streams any model that can be cut into a row of units; what it asks of a family:

    build(rt)                      its modules on the meta device: .embed, .layers (a list), .norm, .lm_head
    row(rt, lens)                  what its layers have to know about a packed row of conversations of these lengths
    forward(run, units, ids, row, head)   embedding, layers, head, each called as run(unit, ...)
    final_norm(norm, h)            the norm in front of the output head
    checkpoint_key(kind, i, name)  a parameter's name in the checkpoint: of the embedding, of layer i, of the head
    tied                           whether the input embedding and the output matrix are one tensor
    flops_per_token(mean_len)      of a training step, and the parameters in matrix products (utilisation, planning)
    backward_flops_below(i, mean_len)     what of it the backward pass through the layers below i costs
    act_bytes_per_token(recompute)        what a token keeps for the backward pass (engine.micro_tokens = auto)

`rt` is the engine (mantle/engine/__init__.py lists what a model may use of it). A layer is written with rt.linear for its matrix
products, so that their weight gradients are written where the reduction reads them, and offers what one cheap kernel can
compute again to rt.recomputable.

There is one family, the pre-norm decoder (decoder.py). Another one is a module with MODEL_TYPES and a class of this interface
in FAMILIES.
"""
import json
from pathlib import Path

from mantle.models import decoder

FAMILIES = {name: decoder.Decoder for name in decoder.MODEL_TYPES}  # config.json's model_type -> the class


def family(model):
    """The model of a configuration's `model` section."""
    path = Path(model["path"]) / "config.json"
    if not path.exists():
        raise SystemExit(f"mantle: {path} does not exist")
    kind = json.loads(path.read_text()).get("model_type")
    if kind not in FAMILIES:
        raise SystemExit(f"mantle: no model family for model_type {kind!r} ({path}); there are {', '.join(FAMILIES)}")
    return FAMILIES[kind](model)
