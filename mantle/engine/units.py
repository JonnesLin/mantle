# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The model as a row of units: the embedding, every layer, the output head. This is all that the rest of the engine knows of it.

A unit's trainable parameters are one flat vector, its frozen ones (LoRA) another. A flat vector is padded, cut into
GROUP_SIZE shards, one per GPU of a group, and every shard into n_groups slices, one per group: a rank holds a shard and
updates one slice of it. Under expert parallelism the experts of a layer are units of their own ("expert"), which are not
streamed: their shards are whole experts, and the tokens come to them (experts.py).
"""
import json
import sys
from pathlib import Path

from mantle import lora as _lora
from mantle.engine.loss import Head
from mantle.engine.machine import my_group, n_groups, place, rank, world
from mantle.engine.settings import CFG, DECAY_1D, FAMILY, GROUP_SIZE, MICRO_TOKENS, WEIGHT_DECAY, knob

# The family's modules on the meta device. Its layers call back into the engine (recomputable, direct_weight_grad, ...).
ENGINE = sys.modules["mantle.engine"]
FAMILY.build(ENGINE)
LORA = _lora.inject(ENGINE, FAMILY, CFG["lora"]) if (CFG.get("lora") or {}).get("r") else None  # adapters on the linear layers; what they are


def trainable(name, key):
    """Whether unit parameter `name` (checkpoint key `key`) is trained."""
    return LORA is None or _lora.is_adapter(name) or _lora.is_saved(key)


ALIGN = world * 128


class Unit:
    def __init__(self, idx, kind, module=None, layer=None, n_min=0, named=None, keys=None):
        """kind: embed, layer, head, or expert (its tensors and their checkpoint keys are given: named, keys). layer: the number
        of the model's layer."""
        self.idx, self.kind, self.module, self.layer = idx, kind, module, layer
        self.layout, self.frozen_layout, off, frozen_off = [], [], 0, 0  # (name, offset, numel, shape)
        key_of = (lambda name: FAMILY.checkpoint_key(kind, layer, name)) if keys is None else dict(zip([n for n, _ in named], keys)).__getitem__
        named = list(module.named_parameters()) if named is None else list(named)
        if LORA is not None:  # the adapters in lora.ORDER: the A of layers reading the same input are neighbours
            named.sort(key=lambda e: _lora.ORDER.get(e[0], ()))
        for name, p in named:
            if trainable(name, key_of(name)):
                self.layout.append((name, off, p.numel(), tuple(p.shape)))
                off += p.numel()
            else:
                self.frozen_layout.append((name, frozen_off, p.numel(), tuple(p.shape)))
                frozen_off += p.numel()
        self.keys = [key_of(name) for name, *_ in self.layout]  # state-dict keys
        self.frozen_keys = [key_of(name) for name, *_ in self.frozen_layout]
        self.names = [e[0] for e in self.layout + self.frozen_layout]  # the order graph._Gather hands the parameters out in
        self.by_off = {off: (k, shape) for _, off, k, shape in self.layout}
        self.n, self.n_frozen = off, frozen_off
        self.n_pad, self.n_frozen_pad = -(-max(off, n_min) // ALIGN) * ALIGN, -(-frozen_off // ALIGN) * ALIGN
        self.shard_len, self.frozen_len = self.n_pad // GROUP_SIZE, self.n_frozen_pad // GROUP_SIZE
        self.slice_len = self.shard_len // n_groups
        self.slice_at = my_group * self.slice_len  # of the slice this rank updates, within the shard
        self.runs = self._decay_runs()
        self.shard_at = self.frozen_at = 0  # of the shards, within the rank's buffers (group.SHARD / FROZEN)
        self.order = None  # an expert unit: which expert each place of the flat vector holds (None: its own number)
        # set by group.py: shard, frozen (views of this rank's buffers), mine (its slice of the shard); by load.py: master, m, v and
        # the gradient's sums: grad (of its slice), grad_twins (of the slices that the twins update)
        # while the step runs
        self.fwd = self.bwd = self.exp = None  # futures of the gathers for the forward, the backward pass, iter_params
        self.buffer = None  # storage pointer of the gathered weights while the unit's forward runs (graph.pack_for)
        self.flat_at = self.flat_seq = self.flat_filled = None  # the flat gradient in the ring: place, number, offsets written
        self.exchange = None  # exchange=micro: future of the event of the latest addition from the twins
        self.grad_final = None  # event: the gradient of this rank's slice is final (summed over all GPUs)
        self.sums_sent = None  # event: the sums of the other slices have left for the twins
        self.speculated = None  # event: the speculative weights are in u.mine
        self.updated = None  # event: the latest update; it has emptied the sums

    def _decay_runs(self):
        """[(from, to, weight decay)] of this rank's slice: one run unless optim.weight_decay > 0 without decay_1d (1-D
        parameters, the norm weights, are then not decayed). The padding joins the last run."""
        g0, runs = place * self.shard_len + self.slice_at, []
        for _, o, k, shape in self.layout:
            a, b = max(o, g0) - g0, min(o + k, g0 + self.slice_len) - g0
            if a < b:
                wd = WEIGHT_DECAY if len(shape) > 1 or DECAY_1D else 0.0
                if runs and runs[-1][2] == wd:
                    runs[-1][1] = b
                else:
                    runs.append([a, b, wd])
        runs = runs or [[0, self.slice_len, 0.0]]
        runs[0][0], runs[-1][1] = 0, self.slice_len
        return [tuple(r) for r in runs]


# ----------------------------------------------------------------------------------------------- tied embeddings
# The input embedding and the output head may be one tensor. The two units stay what they are, each with its own copy of the
# tensor, of AdamW's moments and of the gradient's sums; before a step's update both get the sum of the two gradients
# (update.tie_grads), and from equal weights, equal gradients and equal moments the same kernel makes equal weights. For the
# element-wise sum the two units need the same layout: the tensor at offset 0 and the same padded length (so the same shard
# and slices on every rank). The price is a second copy of the embedding's state; the gain is that nothing else in the engine
# knows about tying.
TIED = FAMILY.tied and LORA is None  # frozen, the two copies stay equal by themselves
if LORA is not None and FAMILY.tied and (_lora.is_saved(FAMILY.checkpoint_key("embed", 0, "weight")) or "lm_head" in _lora.SAVED):
    raise SystemExit("mantle: lora.modules_to_save cannot name the embedding or the output head of a model that "
                     "ties them (PEFT would train a copy apart from the other)")


# ----------------------------------------------------------------------------------------------- weights to the tokens, or tokens to the weights
def _tokens_travel(per_layer):
    """engine.expert_parallel: whether the experts stay on the GPUs that own them (experts.py). auto: whichever is expected to be faster. What
    it saves grows with a layer's expert weights, what it costs with the tokens of a micro-batch (their rows travel on the
    critical path, a gather overlaps the computation). Measured on eight GPUs, full fine-tuning: with 805M expert parameters per
    layer +31% at 5,500 tokens per micro-batch and +18% at 20,000; with 604M +12% at 5,500, -9% at 17,000, -14% at 23,000. So
    always for large layers, for smaller ones only if few tokens share them (micro_tokens=auto fills the memory: they do not).
    Not for LoRA (-2%: frozen experts have no gradient to reduce). A resumed run does what its checkpoint was written with."""
    if GROUP_SIZE == 1:
        return False
    if knob("expert_parallel") != "auto":
        return knob("expert_parallel") == "on"
    if CFG.get("resume_dir"):
        return any(u["kind"] == "expert" for u in json.loads((Path(CFG["resume_dir"]) / "meta.json").read_text())["units"])
    return LORA is None and (per_layer >= 7e8 or 0 < MICRO_TOKENS <= per_layer / 6e4)


def _expert_layers():
    """[(layer, path of its experts module, the module, gate_up_proj, down_proj, experts per token)]: the layers with routed experts,
    the 3-D parameters gate_up_proj and down_proj of one module."""
    res = []
    for i, layer in enumerate(FAMILY.layers):
        for path, mod in list(layer.named_modules()):
            gu, dn = mod._parameters.get("gate_up_proj"), mod._parameters.get("down_proj")
            if gu is not None and dn is not None and gu.dim() == 3 and dn.dim() == 3:
                gate = getattr(layer.get_submodule(path.rpartition(".")[0]), "gate", None) if "." in path else None
                res.append((i, path, mod, gu, dn, getattr(gate, "top_k", None)))
    return res


EXPERT_LAYERS = _expert_layers()
if not _tokens_travel(max((gu.numel() + dn.numel() for *_, gu, dn, _ in EXPERT_LAYERS), default=0)):
    EXPERT_LAYERS = []
# a shard has to be whole experts, without padding
_bad = [(i, gu, dn) for i, _, _, gu, dn, k in EXPERT_LAYERS if gu.shape[0] % GROUP_SIZE or gu.numel() % ALIGN or dn.numel() % ALIGN or not k]
if _bad:
    if rank == 0:
        print(f"expert parallelism: off, the experts of layer {_bad[0][0]} ({tuple(_bad[0][1].shape)}, {tuple(_bad[0][2].shape)}) do not split "
              f"into {GROUP_SIZE} whole shards of a multiple of {ALIGN} elements", flush=True)
    EXPERT_LAYERS = []
for _, _, _mod, *_ in EXPERT_LAYERS:  # no longer the layer's
    del _mod._parameters["gate_up_proj"], _mod._parameters["down_proj"]

# ----------------------------------------------------------------------------------------------- the row
_head = Head(FAMILY.norm, FAMILY.lm_head, head_first=TIED)
units = [Unit(0, "embed", FAMILY.embed, n_min=sum(p.numel() for p in _head.parameters()) if TIED else 0)]
units += [Unit(i + 1, "layer", layer, layer=i) for i, layer in enumerate(FAMILY.layers)]
units.append(Unit(len(units), "head", _head))
N_UNITS = len(units)  # the units the model is streamed through
EXPERT_UNITS = []  # two per entry of EXPERT_LAYERS (idx from N_UNITS on)
for _i, _path, _, _gu, _dn, _ in EXPERT_LAYERS:
    for _leaf, _p in (("gate_up_proj", _gu), ("down_proj", _dn)):
        EXPERT_UNITS.append(Unit(N_UNITS + len(EXPERT_UNITS), "expert", layer=_i, named=[(_leaf, _p)],
                                 keys=[FAMILY.checkpoint_key("layer", _i, f"{_path}.{_leaf}")]))
        assert EXPERT_UNITS[-1].n_pad in (0, _p.numel()) and EXPERT_UNITS[-1].n_frozen_pad in (0, _p.numel())
ALL = units + EXPERT_UNITS
TIED_LEN = 0  # of this rank's slice (the same range in both units) the part that lies in the tied tensor
if TIED:
    assert units[0].layout[0][1:3] == units[-1].layout[0][1:3] and units[0].n_pad == units[-1].n_pad, "tied layout"
    TIED_LEN = max(0, min(units[0].layout[0][2] - (place * units[0].shard_len + units[0].slice_at), units[0].slice_len))
SHARD_LEN = FROZEN_LEN = 0
for _u in ALL:
    _u.shard_at, _u.frozen_at = SHARD_LEN, FROZEN_LEN
    SHARD_LEN += _u.shard_len
    FROZEN_LEN += _u.frozen_len
# The units with trainable parameters: only these have gradients and updates. In forward order, a layer's experts
# behind it: the next step's forward needs them that early.
TRAINED = [v for u in units for v in [u] + [x for x in EXPERT_UNITS if u.kind == "layer" and x.layer == u.layer] if v.n]
# Layers without trainable parameters may only sit below the first trained layer, on top of a frozen embedding
# (lora.layers): nothing is differentiated through them, so they run without a graph (graph.run_unit) and their weights are
# never gathered for a backward pass. FIRST_BACKWARD: the lowest unit the backward pass reaches.
FIRST_BACKWARD = 1 if units[0].n else min((u.idx for u in units if u.kind == "layer" and u.n), default=N_UNITS)
if not TRAINED or not all(u.n for u in units if u.kind == "layer" and u.idx >= FIRST_BACKWARD):
    raise SystemExit("mantle: layers without trainable parameters must be the lowest ones, above a frozen "
                     "embedding (lora.layers with a trained embedding, or nothing to train)")
