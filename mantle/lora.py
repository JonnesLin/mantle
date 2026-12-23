# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""LoRA: the base model frozen, a low-rank update B A trained on top of chosen linear layers.

    y = x W^T (+ bias) + scale * (x A^T) B^T        A (r, in), B (out, r), scale = alpha / r (rslora: alpha / sqrt(r))

In the engine a unit's parameters are two flat vectors: the frozen ones (bf16, sharded over the group and gathered like any
weights, but with no master copy, no optimizer state, no gradient) and the trainable ones, here A and B of every adapted layer. No
gradient of W is computed: two of the six products per frozen weight and token are gone.

The rank-r products are cheap in FLOPs but not free: each is a pass over an activation-sized tensor. So the adapted layers that read
the same input (q, k, v; gate, up; a Gated DeltaNet's four projections) are one autograd Function, the group (_LoraGroup), that
makes as few passes as it can:

    forward    x A_all^T once for the group (A_all: the members' A stacked, n r rows); per member the rank-r product is written
               first and the product x W^T accumulates onto it, so it is no pass of its own over y
    backward   g_i B_i per member; the input gradient starts as (scale g B) A_all, one product for the group, and the products
               g_i W_i accumulate onto it; d A_all = (scale g B)^T x is one product, written straight into the unit's flat
               gradient (the members' A are neighbours there: ORDER); d B_i = g_i^T (scale x A_i^T) one per member

With adapters on all three projections of an MLP, the low-rank terms on its (tokens, inter) tensors get no passes of their own at
all: the MLP is one Function (_LoraSwiGLU) whose elementwise kernels compute them in registers (kernels/lora.py).

The configuration's `lora` section is described in config.py. Names and files are PEFT's (checkpoint.export_adapter).
"""
import json
import math
import zlib
from pathlib import Path

import torch

from mantle.models.backend import on
from mantle.models.layers import Linear, wide

PREFIX = "base_model.model."  # of a tensor's name in a PEFT adapter file
MAG = ".lora_magnitude_vector"  # DoRA's magnitude: a parameter of the layer, without ".weight"

# Linear layers of one parent module that read the same tensor. A layer in none of these, or called with another tensor than its
# group's first member, is a group of its own.
GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
ORDER = {}  # adapter parameter (its name in a unit) -> sort key of the unit's layout: a group's A are neighbours
SAVED = ()  # lora.modules_to_save: names of the modules trained in full
DROPOUT = {"p": 0.0, "seed": 0}
DORA = {"on": False, "base2": {}}  # base2: (unit, layer) -> the frozen weight's squared row norms


# ----------------------------------------------------------------------------------------------- the products
def _stacked(ts):
    """The 2-D tensors ts as one, rows stacked: a view when they are neighbours in one buffer, else a copy."""
    t0 = ts[0]
    if len(ts) == 1:
        return t0
    if t0.is_contiguous() and all(t.shape == t0.shape and t.is_contiguous() and t.untyped_storage().data_ptr() == t0.untyped_storage().data_ptr()
                                  and t.storage_offset() == t0.storage_offset() + i * t0.numel() for i, t in enumerate(ts)):  # fmt: skip
        return t0.as_strided((len(ts) * t0.shape[0], t0.shape[1]), (t0.shape[1], 1), t0.storage_offset())
    return torch.cat(ts)


def _rows(t):
    return t.reshape(-1, t.shape[-1])


def _adapted(x, xa, W, B, bias, scale):
    """x W^T + scale xa B^T [+ bias], the small product first."""
    y = x.new_empty(x.shape[0], W.shape[0])
    y.addmm_(xa, B.t(), beta=0, alpha=scale)  # beta 0: what y held is ignored
    y.addmm_(x, W.t())
    if bias is not None:
        y += bias
    return y


def _grad(weight, a, b, scale):
    """The gradient scale a b of an adapter's matrix: None when it went straight into the unit's flat gradient."""
    return None if on.rt.direct_weight_grad(weight, a, b, scale) else (a @ b) * scale


class _LoraGroup(torch.autograd.Function):
    """(x, W_1.., bias_1.., A_1.., B_1..) -> (y_1, ..). W and the biases are frozen."""

    @staticmethod
    def forward(ctx, x, scale, n, *params):
        Ws, biases, As, Bs = (params[i * n: (i + 1) * n] for i in range(4))
        r, x2 = As[0].shape[0], _rows(x)
        xa = x2 @ _stacked(As).t()  # (tokens, n r)
        ctx.save_for_backward(x, *Ws, *As, *Bs)
        ctx.scale, ctx.n, ctx.xa = scale, n, xa
        ctx.set_materialize_grads(False)
        return tuple(_adapted(x2, xa[:, i * r: (i + 1) * r], Ws[i], Bs[i], biases[i], scale).view(*x.shape[:-1], -1) for i in range(n))

    @staticmethod
    def backward(ctx, *gs):
        n, s, xa, x = ctx.n, ctx.scale, ctx.xa, ctx.saved_tensors[0]
        Ws, As, Bs = (ctx.saved_tensors[1 + i * n: 1 + (i + 1) * n] for i in range(3))
        r, x2, none = As[0].shape[0], _rows(x), (None,) * n
        gs = [None if g is None else _rows(g) for g in gs]
        live = [i for i in range(n) if gs[i] is not None]
        if not live:
            return (None, None, None) + 4 * none
        gb = (x2.new_empty if len(live) == n else x2.new_zeros)(x2.shape[0], n * r)  # [g_1 B_1 | g_2 B_2 | ..]
        for i in live:
            torch.mm(gs[i], Bs[i], out=gb[:, i * r: (i + 1) * r])
        gx = None
        if ctx.needs_input_grad[0]:
            gx = x2.new_empty(x2.shape)
            gx.addmm_(gb, _stacked(As), beta=0, alpha=s)
            for i in live:
                gx.addmm_(gs[i], Ws[i])
            gx = gx.view(x.shape)
        gA = none if on.rt.direct_weight_grad(As[0], gb.t(), x2, s, span=n) else tuple(((gb.t() @ x2) * s).split(r))
        gB = tuple(None if gs[i] is None else _grad(Bs[i], gs[i].t(), xa[:, i * r: (i + 1) * r], s) for i in range(n))
        return (gx, None, None) + none + none + gA + gB


# ----------------------------------------------------------------------------------------------- dropout
def _mask(shape, p, seed, like):
    """Drawn from `seed`: 1 / (1 - p) where a value is kept, 0 where it is dropped."""
    gen = torch.Generator(device=like.device).manual_seed(seed)
    return torch.empty(shape, dtype=like.dtype, device=like.device).bernoulli_(1.0 - p, generator=gen).mul_(1.0 / (1.0 - p))


class _LoraDrop(torch.autograd.Function):
    """One adapted layer with dropout on the adapter's input: y = x W^T [+ bias] + scale ((x * mask) A^T) B^T. The mask is drawn again
    from its seed in the backward pass instead of being kept."""

    @staticmethod
    def forward(ctx, x, scale, p, seed, W, bias, A, B):
        x2 = _rows(x)
        xa = (x2 * _mask(x2.shape, p, seed, x2)) @ A.t()
        ctx.save_for_backward(x, W, A, B)
        ctx.scale, ctx.p, ctx.seed, ctx.xa = scale, p, seed, xa
        return _adapted(x2, xa, W, B, bias, scale).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        x, W, A, B = ctx.saved_tensors
        s, x2, g2 = ctx.scale, _rows(x), _rows(g)
        mask, gb, gx = _mask(x2.shape, ctx.p, ctx.seed, x2), g2 @ B, None
        if ctx.needs_input_grad[0]:
            gx = x2.new_empty(x2.shape)
            gx.addmm_(gb, A, beta=0, alpha=s)
            gx.mul_(mask)
            gx.addmm_(g2, W)
            gx = gx.view(x.shape)
        return gx, None, None, None, None, None, _grad(A, gb.t(), mask.mul_(x2), s), _grad(B, g2.t(), ctx.xa, s)


def _dropping():
    return DROPOUT["p"] > 0 and torch.is_grad_enabled()


def _seed(member):
    """Of a layer's mask in this forward: a function of the run's seed, the step, the micro-batch, the rank, the unit and the layer, so
    that a resumed run draws what the uninterrupted one draws."""
    rt = on.rt
    key = f"{DROPOUT['seed']}/{rt.STATE['step']}/{rt.STATE['micro']}/{rt.rank}/{rt.FORWARD['unit']}/{member.uid}"
    return zlib.crc32(key.encode()) | (zlib.crc32(key[::-1].encode()) << 32)


# ----------------------------------------------------------------------------------------------- DoRA
class _DoraScale(torch.autograd.Function):
    """y = y0 * (m / n) [+ bias] along the last dimension: DoRA's rescaling of an adapted layer's output y0 = x (W + scale B A)^T. m: the
    trained magnitude; n: the row norms of W + scale B A, a constant in the backward pass (section 4.3 of the DoRA paper, and
    PEFT). The output is what the backward pass keeps."""

    @staticmethod
    def forward(ctx, y0, m, n, bias):
        ctx.d = (m.to(n.dtype) / n).to(y0.dtype)
        y = y0 * ctx.d
        if bias is not None:
            y += bias
        ctx.save_for_backward(y, m, *(() if bias is None else (bias,)))
        return y

    @staticmethod
    def backward(ctx, g):
        y, m, *bias = ctx.saved_tensors
        g2, y2, mw = _rows(g), _rows(y), wide(m)
        total = torch.zeros(y2.shape[1], dtype=mw.dtype, device=y.device)
        for a in range(0, y2.shape[0], 2048):  # the sum over the tokens of g * (y - bias), in the wide dtype, in pieces
            yb = wide(y2[a: a + 2048])
            total += (wide(g2[a: a + 2048]) * (yb - wide(bias[0]) if bias else yb)).sum(0)
        gm = torch.where(mw != 0, total / mw, torch.zeros_like(total)).to(m.dtype)  # d y / d m = y0 / n = (y - bias) / m
        return g * ctx.d, gm, None, None


def _dora(member, y0):
    """DoRA's rescaling of member's output y0 (computed without its bias)."""
    W, A, B, s = member.weight, member.lora_A.weight, member.lora_B.weight, member.scale
    with torch.no_grad():
        key = on.rt.FORWARD["unit"], member.uid
        if key not in DORA["base2"]:  # once per layer and rank
            DORA["base2"][key] = torch.cat([wide(W[a: a + 1024]).pow(2).sum(1) for a in range(0, W.shape[0], 1024)])
        Aw, Bw, mag = wide(A), wide(B), wide(member.lora_magnitude_vector)
        # |W + s B A|^2 by rows = |W|^2 + 2 s <W, B A> + s^2 |B A|^2
        n = DORA["base2"][key] + 2 * s * (wide(W @ A.t()) * Bw).sum(1) + s * s * ((Bw @ (Aw @ Aw.t())) * Bw).sum(1)
        n = n.clamp_min(0).sqrt().clamp_min(torch.finfo(Aw.dtype).tiny)
        # The magnitude reaches the forward pass in the weights' dtype (bf16 on GPUs). The norm is rounded the same way, so that a
        # magnitude equal to the norm gives exactly 1: at the start (m = |W|, B = 0) the model is the base model, and near it
        # the two roundings cancel. A norm on a rounding boundary can still land one step away from a magnitude that was
        # computed from the same weights by other arithmetic (from the checkpoint file), and a row scaled by half a percent
        # that feeds one of the residual stream's large channels changes the model visibly: so the norm goes to the
        # magnitude whenever the magnitude is as near to it as the nearest value of the dtype.
        near = wide(n.to(W.dtype))
        n = torch.where((n - mag).abs() <= (n - near).abs() * 1.01 + n * 1e-6, mag, near)
    return _DoraScale.apply(y0, member.lora_magnitude_vector, n, member.bias)


# ----------------------------------------------------------------------------------------------- the layers
_OPEN = []  # groups holding outputs that their members have not asked for yet


class _Group:
    """The adapted layers of one group: the first member called with a tensor computes all members' outputs, the others take theirs."""

    def __init__(self, members):
        self.members, self.x, self.ys = members, None, {}

    def call(self, member, x):
        y = self._call(member, x)
        return _dora(member, y) if DORA["on"] else y

    def _call(self, member, x):
        if _dropping():  # every layer its own mask: no shared products
            return _LoraDrop.apply(x, member.scale, DROPOUT["p"], _seed(member), member.weight, member.bias, member.lora_A.weight, member.lora_B.weight)
        if self.x is x and member in self.ys:
            y = self.ys.pop(member)
            if not self.ys:
                self.x = None
            return y
        if self.ys or len(self.members) == 1:  # a member called with a tensor of its own
            return _apply([member], x)[0]
        ys = _apply(self.members, x)
        self.x, self.ys = x, {m: y for m, y in zip(self.members, ys) if m is not member}
        _OPEN.append(self)
        return ys[self.members.index(member)]


def _apply(members, x):
    return _LoraGroup.apply(x, members[0].scale, len(members), *(m.weight for m in members),
                            *(None if DORA["on"] else m.bias for m in members),  # DoRA: the bias comes after its rescaling
                            *(m.lora_A.weight for m in members), *(m.lora_B.weight for m in members))  # fmt: skip


def flush():
    """After a unit's forward: no group keeps outputs (members that were never called leave theirs behind)."""
    for g in _OPEN:
        g.x, g.ys = None, {}
    _OPEN.clear()


class _Weight(torch.nn.Module):
    def __init__(self, rows, cols, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(rows, cols, dtype=dtype))


class LoraLinear(torch.nn.Linear):
    """A linear layer with its adapter; parameters: weight[, bias] (the base layer's), lora_A.weight, lora_B.weight."""

    def __init__(self, base, r, scale, uid):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None, dtype=base.weight.dtype)
        dtype = base.weight.dtype
        self.lora_A, self.lora_B = _Weight(r, base.in_features, dtype), _Weight(base.out_features, r, dtype)
        if DORA["on"]:
            self.lora_magnitude_vector = torch.nn.Parameter(torch.empty(base.out_features, dtype=dtype))
        self.scale, self.uid = scale, uid  # uid: among the adapted layers of its unit
        self.__dict__["group"] = _Group([self])  # not a submodule

    def forward(self, x):
        return self.group.call(self, x)


# ----------------------------------------------------------------------------------------------- the MLP
class _LoraSwiGLU(torch.autograd.Function):
    """x -> down(silu(gate(x)) * up(x)) with adapters on all three projections, the low-rank terms that touch (tokens, inter) tensors
    computed inside the elementwise kernels K. Kept for the backward pass: x, the two plain projections, x A^T and p Ad^T
    (tokens, 3 r); gate, up and p are rebuilt by the backward kernel in registers."""

    @staticmethod
    def forward(ctx, x, scale, K, round_act, Wg, Wu, Wd, Ag, Au, Ad, Bg, Bu, Bd):
        x2 = _rows(x)
        xa = x2 @ _stacked((Ag, Au)).t()  # (tokens, 2 r)
        gate0, up0 = x2 @ Wg.t(), x2 @ Wu.t()
        p, xad = K.swiglu_forward(gate0, up0, xa, Bg, Bu, Ad, scale, round_act)
        ctx.save_for_backward(x, gate0, up0, Wg, Wu, Wd, Ag, Au, Ad, Bg, Bu, Bd)
        ctx.args = scale, K, round_act, xa, xad
        return _adapted(p, xad, Wd, Bd, None, scale).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        x, gate0, up0, Wg, Wu, Wd, Ag, Au, Ad, Bg, Bu, Bd = ctx.saved_tensors
        s, K, round_act, xa, xad = ctx.args
        r, x2, g2 = Ag.shape[0], _rows(x), _rows(g)
        dsts = [on.rt.direct_dst(w) for w in (Bg, Bu, Ad)]
        grads = [torch.empty_like(w) if d is None else d for w, d in zip((Bg, Bu, Ad), dsts)]
        ggate, gup = K.swiglu_backward(gate0, up0, g2 @ Wd, xa, g2 @ Bd, Bg, Bu, Ad, s, round_act, *grads)
        gBg, gBu, gAd = (t if d is None else None for t, d in zip(grads, dsts))
        gb = x2.new_empty(x2.shape[0], 2 * r)  # [dgate Bg | dup Bu]
        torch.mm(ggate, Bg, out=gb[:, :r])
        torch.mm(gup, Bu, out=gb[:, r:])
        gx = None
        if ctx.needs_input_grad[0]:
            gx = x2.new_empty(x2.shape)
            gx.addmm_(gb, _stacked((Ag, Au)), beta=0, alpha=s)
            gx.addmm_(ggate, Wg)
            gx.addmm_(gup, Wu)
            gx = gx.view(x.shape)
        del ggate, gup
        gAg, gAu = (None, None) if on.rt.direct_weight_grad(Ag, gb.t(), x2, s, span=2) else ((gb.t() @ x2) * s).split(r)
        return gx, None, None, None, None, None, None, gAg, gAu, gAd, gBg, gBu, _grad(Bd, g2.t(), xad, s)


def fused_mlp(mlp, x, K, round_act):
    """The output of an MLP module as one Function when all three projections are adapted and nothing stands in the way (biases, dropout,
    DoRA); else None: the caller goes through the layers."""
    g, u, d = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    if _dropping() or DORA["on"] or any(type(m) is not LoraLinear or m.bias is not None for m in (g, u, d)):
        return None
    return _LoraSwiGLU.apply(x, g.scale, K, round_act, g.weight, u.weight, d.weight, g.lora_A.weight, u.lora_A.weight, d.lora_A.weight,
                             g.lora_B.weight, u.lora_B.weight, d.lora_B.weight)  # fmt: skip


# ----------------------------------------------------------------------------------------------- putting them into a model
def is_adapter(name):
    """Whether a parameter (by its name in a unit or its checkpoint key) belongs to an adapter."""
    return name.endswith((".lora_A.weight", ".lora_B.weight", MAG))


def is_saved(key, names=None):
    """Whether a parameter (by its checkpoint key) belongs to a module that is trained in full. As PEFT matches modules_to_save: every
    module whose name is one of them or ends in '.' + one of them."""
    path = key.rpartition(".")[0]
    return any(path == n or path.endswith("." + n) for n in (SAVED if names is None else names))


def inject(rt, family, cfg):
    """Replace the target linear layers of the model's layers (modules on the meta device) by LoraLinear, in groups. Returns what a
    checkpoint records about the adapters."""
    global SAVED
    SAVED = tuple(cfg["modules_to_save"])
    DROPOUT.update(p=float(cfg["dropout"]), seed=int(cfg["seed"]))
    DORA.update(on=bool(cfg["dora"]), base2={})
    r = int(cfg["r"])
    alpha, rslora, targets = float(cfg["alpha"] or 2 * r), bool(cfg["rslora"]), cfg["targets"] or "all"
    scale = alpha / math.sqrt(r) if rslora else alpha / r
    if isinstance(targets, str) and targets != "all":
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    n_layers = len(family.layers)
    first = 0 if cfg["layers"] == "all" else max(0, n_layers - int(cfg["layers"]))
    found = set()
    with torch.device("meta"):
        for layer in family.layers[first:]:
            made = {}  # parent module's path -> {leaf name: adapted layer}
            for path, mod in list(layer.named_modules()):
                parent, _, leaf = path.rpartition(".")
                if type(mod) is Linear and (targets == "all" or leaf in targets):
                    new = LoraLinear(mod, r, scale, sum(len(m) for m in made.values()))
                    setattr(layer.get_submodule(parent), leaf, new)
                    made.setdefault(parent, {})[leaf] = new
                    found.add(leaf)
            k = 0
            for parent, mods in made.items():
                groups = [[leaf for leaf in names if leaf in mods] for names in GROUPS]
                groups = [g for g in groups if len(g) > 1]
                for g in groups + [[leaf] for leaf in mods if not any(leaf in g for g in groups)]:
                    group = _Group([mods[leaf] for leaf in g])
                    for i, leaf in enumerate(g):
                        mods[leaf].__dict__["group"] = group
                        ORDER[f"{parent}.{leaf}.lora_A.weight"], ORDER[f"{parent}.{leaf}.lora_B.weight"] = (k, 0, i), (k, 1, i)
                    k += 1
    missing = [] if targets == "all" else sorted(set(targets) - found)
    if not found or missing:
        raise SystemExit(f"mantle: lora.targets {missing or targets} match no linear layer of the model's layers")
    both = sorted(found & set(SAVED))
    if both:
        raise SystemExit(f"mantle: {both} are in lora.targets and in lora.modules_to_save: adapted or trained in full?")
    info = {"r": r, "alpha": alpha, "scale": scale, "rslora": rslora, "targets": sorted(found)}
    if SAVED:
        info["modules_to_save"] = list(SAVED)
    if DROPOUT["p"]:
        info["dropout"] = DROPOUT["p"]
    if DORA["on"]:
        info["dora"] = True
    prefix = family.checkpoint_key("layer", 0, "x")[: -len("0.x")]
    if prefix != "model.layers.":  # the language model of a multimodal checkpoint
        info["layers_prefix"] = prefix
    if first:
        info.update(first_layer=first, n_layers=n_layers)
    return info


class Initial:
    """The adapters' starting values: from an adapter directory (lora.init), else PEFT's default initialisation (A uniform in +-1 / sqrt(in),
    B zero), drawn per tensor from a generator seeded by its name, so that every rank builds the same tensors."""

    def __init__(self, cfg, info):
        self.seed, self.given = int(cfg["seed"]), None
        if cfg["init"]:
            from safetensors.torch import load_file

            path = Path(cfg["init"])
            r = json.loads((path / "adapter_config.json").read_text()).get("r")
            if r != info["r"]:
                raise SystemExit(f"mantle: lora.init {path} has r = {r}, the run has r = {info['r']}")
            self.given = load_file(str(path / "adapter_model.safetensors"))

    def has(self, key):
        """Whether tensor `key` starts from here: an adapter's, or one trained in full that the given adapter directory holds (else it
        starts from the base model)."""
        return is_adapter(key) or (self.given is not None and PREFIX + key in self.given)

    def from_base(self, key):
        """Whether `key` is a DoRA magnitude that starts at the base weight's row norms (no adapter directory)."""
        return key.endswith(MAG) and self.given is None

    def flat(self, key, shape):
        """The row-major flattening of tensor `key` (its checkpoint key), float32 or float64."""
        if self.given is not None:
            t = self.given.get(PREFIX + key)
            if t is None or tuple(t.shape) != tuple(shape):
                raise SystemExit(f"mantle: lora.init has no tensor {PREFIX + key} of shape {tuple(shape)}")
            return t.reshape(-1)
        if key.endswith(".lora_B.weight"):
            return torch.zeros(math.prod(shape))
        gen = torch.Generator().manual_seed(zlib.crc32(key.encode()) ^ self.seed)
        return (torch.rand(math.prod(shape), generator=gen, dtype=torch.float64) * 2 - 1).mul_(1.0 / math.sqrt(shape[1])).to(torch.float32)


def adapter_config(info, base):
    """adapter_config.json as PEFT reads it. The targets are the layers' names; when the model's layers are not `model.layers.*` (the
    language model of a multimodal checkpoint, whose other towers have linear layers of the same names) they are one regular
    expression over the full module names instead, with the adapted layers in it."""
    conf = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": str(base) if base else None, "r": info["r"],
            "lora_alpha": info["alpha"], "lora_dropout": info.get("dropout", 0.0), "target_modules": list(info["targets"]), "bias": "none",
            "fan_in_fan_out": False, "use_rslora": info["rslora"], "inference_mode": True, "init_lora_weights": True,
            "modules_to_save": info.get("modules_to_save"), "use_dora": info.get("dora", False)}
    layers = list(range(info["first_layer"], info["n_layers"])) if info.get("first_layer") else None
    if info.get("layers_prefix"):
        import re

        which = f"({'|'.join(map(str, layers))})" if layers else r"\d+"
        conf["target_modules"] = f".*{re.escape(info['layers_prefix'])}{which}" + r"\.(.+\.)?(" + "|".join(map(re.escape, info["targets"])) + ")"
    elif layers:
        conf["layers_to_transform"] = layers
    return conf
