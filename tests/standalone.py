# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The model side without an engine: every unit runs on its own parameters, in one process, and gradients come from autograd."""
import types

import torch
import torch.nn.functional as F
from lab import hf_model

from mantle import knobs, models


class Standalone:
    CUDA, DTYPE, WIDE, dev, rank, RECOMPUTE = False, torch.float64, torch.float64, torch.device("cpu"), 0, 2

    def __init__(self, path, weights, kernels="torch"):
        self.CFG, self.kernels, self.offers = {}, kernels, []
        self.family = models.family({"path": str(path)})
        self.family.build(self)
        f = self.family
        self.units = [types.SimpleNamespace(kind="embed", module=f.embed, layer=0)]
        self.units += [types.SimpleNamespace(kind="layer", module=m, layer=i) for i, m in enumerate(f.layers)]
        self.units.append(types.SimpleNamespace(kind="head", module=torch.nn.ModuleDict({"norm": f.norm, "lm_head": f.lm_head}), layer=None))
        self.params = {}
        for u in self.units:
            u.names = {n: f.checkpoint_key(u.kind, u.layer, n) for n, _ in u.module.named_parameters()}
            for n, p in u.module.named_parameters():
                w = weights[u.names[n]]
                assert w.shape == p.shape, (n, w.shape, p.shape)
                self.params.setdefault(u.names[n], w.clone().requires_grad_())

    # what a model may use of the engine
    def knob(self, name):
        return self.kernels if name == "kernels" else knobs.KNOBS[name].default

    def upload(self, t):
        return t

    def linear(self, x, w, bias=None):
        return F.linear(x, w, bias)

    def direct_dst(self, w):
        return None

    def recomputable(self, ys, fn, srcs, weights=(), extra=()):
        self.offers.append((ys, fn, srcs, weights, extra))

    # the forward pass
    def _run(self, u, *args):
        p = {n: self.params[key] for n, key in u.names.items()}
        if u.kind == "head":
            norm = types.SimpleNamespace(weight=p["norm.weight"], eps=self.family.norm.eps, centred=self.family.norm.centred)
            return self.family.final_norm(norm, args[0])[0] @ p["lm_head.weight"].t()
        return torch.func.functional_call(u.module, p, args)

    def logits(self, conversations):
        """Of a packed row: (tokens, vocabulary)."""
        ids = torch.cat(conversations)[None]
        return self.family.forward(self._run, self.units, ids, self.family.row(self, [len(c) for c in conversations]), ())


def reference(path, weights, conversations, probe):
    """(logits, gradients of (logits * probe).sum()) of transformers' model, one conversation at a time."""
    m = hf_model(path)
    m.load_state_dict(weights, strict=False)
    logits = torch.cat([m(input_ids=c[None]).logits[0] for c in conversations])
    (logits * probe).sum().backward()
    return logits.detach(), {n: p.grad for n, p in m.named_parameters()}
