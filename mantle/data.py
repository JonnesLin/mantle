# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Training data: the token store, every step's batch, and the process that plans the micro-batches.

A token store is a directory (`mantle prepare` writes one):

    ids.npy    int32, the tokens of all conversations, end to end
    lens.npy   tokens per conversation
    mask.npy   optional, uint8 per token: 1 for a training target (assistant turns, say); without it every token but a
               conversation's first is one
    ref.npy    optional, float32 per token: a teacher's log-probability of this token given those before it (loss.mode = pg_k1)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from mantle.launch import ROOT


class TokenStore:
    def __init__(self, spec, max_len=0):
        """spec: a directory, or {"ids": file, "lens": file[, "mask": file][, "ref": file]}. Conversations longer than max_len (> 0) are cut
        off."""
        if not isinstance(spec, dict):
            spec = {name: Path(spec) / f"{name}.npy" for name in ("ids", "lens", "mask", "ref")}
            spec = {name: f for name, f in spec.items() if name in ("ids", "lens") or f.exists()}
        load = lambda name: np.load(spec[name], mmap_mode="r") if spec.get(name) else None
        self.ids, self.mask, self.ref, lens = load("ids"), load("mask"), load("ref"), np.asarray(load("lens")).astype(np.int64)
        for name in ("mask", "ref"):
            assert getattr(self, name) is None or getattr(self, name).shape == self.ids.shape, f"{name}.npy must have one entry per token"
        self.offs = np.concatenate([[0], np.cumsum(lens)])
        assert self.offs[-1] == len(self.ids), "lens.npy does not add up to the tokens of ids.npy"
        self.lens = np.minimum(lens, max_len) if max_len else lens.copy()
        self.n, self.truncated = len(lens), int((self.lens < lens).sum())
        if self.mask is None:
            self.targets = np.maximum(self.lens - 1, 0)
        else:  # targets of a conversation: mask[1: len]
            c = np.concatenate([[0], np.cumsum(np.asarray(self.mask, dtype=np.int64))])
            begin, end = self.offs[:-1], self.offs[:-1] + self.lens
            self.targets = c[end] - c[np.minimum(begin + 1, end)]

    def check_vocabulary(self, size):
        """Stop if the tokens cannot be this model's. The first million show it: a chat template's special tokens are the tokenizer's last."""
        top = int(np.max(self.ids[:1 << 20], initial=0))
        if top >= size:
            raise SystemExit(f"data: the token store holds token {top}, but the model's vocabulary has {size} entries: prepare the data with this model's tokenizer")

    def seq(self, d):
        """(token ids, labels) of conversation d, int64: labels[i] is the token at i + 1 if that is a target, else -100."""
        o, n = int(self.offs[d]), int(self.lens[d])
        ids = np.asarray(self.ids[o: o + n], dtype=np.int64)
        labels = np.full(n, -100, dtype=np.int64)
        labels[:-1] = ids[1:]
        if self.mask is not None:
            labels[:-1][np.asarray(self.mask[o + 1: o + n]) == 0] = -100
        return ids, labels

    def refs(self, d):
        """The reference log-probabilities, aligned with seq(d)'s labels: entry i belongs to the token at i + 1."""
        o, n = int(self.offs[d]), int(self.lens[d])
        out = np.zeros(n, dtype=np.float32)
        out[:-1] = self.ref[o + 1: o + n]
        return out


class Batches:
    """The conversations of every step: a seeded permutation per epoch, cut into batches (an epoch's tail is dropped). A function of
    (seed, step), so a resumed run goes on with the same sequence."""

    def __init__(self, n_docs, batch_docs, seed):
        self.n, self.size, self.seed = n_docs, batch_docs, seed
        self.per_epoch = n_docs // batch_docs
        if not self.per_epoch:
            raise SystemExit(f"data: {n_docs} conversations are fewer than one batch of {batch_docs}")
        self._order = {}

    def at(self, step):
        """Of step `step` (from 1)."""
        e, s = divmod(step - 1, self.per_epoch)
        if e not in self._order:
            for old in [k for k in self._order if k < e - 1]:
                del self._order[old]
            self._order[e] = np.random.default_rng(self.seed + e).permutation(self.n)
        return self._order[e][s * self.size:(s + 1) * self.size].tolist()


class Planner:
    """The plans of the coming steps, from a helper process (planning.serve). request() is cheap; get() waits until that step's plan has
    arrived. Steps are requested in the order in which they are fetched."""

    def __init__(self, world, group_size, cap, square):
        self.args = dict(world=world, group_size=group_size, cap=cap, square=square)
        self.proc = subprocess.Popen([sys.executable, "-m", "mantle.planning"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env=dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")))
        self.pending, self.done = [], {}

    def request(self, step, docs, lens):
        if step in self.done or step in self.pending:
            return
        self.proc.stdin.write(json.dumps(dict(self.args, id=step, seed=step, docs=list(docs), lens=[int(x) for x in lens])) + "\n")
        self.proc.stdin.flush()
        self.pending.append(step)

    def get(self, step):
        """plans[rank][micro-batch] = conversations."""
        while step not in self.done:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"the planner process ended (exit code {self.proc.poll()})")
            reply = json.loads(line)
            self.pending.remove(reply["id"])
            self.done[reply["id"]] = reply["plan"]
        return self.done.pop(step)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
