# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The engine in child processes of a trainer that hands it micro-batches (sidecar.py)."""
import socket
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from lab import OPT, STEPS, labels_of, same_bits

from mantle import checkpoint, data, launch, planning, schedule, sidecar


class Workers:
    """`n` parents in one process, each with its own child."""

    def __init__(self, lab, name, out, *over, n=4):
        cfg, _ = launch.resolve(lab.command(name, out)[4], [f"out={lab.tmp / out}", f"launch.procs={n}", "engine.group_size=2", *over])
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        tag = uuid.uuid4().hex[:12]
        self.clients = [sidecar.Client(cfg, r, n, port, tag) for r in range(n)]
        self.pool = ThreadPoolExecutor(n)
        self.info = self.all(lambda c: c.wait_ready())

    def all(self, fn):
        return list(self.pool.map(fn, self.clients))

    def close(self):
        self.all(lambda c: c.close())
        assert all(c.proc.wait(timeout=30) == 0 for c in self.clients)


def steps(lab, workers, first, last):
    """The training of the other tests, with the caller doing what trainer.py does."""
    docs, batches, n = lab.docs["train"], data.Batches(48, 16, 1), len(workers.clients)
    lens = {d: len(ids) for d, (ids, _, _) in enumerate(docs)}
    for step in range(first, last + 1):
        plans = planning.plan(batches.at(step), lens, n, 2, 64, seed=step)
        targets = sum(int((labels_of(*docs[d][:2])[1] != -100).sum()) for d in batches.at(step))

        def one(c):
            micros = []
            for cell in plans[c.rank]:
                pairs = [labels_of(*docs[d][:2]) for d in cell or [0]]
                micros.append(([a for a, _ in pairs], [b if cell else torch.full_like(b, -100) for _, b in pairs], float(bool(cell))))
            c.step_begin(step, schedule.lr_at(step, OPT, STEPS))
            c.step_micros(micros, targets)
            return c.step_end(step < last, 0)
        records = workers.all(one)
        assert len({r["loss"] for r in records}) == 1 and records[0]["targets"] == targets
    workers.all(lambda c: c.finish(last))


def test_training_through_child_processes(lab):
    w = Workers(lab, "qwen3_5_moe", "side", "engine.expert_parallel=on")
    try:
        assert all(i == {"start_step": 0, "micro_tokens": 64, "cuda": False, "device": None, "lora": None} for i in w.info)
        steps(lab, w, 1, 3)
        path = str(checkpoint.step_dir(lab.tmp / "side" / "checkpoints", 3))
        assert sum(w.all(lambda c: c.save_state(path, 3))) == w.clients[0].state_bytes()
        # a caller's inference: not the same number of forward passes on every rank
        ids, labels = labels_of(*lab.docs["val"][0][:2])
        values = {float(w.clients[1].eval_micro([ids], [labels])) for _ in range(2)}
        assert len(values) == 1
        steps(lab, w, 4, STEPS)
        handed = w.all(lambda c: dict(c.iter_params()))
        assert all(same_bits(h, handed[0]) for h in handed)
        lab.same_training("qwen3_5_moe", handed[0])
        with pytest.raises(RuntimeError, match="(?s)rank 2:.*no attribute"):
            w.clients[2].no_such_command()
    finally:
        w.close()
    w = Workers(lab, "qwen3_5_moe", "side", f"resume={path}")
    try:
        assert all(i["start_step"] == 3 for i in w.info)
        steps(lab, w, 4, STEPS)
        assert same_bits(dict(w.clients[0].iter_params()), handed[0])
    finally:
        w.close()


def test_a_child_that_cannot_start(lab):
    w = [sidecar.Client({"out": "x"}, 0, 1, 1, "none")]
    with pytest.raises(RuntimeError, match="KeyError"):
        w[0].wait_ready()
    w[0].close()
