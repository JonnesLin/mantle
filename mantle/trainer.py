# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One rank of a training run: the loop around the engine's steps (data, schedule, evaluation, checkpoints, log).

`mantle train` starts one such process per GPU (launch.py). Every rank runs the same loop on the same configuration and makes the
same decisions; rank 0 writes the logs.
"""
import json
import math
import signal
import time
from pathlib import Path

AHEAD = 3  # steps whose plans are requested from the planner process in advance


class StepLog:
    """<out>/steps.jsonl: a line per optimizer step (step, t_end, seconds since the line before, tokens, ...) and per event."""

    def __init__(self, out, rank, append):
        self.rank, self.t = rank, time.time()
        if rank == 0:
            self.file = open(Path(out) / "steps.jsonl", "a" if append else "w")

    def _write(self, what, record):
        if self.rank == 0:
            self.file.write(json.dumps(record) + "\n")
            self.file.flush()
            print(what, json.dumps(record), flush=True)

    def step(self, step, tokens, **record):
        now = time.time()
        record = {"step": step, "t_end": now, "seconds": now - self.t, "tokens": int(tokens), **record}
        self.t = now
        self._write("STEP", record)
        return record

    def event(self, **record):
        """A line that is not a step (evaluation, checkpoint); the time it took does not count for the next step."""
        self._write("EVENT", {"t_end": time.time(), **record})
        self.t = time.time()


def total_steps(cfg, per_epoch):
    n, most = int(cfg["train"]["epochs"] * per_epoch), cfg["train"]["max_steps"]
    return min(n, most) if n and most else n or most


class Run:
    """rt: the engine. Importing it has set this rank up."""

    def __init__(self, cfg, rt):
        import torch

        from mantle import checkpoint, data

        self.cfg, self.rt, self.torch, self.out = cfg, rt, torch, Path(cfg["out"])
        self.cap = rt.resolve_micro()  # tokens per micro-batch
        self.signal = None  # the name of the one that asked this rank to stop
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, self._on_signal)
        longest = cfg["data"]["max_seq_len"] or self.cap
        self.train = data.TokenStore(cfg["data"]["train"], longest)
        self.val = data.TokenStore(cfg["data"]["val"], longest) if cfg["data"]["val"] else None
        for store in filter(None, (self.train, self.val)):
            store.check_vocabulary(rt.FAMILY.shape.vocab)
        self.batches = data.Batches(self.train.n, cfg["data"]["batch_docs"], cfg["data"]["seed"])
        self.total, self.start = total_steps(cfg, self.batches.per_epoch), rt.START_STEP
        stop = cfg["train"]["stop_at_step"]
        self.last = max(self.start, min(self.total, stop)) if stop else self.total  # of this invocation
        self.reference = cfg["loss"]["mode"] == "pg_k1"  # the loss needs the teacher's log-probabilities
        if self.reference and any(store is not None and store.ref is None for store in (self.train, self.val)):
            raise SystemExit("mantle: loss.mode = pg_k1 needs ref.npy, the reference log-probabilities, in the token stores")
        # The share of the work that grows with a conversation's length (attention), relative to the work per token; its kernels
        # reach about half the rate of the rest.
        flops = [rt.FAMILY.flops_per_token(n)[0] for n in (0, 1)]
        self.planner = data.Planner(rt.world, rt.GROUP_SIZE, self.cap, 2.0 * (flops[1] - flops[0]) / flops[0])
        if rt.rank == 0:
            print(f"data: {self.train.n} conversations, {int(self.train.lens.sum())} tokens ({self.train.truncated} cut off at {longest}), "
                  f"{int(self.train.targets.sum())} targets; {self.batches.per_epoch} steps per epoch, steps {self.start + 1}..{self.last} of "
                  f"{self.total}; at most {self.cap} tokens per GPU at once", flush=True)
        # Checkpoints and export
        self.reserve = float(cfg["checkpoint"]["min_free_gb"]) * 1e9
        self.variants = checkpoint.variants(cfg["checkpoint"])
        self.sizes = [rt.state_bytes(rt.state_kinds(*v)) for v in self.variants]
        self.export = None if cfg["checkpoint"]["export"] == "none" else cfg["checkpoint"]["export"]
        self.export_bytes = 0
        if self.export == "adapter":
            self.export_bytes = sum(u.n for u in rt.ALL) * 4
        elif self.export:  # the whole model; of a LoRA run: merged
            size = {"bf16": 2, "fp32": 4, "keep": checkpoint.ITEM[rt.state_kinds()["master"]]}[self.export]
            self.export_bytes = sum(u.n + u.n_frozen for u in rt.ALL) * size
        self._check_space()
        self.log = StepLog(self.out, rt.rank, append=self.start > 0)
        self.saved = self.eval_loss = None  # the last checkpoint's path, the last evaluation's result
        self.upcoming = {}  # step -> what prepare returned for it

    def _on_signal(self, num, frame):
        """A batch system about to take the job away, or `kill`: finish the running step, write a checkpoint, leave. Every rank gets the
        signal; one that saw it is enough."""
        self.signal = signal.Signals(num).name
        self.rt.ASK["stop"] = True  # the step in flight reads it when it ends

    # ------------------------------------------------------------------------------------------- data
    def request(self, step):
        if self.start < step <= self.last:
            docs = self.batches.at(step)
            self.planner.request(step, docs, self.train.lens[docs])

    def tensors(self, store, docs):
        """(token ids, labels[, reference log-probabilities]) of the conversations, as lists of host tensors."""
        pairs, tensor = [store.seq(d) for d in docs], self.torch.from_numpy
        refs = ([tensor(store.refs(d)) for d in docs],) if self.reference else ()
        return [tensor(a) for a, _ in pairs], [tensor(b) for _, b in pairs], *refs

    def filler(self, store, d):
        """A micro-batch without a target, for a rank that has nothing where the others have something: 16 tokens of conversation d."""
        (ids,), (labels,), *refs = self.tensors(store, [d])
        return [ids[:16]], [self.torch.full_like(labels[:16], -100)], *([r[0][:16]] for r in refs)

    def prepare(self, step):
        """Step `step`'s conversations, this rank's micro-batches, the learning rate, the step's targets, this rank's tokens."""
        docs = self.batches.at(step)
        self.request(step + AHEAD)
        mine, micros = self.planner.get(step)[self.rt.rank], []
        for cell in mine:  # the same number on every rank
            ids, labels, *refs = self.tensors(self.train, cell) if cell else self.filler(self.train, docs[0])
            micros.append((ids, labels, 1.0 if cell else 0.0, *refs))
        from mantle import schedule

        return docs, micros, schedule.lr_at(step, self.cfg["optim"], self.total), int(self.train.targets[docs].sum()), sum(int(self.train.lens[d]) for m in mine for d in m)

    def ahead(self, step):
        """While the GPU finishes the last backward pass of the step before: step's data, on the device already."""
        if step <= self.last:
            self.upcoming[step] = self.prepare(step)
            self.rt.stage(self.upcoming[step][1])

    # ------------------------------------------------------------------------------------------- evaluation, checkpoints
    def evaluate(self, step):
        """Mean cross entropy per target token of data.val (the first eval.max_docs conversations) at the current weights; every rank runs
        its share forward only."""
        from mantle import planning

        rt, val, t0 = self.rt, self.val, time.time()
        n = min(val.n, self.cfg["eval"]["max_docs"] or val.n)
        order = sorted(range(n), key=lambda d: (-int(val.lens[d]), d))
        share = lambda r: planning.pack(order[r:: rt.world], val.lens, rt.knob("eval_tokens") or 2 * self.cap)
        micros = [self.tensors(val, b) for b in share(rt.rank)]
        if rt.EXPERT_UNITS:  # every forward of a rank is answered by the ranks of its group, so they run the same number of them
            most = max(len(share(r)) for r in range(rt.my_group * rt.GROUP_SIZE, (rt.my_group + 1) * rt.GROUP_SIZE))
            micros += [self.filler(val, order[0])] * (most - len(micros))
        loss = self.torch.zeros((), dtype=rt.WIDE, device=rt.dev)
        for m in micros:
            loss += rt.eval_micro(*m)
        loss, targets = self._sums([float(loss), float(val.targets[order[rt.rank:: rt.world]].sum())])
        self.eval_loss = loss / max(targets, 1)
        self.log.event(eval_step=step, eval_loss=self.eval_loss, eval_docs=n, eval_targets=int(targets), eval_s=round(time.time() - t0, 1))

    def _sums(self, values):
        """Over all ranks."""
        t = self.torch.tensor(values, dtype=self.torch.float64, device=self.rt.dev)
        self.torch.distributed.all_reduce(t)
        return t.tolist()

    def save(self, step):
        """A checkpoint of the state after `step`: the configured contents if they fit into the free space (rank 0 looks, all ranks follow),
        else the largest fallback that does, else nothing."""
        from mantle import checkpoint

        rt, t0, choice = self.rt, time.time(), 0
        if rt.rank == 0:
            free = checkpoint.free_bytes(self.out)
            choice = next((i for i, n in enumerate(self.sizes) if n + self.reserve <= free), len(self.sizes))
        choice = int(self._sums([float(choice)])[0])
        if choice == len(self.sizes):
            self.log.event(checkpoint_skipped=step, reason=f"not enough space for even {self.sizes[-1] / 1e9:.1f} GB with {self.reserve / 1e9:.0f} GB to stay free")
            return
        master, moments = self.variants[choice]
        self.saved = checkpoint.step_dir(self.out / "checkpoints", step)
        nbytes = rt.save_state(self.saved, step, {"total_steps": self.total, "config": self.cfg}, master, moments)
        if rt.rank == 0:
            checkpoint.rotate(self.out / "checkpoints", self.cfg["checkpoint"]["keep_last"])
        self.log.event(checkpoint=str(self.saved), checkpoint_step=step, checkpoint_gb=round(nbytes * rt.world / 1e9, 2),
                       checkpoint_s=round(time.time() - t0, 1), master=master, moments=moments,
                       **({"reduced": "the configured contents did not fit into the free space"} if choice else {}))

    def _check_space(self):
        """Before any training: will what this run is configured to write fit? (Rank 0 looks; its exit ends all ranks.)"""
        from mantle import checkpoint

        c, steps = self.cfg["checkpoint"], self.last - self.start
        if self.rt.rank or not steps:
            return
        kept = c["keep_last"] + 1 if c["keep_last"] else 1 << 30  # a new one is complete before the oldest is deleted
        n = min(steps // c["every_steps"] + 1, kept) if c["every_steps"] else kept if c["every_minutes"] else int(c["at_end"])
        need, free = n * self.sizes[0] + (self.export_bytes if self.last == self.total else 0), checkpoint.free_bytes(self.out)
        print(f"disk: a checkpoint is {self.sizes[0] / 1e9:.1f} GB (master {c['master']}, moments {c['moments']}), up to {n} at a time, export "
              f"{self.export_bytes / 1e9:.1f} GB; {free / 1e9:.1f} GB free under {self.out}, {self.reserve / 1e9:.0f} GB to stay free", flush=True)
        if need + self.reserve > free:
            raise SystemExit(f"mantle: not enough space under {self.out}: this run would write up to {need / 1e9:.1f} GB and must leave "
                             f"{self.reserve / 1e9:.0f} GB free, {free / 1e9:.1f} GB are free (file system and directory quotas). Smaller: "
                             "checkpoint.moments=bf16|none, checkpoint.master=bf16, checkpoint.keep_last=1, checkpoint.export=none; or "
                             "checkpoint.min_free_gb.")

    # ------------------------------------------------------------------------------------------- the loop
    def one_step(self, step, micros, lr, n_targets, my_tokens):
        rt, more, calls = self.rt, step < self.last, min(self.rt.knob("step_calls"), len(micros))
        if not calls:
            return rt.train_step(step, micros, n_targets, lr, more=more, my_tokens=my_tokens, ahead=lambda: self.ahead(step + 1))
        # Tests of the streamed interface: the step's micro-batches in several calls, normalised by a placeholder that the last call
        # corrects with grad_scale (what a trainer does that does not know the step's token count when it starts it)
        rt.step_begin(step, lr)
        placeholder, cuts = 2.0 ** round(math.log2(n_targets)) * 4, [round(i * len(micros) / calls) for i in range(calls + 1)]
        for i in range(calls):
            final = i == calls - 1
            rt.step_micros(micros[cuts[i]: cuts[i + 1]], placeholder, final=final, grad_scale=placeholder / n_targets if final else 1.0)
        return rt.step_end(more, my_tokens)

    def loop(self):
        cfg, rt, rank = self.cfg, self.rt, self.rt.rank
        ev, ck, val = cfg["eval"], cfg["checkpoint"], self.val is not None
        for s in range(self.start + 1, self.start + 1 + AHEAD):
            self.request(s)
        if rt.EXPERT_UNITS and self.start == 0 and self.last > 0 and rt.knob("expert_balance"):
            from mantle import planning

            # which experts share a GPU, from the routing of this rank's part of the first batches (of the whole run, wherever this
            # invocation stops: a run cut in two has to make the same choice)
            docs = [d for s in range(1, min(self.total, 4) + 1) for d in self.batches.at(s)][rank:: rt.world]
            rt.experts.balance(self.tensors(self.train, planning.pack(docs, self.train.lens, self.cap)[0]))
        if val and ev["at_start"]:
            self.evaluate(self.start)
            rt.first_gathers()
        t_start, t_saved, stop_file, records = time.time(), time.time(), self.out / "STOP", []
        budget, every = float(cfg["train"]["max_minutes"]) * 60, float(ck["every_minutes"]) * 60
        for step in range(self.start + 1, self.last + 1):
            # Stopping early (a signal on any rank; train.max_minutes or a file <out>/STOP, seen by rank 0) and the checkpoints by the
            # clock (rank 0's): a rank asks, the step tells every rank
            rt.ASK["stop"] = bool(self.signal) or (rank == 0 and (bool(budget) and time.time() - t_start > budget or stop_file.exists()))
            rt.ASK["save"] = rank == 0 and bool(every) and time.time() - t_saved > every
            docs, micros, lr, n_targets, my_tokens = self.upcoming.pop(step, None) or self.prepare(step)
            record = self.one_step(step, micros, lr, n_targets, my_tokens)
            if rt.knob("dump_params") == step:  # tests
                self.torch.save(dict(rt.iter_params()), self.out / f"params_step{step}_rank{rank}.pt")
            stopping, due = record.pop("stop") and step < self.last, record.pop("save")
            records.append(self.log.step(step, self.train.lens[docs].sum(), lr=lr, **record))
            if stopping:
                self.last = step
                if rank == 0:
                    print(f"stopping after step {step} ({self.signal or 'train.max_minutes, a signal on another rank'} or {stop_file}); resume=auto "
                          "continues", flush=True)
                    stop_file.unlink(missing_ok=True)
                break
            if step == self.last:
                break
            between = False
            if val and ev["every_steps"] and step % ev["every_steps"] == 0:
                self.evaluate(step)
                between = True
            if due or (ck["every_steps"] and step % ck["every_steps"] == 0):
                self.save(step)
                between, t_saved = True, time.time()
            if between:
                rt.first_gathers()
        rt.finish(self.last)
        if val and ev["at_end"] and self.last > self.start:
            self.evaluate(self.last)
        if ck["at_end"] and self.last > self.start:
            self.save(self.last)
        return records

    def summary(self, records):
        """<out>/result.json. The speed without the first steps, in which kernels are compiled and the memory is laid out."""
        rt, steady = self.rt, records[min(4, max(0, len(records) - 1)):]
        res = {"steps": self.total, "last_step": self.last, "steps_run": len(records), "gpus": rt.world, "final_loss": records[-1]["loss"] if records else None,
               "eval_loss": self.eval_loss, "checkpoint": str(self.saved) if self.saved else None}
        if steady:
            seconds, mean_len = [r["seconds"] for r in steady], float(self.train.lens.mean())
            rate = sum(r["tokens"] for r in steady) / sum(seconds) / rt.world
            flops, matmul = rt.FAMILY.flops_per_token(mean_len)
            if rt.LORA is not None:  # no gradient of the frozen weights (the adapters' own products are left out), and no backward
                # pass at all below the first adapted layer
                flops -= 2 * matmul + rt.FAMILY.backward_flops_below(rt.LORA.get("first_layer", 0), mean_len)
            res.update(tokens_per_s=rate * rt.world, tokens_per_s_per_gpu=rate, tflops_per_gpu=rate * flops / 1e12, gflops_per_token=flops / 1e9,
                       step_s_median=sorted(seconds)[len(seconds) // 2], peak_gb=max((r.get("peak_gb") or 0) for r in records) or None)
        (self.out / "result.json").write_text(json.dumps(res, indent=1))
        print("RESULT", json.dumps(res), flush=True)

    def write_export(self):
        """By rank 0, when the ranks have left the GPUs."""
        from mantle import checkpoint

        t0, free = time.time(), checkpoint.free_bytes(self.out)
        if self.export_bytes + self.reserve > free:
            print(f"export skipped: {self.export_bytes / 1e9:.1f} GB do not fit ({free / 1e9:.1f} GB free, {self.reserve / 1e9:.0f} GB to stay free); "
                  f"later: mantle export {self.saved} <dir>", flush=True)
            return
        if self.export == "adapter":
            checkpoint.export_adapter(self.saved, self.out / "export")
        else:
            checkpoint.export_hf(self.saved, self.out / "export", dtype=self.export)
        print(f"exported {self.out / 'export'} ({self.export}) in {time.time() - t0:.0f}s", flush=True)


def main(after=None):
    """after(rt, records): called on every rank when training is done, before the rank leaves the process group (benchmarks, tests)."""
    from mantle.config import rank_config

    cfg = rank_config()
    from mantle import engine as rt

    if rt.knob("plant"):  # tests: a deliberate error that a check must notice
        import importlib

        module, _, name = rt.knob("plant").partition(":")
        getattr(importlib.import_module(module), name)(rt)
    run = Run(cfg, rt)
    records = run.loop()
    if rt.rank == 0:
        run.summary(records)
    if after is not None:
        after(rt, records)
    run.planner.close()
    rt.close()
    if rt.rank == 0 and run.saved and run.last == run.total and run.export:
        run.write_export()


if __name__ == "__main__":
    main()
