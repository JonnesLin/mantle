# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""One rank of a training run: the model streamed unit by unit through the GPUs of one machine.

Importing this package makes the process a rank (trainer.py and sidecar.py do): it joins the process group, builds the model's
units, opens the memory shared with the other ranks and loads the weights. One run per process, so its state is module-level on
purpose. After that:

    train_step(step, micros, n_targets, lr, more)   one optimizer step over this rank's micro-batches
    eval_micro(seqs, labels)                        summed cross entropy of a micro-batch, no gradients
    iter_params(kind)                               the parameters, for an inference engine
    save_state(path, step, extra)                   this rank's part of a checkpoint
    finish(step), close()                           the end

The ideas behind it are in docs/design.md. In short: the GPUs multiply matrices, and everything else that a step needs (weights in,
gradients out, the exchange between the groups, the update, the next inputs) runs underneath, at the earliest moment that the
step's fixed order allows. The modules, each built only on those above it:

    settings    the configuration and the knobs
    machine     ranks, groups, streams, events
    loss        the losses and the output head
    units       the model as a row of units; who holds and who updates what
    counters    how far every rank is
    group       copies inside a group (fast links)
    workers     the threads that queue transfers and updates
    cross       what crosses between the groups (the slow link)
    load        the first weights
    weights     weights in: gathered right before a unit runs, dropped right after
    update      AdamW, as soon as a gradient is final
    gradients   gradients out: summed while the backward pass goes on
    graph       a unit inside autograd; activations that are recomputed instead of kept
    experts     expert parallelism: the tokens travel, not the weights
    staging     small tensors from and to the host
    memory      how much fits
    watch       watchdog, timings, traces
    step        one optimizer step
    state       parameters handed out, checkpoints
"""
# ruff: noqa: F401  (these imports are the interface)
# What a model (models/, lora.py) may use of the engine, which it is handed as `rt`. The first two lines have to be here before the
# model is built (units).
from mantle.engine.settings import CFG, CUDA, FAMILY, RECOMPUTE, knob  # isort: skip
from mantle.engine.machine import DTYPE, FORWARD, STATE, WIDE, dev, my_group, rank, world  # isort: skip
# What the programs around it use (trainer.py, sidecar.py)
from mantle.engine import experts
from mantle.engine.gradients import direct_dst, direct_weight_grad
from mantle.engine.graph import ANCHOR, linear, recomputable
from mantle.engine.load import START_STEP
from mantle.engine.loss import set_loss
from mantle.engine.memory import resolve_micro
from mantle.engine.settings import GROUP_SIZE
from mantle.engine.staging import upload
from mantle.engine.state import close, finish, iter_params, save_state, state_bytes, state_kinds
from mantle.engine.step import ASK, eval_micro, stage, step_begin, step_end, step_micros, train_step
from mantle.engine.units import ALL, EXPERT_UNITS, LORA
from mantle.engine.weights import first_gathers
