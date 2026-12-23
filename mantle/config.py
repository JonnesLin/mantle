# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The configuration of a run: DEFAULTS, overlaid by a YAML or JSON file, overlaid by key=value arguments.

The launcher resolves it once and hands every rank the same JSON (MANTLE_CONFIG = its path, or MANTLE_CONFIG_JSON = the document).
"""
import copy
import json
import os
from pathlib import Path

from mantle import knobs

DEFAULTS = {
    "out": None,  # the run's directory: config.json, steps.jsonl, checkpoints/, export/
    "model": {
        "path": None,  # a Hugging Face checkpoint directory (config.json and safetensors files)
    },
    "data": {
        "train": None,  # a token store: a directory written by `mantle prepare`, or {ids:, lens:, mask:} files
        "val": None,  # the same, for evaluation
        "batch_docs": 64,  # conversations per optimizer step, all GPUs together
        "max_seq_len": 0,  # longer conversations are cut off; 0: at the tokens a GPU runs at once (engine.micro_tokens)
        "seed": 1,  # of the shuffle of every epoch
    },
    "train": {
        "epochs": 1,
        "max_steps": 0,  # > 0: the run has at most this many optimizer steps (the schedule ends there)
        "stop_at_step": 0,  # > 0: this invocation stops after that step, with a checkpoint; a later resume goes on
        # > 0: this invocation stops, with a checkpoint, once it has trained that long. So do creating the file <out>/STOP, and
        # SIGTERM or SIGUSR1 (a batch system's warning before it takes the job away)
        "max_minutes": 0,
    },
    "optim": {  # AdamW with clipping of the global gradient norm
        "lr": 1e-5,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "decay_1d": False,  # weight decay on 1-D parameters too (norm weights, biases)
        "clip": 1.0,  # the global gradient norm; 0: no clipping
        "warmup_steps": 0,
        "schedule": "constant",  # constant | linear | cosine: after the warm-up, down to min_lr_ratio * lr at the end
        "min_lr_ratio": 0.0,
    },
    "loss": {
        # ce: cross entropy on the target tokens. pg_k1: on-policy distillation, clamp(log p_student - ref, +-clamp) as the weight of
        # each target token's log-probability gradient; the token store then needs ref.npy, the teacher's log-probability
        # of every token
        "mode": "ce",
        "clamp": 10.0,
        "temperature": 1.0,  # the logits are divided by it
    },
    "eval": {
        "every_steps": 0,  # 0: never during training
        "at_start": False,  # before the first step of this invocation
        "at_end": True,  # when data.val is set
        "max_docs": 0,  # 0: all of data.val
    },
    "checkpoint": {
        "every_steps": 0,  # 0: only at the end
        "every_minutes": 0,  # > 0: also whenever that much time has passed since the last one (jobs that can be killed)
        "at_end": True,
        "keep_last": 1,  # older checkpoints of this run are deleted; 0: keep all
        "master": "fp32",  # fp32: an exact resume. bf16: half the size, the weights as the forward pass sees them
        "moments": "fp32",  # AdamW's moments: fp32 | bf16 | none (a resume then starts them from zero)
        # At the end, into <out>/export: the model as a Hugging Face directory (bf16 | fp32 | keep; of a LoRA run with the adapters
        # merged into the weights), or a LoRA run's adapters in PEFT's format (adapter), or none. auto: adapter for a LoRA
        # run, else bf16
        "export": "auto",
        # What must stay free under <out> after anything that this run writes (file system, and quotas of CephFS directories).
        # The run does not start if its checkpoints and its export cannot fit; a save that no longer fits when it is due
        # drops the moments, then stores the weights in bf16, then is skipped
        "min_free_gb": 50,
    },
    "lora": {  # r > 0: the base model is frozen and only adapters are trained (lora.py)
        "r": 0,
        "alpha": 0,  # the update is scaled by alpha / r; 0: alpha = 2 r
        "rslora": False,  # by alpha / sqrt(r) instead
        "targets": "all",  # all linear layers of the model's layers, or names: [q_proj, k_proj, v_proj, o_proj]
        # all, or n: adapters on the model's last n layers only. The layers below run without a graph: no backward pass, no
        # activations kept, no adapter products
        "layers": "all",
        # Modules that are trained in full next to the adapters (PEFT's modules_to_save), by name: [input_layernorm, norm],
        # [embed_tokens, lm_head], ... Every module of the model whose name ends in one of them
        "modules_to_save": [],
        # DoRA (PEFT's use_dora): the adapted weight is renormalised row by row and scaled by a trained magnitude. Slower: one more
        # product per weight and forward pass, no products shared between layers
        "dora": False,
        # On the adapters' input (PEFT's lora_dropout): a mask per adapted layer, micro-batch and step, from a seed, so that a
        # resumed run draws the same ones. The adapted layers then run one by one: slower
        "dropout": 0.0,
        "init": None,  # an adapter directory in PEFT's format to start from; default: A random, B zero
        "seed": 0,  # of the random start
    },
    "resume": None,  # a checkpoint directory, or auto: the latest complete one under <out>/checkpoints
    "launch": {
        "procs": 0,  # ranks, one per GPU; 0: all visible GPUs
        "device": "cuda",  # cpu: for tests (gloo, shared files instead of CUDA IPC)
    },
    "engine": {},  # how the run uses the machine: `mantle knobs` lists what can be set; MANTLE_<NAME> in the environment wins
}


def _merge(base, new, where=""):
    if not isinstance(new, dict):
        raise SystemExit(f"config: {where.rstrip('.') or 'the file'} must be a mapping")
    for k, v in new.items():
        if where + k == "engine":  # its keys: knobs.check
            if not isinstance(v, dict):
                raise SystemExit("config: engine must be a mapping")
            base[k].update(v)
        elif k not in base:
            raise SystemExit(f"config: unknown key {where}{k} (known: {', '.join(base)})")
        elif isinstance(base[k], dict):
            _merge(base[k], v, f"{where}{k}.")
        else:
            base[k] = _number(v, base[k], f"{where}{k}")
    return base


def _number(v, default, where):
    """YAML reads 1e-5, without a decimal point, as a string: values of numeric settings are converted."""
    if isinstance(default, list) and isinstance(v, list):
        return [_number(x, d, where) for x, d in zip(v, default)] if len(v) == len(default) else v
    if isinstance(v, str) and isinstance(default, (int, float)) and not isinstance(default, bool):
        try:
            f = float(v)
        except ValueError:
            raise SystemExit(f"config: {where} must be a number, not {v!r}") from None
        return int(f) if isinstance(default, int) and f == int(f) else f
    return v


def load(path=None, overrides=()):
    """DEFAULTS <- the file <- overrides ("a.b=value", the value in YAML)."""
    import yaml

    cfg = copy.deepcopy(DEFAULTS)
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        key, eq, value = item.partition("=")
        if not eq:
            raise SystemExit(f"config: {item!r} is not key=value")
        doc = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            doc = {part: doc}
        _merge(cfg, doc)
    return validate(cfg)


def validate(cfg):
    def need(ok, msg):
        if not ok:
            raise SystemExit("config: " + msg)

    def one_of(section, key, *choices):
        need(cfg[section][key] in choices, f"{section}.{key} is one of {', '.join(map(str, choices))}, not {cfg[section][key]!r}")

    need(cfg["out"], "out (the run's directory) is required")
    need(cfg["model"]["path"], "model.path is required")
    need(cfg["data"]["train"], "data.train is required")
    cfg["engine"] = knobs.check(cfg["engine"])
    one_of("optim", "schedule", "constant", "linear", "cosine")
    need(len(cfg["optim"]["betas"]) == 2, "optim.betas takes two values")
    one_of("loss", "mode", "ce", "pg_k1")
    c, lo = cfg["checkpoint"], cfg["lora"]
    c["export"] = c["export"] or "none"
    one_of("checkpoint", "master", "fp32", "bf16")
    one_of("checkpoint", "moments", "fp32", "bf16", "none")
    one_of("checkpoint", "export", "auto", "adapter", "bf16", "fp32", "keep", "none")
    one_of("launch", "device", "cuda", "cpu")
    need(isinstance(lo["r"], int) and lo["r"] >= 0, f"lora.r is a whole number, not {lo['r']!r}")
    need(lo["r"] or c["export"] != "adapter", "checkpoint.export: adapter needs lora.r > 0")
    need(lo["layers"] == "all" or (isinstance(lo["layers"], int) and lo["layers"] > 0), f"lora.layers is all or a number of layers, not {lo['layers']!r}")
    need(isinstance(lo["dropout"], (int, float)) and 0 <= lo["dropout"] < 1, f"lora.dropout is in [0, 1), not {lo['dropout']!r}")
    need(not (lo["dora"] and lo["dropout"]), "lora.dora with lora.dropout is not supported")
    need(isinstance(lo["modules_to_save"], list) and all(isinstance(m, str) and m for m in lo["modules_to_save"]),
         f"lora.modules_to_save is a list of module names, not {lo['modules_to_save']!r}")
    if c["export"] == "auto":
        c["export"] = "adapter" if lo["r"] else "bf16"
    need(cfg["train"]["epochs"] > 0 or cfg["train"]["max_steps"] > 0 or (cfg["eval"]["at_start"] and cfg["data"]["val"]),
         "nothing to do: train.epochs, train.max_steps, or, to evaluate only, eval.at_start with data.val")
    return cfg


def rank_config():
    """The resolved configuration, inside a rank's process."""
    doc = os.environ.get("MANTLE_CONFIG_JSON")
    return json.loads(Path(os.environ["MANTLE_CONFIG"]).read_text() if doc is None else doc)
