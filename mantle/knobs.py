# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The engine's knobs: how a run uses the machine. They go in the configuration's `engine` section; an environment variable
MANTLE_<NAME> wins over it. `mantle knobs` prints this table. A name that is not in it, or a value of the wrong kind, is
an error. What is trained, on what data and how the optimizer moves is not a knob but configuration (config.py).
"""
import os
from typing import NamedTuple


class Knob(NamedTuple):
    default: object  # None: decided where it is used, as the text says
    kind: object  # int, float, bool, str, or the choices as a tuple (a type among them: a value of that type)
    text: str


SECTIONS = (
    ("What a GPU runs at once, and what it keeps", {
        "micro_tokens": Knob("auto", ("auto", int), "tokens a GPU runs at once: the memory of the activations. auto: from what is free once everything is loaded"),
        "recompute": Knob(2, (0, 1, 2), "how many of the activations that one cheap kernel reproduces are recomputed in the backward pass, not kept"),
        "exchange": Knob("step", ("step", "micro"), "when the gradients cross between the groups. micro: in every micro-batch, more traffic but no second set of sums"),
        "moments": Knob("fp32", ("fp32", "bf16"), "AdamW's moments. bf16 changes the numbers (the master weights stay fp32)"),
        "eval_tokens": Knob(None, int, "tokens a GPU evaluates at once; default: 2 x micro_tokens"),
        "head_chunk": Knob(1024, int, "tokens per product with the output matrix"),
        "gradient_ring_gb": Knob(None, float, "room for gradients on their way out; default: 4.5, or 5.4 layers when that is more"),
        "arena": Knob(True, bool, "after the first step take the rest of the GPU's memory as one block for the activations"),
        "arena_margin_gb": Knob(1.0, float, "what that block leaves free"),
    }),
    ("The machine", {
        "group_size": Knob("auto", ("auto", int), "GPUs per group of fast links. auto: from the NVLink topology"),
        "pin_cpus": Knob(True, bool, "run a rank's threads on the CPUs next to its GPU"),
    }),
    ("What runs when", {
        "prefetch": Knob(2, int, "units whose weights are fetched ahead of the computation"),
        "in_flight": Knob(None, int, "units whose weights are on a GPU at the same time; default: prefetch + 1"),
        "update": Knob("speculative", ("speculative", "after_norm"), "speculative: in the backward pass, as if the step will not be clipped, and again if it is"),
        "late_from": Knob(8, int, "speculative updates: from this layer on the new weights cross between the groups after the step's gradients"),
    }),
    ("Mixture of experts", {
        "expert_parallel": Knob("auto", ("auto", "on", "off"), "on: the experts stay where they are and the tokens travel. auto: whichever is expected to be faster"),
        "expert_pending": Knob(3, int, "layers whose expert gradients may wait to be added up"),
        "expert_balance": Knob(True, bool, "deal the experts out by the load that the first batches give them"),
    }),
    ("Which kernels, and how they round", {
        "kernels": Knob("auto", ("auto", "triton", "torch", "manual"), "torch: PyTorch's operators. auto: triton on GPUs, torch on CPU. manual: the kernels' formulas as operators (tests)"),
        "exchange_dtype": Knob("bf16", ("bf16", "fp32"), "in which the gradients cross between the groups"),
        "lora_fused_mlp": Knob(True, bool, "the low-rank terms of an adapted MLP inside its elementwise kernels"),
    }),
    ("Looking inside", {
        "time_phases": Knob(False, bool, "time every phase of every step (steps.jsonl)"),
        "trace_step": Knob(0, int, "n: a kernel trace of this process's n-th step"),
        "trace_steps": Knob(1, int, "steps per trace"),
        "trace_ranks": Knob("first", ("first", "group", "all"), "first: the first rank of the first two groups"),
        "watchdog_s": Knob(600, int, "a step that takes longer prints the state of every rank and ends the run"),
        "expert_stats": Knob(0, int, "print the experts' loads of the first n calls"),
        "unit_norms": Knob(False, bool, "print every unit's gradient norm in the first step"),
        "state_sums": Knob(False, bool, "print sums over the state after loading and at every save"),
    }),
    ("Tests", {
        "cpu_dtype": Knob("float32", ("float32", "float64"), "of a run on CPU"),
        "piece": Knob(64 << 20, int, "elements a reduction moves at a time"),
        "step_calls": Knob(0, int, "n: a step's micro-batches in n calls, as a trainer that streams them in makes them"),
        "always_speculate": Knob(False, bool, "speculate even when the last step was clipped"),
        "dump_params": Knob(0, int, "n: store what iter_params hands out after step n"),
        "plant": Knob("", str, "plant this error; the checks must catch it"),
    }),
)
KNOBS = {name: knob for _, knobs in SECTIONS for name, knob in knobs.items()}


def convert(name, value):
    """`value`, from YAML or from the environment, as knob `name` takes it."""
    knob = KNOBS[name]
    if value is None:
        return knob.default
    kinds = knob.kind if isinstance(knob.kind, tuple) else (knob.kind,)
    text = str(value).strip()
    word = {"true": "on", "yes": "on", "false": "off", "no": "off"}.get(text.lower(), text.lower())  # (YAML reads on / off as booleans)
    for kind in kinds:
        if kind is bool:
            if word in ("on", "off", "1", "0"):
                return word in ("on", "1")
        elif isinstance(kind, type):
            try:
                number = float(text) if kind is not str else None
                if kind is str:
                    return text
                if kind is float or number == int(number):
                    return kind(number)
            except (ValueError, OverflowError):
                pass
        elif word == str(kind).lower():
            return kind
    wanted = " or ".join({int: "a whole number", float: "a number", bool: "true or false"}.get(k, str(k)) for k in kinds)
    raise SystemExit(f"config: engine.{name} is {wanted}, not {value!r}")


def check(settings):
    """The `engine` section of a configuration, checked and converted; a SystemExit that says what is wrong."""
    settings = settings or {}
    unknown = sorted(set(settings) - set(KNOBS))
    if unknown:
        import difflib

        near = [f"{u} (did you mean {m[0]}?)" if (m := difflib.get_close_matches(u, KNOBS, 1)) else u for u in unknown]
        raise SystemExit(f"config: engine.{', engine.'.join(near)}: no such knob; `mantle knobs` lists them")
    return {name: convert(name, value) for name, value in settings.items()}


def value(name, settings):
    """Knob `name`: the environment, else `settings`, else its default."""
    env = os.getenv("MANTLE_" + name.upper())
    return convert(name, env if env is not None else (settings or {}).get(name))


def from_environment():
    """The knobs that environment variables set."""
    return {name: os.environ["MANTLE_" + name.upper()] for name in KNOBS if "MANTLE_" + name.upper() in os.environ}


def table():
    lines = [__doc__.strip()]
    for title, knobs in SECTIONS:
        lines += ["", title]
        for name, knob in knobs.items():
            shown = "-" if knob.default in (None, "") else str(knob.default).lower() if isinstance(knob.default, bool) else str(knob.default)
            choices = f" ({' | '.join(map(str, knob.kind))})" if isinstance(knob.kind, tuple) and int not in knob.kind else ""
            lines.append(f"  {name:<18} {shown:<12} {knob.text}{choices}")
    return "\n".join(lines)
