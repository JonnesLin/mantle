# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""mantle <command>        (or: python -m mantle <command>)

    train <config.yaml> [key=value ...] [--print]   resolve the configuration and start one rank per GPU
    prepare ...                                     tokenize a dataset into a token store (prepare --help)
    export <checkpoint dir> <out dir> [--dtype bf16|fp32|keep] [--base <model dir>] [--adapter]
                                                    a checkpoint as a Hugging Face model; of a LoRA run the merged model, or
                                                    with --adapter its adapters in PEFT's format
    info <checkpoint dir>                           what a checkpoint holds
    knobs                                           what the configuration's `engine` section can set
"""
import argparse
import json
import sys


def export(argv):
    from mantle import checkpoint

    p = argparse.ArgumentParser(prog="mantle export")
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "keep"))
    p.add_argument("--base", default=None, help="model directory to take config and tokenizer files from (default: the run's)")
    p.add_argument("--adapter", action="store_true", help="a LoRA checkpoint's adapters in PEFT's format")
    a = p.parse_args(argv)
    if a.adapter:
        checkpoint.export_adapter(a.checkpoint, a.out, base=a.base)
    else:
        checkpoint.export_hf(a.checkpoint, a.out, base=a.base, dtype=a.dtype)
    return 0


def info(argv):
    from mantle import checkpoint

    p = argparse.ArgumentParser(prog="mantle info")
    p.add_argument("checkpoint")
    r = checkpoint.StateReader(p.parse_args(argv).checkpoint)
    files = sorted(r.path.glob("rank*.bin"))
    print(json.dumps({"step": r.step, "ranks": r.world, "group_size": r.group_size, "kinds": r.kinds, "units": len(r.units),
                      "parameters": sum(u["n"] for u in r.units), "files": len(files), "gb": round(sum(f.stat().st_size for f in files) / 1e9, 2),
                      "model": r.meta.get("model"), "lora": r.meta.get("lora"), "moments_since": r.meta.get("moments_since")}, indent=1))
    return 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "train":
        from mantle import launch

        return launch.train(argv)
    if command == "prepare":
        from mantle import prepare

        return prepare.main(argv)
    if command == "export":
        return export(argv)
    if command == "info":
        return info(argv)
    if command == "knobs":
        from mantle import knobs

        print(knobs.table())
        return 0
    raise SystemExit(f"unknown command {command!r}\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main())
