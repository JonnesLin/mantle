# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""python -m mantle prepare --model <dir> --input <file> --out <dir> [...]: a dataset as a token store.

Input: .parquet or .jsonl, one conversation per row. A row is chat messages ([{"role", "content"}, ...] in column
--messages-key, rendered with the tokenizer's chat template) or plain text (column --text-key).
Output (data.TokenStore): ids.npy, lens.npy, meta.json, and with --train-on assistant also mask.npy: only tokens of
assistant turns are training targets (found by rendering the conversation up to each assistant turn; a conversation
whose turns cannot be found that way falls back to all tokens, counted in meta as template_fallback: check that it
is 0).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rows_of(path, key):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(columns=[key], batch_size=1024):
            yield from batch.column(0).to_pylist()
    else:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)[key]


def _ids(x):
    return list(x["input_ids"] if isinstance(x, dict) or hasattr(x, "input_ids") else x)


def _common(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q:
            break
        n += 1
    return n


def assistant_mask(tok, msgs, ids):
    """1 for the tokens of assistant turns in the conversation's rendering `ids`, 0 elsewhere. A turn's span starts
    where `ids` leaves the generation prompt of the conversation before it (so the role header the prompt already
    contains is not a target, whatever else the template puts in a generation prompt) and ends with the turn (its
    end-of-turn token included). The end is found by laying the rendering of the conversation up to that turn over
    `ids`; a template may decorate the last turn of what it renders (Qwen3 opens it with an empty thinking block),
    so up to 16 tokens at the start of that rendering's turn may be missing in `ids`, and it may close the last turn
    with a token or two more. None if the turn cannot be found that way."""
    mask = np.zeros(len(ids), dtype=np.uint8)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = _ids(tok.apply_chat_template(msgs[:i], tokenize=True, add_generation_prompt=True))
        upto = _ids(tok.apply_chat_template(msgs[:i + 1], tokenize=True))
        start, body = _common(prompt, ids), _common(prompt, upto)
        for extra in range(17):
            tail = upto[body + extra:]
            n = _common(tail, ids[start:])
            if n > 0 and len(tail) - n <= 2:
                mask[start:start + n] = 1
                break
        else:
            return None
    return mask


def main(argv=None):
    p = argparse.ArgumentParser(prog="mantle prepare")
    p.add_argument("--model", required=True, help="directory with the tokenizer")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--messages-key", default="messages")
    p.add_argument("--text-key", default=None, help="plain text instead of chat messages")
    p.add_argument("--train-on", default="all", choices=("all", "assistant"))
    p.add_argument("--max-tokens", type=int, default=0, help="truncate longer conversations")
    p.add_argument("--limit", type=int, default=0, help="only the first N rows")
    a = p.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    ids_all, mask_all, lens, fallback = [], [], [], 0
    for n, row in enumerate(rows_of(a.input, a.text_key or a.messages_key)):
        if a.limit and n >= a.limit:
            break
        if a.text_key:
            ids, mask = _ids(tok(row)), None
        else:
            ids = _ids(tok.apply_chat_template(row, tokenize=True))
            mask = assistant_mask(tok, row, ids) if a.train_on == "assistant" else None
        if a.train_on == "assistant" and mask is None:
            fallback += 1
            mask = np.ones(len(ids), dtype=np.uint8)
        if a.max_tokens:
            ids, mask = ids[:a.max_tokens], None if mask is None else mask[:a.max_tokens]
        ids_all.append(np.asarray(ids, dtype=np.int32))
        lens.append(len(ids))
        if mask is not None:
            mask_all.append(mask)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", np.concatenate(ids_all))
    np.save(out / "lens.npy", np.asarray(lens, dtype=np.int32))
    if a.train_on == "assistant":
        np.save(out / "mask.npy", np.concatenate(mask_all))
    ln = np.asarray(lens)
    meta = {"docs": len(lens), "tokens": int(ln.sum()), "mean": float(ln.mean()), "max": int(ln.max()),
            "p50": int(np.median(ln)), "p99": int(np.percentile(ln, 99)), "train_on": a.train_on,
            "targets": int(sum(int(m.sum()) for m in mask_all)) if mask_all else int(ln.sum() - len(lens)),
            "template_fallback": fallback, "model": a.model, "input": a.input}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
