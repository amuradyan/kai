#!/usr/bin/env python3
"""Constrained greedy predictions from a saved checkpoint.

    predict.py --checkpoint ~/kai-runs/<run>/best --refs test.jsonl --preds preds.jsonl

Writes one row per reference row: {"id", "output", "stopped", "gen_ms",
"n_tokens"}, the format score.py reads (it ignores the last field). Only the
16 hex tokens and the end token can be emitted.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="directory written by train.py (…/best)")
    ap.add_argument("--refs", required=True, help="reference rows (JSONL with id and prompt)")
    ap.add_argument("--preds", required=True, help="output JSONL")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows")
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=core.MAX_NEW_TOKENS,
                    help="generation length limit (default: %(default)s)")
    ap.add_argument("--dtype", choices=tuple(core.DTYPES), default="bf16")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = core.pick_device(args.device)
    t0 = time.perf_counter()
    model, tokenizer, vocab = core.load_checkpoint(args.checkpoint, device, core.DTYPES[args.dtype])
    core.say(f"[predict] {args.checkpoint} loaded on {device} in {time.perf_counter() - t0:.1f}s "
             f"| {core.n_params(model):,} parameters")
    rows = core.read_jsonl(args.refs, args.limit)
    cut_off = core.over_limit(rows, args.max_new_tokens)
    if cut_off:
        core.say(f"[predict] WARNING: {len(cut_off)} reference targets are longer than "
                 f"{args.max_new_tokens - 1} tokens and cannot be completed; raise --max-new-tokens")
    preds = core.predict(model, tokenizer, vocab, rows, args.gen_batch, args.max_new_tokens, "predict")
    Path(args.preds).parent.mkdir(parents=True, exist_ok=True)
    core.write_jsonl(args.preds, preds)
    core.say(f"[predict] {len(preds)} rows -> {args.preds} | "
             f"{sum(p['stopped'] for p in preds)} stopped by themselves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
