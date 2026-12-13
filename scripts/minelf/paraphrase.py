#!/usr/bin/env python3
"""Write natural wordings of kai programs with ergo.

Reads rows (jsonl with `tree` and formal `prompt`), asks ergo for N varied
natural wordings per row, and appends candidates to an output jsonl.  The
endpoint and token are read at run time from the `env` object of
~/playground/ergo/ergo-settings.json.  The token is never printed, logged or
written.  Concurrency is bounded, 429/5xx are retried with backoff, progress
and timing are printed, and a rerun skips rows already done.

The same ErgoClient is reused by roundtrip.py for the local stand-in
reader (clearly labelled there as not the decided Qwen checker).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

SETTINGS_PATH = Path(os.environ.get("KAI_WRITER_SETTINGS",
                                    Path.home() / "playground" / "ergo" / "ergo-settings.json"))
MODEL = "ergo"
TOKEN_BUDGET_PER_MIN = 450_000       # tenant allows ~2M/min, shared

# name, rewrite instruction.  The writer is asked to sound like a
# non-programmer: casual, a short request, a story-like setup, or a precise
# but plain description, with numbers as words or digits.
STYLES = [
    ("casual", "Rewrite it as a casual, friendly request to a person, as if "
               "asking a colleague for help. Use everyday words."),
    ("short-request", "Rewrite it as one short, direct request, as short as "
                      "possible while keeping every number, name, operation, "
                      "condition and step."),
    ("story", "Rewrite it as a little everyday situation or story setup, "
              "then ask for the result, keeping every number, name, "
              "operation, condition and step."),
    ("precise", "Rewrite it as a precise but plain description that a "
                "non-programmer could follow, with every number, name, "
                "operation, condition and step in order."),
    ("number-words", "Rewrite it in plain English with every number spelled "
                      "out as a word, for example 12 as 'twelve'."),
    ("digits", "Rewrite it in plain English with every number written as "
               "digits, for example 'twelve' as 12."),
]

SYSTEM = """\
You rewrite formal program descriptions the way a non-programmer would ask
for the same calculation in natural English.  Preserve the exact computation:
the same operations, operands and their order, comparisons, loop bounds, names
and numbers.  Never add, drop, swap or change a number, name, condition, or
step.  If the description names a rule, keep the name (for example, "call it
f") and finish by applying it to the given input; never replace a general rule
by a one-off calculation.  Never use the programming words "define",
"function", "main", "return", "set" or "variable", and never mention the
scratch names u or v: call them "the running total", "the counter", or
another everyday name.  Do not use code symbols unless a person would
naturally write a formula.  Write numbers as words or digits.  Do not explain
the program and do not add examples.  Output only the rewritten wording as a
single line, with no quotation marks and no preamble."""


def load_ergo_env(path=SETTINGS_PATH):
    """(base_url, token) from the environment, else from the settings file's env object; never logged."""
    env = (os.environ if os.environ.get("ANTHROPIC_AUTH_TOKEN") and os.environ.get("ANTHROPIC_BASE_URL")
           else json.loads(Path(path).read_text()).get("env") or {})
    base, token = env.get("ANTHROPIC_BASE_URL"), env.get("ANTHROPIC_AUTH_TOKEN")
    if not base or not token:
        raise SystemExit(
            f"missing ANTHROPIC_BASE_URL or ANTHROPIC_AUTH_TOKEN in {path}")
    return base.rstrip("/"), token


def messages_url(base):
    return base + ("/messages" if base.endswith("/v1") else "/v1/messages")


class RateLimiter:
    """Rolling 60-second token budget shared by all worker threads."""

    def __init__(self, tokens_per_min):
        self.limit = tokens_per_min
        self.events = deque()
        self.lock = threading.Lock()

    def reserve(self, tokens):
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                if used + tokens <= self.limit or not self.events:
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05
            time.sleep(min(max(wait, 0.05), 1.0))


class Retryable(Exception):
    pass


class ErgoClient:
    """Anthropic Messages API over httpx, with bounded concurrency."""

    def __init__(self, base=None, token=None, model=MODEL, concurrency=4,
                 tokens_per_min=TOKEN_BUDGET_PER_MIN, timeout=120,
                 max_retries=6, settings_path=SETTINGS_PATH):
        if base is None or token is None:
            base, token = load_ergo_env(settings_path)
        self.url = messages_url(base)
        self.model = model
        self.limiter = RateLimiter(tokens_per_min)
        self.semaphore = threading.BoundedSemaphore(concurrency)
        self.max_retries = max_retries
        self.client = httpx.Client(
            timeout=timeout,
            headers={"x-api-key": token, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})

    def complete(self, system, user, max_tokens=300, temperature=0.8):
        """One message -> dict(text, input_tokens, output_tokens, model)."""
        self.limiter.reserve(len(system) // 4 + len(user) // 4
                             + max_tokens + 16)
        body = {"model": self.model, "max_tokens": max_tokens,
                "temperature": temperature, "system": system,
                "messages": [{"role": "user", "content": user}]}
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                with self.semaphore:
                    resp = self.client.post(self.url, json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last = Retryable(f"HTTP {resp.status_code}")
                elif resp.status_code >= 400:
                    raise RuntimeError(
                        f"ergo HTTP {resp.status_code}: {resp.text[:300]}")
                else:
                    data = resp.json()
                    text = "".join(
                        b.get("text", "") for b in data.get("content", [])
                        if b.get("type") == "text")
                    usage = data.get("usage") or {}
                    return {"text": text.strip(),
                            "input_tokens": (
                                usage.get("input_tokens", 0)
                                + usage.get("cache_read_input_tokens", 0)
                                + usage.get("cache_creation_input_tokens", 0)),
                            "output_tokens": usage.get("output_tokens", 0),
                            "model": data.get("model", self.model),
                            "stop_reason": data.get("stop_reason")}
            except (httpx.HTTPError, Retryable) as exc:
                last = exc
            if attempt < self.max_retries:
                time.sleep(min(60.0, 2.0 ** attempt) + random.random())
        raise RuntimeError(f"ergo request failed after retries: {last}")

    def close(self):
        self.client.close()


def progress(done, total, started, extra=""):
    elapsed = time.monotonic() - started
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("inf")
    print(f"[{done}/{total}] {rate:.2f}/s elapsed {elapsed:.0f}s "
          f"eta {eta:.0f}s {extra}", flush=True)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def row_key_for(index, row):
    return row.get("row_key") or f"{index}:{row.get('id', row.get('program_id', 'row'))}"


def existing_counts(path):
    """row_key -> number of wordings already written (resume support)."""
    counts = Counter()
    if not Path(path).exists():
        return counts
    for rec in read_jsonl(path):
        if rec.get("wording") and rec.get("row_key"):
            counts[rec["row_key"]] += 1
    return counts


def style_order(seed, index):
    order = list(range(len(STYLES)))
    random.Random(seed * 1_000_003 + index).shuffle(order)
    return order


def candidate_for(client, row, key, row_id, index, k, style_index, args):
    name, instruction = STYLES[style_index]
    formal = row.get("prompt")
    if not formal:
        raise ValueError(f"row {key} has no formal prompt")
    user = (f"{instruction}\n\nFormal program:\n{formal}\n\n"
            "Rewrite it now. Output only the wording.")
    out = client.complete(SYSTEM, user, max_tokens=args.max_tokens,
                          temperature=args.temperature)
    if out.get("stop_reason") == "max_tokens" and args.max_tokens < 4000:
        # The thinking model can spend the whole budget before the wording.
        out = client.complete(SYSTEM, user,
                              max_tokens=min(4000, args.max_tokens * 2),
                              temperature=args.temperature)
    text = " ".join(out["text"].split())
    if not text:
        raise ValueError("empty wording")
    if out.get("stop_reason") == "max_tokens":
        raise ValueError("wording still truncated at max_tokens")
    return {"row_key": key, "row_id": row_id, "source_index": index,
            "wording_index": k, "style": name, "wording": text,
            "formal_prompt": formal, "tree": row.get("tree"),
            "value": row.get("value"), "kind": row.get("kind"),
            "writer": "ergo", "writer_model": out["model"],
            "input_tokens": out["input_tokens"],
            "output_tokens": out["output_tokens"]}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=2, help="wordings per row")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max-tokens", type=int, default=1500,
                   help="ergo is a thinking model; leave room for reasoning")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--tokens-per-min", type=int, default=TOKEN_BUDGET_PER_MIN)
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--settings", default=str(SETTINGS_PATH))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows = read_jsonl(args.input)
    if args.limit is not None:
        rows = rows[:args.limit]
    counts = existing_counts(args.output)
    jobs = []
    for i, row in enumerate(rows):
        key = row_key_for(i, row)
        missing = args.n - counts.get(key, 0)
        if missing <= 0:
            continue
        order = style_order(args.seed, i)
        done = counts.get(key, 0)
        for j in range(missing):
            k = done + j
            jobs.append((row, key, row.get("id", row.get("program_id", key)),
                         i, k, order[k % len(order)]))
    total = len(jobs)
    print(f"rows={len(rows)} already_done={sum(counts.values())} "
          f"to_write={total} output={args.output}", flush=True)
    if not total:
        return 0
    client = ErgoClient(model=args.model, concurrency=args.concurrency,
                        tokens_per_min=args.tokens_per_min,
                        max_retries=args.retries,
                        settings_path=Path(args.settings))
    started = time.monotonic()
    written = failed = in_tok = out_tok = 0
    with open(args.output, "a") as out, \
            ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(candidate_for, client, row, key, row_id, i, k,
                               style_index, args): key
                   for row, key, row_id, i, k, style_index in jobs}
        for fut in as_completed(futures):
            key = futures[fut]
            try:
                rec = fut.result()
                out.write(json.dumps(rec) + "\n")
                out.flush()
                written += 1
                in_tok += rec["input_tokens"]
                out_tok += rec["output_tokens"]
            except Exception as exc:                # keep going, rerun retries
                failed += 1
                print(f"FAILED {key}: {exc}", file=sys.stderr, flush=True)
            done = written + failed
            if done % max(1, total // 20) == 0 or done == total:
                progress(done, total, started,
                         f"written={written} failed={failed} "
                         f"in_tok={in_tok} out_tok={out_tok}")
    elapsed = time.monotonic() - started
    print(json.dumps({"written": written, "failed": failed,
                      "input_tokens": in_tok, "output_tokens": out_tok,
                      "wall_clock_s": round(elapsed, 1)}), flush=True)
    client.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())