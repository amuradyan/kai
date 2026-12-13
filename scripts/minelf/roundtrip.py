#!/usr/bin/env python3
"""Round-trip check: natural wording -> formula -> the same RISC-V program.

Runs on the GPU machine.  For each candidate wording from
paraphrase.py, the decided checker is Qwen3-32B-FP8 served with vLLM offline
batch, thinking off.  It translates the wording into the formula grammar of
formula.py; we parse it, compile the original and reconstructed trees with
ctrl.compile_program, and accept only byte-identical code with equal value.

A local stand-in reader, `--reader ergo`, runs the same code path through the
ergo API.  It is labelled "ergo stand-in, not the decided checker" everywhere
it writes.  It exists so the pipeline can be exercised without a GPU.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ctrl  # noqa: E402
import formula  # noqa: E402

DECIDED_MODEL = "Qwen/Qwen3-32B-FP8"
ERGO_STANDIN_LABEL = "ergo stand-in, not the decided checker"

READER_SYSTEM = """\
You translate a natural-language description of a computation into the kai
formula language.  The description may be informal, but it determines one
exact program.  Preserve every number, function name, operation, operand
order, comparison, loop bound and step.  Output only the formula program, with
no explanation, no comments and no code fences."""


def _ex(wording, functions, main):
    return {"wording": wording,
            "formula": formula.render_formal((functions, main))}


def few_shot():
    """Hand-written wordings paired with canonical formulas."""
    f_cond = [{"name": "f", "params": ("x",),
               "body": ("cond", "<", "x", 10, ("*", "x", 2),
                        ("-", "x", 3))}]
    g_max = [{"name": "g", "params": ("x", "y"),
              "body": ("cond", ">=", "x", "y", "x", "y")}]
    f_sum = [{"name": "f", "params": ("x",),
              "body": ("loop",
                       [("set", "u", 0), ("set", "v", 1)],
                       ("<=", "v", "x"),
                       [("set", "u", ("+", "u", "v")),
                        ("set", "v", ("+", "v", 1))],
                       "u")}]
    g_gcd = [{"name": "g", "params": ("x", "y"),
              "body": ("loop", [], ("!=", "x", "y"),
                       [("if", ">", "x", "y",
                         [("set", "x", ("-", "x", "y"))],
                         [("set", "y", ("-", "y", "x"))])],
                       "x")}]
    f_clip = [{"name": "f", "params": ("x",),
               "body": ("loop",
                        [("set", "u", 0), ("set", "v", 1)],
                        ("<=", "v", "x"),
                        [("set", "u", ("+", "u", ("cond", "<", "v", 5,
                                                  "v", 5))),
                         ("set", "v", ("+", "v", 1))],
                        "u")}]
    return [
        _ex("Define f(x) as x times 2 if x is less than 10, otherwise x "
            "minus 3. Compute f(4).", f_cond, ("call", "f", (4,))),
        _ex("g(x, y) is x if x is at least y, otherwise y. What is g(7, 12) "
            "times 3?", g_max, ("*", ("call", "g", (7, 12)), 3)),
        _ex("Define f(x) to add up the numbers from one to x: start a total "
            "u at zero and a counter v at one; while v is at most x, add v "
            "to u and increase v by one; the result is u. Compute f(9).",
            f_sum, ("call", "f", (9,))),
        _ex("the greatest common divisor of eighty-four and thirty-six, by "
            "repeated subtraction", g_gcd, ("call", "g", (84, 36))),
        _ex("add up each number from one to nine, using the number itself "
            "while it is below five and five otherwise", f_clip,
            ("call", "f", (9,))),
    ]


def reader_user(wording):
    examples = "\n\n".join(
        f"Example {i}\nWording: {ex['wording']}\nFormula:\n{ex['formula']}"
        for i, ex in enumerate(few_shot(), 1))
    return (f"Grammar:\n{formula.GRAMMAR}\n{examples}\n\n"
            f"Now translate this wording.\nWording: {wording}\nFormula:")


def extract_formula(text):
    """Strip fences/preamble; keep from the first def/main to the end."""
    text = text.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if "\n" in text:
                first, rest = text.split("\n", 1)
                if first.strip().isalpha():
                    text = rest
        else:
            text = text.replace("```", "")
    text = re.sub(r"^\s*formula\s*:\s*", "", text, flags=re.IGNORECASE)
    starts = [i for i in (text.find("def "), text.find("main ")) if i >= 0]
    if starts:
        text = text[min(starts):]
    return text.strip()


class VllmReader:
    """The decided checker: Qwen3-32B-FP8, offline vLLM, thinking off."""

    def __init__(self, model=DECIDED_MODEL, tensor_parallel_size=1,
                 max_tokens=512, max_model_len=8192):
        from vllm import LLM, SamplingParams
        self.model = model
        self.llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size,
                       max_model_len=max_model_len,
                       gpu_memory_utilization=0.90,
                       enable_prefix_caching=True)
        self.sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        self.label = f"vLLM {model} (thinking off)"
        self.input_tokens = 0
        self.output_tokens = 0

    def translate(self, wordings):
        conversations = [
            [{"role": "system", "content": READER_SYSTEM},
             {"role": "user", "content": reader_user(w)}]
            for w in wordings
        ]
        try:
            outputs = self.llm.chat(conversations, self.sampling,
                                    chat_template_kwargs={"enable_thinking": False})
        except TypeError:                     # older vLLM without the kwarg
            outputs = self.llm.chat(conversations, self.sampling)
        self.input_tokens += sum(len(getattr(o, "prompt_token_ids", []) or [])
                                 for o in outputs)
        self.output_tokens += sum(len(o.outputs[0].token_ids) for o in outputs)
        return [o.outputs[0].text for o in outputs]


class ErgoReader:
    """Local stand-in only: same prompts and code path, ergo as reader."""

    def __init__(self, concurrency=4, max_tokens=2048, tokens_per_min=450_000,
                 settings_path=None):
        from paraphrase import ErgoClient
        kwargs = {"concurrency": concurrency, "tokens_per_min": tokens_per_min}
        if settings_path:
            kwargs["settings_path"] = Path(settings_path)
        self.client = ErgoClient(**kwargs)
        self.model = self.client.model
        self.max_tokens = max_tokens
        self.label = ERGO_STANDIN_LABEL
        self.input_tokens = 0
        self.output_tokens = 0

    def translate(self, wordings):
        out = []
        for wording in wordings:
            res = self.client.complete(READER_SYSTEM, reader_user(wording),
                                       max_tokens=self.max_tokens,
                                       temperature=0.0)
            self.input_tokens += res["input_tokens"]
            self.output_tokens += res["output_tokens"]
            out.append(res["text"])
        return out


def smoke_records():
    """Five tiny programs for setup_vllm.sh's smoke test."""
    f_add = [{"name": "f", "params": ("x",), "body": ("+", "x", 5)}]
        # (kept below as a list to stay in the interface's tuple form)
    f_cond = [{"name": "f", "params": ("x",),
               "body": ("cond", ">", "x", 3, ("*", "x", 2),
                        ("-", "x", 1))}]
    f_sum = [{"name": "f", "params": ("x",),
              "body": ("loop", [("set", "u", 0), ("set", "v", 1)],
                       ("<=", "v", "x"),
                       [("set", "u", ("+", "u", "v")),
                        ("set", "v", ("+", "v", 1))], "u")}]
    g_mul = [{"name": "g", "params": ("x", "y"), "body": ("*", "x", "y")}]
    g_gcd = [{"name": "g", "params": ("x", "y"),
              "body": ("loop", [], ("!=", "x", "y"),
                       [("if", ">", "x", "y",
                         [("set", "x", ("-", "x", "y"))],
                         [("set", "y", ("-", "y", "x"))])], "x")}]
    specs = [
        ("Define f(x) as x plus five. Compute f(7).", f_add,
         ("call", "f", (7,)), "plain"),
        ("f(x) is twice x when x is greater than three, otherwise x minus "
         "one. What is f(2)?", f_cond, ("call", "f", (2,)), "if"),
        ("Add up the numbers from one to five, using a counter v and a "
         "running total u.", f_sum, ("call", "f", (5,)), "loop"),
        ("Multiply six by seven.", g_mul, ("call", "g", (6, 7)), "plain"),
        ("the greatest common divisor of eighty-four and thirty-six, by "
         "repeated subtraction", g_gcd, ("call", "g", (84, 36)), "loop"),
    ]
    out = []
    for i, (wording, fns, main, kind) in enumerate(specs):
        out.append({"row_key": f"smoke:{i}", "row_id": f"smoke{i}",
                    "source_index": i, "wording_index": 0, "style": "smoke",
                    "wording": wording,
                    "tree": formula.tree_to_json(fns, main),
                    "kind": kind, "writer": "smoke"})
    return out


def candidate_id(rec, index):
    if rec.get("candidate_id"):
        return rec["candidate_id"]
    return (f"{rec.get('row_key', rec.get('row_id', index))}"
            f":{rec.get('wording_index', 0)}")


def done_ids(paths):
    done = set()
    for path in paths:
        if not Path(path).exists():
            continue
        with open(path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("candidate_id"):
                        done.add(rec["candidate_id"])
    return done


def check_one(rec, reader_text, reader_label, reader_model):
    """-> (accepted?, record).  Accept requires equal code AND equal value."""
    base = {k: rec.get(k) for k in ("row_key", "row_id", "source_index",
                                    "wording_index", "style", "wording",
                                    "kind")}
    base.update({"candidate_id": rec.get("candidate_id"),
                 "reader": reader_label, "reader_model": reader_model})
    try:
        original = formula.tree_from_json(rec["tree"])
    except Exception as exc:
        return False, {**base, "reason": f"source tree: {exc}"}
    text = extract_formula(reader_text)
    base["reader_formula"] = text
    try:
        parsed = formula.parse(text)
    except Exception as exc:
        return False, {**base, "reason": f"parse: {exc}"}
    try:
        original_code = ctrl.compile_program(*original)["code"]
    except Exception as exc:
        return False, {**base, "reason": f"source compile: {exc}"}
    try:
        parsed_code = ctrl.compile_program(*parsed)["code"]
    except Exception as exc:
        return False, {**base, "reason": f"compile: {exc}"}
    if parsed_code != original_code:
        return False, {**base, "reason": "code differs"}
    try:
        original_value = ctrl.value(*original)
        parsed_value = ctrl.value(*parsed)
    except Exception as exc:
        return False, {**base, "reason": f"value: {exc}"}
    if parsed_value != original_value:
        return False, {**base, "reason": "value differs"}
    return True, {**base, "tree": rec["tree"],
                  "parsed_tree": formula.tree_to_json(*parsed),
                  "value": original_value, "code_hex": original_code.hex(),
                  "reason": "ok"}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", help="candidates jsonl from paraphrase.py")
    p.add_argument("--output", default="roundtrip_accepted.jsonl")
    p.add_argument("--rejected", default="roundtrip_rejected.jsonl")
    p.add_argument("--reader", choices=("vllm", "ergo"), default="vllm")
    p.add_argument("--model", default=DECIDED_MODEL)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="ergo needs room for thinking; vLLM caps only")
    p.add_argument("--ergo-concurrency", type=int, default=4)
    p.add_argument("--tokens-per-min", type=int, default=450_000)
    p.add_argument("--settings", default=None)
    p.add_argument("--smoke", action="store_true",
                   help="five built-in rows; no --input needed")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        records = smoke_records()
    else:
        if not args.input:
            raise SystemExit("--input is required unless --smoke is used")
        records = read_jsonl(args.input)
    if args.limit is not None:
        records = records[:args.limit]
    for i, rec in enumerate(records):
        rec.setdefault("candidate_id", candidate_id(rec, i))
    done = done_ids([args.output, args.rejected])
    todo = [r for r in records if r["candidate_id"] not in done]
    print(f"reader={args.reader} model="
          f"{DECIDED_MODEL if args.reader == 'vllm' else 'ergo'} "
          f"records={len(records)} already_done={len(records) - len(todo)} "
          f"to_check={len(todo)}", flush=True)
    if not todo:
        return 0
    if args.reader == "vllm":
        reader = VllmReader(model=args.model,
                            tensor_parallel_size=args.tensor_parallel_size,
                            max_tokens=args.max_tokens,
                            max_model_len=args.max_model_len)
    else:
        reader = ErgoReader(concurrency=args.ergo_concurrency,
                            max_tokens=args.max_tokens,
                            tokens_per_min=args.tokens_per_min,
                            settings_path=args.settings)
    started = time.monotonic()
    accepted = rejected = 0
    with open(args.output, "a") as fout, open(args.rejected, "a") as frej:
        for start in range(0, len(todo), args.chunk_size):
            chunk = todo[start:start + args.chunk_size]
            try:
                texts = reader.translate([r["wording"] for r in chunk])
            except Exception as exc:
                texts = None
                error = f"reader: {exc}"
            for j, rec in enumerate(chunk):
                if texts is None:
                    ok, out = False, {
                        "candidate_id": rec["candidate_id"],
                        "row_key": rec.get("row_key"),
                        "wording_index": rec.get("wording_index"),
                        "style": rec.get("style"),
                        "wording": rec.get("wording"),
                        "reader": reader.label, "reader_model": reader.model,
                        "reason": error}
                else:
                    ok, out = check_one(rec, texts[j], reader.label,
                                        reader.model)
                if ok:
                    fout.write(json.dumps(out) + "\n")
                    fout.flush()
                    accepted += 1
                else:
                    frej.write(json.dumps(out) + "\n")
                    frej.flush()
                    rejected += 1
            done_n = min(start + args.chunk_size, len(todo))
            elapsed = time.monotonic() - started
            rate = done_n / elapsed if elapsed > 0 else 0.0
            eta = (len(todo) - done_n) / rate if rate > 0 else float("inf")
            print(f"[{done_n}/{len(todo)}] accepted={accepted} "
                  f"rejected={rejected} {rate:.2f}/s elapsed {elapsed:.0f}s "
                  f"eta {eta:.0f}s", flush=True)
    elapsed = time.monotonic() - started
    print(json.dumps({"reader": reader.label, "reader_model": reader.model,
                      "accepted": accepted, "rejected": rejected,
                      "reader_input_tokens": getattr(reader, "input_tokens",
                                                      None),
                      "reader_output_tokens": getattr(reader, "output_tokens",
                                                       None),
                      "wall_clock_s": round(elapsed, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())