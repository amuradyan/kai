#!/usr/bin/env python3
"""Independent check of the expressions dataset written by generate_expr_dataset.py.

Reads only the written files and the manifest. The expression parser, the
int32 evaluator, the instruction encodings and the program builder below are
written separately from the generator (only elf.py is shared, for the file
header and the QEMU runner). Every row's program is rebuilt from `expr`,
compared with target_hex and executed under QEMU. Every rule of
notes/Decisions for the expressions run.md is checked. One line per check;
non-zero exit on any failure. Standard library only.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TASK = "expr"
SEED = 20261209
TRAIN = "train_100k"
TESTS = ["test_new_values", "test_new_combinations", "test_deeper", "test_unseen_phrasings"]
PROBES = ["probe_new_combinations"]
FILES = [TRAIN] + TESTS + PROBES
TRAIN_ROWS, TEST_ROWS, PROBE_ROWS, VALIDATION_TAIL = 100_000, 2_000, 200, 500
N_NESTED = 50_000
OPS = ("+", "-", "*")
INT_MIN, INT_MAX = -2**31, 2**31 - 1
HELD_OUT = {"LN": (("+", "-"), ("-", "*"), ("*", "+")),
            "RN": (("+", "*"), ("-", "+"), ("*", "-"))}
HELD_OUT_COMBOS = {f"{s}:{i}{o}" for s in ("LN", "RN") for i, o in HELD_OUT[s]}
TRAIN_COMBOS = {f"{s}:{i}{o}" for s in ("LN", "RN")
                for i in OPS for o in OPS if (i, o) not in HELD_OUT[s]}
FOUR_LEAF = {"LLN", "LRN", "BB", "RLN"}
ALLOWED_SHAPES = {"L", "B", "LN", "RN", *FOUR_LEAF}
KEYS = ["id", "task", "prompt", "value", "target_hex", "code_hex", "digits", "phrasing",
        "shape", "ops", "combo", "operands", "expr", "held_out_combo"]
TYPES = {"id": str, "task": str, "prompt": str, "value": int, "target_hex": str,
         "code_hex": str, "digits": int, "phrasing": int, "shape": str, "ops": str,
         "combo": str, "operands": list, "expr": str, "held_out_combo": bool}
HEX = re.compile(r"(?:[0-9a-f]{2})+")

# Phrasings, copied from the specification/prior run rather than imported.
L_PHRASINGS = [
    "Write a program that returns {n}", "Write a program that exits with {n}",
    "Write a program that exits with code {n}", "Write a program whose exit code is {n}",
    "Write a program that exits with status {n}", "Create a program that returns {n}",
    "Create a program whose exit status is {n}", "Make a program that exits with code {n}",
    "Generate a program that returns {n}", "Give me a program that exits with status {n}",
    "I need a program that returns {n}", "Return {n} from a program",
    "Exit with code {n}", "A program that returns {n}",
    "Program returning {n} as its exit code", "Write an executable that returns {n}",
    "Build an executable whose exit code is {n}",
    "Write a program that terminates with exit status {n}",
    "Please write a program that returns the value {n}",
    "The program should exit with the value {n}",
    "Produce a program that finishes with exit code {n}",
    "Can you write a program that quits with status {n}?",
    "Write a binary whose return value is {n}",
    "I want an executable that ends by returning {n}",
    "Exit status {n} is what the program must report",
]
EXPR_FRAMES = [
    "What is {e}?", "Compute {e}", "Evaluate {e}", "A program that returns {e}",
    "Write a program that returns {e}", "Write a program that computes {e}",
    "Calculate {e}", "What does {e} equal?", "Give me a program that returns {e}",
    "The result of {e}", "A program computing {e}", "Please compute {e}",
    "What's the value of {e}?", "Can you evaluate {e}?", "{e} = ?",
    "Build a program that outputs {e}",
]
ALL_PHRASINGS = L_PHRASINGS + EXPR_FRAMES
L_SEEN, L_HELD = set(range(0, 20)), set(range(20, 25))
EXPR_SEEN, EXPR_HELD = set(range(25, 37)), set(range(37, 41))

# Instruction encodings, written out independently from the generator's table.
LI_T0_10, LI_A7_93, ECALL = "9302a000", "9308d005", "73000000"
LI = {"a0": "13050000", "a1": "93050000", "a2": "13060000"}
MUL_T0 = {"a0": "33055502", "a1": "b3855502", "a2": "33065602"}
ADDI = {"a0": {d: f"1305{d:x}500" for d in range(10)},
        "a1": {d: f"9385{d:x}500" for d in range(10)},
        "a2": {d: f"1306{d:x}600" for d in range(10)}}
OP_CODE = {(0, 1): {"+": "3305b500", "-": "3305b540", "*": "3305b502"},
           (1, 2): {"+": "b385c500", "-": "b385c540", "*": "b385c502"}}
REG = ("a0", "a1", "a2")


# --------------------------------------------------------------------------
# Independent expression parser: canonical infix, nested nodes in parentheses
# --------------------------------------------------------------------------
def parse_expr(text):
    text = text.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text) if str(int(text)) == text else None
    if text[0] == "(":
        depth = 0
        for i, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if depth == 0:
                if i == len(text) - 1:
                    return parse_expr(text[1:-1])
                break
            if depth < 0:
                return None
    depth, found = 0, []
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
        elif depth == 0 and ch in OPS:
            found.append(i)
    if depth != 0 or len(found) != 1:
        return None
    i = found[0]
    left, right = parse_expr(text[:i]), parse_expr(text[i + 1:])
    if left is None or right is None:
        return None
    return (text[i], left, right)


def render(e, words=False) -> str:
    def child(x):
        return str(x) if isinstance(x, int) else "(" + render(x, words) + ")"
    if isinstance(e, int):
        return str(e)
    op = {"+": "plus", "-": "minus", "*": "times"}[e[0]] if words else e[0]
    return f"{child(e[1])} {op} {child(e[2])}"


def operands(e) -> list:
    return [e] if isinstance(e, int) else operands(e[1]) + operands(e[2])


def evaluate(e):
    if isinstance(e, int):
        return e
    a, b = evaluate(e[1]), evaluate(e[2])
    if a is None or b is None:
        return None
    value = a + b if e[0] == "+" else a - b if e[0] == "-" else a * b
    return value if INT_MIN <= value <= INT_MAX else None


def shape_of(e) -> str:
    if isinstance(e, int):
        return "L"
    _, left, right = e
    l_leaf, r_leaf = isinstance(left, int), isinstance(right, int)
    if l_leaf and r_leaf:
        return "B"
    if r_leaf and isinstance(left, tuple):
        ll, lr = left[1], left[2]
        if isinstance(ll, int) and isinstance(lr, int):
            return "LN"
        if isinstance(lr, int) and isinstance(ll, tuple) \
                and isinstance(ll[1], int) and isinstance(ll[2], int):
            return "LLN"
        if isinstance(ll, int) and isinstance(lr, tuple) \
                and isinstance(lr[1], int) and isinstance(lr[2], int):
            return "LRN"
        return "OTHER"
    if l_leaf and isinstance(right, tuple):
        rl, rr = right[1], right[2]
        if isinstance(rl, int) and isinstance(rr, int):
            return "RN"
        if isinstance(rr, int) and isinstance(rl, tuple) \
                and isinstance(rl[1], int) and isinstance(rl[2], int):
            return "RLN"
        return "OTHER"
    if isinstance(left, tuple) and isinstance(right, tuple):
        if all(isinstance(x, int) for x in (left[1], left[2], right[1], right[2])):
            return "BB"
    return "OTHER"


def ops_of(e) -> str:
    if isinstance(e, int):
        return ""
    return ops_of(e[1]) + ops_of(e[2]) + e[0]


def instruction_count(e) -> int:
    if isinstance(e, int):
        return 1 + 2 * len(str(e))
    return instruction_count(e[1]) + instruction_count(e[2]) + 1


def build_code(e, i=0) -> bytes:
    if i >= len(REG):
        raise ValueError("expression needs a3")
    if isinstance(e, int):
        parts = [LI[REG[i]]]
        for d in str(e):
            parts += [MUL_T0[REG[i]], ADDI[REG[i]][int(d)]]
        return b"".join(bytes.fromhex(h) for h in parts)
    return b"".join((build_code(e[1], i), build_code(e[2], i + 1),
                     bytes.fromhex(OP_CODE[(i, i + 1)][e[0]])))


def build_program(e) -> bytes:
    return b"".join(bytes.fromhex(h) for h in (LI_T0_10,)) + build_code(e) \
        + b"".join(bytes.fromhex(h) for h in (LI_A7_93, ECALL))


def digit_count(n: int) -> int:
    return len(str(n))


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & ((1 << 64) - 1)
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & ((1 << 64) - 1)
    return x ^ (x >> 31)


def is_reserved(v: int) -> bool:
    return v >= 1000 and splitmix64(v + SEED) % 5 == 0


def say(msg=""):
    print(msg, flush=True)


def prompt_style(row, tree):
    """'literal' for L rows, 'symbols'/'words' for expression rows, False if invalid."""
    phrasing = row["phrasing"]
    if isinstance(tree, int):
        if not 0 <= phrasing < len(L_PHRASINGS):
            return False
        return "literal" if row["prompt"] == L_PHRASINGS[phrasing].format(n=tree) else False
    if not len(L_PHRASINGS) <= phrasing < len(ALL_PHRASINGS):
        return False
    frame = ALL_PHRASINGS[phrasing]
    if row["prompt"] == frame.format(e=render(tree, words=False)):
        return "symbols"
    if row["prompt"] == frame.format(e=render(tree, words=True)):
        return "words"
    return False


def row_facts(row, split: str, index: int) -> dict:
    """Every per-row rule as a boolean; parsing/building happens once per row."""
    facts = {}
    facts["keys are exactly the schema, in order"] = list(row) == KEYS
    facts["field types"] = all(k in row and type(row[k]) is t for k, t in TYPES.items())
    facts["id is <split>-<zero-padded index>"] = bool(
        re.fullmatch(re.escape(split) + r"-\d{6,}", str(row.get("id", "")))) \
        and str(row.get("id", "")).rsplit("-", 1)[-1].isdigit() \
        and int(str(row["id"]).rsplit("-", 1)[1]) == index
    facts["task is 'expr'"] = row.get("task") == TASK
    value = row.get("value")
    facts["value is a signed 32-bit integer"] = type(value) is int and INT_MIN <= value <= INT_MAX
    target, code = row.get("target_hex", ""), row.get("code_hex", "")
    facts["target_hex and code_hex are lowercase even-length hex"] = bool(
        HEX.fullmatch(target) and HEX.fullmatch(code))
    facts["hex uses only the token alphabet"] = set(target + code) <= set(elf.HEX_ALPHABET)
    tree = parse_expr(row.get("expr", ""))
    facts["expr parses as a canonical expression"] = tree is not None
    if tree is None:
        return facts
    facts["expr is canonical infix with nested parentheses"] = render(tree) == row.get("expr")
    leaves = operands(tree)
    facts["operands are the literals left to right"] = row.get("operands") == leaves
    facts["all literals are non-negative"] = all(type(v) is int and v >= 0 for v in leaves)
    shape, ops = shape_of(tree), ops_of(tree)
    facts["shape is one of the eight allowed shapes"] = shape in ALLOWED_SHAPES
    facts["shape matches the expression"] = row.get("shape") == shape
    facts["ops are in instruction order"] = row.get("ops") == ops
    facts["combo is shape:ops"] = row.get("combo") == f"{shape}:{ops}"
    facts["digits is the longest operand's digit count"] = row.get("digits") == max(
        digit_count(v) for v in leaves)
    facts["operand digit counts fit the shape"] = (
        len(leaves) == 1 and 1 <= digit_count(leaves[0]) <= 8) if shape == "L" else (
        len(leaves) in (2, 3, 4) and all(1 <= digit_count(v) <= 6 for v in leaves))
    facts["value equals the evaluated expression (int32 at every node)"] = evaluate(tree) == value
    expected_held = shape in HELD_OUT and len(ops) == 2 and (ops[0], ops[1]) in HELD_OUT[shape]
    facts["held_out_combo marks exactly the six never-trained combinations"] = \
        row.get("held_out_combo") is expected_held
    try:
        rebuilt = build_program(tree)
        facts["code_hex is the program rebuilt from expr"] = code == rebuilt.hex()
        facts["target_hex is elf.build(code)"] = target == elf.to_hex(elf.build(bytes.fromhex(code)))
        facts["code length is 8*(3 + instruction count) hex digits"] = \
            len(code) == 8 * (3 + instruction_count(tree))
        facts["target length is 240 + code length"] = len(target) == 240 + len(code)
        facts["size fields equal the real file length"] = \
            elf.size_fields(bytes.fromhex(target)) == (len(target) // 2,) * 2
    except (ValueError, IndexError, KeyError):
        facts["code_hex is the program rebuilt from expr"] = False
    style = prompt_style(row, tree)
    facts["prompt matches the phrasing and one operator style"] = style is not False
    if shape == "L":
        allowed = L_HELD if split == "test_unseen_phrasings" else L_SEEN
    else:
        allowed = EXPR_HELD if split == "test_unseen_phrasings" else EXPR_SEEN
    facts["phrasing is allowed for this file"] = row.get("phrasing") in allowed
    return facts


ROW_RULE_NAMES = [
    "keys are exactly the schema, in order",
    "field types",
    "id is <split>-<zero-padded index>",
    "task is 'expr'",
    "value is a signed 32-bit integer",
    "target_hex and code_hex are lowercase even-length hex",
    "hex uses only the token alphabet",
    "expr parses as a canonical expression",
    "expr is canonical infix with nested parentheses",
    "operands are the literals left to right",
    "all literals are non-negative",
    "shape is one of the eight allowed shapes",
    "shape matches the expression",
    "ops are in instruction order",
    "combo is shape:ops",
    "digits is the longest operand's digit count",
    "operand digit counts fit the shape",
    "value equals the evaluated expression (int32 at every node)",
    "held_out_combo marks exactly the six never-trained combinations",
    "code_hex is the program rebuilt from expr",
    "target_hex is elf.build(code)",
    "code length is 8*(3 + instruction count) hex digits",
    "target length is 240 + code length",
    "size fields equal the real file length",
    "prompt matches the phrasing and one operator style",
    "phrasing is allowed for this file",
]


def load(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=REPO / "dataset" / "processed" / "expr")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-execution", action="store_true", help="check files only, do not run QEMU")
    return ap.parse_args(argv)


def _execute(item):
    key, value, target_hex = item
    r = elf.run(bytes.fromhex(target_hex))
    return key, value, r.exit_value, r.returncode


def main(argv=None) -> int:
    p = parse_args(argv)
    t_start = time.perf_counter()
    rep = Report()
    expected_rows = {TRAIN: TRAIN_ROWS, **{t: TEST_ROWS for t in TESTS}, PROBES[0]: PROBE_ROWS}

    say(f"checking {p.dir}")
    manifest = json.loads((p.dir / "manifest.json").read_text())
    rep.check("manifest task is 'expr'", [] if manifest.get("task") == TASK else [manifest.get("task")])
    rep.check("manifest seed is 20261209", [] if manifest.get("seed") == SEED else [manifest.get("seed")])
    rep.check("manifest test_splits", [] if manifest.get("test_splits") == TESTS else [manifest.get("test_splits")])
    rep.check("manifest probe_splits", [] if manifest.get("probe_splits") == PROBES else [manifest.get("probe_splits")])
    rep.check("manifest train_splits", [] if manifest.get("train_splits") == [TRAIN] else [manifest.get("train_splits")])
    rep.check("manifest lists the six held-out combinations",
              [] if set(manifest.get("held_out_combinations", [])) == HELD_OUT_COMBOS
              and len(manifest.get("held_out_combinations", [])) == 6 else [manifest.get("held_out_combinations")])
    rep.check("manifest lists the twelve trained combinations",
              [] if set(manifest.get("trained_combinations", [])) == TRAIN_COMBOS else ["differs"])
    rep.check("manifest phrasing list has 25 L phrasings and 16 expression frames",
              [] if manifest.get("L_phrasings") == L_PHRASINGS
              and manifest.get("expr_frames") == EXPR_FRAMES
              and manifest.get("phrasings") == ALL_PHRASINGS else ["differs"])
    rep.check("manifest seen/held-out phrasing sets",
              [] if manifest.get("seen_phrasings") == {"L": sorted(L_SEEN), "expr": sorted(EXPR_SEEN)}
              and manifest.get("held_out_phrasings") == {"L": sorted(L_HELD), "expr": sorted(EXPR_HELD)}
              else ["differs"])
    rep.check("manifest instruction table has 18 entries",
              [] if len(manifest.get("instruction_table", [])) == 18 else [len(manifest.get("instruction_table", []))])
    names = [Path(f).stem for f in manifest.get("files", {})]
    rep.check("manifest lists exactly the six data files",
              [] if sorted(names) == sorted(FILES) else [sorted(names)])
    rep.check("every listed file exists", [n for n in names if not (p.dir / f"{n}.jsonl").exists()])
    rep.check("no unlisted .jsonl file in the directory",
              sorted(f.stem for f in p.dir.glob("*.jsonl") if f.stem not in names))
    rep.check("sha256 of every file equals the manifest",
              [n for n in names if hashlib.sha256((p.dir / f"{n}.jsonl").read_bytes()).hexdigest()
               != manifest.get("sha256", {}).get(f"{n}.jsonl")])

    say("\nloading")
    data = {name: load(p.dir / f"{name}.jsonl") for name in progress(FILES, len(FILES), "load")}

    say("\nper-row invariants")
    bad = {name: {rule: [] for rule in ROW_RULE_NAMES} for name in FILES}
    styles = {name: Counter() for name in FILES}
    for name in FILES:
        rows = data[name]
        for i, row in enumerate(rows):
            facts = row_facts(row, name, i)
            for rule in ROW_RULE_NAMES:
                if not facts.get(rule, False):
                    bad[name][rule].append(row.get("id", i))
            tree = parse_expr(row.get("expr", ""))
            styles[name][prompt_style(row, tree) if tree is not None else False] += 1
        say(f" {name}.jsonl ({len(rows):,} rows)")
        for rule in ROW_RULE_NAMES:
            rep.check(rule, bad[name][rule], len(rows))
        rep.check("row count is the specified size",
                  [] if len(rows) == expected_rows[name] else [(len(rows), expected_rows[name])])
        rep.check("manifest row count matches",
                  [] if manifest["files"][f"{name}.jsonl"]["rows"] == len(rows) else ["differs"])
        rep.check("expressions are unique within the file",
                  [e for e, c in Counter(r["expr"] for r in rows).items() if c > 1], len(rows))
        rep.check("both operator styles occur in the file",
                  [] if styles[name]["symbols"] and styles[name]["words"] else [dict(styles[name])])
        rep.check("manifest shape histogram matches",
                  [] if manifest["shape_histograms"].get(f"{name}.jsonl") == shape_histogram(rows) else ["differs"])
        rep.check("manifest combo histogram matches",
                  [] if manifest["combo_histograms"].get(f"{name}.jsonl") == combo_histogram(rows) else ["differs"])
        rep.check("manifest digit histogram matches",
                  [] if manifest["digit_histograms"].get(f"{name}.jsonl") == digit_histogram(rows) else ["differs"])
        rep.check("manifest per-operation digit histograms match",
                  [] if manifest["digit_histograms_by_operation"].get(f"{name}.jsonl")
                  == op_digit_histograms(rows) else ["differs"])
        rep.check("manifest phrasing set matches",
                  [] if manifest["phrasing_sets"].get(f"{name}.jsonl")
                  == sorted({r["phrasing"] for r in rows}) else ["differs"])
        rep.check("manifest target length set matches",
                  [] if manifest["target_hex_lengths"].get(f"{name}.jsonl")
                  == sorted({len(r["target_hex"]) for r in rows}) else ["differs"])
        rep.check("manifest longest target matches",
                  [] if manifest["files"][f"{name}.jsonl"]["longest_target_hex"]
                  == max(len(r["target_hex"]) for r in rows) else ["differs"])
        rep.info(f"{name}: longest target", f"{max(len(r['target_hex']) for r in rows)} hex digits")
        rep.info(f"{name}: target lengths", " ".join(map(str, sorted({len(r['target_hex']) for r in rows}))))

    say("\ntraining mix and held-out combinations")
    train = data[TRAIN]
    train_shapes = Counter(r["shape"] for r in train)
    rep.check("train: 20,000 L rows", [] if train_shapes["L"] == 20_000 else [train_shapes["L"]])
    rep.check("train: 30,000 B rows", [] if train_shapes["B"] == 30_000 else [train_shapes["B"]])
    b_ops = Counter(r["ops"] for r in train if r["shape"] == "B")
    rep.check("train: 10,000 B rows per operation",
              [] if b_ops == Counter({"+": 10_000, "-": 10_000, "*": 10_000}) else [dict(b_ops)])
    nested = Counter(r["combo"] for r in train if r["shape"] in ("LN", "RN"))
    rep.check("train: 50,000 LN/RN rows over the 12 trained combinations",
              [] if set(nested) <= TRAIN_COMBOS and sum(nested.values()) == N_NESTED else [dict(nested)])
    rep.check("train: equal shares over trained combinations (4 x 4,166 and 8 x 4,167)",
              [] if Counter(nested.values()) == {4166: 4, 4167: 8} else [Counter(nested.values())])
    rep.check("train: no held-out combination",
              [r["id"] for r in train if r["combo"] in HELD_OUT_COMBOS])
    rep.check("train: no held-out phrasing",
              [r["id"] for r in train if r["phrasing"] in L_HELD | EXPR_HELD])

    tnv = data["test_new_values"]
    tnv_shapes = Counter(r["shape"] for r in tnv)
    rep.check("test_new_values: 400 L rows", [] if tnv_shapes["L"] == 400 else [tnv_shapes["L"]])
    rep.check("test_new_values: 600 B rows", [] if tnv_shapes["B"] == 600 else [tnv_shapes["B"]])
    b_ops = Counter(r["ops"] for r in tnv if r["shape"] == "B")
    rep.check("test_new_values: 200 B rows per operation",
              [] if b_ops == Counter({"+": 200, "-": 200, "*": 200}) else [dict(b_ops)])
    nested = Counter(r["combo"] for r in tnv if r["shape"] in ("LN", "RN"))
    rep.check("test_new_values: 1,000 LN/RN rows over trained combinations",
              [] if set(nested) <= TRAIN_COMBOS and sum(nested.values()) == 1000 else [dict(nested)])
    rep.check("test_new_values: equal shares (8 x 83 and 4 x 84)",
              [] if Counter(nested.values()) == {83: 8, 84: 4} else [Counter(nested.values())])
    rep.check("test_new_values: no held-out combination",
              [r["id"] for r in tnv if r["combo"] in HELD_OUT_COMBOS])
    rep.check("test_new_values: every operand has at least 4 digits",
              [r["id"] for r in tnv if any(digit_count(v) < 4 for v in r["operands"])])
    rep.check("test_new_values: L operands have 4-8 digits",
              [r["id"] for r in tnv if r["shape"] == "L"
               and not 4 <= digit_count(r["operands"][0]) <= 8])
    rep.check("test_new_values: expression operands have 4-6 digits",
              [r["id"] for r in tnv if r["shape"] != "L"
               and not all(4 <= digit_count(v) <= 6 for v in r["operands"])])

    tnc = data["test_new_combinations"]
    tnc_counts = Counter(r["combo"] for r in tnc)
    rep.check("test_new_combinations: only the six held-out combinations",
              [] if set(tnc_counts) == HELD_OUT_COMBOS else [sorted(set(tnc_counts) ^ HELD_OUT_COMBOS)])
    rep.check("test_new_combinations: equal shares (4 x 333 and 2 x 334)",
              [] if Counter(tnc_counts.values()) == {333: 4, 334: 2} else [Counter(tnc_counts.values())])
    rep.check("test_new_combinations: every row flagged held_out_combo",
              [r["id"] for r in tnc if r["held_out_combo"] is not True])

    probe = data[PROBES[0]]
    probe_counts = Counter(r["combo"] for r in probe)
    rep.check("probe: only the six held-out combinations",
              [] if set(probe_counts) == HELD_OUT_COMBOS else [sorted(set(probe_counts) ^ HELD_OUT_COMBOS)])
    rep.check("probe: equal shares (4 x 33 and 2 x 34)",
              [] if Counter(probe_counts.values()) == {33: 4, 34: 2} else [Counter(probe_counts.values())])
    rep.check("probe: every row flagged held_out_combo",
              [r["id"] for r in probe if r["held_out_combo"] is not True])

    deeper = data["test_deeper"]
    deeper_shapes = Counter(r["shape"] for r in deeper)
    rep.check("test_deeper: 500 rows of each four-leaf shape",
              [] if deeper_shapes == Counter({s: 500 for s in FOUR_LEAF}) else [dict(deeper_shapes)])
    rep.check("test_deeper: every row has four operands",
              [r["id"] for r in deeper if len(r["operands"]) != 4])
    rep.check("test_deeper: no row flagged held_out_combo",
              [r["id"] for r in deeper if r["held_out_combo"] is not False])
    triples = {"".join(t) for t in itertools.product(OPS, repeat=3)}
    for shape in sorted(FOUR_LEAF):
        counts = Counter(r["ops"] for r in deeper if r["shape"] == shape)
        rep.check(f"test_deeper {shape}: all 27 operation triples occur",
                  [] if set(counts) == triples else [sorted(triples - set(counts))])
        rep.check(f"test_deeper {shape}: equal shares (13 x 18 and 14 x 19)",
                  [] if Counter(counts.values()) == {18: 13, 19: 14} else [Counter(counts.values())])

    say("\npaired phrasing test")
    twin = data["test_unseen_phrasings"]
    same_fields = ["expr", "operands", "value", "target_hex", "code_hex", "digits",
                   "shape", "ops", "combo", "held_out_combo"]
    rep.check("test_unseen_phrasings has the same rows as test_new_values",
              [] if len(twin) == len(tnv) else [(len(twin), len(tnv))])
    rep.check("paired rows agree in expression, operands, value, code and shape",
              [twin[i]["id"] for i in range(min(len(tnv), len(twin)))
               if any(twin[i][k] != tnv[i][k] for k in same_fields)], len(twin))
    rep.check("paired rows differ in id, prompt and phrasing",
              [twin[i]["id"] for i in range(min(len(tnv), len(twin)))
               if twin[i]["id"] == tnv[i]["id"] or twin[i]["prompt"] == tnv[i]["prompt"]
               or twin[i]["phrasing"] == tnv[i]["phrasing"]], len(twin))
    rep.check("paired rows use the same operator style",
              [twin[i]["id"] for i in range(min(len(tnv), len(twin)))
               if prompt_style(twin[i], parse_expr(twin[i]["expr"]))
               != prompt_style(tnv[i], parse_expr(tnv[i]["expr"]))], len(twin))

    say("\ncross-file invariants")
    sets = {name: {r["expr"] for r in rows} for name, rows in data.items()}
    for i, a in enumerate(FILES):
        for b in FILES[i + 1:]:
            if {a, b} == {"test_new_values", "test_unseen_phrasings"}:
                continue
            rep.check(f"{a} and {b} share no expression", sorted(sets[a] & sets[b]))
    for name in TESTS + PROBES:
        rep.check(f"{name}: every 4+ digit operand is from the reserved pool",
                  [r["id"] for r in data[name] for v in r["operands"] if v >= 1000 and not is_reserved(v)])
    rep.check("train: no 4+ digit operand is from the reserved pool",
              [r["id"] for r in train for v in r["operands"] if v >= 1000 and is_reserved(v)])
    rep.check("no shape outside the eight allowed shapes (nothing needs a3)",
              [r["id"] for rows in data.values() for r in rows if r["shape"] not in ALLOWED_SHAPES])

    say("\nvalidation tail")
    tail = train[-VALIDATION_TAIL:]
    rep.check("validation tail is the last 500 training rows",
              [] if len(tail) == VALIDATION_TAIL else [len(tail)])
    rep.check("validation tail holds every trained shape",
              [] if {r["shape"] for r in tail} == {"L", "B", "LN", "RN"}
              else [sorted({r["shape"] for r in tail})])
    validation = manifest.get("validation", {})
    rep.check("manifest names the validation file and row count",
              [] if validation.get("file") == TRAIN and validation.get("rows") == VALIDATION_TAIL
              else [validation])
    rep.check("manifest validation shape histogram matches",
              [] if validation.get("shape_histogram") == shape_histogram(tail) else ["differs"])
    rep.info("validation shape histogram", str(shape_histogram(tail)))

    train_lengths = {len(r["target_hex"]) for r in train}
    rep.info("training target sizes", " ".join(map(str, sorted(train_lengths))))
    for name in TESTS + PROBES:
        unseen = sorted({len(r["target_hex"]) for r in data[name]} - train_lengths)
        rep.info(f"{name}: target sizes not in training", " ".join(map(str, unseen)) or "none")

    if p.skip_execution:
        rep.info("QEMU execution", "SKIPPED (--skip-execution)")
    else:
        say("\nexecuting every row's program under QEMU")
        if not elf.qemu_available():
            rep.check("qemu-riscv64 is on PATH", ["missing"])
        else:
            sample = [(f"{name}:{r['id']}", r["value"], r["target_hex"])
                      for name in FILES for r in data[name]]
            with multiprocessing.Pool(p.workers) as pool:
                results = list(progress(pool.imap(_execute, sample, chunksize=64), len(sample), "qemu"))
            rep.check("every row was executed",
                      [] if len(results) == sum(len(r) for r in data.values()) else [len(results)])
            for name in FILES:
                mine = [r for r in results if r[0].startswith(name + ":")]
                rep.check(f"{name}: exit value equals the row's value",
                          [(k, v, got) for k, v, got, _ in mine if got != v], len(mine))
                rep.check(f"{name}: process exit code equals value mod 256",
                          [(k, v, rc) for k, v, _, rc in mine if rc != v % 256], len(mine))

    say(f"\n{rep.passed} checks passed, {rep.failures} failed, "
        f"{time.perf_counter() - t_start:.1f}s")
    say("RESULT: " + ("FAIL" if rep.failures else "OK"))
    return 1 if rep.failures else 0


def histogram(values) -> dict:
    return {str(k): c for k, c in sorted(Counter(values).items())}


def combo_histogram(rows) -> dict:
    return {str(k): c for k, c in sorted(Counter(r["combo"] for r in rows).items())}


def shape_histogram(rows) -> dict:
    return {str(k): c for k, c in sorted(Counter(r["shape"] for r in rows).items())}


def digit_histogram(rows) -> dict:
    return {str(k): c for k, c in sorted(Counter(r["digits"] for r in rows).items())}


def phrasing_histogram(rows) -> dict:
    return {str(k): c for k, c in sorted(Counter(r["phrasing"] for r in rows).items())}


def target_length_histogram(rows) -> dict:
    return {str(k): c for k, c in sorted(Counter(len(r["target_hex"]) for r in rows).items())}


def op_digit_histograms(rows) -> dict:
    return {op: digit_histogram([r for r in rows if op in r["ops"]]) for op in OPS}


def progress(items, total, label, every=1.0):
    t0 = last = time.perf_counter()
    done = 0
    for done, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        if now - last >= every or done == total:
            last = now
            say(f"  [{label}] {done:>7,}/{total:,} ({100 * done / max(total, 1):5.1f}%)  "
                f"elapsed {now - t0:6.1f}s  rate {done / max(now - t0, 1e-9):8,.0f}/s")
    if not done:
        say(f"  [{label}] nothing to do")


class Report:
    def __init__(self):
        self.failures = 0
        self.passed = 0

    def check(self, name: str, bad, total=None):
        bad = list(bad)
        scope = f" ({total:,} checked)" if total is not None else ""
        if bad:
            self.failures += 1
            say(f"  FAIL  {name}{scope}: {len(bad):,} offending, e.g. {bad[:5]}")
        else:
            self.passed += 1
            say(f"  ok    {name}{scope}")

    def info(self, name: str, detail=""):
        say(f"  info  {name}{': ' + detail if detail else ''}")


if __name__ == "__main__":
    sys.exit(main())