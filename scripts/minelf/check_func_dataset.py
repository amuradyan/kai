#!/usr/bin/env python3
"""Independent check of the functions dataset written by generate_func_dataset.py.

Reads only the written files and the manifest. The parser, evaluator, compiler,
structural reader and machine-mutant builder below are written from
notes/Decisions for the functions run.md; only elf.py is shared with the
generator. Every row's program is rebuilt from its recorded structure, every
distinct program is executed under QEMU, and every split rule is checked.
Rule 10's mutants are built here and run under QEMU, not in an emulator.
One numbered line per check; non-zero exit on any failure.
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
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SEED = 20261210
TRAIN = "train_100k"
TEST_SPLITS = ["test_new_values", "test_control", "test_new_combinations",
               "test_deeper", "test_unseen_phrasings", "test_retention"]
PROBE_SPLITS = ["probe_new_combinations"]
FILES = [TRAIN] + TEST_SPLITS + PROBE_SPLITS
TRAIN_ROWS, TEST_ROWS, PROBE_ROWS, VALIDATION_TAIL = 100_000, 2_000, 200, 500
OPS = ("+", "-", "*")
OP_WORDS = {"+": "plus", "-": "minus", "*": "times"}
INT_MIN, INT_MAX = -2**31, 2**31 - 1
CAP = 704
HELD_OUT = {"LN": (("+", "-"), ("-", "*"), ("*", "+")),
            "RN": (("+", "*"), ("-", "+"), ("*", "-"))}
TRAIN_COMBOS = {f"{s}:{i}{o}" for s in ("LN", "RN")
                for i in OPS for o in OPS if (i, o) not in HELD_OUT[s]}

# Independent instruction table, from the spec.
def B(h):
    return bytes.fromhex(h)


LI_T0_10, LI_A7_93, ECALL = B("9302a000"), B("9308d005"), B("73000000")
LI_REG = {"a0": B("13050000"), "a1": B("93050000"), "a2": B("13060000")}
MUL_T0 = {"a0": B("33055502"), "a1": B("b3855502"), "a2": B("33065602")}
ADDI = {"a0": {d: B(f"1305{d:x}500") for d in range(10)},
        "a1": {d: B(f"9385{d:x}500") for d in range(10)},
        "a2": {d: B(f"1306{d:x}600") for d in range(10)}}
OP_CODE = {(0, 1): {"+": B("3305b500"), "-": B("3305b540"), "*": B("3305b502")},
           (1, 2): {"+": B("b385c500"), "-": B("b385c540"), "*": B("b385c502")}}
MV_T1_A0, MV_T2_A1 = B("13030500"), B("93830500")
PARAM = {("x", 0): B("13050300"), ("x", 1): B("93050300"), ("x", 2): B("13060300"),
         ("y", 0): B("13850300"), ("y", 1): B("93850300"), ("y", 2): B("13860300")}
RET = B("67800000")
MV_S0_A0, MV_A1_A0, MV_A0_S0 = B("13040500"), B("93050500"), B("13050400")
REG = ("a0", "a1", "a2")


def jal(rd, imm):
    u = imm & 0x1FFFFF
    word = (((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21 | ((u >> 11) & 1) << 20
            | ((u >> 12) & 0xFF) << 12 | (rd << 7) | 0x6F)
    return word.to_bytes(4, "little")


# Phrasings copied from the specification, not imported.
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
DEF_FRAMES = [
    "Define {h} as {b}.", "Let {h} be {b}.", "{h} = {b}.", "Suppose {h} = {b}.",
    "The function {h} is {b}.", "Take {h} to be {b}.", "Given {h} = {b}.", "{h} := {b}.",
    "Consider {h} = {b}.", "When I write {h}, I mean {b}.", "Say {h} is {b}.",
    "{h} stands for {b}.",
]
L_SEEN, L_HELD = set(range(0, 20)), set(range(20, 25))
EXPR_SEEN, EXPR_HELD = set(range(25, 37)), set(range(37, 41))
DEF_SEEN, DEF_HELD = set(range(41, 49)), set(range(49, 53))


# --------------------------------------------------------------------------
# Parser and renderer, written independently of the generator
# --------------------------------------------------------------------------
def parse(text, body=False):
    text = text.strip()
    n = len(text)

    def skip(i):
        while i < n and text[i] == " ":
            i += 1
        return i

    def atom(i):
        i = skip(i)
        if i >= n:
            return None, i
        if text[i].isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            return int(text[i:j]), j
        if text[i] == "(":
            node, j = expr(i + 1)
            j = skip(j)
            if node is None or j >= n or text[j] != ")":
                return None, i
            return node, j + 1
        m = re.match(r"[A-Za-z_][A-Za-z_0-9]*", text[i:])
        if not m:
            return None, i
        name = m.group(0)
        j = skip(i + len(name))
        if j < n and text[j] == "(":
            args = []
            j = skip(j + 1)
            if j < n and text[j] == ")":
                return None, i
            while True:
                arg, j = expr(j)
                if arg is None:
                    return None, i
                args.append(arg)
                j = skip(j)
                if j < n and text[j] == ",":
                    j = skip(j + 1)
                    continue
                if j < n and text[j] == ")":
                    return ("call", name, tuple(args)), j + 1
                return None, i
        if body and name in ("x", "y"):
            return name, j
        return None, i

    def expr(i):
        left, j = atom(i)
        if left is None:
            return None, i
        j = skip(j)
        if j < n and text[j] in OPS:
            op = text[j]
            right, k = atom(j + 1)
            if right is None:
                return None, i
            return (op, left, right), k
        return left, j

    tree, end = expr(0)
    return tree if skip(end) == n else None


def render(e, words=False, body=False):
    if isinstance(e, int):
        return str(e)
    if isinstance(e, str):
        return e
    if e[0] == "call":
        return f"{e[1]}(" + ", ".join(render(a, words, body) for a in e[2]) + ")"
    op = OP_WORDS[e[0]] if words else e[0]
    left = render(e[1], words, body)
    right = render(e[2], words, body)
    if isinstance(e[1], tuple) and e[1][0] != "call":
        left = f"({left})"
    if isinstance(e[2], tuple) and e[2][0] != "call":
        right = f"({right})"
    return f"{left} {op} {right}"


def is_call(e):
    return isinstance(e, tuple) and len(e) == 3 and e[0] == "call"


def calls_in(e, path=()):
    if isinstance(e, (int, str)):
        return []
    if is_call(e):
        out = [path]
        for k, arg in enumerate(e[2]):
            out += calls_in(arg, path + (k,))
        return out
    return calls_in(e[1], path + (1,)) + calls_in(e[2], path + (2,))


def get_at(e, path):
    for k in path:
        e = e[2][k] if is_call(e) else e[k]
    return e


def literals(e):
    if isinstance(e, int):
        return [e]
    if isinstance(e, str):
        return []
    if is_call(e):
        return [v for a in e[2] for v in literals(a)]
    return literals(e[1]) + literals(e[2])


def main_lits(e):
    if isinstance(e, int):
        return [e]
    if is_call(e):
        return [v for a in e[2] for v in main_lits(a)]
    return main_lits(e[1]) + main_lits(e[2])


def ops_of(e):
    if isinstance(e, (int, str)):
        return ""
    if is_call(e):
        return ""
    return ops_of(e[1]) + ops_of(e[2]) + e[0]


def main_ops(e):
    if isinstance(e, (int, str)) or is_call(e):
        return ""
    return main_ops(e[1]) + main_ops(e[2]) + e[0]


# --------------------------------------------------------------------------
# Independent evaluator and compiler
# --------------------------------------------------------------------------
def ev(e, env, fns):
    if isinstance(e, int):
        return e
    if isinstance(e, str):
        return env.get(e)
    if is_call(e):
        if e[1] not in fns:
            return None
        fn = fns[e[1]]
        vals = [ev(a, env, fns) for a in e[2]]
        if any(v is None for v in vals) or len(vals) != len(fn["params"]):
            return None
        return ev(fn["body"], dict(zip(fn["params"], vals)), fns)
    a, b = ev(e[1], env, fns), ev(e[2], env, fns)
    if a is None or b is None:
        return None
    value = a + b if e[0] == "+" else a - b if e[0] == "-" else a * b
    return value if INT_MIN <= value <= INT_MAX else None


def compile_expr(e, i=0):
    if i >= 3:
        raise ValueError("needs a3")
    if isinstance(e, int):
        parts = [LI_REG[REG[i]]]
        for d in str(e):
            parts += [MUL_T0[REG[i]], ADDI[REG[i]][int(d)]]
        return b"".join(parts)
    if i > 1:
        raise ValueError("needs a3")
    return b"".join((compile_expr(e[1], i), compile_expr(e[2], i + 1),
                     OP_CODE[(i, i + 1)][e[0]]))


def compile_body(e, i=0):
    if isinstance(e, int):
        return compile_expr(e, i)
    if isinstance(e, str):
        return PARAM[(e, i)]
    return b"".join((compile_body(e[1], i), compile_body(e[2], i + 1),
                     OP_CODE[(i, i + 1)][e[0]]))


def compile_function(fn):
    return MV_T1_A0 + (MV_T2_A1 if len(fn["params"]) == 2 else b"") \
        + compile_body(fn["body"], 0) + RET


def compile_main(e, i, out, saved=False):
    if not any(is_call(x) for x in _walk(e)):
        out.append(compile_expr(e, i))
        return
    if is_call(e):
        if i > 1:
            raise ValueError("call at stack index 2")
        if i == 1:
            if saved:
                raise ValueError("second saved value")
            out.append(MV_S0_A0)
        for k, arg in enumerate(e[2]):
            compile_main(arg, k, out, saved or i == 1)
        out.append(("jal", e[1]))
        if i == 1:
            out.append(MV_A1_A0 + MV_A0_S0)
        return
    compile_main(e[1], i, out, saved)
    compile_main(e[2], i + 1, out, saved)
    out.append(OP_CODE[(i, i + 1)][e[0]])


def _walk(e):
    yield e
    if isinstance(e, tuple):
        for child in (e[2] if is_call(e) else e[1:]):
            yield from _walk(child)


def has_call(e):
    return any(is_call(x) for x in _walk(e))


def build(functions, main):
    bodies = [compile_function(f) for f in functions]
    sizes = [len(b) for b in bodies]
    start, at = {}, 4
    for fn, body in zip(functions, bodies):
        start[fn["name"]] = at
        at += len(body)
    main_at = at
    items = [LI_T0_10]
    compile_main(main, 0, items)
    items += [LI_A7_93, ECALL]
    code, calls, pos = b"", [], main_at
    for item in items:
        if isinstance(item, tuple):
            offset = start[item[1]] - pos
            calls.append({"target": item[1], "index": (pos - main_at) // 4, "offset": offset})
            code += jal(1, offset)
            pos += 4
        else:
            code += item
            pos += len(item)
    return {"code": jal(0, main_at) + b"".join(bodies) + code,
            "entry_offset": main_at, "function_sizes": sizes, "calls": calls}


def call_orders(e, position):
    if isinstance(e, (int, str)):
        return [()]
    if is_call(e):
        seqs = [()]
        for arg in e[2]:
            aseq = call_orders(arg, position)
            seqs = [a + b for a in seqs for b in aseq]
        return [s + (position[e[1]],) for s in seqs]
    left, right = call_orders(e[1], position), call_orders(e[2], position)
    out = [a + b for a in left for b in right]
    if e[0] in ("+", "*"):
        out += [b + a for a in left for b in right]
    seen, unique = set(), []
    for order in out:
        if order not in seen:
            seen.add(order)
            unique.append(order)
    return unique


# --------------------------------------------------------------------------
# Shapes, grammar, grid rules
# --------------------------------------------------------------------------
def old_shape(e):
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
    return "OTHER"


def main_shape(e):
    n = len(calls_in(e))
    if n == 1:
        if is_call(e):
            return "C"
        if isinstance(e, tuple) and not is_call(e):
            if is_call(e[1]) and not has_call(e[2]):
                return "CL"
            if is_call(e[2]) and not has_call(e[1]):
                return "LC"
        return None
    if n == 2:
        if is_call(e):
            if len(e[2]) >= 2 and has_call(e[2][1]):
                return "N2"
            if e[2] and has_call(e[2][0]):
                return "N1"
            return None
        if isinstance(e, tuple) and not is_call(e) and is_call(e[1]) and is_call(e[2]):
            ln, rn = len(calls_in(e[1])), len(calls_in(e[2]))
            if (ln, rn) == (1, 1):
                return "P"
            if (ln, rn) == (2, 1):
                return "N1P"
            if (ln, rn) == (1, 2):
                return "PN1"
        return None
    if n == 3:
        if is_call(e):
            return "N3"
        if isinstance(e, tuple) and not is_call(e) and is_call(e[2]):
            left = e[1]
            if is_call(left):
                ln, rn = len(calls_in(left)), len(calls_in(e[2]))
                if (ln, rn) == (2, 1):
                    return "N1P"
                if (ln, rn) == (1, 2):
                    return "PN1"
            if isinstance(left, tuple) and not is_call(left) \
                    and is_call(left[1]) and is_call(left[2]):
                return "P3"
        return None
    return None


def body_shape(e):
    if isinstance(e, (int, str)):
        return "L"
    _, left, right = e
    l_leaf = isinstance(left, (int, str))
    r_leaf = isinstance(right, (int, str))
    if l_leaf and r_leaf:
        return "B"
    if r_leaf and isinstance(right, (int, str)) and isinstance(left, tuple) \
            and isinstance(left[1], (int, str)) and isinstance(left[2], (int, str)):
        return "LN"
    if l_leaf and isinstance(right, tuple) \
            and isinstance(right[1], (int, str)) and isinstance(right[2], (int, str)):
        return "RN"
    return "OTHER"


def body_ops(e):
    if isinstance(e, (int, str)):
        return ""
    return body_ops(e[1]) + body_ops(e[2]) + e[0]


GRID1 = [(x,) for x in (2, 3, 5, 7, 11, 13)]
GRID2 = [(x, y) for x in (2, 3, 5, 7) for y in (2, 3, 5, 7)]


def body_signature(fn):
    grid = GRID1 if len(fn["params"]) == 1 else GRID2
    return tuple(ev(fn["body"], dict(zip(fn["params"], p)), {}) for p in grid)


def body_ok(fn):
    sig = body_signature(fn)
    if None in sig or len(set(sig)) == 1:
        return False
    grid = GRID1 if len(fn["params"]) == 1 else GRID2
    for k in range(len(fn["params"])):
        if all(s == p[k] for s, p in zip(sig, grid)):
            return False
        if len(fn["params"]) == 2:
            other = 1 - k
            groups = defaultdict(set)
            for s, p in zip(sig, grid):
                groups[p[other]].add(s)
            if all(len(v) == 1 for v in groups.values()):
                return False
    return True


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & ((1 << 64) - 1)
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & ((1 << 64) - 1)
    return x ^ (x >> 31)


def reserved(v):
    return (v >= 1000 and splitmix64(v + 20261209) % 5 == 0) \
        or (10 <= v <= 99 and splitmix64(v + 20261210) % 3 == 0)


OLD_KEYS = ["id", "task", "prompt", "value", "target_hex", "code_hex", "digits",
            "phrasing", "shape", "ops", "combo", "operands", "expr", "held_out_combo"]
FUNC_KEYS = OLD_KEYS + ["style", "def_phrasing", "functions", "n_functions", "n_calls",
                        "calls", "call_orders", "entry_offset", "in_envelope"]


def prompt_style(row, tree):
    phrasing = row.get("phrasing")
    if isinstance(tree, int):
        if phrasing not in range(len(L_PHRASINGS)):
            return False
        return "literal" if row["prompt"] == L_PHRASINGS[phrasing].format(n=tree) else False
    if not len(L_PHRASINGS) <= phrasing < len(ALL_PHRASINGS):
        return False
    frame = ALL_PHRASINGS[phrasing]
    if row["prompt"] == frame.format(e=render(tree)):
        return "symbols"
    if row["prompt"] == frame.format(e=render(tree, words=True)):
        return "words"
    return False


def func_prompt_ok(row, fns, main):
    df, uf = row.get("def_phrasing"), row.get("phrasing")
    if df not in range(41, 53) or uf not in range(25, 41):
        return False, None
    words = row.get("style") == "words"
    if row.get("style") not in ("symbols", "words"):
        return False, None
    defs = " ".join(DEF_FRAMES[df - 41].format(
        h=f"{f['name']}({', '.join(f['params'])})", b=render(f["body"], words, body=True))
        for f in fns)
    expected = defs + " " + ALL_PHRASINGS[uf].format(e=render(main, words))
    return row.get("prompt") == expected, words


def old_row_facts(row, split, index):
    facts = {}
    facts["keys are exactly the old fourteen fields"] = list(row) == OLD_KEYS
    facts["task is 'expr'"] = row.get("task") == "expr"
    facts["id is <split>-<index>"] = row.get("id") == f"{split}-{index:06d}"
    value = row.get("value")
    facts["value is int32"] = type(value) is int and INT_MIN <= value <= INT_MAX
    target, code = row.get("target_hex", ""), row.get("code_hex", "")
    facts["hex is lowercase even-length"] = bool(re.fullmatch(r"(?:[0-9a-f]{2})+", target)
                                                 and re.fullmatch(r"(?:[0-9a-f]{2})+", code))
    tree = parse(row.get("expr", ""))
    facts["expr parses"] = tree is not None
    if tree is None:
        return facts, None
    facts["expr is canonical"] = render(tree) == row.get("expr")
    leaves = literals(tree)
    shape, ops = old_shape(tree), ops_of(tree)
    facts["shape is L/B/LN/RN"] = shape in ("L", "B", "LN", "RN")
    facts["shape matches"] = row.get("shape") == shape
    facts["ops match"] = row.get("ops") == ops
    facts["combo matches"] = row.get("combo") == f"{shape}:{ops}"
    facts["operands match"] = row.get("operands") == leaves
    facts["digits match"] = row.get("digits") == max(len(str(v)) for v in leaves)
    facts["value evaluates"] = ev(tree, {}, {}) == value
    expected_held = shape in HELD_OUT and len(ops) == 2 and (ops[0], ops[1]) in HELD_OUT[shape]
    facts["held_out_combo matches"] = row.get("held_out_combo") is expected_held
    try:
        rebuilt = LI_T0_10 + compile_expr(tree, 0) + LI_A7_93 + ECALL
        facts["code_hex rebuilt from expr"] = code == rebuilt.hex()
        facts["target_hex is header plus code"] = target == elf.to_hex(elf.build(rebuilt))
        facts["size fields equal file length"] = elf.size_fields(bytes.fromhex(target)) == (
            len(target) // 2, len(target) // 2)
    except (ValueError, KeyError, IndexError):
        facts["code_hex rebuilt from expr"] = False
    style = prompt_style(row, tree)
    facts["prompt matches phrasing and one style"] = style is not False
    if shape == "L":
        allowed = L_HELD if split == "test_unseen_phrasings" else L_SEEN
    else:
        allowed = EXPR_HELD if split == "test_unseen_phrasings" else EXPR_SEEN
    facts["phrasing allowed in this file"] = row.get("phrasing") in allowed
    return facts, tree


def func_row_facts(row, split, index):
    facts = {}
    optional = set()
    if split in ("test_new_values", "test_unseen_phrasings"):
        optional.add("pair")
    if split == "test_unseen_phrasings":
        optional.add("wording")
    if split == "test_control":
        optional.update(("control_of", "matched_call", "entry_matched"))
    facts["keys are the function schema"] = set(row) == set(FUNC_KEYS) | optional
    facts["task is 'func'"] = row.get("task") == "func"
    facts["id is <split>-<index>"] = row.get("id") == f"{split}-{index:06d}"
    value = row.get("value")
    facts["value is int32"] = type(value) is int and INT_MIN <= value <= INT_MAX
    target, code = row.get("target_hex", ""), row.get("code_hex", "")
    facts["hex is lowercase even-length"] = bool(re.fullmatch(r"(?:[0-9a-f]{2})+", target)
                                                 and re.fullmatch(r"(?:[0-9a-f]{2})+", code))
    raw_fns = row.get("functions")
    facts["one or two functions"] = isinstance(raw_fns, list) and 1 <= len(raw_fns) <= 2
    if not isinstance(raw_fns, list) or not raw_fns:
        return facts, None
    fns = []
    bodies_ok = True
    for raw in raw_fns:
        body = parse(raw.get("body", ""), body=True)
        if body is None or raw.get("name") not in ("f", "g"):
            bodies_ok = False
            break
        params = tuple(raw.get("params", ()))
        fn = {"name": raw["name"], "params": params, "body": body,
              "shape": raw.get("shape"), "ops": raw.get("ops")}
        fns.append(fn)
        bodies_ok &= render(body, body=True) == raw.get("body")
        bodies_ok &= raw.get("shape") == body_shape(body)
        bodies_ok &= raw.get("ops") == body_ops(body)
        try:
            bodies_ok &= raw.get("size") == len(compile_function(fn))
        except (ValueError, KeyError, IndexError):
            bodies_ok = False
    facts["function records rebuild from their bodies"] = bodies_ok
    main = parse(row.get("expr", ""))
    facts["expr parses"] = main is not None
    if main is None or not bodies_ok:
        return facts, None
    facts["expr is canonical"] = render(main) == row.get("expr")
    positions = {f["name"]: i for i, f in enumerate(fns)}
    facts["function names are distinct"] = len(positions) == len(fns)
    facts["n_functions matches"] = row.get("n_functions") == len(fns)
    try:
        built = build(fns, main)
    except (ValueError, KeyError, IndexError):
        facts["program builds within the s0 rule"] = False
        return facts, None
    facts["program builds within the s0 rule"] = True
    calls = [{"target": c["target"], "position": positions[c["target"]],
              "index": c["index"], "offset": c["offset"]} for c in built["calls"]]
    facts["code_hex rebuilt from the recorded structure"] = code == built["code"].hex()
    facts["target_hex is header plus code"] = target == elf.to_hex(elf.build(built["code"]))
    facts["size fields equal file length"] = elf.size_fields(bytes.fromhex(target)) == (
        len(target) // 2, len(target) // 2)
    facts["entry_offset matches"] = row.get("entry_offset") == built["entry_offset"]
    facts["calls match"] = row.get("calls") == calls
    facts["n_calls matches"] = row.get("n_calls") == len(calls)
    facts["call_orders match"] = row.get("call_orders") == [
        list(o) for o in call_orders(main, positions)]
    shape = main_shape(main)
    facts["main shape is one of the ten forms"] = shape is not None
    facts["shape matches"] = row.get("shape") == shape
    facts["ops match"] = row.get("ops") == main_ops(main)
    operands = [v for f in fns for v in literals(f["body"])] + literals(main)
    facts["operands match"] = row.get("operands") == operands
    facts["digits match"] = row.get("digits") == max(len(str(v)) for v in operands)
    facts["value evaluates"] = ev(main, {}, {f["name"]: f for f in fns}) == value
    facts["held_out_combo matches"] = row.get("held_out_combo") is (shape in ("P", "N1", "N2"))
    if shape in ("C", "CL", "LC"):
        called = calls[0]
        place = "only" if len(fns) == 1 else ("first" if called["position"] == 0 else "second")
        expected_combo = f"{shape}:{len(fns[called['position']]['params'])}:{place}"
    elif shape in ("P", "N1", "N2"):
        same = len({c["position"] for c in calls}) == 1
        expected_combo = f"{shape}:{'same' if same else 'diff'}"
    else:
        expected_combo = shape
    facts["combo matches"] = row.get("combo") == expected_combo
    prompt_ok, _ = func_prompt_ok(row, fns, main)
    facts["prompt matches frames, style and definitions"] = prompt_ok
    return facts, (fns, main, built, shape, calls)


# --------------------------------------------------------------------------
# Structural reader of a reference target (spec, "Changes to the scorer")
# --------------------------------------------------------------------------
def jimm(w):
    u = (((w >> 31) & 1) << 20) | (((w >> 21) & 0x3FF) << 1) \
        | (((w >> 20) & 1) << 11) | (((w >> 12) & 0xFF) << 12)
    return u - (1 << 21) if u >> 20 else u


def structure(ref, blob):
    out = {k: False for k in ("size_ok", "entry_ok", "rets_ok", "calls_ok",
                              "targets_ok", "callees_ok", "structure_ok")}
    out["size_ok"] = elf.size_fields(blob) == (len(blob), len(blob))
    if len(blob) < 124 or (len(blob) - 120) % 4:
        return out
    words = [int.from_bytes(blob[i:i + 4], "little") for i in range(120, len(blob), 4)]
    is_j = lambda w: w & 0x7F == 0x6F
    rd = lambda w: (w >> 7) & 31
    main = None
    if is_j(words[0]) and rd(words[0]) == 0:
        imm = jimm(words[0])
        if imm > 0 and imm % 4 == 0 and imm // 4 < len(words):
            main = imm // 4
    if main is None:
        return out
    rets = [k for k in range(main) if words[k] == 0x00008067]
    entries = [1] + [k + 1 for k in rets[:-1]]
    calls = [(k, k + jimm(words[k]) // 4) for k in range(main, len(words))
             if is_j(words[k]) and rd(words[k]) == 1]
    out["entry_ok"] = words[main] == int.from_bytes(LI_T0_10, "little")
    out["rets_ok"] = bool(rets) and len(rets) == ref["n_functions"] and rets[-1] == main - 1
    out["calls_ok"] = len(calls) == ref["n_calls"]
    out["targets_ok"] = out["calls_ok"] and all(t in entries for _, t in calls)
    if out["targets_ok"]:
        order = [entries.index(t) for _, t in calls]
        out["callees_ok"] = order in ref["call_orders"]
    out["structure_ok"] = out["entry_ok"] and out["rets_ok"] and out["callees_ok"]
    return out


# --------------------------------------------------------------------------
# Rule 10 machine mutants, built with this checker's own compiler
# --------------------------------------------------------------------------
def tagged_body(fn):
    items = [("t1", MV_T1_A0)]
    if len(fn["params"]) == 2:
        items.append(("t2", MV_T2_A1))
    items.append(("body", compile_body(fn["body"], 0)))
    items.append(("ret", RET))
    return items


def tagged_main(e, i, out, arg=None):
    if not has_call(e):
        out.append((("arg", arg) if arg else "lit", compile_expr(e, i)))
        return
    if is_call(e):
        if i == 1:
            out.append(("s0", MV_S0_A0))
        start = len(out)
        for k, child in enumerate(e[2]):
            tagged_main(child, k, out, ("pending", k))
        n_jal = sum(1 for t in out if isinstance(t[0], tuple) and t[0][0] == "jal")
        for j in range(start, len(out)):
            tag, blob = out[j]
            if isinstance(tag, tuple) and tag[0] == "arg" and tag[1] \
                    and tag[1][0] == "pending":
                out[j] = (("arg", (n_jal, tag[1][1], i)), blob)
        out.append((("jal", e[1], n_jal), None))
        if i == 1:
            out.append(("a1a0", MV_A1_A0))
            out.append(("a0s0", MV_A0_S0))
        return
    tagged_main(e[1], i, out, arg)
    tagged_main(e[2], i + 1, out, arg)
    out.append(("op", OP_CODE[(i, i + 1)][e[0]]))


def tagged_layout(fns, main):
    out = [("lit", LI_T0_10)]
    tagged_main(main, 0, out)
    out += [("lit", LI_A7_93), ("lit", ECALL)]
    return [(f["name"], tagged_body(f)) for f in fns], out


def tagged_assemble(fitems, mitems, override=None):
    override = override or {}
    start, at, blobs = {}, 4, []
    for name, items in fitems:
        start[name] = at
        blob = b"".join(b for _, b in items)
        blobs.append(blob)
        at += len(blob)
    code, pos = b"", at
    for tag, blob in mitems:
        if isinstance(tag, tuple) and tag[0] == "jal":
            name, extra = override.get(tag[2], (tag[1], 0))
            code += jal(1, start[name] + extra - pos)
            pos += 4
        else:
            code += blob
            pos += len(blob)
    return jal(0, at) + b"".join(blobs) + code


def machine_mutants(fns, main):
    fitems, mitems = tagged_layout(fns, main)
    names = [f["name"] for f in fns]
    jals = [(j, t) for j, t in enumerate(mitems)
            if isinstance(t[0], tuple) and t[0][0] == "jal"]
    out = []
    for _, (tag, _) in jals:
        call_no, name = tag[2], tag[1]
        for other in names:
            if other != name:
                out.append(tagged_assemble(fitems, mitems, {call_no: (other, 0)}))
        out.append(tagged_assemble(fitems, mitems, {call_no: (name, 4)}))
        out.append(tagged_assemble(fitems, mitems, {call_no: (name, -4)}))
    for j, (tag, _) in enumerate(mitems):
        if tag in ("s0", "a1a0", "a0s0"):
            out.append(tagged_assemble(fitems, mitems[:j] + mitems[j + 1:]))
        if isinstance(tag, tuple) and tag[0] == "arg" and tag[1] and tag[1][1] == 1:
            out.append(tagged_assemble(fitems, mitems[:j] + mitems[j + 1:]))
    called = {tag[1] for _, (tag, _) in jals}
    for k, (name, items) in enumerate(fitems):
        if name in called:
            for j, (tag, _) in enumerate(items):
                if tag in ("t1", "t2"):
                    f2 = list(fitems)
                    f2[k] = (name, items[:j] + items[j + 1:])
                    out.append(tagged_assemble(f2, mitems))
    return out


def tree_mutants(fns, main):
    out = []
    by_name = {f["name"]: f for f in fns}
    called = {get_at(main, p)[1] for p in calls_in(main)}
    for name in sorted(called):
        for param in by_name[name]["params"]:
            out.append(([{**f, "body": param} if f["name"] == name else f for f in fns], main))
    for path in calls_in(main):
        c = get_at(main, path)
        out.append((fns, put_at(main, path, c[2][0])))
        for fn in fns:
            if fn["name"] != c[1] and len(fn["params"]) == len(c[2]):
                out.append((fns, put_at(main, path, ("call", fn["name"], c[2]))))
    if len(fns) == 2 and len(fns[0]["params"]) == len(fns[1]["params"]):
        swap = {fns[0]["name"]: fns[1]["name"], fns[1]["name"]: fns[0]["name"]}
        mutated = main
        for path in calls_in(main):
            c = get_at(mutated, path)
            mutated = put_at(mutated, path, ("call", swap[c[1]], c[2]))
        out.append((fns, mutated))
    for path in op_paths(main):
        node = get_at(main, path)
        for op in OPS:
            if op != node[0]:
                out.append((fns, put_at(main, path, (op, node[1], node[2]))))
    return out


def put_at(e, path, new):
    if not path:
        return new
    k = path[0]
    if is_call(e):
        args = list(e[2])
        args[k] = put_at(args[k], path[1:], new)
        return ("call", e[1], tuple(args))
    items = list(e)
    items[k] = put_at(items[k], path[1:], new)
    return tuple(items)


def op_paths(e, path=()):
    if isinstance(e, (int, str)):
        return []
    if is_call(e):
        return [p for k, a in enumerate(e[2]) for p in op_paths(a, path + (k,))]
    return [path] + op_paths(e[1], path + (1,)) + op_paths(e[2], path + (2,))


def swap_mutants(fns, main):
    out = []
    for path in calls_in(main):
        c = get_at(main, path)
        if len(c[2]) == 2:
            out.append((fns, put_at(main, path, ("call", c[1], (c[2][1], c[2][0])))))
    return out


def cheap_ambiguity_ok(fns, main, v):
    if v is None or v == 0:
        return False
    for f2, m2 in tree_mutants(fns, main) + swap_mutants(fns, main):
        if ev(m2, {}, {f["name"]: f for f in f2}) == v:
            return False
    return True


# --------------------------------------------------------------------------
# Grammar and per-split rules
# --------------------------------------------------------------------------
def is_b_literal_expr(e):
    return isinstance(e, tuple) and not is_call(e) and isinstance(e[1], int) \
        and isinstance(e[2], int)


def grammar_facts(row, parsed):
    fns, main, built, shape, calls = parsed
    facts = {}
    bodies = True
    for fn in fns:
        bshape = body_shape(fn["body"])
        bodies &= bshape in ("B", "LN", "RN")
        if bshape == "B":
            bodies &= len(fn["ops"]) == 1 and fn["ops"] in OPS
        elif bshape in ("LN", "RN"):
            bodies &= f"{bshape}:{fn['ops']}" in TRAIN_COMBOS
        leaves = literals(fn["body"])
        bodies &= all(2 <= v <= 99 for v in leaves)
        bodies &= all(p in _walk(fn["body"]) for p in fn["params"])
        bodies &= body_ok(fn)
    if len(fns) == 2 and len(fns[0]["params"]) == len(fns[1]["params"]):
        bodies &= body_signature(fns[0]) != body_signature(fns[1])
    facts["body grammar: shapes, trained combinations, literals, parameters, grid"] = bodies
    facts["all function literals are 2..99"] = all(
        2 <= v <= 99 for v in row["operands"])
    expected_calls = {"C": 1, "CL": 1, "LC": 1, "P": 2, "N1": 2, "N2": 2,
                      "N3": 3, "P3": 3, "N1P": 3, "PN1": 3}.get(shape)
    facts["call count matches the form"] = len(calls) == expected_calls
    facts["function count is one or two"] = len(fns) in (1, 2)
    if shape in ("C", "CL", "LC"):
        args = [a for path in calls_in(main) for a in get_at(main, path)[2]]
        facts["training arguments are a literal or a B of two literals"] = all(
            isinstance(a, int) or is_b_literal_expr(a) for a in args)
        if shape == "C":
            facts["C main is one call"] = is_call(main)
        elif shape == "CL":
            facts["CL main is call then literal"] = isinstance(main, tuple) \
                and not is_call(main) and is_call(main[1]) and isinstance(main[2], int)
        else:
            facts["LC main is literal then call"] = isinstance(main, tuple) \
                and not is_call(main) and isinstance(main[1], int) and is_call(main[2])
    elif shape in ("P", "N1", "N2"):
        if shape == "P":
            ok = isinstance(main, tuple) and not is_call(main) \
                and all(isinstance(a, int) for path in calls_in(main)
                        for a in get_at(main, path)[2])
        elif shape == "N1":
            ok = is_call(main) and len(main[2]) >= 1 and is_call(main[2][0]) \
                and all(isinstance(a, int) for a in main[2][1:]) \
                and all(isinstance(a, int) for a in main[2][0][2])
        else:
            ok = is_call(main) and len(main[2]) == 2 and isinstance(main[2][0], int) \
                and is_call(main[2][1]) \
                and all(isinstance(a, int) for a in main[2][1][2])
        facts[f"{shape} main has the specified literal/nested arguments"] = ok
        same = row["combo"].endswith(":same")
        facts["same/diff matches the called functions"] = (
            len({c["position"] for c in calls}) == 1) if same else (
            len(fns) == 2 and len({c["position"] for c in calls}) == 2)
    elif shape in ("N3", "P3", "N1P", "PN1"):
        facts["deeper rows define two functions"] = len(fns) == 2
        facts["deeper rows call both functions"] = len({c["position"] for c in calls}) == 2
        facts["deeper arguments are literals or nested calls"] = all(
            isinstance(a, int) or is_call(a) for path in calls_in(main)
            for a in get_at(main, path)[2])
    return facts


def called_place(row):
    call = row["calls"][0]
    if row["n_functions"] == 1:
        return "only"
    return "first" if call["position"] == 0 else "second"


def validation_coverage(rows):
    old = {r["shape"] for r in rows if r["task"] != "func"}
    func = [r for r in rows if r["task"] == "func"]
    missing = set()
    if old != {"L", "B", "LN", "RN"}:
        missing.add(("old", tuple(sorted({"L", "B", "LN", "RN"} - old))))
    for shape in ("C", "CL", "LC"):
        have = set()
        for r in func:
            if r["shape"] != shape:
                continue
            arity = len(r["functions"][r["calls"][0]["position"]]["params"])
            have.add((arity, r["n_functions"], called_place(r)))
        want = {(a, n, place) for a in (1, 2)
                for n, places in ((1, ("only",)), (2, ("first", "second")))
                for place in places}
        for item in sorted(want - have):
            missing.add((shape, item))
    return missing


def envelope_from_train(rows):
    counts = {"len": Counter(), "entry": Counter(), "off": Counter()}
    for row in rows[:TRAIN_ROWS - VALIDATION_TAIL]:
        if row["task"] != "func":
            continue
        counts["len"][len(row["target_hex"])] += 1
        counts["entry"][row["entry_offset"]] += 1
        for off in {c["offset"] for c in row["calls"]}:
            counts["off"][off] += 1
    envelope = {kind: {v for v, c in counter.items() if c >= 100}
                for kind, counter in counts.items()}
    return envelope, counts


def row_in_envelope(row, envelope):
    return len(row["target_hex"]) in envelope["len"] \
        and row["entry_offset"] in envelope["entry"] \
        and all(c["offset"] in envelope["off"] for c in row["calls"])


def canonical_row(row, parsed):
    if row["task"] != "func":
        return "old:" + row["expr"]
    fns, main, _, _, _ = parsed
    return "func:" + "; ".join(
        f"{f['name']}({', '.join(f['params'])}) = {render(f['body'], body=True)}"
        for f in fns) + " | " + render(main)


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Report:
    def __init__(self):
        self.n = 0
        self.failures = 0

    def check(self, name, bad, total=None):
        bad = list(bad)
        self.n += 1
        scope = f" ({total:,} checked)" if total is not None else ""
        if bad:
            self.failures += 1
            print(f"[{self.n:03d}] FAIL {name}{scope}: {len(bad):,} offending, "
                  f"e.g. {bad[:3]}", flush=True)
        else:
            print(f"[{self.n:03d}] ok   {name}{scope}", flush=True)

    def info(self, name, detail=""):
        print(f"      info {name}{': ' + detail if detail else ''}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=REPO / "dataset" / "processed" / "func")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-execution", action="store_true")
    ap.add_argument("--skip-mutants", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    p = parse_args(argv)
    t_start = time.perf_counter()
    rep = Report()
    expected_rows = {TRAIN: TRAIN_ROWS, **{t: TEST_ROWS for t in TEST_SPLITS},
                     "test_retention": 1000, PROBE_SPLITS[0]: PROBE_ROWS}
    manifest = json.loads((p.dir / "manifest.json").read_text())
    print(f"checking {p.dir}", flush=True)

    rep.check("manifest task is 'func'", [] if manifest.get("task") == "func" else [manifest.get("task")])
    rep.check("manifest seed is 20261210", [] if manifest.get("seed") == SEED else [manifest.get("seed")])
    rep.check("manifest test_splits order", [] if manifest.get("test_splits") == TEST_SPLITS
              else [manifest.get("test_splits")])
    rep.check("manifest probe_splits", [] if manifest.get("probe_splits") == PROBE_SPLITS
              else [manifest.get("probe_splits")])
    rep.check("manifest train_splits", [] if manifest.get("train_splits") == [TRAIN]
              else [manifest.get("train_splits")])
    rep.check("manifest paired_test_splits",
              [] if manifest.get("paired_test_splits") == [
                  ["test_new_values", "test_unseen_phrasings"],
                  ["test_new_combinations", "test_control"]] else [manifest.get("paired_test_splits")])
    rep.check("manifest definition frames",
              [] if manifest.get("def_frames") == DEF_FRAMES else ["differ"])
    rep.check("manifest reserved two-digit values",
              [] if manifest.get("reserved_operands", {}).get("two_digit_values") ==
              [v for v in range(10, 100) if splitmix64(v + 20261210) % 3 == 0]
              else [manifest.get("reserved_operands", {}).get("two_digit_values")])
    names = [Path(f).stem for f in manifest.get("files", {})]
    rep.check("manifest lists exactly the eight data files",
              [] if sorted(names) == sorted(FILES) else [sorted(names)])
    rep.check("every listed file exists",
              [n for n in names if not (p.dir / f"{n}.jsonl").exists()])
    rep.check("no unlisted .jsonl file",
              sorted(f.stem for f in p.dir.glob("*.jsonl") if f.stem not in names))
    rep.check("sha256 of every file equals the manifest",
              [n for n in names if hashlib.sha256((p.dir / f"{n}.jsonl").read_bytes()).hexdigest()
               != manifest.get("sha256", {}).get(f"{n}.jsonl")])

    print("\nloading", flush=True)
    data = {name: load(p.dir / f"{name}.jsonl") for name in FILES}
    parsed_cache = {name: {} for name in FILES}

    print("\nper-row invariants", flush=True)
    for name in FILES:
        rows = data[name]
        bad = defaultdict(list)
        for i, row in enumerate(rows):
            if row.get("task") == "func":
                facts, parsed = func_row_facts(row, name, i)
                if parsed is not None:
                    parsed_cache[name][i] = parsed
                    facts.update(grammar_facts(row, parsed))
                    st = structure(row, bytes.fromhex(row["target_hex"]))
                    for key, ok in st.items():
                        facts[f"structure {key}"] = ok
            else:
                facts, _ = old_row_facts(row, name, i)
            for rule, ok in facts.items():
                if not ok:
                    bad[rule].append(row.get("id", i))
        for rule in sorted(bad):
            rep.check(f"{name}: {rule}", bad[rule], len(rows))
        rep.check(f"{name}: row count", [] if len(rows) == expected_rows[name]
                  else [(len(rows), expected_rows[name])], len(rows))
        rep.check(f"{name}: manifest row count",
                  [] if manifest["files"][f"{name}.jsonl"]["rows"] == len(rows) else ["differs"])
        rep.check(f"{name}: manifest shape histogram",
                  [] if manifest["shape_histograms"].get(f"{name}.jsonl")
                  == {str(k): c for k, c in sorted(Counter(r["shape"] for r in rows).items())}
                  else ["differs"])
        rep.check(f"{name}: manifest combo histogram",
                  [] if manifest["combo_histograms"].get(f"{name}.jsonl")
                  == {str(k): c for k, c in sorted(Counter(r["combo"] for r in rows).items())}
                  else ["differs"])
        rep.check(f"{name}: manifest target length set",
                  [] if manifest["target_hex_lengths"].get(name)
                  == sorted({len(r["target_hex"]) for r in rows}) else ["differs"])
        rep.check(f"{name}: manifest longest target",
                  [] if manifest["files"][f"{name}.jsonl"]["longest_target_hex"]
                  == max(len(r["target_hex"]) for r in rows) else ["differs"])
        rep.info(f"{name}: longest target",
                 f"{max(len(r['target_hex']) for r in rows)} hex digits")
        rep.info(f"{name}: target lengths",
                 " ".join(map(str, sorted({len(r['target_hex']) for r in rows}))))

    print("\ntraining mix and held-out rules", flush=True)
    train = data[TRAIN]
    train_shapes = Counter(r["shape"] for r in train)
    rep.check("train: 10,000 L rows", [] if train_shapes["L"] == 10_000 else [train_shapes["L"]])
    rep.check("train: L digit quotas 10/58/900/1807/1807/1806/1806/1806",
              [] if Counter(r["digits"] for r in train if r["shape"] == "L")
              == Counter({1: 10, 2: 58, 3: 900, 4: 1807, 5: 1807, 6: 1806, 7: 1806, 8: 1806})
              else [Counter(r["digits"] for r in train if r["shape"] == "L")])
    rep.check("train: 6,000 B rows",
              [] if train_shapes["B"] == 6_000 else [train_shapes["B"]])
    rep.check("train: 14,000 LN/RN rows",
              [] if train_shapes["LN"] + train_shapes["RN"] == 14_000 else [dict(train_shapes)])
    rep.check("train: 70,000 function rows",
              [] if sum(r["task"] == "func" for r in train) == 70_000 else ["count"])
    rep.check("train: function rows have exactly one call",
              [r["id"] for r in train if r["task"] == "func" and r["n_calls"] != 1])
    rep.check("train: function rows only C/CL/LC",
              [r["id"] for r in train if r["task"] == "func"
               and r["shape"] not in ("C", "CL", "LC")])
    rep.check("train: no function row above 704 hex digits",
              [r["id"] for r in train if r["task"] == "func" and len(r["target_hex"]) > CAP])
    rep.check("train: no reserved literal in any row kind",
              [r["id"] for r in train for v in r["operands"] if reserved(v)])
    rep.check("train: B rows are 2,000 per operation",
              [] if Counter(r["ops"] for r in train if r["shape"] == "B")
              == Counter({"+": 2000, "-": 2000, "*": 2000}) else ["counts"])
    nested = Counter(r["combo"] for r in train if r["shape"] in ("LN", "RN"))
    rep.check("train: nested combinations are the twelve trained ones",
              [] if set(nested) <= TRAIN_COMBOS and sum(nested.values()) == 14_000
              else [sorted(set(nested) - TRAIN_COMBOS)])
    rep.check("train: nested shares 8 x 1,167 and 4 x 1,166",
              [] if Counter(nested.values()) == {1167: 8, 1166: 4} else [Counter(nested.values())])
    rep.check("train: no held-out phrasing",
              [r["id"] for r in train if r["phrasing"] in L_HELD | EXPR_HELD
               or (r["task"] == "func" and r["def_phrasing"] in DEF_HELD)])
    for name in ("test_new_values", "test_new_combinations", "test_control",
                 "test_deeper", PROBE_SPLITS[0]):
        rep.check(f"{name}: seen definition and use frames",
                  [r["id"] for r in data[name]
                   if r["def_phrasing"] not in DEF_SEEN or r["phrasing"] not in EXPR_SEEN])
    for name in ("test_new_combinations", "test_control", "test_deeper", PROBE_SPLITS[0]):
        rep.check(f"{name}: no reserved literal",
                  [r["id"] for r in data[name] for v in r["operands"] if reserved(v)])
    keys = [canonical_row(r, parsed_cache[TRAIN].get(i)) for i, r in enumerate(train)]
    rep.check("train: function programs are pairwise distinct",
              [k for k, c in Counter(k for k in keys if k.startswith("func:")).items() if c > 1])
    rep.check("train: old expressions are pairwise distinct",
              [k for k, c in Counter(k for k in keys if k.startswith("old:")).items() if c > 1])

    tnv = data["test_new_values"]
    rep.check("test_new_values: shape counts C 668, CL 666, LC 666",
              [] if Counter(r["shape"] for r in tnv) == Counter({"C": 668, "CL": 666, "LC": 666})
              else [Counter(r["shape"] for r in tnv)])
    rep.check("test_new_values: every two-digit literal is reserved",
              [r["id"] for r in tnv for v in r["operands"]
               if 10 <= v <= 99 and not (splitmix64(v + 20261210) % 3 == 0)])
    def nv_has_two_digit(i):
        fns, main, _, _, calls = parsed_cache["test_new_values"][i]
        body = next(f["body"] for f in fns if f["name"] == calls[0]["target"])
        return any(10 <= v <= 99 for v in literals(main) + literals(body))
    rep.check("test_new_values: at least one two-digit literal in main or called body",
              [r["id"] for i, r in enumerate(tnv) if not nv_has_two_digit(i)])
    rep.check("test_new_values: pair numbers are 0..999",
              [] if [r.get("pair") for r in tnv] == [i // 2 for i in range(TEST_ROWS)] else ["differ"])
    rep.check("test_new_values: pair values differ",
              [tnv[i]["id"] for i in range(0, TEST_ROWS, 2) if tnv[i]["value"] == tnv[i + 1]["value"]])
    rep.check("test_new_values: pair definitions/shape/ops/digit counts agree",
              [tnv[i]["id"] for i in range(0, TEST_ROWS, 2)
               if tnv[i]["functions"] != tnv[i + 1]["functions"]
               or tnv[i]["shape"] != tnv[i + 1]["shape"] or tnv[i]["ops"] != tnv[i + 1]["ops"]
               or [len(str(v)) for v in main_lits(parse(tnv[i]["expr"]))]
               != [len(str(v)) for v in main_lits(parse(tnv[i + 1]["expr"]))]])
    rep.check("test_new_values: pair main literals differ",
              [tnv[i]["id"] for i in range(0, TEST_ROWS, 2)
               if main_lits(parse(tnv[i]["expr"])) == main_lits(parse(tnv[i + 1]["expr"]))])

    tnc = data["test_new_combinations"]
    want_combos = {"N1:diff": 334, "N1:same": 334, "N2:diff": 333,
                   "N2:same": 333, "P:diff": 333, "P:same": 333}
    rep.check("test_new_combinations: family counts",
              [] if Counter(r["combo"] for r in tnc) == Counter(want_combos)
              else [Counter(r["combo"] for r in tnc)])
    rep.check("test_new_combinations: every row flagged held_out_combo",
              [r["id"] for r in tnc if r["held_out_combo"] is not True])
    probe = data[PROBE_SPLITS[0]]
    want_probe = {"N1:diff": 34, "N1:same": 34, "N2:diff": 33,
                  "N2:same": 33, "P:diff": 33, "P:same": 33}
    rep.check("probe: family counts",
              [] if Counter(r["combo"] for r in probe) == Counter(want_probe)
              else [Counter(r["combo"] for r in probe)])
    deeper = data["test_deeper"]
    rep.check("test_deeper: 500 rows of each three-call form",
              [] if Counter(r["shape"] for r in deeper)
              == Counter({s: 500 for s in ("N3", "P3", "N1P", "PN1")})
              else [Counter(r["shape"] for r in deeper)])
    rep.check("test_deeper: no row flagged held_out_combo",
              [r["id"] for r in deeper if r["held_out_combo"] is not False])

    ret = data["test_retention"]
    ret_shapes = Counter(r["shape"] for r in ret)
    rep.check("test_retention: 200 L, 300 B, 500 LN/RN",
              [] if ret_shapes["L"] == 200 and ret_shapes["B"] == 300
              and ret_shapes["LN"] + ret_shapes["RN"] == 500 else [dict(ret_shapes)])
    rep.check("test_retention: B rows 100 per operation",
              [] if Counter(r["ops"] for r in ret if r["shape"] == "B")
              == Counter({"+": 100, "-": 100, "*": 100}) else ["counts"])
    ret_nested = Counter(r["combo"] for r in ret if r["shape"] in ("LN", "RN"))
    rep.check("test_retention: twelve trained combinations, 8 x 42 and 4 x 41",
              [] if set(ret_nested) <= TRAIN_COMBOS
              and Counter(ret_nested.values()) == {42: 8, 41: 4} else [Counter(ret_nested.values())])
    rep.check("test_retention: every operand from the old reserved pool",
              [r["id"] for r in ret for v in r["operands"] if not (v >= 1000 and splitmix64(v + 20261209) % 5 == 0)])
    rep.check("test_retention: L operands 4-8 digits",
              [r["id"] for r in ret if r["shape"] == "L"
               and not 4 <= len(str(r["operands"][0])) <= 8])
    rep.check("test_retention: expression operands 4-6 digits",
              [r["id"] for r in ret if r["shape"] != "L"
               and not all(4 <= len(str(v)) <= 6 for v in r["operands"])])

    print("\npaired unseen phrasings", flush=True)
    twin = data["test_unseen_phrasings"]
    same_fields = ["task", "value", "target_hex", "code_hex", "digits", "shape", "ops",
                   "combo", "operands", "expr", "held_out_combo", "style", "functions",
                   "n_functions", "n_calls", "calls", "call_orders", "entry_offset",
                   "in_envelope", "pair"]
    rep.check("unseen phrasings: same programs and fields as test_new_values",
              [twin[i]["id"] for i in range(TEST_ROWS)
               if any(twin[i][k] != tnv[i][k] for k in same_fields)])
    rep.check("unseen phrasings: id and prompt differ",
              [twin[i]["id"] for i in range(TEST_ROWS)
               if twin[i]["id"] == tnv[i]["id"] or twin[i]["prompt"] == tnv[i]["prompt"]])
    rep.check("unseen phrasings: first 1,000 change only the definition frame",
              [twin[i]["id"] for i in range(1000)
               if twin[i]["wording"] != "definition"
               or twin[i]["def_phrasing"] not in DEF_HELD
               or twin[i]["phrasing"] != tnv[i]["phrasing"]])
    rep.check("unseen phrasings: last 1,000 change only the use frame",
              [twin[i]["id"] for i in range(1000, TEST_ROWS)
               if twin[i]["wording"] != "use"
               or twin[i]["phrasing"] not in EXPR_HELD
               or twin[i]["def_phrasing"] != tnv[i]["def_phrasing"]])

    print("\ncontrol", flush=True)
    control = data["test_control"]
    comp_by_id = {r["id"]: r for r in tnc}
    rep.check("control: 2,000 rows", [] if len(control) == TEST_ROWS else [len(control)])
    rep.check("control: control_of names the composition row at the same index",
              [control[i]["id"] for i in range(min(len(control), len(tnc)))
               if control[i].get("control_of") != tnc[i]["id"]])
    rep.check("control: one-call training shapes only",
              [r["id"] for r in control if r["n_calls"] != 1
               or r["shape"] not in ("C", "CL", "LC")])
    rep.check("control: target length equals its composition row",
              [r["id"] for r in control if r["id"] and
               len(r["target_hex"]) != len(comp_by_id[r["control_of"]]["target_hex"])])
    rep.check("control: matched_call is 0, 1 or 2",
              [r["id"] for r in control if r.get("matched_call") not in (0, 1, 2)])
    rep.check("control: matched_call 2 matches the second call distance",
              [r["id"] for r in control if r.get("matched_call") == 2
               and r["calls"][0]["offset"] != comp_by_id[r["control_of"]]["calls"][1]["offset"]])
    rep.check("control: matched_call 1 matches the first call distance",
              [r["id"] for r in control if r.get("matched_call") == 1
               and r["calls"][0]["offset"] != comp_by_id[r["control_of"]]["calls"][0]["offset"]])
    rep.check("control: entry_matched equals entry-offset equality",
              [r["id"] for r in control if r.get("entry_matched")
               != (r["entry_offset"] == comp_by_id[r["control_of"]]["entry_offset"])])
    rep.info("control: matched_call histogram", str(dict(sorted(Counter(
        r["matched_call"] for r in control).items()))))

    print("\nenvelope", flush=True)
    envelope, env_counts = envelope_from_train(train)
    man_env = manifest.get("envelope", {})
    rep.check("manifest envelope lengths match the recount",
              [] if man_env.get("target_lengths") == sorted(envelope["len"]) else ["differ"])
    rep.check("manifest envelope entry offsets match the recount",
              [] if man_env.get("entry_offsets") == sorted(envelope["entry"]) else ["differ"])
    rep.check("manifest envelope call distances match the recount",
              [] if man_env.get("call_distances") == sorted(envelope["off"]) else ["differ"])
    rep.check("manifest envelope counts match the recount",
              [] if man_env.get("counts") == {kind: {str(v): c for v, c in sorted(counter.items())}
                                              for kind, counter in env_counts.items()}
              else ["differ"])
    rep.check("train: in_envelope is correct in every function row",
              [r["id"] for r in train if r["task"] == "func"
               and r["in_envelope"] != row_in_envelope(r, envelope)])
    for name in ("test_new_values", "test_unseen_phrasings", "test_new_combinations",
                 "test_control", PROBE_SPLITS[0]):
        rep.check(f"{name}: every row is inside the envelope",
                  [r["id"] for r in data[name]
                   if not r["in_envelope"] or not row_in_envelope(r, envelope)])
    rep.check("test_deeper: in_envelope is computed, not enforced",
              [r["id"] for r in deeper if r["in_envelope"] != row_in_envelope(r, envelope)])
    rep.info("envelope sizes", f"{len(envelope['len'])} lengths, "
             f"{len(envelope['entry'])} entry offsets, {len(envelope['off'])} distances")

    print("\ncross-file uniqueness", flush=True)
    program_sets = {}
    prompt_sets = {}
    for name in FILES:
        programs, prompts = set(), set()
        for i, row in enumerate(data[name]):
            parsed = parsed_cache[name].get(i)
            if row["task"] == "func" and parsed is None:
                continue
            programs.add(canonical_row(row, parsed))
            prompts.add(row["prompt"])
        program_sets[name], prompt_sets[name] = programs, prompts
    for i, a in enumerate(FILES):
        for b in FILES[i + 1:]:
            if {a, b} == {"test_new_values", "test_unseen_phrasings"}:
                continue
            rep.check(f"{a} and {b} share no program", sorted(program_sets[a] & program_sets[b]))
            rep.check(f"{a} and {b} share no prompt", sorted(prompt_sets[a] & prompt_sets[b]))
    rep.check("no target above 1,000 hex digits",
              [r["id"] for rows in data.values() for r in rows if len(r["target_hex"]) > 1000])
    # Machine-level uniqueness: canonical text names the functions, but the code
    # does not, so f/g renames are caught only here (audit, 2026-12-10).
    target_sets = {name: {r["target_hex"] for r in data[name]} for name in FILES}
    for name in FILES:
        rep.check(f"{name}: no target twice in the file",
                  [t[240:272] for t, c in Counter(r["target_hex"] for r in data[name]).items()
                   if c > 1])
    for i, a in enumerate(FILES):
        for b in FILES[i + 1:]:
            if {a, b} == {"test_new_values", "test_unseen_phrasings"}:
                continue
            rep.check(f"{a} and {b} share no target",
                      sorted(t[240:272] for t in target_sets[a] & target_sets[b]))

    print("\nambiguity rules on test and probe rows", flush=True)
    test_func_splits = ["test_new_values", "test_new_combinations", "test_control",
                        "test_deeper", "test_unseen_phrasings", PROBE_SPLITS[0]]
    for name in test_func_splits:
        bad49, bad0, bad12 = [], [], []
        value_counts = Counter(r["value"] for r in data[name])
        for i, row in enumerate(data[name]):
            parsed = parsed_cache[name].get(i)
            if parsed is None:
                bad49.append(row["id"])
                continue
            fns, main, _, _, _ = parsed
            if not cheap_ambiguity_ok(fns, main, row["value"]):
                bad49.append(row["id"])
            if row["value"] == 0:
                bad0.append(row["id"])
        bad12 = [v for v, c in value_counts.items() if c > 10]
        rep.check(f"{name}: rules 4-9 (tree mutants) and rule 11 (non-zero)",
                  bad49, len(data[name]))
        rep.check(f"{name}: rule 12 (no value more than ten times)", bad12)

    # Rule 10: build every mutant with this checker's compiler and run QEMU.
    if p.skip_mutants:
        rep.info("rule 10", "SKIPPED (--skip-mutants)")
    else:
        print("\nrule 10: machine mutants under QEMU", flush=True)
        row_mutants = {}
        jobs = {}
        for name in test_func_splits:
            for i, row in enumerate(data[name]):
                parsed = parsed_cache[name].get(i)
                if parsed is None:
                    continue
                fns, main, _, _, _ = parsed
                codes = [c.hex() for c in machine_mutants(fns, main)]
                row_mutants[row["id"]] = codes
                for code in codes:
                    jobs.setdefault(code, None)
        items = sorted(jobs)
        with multiprocessing.Pool(p.workers) as pool:
            results = list(progress(pool.imap(_run_mutant, items, chunksize=64),
                                    len(items), "mutants"))
        result = dict(results)
        for name in test_func_splits:
            bad = []
            for row in data[name]:
                if any(result.get(code) == row["value"] for code in row_mutants.get(row["id"], [])):
                    bad.append(row["id"])
            rep.check(f"{name}: rule 10 (machine mutants change the value)",
                      bad, len(data[name]))

    print("\nvalidation tail", flush=True)
    tail = train[-VALIDATION_TAIL:]
    rep.check("validation tail is the last 500 training rows",
              [] if len(tail) == VALIDATION_TAIL else [len(tail)])
    missing = validation_coverage(tail)
    rep.check("validation tail covers L, B, LN, RN and every trained function form",
              sorted(missing))
    validation = manifest.get("validation", {})
    rep.check("manifest validation file and row count",
              [] if validation.get("file") == TRAIN
              and validation.get("rows") == VALIDATION_TAIL else [validation])
    rep.check("manifest validation shape histogram",
              [] if validation.get("shape_histogram")
              == {str(k): c for k, c in sorted(Counter(r["shape"] for r in tail).items())}
              else ["differs"])
    rep.info("validation shape histogram",
             str({k: c for k, c in sorted(Counter(r["shape"] for r in tail).items())}))

    print("\nQEMU execution of every distinct program", flush=True)
    if p.skip_execution:
        rep.info("QEMU execution", "SKIPPED (--skip-execution)")
    else:
        distinct = {}
        conflict = []
        for name, rows in data.items():
            for row in rows:
                if row["code_hex"] in distinct and distinct[row["code_hex"]] != row["value"]:
                    conflict.append(row["id"])
                distinct.setdefault(row["code_hex"], row["value"])
        rep.check("one value per distinct program", conflict)
        items = [(code, value) for code, value in sorted(distinct.items())]
        with multiprocessing.Pool(p.workers) as pool:
            results = list(progress(pool.imap(_run_program, items, chunksize=64),
                                    len(items), "qemu"))
        by_value = {code: (got, rc) for code, got, rc in results}
        for name in FILES:
            bad = [(r["id"], r["value"], by_value[r["code_hex"]][0]) for r in data[name]
                   if by_value[r["code_hex"]][0] != r["value"]]
            rep.check(f"{name}: exit value equals the row's value", bad, len(data[name]))
            bad_rc = [(r["id"], r["value"], by_value[r["code_hex"]][1]) for r in data[name]
                      if by_value[r["code_hex"]][1] != r["value"] % 256]
            rep.check(f"{name}: process exit code is value mod 256", bad_rc, len(data[name]))
        rep.info("distinct programs executed", f"{len(items):,}")

    elapsed = time.perf_counter() - t_start
    print(f"\n{rep.n} checks: {rep.n - rep.failures} passed, {rep.failures} failed, "
          f"{elapsed:.1f}s", flush=True)
    print("RESULT: " + ("FAIL" if rep.failures else "OK"), flush=True)
    return 1 if rep.failures else 0


def _run_program(item):
    code, value = item
    run = elf.run(elf.build(bytes.fromhex(code)))
    return code, run.exit_value, run.returncode


def _run_mutant(code):
    # A correct program of this instruction set exits in milliseconds; a mutant
    # that has not exited in 0.5 s is in a loop (the spec's 20,000-step crash).
    run = elf.run(elf.build(bytes.fromhex(code)), timeout=0.5)
    return code, run.exit_value


def progress(items, total, label, every=2.0):
    t0 = last = time.perf_counter()
    done = 0
    for done, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        if now - last >= every or done == total:
            last = now
            print(f"  [{label}] {done:>7,}/{total:,} ({100 * done / max(total, 1):5.1f}%)  "
                  f"elapsed {now - t0:6.1f}s rate {done / max(now - t0, 1e-9):8,.0f}/s", flush=True)
    if not done:
        print(f"  [{label}] nothing to do", flush=True)


if __name__ == "__main__":
    sys.exit(main())