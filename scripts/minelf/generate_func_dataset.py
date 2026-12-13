#!/usr/bin/env python3
"""Generate the functions minimal-ELF dataset (branch func).

Extends the expressions dataset: a program is an entry jump over one or two
functions followed by main, which calls exactly one of them in training.
The old row kinds keep the expressions compiler imported from
generate_expr_dataset.py; the new instruction words are derived with the
assembler at start-up and every program is executed under QEMU before it is
written. Contract: notes/Decisions for the functions run.md.

Pipeline: toolchain check (fixed words, jal formula, whole programs of every
form, the fourteen verified examples, emulator against QEMU) -> old retention
rows and old training rows -> 70,000 function rows -> shuffle and validation
tail -> envelope -> protected files -> control -> deeper -> unseen phrasings
-> execute every distinct program -> files, manifest, summary.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
import generate_dataset as D  # noqa: E402
import generate_expr_dataset as G  # noqa: E402
from func_examples import EXAMPLES  # noqa: E402

TASK = "func"
SEED = 20261210
ID_WIDTH = 6
OUT_DEFAULT = D.REPO / "dataset" / "processed" / "func"
TRAIN_FILE = "train_100k"
TEST_SPLITS = ("test_new_values", "test_control", "test_new_combinations",
               "test_deeper", "test_unseen_phrasings", "test_retention")
PROBE_SPLITS = ("probe_new_combinations",)
TRAIN_ROWS, TEST_ROWS, PROBE_ROWS, VALIDATION_TAIL = 100_000, 2_000, 200, 500
N_L, N_EXPR, N_FUNC = 10_000, 20_000, 70_000
N_FUNC_NATURAL, TOPUP_TARGET, TOPUP_BUDGET = 68_500, 110, 1_000_000
ENVELOPE_FLOOR, CAP = 100, 704
OPS = G.OPS
INT_MIN, INT_MAX = G.INT_MIN, G.INT_MAX

# New fixed instruction words, file order (assembler + objdump, spec table).
MV_T1_A0 = bytes.fromhex("13030500")
MV_T2_A1 = bytes.fromhex("93830500")
PARAM = {("x", 0): bytes.fromhex("13050300"), ("x", 1): bytes.fromhex("93050300"),
         ("x", 2): bytes.fromhex("13060300"), ("y", 0): bytes.fromhex("13850300"),
         ("y", 1): bytes.fromhex("93850300"), ("y", 2): bytes.fromhex("13860300")}
RET = bytes.fromhex("67800000")
MV_S0_A0 = bytes.fromhex("13040500")
MV_A1_A0 = bytes.fromhex("93050500")
MV_A0_S0 = bytes.fromhex("13050400")
NEW_WORDS = {
    "addi t1, a0, 0": MV_T1_A0, "addi t2, a1, 0": MV_T2_A1,
    **{f"addi a{i}, t{1 if p == 'x' else 2}, 0": PARAM[(p, i)]
      for p in ("x", "y") for i in range(3)},
    "jalr x0, 0(ra)": RET, "addi s0, a0, 0": MV_S0_A0,
    "addi a1, a0, 0": MV_A1_A0, "addi a0, s0, 0": MV_A0_S0,
}
JAL_WORDS = {  # distance -> (rd, bytes), from the spec's verified table
    (0, 24): "6f008001", (0, 72): "6f008004", (0, 124): "6f00c007",
    (1, -36): "eff0dffd", (1, -44): "eff05ffd", (1, -112): "eff01ff9",
    (1, -204): "eff05ff3",
}

DEF_FRAMES = [
    "Define {h} as {b}.", "Let {h} be {b}.", "{h} = {b}.", "Suppose {h} = {b}.",
    "The function {h} is {b}.", "Take {h} to be {b}.", "Given {h} = {b}.", "{h} := {b}.",
    "Consider {h} = {b}.", "When I write {h}, I mean {b}.", "Say {h} is {b}.",
    "{h} stands for {b}.",
]
DEF_SEEN, DEF_HELD = tuple(range(41, 49)), tuple(range(49, 53))
USE_SEEN, USE_HELD = G.EXPR_SEEN, G.EXPR_HELD_OUT

# What can occur in training, by exhaustive enumeration (spec, "Quantities").
POSSIBLE_LENGTHS = tuple(v for v in range(344, 705, 8) if v not in (352, 368))
POSSIBLE_ENTRIES = tuple(v for v in range(24, 125, 4) if v != 120)
POSSIBLE_DISTANCES = tuple(v for v in range(-204, -35, 4) if v not in (-48, -40))
POSSIBLE_OLD = {"L": tuple(range(288, 401, 8)),
                "expressions": tuple(range(320, 593, 8))}
POSSIBLE_DEEPER = {"target_lengths": tuple(range(400, 793, 8)),
                   "entry_offsets": tuple(v for v in range(44, 125, 4) if v != 120),
                   "call_distances": tuple(range(-248, -35, 4))}
POSSIBLE_COMBOS = {
    "P": {"target_lengths": tuple(range(408, 697, 8)),
          "call_distances": tuple(range(-200, -35, 4))},
    "N1": {"target_lengths": tuple(range(352, 625, 8)),
           "call_distances": tuple(range(-176, -35, 4))},
    "N2": {"target_lengths": tuple(range(432, 649, 8)),
           "call_distances": tuple(range(-188, -51, 4))},
}


def jal(rd: int, imm: int) -> bytes:
    u = imm & 0x1FFFFF
    word = (((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21 | ((u >> 11) & 1) << 20
            | ((u >> 12) & 0xFF) << 12 | (rd << 7) | 0x6F)
    return word.to_bytes(4, "little")


def is_call(e):
    return isinstance(e, tuple) and len(e) == 3 and e[0] == "call"


def has_call(e):
    if isinstance(e, (int, str)):
        return False
    if is_call(e):
        return True
    return has_call(e[1]) or has_call(e[2])


def compile_body(e, i):
    if isinstance(e, int):
        return G.compile_expr(e, i)
    if isinstance(e, str):
        return PARAM[(e, i)]
    op, left, right = e
    return b"".join((compile_body(left, i), compile_body(right, i + 1),
                     G.OP_CODE[(i, i + 1)][op]))


def compile_function(fn):
    prologue = MV_T1_A0 + (MV_T2_A1 if len(fn["params"]) == 2 else b"")
    return prologue + compile_body(fn["body"], 0) + RET


def compile_main(e, i, out, saved=False):
    """Append code blobs or ("jal", name) markers; saved says s0 is live."""
    if not has_call(e):
        out.append(G.compile_expr(e, i))
        return
    if is_call(e):
        _, name, args = e
        if i > 1:
            raise ValueError("call at index 2 needs a second saved register")
        if i == 1:
            if saved:
                raise ValueError("s0 is already in use")
            out.append(MV_S0_A0)
        for k, arg in enumerate(args):
            compile_main(arg, k, out, saved or i == 1)
        out.append(("jal", name))
        if i == 1:
            out.append(MV_A1_A0 + MV_A0_S0)
        return
    op, left, right = e
    compile_main(left, i, out, saved)
    compile_main(right, i + 1, out, saved)
    out.append(G.OP_CODE[(i, i + 1)][op])


def build(functions, main):
    """-> code, entry offset, function sizes and call facts (spec layout)."""
    bodies = [compile_function(f) for f in functions]
    sizes = [len(b) for b in bodies]
    start, at = {}, 4
    for fn, body in zip(functions, bodies):
        start[fn["name"]] = at
        at += len(body)
    main_at = at
    items = [G.LI_T0_10]
    compile_main(main, 0, items)
    items += [G.LI_A7_93, elf.ECALL]
    code, calls, pos = b"", [], main_at
    for item in items:
        if isinstance(item, tuple):
            offset = start[item[1]] - pos
            calls.append({"target": item[1], "index": (pos - main_at) // 4,
                          "at": pos, "offset": offset})
            code += jal(1, offset)
            pos += 4
        else:
            code += item
            pos += len(item)
    return {"code": jal(0, main_at) + b"".join(bodies) + code,
            "entry_offset": main_at, "function_sizes": sizes, "calls": calls}


# --------------------------------------------------------------------------
# Evaluation, grid rules and text
# --------------------------------------------------------------------------
def ev(e, env, fns):
    if isinstance(e, int):
        return e
    if isinstance(e, str):
        return env[e]
    if is_call(e):
        fn = fns[e[1]]
        vals = [ev(a, env, fns) for a in e[2]]
        if any(v is None for v in vals):
            return None
        return ev(fn["body"], dict(zip(fn["params"], vals)), fns)
    a, b = ev(e[1], env, fns), ev(e[2], env, fns)
    if a is None or b is None:
        return None
    value = a + b if e[0] == "+" else a - b if e[0] == "-" else a * b
    return value if INT_MIN <= value <= INT_MAX else None


def value(functions, main):
    return ev(main, {}, {f["name"]: f for f in functions})


GRID1 = [(x,) for x in (2, 3, 5, 7, 11, 13)]
GRID2 = [(x, y) for x in (2, 3, 5, 7) for y in (2, 3, 5, 7)]


def signature(fn):
    grid = GRID1 if len(fn["params"]) == 1 else GRID2
    return tuple(ev(fn["body"], dict(zip(fn["params"], p)), {}) for p in grid)


def body_ok(fn):
    sig = signature(fn)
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


def text(e, words=False):
    if isinstance(e, (int, str)):
        return str(e)
    if is_call(e):
        return f"{e[1]}(" + ", ".join(text(a, words) for a in e[2]) + ")"
    op = G.OP_WORDS[e[0]] if words else e[0]
    left = text(e[1], words)
    right = text(e[2], words)
    left = f"({left})" if isinstance(e[1], tuple) and not is_call(e[1]) else left
    right = f"({right})" if isinstance(e[2], tuple) and not is_call(e[2]) else right
    return f"{left} {op} {right}"


def head(fn):
    return f"{fn['name']}({', '.join(fn['params'])})"


def prompt(functions, main, def_frame, use_frame, words):
    defs = " ".join(DEF_FRAMES[def_frame - 41].format(h=head(f), b=text(f["body"], words))
                    for f in functions)
    return defs + " " + G.ALL_PHRASINGS[use_frame].format(e=text(main, words))


def canon(functions, main):
    return "; ".join(f"{head(f)} = {text(f['body'])}" for f in functions) + " | " + text(main)


def program_key(functions, main):
    """Uniqueness key: canonical text with functions named by definition position.

    The machine code does not depend on the letters f and g, so two prompts that
    differ only by swapping the names are the same program (audit, 2026-12-10).
    """
    pos = {f["name"]: f"#{i}" for i, f in enumerate(functions)}

    def rename(e):
        if isinstance(e, (int, str)):
            return e
        if is_call(e):
            return ("call", pos[e[1]], tuple(rename(a) for a in e[2]))
        return (e[0], rename(e[1]), rename(e[2]))

    return "; ".join(f"{pos[f['name']]}({', '.join(f['params'])}) = {text(f['body'])}"
                     for f in functions) + " | " + text(rename(main))


def literals(e):
    if isinstance(e, int):
        return [e]
    if isinstance(e, str):
        return []
    if is_call(e):
        return [v for a in e[2] for v in literals(a)]
    return literals(e[1]) + literals(e[2])


def main_ops(e):
    """Top-level operations of main, in instruction order (calls are leaves)."""
    if isinstance(e, (int, str)) or is_call(e):
        return ""
    return main_ops(e[1]) + main_ops(e[2]) + e[0]


def call_orders(e, position):
    """Distinct call orders under swaps of + and * operands; reference first."""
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
# Reserved values. The old pool is unchanged; 32 two-digit values are added.
# --------------------------------------------------------------------------
def reserved2(v):
    return 10 <= v <= 99 and G.splitmix64(v + 20261210) % 3 == 0


def reserved(v):
    return (v >= 1000 and G.splitmix64(v + 20261209) % 5 == 0) or reserved2(v)


UNRES2 = [v for v in range(10, 100) if not reserved2(v)]
RES2 = [v for v in range(10, 100) if reserved2(v)]
assert len(RES2) == 32


def lit(r, mode="train"):
    if r.random() < 0.5:
        return r.randint(2, 9)
    return r.choice(RES2 if mode == "test" else UNRES2)


def lit_like(r, v, mode):
    return r.randint(2, 9) if v < 10 else r.choice(RES2 if mode == "test" else UNRES2)


def sample_value_wrapped(r, d, mode):
    """Old-row draws through the new reserved rule at every digit count."""
    population = G.digit_range(d)
    while True:
        v = population[r.randrange(len(population))]
        if mode == "train" and not reserved(v):
            return v
        if mode == "test" and v >= 1000 and G.is_reserved(v):
            return v
        if mode == "any":
            return v


def sample_tree_wrapped(r, shape, ops, mode, dmin, dmax, rounds=200):
    n_leaves = 1 if shape == "L" else 2 if shape == "B" else 3 if shape in ("LN", "RN") else 4
    for _ in range(rounds):
        ds = [r.randint(dmin, dmax) for _ in range(n_leaves)]
        if not G.interval_feasible(G.build_tree(shape, ops, ds)):
            continue
        for _ in range(20):
            tree = G.build_tree(shape, ops, [sample_value_wrapped(r, d, mode) for d in ds])
            if G.evaluate(tree) is not None:
                return tree
    for _ in range(200_000):
        tree = G.build_tree(shape, ops, [sample_value_wrapped(r, dmin, mode)
                                         for _ in range(n_leaves)])
        if G.evaluate(tree) is not None:
            return tree
    raise RuntimeError(f"cannot sample {shape}:{ops} in mode {mode}")


def draw_unique_old(r, used, shape, ops, mode, dmin, dmax):
    for _ in range(10_000):
        tree = sample_tree_wrapped(r, shape, ops, mode, dmin, dmax)
        key = G.expr_text(tree)
        if key not in used:
            used.add(key)
            return tree
    raise RuntimeError(f"could not draw a fresh old expression for {shape}:{ops}")


# --------------------------------------------------------------------------
# Function grammar sampling
# --------------------------------------------------------------------------
def sample_body(r, arity, mode="train"):
    params = ("x",) if arity == 1 else ("x", "y")
    while True:
        shape = r.choice(("B", "LN", "RN"))
        n = 2 if shape == "B" else 3
        leaves = [r.choice(params) if r.random() < 0.5 else lit(r, mode) for _ in range(n)]
        if not all(p in leaves for p in params):
            continue
        ops = r.choice(OPS) if shape == "B" else "".join(r.choice(G.TRAIN_COMBOS[shape]))
        fn = {"params": params, "body": G.build_tree(shape, ops, leaves),
              "shape": shape, "ops": ops}
        if body_ok(fn):
            return fn


def sample_functions(r, n, mode="train", arities=None):
    while True:
        names = r.choice((("f", "g"), ("g", "f")))[:n] if n == 2 else (r.choice(("f", "g")),)
        fns = []
        for k, name in enumerate(names):
            arity = arities[k] if arities else r.choice((1, 2))
            fns.append({"name": name, **sample_body(r, arity, mode)})
        if n == 2 and len(fns[0]["params"]) == len(fns[1]["params"]) \
                and signature(fns[0]) == signature(fns[1]):
            continue
        return fns


def sample_arg(r, mode="train", p_b=1 / 3):
    if r.random() < p_b:
        return (r.choice(OPS), lit(r, mode), lit(r, mode))
    return lit(r, mode)


def call(fn, args):
    return ("call", fn["name"], tuple(args))


def lit_args(r, fn, mode="train"):
    return [lit(r, mode) for _ in fn["params"]]


def sample_train_row(r, form=None, mode="train", p_b=1 / 3):
    """One training-grammar row: exactly one call. form in C, CL, LC."""
    while True:
        n = r.choice((1, 2))
        fns = sample_functions(r, n, mode)
        fn = r.choice(fns)
        c = call(fn, [sample_arg(r, mode, p_b) for _ in fn["params"]])
        fm = form or r.choice(("C", "CL", "LC"))
        main = c if fm == "C" else (r.choice(OPS), c, lit(r, mode)) if fm == "CL" \
            else (r.choice(OPS), lit(r, mode), c)
        if value(fns, main) is not None:
            return fns, main, fm


def pick2(r, fns, same):
    if same:
        fn = r.choice(fns)
        return fn, fn
    a, b = r.sample(fns, 2)
    return a, b


def sample_combo_row(r, shape, same, mode="train"):
    """Held-out families P, N1, N2; arguments are single literals."""
    while True:
        n = r.choice((1, 2)) if same else 2
        fns = sample_functions(r, n, mode)
        outer, inner = pick2(r, fns, same)
        if shape == "N2" and len(outer["params"]) != 2:
            continue
        if shape == "P":
            main = (r.choice(OPS), call(outer, lit_args(r, outer, mode)),
                    call(inner, lit_args(r, inner, mode)))
        elif shape == "N1":
            inner_call = call(inner, lit_args(r, inner, mode))
            main = call(outer, [inner_call] + lit_args(r, outer, mode)[1:])
        else:
            inner_call = call(inner, lit_args(r, inner, mode))
            main = call(outer, [lit(r, mode), inner_call])
        if value(fns, main) is not None:
            return fns, main


def sample_deeper_row(r, shape, mode="train"):
    """Three-call forms N3, P3, N1P, PN1; two functions, both called."""
    while True:
        fns = sample_functions(r, 2, mode)
        a, b, c = (r.choice(fns) for _ in range(3))
        if len({a["name"], b["name"], c["name"]}) < 2:
            continue
        la = lambda f: lit_args(r, f, mode)
        nest = lambda outer, inner: call(outer, [inner] + la(outer)[1:])
        if shape == "N3":
            main = nest(a, nest(b, call(c, la(c))))
        elif shape == "P3":
            main = (r.choice(OPS), (r.choice(OPS), call(a, la(a)), call(b, la(b))),
                    call(c, la(c)))
        elif shape == "N1P":
            main = (r.choice(OPS), nest(a, call(b, la(b))), call(c, la(c)))
        else:
            main = (r.choice(OPS), call(a, la(a)), nest(b, call(c, la(c))))
        if value(fns, main) is not None:
            return fns, main


# --------------------------------------------------------------------------
# Ambiguity rules 4-9 on the expression tree
# --------------------------------------------------------------------------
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


def tree_mutants(fns, main):
    """Rules 4-8: one wrong program per mutation, as (functions, main)."""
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


def swap_mutants(fns, main):
    """Rule 9: the two arguments of one two-argument call swapped."""
    out = []
    for path in calls_in(main):
        c = get_at(main, path)
        if len(c[2]) == 2:
            out.append((fns, put_at(main, path, ("call", c[1], (c[2][1], c[2][0])))))
    return out


def cheap_ambiguity_ok(fns, main, v=None):
    """Rules 4-9 and 11, evaluated on the tree. Rule 12/13 handled by callers."""
    v = value(fns, main) if v is None else v
    if v is None or v == 0:
        return False
    for f2, m2 in tree_mutants(fns, main) + swap_mutants(fns, main):
        if value(f2, m2) == v:
            return False
    return True


# --------------------------------------------------------------------------
# Tagged layout, the small RV64 emulator and rule-10 machine mutants
# --------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


def sx(v, bits=64):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def emu_run(code, max_steps=20_000):
    """The spec's six-instruction emulator; int32 exit value or None (crash)."""
    x = [0] * 32
    pc, n = 0, len(code)
    for _ in range(max_steps):
        if pc < 0 or pc + 4 > n or pc % 4:
            return None
        w = int.from_bytes(code[pc:pc + 4], "little")
        op = w & 0x7F
        rd, rs1, rs2 = (w >> 7) & 31, (w >> 15) & 31, (w >> 20) & 31
        f3, f7 = (w >> 12) & 7, w >> 25
        nxt = pc + 4
        if op == 0x13 and f3 == 0:
            val = (x[rs1] + sx(w >> 20, 12)) & MASK64
        elif op == 0x33 and f3 == 0:
            if f7 == 0:
                val = (x[rs1] + x[rs2]) & MASK64
            elif f7 == 0x20:
                val = (x[rs1] - x[rs2]) & MASK64
            elif f7 == 1:
                val = (sx(x[rs1]) * sx(x[rs2])) & MASK64
            else:
                return None
        elif op == 0x6F:
            imm = (((w >> 31) & 1) << 20) | (((w >> 21) & 0x3FF) << 1) \
                | (((w >> 20) & 1) << 11) | (((w >> 12) & 0xFF) << 12)
            val = (pc + 4) & MASK64
            nxt = pc + sx(imm, 21)
        elif op == 0x67 and f3 == 0:
            val = (pc + 4) & MASK64
            nxt = (x[rs1] + sx(w >> 20, 12)) & ~1
        elif w == 0x73:
            return sx(x[10], 32) if x[17] == 93 else None
        else:
            return None
        if rd:
            x[rd] = val
        pc = nxt
    return None


def body_items(fn):
    items = [("mv_t1", MV_T1_A0)]
    if len(fn["params"]) == 2:
        items.append(("mv_t2", MV_T2_A1))
    items.append(("body", compile_body(fn["body"], 0)))
    items.append(("ret", RET))
    return items


def main_items(e, i, out, argpos=None):
    if not has_call(e):
        out.append((("arg", argpos) if argpos else "lit", G.compile_expr(e, i)))
        return
    if is_call(e):
        _, name, args = e
        if i == 1:
            out.append(("mv_s0", MV_S0_A0))
        start = len(out)
        for k, arg in enumerate(args):
            main_items(arg, k, out, argpos=("pending", k))
        n_jal = sum(1 for t in out if isinstance(t[0], tuple) and t[0][0] == "jal")
        for j in range(start, len(out)):
            tag, blob = out[j]
            if isinstance(tag, tuple) and tag[0] == "arg" and tag[1] \
                    and tag[1][0] == "pending":
                out[j] = (("arg", (n_jal, tag[1][1], i)), blob)
        out.append((("jal", name, n_jal), None))
        if i == 1:
            out.append(("mv_a1a0", MV_A1_A0))
            out.append(("mv_a0s0", MV_A0_S0))
        return
    op, left, right = e
    main_items(left, i, out, argpos)
    main_items(right, i + 1, out, argpos)
    out.append(("op", G.OP_CODE[(i, i + 1)][op]))


def layout(fns, main):
    out = [("li_t0", G.LI_T0_10)]
    main_items(main, 0, out)
    out += [("li_a7", G.LI_A7_93), ("ecall", elf.ECALL)]
    return [(f["name"], body_items(f)) for f in fns], out


def assemble(fitems, mitems, jal_override=None):
    """Build code; jal_override maps call number to (target name, extra bytes)."""
    jal_override = jal_override or {}
    start, at = {}, 4
    blobs = []
    for name, items in fitems:
        start[name] = at
        blob = b"".join(x for _, x in items)
        blobs.append(blob)
        at += len(blob)
    code, pos = b"", at
    for tag, blob in mitems:
        if isinstance(tag, tuple) and tag[0] == "jal":
            name, extra = jal_override.get(tag[2], (tag[1], 0))
            code += jal(1, start[name] + extra - pos)
            pos += 4
        else:
            code += blob
            pos += len(blob)
    return jal(0, at) + b"".join(blobs) + code


def machine_mutants(fns, main):
    """Rule 10: reason -> list of mutated code blobs."""
    fitems, mitems = layout(fns, main)
    names = [f["name"] for f in fns]
    jals = [(j, t) for j, t in enumerate(mitems)
            if isinstance(t[0], tuple) and t[0][0] == "jal"]
    out = defaultdict(list)
    for _, (tag, _blob) in jals:
        call_no, name = tag[2], tag[1]
        for other in names:
            if other != name:
                out["redirect_any_arity"].append(assemble(fitems, mitems, {call_no: (other, 0)}))
        out["jal_plus4"].append(assemble(fitems, mitems, {call_no: (name, 4)}))
        out["jal_minus4"].append(assemble(fitems, mitems, {call_no: (name, -4)}))
    for j, (tag, _) in enumerate(mitems):
        if tag in ("mv_s0", "mv_a1a0", "mv_a0s0"):
            out[f"no_{tag}"].append(assemble(fitems, mitems[:j] + mitems[j + 1:]))
        if isinstance(tag, tuple) and tag[0] == "arg" and tag[1] and tag[1][1] == 1:
            out["arg2_not_loaded"].append(assemble(fitems, mitems[:j] + mitems[j + 1:]))
    called = {tag[1] for _, (tag, _blob) in jals}
    for k, (name, items) in enumerate(fitems):
        if name in called:
            for j, (tag, _) in enumerate(items):
                if tag in ("mv_t1", "mv_t2"):
                    f2 = list(fitems)
                    f2[k] = (name, items[:j] + items[j + 1:])
                    out[f"no_{tag}"].append(assemble(f2, mitems))
    return out


def machine_ambiguity_ok(fns, main, v=None):
    v = value(fns, main) if v is None else v
    return not any(emu_run(code) == v
                   for programs in machine_mutants(fns, main).values() for code in programs)


# --------------------------------------------------------------------------
# Toolchain check
# --------------------------------------------------------------------------
def asm_body(e, i):
    if isinstance(e, int):
        return G.assembly_of(e, i)
    if isinstance(e, str):
        return f"addi a{i}, t{1 if e == 'x' else 2}, 0"
    mnemonic = {"+": "add", "-": "sub", "*": "mul"}[e[0]]
    return "\n".join((asm_body(e[1], i), asm_body(e[2], i + 1),
                      f"{mnemonic} a{i}, a{i}, a{i + 1}"))


def asm_main(e, i, out):
    if not has_call(e):
        out.append(G.assembly_of(e, i))
        return
    if is_call(e):
        if i == 1:
            out.append("addi s0, a0, 0")
        for k, arg in enumerate(e[2]):
            asm_main(arg, k, out)
        out.append(f"jal ra, {e[1]}")
        if i == 1:
            out.extend(("addi a1, a0, 0", "addi a0, s0, 0"))
        return
    asm_main(e[1], i, out)
    asm_main(e[2], i + 1, out)
    mnemonic = {"+": "add", "-": "sub", "*": "mul"}[e[0]]
    out.append(f"{mnemonic} a{i}, a{i}, a{i + 1}")


def asm_program(functions, main):
    lines = ["_start:", "jal x0, main"]
    for fn in functions:
        lines.append(f"{fn['name']}:")
        lines.append("addi t1, a0, 0")
        if len(fn["params"]) == 2:
            lines.append("addi t2, a1, 0")
        lines.append(asm_body(fn["body"], 0))
        lines.append("jalr x0, 0(ra)")
    lines.append("main:")
    lines.append("li t0, 10")
    body = []
    asm_main(main, 0, body)
    lines.extend(body)
    lines.extend(("li a7, 93", "ecall"))
    return "\n".join(lines) + "\n"


def _emu_qemu(item):
    code, expected = item
    got = elf.run(elf.build(code)).exit_value
    return expected, got


def check_toolchain(workers=1):
    """Assembler vs encoder, jal formula, every form, examples and emulator."""
    objdump = next((t for t in D.OBJDUMPS if shutil.which(t)), None)
    missing = [name for name, found in ((D.AS, shutil.which(D.AS)),
                                        (" or ".join(D.OBJDUMPS), objdump)) if not found]
    if missing:
        return {"ran": False, "reason": f"not on PATH: {', '.join(missing)}"}
    try:
        fixed_src = "\n".join(NEW_WORDS) + "\n"
        fixed = G.assembled_bytes(fixed_src, objdump)
        expected_fixed = b"".join(NEW_WORDS.values())
        distances = list(range(-1024, 1025, 4))
        jal_src = "\n".join(f"jal {'x0' if rd == 0 else 'ra'}, .+{d}" if d >= 0
                            else f"jal {'x0' if rd == 0 else 'ra'}, .{d}"
                            for rd in (0, 1) for d in distances) + "\n"
        jal_got = G.assembled_bytes(jal_src, objdump)
        jal_expected = b"".join(jal(rd, d) for rd in (0, 1) for d in distances)
        programs = {}
        for ex in EXAMPLES:
            programs[ex["title"]] = G.assembled_bytes(
                asm_program(ex["functions"], ex["main"]), objdump)
    except subprocess.CalledProcessError as exc:
        return {"ran": False, "reason": f"assembler failed: {(exc.stderr or b'')[:200]!r}"}
    mismatches = []
    if fixed != expected_fixed:
        mismatches.append({"fixed_words": fixed.hex(), "expected": expected_fixed.hex()})
    if jal_got != jal_expected:
        bad = [i for i, (a, b) in enumerate(zip(jal_got, jal_expected)) if a != b]
        mismatches.append({"jal_bytes": len(bad), "first": bad[:5]})
    for ex in EXAMPLES:
        built = build(ex["functions"], ex["main"])
        if programs[ex["title"]] != built["code"]:
            mismatches.append({"example_assembly": ex["title"]})
        if elf.to_hex(elf.build(built["code"])) != ex["target_hex"]:
            mismatches.append({"example_target": ex["title"]})
        if built["code"].hex() != ex["target_hex"][240:]:
            mismatches.append({"example_code": ex["title"]})
        if prompt(ex["functions"], ex["main"], ex["def_frame"],
                  ex["use_frame"], ex["words"]) != ex["prompt"]:
            mismatches.append({"example_prompt": ex["title"]})
        if value(ex["functions"], ex["main"]) != ex["value"]:
            mismatches.append({"example_value": ex["title"]})
    for (rd, distance), expected_hex in JAL_WORDS.items():
        if jal(rd, distance).hex() != expected_hex:
            mismatches.append({"jal_table": [rd, distance]})
    # Emulator against QEMU on every example and on 500 machine mutants.
    mutant_codes = []
    for ex in EXAMPLES:
        for programs_ in machine_mutants(ex["functions"], ex["main"]).values():
            mutant_codes.extend(programs_)
    r = D.rng(SEED, "toolchain", "mutants")
    while len(mutant_codes) < 500:
        fns, main, _ = sample_train_row(r)
        for programs_ in machine_mutants(fns, main).values():
            mutant_codes.extend(programs_)
    mutant_codes = mutant_codes[:500]
    emu_bad = []
    with multiprocessing.Pool(workers) as pool:
        for expected, got in pool.imap(_emu_qemu, [(c, emu_run(c)) for c in mutant_codes],
                                       chunksize=8):
            if expected != got:
                emu_bad.append({"emu": expected, "qemu": got})
        example_bad = []
        example_items = []
        for ex in EXAMPLES:
            code = build(ex["functions"], ex["main"])["code"]
            example_items.append((code, emu_run(code)))
        for expected, got in pool.imap(_emu_qemu, example_items):
            if expected != got:
                example_bad.append({"emu": expected, "qemu": got})
    mismatches += [{"emulator_mutants": emu_bad[:5]}] if emu_bad else []
    mismatches += [{"emulator_examples": example_bad[:5]}] if example_bad else []
    return {"ran": True, "assembler": D.tool_version(D.AS),
            "objdump": D.tool_version(objdump), "flags": list(D.AS_FLAGS),
            "fixed_words": len(NEW_WORDS), "jal_distances": len(distances) * 2,
            "whole_programs": len(EXAMPLES), "mutants_compared": len(mutant_codes),
            "mismatches": mismatches[:10], "mismatch_count": len(mismatches)}


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------
def function_records(functions):
    records = []
    for fn in functions:
        records.append({"name": fn["name"], "params": list(fn["params"]),
                        "body": text(fn["body"]), "shape": fn["shape"],
                        "ops": fn["ops"], "size": len(compile_function(fn))})
    return records


def make_func_row(split, index, functions, main, shape, def_frame, use_frame,
                  words, combo=None, extra=None):
    built = build(functions, main)
    positions = {f["name"]: i for i, f in enumerate(functions)}
    calls = [{"target": c["target"], "position": positions[c["target"]],
              "index": c["index"], "offset": c["offset"]} for c in built["calls"]]
    called = calls[0]
    called_fn = functions[called["position"]]
    if combo is None:
        if shape in ("N3", "P3", "N1P", "PN1"):
            combo = shape
        elif shape in ("P", "N1", "N2"):
            same = len({c["position"] for c in calls}) == 1
            combo = f"{shape}:{'same' if same else 'diff'}"
        else:
            place = "only" if len(functions) == 1 else (
                "first" if called["position"] == 0 else "second")
            combo = f"{shape}:{len(called_fn['params'])}:{place}"
    operands = [v for f in functions for v in literals(f["body"])] + literals(main)
    row = {
        "id": f"{split}-{index:0{ID_WIDTH}d}",
        "task": TASK,
        "prompt": prompt(functions, main, def_frame, use_frame, words),
        "value": value(functions, main),
        "target_hex": elf.to_hex(elf.build(built["code"])),
        "code_hex": built["code"].hex(),
        "digits": max(len(str(v)) for v in operands),
        "phrasing": use_frame,
        "shape": shape,
        "ops": main_ops(main),
        "combo": combo,
        "operands": operands,
        "expr": text(main),
        "held_out_combo": shape in ("P", "N1", "N2"),
        "style": "words" if words else "symbols",
        "def_phrasing": def_frame,
        "functions": function_records(functions),
        "n_functions": len(functions),
        "n_calls": len(calls),
        "calls": calls,
        "call_orders": [list(o) for o in call_orders(main, positions)],
        "entry_offset": built["entry_offset"],
        "in_envelope": False,
    }
    if extra:
        row.update(extra)
    return row


def make_old_row(split, index, tree, phrasing, style):
    return G.make_row(split, index, tree, phrasing, style)


def assign_old_rows(p, split, trees):
    """Seen phrasings/styles for old rows; both styles occur in every file."""
    rows, styles = [], []
    for index, tree in enumerate(trees):
        if isinstance(tree, int):
            phrasing = D.rng(p.seed, "phrasing", split, str(tree)).choice(D.SEEN_PHRASINGS)
            style = None
        else:
            phrasing = D.rng(p.seed, "frame", split, G.expr_text(tree)).choice(G.EXPR_SEEN)
            style = D.rng(p.seed, "style", split, G.expr_text(tree)).choice((False, True))
        rows.append(make_old_row(split, index, tree, phrasing, style))
        styles.append(style)
    expr_rows = [i for i, t in enumerate(trees) if not isinstance(t, int)]
    if expr_rows and len({styles[i] for i in expr_rows}) == 1:
        i = expr_rows[0]
        styles[i] = not styles[i]
        rows[i] = make_old_row(split, i, trees[i], rows[i]["phrasing"], styles[i])
    return rows


def plan_retention(p, used_old):
    """test_retention: old kinds with unseen operands from the old reserved pool."""
    trees = []
    for d in range(4, 9):
        values = G.draw_where(D.rng(p.seed, "retention", "L", d), G.digit_range(d), 40,
                              G.is_reserved)
        for v in values:
            used_old.add(str(v))
            trees.append(v)
    for op in OPS:
        r = D.rng(p.seed, "retention", "B", op)
        for _ in range(100):
            trees.append(draw_unique_old(r, used_old, "B", op, "test", 4, 6))
    for (shape, inner, outer), count in G.equal_counts(500, G.nested_keys()).items():
        r = D.rng(p.seed, "retention", shape, inner, outer)
        for _ in range(count):
            trees.append(draw_unique_old(r, used_old, shape, inner + outer, "test", 4, 6))
    order = G.shuffled(trees, D.rng(p.seed, "order", "test_retention"))
    return assign_old_rows(p, "test_retention", order)


def plan_old_train(p, used_old):
    """L 10,000 and expressions 20,000, all through the new reserved rule."""
    trees = []
    quotas = {1: 10, 2: 58, 3: 900, 4: 1807, 5: 1807, 6: 1806, 7: 1806, 8: 1806}
    for d, count in sorted(quotas.items()):
        ok = (lambda v: not reserved(v) and str(v) not in used_old)
        for v in G.draw_where(D.rng(p.seed, "train", "L", d), G.digit_range(d), count, ok):
            used_old.add(str(v))
            trees.append(v)
    for op in OPS:
        r = D.rng(p.seed, "train", "B", op)
        for _ in range(2000):
            trees.append(draw_unique_old(r, used_old, "B", op, "train", 1, 6))
    for (shape, inner, outer), count in G.equal_counts(N_EXPR - 6000, G.nested_keys()).items():
        r = D.rng(p.seed, "train", shape, inner, outer)
        for _ in range(count):
            trees.append(draw_unique_old(r, used_old, shape, inner + outer, "train", 1, 6))
    return trees


# --------------------------------------------------------------------------
# Function training rows: natural, top-up, fill
# --------------------------------------------------------------------------
def func_facts(fns, main):
    built = build(fns, main)
    return {"len": 240 + 2 * len(built["code"]), "entry": built["entry_offset"],
            "offsets": tuple(c["offset"] for c in built["calls"]),
            "sizes": tuple(built["function_sizes"]),
            "index": tuple(c["index"] for c in built["calls"]),
            "n": len(fns)}


def envelope_values(facts):
    return [("len", facts["len"]), ("entry", facts["entry"])] \
        + [("off", off) for off in set(facts["offsets"])]


def plan_function_train(p, used_func):
    """70,000 distinct training programs, cap 704, natural + top-up + fill."""
    r = D.rng(p.seed, "train", "functions")
    train, counts = [], Counter()
    stats = Counter()

    def draw():
        while True:
            fns, main, fm = sample_train_row(r)
            key = canon(fns, main)
            if program_key(fns, main) in used_func:
                stats["duplicate_draws"] += 1
                continue
            facts = func_facts(fns, main)
            if facts["len"] > CAP:
                stats["over_cap"] += 1
                continue
            return key, fm, facts, fns, main

    def add(item):
        key, fm, facts, fns, main = item
        used_func.add(program_key(fns, main))
        train.append((fm, facts, fns, main))
        for v in envelope_values(facts):
            counts[v] += 1

    while len(train) < N_FUNC_NATURAL:
        add(draw())
    stats["natural"] = len(train)
    thin = {v for v, c in counts.items() if c < TOPUP_TARGET}
    stats["thin_before"] = len(thin)
    stats["thin_before_values"] = sorted((k, v, counts[(k, v)]) for k, v in thin)
    draws = kept = 0
    while thin and draws < TOPUP_BUDGET and len(train) < N_FUNC:
        draws += 1
        item = draw()
        if any(v in thin for v in envelope_values(item[2])):
            add(item)
            kept += 1
            thin = {v for v in thin if counts[v] < TOPUP_TARGET}
    stats["topup_draws"], stats["topup_kept"] = draws, kept
    stats["thin_after"] = len(thin)
    stats["thin_after_values"] = sorted((k, v, counts[(k, v)]) for k, v in thin)
    while len(train) < N_FUNC:
        add(draw())
    stats["total"] = len(train)
    return train, stats


# --------------------------------------------------------------------------
# Validation tail and envelope
# --------------------------------------------------------------------------
def called_place(row):
    call = row["calls"][0]
    if row["n_functions"] == 1:
        return "only"
    return "first" if call["position"] == 0 else "second"


def validation_coverage(rows):
    """Old shapes plus, per training shape, arity x n_functions x called place."""
    old = {r["shape"] for r in rows if r["task"] != TASK}
    func = [r for r in rows if r["task"] == TASK]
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
        want = {(a, n, place) for a in (1, 2) for n, places in ((1, ("only",)), (2, ("first", "second")))
                for place in places}
        for item in sorted(want - have):
            missing.add((shape, item))
    return missing, {
        "old_shapes": dict(sorted(Counter(r["shape"] for r in rows if r["task"] != TASK).items())),
        "func_shapes": dict(sorted(Counter(r["shape"] for r in func).items())),
        "func_forms": dict(sorted(Counter(
            f"{r['shape']}:{len(r['functions'][r['calls'][0]['position']]['params'])}:"
            f"{r['n_functions']}:{called_place(r)}" for r in func).items())),
    }


def assign_envelope(rows):
    """Envelope from function rows before the validation tail; write in_envelope."""
    counts = {"len": Counter(), "entry": Counter(), "off": Counter()}
    for row in rows[:TRAIN_ROWS - VALIDATION_TAIL]:
        if row["task"] != TASK:
            continue
        counts["len"][len(row["target_hex"])] += 1
        counts["entry"][row["entry_offset"]] += 1
        for off in {c["offset"] for c in row["calls"]}:
            counts["off"][off] += 1
    envelope = {kind: {v for v, c in counter.items() if c >= ENVELOPE_FLOOR}
                for kind, counter in counts.items()}
    for row in rows:
        if row["task"] == TASK:
            row["in_envelope"] = (len(row["target_hex"]) in envelope["len"]
                                  and row["entry_offset"] in envelope["entry"]
                                  and all(c["offset"] in envelope["off"] for c in row["calls"]))
    return envelope, counts


def in_envelope(facts, envelope):
    return facts["len"] in envelope["len"] and facts["entry"] in envelope["entry"] \
        and all(off in envelope["off"] for off in facts["offsets"])


def missing_envelope_values(facts, envelope):
    missing = []
    if facts["len"] not in envelope["len"]:
        missing.append(["len", facts["len"]])
    if facts["entry"] not in envelope["entry"]:
        missing.append(["entry", facts["entry"]])
    for off in sorted(set(facts["offsets"])):
        if off not in envelope["off"]:
            missing.append(["off", off])
    return missing


# --------------------------------------------------------------------------
# Protected files
# --------------------------------------------------------------------------
def new_values_structures(fns, main):
    return fns, main


def relit_main(e, r):
    if isinstance(e, int):
        return lit_like(r, e, "test")
    if is_call(e):
        return ("call", e[1], tuple(relit_main(a, r) for a in e[2]))
    return (e[0], relit_main(e[1], r), relit_main(e[2], r))


def main_lits(e):
    if isinstance(e, int):
        return [e]
    if is_call(e):
        return [v for a in e[2] for v in main_lits(a)]
    return main_lits(e[1]) + main_lits(e[2])


def two_digit_lits(e):
    if isinstance(e, int):
        return [e] if e >= 10 else []
    if isinstance(e, str):
        return []
    if is_call(e):
        return [v for a in e[2] for v in two_digit_lits(a)]
    return two_digit_lits(e[1]) + two_digit_lits(e[2])


def func_phrasing(p, split, key, def_choices=DEF_SEEN, use_choices=USE_SEEN):
    r = D.rng(p.seed, "phrasing", split, key)
    return r.choice(def_choices), r.choice(use_choices), r.choice((False, True))


def gen_new_values(p, used_programs, used_prompts, envelope):
    stats = {form: Counter() for form in ("C", "CL", "LC")}
    rows, structures = [], []
    value_counts = Counter()
    pair_no = 0
    for form in ("C", "CL", "LC"):
        want = {"C": 334, "CL": 333, "LC": 333}[form]
        r = D.rng(p.seed, "test_new_values", form)
        got = 0
        while got < want:
            fns, main, _ = sample_train_row(r, form=form, mode="test")
            st = stats[form]
            st["candidates"] += 1
            called = get_at(main, calls_in(main)[0])[1]
            body = next(f["body"] for f in fns if f["name"] == called)
            if not (two_digit_lits(main) + two_digit_lits(body)):
                st["no two-digit literal in main or called body"] += 1
                continue
            facts = func_facts(fns, main)
            if facts["len"] > CAP:
                st["cap"] += 1
                continue
            if not in_envelope(facts, envelope):
                st["envelope"] += 1
                for kind, val in missing_envelope_values(facts, envelope):
                    st[f"envelope:{kind}={val}"] += 1
                continue
            if not cheap_ambiguity_ok(fns, main):
                st["ambiguous"] += 1
                continue
            key = canon(fns, main)
            if program_key(fns, main) in used_programs:
                st["not unique"] += 1
                continue
            v = value(fns, main)
            partner = None
            for _ in range(200):
                m2 = relit_main(main, r)
                if main_lits(m2) == main_lits(main):
                    continue
                v2 = value(fns, m2)
                if v2 is None or v2 == v or not cheap_ambiguity_ok(fns, m2, v2):
                    continue
                k2 = program_key(fns, m2)
                if k2 in used_programs or k2 == program_key(fns, main):
                    continue
                partner = (m2, v2, k2)
                break
            if partner is None:
                st["no partner in 200 tries"] += 1
                continue
            m2, v2, k2 = partner
            if value_counts[v] >= 10 or value_counts[v2] >= 10:
                st["rule 12"] += 1
                continue
            if not machine_ambiguity_ok(fns, main, v) or not machine_ambiguity_ok(fns, m2, v2):
                st["rule 10"] += 1
                continue
            used_programs.add(program_key(fns, main))
            used_programs.add(k2)
            value_counts[v] += 1
            value_counts[v2] += 1
            def_frame, use_frame, words = func_phrasing(p, "test_new_values", key)
            for m, val in ((main, v), (m2, v2)):
                row = make_func_row("test_new_values", len(rows), fns, m, form,
                                    def_frame, use_frame, words, extra={"pair": pair_no})
                row["in_envelope"] = True
                rows.append(row)
                structures.append((fns, m))
            pair_no += 1
            got += 1
            st["accepted"] += 1
    return rows, structures, stats


def gen_family(p, split, shape, same, count, used_programs, used_prompts,
               envelope, value_counts, r):
    st = Counter()
    rows = []
    label = f"{shape}:{'same' if same else 'diff'}"
    while len(rows) < count:
        fns, main = sample_combo_row(r, shape, same)
        st["candidates"] += 1
        facts = func_facts(fns, main)
        if not in_envelope(facts, envelope):
            st["envelope"] += 1
            for kind, val in missing_envelope_values(facts, envelope):
                st[f"envelope:{kind}={val}"] += 1
            continue
        if not cheap_ambiguity_ok(fns, main):
            st["ambiguous"] += 1
            continue
        key = canon(fns, main)
        if program_key(fns, main) in used_programs:
            st["not unique"] += 1
            continue
        v = value(fns, main)
        if value_counts[v] >= 10:
            st["rule 12"] += 1
            continue
        if not machine_ambiguity_ok(fns, main, v):
            st["rule 10"] += 1
            continue
        used_programs.add(program_key(fns, main))
        value_counts[v] += 1
        def_frame, use_frame, words = func_phrasing(p, split, key)
        row = make_func_row(split, len(rows), fns, main, shape,
                            def_frame, use_frame, words, combo=label)
        row["in_envelope"] = True
        rows.append(row)
        st["accepted"] += 1
    return rows, st


def gen_deeper(p, used_programs, envelope):
    stats = {}
    rows = []
    value_counts = Counter()
    for shape in ("N3", "P3", "N1P", "PN1"):
        st = Counter()
        stats[shape] = st
        r = D.rng(p.seed, "test_deeper", shape)
        got = 0
        while got < 500:
            fns, main = sample_deeper_row(r, shape)
            st["candidates"] += 1
            if not cheap_ambiguity_ok(fns, main):
                st["ambiguous"] += 1
                continue
            key = canon(fns, main)
            if program_key(fns, main) in used_programs:
                st["not unique"] += 1
                continue
            v = value(fns, main)
            if value_counts[v] >= 10:
                st["rule 12"] += 1
                continue
            if not machine_ambiguity_ok(fns, main, v):
                st["rule 10"] += 1
                continue
            facts = func_facts(fns, main)
            used_programs.add(program_key(fns, main))
            value_counts[v] += 1
            def_frame, use_frame, words = func_phrasing(p, "test_deeper", key)
            row = make_func_row("test_deeper", len(rows), fns, main, shape,
                                def_frame, use_frame, words)
            row["in_envelope"] = in_envelope(facts, envelope)
            rows.append(row)
            got += 1
            st["accepted"] += 1
    return rows, stats


def litonly(main):
    return all(isinstance(a, int) for path in calls_in(main) for a in get_at(main, path)[2])


def gen_control(p, comp_rows, used_programs, envelope):
    """300,000 one-call candidates, then serve each composition row."""
    pool, pool_len = defaultdict(list), defaultdict(list)
    st = Counter()
    r = D.rng(p.seed, "test_control", "pool")
    for _ in range(300_000):
        fns, main, fm = sample_train_row(r)
        st["drawn"] += 1
        facts = func_facts(fns, main)
        if facts["len"] > CAP or not in_envelope(facts, envelope):
            st["envelope/cap"] += 1
            continue
        if not cheap_ambiguity_ok(fns, main):
            st["ambiguous"] += 1
            continue
        key = canon(fns, main)
        if program_key(fns, main) in used_programs:
            st["not unique"] += 1
            continue
        used_programs.add(program_key(fns, main))
        item = (key, fm, facts, fns, main)
        pool[(facts["len"], facts["offsets"][0])].append(item)
        pool_len[facts["len"]].append(item)
    st["pool_candidates"] = sum(len(v) for v in pool.values())
    taken = set()
    value_counts = Counter()
    rows = []
    matched = defaultdict(Counter)
    missing = Counter()

    def take(lst, comp_facts):
        order = sorted(range(len(lst)), key=lambda i: (
            not litonly(lst[i][4]), lst[i][2]["entry"] != comp_facts["entry"],
            lst[i][2]["n"] != comp_facts["n"]))
        for i in order:
            item = lst[i]
            if item[0] in taken:
                continue
            v = value(item[3], item[4])
            if value_counts[v] >= 10:
                taken.add(item[0])
                continue
            if not machine_ambiguity_ok(item[3], item[4], v):
                st["rule 10 at serving"] += 1
                taken.add(item[0])
                continue
            taken.add(item[0])
            return item
        return None

    for comp in comp_rows:
        comp_facts = {"len": len(comp["target_hex"]),
                      "entry": comp["entry_offset"],
                      "offsets": tuple(c["offset"] for c in comp["calls"]),
                      "n": comp["n_functions"]}
        item, how = None, 0
        for candidate_how, key in ((2, (comp_facts["len"], comp_facts["offsets"][1])),
                                   (1, (comp_facts["len"], comp_facts["offsets"][0]))):
            item = take(pool.get(key, []), comp_facts)
            if item is not None:
                how = candidate_how
                break
        if item is None:
            item = take(pool_len.get(comp_facts["len"], []), comp_facts)
            how = 0
        if item is None:
            missing[comp["combo"]] += 1
            continue
        key, fm, facts, fns, main = item
        v = value(fns, main)
        value_counts[v] += 1
        def_frame, use_frame, words = func_phrasing(p, "test_control", key)
        row = make_func_row("test_control", len(rows), fns, main, fm,
                            def_frame, use_frame, words,
                            extra={"control_of": comp["id"], "matched_call": how,
                                   "entry_matched": facts["entry"] == comp_facts["entry"]})
        row["in_envelope"] = True
        rows.append(row)
        matched[comp["combo"]][how] += 1
        st[f"matched_call {how}"] += 1
        st["entry_matched"] += facts["entry"] == comp_facts["entry"]
        st[f"shape {fm}"] += 1
    st["missing"] = sum(missing.values())
    return rows, {"pool": st, "matched": {k: dict(v) for k, v in matched.items()},
                  "missing": dict(missing)}


def gen_unseen_phrasings(p, nv_rows, structures):
    """The programs of test_new_values; 1,000 new definition, 1,000 new use frames."""
    rows = []
    for i, (nv, (fns, main)) in enumerate(zip(nv_rows, structures)):
        pair = nv["pair"]
        words = nv["style"] == "words"
        if i < 1000:
            def_frame = D.rng(p.seed, "unseen", "definition", pair).choice(DEF_HELD)
            use_frame = nv["phrasing"]
            wording = "definition"
        else:
            def_frame = nv["def_phrasing"]
            use_frame = D.rng(p.seed, "unseen", "use", pair).choice(USE_HELD)
            wording = "use"
        row = make_func_row("test_unseen_phrasings", i, fns, main, nv["shape"],
                            def_frame, use_frame, words,
                            extra={"pair": pair, "wording": wording})
        row["in_envelope"] = True
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Execution, statistics, manifest
# --------------------------------------------------------------------------
def _execute(item):
    key, value_, code_hex = item
    run = elf.run(elf.build(bytes.fromhex(code_hex)))
    return key, value_, run.exit_value, run.returncode


def execute_all(p, rows_by_split):
    distinct = {}
    for rows in rows_by_split.values():
        for row in rows:
            distinct.setdefault(row["code_hex"], row["value"])
    items = [(code, value_, code) for code, value_ in sorted(distinct.items())]
    with multiprocessing.Pool(p.workers) as pool:
        results = list(D.progress(pool.imap(_execute, items, chunksize=32), len(items), "qemu"))
    bad = [{"code": code, "value": value_, "exit_value": got, "returncode": rc}
           for code, value_, got, rc in results if got != value_]
    bad_rc = [{"code": code, "value": value_, "returncode": rc}
              for code, value_, got, rc in results
              if got == value_ and rc != value_ % 256]
    return {"distinct_programs": len(items),
            "rows": sum(len(r) for r in rows_by_split.values()),
            "passed": len(items) - len(bad), "failed": len(bad),
            "bad_returncode": len(bad_rc), "first_failures": (bad + bad_rc)[:20]}


def file_stats(rows):
    stats = {
        "rows": len(rows),
        "by_task": D.count_by(r["task"] for r in rows),
        "by_shape": D.count_by(r["shape"] for r in rows),
        "by_combo": D.count_by(r["combo"] for r in rows),
        "by_digits": D.count_by(r["digits"] for r in rows),
        "by_phrasing": D.count_by(r["phrasing"] for r in rows),
        "by_target_hex_length": D.count_by(len(r["target_hex"]) for r in rows),
        "value_min": min(r["value"] for r in rows),
        "value_max": max(r["value"] for r in rows),
        "negative_values": sum(r["value"] < 0 for r in rows),
        "longest_target_hex": max(len(r["target_hex"]) for r in rows),
    }
    func = [r for r in rows if r["task"] == TASK]
    if func:
        stats.update({
            "by_style": D.count_by(r["style"] for r in func),
            "by_def_phrasing": D.count_by(r["def_phrasing"] for r in func),
            "by_n_functions": D.count_by(r["n_functions"] for r in func),
            "by_entry_offset": D.count_by(r["entry_offset"] for r in func),
            "by_call_distance": D.count_by(c["offset"] for r in func for c in r["calls"]),
            "by_in_envelope": D.count_by(r["in_envelope"] for r in func),
        })
    return stats


def reindex(split, rows):
    for i, row in enumerate(rows):
        row["id"] = f"{split}-{i:0{ID_WIDTH}d}"
    return rows


def family_rates(stats):
    out = {}
    for family, counter in stats.items():
        candidates = counter.get("candidates", 0)
        env = counter.get("envelope", 0)
        out[family] = {k: v for k, v in sorted(counter.items())}
        out[family]["envelope_acceptance"] = round(1 - env / candidates, 6) if candidates else None
    return out


def write_outputs(p, rows_by_split, manifest):
    p.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in D.progress(list(rows_by_split.items()), len(rows_by_split), "write"):
        hashes[f"{name}.jsonl"] = D.write_jsonl(p.out / f"{name}.jsonl", rows)
    manifest["sha256"] = hashes
    (p.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return hashes


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    p = parse_args(argv)
    t_start = time.perf_counter()
    timings = {}

    def timed(name, fn):
        t = time.perf_counter()
        result = fn()
        timings[name] = round(time.perf_counter() - t, 3)
        D.say(f"  done in {timings[name]:.1f}s")
        return result

    D.say(f"functions minimal-ELF dataset -> {p.out}")
    D.say(f"seed {p.seed}, workers {p.workers}, train {TRAIN_ROWS:,} "
          f"(L {N_L:,}, expressions {N_EXPR:,}, functions {N_FUNC:,})")
    if not elf.qemu_available():
        D.say(f"ERROR: {elf.QEMU} not on PATH; rows cannot be verified")
        return 1
    if len(DEF_FRAMES) != 12 or any(t.count("{h}") != 1 or t.count("{b}") != 1
                                    for t in DEF_FRAMES):
        D.say("ERROR: definition frame table is invalid")
        return 1

    D.say("\n[1/8] toolchain check: fixed words, jal formula, every form, examples, emulator")
    toolchain = timed("check_toolchain_s", lambda: check_toolchain(p.workers))
    if not toolchain.get("ran"):
        D.say(f"ERROR: toolchain check did not run: {toolchain.get('reason')}")
        return 1
    if toolchain["mismatch_count"]:
        D.say(f"ERROR: assembler/encoder/emulator disagree: {toolchain['mismatches']}")
        D.say("nothing written")
        return 1
    D.say(f"  {toolchain['fixed_words']} fixed words, {toolchain['jal_distances']} jal words, "
          f"{toolchain['whole_programs']} whole programs, "
          f"{toolchain['mutants_compared']} mutants, 0 mismatches")

    D.say("\n[2/8] retention rows first, then old training rows")
    used_old = set()
    retention_rows = timed("retention_s", lambda: plan_retention(p, used_old))
    old_trees = timed("old_train_plan_s", lambda: plan_old_train(p, used_old))
    old_rows = assign_old_rows(p, TRAIN_FILE, old_trees)
    D.say(f"  retention {len(retention_rows):,}; old training {len(old_rows):,}")

    D.say("\n[3/8] 70,000 function rows: natural, top-up, fill")
    used_func = set()
    func_train, topup = timed("function_train_s", lambda: plan_function_train(p, used_func))
    func_rows = []
    for i, (fm, _facts, fns, main) in enumerate(func_train):
        df, uf, words = func_phrasing(p, TRAIN_FILE, canon(fns, main))
        func_rows.append(make_func_row(TRAIN_FILE, i, fns, main, fm, df, uf, words))
    D.say(f"  natural {topup['natural']:,}, top-up kept {topup['topup_kept']:,} "
          f"from {topup['topup_draws']:,} draws; thin {topup['thin_before']} -> "
          f"{topup['thin_after']}; duplicates {topup['duplicate_draws']:,}, "
          f"over cap {topup['over_cap']:,}")

    D.say("\n[4/8] shuffle, validation tail, envelope")
    rows = old_rows + func_rows
    assert len(rows) == TRAIN_ROWS
    for attempt in range(1000):
        order = G.shuffled(rows, D.rng(p.seed, "order", TRAIN_FILE, attempt))
        missing, coverage = validation_coverage(order[-VALIDATION_TAIL:])
        if not missing:
            break
    else:
        D.say(f"ERROR: validation tail cannot cover every form: {sorted(missing)[:5]}")
        return 1
    train_rows = reindex(TRAIN_FILE, order)
    validation = {"file": TRAIN_FILE, "rows": VALIDATION_TAIL, "reshuffles": attempt,
                  "shape_histogram": D.count_by(r["shape"] for r in train_rows[-VALIDATION_TAIL:]),
                  "coverage": coverage}
    envelope, envelope_counts = assign_envelope(train_rows)
    D.say(f"  validation tail reshuffles {attempt}; envelope "
          f"{len(envelope['len'])} lengths, {len(envelope['entry'])} entry offsets, "
          f"{len(envelope['off'])} call distances")
    below = {kind: sorted((v, c) for v, c in counter.items()
                          if v not in envelope[kind])
             for kind, counter in envelope_counts.items()}
    D.say("  below floor: " + json.dumps(below))
    D.say(f"  training function rows with in_envelope false: "
          f"{sum(r['task'] == TASK and not r['in_envelope'] for r in train_rows)}")

    used_programs = set(used_old) | set(used_func)
    used_prompts = {r["prompt"] for r in retention_rows + train_rows}
    family_stats = {}

    D.say("\n[5/8] protected: new values, composition, probe")
    nv_rows, nv_structures, nv_stats = timed(
        "new_values_s", lambda: gen_new_values(p, used_programs, used_prompts, envelope))
    nv_rows = reindex("test_new_values", nv_rows)
    family_stats["test_new_values"] = family_rates(nv_stats)
    used_prompts.update(r["prompt"] for r in nv_rows)
    D.say(f"  test_new_values {len(nv_rows):,} rows, {len(nv_rows) // 2:,} pairs")

    fam_spec = [("N1", False, 334), ("N1", True, 334), ("N2", False, 333),
                ("N2", True, 333), ("P", False, 333), ("P", True, 333)]
    comp_rows, comp_stats = [], {}
    for shape, same, count in fam_spec:
        label = f"{shape}:{'same' if same else 'diff'}"
        r = D.rng(p.seed, "test_new_combinations", label)
        rows_f, st = gen_family(p, "test_new_combinations", shape, same, count,
                                used_programs, used_prompts, envelope, Counter(), r)
        comp_rows.extend(rows_f)
        comp_stats[label] = st
        D.say(f"  test_new_combinations {label}: {len(rows_f)} rows "
              f"({st['candidates']} candidates, envelope {st['envelope']}, "
              f"ambiguous {st['ambiguous']}, rule10 {st['rule 10']})")
    comp_rows = reindex("test_new_combinations", comp_rows)
    family_stats["test_new_combinations"] = family_rates(comp_stats)
    used_prompts.update(r["prompt"] for r in comp_rows)

    probe_rows, probe_stats = [], {}
    for shape, same, count in fam_spec:
        count = 34 if shape == "N1" else 33
        label = f"{shape}:{'same' if same else 'diff'}"
        r = D.rng(p.seed, "probe_new_combinations", label)
        rows_f, st = gen_family(p, "probe_new_combinations", shape, same, count,
                                used_programs, used_prompts, envelope, Counter(), r)
        probe_rows.extend(rows_f)
        probe_stats[label] = st
    probe_rows = reindex("probe_new_combinations", probe_rows)
    family_stats["probe_new_combinations"] = family_rates(probe_stats)
    used_prompts.update(r["prompt"] for r in probe_rows)
    D.say(f"  probe_new_combinations {len(probe_rows)} rows")

    D.say("\n[6/8] control: 300,000-candidate table, then serve composition rows")
    control_rows, control_stats = timed(
        "control_s", lambda: gen_control(p, comp_rows, used_programs, envelope))
    control_rows = reindex("test_control", control_rows)
    used_prompts.update(r["prompt"] for r in control_rows)
    D.say(f"  test_control {len(control_rows):,} rows; "
          f"matched_call {control_stats['matched']}; missing {control_stats['missing']}")
    if len(control_rows) != TEST_ROWS:
        D.say("ERROR: control could not serve every composition row")
        return 1

    D.say("\n[7/8] deeper and unseen phrasings")
    deeper_rows, deeper_stats = timed("deeper_s", lambda: gen_deeper(p, used_programs, envelope))
    deeper_rows = reindex("test_deeper", deeper_rows)
    family_stats["test_deeper"] = family_rates(deeper_stats)
    used_prompts.update(r["prompt"] for r in deeper_rows)
    D.say(f"  test_deeper {len(deeper_rows):,} rows; in_envelope "
          f"{D.count_by(r['in_envelope'] for r in deeper_rows)}")
    unseen_rows = gen_unseen_phrasings(p, nv_rows, nv_structures)
    unseen_rows = reindex("test_unseen_phrasings", unseen_rows)
    D.say(f"  test_unseen_phrasings {len(unseen_rows):,} rows")

    rows_by_split = {TRAIN_FILE: train_rows, "test_new_values": nv_rows,
                     "test_control": control_rows,
                     "test_new_combinations": comp_rows,
                     "test_deeper": deeper_rows,
                     "test_unseen_phrasings": unseen_rows,
                     "test_retention": retention_rows,
                     "probe_new_combinations": probe_rows}

    D.say("\n[8/8] assertions, QEMU on every distinct program, writing")
    # The spec's binding invariants.
    assert all(len(r["target_hex"]) <= 1000 for rows_ in rows_by_split.values() for r in rows_)
    assert all(r["n_calls"] == 1 for r in train_rows if r["task"] == TASK)
    assert all(r["shape"] in ("C", "CL", "LC") for r in train_rows if r["task"] == TASK)
    assert all(len(r["target_hex"]) <= CAP for r in train_rows if r["task"] == TASK)
    bad_reserved = [r["id"] for r in train_rows for v in r["operands"] if reserved(v)]
    assert not bad_reserved, f"reserved literals in training: {bad_reserved[:5]}"
    assert all(2 <= v <= 99 for rows_ in rows_by_split.values() for r in rows_
               if r["task"] == TASK for v in r["operands"])
    assert sum(r["task"] == TASK for r in train_rows) == N_FUNC
    assert sum(r["task"] != TASK and r["shape"] == "L" for r in train_rows) == N_L
    assert sum(r["task"] != TASK and r["shape"] != "L" for r in train_rows) == N_EXPR
    assert len(nv_rows) == TEST_ROWS and len(comp_rows) == TEST_ROWS
    assert len(deeper_rows) == TEST_ROWS and len(unseen_rows) == TEST_ROWS
    assert len(retention_rows) == 1000 and len(probe_rows) == PROBE_ROWS
    assert all(r["in_envelope"] for rows_ in (nv_rows, comp_rows, control_rows, probe_rows,
                                              unseen_rows) for r in rows_)
    # Old rows use the expressions compiler verbatim (sample).
    sample = D.rng(p.seed, "assert", "old").sample(old_trees, 200)
    for tree in sample:
        phrasing = D.SEEN_PHRASINGS[0] if isinstance(tree, int) else G.EXPR_SEEN[0]
        row = make_old_row("sample", 0, tree, phrasing, False)
        assert row["code_hex"] == G.program(tree).hex()
    # The old rows planned here are disjoint from the retention programs.
    assert not ({G.expr_text(t) for t in old_trees} & {r["expr"] for r in retention_rows})
    # Family envelope acceptance must be at least 60%.
    for split, stats in family_stats.items():
        if split == "test_deeper":
            continue
        for family, st in stats.items():
            rate = st.get("envelope_acceptance")
            if rate is not None and rate < 0.60:
                D.say(f"ERROR: {split} {family} envelope acceptance {rate:.3f} < 0.60")
                return 1
    # No machine program in two files, and none twice in a file (the one
    # deliberate repeat: test_unseen_phrasings holds test_new_values' programs).
    seen_targets = {}
    for name, rows_ in rows_by_split.items():
        for row in rows_:
            other = seen_targets.setdefault(row["target_hex"], (name, row["id"]))
            if other[1] != row["id"] and {other[0], name} != {"test_new_values",
                                                              "test_unseen_phrasings"}:
                D.say(f"ERROR: target of {row['id']} repeats {other[1]}")
                return 1
    # Cross-file prompt uniqueness (the unseen-phrasings file repeats programs,
    # but its held-out frames make new prompts).
    seen_prompts = {}
    for name, rows_ in rows_by_split.items():
        for row in rows_:
            other = seen_prompts.setdefault(row["prompt"], name)
            if other != name and {other, name} != {"test_new_values", "test_unseen_phrasings"}:
                D.say(f"ERROR: prompt in two files: {other} and {name}: {row['prompt'][:80]}")
                return 1
    execution = timed("execute_s", lambda: execute_all(p, rows_by_split))
    D.say(f"  {execution['distinct_programs']:,} distinct programs for "
          f"{execution['rows']:,} rows: {execution['passed']:,} passed, "
          f"{execution['failed']} failed")
    if execution["failed"] or execution["bad_returncode"]:
        D.say(f"ERROR: {execution['first_failures']}")
        D.say("nothing written")
        return 1

    stats = {f"{name}.jsonl": file_stats(rows_) for name, rows_ in rows_by_split.items()}
    target_lengths = {name: sorted({len(r["target_hex"]) for r in rows_})
                      for name, rows_ in rows_by_split.items()}
    timings["total_s"] = round(time.perf_counter() - t_start, 3)
    manifest = {
        "task": TASK,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(p).items())},
        "seed": p.seed,
        "phrasings": G.ALL_PHRASINGS,
        "L_phrasings": list(D.PHRASINGS),
        "expr_frames": G.EXPR_FRAMES,
        "def_frames": DEF_FRAMES,
        "seen_phrasings": {"L": list(D.SEEN_PHRASINGS), "expr": list(G.EXPR_SEEN),
                           "def": list(DEF_SEEN)},
        "held_out_phrasings": {"L": list(D.HELD_OUT_PHRASINGS), "expr": list(G.EXPR_HELD_OUT),
                               "def": list(DEF_HELD)},
        "train_splits": [TRAIN_FILE],
        "test_splits": list(TEST_SPLITS),
        "probe_splits": list(PROBE_SPLITS),
        "paired_test_splits": [["test_new_values", "test_unseen_phrasings"],
                               ["test_new_combinations", "test_control"]],
        "reserved_operands": {
            "rule": "v >= 1000 and splitmix64(v + 20261209) % 5 == 0, or "
                    "10 <= v <= 99 and splitmix64(v + 20261210) % 3 == 0",
            "old_seed": 20261209, "two_digit_seed": 20261210,
            "two_digit_values": RES2,
            "two_digit_unreserved_count": len(UNRES2),
        },
        "instruction_table": G.INSTRUCTION_TABLE + [
            {"asm": asm, "hex": blob.hex(), "source": "assembler"}
            for asm, blob in NEW_WORDS.items()],
        "jal_formula": "u = imm & 0x1FFFFF; word = ((u>>20)&1)<<31 | ((u>>1)&0x3FF)<<21 | "
                       "((u>>11)&1)<<20 | ((u>>12)&0xFF)<<12 | rd<<7 | 0x6F",
        "possible_sets": {"target_lengths": list(POSSIBLE_LENGTHS),
                          "entry_offsets": list(POSSIBLE_ENTRIES),
                          "call_distances": list(POSSIBLE_DISTANCES),
                          "old_rows": {k: list(v) for k, v in POSSIBLE_OLD.items()},
                          "deeper": {k: list(v) for k, v in POSSIBLE_DEEPER.items()},
                          "new_combinations_before_filter": {
                              k: {kk: list(vv) for kk, vv in v.items()}
                              for k, v in POSSIBLE_COMBOS.items()}},
        "envelope_floor": ENVELOPE_FLOOR,
        "envelope": {"target_lengths": sorted(envelope["len"]),
                     "entry_offsets": sorted(envelope["entry"]),
                     "call_distances": sorted(envelope["off"]),
                     "counts": {kind: {str(v): c for v, c in sorted(counter.items())}
                                for kind, counter in envelope_counts.items()}},
        "training_mix": {"L": N_L, "expressions": N_EXPR, "functions": N_FUNC,
                         "function_natural": N_FUNC_NATURAL,
                         "topup_target": TOPUP_TARGET, "topup_budget": TOPUP_BUDGET,
                         "cap": CAP},
        "topup": {k: v for k, v in topup.items()},
        "family_stats": family_stats,
        "control": {"matched_call": control_stats["matched"],
                    "missing": control_stats["missing"],
                    "pool": {k: v for k, v in control_stats["pool"].items()}},
        "files": stats,
        "shape_histograms": {name: s["by_shape"] for name, s in stats.items()},
        "combo_histograms": {name: s["by_combo"] for name, s in stats.items()},
        "target_hex_lengths": target_lengths,
        "validation": validation,
        "checks": {"execution": execution, "toolchain": toolchain},
        "rows_planned": {f"{name}.jsonl": len(rows_) for name, rows_ in rows_by_split.items()},
        "git": {"commit": D.git("rev-parse", "HEAD"),
                "branch": D.git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(D.git("status", "--porcelain")),
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "elf_module_sha256": hashlib.sha256(Path(elf.__file__).read_bytes()).hexdigest()},
        "timings": timings,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    hashes = timed("write_s", lambda: write_outputs(p, rows_by_split, manifest))
    manifest["sha256"] = hashes
    (p.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    D.say("\nSummary (rows per shape; longest target in hex digits)")
    for name, rows_ in rows_by_split.items():
        D.say(f"  {name:28s} {len(rows_):7,}  "
              + " ".join(f"{k}={v}" for k, v in sorted(Counter(r['shape'] for r in rows_).items()))
              + f"  longest {max(len(r['target_hex']) for r in rows_)}")
    for name in TEST_SPLITS + PROBE_SPLITS:
        unseen = sorted(set(target_lengths[name]) - set(target_lengths[TRAIN_FILE]))
        D.say(f"  {name}: target lengths not in training: {unseen or 'none'}")
    D.say("timings: " + ", ".join(f"{k[:-2]} {v:.1f}s" for k, v in timings.items()))
    D.say(f"wall-clock {timings['total_s']:.1f}s, manifest {p.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())