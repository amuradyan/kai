#!/usr/bin/env python3
"""Generate the expressions minimal-ELF dataset (branch expr).

Each row pairs an English prompt for an arithmetic expression with the hex of a
complete minimal RISC-V ELF that computes the expression and calls exit(value).
Expressions are trees of non-negative integer literals and +, -, *; registers
a0, a1, a2 are used as a stack:

    program(e):  li t0, 10 ; compile(e, 0) ; li a7, 93 ; ecall
    compile(literal, i):  li a_i, 0 ; per digit d: mul a_i, a_i, t0 ; addi a_i, a_i, d
    compile(l op r, i):   compile(l, i) ; compile(r, i+1) ; op a_i, a_i, a_{i+1}

Contract: notes/Decisions for the expressions run.md

Pipeline: toolchain check -> plan test expressions first -> training from the
remaining operands -> execute every distinct program under QEMU -> write JSONL
files, manifest and summary. Standard library only. Same seed gives
byte-identical JSONL files (the manifest also records timings and git state).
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
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
from generate_dataset import (  # noqa: E402
    AS, AS_FLAGS, OBJDUMPS, PHRASINGS as L_PHRASINGS, REPO,
    SEEN_PHRASINGS as L_SEEN, HELD_OUT_PHRASINGS as L_HELD_OUT,
    count_by, digits_of, git, progress, rng, say, tool_version, write_jsonl,
)

TASK = "expr"
SEED = 20261209
ID_WIDTH = 6
OUT_DEFAULT = REPO / "dataset" / "processed" / "expr"
TRAIN_FILE = "train_100k"
TEST_SPLITS = ("test_new_values", "test_new_combinations", "test_deeper",
               "test_unseen_phrasings")
PROBE_SPLITS = ("probe_new_combinations",)
TRAIN_ROWS, TEST_ROWS, PROBE_ROWS, VALIDATION_TAIL = 100_000, 2_000, 200, 500
N_L, N_B, N_NESTED = 20_000, 30_000, 50_000
OPS = ("+", "-", "*")
OP_WORDS = {"+": "plus", "-": "minus", "*": "times"}
INT_MIN, INT_MAX = -2**31, 2**31 - 1
REGISTER = ("a0", "a1", "a2")

# The 6 combinations never trained: (shape, inner, outer).
HELD_OUT = {"LN": (("+", "-"), ("-", "*"), ("*", "+")),
            "RN": (("+", "*"), ("-", "+"), ("*", "-"))}
TRAIN_COMBOS = {
    shape: tuple((i, o) for i in OPS for o in OPS if (i, o) not in HELD_OUT[shape])
    for shape in ("LN", "RN")
}
HELD_OUT_COMBO_NAMES = tuple(f"{s}:{i}{o}" for s in ("LN", "RN") for i, o in HELD_OUT[s])
FOUR_LEAF_SHAPES = ("LLN", "LRN", "BB", "RLN")

# Expression frames, globally numbered after the 25 digit phrasings:
# 25-36 seen, 37-40 held out. {e} appears exactly once.
EXPR_FRAMES = [
    "What is {e}?",                              # 25
    "Compute {e}",                               # 26
    "Evaluate {e}",                              # 27
    "A program that returns {e}",                # 28
    "Write a program that returns {e}",          # 29
    "Write a program that computes {e}",         # 30
    "Calculate {e}",                             # 31
    "What does {e} equal?",                      # 32
    "Give me a program that returns {e}",        # 33
    "The result of {e}",                         # 34
    "A program computing {e}",                   # 35
    "Please compute {e}",                        # 36
    # ---- held out: never seen in training ----
    "What's the value of {e}?",                  # 37
    "Can you evaluate {e}?",                     # 38
    "{e} = ?",                                   # 39
    "Build a program that outputs {e}",          # 40
]
EXPR_SEEN = tuple(range(25, 37))
EXPR_HELD_OUT = tuple(range(37, 41))
ALL_PHRASINGS = list(L_PHRASINGS) + EXPR_FRAMES

# --------------------------------------------------------------------------
# Instruction table. Known entries are from the digit note; the a1/a2 blocks
# and the six operations were derived with riscv64-unknown-linux-gnu-as and
# read back through objdump (see check_toolchain). All 4 bytes, little-endian.
# --------------------------------------------------------------------------
LI_T0_10 = bytes.fromhex("9302a000")
LI_A7_93 = bytes.fromhex("9308d005")
LI_REG = {"a0": bytes.fromhex("13050000"),
          "a1": bytes.fromhex("93050000"),
          "a2": bytes.fromhex("13060000")}
MUL_REG_T0 = {"a0": bytes.fromhex("33055502"),
              "a1": bytes.fromhex("b3855502"),
              "a2": bytes.fromhex("33065602")}
ADDI_PATTERN = {"a0": "1305{d}500", "a1": "9385{d}500", "a2": "1306{d}600"}
ADDI_REG = {  # addi a_i, a_i, d: the digit is one hex digit in the encoding
    r: {d: bytes.fromhex(ADDI_PATTERN[r].format(d=f"{d:x}")) for d in range(10)}
    for r in REGISTER
}
OP_CODE = {  # (destination/left register, right register) -> operation -> bytes
    (0, 1): {"+": bytes.fromhex("3305b500"),
             "-": bytes.fromhex("3305b540"),
             "*": bytes.fromhex("3305b502")},
    (1, 2): {"+": bytes.fromhex("b385c500"),
             "-": bytes.fromhex("b385c540"),
             "*": bytes.fromhex("b385c502")},
}
INSTRUCTION_TABLE = [
    {"asm": "li t0, 10", "hex": LI_T0_10.hex(), "source": "digit note"},
    {"asm": "li a7, 93", "hex": LI_A7_93.hex(), "source": "digit note"},
    {"asm": "ecall", "hex": elf.ECALL.hex(), "source": "digit note"},
    *({"asm": f"li {r}, 0", "hex": LI_REG[r].hex(),
       "source": "digit note" if r == "a0" else "assembler"} for r in REGISTER),
    *({"asm": f"mul {r}, {r}, t0", "hex": MUL_REG_T0[r].hex(),
       "source": "digit note" if r == "a0" else "assembler"} for r in REGISTER),
    *({"asm": f"addi {r}, {r}, d", "hex": ADDI_PATTERN[r],
       "source": "digit note" if r == "a0" else "assembler", "digits": "0-9"}
      for r in REGISTER),
    *({"asm": f"{ {'+':'add','-':'sub','*':'mul'}[op] } a{i}, a{i}, a{i+1}",
       "hex": OP_CODE[(i, i + 1)][op].hex(), "source": "assembler"}
      for i in (0, 1) for op in OPS),
]


def program(e) -> bytes:
    """Code bytes for expression tree e (a literal int or (op, left, right))."""
    return b"".join((LI_T0_10, compile_expr(e, 0), LI_A7_93, elf.ECALL))


def compile_expr(e, i: int) -> bytes:
    if i >= len(REGISTER):
        raise ValueError("expression needs a3")
    if isinstance(e, int):
        blocks = (MUL_REG_T0[REGISTER[i]] + ADDI_REG[REGISTER[i]][int(d)] for d in str(e))
        return b"".join((LI_REG[REGISTER[i]], *blocks))
    op, left, right = e
    if i > 1:
        raise ValueError("expression needs a3")
    return b"".join((compile_expr(left, i), compile_expr(right, i + 1), OP_CODE[(i, i + 1)][op]))


def evaluate(e):
    """Value of the tree, or None if any intermediate/final result leaves int32."""
    if isinstance(e, int):
        return e
    op, left, right = e
    a, b = evaluate(left), evaluate(right)
    if a is None or b is None:
        return None
    value = a + b if op == "+" else a - b if op == "-" else a * b
    return value if INT_MIN <= value <= INT_MAX else None


def operands(e) -> list:
    if isinstance(e, int):
        return [e]
    return operands(e[1]) + operands(e[2])


def shape_of(e) -> str:
    if isinstance(e, int):
        return "L"
    _, left, right = e
    l_leaf, r_leaf = isinstance(left, int), isinstance(right, int)
    if l_leaf and r_leaf:
        return "B"
    if r_leaf:
        if isinstance(left[1], int) and isinstance(left[2], int):
            return "LN"
        return "LLN" if isinstance(left[1], tuple) and isinstance(left[2], int) else "LRN"
    if l_leaf:
        if isinstance(right[1], int) and isinstance(right[2], int):
            return "RN"
        return "RLN"
    return "BB"


def ops_of(e) -> str:
    """Operations in the order their instructions appear (post-order)."""
    if isinstance(e, int):
        return ""
    return ops_of(e[1]) + ops_of(e[2]) + e[0]


def expr_text(e, words=False) -> str:
    """Canonical infix with symbols, or the word variant; nested nodes in parens."""
    def child(x):
        return str(x) if isinstance(x, int) else "(" + expr_text(x, words) + ")"
    if isinstance(e, int):
        return str(e)
    op = OP_WORDS[e[0]] if words else e[0]
    return f"{child(e[1])} {op} {child(e[2])}"


def assembly_of(e, i: int = 0) -> str:
    """The spec's program as assembler source (for the toolchain check)."""
    if isinstance(e, int):
        lines = [f"li {REGISTER[i]}, 0"]
        for d in str(e):
            lines += [f"mul {REGISTER[i]}, {REGISTER[i]}, t0", f"addi {REGISTER[i]}, {REGISTER[i]}, {d}"]
        return "\n".join(lines)
    op, left, right = e
    mnemonic = {"+": "add", "-": "sub", "*": "mul"}[op]
    return "\n".join((assembly_of(left, i), assembly_of(right, i + 1),
                      f"{mnemonic} {REGISTER[i]}, {REGISTER[i]}, {REGISTER[i + 1]}"))


def assembly_program(e) -> str:
    return "\n".join(("li t0, 10", assembly_of(e), "li a7, 93", "ecall")) + "\n"


# --------------------------------------------------------------------------
# Toolchain check: the real assembler must emit the table's bytes
# --------------------------------------------------------------------------
DISASSEMBLED_WORD = re.compile(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", re.M)
TOOLCHAIN_EXPRS = [
    0, 7, 42, 4317, 99_999_999,
    ("+", 12, 30), ("-", 100, 1), ("*", 12, 30),
    ("*", ("+", 3, 4), 5), ("+", 3, ("*", 4, 5)),
    ("-", ("*", ("+", 1, 2), 3), 4),
    ("*", ("+", 1, ("*", 2, 3)), 4),
    ("*", ("+", 1, 2), ("-", 3, 4)),
    ("+", 1, ("-", ("*", 2, 3), 4)),
    ("-", 3, 10), ("*", 2, ("-", 3, 10)),
]


def assembled_bytes(source: str, objdump: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src, obj = os.path.join(tmp, "program.s"), os.path.join(tmp, "program.o")
        Path(src).write_text(source)
        subprocess.run([AS, *AS_FLAGS, src, "-o", obj], check=True, capture_output=True)
        listing = subprocess.run([objdump, "-d", obj], check=True, capture_output=True, text=True).stdout
    return b"".join(bytes.fromhex(word)[::-1] for word in DISASSEMBLED_WORD.findall(listing))


def check_toolchain() -> dict:
    """Assemble every new encoding and whole programs; compare with the table."""
    objdump = next((t for t in OBJDUMPS if shutil.which(t)), None)
    missing = [name for name, found in ((AS, shutil.which(AS)), (" or ".join(OBJDUMPS), objdump))
               if not found]
    if missing:
        say(f"  toolchain check SKIPPED: not on PATH: {', '.join(missing)}")
        return {"ran": False, "reason": f"not on PATH: {', '.join(missing)}"}
    lines, expected = [], b""
    for r in ("a0", "a1", "a2"):
        lines.append(f"li {r}, 0")
        expected += LI_REG[r]
        lines.append(f"mul {r}, {r}, t0")
        expected += MUL_REG_T0[r]
        for d in range(10):
            lines.append(f"addi {r}, {r}, {d}")
            expected += ADDI_REG[r][d]
    for i in (0, 1):
        for op, mnemonic in (("+", "add"), ("-", "sub"), ("*", "mul")):
            lines.append(f"{mnemonic} a{i}, a{i}, a{i + 1}")
            expected += OP_CODE[(i, i + 1)][op]
    lines += ["li t0, 10", "li a7, 93", "ecall"]
    expected += LI_T0_10 + LI_A7_93 + elf.ECALL
    try:
        got = assembled_bytes("\n".join(lines) + "\n", objdump)
        programs = {expr_text(e): assembled_bytes(assembly_program(e), objdump) for e in TOOLCHAIN_EXPRS}
    except subprocess.CalledProcessError as e:
        reason = f"{Path(e.cmd[0]).name} failed: {(e.stderr or b'').strip()[:200]!r}"
        say(f"  toolchain check SKIPPED: {reason}")
        return {"ran": False, "reason": reason}
    bad_programs = [{"expr": text, "assembler": code.hex(), "encoder": program(e).hex()}
                    for (text, code), e in zip(programs.items(), TOOLCHAIN_EXPRS)
                    if code != program(e)]
    mismatches = ([] if got == expected else [{"instructions": got.hex(), "expected": expected.hex()}])
    mismatches += bad_programs
    # The shape/ops table must build back to the same shape and instruction order.
    builder_bad = []
    for shape, n_leaves, n_ops in (("L", 1, 0), ("B", 2, 1), ("LN", 3, 2), ("RN", 3, 2),
                                   ("LLN", 4, 3), ("LRN", 4, 3), ("BB", 4, 3), ("RLN", 4, 3)):
        op_strings = [""] if n_ops == 0 else map("".join, itertools.product(OPS, repeat=n_ops))
        for ops in op_strings:
            tree = build_tree(shape, ops, list(range(1, n_leaves + 1)))
            if shape_of(tree) != shape or ops_of(tree) != ops:
                builder_bad.append({"shape": shape, "ops": ops,
                                    "built_shape": shape_of(tree), "built_ops": ops_of(tree)})
    say(f"  {len(lines)} instruction words and {len(programs)} whole programs assembled, "
        f"{len(mismatches)} mismatches; shape/ops builder: {len(builder_bad)} mismatches")
    return {"ran": True, "assembler": tool_version(AS), "objdump": tool_version(objdump),
            "flags": list(AS_FLAGS), "instruction_words": len(lines),
            "programs": [expr_text(e) for e in TOOLCHAIN_EXPRS],
            "mismatches": mismatches[:10], "mismatch_count": len(mismatches),
            "builder_mismatches": builder_bad[:10], "builder_mismatch_count": len(builder_bad)}


# --------------------------------------------------------------------------
# Operand pool. A deterministic pseudo-random 20% of values with 4+ digits is
# reserved for tests; training draws 4+ digit operands from the rest. 1-3 digit
# operands are unrestricted. Membership is a splitmix64 hash, so the pool is
# compact to describe and does not depend on magnitude.
# --------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK64
    return x ^ (x >> 31)


def is_reserved(v: int) -> bool:
    return v >= 1000 and splitmix64(v + SEED) % 5 == 0


def digit_range(d: int) -> range:
    return range(0, 10) if d == 1 else range(10 ** (d - 1), 10 ** d)


def draw_where(r, population: range, count: int, ok) -> list:
    """`count` distinct members of population satisfying ok, in random order."""
    if len(population) <= 4 * count:
        values = [v for v in population if ok(v)]
        if len(values) < count:
            raise ValueError(f"only {len(values)} values satisfy the predicate, need {count}")
        return r.sample(values, count)
    seen, out = set(), []
    while len(out) < count:
        v = population[r.randrange(len(population))]
        if v not in seen and ok(v):
            seen.add(v)
            out.append(v)
    return out


def sample_value(r, d: int, mode: str) -> int:
    """mode: 'train' (4+ unreserved), 'test' (4+ reserved), 'any'."""
    pool = "any" if d < 4 else "unreserved" if mode == "train" else "reserved" if mode == "test" else "any"
    while True:
        v = digit_range(d)[r.randrange(len(digit_range(d)))]
        if pool == "any" or is_reserved(v) == (pool == "reserved"):
            return v


def interval(e) -> tuple:
    """Possible (min, max) of a tree whose leaves are digit counts."""
    if isinstance(e, int):
        return (0, 9) if e == 1 else (10 ** (e - 1), 10 ** e - 1)
    op, left, right = e
    a, b = interval(left), interval(right)
    if op == "+":
        return a[0] + b[0], a[1] + b[1]
    if op == "-":
        return a[0] - b[1], a[1] - b[0]
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(products), max(products)


def interval_feasible(e) -> bool:
    """Necessary condition: every node's interval must meet the int32 range."""
    lo, hi = interval(e)
    if hi < INT_MIN or lo > INT_MAX:
        return False
    return isinstance(e, int) or (interval_feasible(e[1]) and interval_feasible(e[2]))


def build_tree(shape: str, ops: str, v: list):
    if shape == "L":
        return v[0]
    if shape == "B":
        return (ops[0], v[0], v[1])
    if shape == "LN":
        return (ops[1], (ops[0], v[0], v[1]), v[2])
    if shape == "RN":
        return (ops[1], v[0], (ops[0], v[1], v[2]))
    if shape == "LLN":
        return (ops[2], (ops[1], (ops[0], v[0], v[1]), v[2]), v[3])
    if shape == "LRN":
        return (ops[2], (ops[1], v[0], (ops[0], v[1], v[2])), v[3])
    if shape == "BB":
        return (ops[2], (ops[0], v[0], v[1]), (ops[1], v[2], v[3]))
    if shape == "RLN":
        return (ops[2], v[0], (ops[1], (ops[0], v[1], v[2]), v[3]))
    raise ValueError(shape)


def sample_tree(r, shape: str, ops: str, mode: str, dmin: int, dmax: int, rounds: int = 200):
    """Sample operand lengths then values; retry lengths that cannot fit int32.

    A few value draws per length tuple keep a nearly impossible tuple from
    stalling a row; the fallback uses the smallest allowed operands.
    """
    n_leaves = 1 if shape == "L" else 2 if shape == "B" else 3 if shape in ("LN", "RN") else 4
    for _ in range(rounds):
        ds = [r.randint(dmin, dmax) for _ in range(n_leaves)]
        if not interval_feasible(build_tree(shape, ops, ds)):
            continue
        for _ in range(20):
            tree = build_tree(shape, ops, [sample_value(r, d, mode) for d in ds])
            if evaluate(tree) is not None:
                return tree
    for _ in range(200_000):
        tree = build_tree(shape, ops, [sample_value(r, dmin, mode) for _ in range(n_leaves)])
        if evaluate(tree) is not None:
            return tree
    raise RuntimeError(f"cannot sample {shape}:{ops} in mode {mode} with {dmin}..{dmax} digits")


def draw_unique(r, used: set, shape: str, ops: str, mode: str, dmin: int, dmax: int):
    for _ in range(10_000):
        tree = sample_tree(r, shape, ops, mode, dmin, dmax)
        text = expr_text(tree)
        if text not in used:
            used.add(text)
            return tree
    raise RuntimeError(f"could not draw a fresh expression for {shape}:{ops}")


def equal_counts(total: int, keys) -> dict:
    """Equal shares; the remainder goes one each to the first keys in sorted order."""
    keys = sorted(keys)
    share, extra = divmod(total, len(keys))
    return {k: share + (i < extra) for i, k in enumerate(keys)}


def shuffled(values, r) -> list:
    out = list(values)
    r.shuffle(out)
    return out


def nested_keys() -> list:
    return sorted((s, i, o) for s in ("LN", "RN") for i, o in TRAIN_COMBOS[s])


# --------------------------------------------------------------------------
# Split planning. Test material is planned first; training draws from what is
# left (4+ digit operands outside the reserved pool, expressions not used).
# --------------------------------------------------------------------------
def plan_tests(p) -> dict:
    used = set()
    splits = {}

    # test_new_values: trained shapes/combinations in the training mix, all
    # operands of 4+ digits from the reserved pool.
    rows = []
    for d in range(4, 9):
        values = draw_where(rng(p.seed, "test_new_values", "L", d), digit_range(d), 80, is_reserved)
        for v in values:
            used.add(str(v))
            rows.append(v)
    for op in OPS:
        r = rng(p.seed, "test_new_values", "B", op)
        for _ in range(200):
            rows.append(draw_unique(r, used, "B", op, "test", 4, 6))
    for (shape, inner, outer), count in equal_counts(1000, nested_keys()).items():
        r = rng(p.seed, "test_new_values", shape, inner, outer)
        for _ in range(count):
            rows.append(draw_unique(r, used, shape, inner + outer, "test", 4, 6))
    splits["test_new_values"] = shuffled(rows, rng(p.seed, "order", "test_new_values"))

    # test_new_combinations: the 6 held-out combinations, equal shares.
    rows = []
    for combo, count in equal_counts(TEST_ROWS, HELD_OUT_COMBO_NAMES).items():
        shape, ops = combo.split(":")
        r = rng(p.seed, "test_new_combinations", combo)
        for _ in range(count):
            rows.append(draw_unique(r, used, shape, ops, "test", 1, 6))
    splits["test_new_combinations"] = shuffled(rows, rng(p.seed, "order", "test_new_combinations"))

    # test_deeper: four leaves, four shapes, every operation triple per shape.
    rows = []
    triples = sorted("".join(t) for t in itertools.product(OPS, repeat=3))
    for shape in FOUR_LEAF_SHAPES:
        for ops, count in equal_counts(500, triples).items():
            r = rng(p.seed, "test_deeper", shape, ops)
            for _ in range(count):
                rows.append(draw_unique(r, used, shape, ops, "test", 1, 6))
    splits["test_deeper"] = shuffled(rows, rng(p.seed, "order", "test_deeper"))

    # Paired phrasing test: the same expressions, in the same order.
    splits["test_unseen_phrasings"] = list(splits["test_new_values"])

    # Probe: held-out combinations, other expressions than the test.
    rows = []
    for combo, count in equal_counts(PROBE_ROWS, HELD_OUT_COMBO_NAMES).items():
        shape, ops = combo.split(":")
        r = rng(p.seed, "probe_new_combinations", combo)
        for _ in range(count):
            rows.append(draw_unique(r, used, shape, ops, "test", 1, 6))
    splits["probe_new_combinations"] = shuffled(rows, rng(p.seed, "order", "probe_new_combinations"))
    return splits, used


def plan_train(p, used: set) -> tuple:
    rows = []
    # L: equal shares per digit count where capacity allows (1-3 digit strata
    # hold only 10, 90 and 900 values); the rest is spread over 4-8 digits.
    quotas = {1: 10, 2: 90, 3: 900, **{d: 3800 for d in range(4, 9)}}
    for d, count in sorted(quotas.items()):
        ok = (lambda v: True) if d < 4 else (lambda v: not is_reserved(v))
        for v in draw_where(rng(p.seed, "train", "L", d), digit_range(d), count, ok):
            used.add(str(v))
            rows.append(v)
    for op in OPS:
        r = rng(p.seed, "train", "B", op)
        for _ in range(10_000):
            rows.append(draw_unique(r, used, "B", op, "train", 1, 6))
    for (shape, inner, outer), count in equal_counts(N_NESTED, nested_keys()).items():
        r = rng(p.seed, "train", shape, inner, outer)
        for _ in range(count):
            rows.append(draw_unique(r, used, shape, inner + outer, "train", 1, 6))

    # The last 500 rows are the validation set: they must hold every trained shape.
    for attempt in range(1000):
        order = shuffled(rows, rng(p.seed, "order", TRAIN_FILE, attempt))
        tail = order[-VALIDATION_TAIL:]
        if {shape_of(t) for t in tail} == {"L", "B", "LN", "RN"}:
            break
    else:
        raise RuntimeError("could not shuffle the validation tail to hold every trained shape")
    validation = {"file": TRAIN_FILE, "rows": VALIDATION_TAIL, "reshuffles": attempt,
                  "shape_histogram": count_by(shape_of(t) for t in tail)}
    return order, validation


# --------------------------------------------------------------------------
# Prompts and rows
# --------------------------------------------------------------------------
def prompt_for(tree, phrasing: int, style) -> str:
    if isinstance(tree, int):
        return L_PHRASINGS[phrasing].format(n=tree)
    return ALL_PHRASINGS[phrasing].format(e=expr_text(tree, words=bool(style)))


def make_row(split: str, index: int, tree, phrasing: int, style) -> dict:
    shape, ops = shape_of(tree), ops_of(tree)
    value = evaluate(tree)
    code = program(tree)
    leaves = operands(tree)
    return {
        "id": f"{split}-{index:0{ID_WIDTH}d}",
        "task": TASK,
        "prompt": prompt_for(tree, phrasing, style),
        "value": value,
        "target_hex": elf.to_hex(elf.build(code)),
        "code_hex": code.hex(),
        "digits": max(digits_of(v) for v in leaves),
        "phrasing": phrasing,
        "shape": shape,
        "ops": ops,
        "combo": f"{shape}:{ops}",
        "operands": leaves,
        "expr": expr_text(tree),
        "held_out_combo": shape in HELD_OUT and len(ops) == 2
                          and (ops[0], ops[1]) in HELD_OUT[shape],
    }


def assign_rows(p, splits: dict) -> dict:
    """Phrasing/style per row. test_unseen_phrasings copies the operator style of
    its test_new_values twin, so only the frame changes in the paired test."""
    rows_by_split, styles_by_split = {}, {}
    for name, trees in splits.items():
        rows, styles = [], []
        for index, tree in enumerate(trees):
            if isinstance(tree, int):
                choices = L_HELD_OUT if name == "test_unseen_phrasings" else L_SEEN
                phrasing = rng(p.seed, "phrasing", name, str(tree)).choice(choices)
                style = None
            else:
                choices = EXPR_HELD_OUT if name == "test_unseen_phrasings" else EXPR_SEEN
                phrasing = rng(p.seed, "frame", name, expr_text(tree)).choice(choices)
                style = rng(p.seed, "style", name, expr_text(tree)).choice((False, True))
            rows.append(make_row(name, index, tree, phrasing, style))
            styles.append(style)
        expr_rows = [i for i, t in enumerate(trees) if not isinstance(t, int)]
        if expr_rows and len({styles[i] for i in expr_rows}) == 1:
            i = expr_rows[0]
            styles[i] = not styles[i]
            rows[i] = make_row(name, i, trees[i], rows[i]["phrasing"], styles[i])
        rows_by_split[name], styles_by_split[name] = rows, styles

    for i, tree in enumerate(splits["test_unseen_phrasings"]):
        style = styles_by_split["test_new_values"][i] if not isinstance(tree, int) else None
        if style != styles_by_split["test_unseen_phrasings"][i]:
            rows_by_split["test_unseen_phrasings"][i] = make_row(
                "test_unseen_phrasings", i, tree,
                rows_by_split["test_unseen_phrasings"][i]["phrasing"], style)
            styles_by_split["test_unseen_phrasings"][i] = style
    return rows_by_split


def _execute(item):
    key, value, code_hex = item
    r = elf.run(elf.build(bytes.fromhex(code_hex)))
    return key, value, r.exit_value, r.timed_out


def execute_all(p, rows_by_split: dict) -> dict:
    """Run every distinct program under QEMU; it must exit with the row's value."""
    distinct = {}
    for rows in rows_by_split.values():
        for row in rows:
            distinct.setdefault(row["code_hex"], row["value"])
    items = [(code, value, code) for code, value in sorted(distinct.items())]
    with multiprocessing.Pool(p.workers) as pool:
        results = list(progress(pool.imap(_execute, items, chunksize=32), len(items), "qemu"))
    bad = [{"code": code, "value": value, "exit_value": got, "timed_out": timed_out}
           for code, value, got, timed_out in results if got != value]
    return {"distinct_programs": len(items), "rows": sum(len(r) for r in rows_by_split.values()),
            "passed": len(items) - len(bad), "failed": len(bad), "first_failures": bad[:20]}


def file_stats(rows: list) -> dict:
    return {
        "rows": len(rows),
        "by_shape": count_by(r["shape"] for r in rows),
        "by_combo": count_by(r["combo"] for r in rows),
        "by_digits": count_by(r["digits"] for r in rows),
        "by_op": {op: sum(op in r["ops"] for r in rows) for op in OPS},
        "by_phrasing": count_by(r["phrasing"] for r in rows),
        "by_target_hex_length": count_by(len(r["target_hex"]) for r in rows),
        "value_min": min(r["value"] for r in rows),
        "value_max": max(r["value"] for r in rows),
        "negative_values": sum(r["value"] < 0 for r in rows),
        "longest_target_hex": max(len(r["target_hex"]) for r in rows),
    }


def digit_histograms_by_operation(rows: list) -> dict:
    return {op: count_by(r["digits"] for r in rows if op in r["ops"]) for op in OPS}


def summary_table(stats: dict) -> str:
    shapes = ["L", "B", "LN", "RN", "LLN", "LRN", "BB", "RLN"]
    head = ["file", "rows"] + shapes + ["longest"]
    body = [[name, s["rows"]] + [s["by_shape"].get(shape, 0) for shape in shapes]
            + [s["longest_target_hex"]] for name, s in stats.items()]
    table = [head] + [[c if isinstance(c, str) else f"{c:,}" for c in row] for row in body]
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    fmt = lambda row: "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                                for i, (c, w) in enumerate(zip(row, widths)))
    return "\n".join([fmt(table[0]), "  ".join("-" * w for w in widths)] + [fmt(r) for r in table[1:]])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        say(f"  done in {timings[name]:.1f}s")
        return result

    say(f"expressions minimal-ELF dataset -> {p.out}")
    say(f"seed {p.seed}, workers {p.workers}, train {TRAIN_ROWS:,}, "
        f"tests {TEST_ROWS:,} each, probe {PROBE_ROWS}")
    if not elf.qemu_available():
        say(f"ERROR: {elf.QEMU} not on PATH; rows cannot be verified")
        return 1
    bad_frames = [i for i, t in enumerate(EXPR_FRAMES) if t.count("{e}") != 1 or any(c.isdigit() for c in t)]
    if bad_frames or len(set(ALL_PHRASINGS)) != len(ALL_PHRASINGS) \
            or set(EXPR_SEEN) & set(EXPR_HELD_OUT) or len(EXPR_FRAMES) != 16:
        say(f"ERROR: expression frame table is invalid (indices {bad_frames})")
        return 1

    say("\n[1/5] toolchain check: assembler vs instruction table and whole programs")
    toolchain = timed("check_toolchain_s", check_toolchain)
    if toolchain.get("mismatch_count") or toolchain.get("builder_mismatch_count"):
        say(f"ERROR: assembler disagrees with the encoder: {toolchain['mismatches']}")
        say(f"ERROR: shape/ops builder disagrees: {toolchain.get('builder_mismatches')}")
        say("nothing written")
        return 1

    say("\n[2/5] planning test expressions first, then training")
    splits, used = timed("plan_tests_s", lambda: plan_tests(p))
    train_rows, validation = timed("plan_train_s", lambda: plan_train(p, used))
    splits = {TRAIN_FILE: train_rows, **splits}
    say(f"  planned rows: " + ", ".join(f"{k} {len(v):,}" for k, v in splits.items()))
    say(f"  validation tail: {validation['shape_histogram']} "
        f"(reshuffles {validation['reshuffles']})")

    say("\n[3/5] assigning phrasings and building rows")
    rows_by_split = timed("rows_s", lambda: assign_rows(p, splits))

    say(f"\n[4/5] executing every distinct program under QEMU")
    execution = timed("execute_s", lambda: execute_all(p, rows_by_split))
    say(f"  {execution['distinct_programs']:,} distinct programs for {execution['rows']:,} rows: "
        f"{execution['passed']:,} passed, {execution['failed']} failed")
    if execution["failed"]:
        say(f"ERROR: programs did not exit with their value: {execution['first_failures']}")
        say("nothing written")
        return 1

    say("\n[5/5] writing files")
    p.out.mkdir(parents=True, exist_ok=True)
    stats, hashes, op_histograms = {}, {}, {}
    t_write = time.perf_counter()
    for name, rows in progress(rows_by_split.items(), len(rows_by_split), "write"):
        hashes[f"{name}.jsonl"] = write_jsonl(p.out / f"{name}.jsonl", rows)
        stats[f"{name}.jsonl"] = file_stats(rows)
        op_histograms[f"{name}.jsonl"] = digit_histograms_by_operation(rows)
    timings["write_s"] = round(time.perf_counter() - t_write, 3)
    timings["total_s"] = round(time.perf_counter() - t_start, 3)

    reserved_counts = {str(d): sum(is_reserved(v) for v in digit_range(d)) for d in (4, 5, 6)}
    target_lengths = {name: sorted(int(k) for k in s["by_target_hex_length"]) for name, s in stats.items()}
    manifest = {
        "task": TASK,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(p).items())},
        "seed": p.seed,
        "phrasings": ALL_PHRASINGS,
        "L_phrasings": list(L_PHRASINGS),
        "expr_frames": EXPR_FRAMES,
        "seen_phrasings": {"L": list(L_SEEN), "expr": list(EXPR_SEEN)},
        "held_out_phrasings": {"L": list(L_HELD_OUT), "expr": list(EXPR_HELD_OUT)},
        "train_splits": [TRAIN_FILE],
        "test_splits": list(TEST_SPLITS),
        "probe_splits": list(PROBE_SPLITS),
        "files": stats,
        "shape_histograms": {name: s["by_shape"] for name, s in stats.items()},
        "combo_histograms": {name: s["by_combo"] for name, s in stats.items()},
        "digit_histograms": {name: s["by_digits"] for name, s in stats.items()},
        "digit_histograms_by_operation": op_histograms,
        "phrasing_sets": {name: sorted(int(k) for k in s["by_phrasing"]) for name, s in stats.items()},
        "held_out_combinations": list(HELD_OUT_COMBO_NAMES),
        "trained_combinations": [f"{s}:{i}{o}" for s, i, o in nested_keys()],
        "paired_test_splits": [["test_new_values", "test_unseen_phrasings"]],
        "pairing": {"splits": ["test_new_values", "test_unseen_phrasings"], "rows": TEST_ROWS,
                    "rule": "same index: same expr, operands, value, target and operator style; "
                            "only id, prompt and phrasing differ"},
        "reserved_operands": {"rule": "v >= 1000 and splitmix64(v + 20261209) % 5 == 0",
                              "seed": 20261209, "share": "about one fifth of each 4+ digit stratum",
                              "exact_counts_4_to_6_digits": reserved_counts},
        "instruction_table": INSTRUCTION_TABLE,
        "validation": validation,
        "sha256": hashes,
        "rows_planned": {f"{name}.jsonl": len(rows) for name, rows in rows_by_split.items()},
        "checks": {"execution": execution, "toolchain": toolchain},
        "target_hex_lengths": target_lengths,
        "git": {"commit": git("rev-parse", "HEAD"),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain")),
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "elf_module_sha256": hashlib.sha256(Path(elf.__file__).read_bytes()).hexdigest()},
        "timings": timings,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (p.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    say("\nSummary (rows per shape; longest target in hex digits)")
    say(summary_table(stats))
    train_lengths = set(target_lengths[f"{TRAIN_FILE}.jsonl"])
    say("\ntarget lengths in training: " + " ".join(map(str, sorted(train_lengths))))
    for name in TEST_SPLITS + PROBE_SPLITS:
        unseen = sorted(set(target_lengths[f"{name}.jsonl"]) - train_lengths)
        say(f"  {name}: longest {stats[f'{name}.jsonl']['longest_target_hex']}, "
            f"sizes not in training: {unseen or 'none'}")
    say("toolchain: " + (f"{toolchain['instruction_words']} instruction words, "
                         f"{len(toolchain['programs'])} programs, "
                         f"{toolchain['mismatch_count']} mismatches ({toolchain['assembler']})"
                         if toolchain["ran"] else f"SKIPPED ({toolchain['reason']})"))
    say(f"execution: {execution['distinct_programs']:,} distinct programs, "
        f"{execution['passed']:,} passed, {execution['failed']} failed")
    say("timings: " + ", ".join(f"{k[:-2]} {v:.1f}s" for k, v in timings.items()))
    say(f"wall-clock {timings['total_s']:.1f}s, manifest {p.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())