#!/usr/bin/env python3
"""Independent checker for dataset/processed/ctrl_pilot (checker.brief.md).

Deliberately does NOT import generate_ctrl_dataset, ctrl or prose.  It has its
own compiler for the interface trees, its own evaluator and emulator, its own
formal-prompt parser, and uses elf.py for the container and QEMU.  Checks:

1. compiler reproduces target_hex; evaluator and QEMU give value;
2. cap 704, loop bounds 100 iterations / 5,000 steps, signed 32-bit;
3. pairs, triples and natural twins;
4. test/train target overlap and reserved trip counts;
5. formal prompts parse back to the row tree (ambiguity is a failure);
6. one-instruction mutation test on 300 protected test rows.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402

CAP = 704
INT_MIN, INT_MAX = -(2 ** 31), 2 ** 31 - 1
MAX_ITERATIONS = 100
MAX_STEPS = 5_000
RESERVED_TRIPS = (3, 6, 11)
MASK64 = (1 << 64) - 1

REG = {"zero": 0, "ra": 1, "t0": 5, "t1": 6, "t2": 7, "s0": 8,
       "a0": 10, "a1": 11, "a2": 12, "a7": 17, "t3": 28, "t4": 29}
A = ("a0", "a1", "a2")
HOME = {"x": "t1", "y": "t2", "u": "t3", "v": "t4"}
OPN = {"+": "add", "-": "sub", "*": "mul"}
F3 = {"beq": 0, "bne": 1, "blt": 4, "bge": 5}
NEG = {"<": ("bge", False), ">=": ("blt", False), ">": ("bge", True),
       "<=": ("blt", True), "==": ("bne", False), "!=": ("beq", False)}
NEG_CMP = {"<": ">=", ">=": "<", ">": "<=", "<=": ">", "==": "!=", "!=": "=="}
CMPS = ("<", ">", "<=", ">=", "==", "!=")

# Frame tables copied from the generators (read, not imported).
DEF_FRAMES = [
    "Define {h} as {b}.", "Let {h} be {b}.", "{h} = {b}.",
    "Suppose {h} = {b}.", "The function {h} is {b}.", "Take {h} to be {b}.",
    "Given {h} = {b}.", "{h} := {b}.", "Consider {h} = {b}.",
    "When I write {h}, I mean {b}.", "Say {h} is {b}.", "{h} stands for {b}.",
]
USE_FRAMES = [
    "What is {e}?", "Compute {e}", "Evaluate {e}",
    "A program that returns {e}", "Write a program that returns {e}",
    "Write a program that computes {e}", "Calculate {e}",
    "What does {e} equal?", "Give me a program that returns {e}",
    "The result of {e}", "A program computing {e}", "Please compute {e}",
    "What's the value of {e}?", "Can you evaluate {e}?", "{e} = ?",
    "Build a program that outputs {e}",
]
L_FRAMES = [
    "Write a program that returns {n}", "Write a program that exits with {n}",
    "Write a program that exits with code {n}",
    "Write a program whose exit code is {n}",
    "Write a program that exits with status {n}",
    "Create a program that returns {n}",
    "Create a program whose exit status is {n}",
    "Make a program that exits with code {n}",
    "Generate a program that returns {n}",
    "Give me a program that exits with status {n}",
    "I need a program that returns {n}", "Return {n} from a program",
    "Exit with code {n}", "A program that returns {n}",
    "Program returning {n} as its exit code",
    "Write an executable that returns {n}",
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
COND_FRAMES_SEEN = (
    "{A} if {C}, otherwise {B}",
    "if {C} then {A} else {B}",
    "{A} when {C} and {B} otherwise",
    "{C} ? {A} : {B}",
    "{A} if {C} else {B}",
    "when {C}, {A}; otherwise {B}",
)
COND_FRAMES_HELD = (
    "{A} provided that {C}, and {B} if not",
    "in case {C}, {A}; else {B}",
    "{B} unless {C}, in which case {A}",
)
LOOP_FRAMES_SEEN = (
    "the sum of {E} for i from {A} {to} {B}",
    "add up {E} for every i from {A} {to} {B}",
)
LOOP_FRAMES_HELD = ("the total of {E} as i goes from {A} {to} {B}",)
CMP_WORDS = {"<": "is less than", ">": "is greater than", "==": "equals",
             "!=": "is not equal to", "<=": "is at most", ">=": "is at least"}
CMP_WORDS_HELD = {"<": "is below", ">": "is above", "==": "is the same as",
                  "!=": "differs from", "<=": "is no more than",
                  ">=": "is no less than"}
OP_WORDS = {"plus": "+", "minus": "-", "times": "*"}


class CompileError(ValueError):
    pass


class StepLimit(CompileError):
    pass


class IterationLimit(CompileError):
    pass


class Int32Overflow(CompileError):
    pass


class Builder:
    def __init__(self):
        self.items = []
        self.n = 0

    def fresh(self, stem):
        self.n += 1
        return f"{stem}{self.n}"

    def put(self, block, *ins):
        self.items.append((block, ins))

    def mark(self, name):
        self.items.append(("label", name))


def _reg(r):
    return REG[r] if isinstance(r, str) else r


def enc_i(rd, rs1, imm):
    if not -2048 <= imm <= 2047:
        raise CompileError(f"addi immediate out of range: {imm}")
    return ((imm & 0xFFF) << 20) | (_reg(rs1) << 15) | (_reg(rd) << 7) | 0x13


def enc_r(name, rd, rs1, rs2):
    f7 = {"add": 0, "sub": 0x20, "mul": 1}[name]
    return (f7 << 25) | (_reg(rs2) << 20) | (_reg(rs1) << 15) | (_reg(rd) << 7) | 0x33


def enc_b(name, rs1, rs2, imm):
    if name not in F3 or imm % 2 or not -4096 <= imm <= 4094:
        raise CompileError(f"bad branch {name} {imm}")
    u = imm & 0x1FFF
    return (((u >> 12) & 1) << 31 | ((u >> 5) & 0x3F) << 25
            | (_reg(rs2) << 20) | (_reg(rs1) << 15) | F3[name] << 12
            | ((u >> 1) & 0xF) << 8 | ((u >> 11) & 1) << 7 | 0x63)


def enc_j(rd, imm):
    if imm % 2 or not -(1 << 20) <= imm <= (1 << 20) - 2:
        raise CompileError(f"bad jump {imm}")
    u = imm & 0x1FFFFF
    return (((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21
            | ((u >> 11) & 1) << 20 | ((u >> 12) & 0xFF) << 12
            | (_reg(rd) << 7) | 0x6F)


def _literal(o, v, i):
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= INT_MAX:
        raise CompileError(f"literal outside compiler range: {v!r}")
    o.put(f"L{i}", "addi", A[i], "zero", 0)
    if v == 0:
        return
    for d in str(v):
        o.put(None, "mul", A[i], A[i], "t0")
        o.put(None, "addi", A[i], A[i], int(d))


def _norm_cmp(c):
    if c == "=":
        c = "=="
    if c not in NEG:
        raise CompileError(f"comparison {c!r}")
    return c


def _cond(o, cmp_, left, right, i, target, mut):
    if i > 1:
        raise CompileError("condition needs index 0 or 1")
    _expr(o, left, i, mut=mut)
    _expr(o, right, i + 1, mut=mut)
    cmp_ = _norm_cmp(mut.get("cmp", cmp_) if mut else cmp_)
    name, swapped = NEG[cmp_]
    a, b = (A[i + 1], A[i]) if swapped else (A[i], A[i + 1])
    o.put(f"{name.upper()}{'s' if swapped else ''}{i}", name, a, b, target)


def _if_expr(o, e, i, mut):
    _, cmp_, left, right, then, other = e
    l_else, l_end = o.fresh("else"), o.fresh("end")
    _cond(o, cmp_, left, right, i, l_else, mut)
    _expr(o, then, i, mut=mut)
    if not (mut and mut.get("omit_jf")):
        o.put("JF", "jal", "zero", l_end)
    o.mark(l_else)
    _expr(o, other, i, mut=mut)
    o.mark(l_end)


def _call(o, e, i, saved, allow_calls, mut):
    if not allow_calls:
        raise CompileError("calls only in main")
    _, name, args = e
    if i > 1 or (i == 1 and saved):
        raise CompileError("call needs a saved register")
    if i == 1:
        o.put("SAVE", "addi", "s0", "a0", 0)
    for k, arg in enumerate(args):
        _expr(o, arg, k, saved or i == 1, allow_calls, mut)
    o.put("CALL", "jal", "ra", name)
    if i == 1:
        o.put("MVA1", "addi", "a1", "a0", 0)
        o.put("REST", "addi", "a0", "s0", 0)


def _expr(o, e, i, saved=False, allow_calls=True, mut=None):
    if i > 2:
        raise CompileError("expression needs a3")
    if isinstance(e, int) and not isinstance(e, bool):
        _literal(o, e, i)
        return
    if isinstance(e, str):
        if e not in HOME:
            raise CompileError(f"variable {e!r}")
        o.put(f"R{e}{i}", "addi", A[i], HOME[e], 0)
        return
    if not isinstance(e, (tuple, list)) or not e:
        raise CompileError(f"expression {e!r}")
    tag = e[0]
    if tag == "cond" or (tag == "if" and len(e) == 6):
        _if_expr(o, e, i, mut)
        return
    if tag == "call":
        _call(o, e, i, saved, allow_calls, mut)
        return
    if len(e) != 3 or tag not in OPN:
        raise CompileError(f"expression {e!r}")
    if i > 1:
        raise CompileError("operation needs index 0 or 1")
    _expr(o, e[1], i, saved, allow_calls, mut)
    _expr(o, e[2], i + 1, saved, allow_calls, mut)
    o.put(f"OP{i}", OPN[tag], A[i], A[i], A[i + 1])


def _stmt(o, s, mut):
    if not isinstance(s, (tuple, list)) or not s:
        raise CompileError(f"statement {s!r}")
    if s[0] == "set":
        if len(s) != 3 or s[1] not in HOME:
            raise CompileError(f"assignment {s!r}")
        _expr(o, s[2], 0, allow_calls=False, mut=mut)
        o.put(f"W{s[1]}", "addi", HOME[s[1]], "a0", 0)
        return
    if s[0] in ("if", "ifs"):
        if s[0] == "if" and len(s) == 6:
            _, cmp_, left, right, then_s, else_s = s
        elif len(s) == 4:
            _, (cmp_, left, right), then_s, else_s = s
        else:
            raise CompileError(f"if statement {s!r}")
        l_else, l_end = o.fresh("else"), o.fresh("end")
        _cond(o, cmp_, left, right, 0, l_else, mut)
        for t in then_s:
            _stmt(o, t, mut)
        if not (mut and mut.get("omit_jf")):
            o.put("JF", "jal", "zero", l_end)
        o.mark(l_else)
        for t in else_s:
            _stmt(o, t, mut)
        o.mark(l_end)
        return
    raise CompileError(f"statement {s!r}")


def _is_loop(body):
    return (isinstance(body, (tuple, list)) and len(body) == 5
            and body[0] == "loop")


def _loop(o, body, mut):
    _, inits, cond, stmts, result = body
    if len(cond) != 3:
        raise CompileError(f"loop condition {cond!r}")
    for init in inits:
        if (isinstance(init, (tuple, list)) and len(init) == 2
                and isinstance(init[0], str) and init[0] != "set"):
            init = ("set", init[0], init[1])
        _stmt(o, init, mut)
    top, end = o.fresh("top"), o.fresh("end")
    o.mark(top)
    _cond(o, cond[0], cond[1], cond[2], 0, end, mut)
    for s in stmts:
        _stmt(o, s, mut)
    o.put("JB", "jal", "zero", top)
    o.mark(end)
    _expr(o, result, 0, allow_calls=False, mut=mut)


def _function(o, fn, mut):
    if fn["name"] in ("main", "_start"):
        raise CompileError("reserved function name")
    params = tuple(fn["params"])
    if params not in (("x",), ("x", "y")):
        raise CompileError(f"params {params!r}")
    o.mark(fn["name"])
    o.put("Wx", "addi", "t1", "a0", 0)
    if len(params) == 2:
        o.put("PY", "addi", "t2", "a1", 0)
    if _is_loop(fn["body"]):
        _loop(o, fn["body"], mut)
    else:
        _expr(o, fn["body"], 0, allow_calls=False, mut=mut)
    o.put("RET", "ret")


def _check_main(e):
    if isinstance(e, int) and not isinstance(e, bool):
        return
    if isinstance(e, str):
        raise CompileError("main reads a variable")
    if not isinstance(e, (tuple, list)) or not e:
        raise CompileError(f"main {e!r}")
    if e[0] == "call":
        for a in e[2]:
            _check_main(a)
        return
    if e[0] == "cond" or (e[0] == "if" and len(e) == 6):
        for part in e[2:]:
            _check_main(part)
        return
    if len(e) == 3 and e[0] in OPN:
        _check_main(e[1])
        _check_main(e[2])
        return
    raise CompileError(f"main {e!r}")


def _resolve(items, branch_shift=0):
    labels, at = {}, 0
    for block, ins in items:
        if block == "label":
            if ins in labels:
                raise CompileError(f"duplicate label {ins}")
            labels[ins] = at
        else:
            at += 4
    words, branches, jumps, at = [], [], [], 0
    for block, ins in items:
        if block == "label":
            continue
        kind = ins[0]
        if kind == "addi":
            w = enc_i(ins[1], ins[2], ins[3])
        elif kind in ("add", "sub", "mul"):
            w = enc_r(kind, ins[1], ins[2], ins[3])
        elif kind in F3:
            off = labels[ins[3]] - at + branch_shift
            w = enc_b(kind, ins[1], ins[2], off)
            branches.append({"index": at // 4, "offset": off, "cmp": ins[4] if len(ins) > 4 else None})
        elif kind == "jal":
            off = labels[ins[2]] - at
            w = enc_j(ins[1], off)
            jumps.append({"block": block, "index": at // 4, "offset": off})
        elif kind == "ret":
            w = (REG["ra"] << 15) | 0x67
        elif kind == "ecall":
            w = 0x73
        else:
            raise CompileError(f"instruction {ins!r}")
        words.append(w)
        at += 4
    return {"code": b"".join(w.to_bytes(4, "little") for w in words),
            "labels": labels, "branches": branches, "jumps": jumps}


def compile_full(functions, main, mut=None):
    """Interface compiler: ENTRY, functions, main, exit."""
    _check_main(main)
    o = Builder()
    o.put("ENTRY", "jal", "zero", "main")
    for fn in functions:
        _function(o, fn, mut)
    o.mark("main")
    o.put("T0", "addi", "t0", "zero", 10)
    _expr(o, main, 0, allow_calls=True, mut=mut)
    o.put("A7", "addi", "a7", "zero", 93)
    o.put("ECALL", "ecall")
    return _resolve(o.items, mut.get("branch_shift", 0) if mut else 0)


# Run-2 main-only rows: G.program, no ENTRY jump.
LI_T0_10 = bytes.fromhex("9302a000")
LI_A7_93 = bytes.fromhex("9308d005")
LI_REG = {"a0": bytes.fromhex("13050000"), "a1": bytes.fromhex("93050000"),
          "a2": bytes.fromhex("13060000")}
MUL_T0 = {"a0": bytes.fromhex("33055502"), "a1": bytes.fromhex("b3855502"),
          "a2": bytes.fromhex("33065602")}
ADDI_D = {r: {d: bytes.fromhex(p.format(d=f"{d:x}")) for d in range(10)}
          for r, p in (("a0", "1305{d}500"), ("a1", "9385{d}500"),
                       ("a2", "1306{d}600"))}
OP_CODE = {(0, 1): {"+": "3305b500", "-": "3305b540", "*": "3305b502"},
           (1, 2): {"+": "b385c500", "-": "b385c540", "*": "b385c502"}}


def _old_expr(e, i):
    if i > 2:
        raise CompileError("old expression needs a3")
    if isinstance(e, int) and not isinstance(e, bool):
        if e < 0:
            raise CompileError("negative old literal")
        out = [LI_REG[A[i]]]
        for d in str(e):
            out += [MUL_T0[A[i]], ADDI_D[A[i]][int(d)]]
        return b"".join(out)
    if not isinstance(e, (tuple, list)) or len(e) != 3 or e[0] not in OPN:
        raise CompileError(f"old expression {e!r}")
    if i > 1:
        raise CompileError("old operation needs index 0 or 1")
    return b"".join((_old_expr(e[1], i), _old_expr(e[2], i + 1),
                     bytes.fromhex(OP_CODE[(i, i + 1)][e[0]])))


def compile_old(main):
    return b"".join((LI_T0_10, _old_expr(main, 0), LI_A7_93, elf.ECALL))


def compile_row(row, mut=None):
    """Compile a row's tree with the compiler selected by its task."""
    tree = row["tree"]
    if tree.get("functions"):
        return compile_full(tree["functions"], tree["main"], mut)
    if row.get("task") in ("ctrl", "func"):
        return compile_full([], tree["main"], mut)
    return {"code": compile_old(tree["main"]), "labels": {}, "branches": [],
            "jumps": []}


# ---- formal prompt parser --------------------------------------------------
def _template_parts(frame):
    parts, at = [], 0
    for m in re.finditer(r"\{([A-Za-z]+)\}", frame):
        if m.start() > at:
            parts.append(frame[at:m.start()])
        parts.append("{" + m.group(1) + "}")
        at = m.end()
    if at < len(frame):
        parts.append(frame[at:])
    return parts


def _match_template(text, frame):
    """All slot assignments that make frame exactly text."""
    parts = _template_parts(frame)
    out = []

    def rec(k, pos, slots):
        if k == len(parts):
            if pos == len(text):
                out.append(dict(slots))
            return
        part = parts[k]
        if part.startswith("{"):
            name = part[1:-1]
            for end in range(pos, len(text) + 1):
                slots.append((name, text[pos:end]))
                rec(k + 1, end, slots)
                slots.pop()
        elif text.startswith(part, pos):
            rec(k + 1, pos + len(part), slots)

    rec(0, 0, [])
    return out


def _unique(items):
    seen, out = set(), []
    for x in items:
        key = json.dumps(x, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|([+\-*(),]))")


def _tokens(text):
    out, pos = [], 0
    while pos < len(text):
        if not text[pos:].strip():
            break
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"cannot tokenise {text[pos:]!r}")
        if m.group(1):
            out.append(("num", int(m.group(1))))
        elif m.group(2):
            out.append(("id", m.group(2)))
        else:
            out.append((m.group(3), m.group(3)))
        pos = m.end()
    out.append(("end", None))
    return out


class _ExprParser:
    """One binary operator per level unless bracketed: 'x * y + 1' is rejected."""

    def __init__(self, text, varmap=None):
        self.toks = _tokens(text)
        self.i = 0
        self.varmap = varmap or {}

    def peek(self):
        return self.toks[self.i]

    def take(self):
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def atom(self):
        kind, val = self.take()
        if kind == "num":
            return val
        if kind == "-":
            k2, v2 = self.take()
            if k2 != "num":
                raise ValueError("minus without a number")
            return -v2
        if kind == "id":
            if val in OP_WORDS:
                raise ValueError(f"operator {val} in operand position")
            if self.peek()[0] == "(":
                self.take()
                args = []
                if self.peek()[0] != ")":
                    while True:
                        args.append(self.expr())
                        if self.peek()[0] != ",":
                            break
                        self.take()
                if self.take()[0] != ")":
                    raise ValueError("unclosed call")
                return ["call", val, args]
            return self.varmap.get(val, val)
        if kind == "(":
            inner = self.expr()
            if self.take()[0] != ")":
                raise ValueError("unclosed parenthesis")
            return inner
        raise ValueError(f"unexpected token {val!r}")

    def expr(self):
        left = self.atom()
        kind, val = self.peek()
        if kind in ("+", "-", "*"):
            self.take()
            return [OP_WORDS.get(val, val), left, self.atom()]
        if kind == "id" and val in OP_WORDS:
            self.take()
            return [OP_WORDS[val], left, self.atom()]
        return left

    def parse(self):
        tree = self.expr()
        if self.peek()[0] != "end":
            raise ValueError(f"trailing tokens at {self.peek()[1]!r}")
        return tree


def parse_expr_text(text, varmap=None):
    try:
        return True, _ExprParser(text, varmap).parse(), ""
    except (ValueError, IndexError) as exc:
        return False, None, str(exc)


def _splits(text, sep):
    at = text.find(sep)
    while at >= 0:
        yield text[:at], text[at + len(sep):]
        at = text.find(sep, at + 1)


def parse_cond(text):
    out = []
    for cmp_ in CMPS:
        for left, right in _splits(text, f" {cmp_}"):
            lok, lt, _ = parse_expr_text(left)
            rok, rt, _ = parse_expr_text(right)
            if lok and rok:
                out.append([cmp_, lt, rt])
    for table in (CMP_WORDS, CMP_WORDS_HELD):
        for cmp_, phrase in table.items():
            for left, right in _splits(text, f" {phrase} "):
                lok, lt, _ = parse_expr_text(left)
                rok, rt, _ = parse_expr_text(right)
                if lok and rok:
                    out.append([cmp_, lt, rt])
    return _unique(out)


def _loop_candidate(slots):
    if slots.get("A") not in ("0", "1") or slots.get("B") != "x":
        return None
    to = slots.get("to")
    if to not in ("to", "below"):
        return None
    eok, body, _ = parse_expr_text(slots["E"], {"i": "v"})
    if not eok:
        return None
    cmp_ = "<=" if to == "to" else "<"
    start = 1 if cmp_ == "<=" else 0
    return ["loop", [["set", "u", 0], ["set", "v", start]],
            [cmp_, "v", "x"],
            [["set", "u", ["+", "u", body]], ["set", "v", ["+", "v", 1]]],
            "u"]


def parse_body(text):
    """All distinct readings of a function body (if, loop or plain expression)."""
    out = []
    for frame in COND_FRAMES_SEEN + COND_FRAMES_HELD:
        for slots in _match_template(text, frame):
            conds = parse_cond(slots["C"])
            aok, then, _ = parse_expr_text(slots["A"])
            bok, other, _ = parse_expr_text(slots["B"])
            if aok and bok:
                for cmp_, left, right in conds:
                    out.append(["cond", cmp_, left, right, then, other])
    for frame in LOOP_FRAMES_SEEN + LOOP_FRAMES_HELD:
        for slots in _match_template(text, frame):
            cand = _loop_candidate(slots)
            if cand is not None:
                out.append(cand)
    eok, expr, _ = parse_expr_text(text)
    if eok:
        out.append(expr)
    return _unique(out)


def _match_use(text, pos):
    out = []
    for frame in USE_FRAMES:
        for slots in _match_template(text[pos:], frame):
            out.append(slots["e"])
    return out


def _match_lframes(text):
    out = []
    for frame in L_FRAMES:
        for slots in _match_template(text, frame):
            if re.fullmatch(r"\d+", slots["n"]):
                out.append(int(slots["n"]))
    return out


_HEAD = re.compile(r"([A-Za-z_]\w*)\((x|y)(?:, (x|y))?\)")


def _def_at(text, pos):
    """Yield (name, params, body_text, end) for each definition frame at pos."""
    for frame in DEF_FRAMES:
        parts = _template_parts(frame)
        if parts and parts[0].startswith("{"):
            pre, idx = "", 0
        else:
            pre, idx = parts[0], 1
        if len(parts) < idx + 3 or parts[idx] != "{h}" \
                or parts[idx + 2] != "{b}":
            continue
        mid = parts[idx + 1]
        suf = parts[idx + 3] if idx + 3 < len(parts) else ""
        if not text.startswith(pre, pos):
            continue
        m = _HEAD.match(text, pos + len(pre))
        if not m:
            continue
        name = m.group(1)
        params = [m.group(2)] + ([m.group(3)] if m.group(3) else [])
        bstart = m.end()
        if not text.startswith(mid, bstart):
            continue
        bstart += len(mid)
        at = text.find(suf, bstart)
        if at >= 0:
            yield name, params, text[bstart:at], at + len(suf)


def _defs_then_use(text):
    """All (definitions, main tree) readings of a prompt with definitions."""
    out = []

    def rec(pos, defs):
        if pos >= len(text):
            return
        for inner in _match_use(text, pos):
            ok, main, _ = parse_expr_text(inner)
            if ok:
                out.append((defs, main))
        for name, params, body_text, end in _def_at(text, pos):
            if end < len(text) and text[end] == " ":
                rec(end + 1, defs + [(name, params, body_text)])

    rec(0, [])
    return out


def parse_prompt(row):
    """-> (status, tree) where status is ok, fail or ambiguous."""
    text = row["prompt"]
    candidates, ambiguous = [], False
    for n in _match_lframes(text):
        candidates.append({"functions": [], "main": n})
    for inner in _match_use(text, 0):
        ok, main, _ = parse_expr_text(inner)
        if ok:
            candidates.append({"functions": [], "main": main})
    for defs, main in _defs_then_use(text):
        if not defs:
            continue
        functions, good = [], True
        for name, params, body_text in defs:
            bodies = parse_body(body_text)
            if len(bodies) != 1:
                ambiguous = ambiguous or len(bodies) > 1
                good = False
                break
            functions.append({"name": name, "params": params,
                              "body": bodies[0]})
        if good:
            candidates.append({"functions": functions, "main": main})
    distinct = _unique(candidates)
    if len(distinct) == 1:
        return "ok", distinct[0]
    if not distinct:
        return ("ambiguous" if ambiguous else "fail"), None
    return "ambiguous", None


# ---- per-row checks --------------------------------------------------------
def _old_row(row):
    return not row["tree"].get("functions") and row.get("task") not in ("ctrl", "func")


def check_row(row):
    """Compile, evaluate and (for formal rows) parse one row."""
    errors = []
    flags = {"compile": True, "value": True, "steps": True, "cap": True,
             "limits": True}
    parse_status = "natural" if row.get("wording") == "natural" else "skipped"
    trips = steps = None
    try:
        built = compile_row(row)
        code = built["code"]
        target = elf.to_hex(elf.build(code))
        if target != row["target_hex"]:
            flags["compile"] = False
            errors.append(f"target_hex differs (built {len(target)} digits)")
        if row.get("code_hex") and code.hex() != row["code_hex"]:
            flags["compile"] = False
            errors.append("code_hex differs")
        if len(row["target_hex"]) > CAP:
            flags["cap"] = False
            errors.append(f"target has {len(row['target_hex'])} digits > {CAP}")
        tree = row["tree"]
        old = _old_row(row)
        value, steps, stats = evaluate(tree["functions"], tree["main"], old=old)
        trips = stats["trips"]
        if value != row["value"]:
            flags["value"] = False
            errors.append(f"value {value} != row {row['value']}")
        if steps != row.get("steps"):
            flags["steps"] = False
            errors.append(f"steps {steps} != row {row.get('steps')}")
        if trips > MAX_ITERATIONS:
            flags["limits"] = False
            errors.append(f"{trips} iterations")
        if row.get("trips") is not None and trips != row["trips"]:
            flags["limits"] = False
            errors.append(f"trips {trips} != row {row['trips']}")
        if row.get("wording") == "formal":
            parse_status, parsed = parse_prompt(row)
            if parse_status != "ok":
                errors.append(f"prompt {parse_status}")
            elif parsed != row["tree"]:
                errors.append("prompt parses to a different tree")
    except (StepLimit, IterationLimit, Int32Overflow) as exc:
        flags["limits"] = False
        errors.append(f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - a row failure is data
        flags["compile"] = False
        errors.append(f"{type(exc).__name__}: {exc}")
    return {"id": row["id"], "errors": errors, "parse": parse_status,
            "trips": trips, "steps": steps, "flags": flags}


def _qemu_one(item):
    code_hex, value = item
    run = elf.run(elf.build(bytes.fromhex(code_hex)))
    return code_hex, value, run


def _main_call_args(main):
    if (isinstance(main, (tuple, list)) and len(main) == 3
            and main[0] == "call"):
        return list(main[2])
    return None


def _cond_body(row):
    body = row["tree"]["functions"][0]["body"]
    return body if body and body[0] == "cond" else None


def _operand_diff(row):
    """left-right of the row's condition, from its tree and main call."""
    fn = row["tree"]["functions"][0]
    body = _cond_body(row)
    args = _main_call_args(row["tree"]["main"])
    if body is None or args is None:
        return None
    env = dict(zip(fn["params"], args))
    meter = Meter()
    left = _eval(body[2], env, {}, meter, 0, False, False)
    right = _eval(body[3], env, {}, meter, 0, False, False)
    return left - right


def _trace(row):
    tree = row["tree"]
    return evaluate(tree["functions"], tree["main"],
                    old=_old_row(row))[2]["trace"]


def check_groups(rows_by_file):
    """Pairs take opposite arms; triples sit at R-1, R, R+1."""
    errors, stats = [], Counter()
    for fname, rows in rows_by_file.items():
        for field in ("pair", "triple"):
            groups = defaultdict(list)
            for row in rows:
                if row.get(field):
                    groups[row[field]].append(row)
            for gid, grows in groups.items():
                stats[f"{field}_groups"] += 1
                by_prog = defaultdict(list)
                for row in grows:
                    by_prog[row["program_id"]].append(row)
                reps = [rs[0] for rs in by_prog.values()]
                if field == "pair":
                    stats["pair_rows"] += len(grows)
                    if len(reps) != 2:
                        errors.append(f"{fname} pair {gid}: {len(reps)} programs")
                        continue
                    if {r.get("arm") for r in reps} != {"then", "else"}:
                        errors.append(f"{fname} pair {gid}: arms "
                                      f"{[r.get('arm') for r in reps]}")
                    if len({r.get("pair_index") for r in reps}) != 1:
                        errors.append(f"{fname} pair {gid}: pair_index "
                                      f"{[r.get('pair_index') for r in reps]}")
                    truths = []
                    for r in reps:
                        tr = _trace(r)
                        truths.append(tr[0][1] if len(tr) == 1 else None)
                    if None in truths or truths[0] == truths[1]:
                        errors.append(f"{fname} pair {gid}: traces {truths}")
                    if json.dumps(reps[0]["tree"]["functions"], sort_keys=True) != \
                            json.dumps(reps[1]["tree"]["functions"], sort_keys=True):
                        errors.append(f"{fname} pair {gid}: functions differ")
                    a0 = _main_call_args(reps[0]["tree"]["main"])
                    a1 = _main_call_args(reps[1]["tree"]["main"])
                    if a0 is None or a1 is None or len(a0) != len(a1) or \
                            sum(x != y for x, y in zip(a0, a1)) != 1:
                        errors.append(f"{fname} pair {gid}: call args {a0} {a1}")
                else:
                    stats["triple_rows"] += len(grows)
                    if len(reps) != 3:
                        errors.append(f"{fname} triple {gid}: {len(reps)} programs")
                        continue
                    by_off = {r.get("boundary_offset"): r for r in reps}
                    if set(by_off) != {-1, 0, 1}:
                        errors.append(f"{fname} triple {gid}: offsets "
                                      f"{sorted(by_off, key=str)}")
                        continue
                    fn_js = {json.dumps(r["tree"]["functions"], sort_keys=True)
                             for r in reps}
                    if len(fn_js) != 1:
                        errors.append(f"{fname} triple {gid}: functions differ")
                    diffs, truths = [], []
                    for off in (-1, 0, 1):
                        r = by_off[off]
                        diffs.append(_operand_diff(r))
                        tr = _trace(r)
                        truths.append(tr[0] if len(tr) == 1 else None)
                    if any(d is None for d in diffs):
                        errors.append(f"{fname} triple {gid}: operand diffs {diffs}")
                        continue
                    if diffs not in ([-1, 0, 1], [1, 0, -1]):
                        errors.append(f"{fname} triple {gid}: operand diffs {diffs}")
                    cmp_ = reps[0].get("comparison")
                    want = [{"<": d < 0, "<=": d <= 0, ">": d > 0,
                             ">=": d >= 0, "==": d == 0, "!=": d != 0}[cmp_]
                            for d in diffs]
                    if any(t is None for t in truths) or \
                            [t[1] for t in truths] != want or \
                            any(t[0] != cmp_ for t in truths if t):
                        errors.append(f"{fname} triple {gid}: traces {truths} "
                                      f"want {want}")
                    if [by_off[o].get("arm") for o in (-1, 0, 1)] != [
                            "then" if w else "else" for w in want]:
                        errors.append(f"{fname} triple {gid}: arm fields")
    return errors, stats


def check_twins(rows_by_file):
    errors, stats = [], Counter()
    by_prog = defaultdict(list)
    for rows in rows_by_file.values():
        for row in rows:
            by_prog[row["program_id"]].append(row)
    for pid, rows in by_prog.items():
        if len(rows) == 1:
            continue
        stats["twin_groups"] += 1
        stats["twin_rows"] += len(rows)
        if len({r["target_hex"] for r in rows}) != 1:
            errors.append(f"program {pid}: twins differ in target_hex")
        if len({r["prompt"] for r in rows}) != len(rows):
            errors.append(f"program {pid}: twins share a prompt")
        natural = [r for r in rows if r.get("wording") == "natural"]
        formal = [r for r in rows if r.get("wording") == "formal"]
        if not natural or not formal:
            errors.append(f"program {pid}: {len(formal)} formal "
                          f"{len(natural)} natural")
        for r in natural:
            if r.get("natural_source") not in ("renderer", "ergo"):
                errors.append(f"{r['id']}: natural_source {r.get('natural_source')}")
            src = r.get("natural_of")
            if src and not any(f["id"] == src for f in formal):
                errors.append(f"{r['id']}: natural_of {src} not in group")
    return errors, stats


def check_leakage(train_rows, test_by_file, manifest):
    """Report every test target that also occurs in training, with group size."""
    train = defaultdict(list)
    for r in train_rows:
        train[r["target_hex"]].append(r["id"])
    groups = []
    for fname, rows in test_by_file.items():
        seen = defaultdict(list)
        for r in rows:
            if r["target_hex"] in train:
                seen[r["target_hex"]].append(r)
        for target, rs in seen.items():
            groups.append({"target": target[:12] + "…" + target[-12:],
                           "sha": hashlib.sha256(target.encode()).hexdigest()[:12],
                           "digits": len(target), "file": fname,
                           "test_rows": len(rs),
                           "train_rows": len(train[target]),
                           "test_ids": [r["id"] for r in rs[:4]],
                           "train_ids": train[target][:4],
                           "trips": sorted({r.get("trips") for r in rs},
                                           key=str),
                           "groups": sorted({str(r.get("group")) for r in rs}),
                           "skeletons": sorted({r.get("skeleton", "")
                                                for r in rs})})
    declared = (manifest.get("declared_overlaps")
                or manifest.get("leakage")
                or manifest.get("train_test_overlap") or {})
    reserved = [r["id"] for r in train_rows
                if r.get("trips") in RESERVED_TRIPS]
    return groups, declared, reserved


# ---- mutation test ---------------------------------------------------------
def _variant_specs(row):
    body = _cond_body(row)
    if body is None:
        return []
    cmp_ = body[1]
    specs = [("condition negated", {"cmp": NEG_CMP[cmp_]}),
             ("skip jump left out", {"omit_jf": True}),
             ("branch target one early", {"branch_shift": -4}),
             ("branch target one late", {"branch_shift": 4})]
    specs += [(f"comparison {other}", {"cmp": other})
              for other in CMPS if other != cmp_]
    return specs


def _variant_tree(row, mut):
    """Tree for a cmp/skip variant, or None when the variant is code-level."""
    if "branch_shift" in mut:
        return None
    tree = json.loads(json.dumps(row["tree"]))
    body = tree["functions"][0]["body"]
    if "cmp" in mut:
        body[1] = mut["cmp"]
    elif mut.get("omit_jf"):
        tree["functions"][0]["body"] = body[5]
    return tree


def _eval_fn_safe(functions, args):
    fns = {f["name"]: f for f in functions}
    try:
        return ("ok", _run_fn(fns["f"], list(args), fns, Meter()))
    except Exception as exc:  # noqa: BLE001 - equivalence includes failure
        return ("err", type(exc).__name__)


def _variant_fn_safe(row, mut, args):
    tree = _variant_tree(row, mut)
    if tree is not None:
        return _eval_fn_safe(tree["functions"], args)
    main = ["call", "f", list(args)]
    try:
        code = compile_full(row["tree"]["functions"], main, mut)["code"]
        run = emu_run(code)
        if run["status"] == "exit":
            return ("ok", run["value"])
        return ("err", run["status"])
    except Exception as exc:  # noqa: BLE001
        return ("err", type(exc).__name__)


def _grid_args(row):
    fn = row["tree"]["functions"][0]
    body = _cond_body(row)
    args = _main_call_args(row["tree"]["main"])
    env = dict(zip(fn["params"], args))
    meter = Meter()
    threshold = _eval(body[3], env, {}, meter, 0, False, False)
    if len(fn["params"]) == 1:
        # Nonnegative: the compiler's literal range, and the data's arguments.
        return [(x,) for x in range(0, 106)]
    near = {threshold + d for d in (-2, -1, 0, 1, 2)}
    vals = sorted({0, 1, 2, 3, 5, 10, 50, 97, 98, 99, 100, 101} | near)
    return [(x, y) for x in vals for y in vals]


# ---- driver ----------------------------------------------------------------
class Progress:
    def __init__(self, total, label):
        self.total, self.label = total, label
        self.t0 = self.last = time.perf_counter()
        self.done = 0

    def tick(self, done):
        self.done = done
        now = time.perf_counter()
        if now - self.last < 1.0 and done < self.total:
            return
        self.last = now
        rate = done / (now - self.t0) if now > self.t0 else 0
        eta = (self.total - done) / rate if rate > 0 else 0
        print(f"  [{self.label}] {done:,}/{self.total:,}  {rate:.1f}/s  "
              f"elapsed {now - self.t0:.0f}s  ETA {eta:.0f}s", flush=True)


def load_data(data_dir):
    data_dir = Path(data_dir)
    rows_by_file = {}
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open() as f:
            rows_by_file[path.stem] = [json.loads(line) for line in f]
    manifest = json.loads((data_dir / "manifest.json").read_text())
    return rows_by_file, manifest


def _row_checks(rows, workers):
    results = []
    prog = Progress(len(rows), "rows")
    with mp.Pool(workers) as pool:
        for done, res in enumerate(
                pool.imap_unordered(check_row, rows, chunksize=32), 1):
            results.append(res)
            prog.tick(done)
    return results


def _qemu_checks(rows_by_file, workers):
    code_values = defaultdict(set)
    nrows = 0
    for rows in rows_by_file.values():
        for row in rows:
            code_values[row["code_hex"]].add(row["value"])
            nrows += 1
    items = [(code, sorted(vals)[0]) for code, vals in code_values.items()]
    runs = {}
    prog = Progress(len(items), "qemu")
    with mp.Pool(workers) as pool:
        for done, (code, _, run) in enumerate(
                pool.imap_unordered(_qemu_one, items, chunksize=16), 1):
            runs[code] = run
            prog.tick(done)
    bad = []
    for code, vals in code_values.items():
        run = runs[code]
        for value in vals:
            if run.timed_out or run.exit_value != value or \
                    run.returncode != value % 256:
                bad.append({"code": code[:24], "value": value,
                            "exit": run.exit_value, "rc": run.returncode,
                            "timed_out": run.timed_out})
    return {"rows": nrows, "programs": len(items), "failures": bad}


def _examples(items, n=8):
    return list(items)[:n]


def write_report(path, ctx):
    lines = []
    add = lines.append
    add("# Independent check of the ctrl pilot data")
    add("")
    add(f"Data `{ctx['data_dir']}`; manifest generated "
        f"{ctx['manifest'].get('generated_at', '?')}; run {ctx['date']}.")
    add("")
    add("## 1. Every row: compiler, evaluator, QEMU")
    add("")
    add(f"- Rows checked: **{ctx['nrows']:,}** in {ctx['nfiles']} files "
        f"({ctx['nformal']:,} formal, {ctx['nnatural']:,} natural).")
    add(f"- Compiler reproduced `target_hex`/`code_hex`: "
        f"{ctx['compile_ok']:,} ok, **{ctx['compile_bad']} failed**.")
    add(f"- Evaluator value: {ctx['value_ok']:,} ok, "
        f"**{ctx['value_bad']} failed**; step counts: "
        f"{ctx['steps_bad']} mismatched.")
    add(f"- QEMU: {ctx['qemu']['programs']:,} distinct programs covering "
        f"{ctx['qemu']['rows']:,} rows; **{len(ctx['qemu']['failures'])} failed**.")
    for e in _examples(ctx["row_errors"], 6):
        add(f"  - `{e['id']}`: {'; '.join(e['errors'][:3])}")
    for e in _examples(ctx["qemu"]["failures"], 4):
        add(f"  - QEMU `{e['code']}` value {e['value']} -> exit {e['exit']} "
            f"rc {e['rc']} timeout {e['timed_out']}")
    add("")
    add("## 2. Caps and bounds")
    add("")
    add(f"- Target length <= {CAP} hex digits: {ctx['cap_bad']} violations "
        f"(max {ctx['max_len']}).")
    add(f"- Signed 32-bit intermediates, <= {MAX_ITERATIONS} iterations and "
        f"<= {MAX_STEPS:,} steps: {ctx['limit_bad']} violations; "
        f"max loop trips {ctx['max_trips']}, max steps {ctx['max_steps']}.")
    add("")
    add("## 3. Pairs, triples, natural twins")
    add("")
    add(f"- Pair groups: {ctx['group_stats']['pair_groups']:,} "
        f"({ctx['group_stats']['pair_rows']:,} rows); triple groups: "
        f"{ctx['group_stats']['triple_groups']:,} "
        f"({ctx['group_stats']['triple_rows']:,} rows).")
    add(f"- Natural twin groups: {ctx['twin_stats']['twin_groups']:,} "
        f"({ctx['twin_stats']['twin_rows']:,} rows).")
    add(f"- Group/twin failures: **{len(ctx['group_errors'])}**.")
    for e in _examples(ctx["group_errors"], 8):
        add(f"  - {e}")
    add("")
    add("## 4. Train/test overlap and reserved trips")
    add("")
    add(f"- Test targets found in training: **{len(ctx['leak_groups'])} groups** "
        f"(manifest declares: {ctx['declared'] or 'none'}).")
    for g in ctx["leak_groups"][:20]:
        add(f"  - `{g['target']}` sha {g['sha']} ({g['digits']} digits) "
            f"{g['file']}: {g['test_rows']} test row(s), "
            f"{g['train_rows']} train row(s), trips {g['trips']}, "
            f"groups {g['groups']}, e.g. {g['test_ids']} / "
            f"{g['train_ids']}")
    if len(ctx["leak_groups"]) > 20:
        add(f"  - ... {len(ctx['leak_groups']) - 20} more groups")
    add(f"- Reserved trip counts {RESERVED_TRIPS} in training: "
        f"**{len(ctx['reserved'])} rows by the field, "
        f"{len(ctx['reserved_computed'])} by the evaluator** "
        f"{ctx['reserved_computed'][:6]}")
    add("")
    add("## 5. Formal prompts determine the tree")
    add("")
    add(f"- Formal prompts parsed: **{ctx['parse_total']:,}** "
        f"(requirement >= 2,000): {ctx['parse_ok']:,} ok, "
        f"{ctx['parse_fail']} unreadable, {ctx['parse_ambiguous']} ambiguous, "
        f"{ctx['parse_tree_bad']} parsed to a different tree.")
    add("- The parser is strict: a compound operand must be bracketed, so "
        "`x times y plus 1` has no reading and is reported as a failure.")
    for e in _examples(ctx["parse_errors"], 8):
        add(f"  - `{e['id']}`: {'; '.join(e['errors'][:2])}")
        add(f"    prompt: {e['prompt'][:180]}")
    add("")
    add("## 6. Mutation test (300 protected rows, expanded to pairs/triples)")
    add("")
    m = ctx["mutation"]
    add(f"- Sample: {m['rows']} rows in {m['groups']} groups; "
        f"{m['variants']} one-instruction variants.")
    add(f"- Equivalent on the semantic grid (excluded): {m['equivalent']}; "
        f"non-equivalent: {m['non_equivalent']}; caught by the group: "
        f"**{m['caught']}/{m['non_equivalent']}" +
        (f" ({100.0 * m['caught'] / m['non_equivalent']:.1f}%)" if m['non_equivalent'] else "") +
        "**.")
    for fname in ("test_branch_pairs", "test_branch_boundary",
                      "test_branch_new_arms"):
        ne = m.get(f"non_equivalent@{fname}", 0)
        ca = m.get(f"caught@{fname}", 0)
        if ne:
            add(f"  - {fname}: {ca}/{ne} caught "
                f"({100.0 * ca / ne:.1f}%)")
    by_variant = {k.split(":", 1)[1]: v for k, v in m.items()
                  if k.startswith("uncaught:")}
    if by_variant:
        add(f"- Uncaught by variant: {by_variant}")
    add("- Variants: condition negated, each other comparison, skip jump left "
        "out, branch target one instruction early/late. Grid: all x in "
        "0..105 (arity 1) or 18x18 targeted values (arity 2).")
    for e in _examples(ctx["uncaught"], 8):
        add(f"  - NOT caught `{e['id']}` ({e['group']}): {e['variant']}; "
            f"values {e['values']} -> {e['got']}")
    for e in _examples(ctx["equivalent_examples"], 5):
        add(f"  - equivalent: {e}")
    add("")
    add(f"**Run time {ctx['seconds']:.1f}s** with {ctx['workers']} workers.")
    Path(path).write_text("\n".join(lines) + "\n")
    return len(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "dataset" / "processed" / "ctrl_pilot")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[2]
                    / "design" / "build" / "checker.out.md")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--mutation-rows", type=int, default=300)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rows_by_file, manifest = load_data(args.data)
    train_names = [n for n in rows_by_file if n.startswith("train")]
    test_names = [n for n in rows_by_file if n not in train_names]
    train_rows = [r for n in train_names for r in rows_by_file[n]]
    test_by_file = {n: rows_by_file[n] for n in test_names}
    all_rows = [r for rows in rows_by_file.values() for r in rows]
    print(f"loaded {len(all_rows):,} rows from {len(rows_by_file)} files", flush=True)

    results = _row_checks(all_rows, args.workers)
    result_by_id = {r["id"]: r for r in results}
    row_by_id = {r["id"]: r for r in all_rows}
    row_errors = [{"id": r["id"], "errors": r["errors"],
                   "prompt": row_by_id[r["id"]]["prompt"]}
                  for r in results if r["errors"]]
    qemu = _qemu_checks(rows_by_file, args.workers)
    group_errors, group_stats = check_groups(rows_by_file)
    twin_errors, twin_stats = check_twins(rows_by_file)
    leak_groups, declared, reserved = check_leakage(
        train_rows, test_by_file, manifest)
    print("mutation test", flush=True)
    mutation, uncaught, equivalent_examples = mutation_test(
        rows_by_file, args.mutation_rows)
    parse_counts = Counter(r["parse"] for r in results)
    parse_errors = [{"id": r["id"],
                     "errors": [e for e in r["errors"]
                                if "prompt" in e or "tree" in e],
                     "prompt": row_by_id[r["id"]]["prompt"]}
                    for r in results
                    if r["parse"] in ("fail", "ambiguous")
                    or any("different tree" in e for e in r["errors"])]
    ctx = {
        "data_dir": args.data, "manifest": manifest,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "nrows": len(all_rows), "nfiles": len(rows_by_file),
        "nformal": sum(1 for r in all_rows if r.get("wording") == "formal"),
        "nnatural": sum(1 for r in all_rows if r.get("wording") == "natural"),
        "compile_ok": sum(1 for r in results if r["flags"]["compile"]),
        "compile_bad": sum(1 for r in results if not r["flags"]["compile"]),
        "value_ok": sum(1 for r in results if r["flags"]["value"]),
        "value_bad": sum(1 for r in results if not r["flags"]["value"]),
        "steps_bad": sum(1 for r in results if not r["flags"]["steps"]),
        "cap_bad": sum(1 for r in results if not r["flags"]["cap"]),
        "limit_bad": sum(1 for r in results if not r["flags"]["limits"]),
        "max_len": max(len(r["target_hex"]) for r in all_rows),
        "max_trips": max((r["trips"] or 0) for r in results),
        "max_steps": max((r["steps"] or 0) for r in results),
        "row_errors": row_errors, "qemu": qemu,
        "group_errors": group_errors + twin_errors,
        "group_stats": group_stats, "twin_stats": twin_stats,
        "leak_groups": leak_groups, "declared": declared,
        "reserved": reserved,
        "reserved_computed": [r["id"] for r in train_rows
                              if result_by_id[r["id"]]["trips"]
                              in RESERVED_TRIPS],
        "parse_total": parse_counts.get("ok", 0) + parse_counts.get("fail", 0)
                       + parse_counts.get("ambiguous", 0),
        "parse_ok": parse_counts.get("ok", 0),
        "parse_fail": parse_counts.get("fail", 0),
        "parse_ambiguous": parse_counts.get("ambiguous", 0),
        "parse_tree_bad": sum(1 for r in results
                              if any("different tree" in e for e in r["errors"])),
        "parse_errors": parse_errors,
        "mutation": mutation, "uncaught": uncaught,
        "equivalent_examples": equivalent_examples,
        "seconds": time.perf_counter() - t0, "workers": args.workers,
    }
    nlines = write_report(args.out, ctx)
    print(f"wrote {args.out} ({nlines} lines) in {ctx['seconds']:.1f}s", flush=True)
    bad = (ctx["compile_bad"] or ctx["value_bad"] or ctx["cap_bad"]
           or ctx["limit_bad"] or qemu["failures"] or ctx["group_errors"]
           or leak_groups or reserved or ctx["reserved_computed"]
           or ctx["parse_fail"]
           or ctx["parse_ambiguous"] or ctx["parse_tree_bad"] or uncaught)
    return 1 if bad else 0


def mutation_test(rows_by_file, sample_rows=300, seed=20261213):
    """300 protected rows, expanded to their pair/triple, one-instruction mutants."""
    files = ("test_branch_pairs", "test_branch_boundary", "test_branch_new_arms")
    group_map, row_group = defaultdict(list), {}
    for fname in files:
        for row in rows_by_file.get(fname, []):
            if row.get("wording") != "formal":
                continue
            key = (fname, row.get("pair") or row.get("triple")
                   or row["program_id"])
            group_map[key].append(row)
            row_group[row["id"]] = key
    population = [r for rows in group_map.values() for r in rows]
    rng = random.Random(seed)
    chosen = rng.sample(population, min(sample_rows, len(population)))
    keys = []
    for row in chosen:
        key = row_group[row["id"]]
        if key not in keys:
            keys.append(key)
    stats = Counter()
    uncaught, equivalent_examples = [], []
    for key in keys:
        rows = group_map[key]
        stats["groups"] += 1
        stats["rows"] += len(rows)
        base = rows[0]
        grid = _grid_args(base)
        base_fn = base["tree"]["functions"]
        base_grid = {args: _eval_fn_safe(base_fn, args) for args in grid}
        for name, mut in _variant_specs(base):
            stats["variants"] += 1
            equivalent = True
            for args in grid:
                if _variant_fn_safe(base, mut, args) != base_grid[args]:
                    equivalent = False
                    break
            if equivalent:
                stats["equivalent"] += 1
                if len(equivalent_examples) < 8:
                    equivalent_examples.append(f"{base['id']}: {name}")
                continue
            stats["non_equivalent"] += 1
            stats[f"non_equivalent@{key[0]}"] += 1
            caught = False
            detail = []
            for row in rows:
                if _variant_tree(row, mut) is not None:
                    tree = _variant_tree(row, mut)
                    try:
                        val = evaluate(tree["functions"], tree["main"],
                                       old=False)[0]
                        got = ("ok", val)
                    except Exception as exc:  # noqa: BLE001
                        got = ("err", type(exc).__name__)
                else:
                    args = _main_call_args(row["tree"]["main"])
                    got = _variant_fn_safe(row, mut, args)
                detail.append(got)
                if got != ("ok", row["value"]):
                    caught = True
            if caught:
                stats["caught"] += 1
                stats[f"caught@{key[0]}"] += 1
            else:
                stats[f"uncaught:{name}"] += 1
                if len(uncaught) < 12:
                    uncaught.append({"id": base["id"], "group": key[0],
                                     "variant": name,
                                     "values": [r["value"] for r in rows],
                                     "got": detail})
    return stats, uncaught, equivalent_examples


# ---- independent evaluator -------------------------------------------------
class Meter:
    def __init__(self, old=False):
        self.steps = 0
        self.trips = 0
        self.trace = []
        self.old = old

    def tick(self, n=1):
        self.steps += n
        if self.steps > MAX_STEPS:
            raise StepLimit(f"more than {MAX_STEPS} steps")


def _check32(v):
    if not INT_MIN <= v <= INT_MAX:
        raise Int32Overflow(f"{v} outside signed 32 bits")
    return v


def _literal_cost(v):
    return 1 if v == 0 else 1 + 2 * len(str(v))


def _old_literal_cost(v):
    # Run 2's G.compile_expr emits LI plus a MUL/ADDI pair for every digit,
    # including the single digit of zero.
    return 1 + 2 * len(str(v))


def _eval_test(cmp_, left, right, env, fns, meter, i, allow_calls):
    a = _eval(left, env, fns, meter, i, False, allow_calls)
    b = _eval(right, env, fns, meter, i + 1, False, allow_calls)
    meter.tick(1)
    cmp_ = _norm_cmp(cmp_)
    truth = {"<": a < b, ">": a > b, "==": a == b,
             "!=": a != b, "<=": a <= b, ">=": a >= b}[cmp_]
    meter.trace.append((cmp_, truth))
    return truth


def _run_fn(fn, args, fns, meter):
    if len(args) != len(fn["params"]):
        raise CompileError("wrong argument count")
    env = dict(zip(fn["params"], args))
    meter.tick(1 + (1 if len(fn["params"]) == 2 else 0))
    if _is_loop(fn["body"]):
        result = _eval_loop(fn["body"], env, fns, meter)
    else:
        result = _eval(fn["body"], env, fns, meter, 0, False, False)
    meter.tick(1)
    return result


def _eval_call(e, env, fns, meter, i, saved, allow_calls):
    if not allow_calls:
        raise CompileError("calls only in main")
    _, name, args = e
    if i > 1 or (i == 1 and saved):
        raise CompileError("call needs a saved register")
    if name not in fns:
        raise CompileError(f"unknown function {name}")
    if i == 1:
        meter.tick(1)
    vals = [_eval(a, env, fns, meter, k, saved or i == 1, allow_calls)
            for k, a in enumerate(args)]
    meter.tick(1)
    result = _run_fn(fns[name], vals, fns, meter)
    if i == 1:
        meter.tick(2)
    return result


def _exec_stmt(s, env, fns, meter):
    if s[0] == "set":
        env[s[1]] = _eval(s[2], env, fns, meter, 0, False, False)
        meter.tick(1)
        return
    if s[0] in ("if", "ifs"):
        if s[0] == "if" and len(s) == 6:
            _, cmp_, left, right, then_s, else_s = s
        else:
            _, (cmp_, left, right), then_s, else_s = s
        if _eval_test(cmp_, left, right, env, fns, meter, 0, False):
            for t in then_s:
                _exec_stmt(t, env, fns, meter)
            meter.tick(1)
        else:
            for t in else_s:
                _exec_stmt(t, env, fns, meter)
        return
    raise CompileError(f"statement {s!r}")


def _eval_loop(body, env, fns, meter):
    _, inits, cond, stmts, result = body
    for init in inits:
        if (isinstance(init, (tuple, list)) and len(init) == 2
                and isinstance(init[0], str) and init[0] != "set"):
            init = ("set", init[0], init[1])
        _exec_stmt(init, env, fns, meter)
    trips = 0
    while _eval_test(cond[0], cond[1], cond[2], env, fns, meter, 0, False):
        trips += 1
        if trips > MAX_ITERATIONS:
            raise IterationLimit("more than 100 iterations")
        for s in stmts:
            _exec_stmt(s, env, fns, meter)
        meter.tick(1)
    meter.trips = max(meter.trips, trips)
    return _eval(result, env, fns, meter, 0, False, False)


def _eval(e, env, fns, meter, i, saved, allow_calls):
    if isinstance(e, int) and not isinstance(e, bool):
        _check32(e)
        meter.tick(_old_literal_cost(e) if meter.old else _literal_cost(e))
        return e
    if isinstance(e, str):
        if e not in env:
            raise CompileError(f"unbound {e!r}")
        meter.tick(1)
        return env[e]
    if not isinstance(e, (tuple, list)) or not e:
        raise CompileError(f"expression {e!r}")
    tag = e[0]
    if tag == "cond" or (tag == "if" and len(e) == 6):
        _, cmp_, left, right, then, other = e
        if _eval_test(cmp_, left, right, env, fns, meter, i, allow_calls):
            v = _eval(then, env, fns, meter, i, saved, allow_calls)
            meter.tick(1)
            return v
        return _eval(other, env, fns, meter, i, saved, allow_calls)
    if tag == "call":
        return _eval_call(e, env, fns, meter, i, saved, allow_calls)
    if len(e) != 3 or tag not in OPN:
        raise CompileError(f"expression {e!r}")
    if i > 1:
        raise CompileError("operation needs index 0 or 1")
    a = _eval(e[1], env, fns, meter, i, saved, allow_calls)
    b = _eval(e[2], env, fns, meter, i + 1, saved, allow_calls)
    meter.tick(1)
    return _check32(a + b if tag == "+" else a - b if tag == "-" else a * b)


def evaluate(functions, main, old=False):
    """(value, steps, stats).  old=True is run 2's main-only program."""
    fns = {f["name"]: f for f in functions}
    meter = Meter(old=old)
    if not old:
        meter.tick(1)                       # ENTRY
    meter.tick(1)                           # li t0, 10
    result = _eval(main, {}, fns, meter, 0, False, not old)
    meter.tick(2)                           # li a7, 93; ecall
    return _check32(result), meter.steps, {"trips": meter.trips,
                                           "trace": meter.trace}


# ---- independent emulator --------------------------------------------------
def _sx(v, bits=64):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def emu_run(code, max_steps=20_000):
    x = [0] * 32
    pc, n = 0, len(code)
    for step in range(max_steps):
        if pc < 0 or pc + 4 > n or pc % 4:
            return {"status": "crash", "value": None, "steps": step}
        w = int.from_bytes(code[pc:pc + 4], "little")
        op = w & 0x7F
        rd, rs1, rs2 = (w >> 7) & 31, (w >> 15) & 31, (w >> 20) & 31
        f3, f7 = (w >> 12) & 7, w >> 25
        nxt, val = pc + 4, None
        if op == 0x13 and f3 == 0:
            val = (x[rs1] + _sx(w >> 20, 12)) & MASK64
        elif op == 0x33 and f3 == 0 and f7 in (0, 0x20, 1):
            a, b = x[rs1], x[rs2]
            val = (a + b if f7 == 0 else a - b if f7 == 0x20
                   else _sx(a) * _sx(b)) & MASK64
        elif op == 0x63 and f3 in (0, 1, 4, 5):
            a, b = _sx(x[rs1]), _sx(x[rs2])
            take = {0: a == b, 1: a != b, 4: a < b, 5: a >= b}[f3]
            if take:
                imm = (((w >> 31) & 1) << 12 | ((w >> 7) & 1) << 11
                       | ((w >> 25) & 0x3F) << 5 | ((w >> 8) & 0xF) << 1)
                nxt = pc + _sx(imm, 13)
            rd = 0
        elif op == 0x6F:
            imm = (((w >> 31) & 1) << 20 | ((w >> 21) & 0x3FF) << 1
                   | ((w >> 20) & 1) << 11 | ((w >> 12) & 0xFF) << 12)
            val, nxt = (pc + 4) & MASK64, pc + _sx(imm, 21)
        elif op == 0x67 and f3 == 0:
            val = (pc + 4) & MASK64
            nxt = (x[rs1] + _sx(w >> 20, 12)) & ~1
        elif w == 0x73:
            if x[17] in (93, 94):
                return {"status": "exit", "value": _sx(x[10], 32),
                        "steps": step + 1}
            return {"status": "crash", "value": None, "steps": step}
        else:
            return {"status": "crash", "value": None, "steps": step}
        if rd:
            x[rd] = val
        pc = nxt
    return {"status": "limit", "value": None, "steps": max_steps}


if __name__ == "__main__":
    sys.exit(main())