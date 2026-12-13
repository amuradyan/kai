#!/usr/bin/env python3
"""Compiler, reference evaluator and emulator for branches and loops.

Built to design/build/interface.md.  The compiler emits structured
instruction tuples; from them come (a) bytes through this file's own
encoders and (b) GNU assembler source, which is the independent twin.

Tree language (interface names)
  expr := int | "x" | "y" | "u" | "v"
        | (op, left, right)              op in + - *
        | ("call", name, (args...))       main only
        | ("cond", cmp, left, right, then_expr, else_expr)
  cmp  := "<" | ">" | "<=" | ">=" | "==" | "!="
  body := expr | ("loop", inits, (cmp, left, right), stmts, result)
  stmt := ("set", var, expr)
        | ("if", cmp, left, right, then_stmts, else_stmts)

The older prototype spellings ("if" with a condition tuple, "ifs", "=" for
"==", and (var, init) loop initialisers) are accepted as aliases.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
import generate_expr_dataset as G  # noqa: E402

INT_MIN, INT_MAX = -2 ** 31, 2 ** 31 - 1
MASK64 = (1 << 64) - 1
MAX_ITERATIONS = 100
MAX_STEPS = 5_000

REG = {"zero": 0, "ra": 1, "t0": 5, "t1": 6, "t2": 7, "s0": 8,
       "a0": 10, "a1": 11, "a2": 12, "a7": 17, "t3": 28, "t4": 29}
A = ("a0", "a1", "a2")
HOME = {"x": "t1", "y": "t2", "u": "t3", "v": "t4"}
OPN = {"+": "add", "-": "sub", "*": "mul"}
F3 = {"beq": 0, "bne": 1, "blt": 4, "bge": 5}
# comparison -> (branch taken when the comparison is FALSE, swap operands)
NEG = {"<": ("bge", False), ">=": ("blt", False), ">": ("bge", True),
       "<=": ("blt", True), "==": ("bne", False), "!=": ("beq", False)}
CMP_ALIASES = {"=": "=="}


class ControlError(ValueError):
    """A tree the compiler/evaluator does not accept."""


class IterationLimit(ControlError):
    """A loop ran more than MAX_ITERATIONS times."""


class StepLimit(ControlError):
    """The reference executed more than MAX_STEPS instructions."""


class Int32Overflow(OverflowError):
    """An intermediate value left signed 32 bits."""


def _reg(r):
    return REG[r] if isinstance(r, str) else r


def enc_i(rd, rs1, imm):
    if not -2048 <= imm <= 2047:
        raise ControlError(f"addi immediate out of range: {imm}")
    return ((imm & 0xFFF) << 20) | (_reg(rs1) << 15) | (_reg(rd) << 7) | 0x13


def enc_r(name, rd, rs1, rs2):
    f7 = {"add": 0, "sub": 0x20, "mul": 1}[name]
    return (f7 << 25) | (_reg(rs2) << 20) | (_reg(rs1) << 15) | (_reg(rd) << 7) | 0x33


def enc_b(name, rs1, rs2, imm):
    """B-type word.  Only even offsets in the signed 13-bit range exist."""
    if name not in F3:
        raise ControlError(f"not a branch: {name}")
    if imm % 2 or not -4096 <= imm <= 4094:
        raise ControlError(f"branch offset out of range: {imm}")
    u = imm & 0x1FFF
    return (((u >> 12) & 1) << 31 | ((u >> 5) & 0x3F) << 25
            | (_reg(rs2) << 20) | (_reg(rs1) << 15) | F3[name] << 12
            | ((u >> 1) & 0xF) << 8 | ((u >> 11) & 1) << 7 | 0x63)


def enc_j(rd, imm):
    """J-type word.  Only even offsets in the signed 21-bit range exist."""
    if imm % 2 or not -(1 << 20) <= imm <= (1 << 20) - 2:
        raise ControlError(f"jump offset out of range: {imm}")
    u = imm & 0x1FFFFF
    return (((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21
            | ((u >> 11) & 1) << 20 | ((u >> 12) & 0xFF) << 12
            | (_reg(rd) << 7) | 0x6F)


def encode(ins, at, labels):
    """Encode one structured instruction at byte address `at`."""
    k = ins[0]
    if k == "addi":
        return enc_i(ins[1], ins[2], ins[3])
    if k in ("add", "sub", "mul"):
        return enc_r(k, ins[1], ins[2], ins[3])
    if k in F3:
        return enc_b(k, ins[1], ins[2], labels[ins[3]] - at)
    if k == "jal":
        return enc_j(ins[1], labels[ins[2]] - at)
    if k == "ret":
        return (REG["ra"] << 15) | 0x67
    if k == "ecall":
        return 0x73
    raise ControlError(f"unknown instruction: {ins!r}")


def asm(ins):
    """GNU assembler text for one structured instruction."""
    k = ins[0]
    if k == "addi":
        return f"addi {ins[1]}, {ins[2]}, {ins[3]}"
    if k in ("add", "sub", "mul") or k in F3:
        return f"{k} {ins[1]}, {ins[2]}, {ins[3]}"
    if k == "jal":
        rd = "x0" if ins[1] == "zero" else ins[1]
        return f"jal {rd}, {ins[2]}"
    if k == "ret":
        return "jalr x0, 0(ra)"
    if k == "ecall":
        return "ecall"
    raise ControlError(f"unknown instruction: {ins!r}")


# ---- compiler -------------------------------------------------------------
class Out:
    """Instruction stream with named blocks and local labels."""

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


def _norm_cmp(cmp_):
    cmp_ = CMP_ALIASES.get(cmp_, cmp_)
    if cmp_ not in NEG:
        raise ControlError(f"unknown comparison: {cmp_!r}")
    return cmp_


def _literal(o, v, i):
    if not isinstance(v, int) or isinstance(v, bool):
        raise ControlError(f"literal is not an integer: {v!r}")
    if not 0 <= v <= INT_MAX:
        raise Int32Overflow(f"literal outside signed 32 bits: {v}")
    o.put(f"L{i}", "addi", A[i], "zero", 0)
    if v == 0:
        return
    for d in str(v):
        o.put(None, "mul", A[i], A[i], "t0")
        o.put(None, "addi", A[i], A[i], int(d))


def _cond(o, cmp_, left, right, i, target):
    """Compile a test at stack index i; branch to target when it is false."""
    if i > 1:
        raise ControlError("a condition needs stack index 0 or 1")
    _expr(o, left, i)
    _expr(o, right, i + 1)
    cmp_ = _norm_cmp(cmp_)
    name, swapped = NEG[cmp_]
    a, b = (A[i + 1], A[i]) if swapped else (A[i], A[i + 1])
    block = f"{name.upper()}{'s' if swapped else ''}{i}"
    o.put(block, name, a, b, target,
          {"cmp": cmp_, "swapped": swapped, "index": i})


def _cond_expr_parts(e):
    if e[0] == "cond":
        if len(e) != 6:
            raise ControlError(f"bad cond expression: {e!r}")
        return e[1], e[2], e[3], e[4], e[5]
    if e[0] == "if" and len(e) == 4:       # prototype spelling
        _, (cmp_, left, right), then, other = e
        return cmp_, left, right, then, other
    raise ControlError(f"not a conditional expression: {e!r}")


def _if_expr(o, e, i):
    cmp_, left, right, then, other = _cond_expr_parts(e)
    l_else, l_end = o.fresh("else"), o.fresh("end")
    _cond(o, cmp_, left, right, i, l_else)
    _expr(o, then, i)
    o.put("JF", "jal", "zero", l_end)
    o.mark(l_else)
    _expr(o, other, i)
    o.mark(l_end)


def _call(o, e, i, saved, allow_calls):
    if not allow_calls:
        raise ControlError("calls are only supported in main")
    _, name, args = e
    if i > 1 or (i == 1 and saved):
        raise ControlError("call needs a second saved register")
    if i == 1:
        o.put("SAVE", "addi", "s0", "a0", 0)
    for k, arg in enumerate(args):
        _expr(o, arg, k, saved or i == 1, allow_calls)
    o.put("CALL", "jal", "ra", name)
    if i == 1:
        o.put("MVA1", "addi", "a1", "a0", 0)
        o.put("REST", "addi", "a0", "s0", 0)


def _expr(o, e, i, saved=False, allow_calls=True):
    """Emit code that leaves the value of e in a_i."""
    if i > 2:
        raise ControlError("expression needs a3")
    if isinstance(e, int) and not isinstance(e, bool):
        _literal(o, e, i)
        return
    if isinstance(e, str):
        if e not in HOME:
            raise ControlError(f"unknown variable: {e!r}")
        o.put(f"R{e}{i}", "addi", A[i], HOME[e], 0)
        return
    if not isinstance(e, tuple) or not e:
        raise ControlError(f"bad expression: {e!r}")
    if e[0] in ("cond", "if"):
        _if_expr(o, e, i)
        return
    if e[0] == "call":
        _call(o, e, i, saved, allow_calls)
        return
    if len(e) != 3 or e[0] not in OPN:
        raise ControlError(f"bad expression: {e!r}")
    if i > 1:
        raise ControlError("an operation needs stack index 0 or 1")
    op, left, right = e
    _expr(o, left, i, saved, allow_calls)
    _expr(o, right, i + 1, saved, allow_calls)
    o.put(f"OP{i}", OPN[op], A[i], A[i], A[i + 1])


def _if_stmt(o, cmp_, left, right, then_stmts, else_stmts):
    l_else, l_end = o.fresh("else"), o.fresh("end")
    _cond(o, cmp_, left, right, 0, l_else)
    for s in then_stmts:
        _stmt(o, s)
    o.put("JF", "jal", "zero", l_end)
    o.mark(l_else)
    for s in else_stmts:
        _stmt(o, s)
    o.mark(l_end)


def _stmt(o, s):
    if not isinstance(s, tuple) or not s:
        raise ControlError(f"bad statement: {s!r}")
    if s[0] == "set":
        if len(s) != 3 or s[1] not in HOME:
            raise ControlError(f"bad assignment: {s!r}")
        _expr(o, s[2], 0, allow_calls=False)
        o.put(f"W{s[1]}", "addi", HOME[s[1]], "a0", 0)
        return
    if s[0] in ("if", "ifs"):
        if s[0] == "if" and len(s) == 6:
            _, cmp_, left, right, then_stmts, else_stmts = s
        elif len(s) == 4:                    # prototype spelling
            _, (cmp_, left, right), then_stmts, else_stmts = s
        else:
            raise ControlError(f"bad if statement: {s!r}")
        _if_stmt(o, cmp_, left, right, then_stmts, else_stmts)
        return
    raise ControlError(f"unknown statement: {s!r}")


def _is_loop(body):
    return isinstance(body, tuple) and len(body) == 5 and body[0] == "loop"


def _loop(o, body):
    _, inits, cond, stmts, result = body
    if len(cond) != 3:
        raise ControlError(f"bad loop condition: {cond!r}")
    for init in inits:
        if (isinstance(init, tuple) and len(init) == 2
                and isinstance(init[0], str) and init[0] != "set"):
            init = ("set", init[0], init[1])   # prototype spelling
        _stmt(o, init)
    l_top, l_end = o.fresh("top"), o.fresh("end")
    o.mark(l_top)
    _cond(o, cond[0], cond[1], cond[2], 0, l_end)
    for s in stmts:
        _stmt(o, s)
    o.put("JB", "jal", "zero", l_top)
    o.mark(l_end)
    _expr(o, result, 0, allow_calls=False)


def _function(o, fn):
    if fn["name"] in ("main", "_start"):
        raise ControlError(f"reserved function name: {fn['name']}")
    params = tuple(fn["params"])
    if params not in (("x",), ("x", "y")):
        raise ControlError(f"bad parameters: {fn['params']!r}")
    o.mark(fn["name"])
    o.put("Wx", "addi", "t1", "a0", 0)
    if len(params) == 2:
        o.put("PY", "addi", "t2", "a1", 0)
    body = fn["body"]
    if _is_loop(body):
        _loop(o, body)
    else:
        _expr(o, body, 0, allow_calls=False)
    o.put("RET", "ret")


def _check_main(e):
    """Main is an expression without variables (interface)."""
    if isinstance(e, int) and not isinstance(e, bool):
        return
    if isinstance(e, str):
        raise ControlError("main cannot read a variable")
    if not isinstance(e, tuple) or not e:
        raise ControlError(f"bad main expression: {e!r}")
    if e[0] == "call":
        for arg in e[2]:
            _check_main(arg)
        return
    if e[0] in ("cond", "if"):
        _, left, right, then, other = _cond_expr_parts(e)
        for part in (left, right, then, other):
            _check_main(part)
        return
    if len(e) == 3 and e[0] in OPN:
        _check_main(e[1])
        _check_main(e[2])
        return
    raise ControlError(f"bad main expression: {e!r}")


def compile_items(functions, main):
    """The whole program as (block, instruction) items and labels."""
    _check_main(main)
    o = Out()
    o.put("ENTRY", "jal", "zero", "main")
    for fn in functions:
        _function(o, fn)
    o.mark("main")
    o.put("T0", "addi", "t0", "zero", 10)
    _expr(o, main, 0, allow_calls=True)
    o.put("A7", "addi", "a7", "zero", 93)
    o.put("ECALL", "ecall")
    return o


def _target_of(ins):
    if ins[0] in F3:
        return ins[3]
    if ins[0] == "jal":
        return ins[2]
    return None


def _resolve(items):
    labels, at = {}, 0
    for block, ins in items:
        if block == "label":
            if ins in labels:
                raise ControlError(f"duplicate label: {ins}")
            labels[ins] = at
        else:
            at += 4
    # Block indexes for the layout line, as in the prototype.
    index_at, names = {}, []
    for block, ins in items:
        if block == "label":
            index_at[ins] = len(names)
        elif block is not None:
            names.append(block)
    words, block_at, branches, jumps, layout = [], [], [], [], []
    at = 0
    for block, ins in items:
        if block == "label":
            continue
        target = _target_of(ins)
        if block is not None:
            shown = block if target is None or block in ("CALL", "ENTRY") \
                else f"{block}>{index_at[target]}"
            layout.append(shown)
        words.append(encode(ins, at, labels))
        block_at.append(block)
        if ins[0] in F3:
            meta = ins[4] if len(ins) > 4 else {}
            branches.append({
                "index": at // 4, "at": at, "form": ins[0], "block": block,
                "cmp": meta.get("cmp"), "swapped": meta.get("swapped"),
                "operands": [ins[1], ins[2]], "target": target,
                "target_index": labels[target] // 4,
                "target_block": index_at[target],
                "offset": labels[target] - at,
            })
        elif ins[0] == "jal":
            jumps.append({
                "block": block, "index": at // 4, "at": at, "rd": ins[1],
                "target": target, "target_index": labels[target] // 4,
                "target_block": index_at[target],
                "offset": labels[target] - at,
            })
        at += 4
    code = b"".join(w.to_bytes(4, "little") for w in words)
    return {"code": code, "labels": labels, "block_at": block_at,
            "branches": branches, "jumps": jumps,
            "layout": " ".join(layout)}


def resolve(items):
    """(code, labels) for a list of items, as in the prototype."""
    full = _resolve(items)
    return full["code"], full["labels"]


def asm_program(functions, main):
    """GNU assembler source twin of compile_program."""
    items = compile_items(functions, main).items
    lines = ["_start:"]
    for block, ins in items:
        lines.append(f"{ins}:" if block == "label" else asm(ins))
    return "\n".join(lines) + "\n"


def compile_program(functions, main):
    """Compile to the dict of generate_func_dataset.build plus branch facts.

    Keys of build: code, entry_offset, function_sizes, calls.  Added:
    branches (also branch_facts), jumps, layout, block_at, labels.
    """
    out = compile_items(functions, main)
    full = _resolve(out.items)
    labels = full["labels"]
    main_at = labels["main"]
    starts = [labels[fn["name"]] for fn in functions]
    sizes = [(starts[k + 1] if k + 1 < len(starts) else main_at) - starts[k]
             for k in range(len(starts))]
    calls = [{"target": j["target"],
              "index": (j["at"] - main_at) // 4,
              "at": j["at"], "offset": j["offset"]}
             for j in full["jumps"] if j["block"] == "CALL"]
    return {"code": full["code"], "entry_offset": main_at,
            "function_sizes": sizes, "calls": calls,
            "branches": full["branches"],
            "branch_facts": full["branches"],
            "jumps": full["jumps"],
            "layout": full["layout"], "block_at": full["block_at"],
            "labels": labels}


# ---- reference evaluator --------------------------------------------------
class _Meter:
    __slots__ = ("steps",)

    def __init__(self):
        self.steps = 0

    def tick(self, n=1):
        self.steps += n
        if self.steps > MAX_STEPS:
            raise StepLimit(f"more than {MAX_STEPS} executed instructions")


def _check_int32(v):
    if not INT_MIN <= v <= INT_MAX:
        raise Int32Overflow(f"value outside signed 32 bits: {v}")
    return v


def _literal_cost(v):
    return 1 if v == 0 else 1 + 2 * len(str(v))


def _eval_test(cmp_, left, right, env, fns, meter, i, allow_calls):
    a = _eval(left, env, fns, meter, i, False, allow_calls)
    b = _eval(right, env, fns, meter, i + 1, False, allow_calls)
    meter.tick(1)                       # the branch
    cmp_ = _norm_cmp(cmp_)
    return {"<": a < b, ">": a > b, "==": a == b,
            "!=": a != b, "<=": a <= b, ">=": a >= b}[cmp_]


def _run_fn(fn, args, fns, meter):
    if len(args) != len(fn["params"]):
        raise ControlError(f"wrong number of arguments for {fn['name']}")
    env = dict(zip(fn["params"], args))
    meter.tick(1 + (1 if len(fn["params"]) == 2 else 0))   # prologue
    body = fn["body"]
    if _is_loop(body):
        result = _eval_loop(body, env, fns, meter)
    else:
        result = _eval(body, env, fns, meter, 0, False, False)
    meter.tick(1)                       # ret
    return result


def _eval_call(e, env, fns, meter, i, saved, allow_calls):
    if not allow_calls:
        raise ControlError("calls are only supported in main")
    _, name, args = e
    if i > 1 or (i == 1 and saved):
        raise ControlError("call needs a second saved register")
    if name not in fns:
        raise ControlError(f"unknown function: {name}")
    if i == 1:
        meter.tick(1)                   # SAVE
    vals = [_eval(a, env, fns, meter, k, saved or i == 1, allow_calls)
            for k, a in enumerate(args)]
    meter.tick(1)                       # jal
    result = _run_fn(fns[name], vals, fns, meter)
    if i == 1:
        meter.tick(2)                   # MVA1, REST
    return result


def _stmt_parts(s):
    if s[0] == "if" and len(s) == 6:
        return s[1], s[2], s[3], s[4], s[5]
    if s[0] in ("if", "ifs") and len(s) == 4:   # prototype spelling
        return s[1][0], s[1][1], s[1][2], s[2], s[3]
    raise ControlError(f"bad if statement: {s!r}")


def _exec_stmt(s, env, fns, meter):
    if s[0] == "set":
        if len(s) != 3 or s[1] not in HOME:
            raise ControlError(f"bad assignment: {s!r}")
        env[s[1]] = _eval(s[2], env, fns, meter, 0, False, False)
        meter.tick(1)                   # mv home, a0
        return
    if s[0] in ("if", "ifs"):
        cmp_, left, right, then_stmts, else_stmts = _stmt_parts(s)
        if _eval_test(cmp_, left, right, env, fns, meter, 0, False):
            for t in then_stmts:
                _exec_stmt(t, env, fns, meter)
            meter.tick(1)               # JF
        else:
            for t in else_stmts:
                _exec_stmt(t, env, fns, meter)
        return
    raise ControlError(f"unknown statement: {s!r}")


def _eval_loop(body, env, fns, meter):
    _, inits, cond, stmts, result = body
    if len(cond) != 3:
        raise ControlError(f"bad loop condition: {cond!r}")
    for init in inits:
        if (isinstance(init, tuple) and len(init) == 2
                and isinstance(init[0], str) and init[0] != "set"):
            init = ("set", init[0], init[1])
        _exec_stmt(init, env, fns, meter)
    trips = 0
    while _eval_test(cond[0], cond[1], cond[2], env, fns, meter, 0, False):
        trips += 1
        if trips > MAX_ITERATIONS:
            raise IterationLimit(
                f"loop ran more than {MAX_ITERATIONS} iterations")
        for s in stmts:
            _exec_stmt(s, env, fns, meter)
        meter.tick(1)                   # JB
    return _eval(result, env, fns, meter, 0, False, False)


def _eval(e, env, fns, meter, i, saved, allow_calls):
    if isinstance(e, int) and not isinstance(e, bool):
        _check_int32(e)
        meter.tick(_literal_cost(e))
        return e
    if isinstance(e, str):
        if e not in env:
            raise ControlError(f"unbound variable: {e!r}")
        meter.tick(1)
        return env[e]
    if not isinstance(e, tuple) or not e:
        raise ControlError(f"bad expression: {e!r}")
    if e[0] in ("cond", "if"):
        cmp_, left, right, then, other = _cond_expr_parts(e)
        if _eval_test(cmp_, left, right, env, fns, meter, i, allow_calls):
            v = _eval(then, env, fns, meter, i, saved, allow_calls)
            meter.tick(1)               # JF
            return v
        return _eval(other, env, fns, meter, i, saved, allow_calls)
    if e[0] == "call":
        return _eval_call(e, env, fns, meter, i, saved, allow_calls)
    if len(e) != 3 or e[0] not in OPN:
        raise ControlError(f"bad expression: {e!r}")
    if i > 1:
        raise ControlError("an operation needs stack index 0 or 1")
    op, left, right = e
    a = _eval(left, env, fns, meter, i, saved, allow_calls)
    b = _eval(right, env, fns, meter, i + 1, saved, allow_calls)
    meter.tick(1)                       # the operation
    v = a + b if op == "+" else a - b if op == "-" else a * b
    return _check_int32(v)


def evaluate(functions, main):
    """(value, executed instruction count) with the reference bounds."""
    fns = {f["name"]: f for f in functions}
    meter = _Meter()
    meter.tick(1)                       # ENTRY
    meter.tick(1)                       # li t0, 10
    result = _eval(main, {}, fns, meter, 0, False, True)
    meter.tick(2)                       # li a7, 93; ecall
    return _check_int32(result), meter.steps


def value(functions, main):
    """Reference value; raises IterationLimit, StepLimit, Int32Overflow."""
    return evaluate(functions, main)[0]


# ---- emulator -------------------------------------------------------------
def _sx(v, bits=64):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def emu_run(code, max_steps=20_000):
    """Run code bytes.  -> {"status": "exit"|"crash"|"limit",
    "value": signed int32 or None, "steps": instructions executed}."""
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
            # Linux riscv: 93 exit, 94 exit_group; QEMU reports both.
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


# ---- tree serialisation (interface, stage 2) -------------------------------
def _jsonable(x):
    """Tuples become JSON lists; dictionaries and lists stay as they are."""
    if isinstance(x, tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


def _expr_from_json(x):
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x
    if not isinstance(x, list) or not x:
        raise ControlError(f"bad JSON expression: {x!r}")
    tag = x[0]
    if tag in OPN and len(x) == 3:
        return (tag, _expr_from_json(x[1]), _expr_from_json(x[2]))
    if tag == "call" and len(x) == 3 and isinstance(x[2], list):
        return ("call", x[1], tuple(_expr_from_json(a) for a in x[2]))
    if tag == "cond" and len(x) == 6:
        return ("cond", x[1], _expr_from_json(x[2]), _expr_from_json(x[3]),
                _expr_from_json(x[4]), _expr_from_json(x[5]))
    if tag == "if" and len(x) == 4:       # prototype spelling
        return ("if", _cond_from_json(x[1]), _expr_from_json(x[2]),
                _expr_from_json(x[3]))
    raise ControlError(f"bad JSON expression: {x!r}")


def _cond_from_json(x):
    if not isinstance(x, list) or len(x) != 3:
        raise ControlError(f"bad JSON condition: {x!r}")
    return (x[0], _expr_from_json(x[1]), _expr_from_json(x[2]))


def _stmt_from_json(x):
    if not isinstance(x, list) or not x:
        raise ControlError(f"bad JSON statement: {x!r}")
    if x[0] == "set" and len(x) == 3:
        return ("set", x[1], _expr_from_json(x[2]))
    if x[0] == "if" and len(x) == 6:
        return ("if", x[1], _expr_from_json(x[2]), _expr_from_json(x[3]),
                [_stmt_from_json(s) for s in x[4]],
                [_stmt_from_json(s) for s in x[5]])
    if x[0] in ("if", "ifs") and len(x) == 4:   # prototype spelling
        return (x[0], _cond_from_json(x[1]),
                [_stmt_from_json(s) for s in x[2]],
                [_stmt_from_json(s) for s in x[3]])
    raise ControlError(f"bad JSON statement: {x!r}")


def _body_from_json(x):
    if isinstance(x, list) and len(x) == 5 and x[0] == "loop":
        return ("loop", [_stmt_from_json(s) for s in x[1]],
                _cond_from_json(x[2]), [_stmt_from_json(s) for s in x[3]],
                _expr_from_json(x[4]))
    return _expr_from_json(x)


def _function_from_json(f):
    if not isinstance(f, dict) or not {"name", "params", "body"} <= set(f):
        raise ControlError(f"bad JSON function: {f!r}")
    return {"name": f["name"], "params": tuple(f["params"]),
            "body": _body_from_json(f["body"])}


def tree_to_json(functions, main=None):
    """The interface's row tree: {"functions": [...], "main": ...}.

    Accepts (functions, main), a (functions, main) pair, or an existing tree
    dict.  Every tuple becomes a JSON list; functions carry name, params and
    body only.
    """
    if main is None:
        if isinstance(functions, dict) and "functions" in functions:
            main = functions["main"]
            functions = functions["functions"]
        elif (isinstance(functions, (tuple, list)) and len(functions) == 2
              and isinstance(functions[0], (tuple, list))):
            functions, main = functions
        else:
            raise ControlError("tree_to_json needs (functions, main)")
    if isinstance(functions, dict):
        functions = [functions]
    return {"functions": [
        {"name": f["name"], "params": list(f["params"]),
         "body": _jsonable(f["body"])} for f in functions],
        "main": _jsonable(main)}


def tree_from_json(tree):
    """Inverse of tree_to_json: (functions, main) with tuples restored."""
    if isinstance(tree, (tuple, list)) and len(tree) == 2 and not isinstance(tree, dict):
        tree = {"functions": tree[0], "main": tree[1]}
    if not isinstance(tree, dict) or not {"functions", "main"} <= set(tree):
        raise ControlError(f"bad tree: {tree!r}")
    return ([_function_from_json(f) for f in tree["functions"]],
            _expr_from_json(tree["main"]))