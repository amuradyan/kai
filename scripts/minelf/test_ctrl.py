#!/usr/bin/env python3
"""Tests for ctrl.py (branches and loops).

Quick suite, well under two minutes.  The exhaustive encoder check, 2,000
func2 rows, all generated programs and 650 mutants live in
design/build/codegen-tmp/verify_ctrl.py, which imports the builders below.
"""
import json
import random
import shutil
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import ctrl  # noqa: E402
import elf  # noqa: E402
import generate_expr_dataset as G  # noqa: E402
import generate_func_dataset as F  # noqa: E402
import generate_func2_dataset as F2  # noqa: E402

OBJDUMP = next((t for t in G.OBJDUMPS if shutil.which(t)), None)
FUNC2_ROWS = REPO / "dataset" / "processed" / "func2" / "train_140k.jsonl"
CMPS = ("<", ">", "<=", ">=", "==", "!=")


def fn(name, params, body):
    return {"name": name, "params": tuple(params), "body": body}


def call(name, *args):
    return ("call", name, tuple(args))


def make_programs():
    """312 programs covering every construct of the brief."""
    out = []

    def add(kind, fns, main):
        out.append((kind, fns, main))

    # 1. conditional as the whole body, all six comparisons, both arms taken
    for cmp_ in CMPS:
        for k in range(10):
            bound = 3 + k
            arg = bound - 3 if k % 2 == 0 else bound + 3
            then = (("+", "x", 1 + k) if k % 3 == 0 else
                    ("*", "x", 2) if k % 3 == 1 else ("-", "x", 1 + k))
            other = ("-", "x", 2 + k) if k % 2 == 0 else ("+", "x", 2 + k)
            add("cond_body", [fn("f", "x", ("cond", cmp_, "x", bound, then, other))],
                call("f", arg))

    # 2. conditional before an operation
    for cmp_ in CMPS:
        for k in range(6):
            bound = 4 + k
            arg = bound - 2 if k % 2 == 0 else bound + 2
            op = ("+", "-", "*")[k % 3]
            body = (op, ("cond", cmp_, "x", bound,
                         ("*", "x", 2), ("+", "x", 1)), ("+", "x", 2))
            add("cond_before_op", [fn("f", "x", body)], call("f", arg))

    # 3. conditional as a right operand (condition at stack index 1)
    for cmp_ in CMPS:
        for k in range(6):
            bound = 4 + k
            arg = bound - 2 if k % 2 == 0 else bound + 2
            body = ("+", ("*", "x", 2),
                    ("cond", cmp_, "x", bound, ("+", "x", 1), ("-", "x", 2)))
            add("cond_right_operand", [fn("f", "x", body)], call("f", arg))

    # 4. a conditional nested in an arm
    for cmp_ in CMPS:
        for k in range(6):
            bound = 4 + k
            arg = bound - 2 if k % 2 == 0 else bound + 2
            body = ("cond", cmp_, "x", bound,
                    ("cond", ">=", "x", 2 + k, ("+", "x", 1), ("-", "x", 2)),
                    ("cond", "<=", "x", 8 + k, ("*", "x", 2), ("+", "x", 3)))
            add("cond_nested_arm", [fn("f", "x", body)], call("f", arg))

    # 5. two conditionals side by side
    for cmp_ in CMPS:
        for k in range(6):
            other_cmp = CMPS[(CMPS.index(cmp_) + 1) % 6]
            body = ("+",
                    ("cond", cmp_, "x", 3 + k, ("+", "x", 1), ("-", "x", 1)),
                    ("cond", other_cmp, "y", 3 + k,
                     ("+", "y", 1), ("-", "y", 1)))
            add("cond_side_by_side", [fn("f", "xy", body)], call("f", 2 + k, 8 + k))

    # 6. conditional in main with a call in its condition
    for cmp_ in CMPS:
        for k in range(6):
            fns = [fn("f", "x", ("+", "x", 1 + k))]
            left = call("f", 2 + k)
            right = call("f", 5 + k) if k % 2 else 4 + k
            then = call("f", 10 + k) if k % 3 else 7 + k
            other = call("f", 20 + k) if k % 3 == 1 else 9 + k
            add("cond_main_call", fns, ("cond", cmp_, left, right, then, other))

    # 7. counted loop, sum of squares
    for n in list(range(12)) + [15, 20, 30, 40]:
        body = ("loop", [("set", "u", 0), ("set", "v", 1)], ("<=", "v", "x"),
                [("set", "u", ("+", "u", ("*", "v", "v"))),
                 ("set", "v", ("+", "v", 1))], "u")
        add("loop_sum", [fn("s", "x", body)], call("s", n))

    # 8. counted loop, product
    for n in range(10):
        body = ("loop", [("set", "u", 1), ("set", "v", 1)], ("<=", "v", "x"),
                [("set", "u", ("*", "u", "v")), ("set", "v", ("+", "v", 1))], "u")
        add("loop_product", [fn("p", "x", body)], call("p", n))

    # 9. while loop, doubling
    for x, y in ((1, 1), (1, 2), (3, 100), (5, 5), (100, 3),
                 (2, 300), (1, 1000), (7, 1000), (10, 10), (9, 1_000_000)):
        body = ("loop", [("set", "u", 0)], ("<", "x", "y"),
                [("set", "x", ("+", "x", "x")), ("set", "u", ("+", "u", 1))], "u")
        add("loop_doubling", [fn("c", "xy", body)], call("c", x, y))

    # 10. repeated subtraction
    for x, y in ((100, 7), (81, 9), (17, 5), (1, 1), (5, 10),
                 (99, 3), (97, 97), (50, 100), (2, 1), (99, 1)):
        body = ("loop", [], ("<=", "y", "x"), [("set", "x", ("-", "x", "y"))], "x")
        add("loop_subtract", [fn("r", "xy", body)], call("r", x, y))

    # 11. gcd by subtraction, an if inside the loop
    for x, y in ((84, 36), (99, 2), (12, 18), (7, 7), (1071, 462),
                 (17, 13), (48, 18), (100, 10), (27, 15), (81, 27)):
        body = ("loop", [], ("!=", "x", "y"),
                [("if", ">", "x", "y", [("set", "x", ("-", "x", "y"))],
                  [("set", "y", ("-", "y", "x"))])], "x")
        add("loop_gcd", [fn("g", "xy", body)], call("g", x, y))

    # 12. an if inside a counted loop
    for n in range(16):
        body = ("loop", [("set", "u", 0), ("set", "v", 1)], ("<=", "v", "x"),
                [("if", "<=", "v", n // 2,
                  [("set", "u", ("+", "u", "v"))],
                  [("set", "u", ("+", "u", 1))]),
                 ("set", "v", ("+", "v", 1))], "u")
        add("loop_if_inside", [fn("h", "x", body)], call("h", n))
    return out


# ---- one-instruction mutants ----------------------------------------------
def b_imm(w):
    return ctrl._sx(((w >> 31) & 1) << 12 | ((w >> 7) & 1) << 11
                    | ((w >> 25) & 0x3F) << 5 | ((w >> 8) & 0xF) << 1, 13)


def j_imm(w):
    return ctrl._sx(((w >> 31) & 1) << 20 | ((w >> 21) & 0x3FF) << 1
                    | ((w >> 20) & 1) << 11 | ((w >> 12) & 0xFF) << 12, 21)


def patch(code, at, word):
    return code[:at] + word.to_bytes(4, "little") + code[at + 4:]


def mutants(functions, main):
    """-> [(name, code)] with exactly one instruction changed or removed."""
    items = ctrl.compile_items(functions, main).items
    code = ctrl.resolve(items)[0]
    out = []
    for k, (block, ins) in enumerate(items):
        if block == "label":
            continue
        at = 4 * sum(1 for b, _ in items[:k] if b != "label")
        if ins[0] in ctrl.F3:
            i = ins[4]["index"] if len(ins) > 4 else int(block[-1])
            for cmp_ in CMPS:
                name, sw = ctrl.NEG[cmp_]
                a, b = ((ctrl.A[i + 1], ctrl.A[i]) if sw
                        else (ctrl.A[i], ctrl.A[i + 1]))
                if (name, a, b) == tuple(ins[:3]):
                    continue
                new = list(items)
                new[k] = (block, (name, a, b, ins[3],
                                  {"cmp": cmp_, "swapped": sw, "index": i}))
                out.append((f"cmp:{cmp_}", ctrl.resolve(new)[0]))
            imm = b_imm(int.from_bytes(code[at:at + 4], "little"))
            for delta in (-4, 4):
                try:
                    w = ctrl.enc_b(ins[0], ins[1], ins[2], imm + delta)
                except ctrl.ControlError:
                    continue
                out.append((f"branch{delta:+d}", patch(code, at, w)))
        if block in ("JF", "JB"):
            out.append((f"no_{block}", ctrl.resolve(items[:k] + items[k + 1:])[0]))
            imm = j_imm(int.from_bytes(code[at:at + 4], "little"))
            for delta in (-4, 4):
                try:
                    w = ctrl.enc_j("zero", imm + delta)
                except ctrl.ControlError:
                    continue
                out.append((f"{block}{delta:+d}", patch(code, at, w)))
        if ins[0] == "addi" and -2048 <= ins[3] < 2047:
            out.append(("addi+1", patch(code, at, ctrl.enc_i(ins[1], ins[2], ins[3] + 1))))
        if ins[0] in ("add", "sub"):
            other = "sub" if ins[0] == "add" else "add"
            out.append((f"{ins[0]}->{other}",
                        patch(code, at, ctrl.enc_r(other, ins[1], ins[2], ins[3]))))
        if ins[0] == "mul":
            out.append(("mul->add",
                        patch(code, at, ctrl.enc_r("add", ins[1], ins[2], ins[3]))))
    return out


def assemble_words(lines):
    """Assemble whole lines; objdump collapses the zero padding."""
    src = "_start:\n" + "  .space 8192, 0\n" + "".join("  " + x + "\n" for x in lines)
    return G.assembled_bytes(src, OBJDUMP)


def check_words(test, lines, words):
    got = assemble_words(lines)
    want = b"".join(w.to_bytes(4, "little") for w in words)
    test.assertEqual(len(got), len(want))
    bad = sum(got[k:k + 4] != want[k:k + 4] for k in range(0, len(want), 4))
    test.assertEqual(bad, 0)


PROGRAMS = make_programs()


def per_kind(programs, n):
    seen, out = {}, []
    for kind, fns, main in programs:
        if seen.get(kind, 0) < n:
            seen[kind] = seen.get(kind, 0) + 1
            out.append((kind, fns, main))
    return out


class EncoderTests(unittest.TestCase):
    @unittest.skipIf(OBJDUMP is None, "no riscv objdump")
    def test_branch_offsets(self):
        offsets = sorted(set(list(range(-4096, -4000, 2))
                             + list(range(-128, 129, 2))
                             + list(range(4000, 4096, 2))))
        lines, words = [], []
        for name in ("beq", "bne", "blt", "bge"):
            for a, b in (("a0", "a1"), ("a1", "a0"),
                         ("a1", "a2"), ("a2", "a1")):
                for d in offsets:
                    lines.append(f"{name} {a}, {b}, .{'+' if d >= 0 else ''}{d}")
                    words.append(ctrl.enc_b(name, a, b, d))
        check_words(self, lines, words)

    @unittest.skipIf(OBJDUMP is None, "no riscv objdump")
    def test_jal_back_jumps(self):
        offsets = sorted(set(list(range(-4096, 0, 64))
                             + [-4096, -4, -2, 0, 2, 4, 65534, -65536,
                                (1 << 20) - 2, -(1 << 20)]))
        lines = [f"jal x0, .{'+' if d >= 0 else ''}{d}" for d in offsets]
        check_words(self, lines, [ctrl.enc_j("zero", d) for d in offsets])

    def test_fixed_words(self):
        self.assertEqual(ctrl.encode(("ret",), 0, {}), 0x00008067)
        self.assertEqual(ctrl.enc_i("t0", "zero", 10).to_bytes(4, "little"),
                         G.LI_T0_10)
        self.assertEqual(ctrl.enc_i("a7", "zero", 93).to_bytes(4, "little"),
                         G.LI_A7_93)
        for i in range(3):
            for d in range(10):
                self.assertEqual(
                    ctrl.enc_i(ctrl.A[i], ctrl.A[i], d).to_bytes(4, "little"),
                    G.ADDI_REG[ctrl.A[i]][d])
            self.assertEqual(
                ctrl.enc_r("mul", ctrl.A[i], ctrl.A[i], "t0").to_bytes(4, "little"),
                G.MUL_REG_T0[ctrl.A[i]])
        for i, j in ((0, 1), (1, 2)):
            for op in "+-*":
                self.assertEqual(
                    ctrl.enc_r(ctrl.OPN[op], ctrl.A[i], ctrl.A[i], ctrl.A[j])
                    .to_bytes(4, "little"), G.OP_CODE[(i, j)][op])


class StraightLineTests(unittest.TestCase):
    def test_func2_rows_are_byte_identical(self):
        seen = 0
        with FUNC2_ROWS.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("task") != "func":
                    continue
                fns = F2.parse_functions(row["functions"])
                main = F2.parse_expr(row["expr"])
                got = ctrl.compile_program(fns, main)
                self.assertEqual(got["code"].hex(), row["code_hex"], row["id"])
                want = F.build(fns, main)
                for key in ("code", "entry_offset", "function_sizes", "calls"):
                    self.assertEqual(got[key], want[key], (row["id"], key))
                self.assertEqual(ctrl.value(fns, main), row["value"], row["id"])
                seen += 1
                if seen >= 200:
                    break
        self.assertEqual(seen, 200)


class GeneratedProgramTests(unittest.TestCase):
    def test_constructs_covered(self):
        kinds = {k for k, _, _ in PROGRAMS}
        required = {"cond_body", "cond_before_op", "cond_right_operand",
                    "cond_nested_arm", "cond_side_by_side", "cond_main_call",
                    "loop_sum", "loop_product", "loop_doubling",
                    "loop_subtract", "loop_gcd", "loop_if_inside"}
        self.assertLessEqual(required, kinds)
        self.assertGreaterEqual(len(PROGRAMS), 300)

    @unittest.skipIf(OBJDUMP is None, "no riscv objdump")
    def test_sample_programs_end_to_end(self):
        for kind, fns, main in per_kind(PROGRAMS, 4):
            with self.subTest(kind=kind, main=main):
                got = ctrl.compile_program(fns, main)
                code = got["code"]
                self.assertEqual(
                    G.assembled_bytes(ctrl.asm_program(fns, main), OBJDUMP), code)
                v, steps = ctrl.evaluate(fns, main)
                run = elf.run(elf.build(code))
                self.assertEqual(run.exit_value, v)
                self.assertEqual(run.returncode, v & 0xFF)
                emu = ctrl.emu_run(code, 20_000)
                self.assertEqual(emu, {"status": "exit", "value": v, "steps": steps})

    @unittest.skipIf(OBJDUMP is None, "no riscv objdump")
    def test_empty_else_statements(self):
        fns = [fn("f", "x", ("loop", [("set", "u", 0)], ("<", "u", "x"),
                             [("if", "<", "u", 3,
                               [("set", "u", ("+", "u", 1))], []),
                              ("set", "u", ("+", "u", 1))], "u"))]
        for n in (0, 2, 5):
            main = call("f", n)
            code = ctrl.compile_program(fns, main)["code"]
            self.assertEqual(
                G.assembled_bytes(ctrl.asm_program(fns, main), OBJDUMP), code)
            v, steps = ctrl.evaluate(fns, main)
            run = elf.run(elf.build(code))
            self.assertEqual(run.exit_value, v)
            self.assertEqual(ctrl.emu_run(code, 20_000),
                             {"status": "exit", "value": v, "steps": steps})

    def test_exit_values_negative_and_above_255(self):
        cases = [([fn("f", "x", ("-", "x", 10))], call("f", 3), -7, 249),
                 ([fn("f", "x", ("*", "x", 300))], call("f", 2), 600, 88)]
        for fns, main, want, byte in cases:
            code = ctrl.compile_program(fns, main)["code"]
            run = elf.run(elf.build(code))
            self.assertEqual(ctrl.value(fns, main), want)
            self.assertEqual(run.exit_value, want)       # signed 32 bits
            self.assertEqual(run.returncode, byte)       # unsigned byte


class LimitTests(unittest.TestCase):
    @staticmethod
    def counter(n):
        return ([fn("f", "x", ("loop", [("set", "u", 0)], ("<", "u", "x"),
                               [("set", "u", ("+", "u", 1))], "u"))],
                call("f", n))

    def test_iteration_limit(self):
        fns, main = self.counter(100)
        self.assertEqual(ctrl.value(fns, main), 100)
        fns, main = self.counter(101)
        with self.assertRaises(ctrl.IterationLimit):
            ctrl.value(fns, main)

    def test_step_limit(self):
        big = "u"
        for _ in range(40):
            big = ("+", big, 1)
        fns = [fn("f", "x", ("loop", [("set", "u", 0), ("set", "v", 0)],
                             ("<", "v", "x"),
                             [("set", "u", big), ("set", "v", ("+", "v", 1))],
                             "u"))]
        with self.assertRaises(ctrl.StepLimit):
            ctrl.value(fns, call("f", 40))

    def test_overflow(self):
        with self.assertRaises(ctrl.Int32Overflow):
            ctrl.value([], ("*", 50000, 50000))
        fns = [fn("f", "x", ("loop", [("set", "u", 2), ("set", "v", 0)],
                             ("<", "v", "x"),
                             [("set", "u", ("*", "u", "u")),
                              ("set", "v", ("+", "v", 1))], "u"))]
        with self.assertRaises(ctrl.Int32Overflow):
            ctrl.value(fns, call("f", 5))


class MutantTests(unittest.TestCase):
    def test_mutants_against_qemu(self):
        pool = []
        for _, fns, main in per_kind(PROGRAMS, 4):
            pool.extend(mutants(fns, main))
        picked = random.Random(7).sample(pool, min(120, len(pool)))
        bad, limits, limit_timeouts = [], 0, 0
        for name, code in picked:
            emu = ctrl.emu_run(code, 20_000)
            if emu["status"] == "limit":
                limits += 1
                q = elf.run(elf.build(code), timeout=0.2)
                if q.timed_out:
                    limit_timeouts += 1
                elif q.exit_value is not None:
                    bad.append((name, "limit but qemu exit", q.exit_value))
                continue
            q = elf.run(elf.build(code))
            if emu["status"] == "exit":
                ok = not q.timed_out and q.exit_value == emu["value"]
            else:
                ok = not q.timed_out and q.exit_value is None
            if not ok:
                bad.append((name, emu, q.exit_value, q.timed_out))
        self.assertEqual(bad, [])
        self.assertGreaterEqual(limits, 1)
        self.assertEqual(limit_timeouts, limits)


class TreeJsonTests(unittest.TestCase):
    def test_round_trip_every_construct(self):
        for kind, fns, main in per_kind(PROGRAMS, 3):
            with self.subTest(kind=kind):
                tree = ctrl.tree_to_json(fns, main)
                # JSON-compatible, tuples are lists, functions are objects.
                json.dumps(tree)
                self.assertIsInstance(tree["main"], (int, str, list))
                for f in tree["functions"]:
                    self.assertIsInstance(f["params"], list)
                    self.assertNotIsInstance(f["body"], tuple)
                got_fns, got_main = ctrl.tree_from_json(
                    json.loads(json.dumps(tree)))
                self.assertEqual(got_main, main)
                self.assertEqual(got_fns, fns)
                self.assertEqual(ctrl.compile_program(got_fns, got_main)["code"],
                                 ctrl.compile_program(fns, main)["code"])

    def test_accepts_pair_and_existing_tree(self):
        fns, main = per_kind(PROGRAMS, 1)[0][1:]
        tree = ctrl.tree_to_json(fns, main)
        self.assertEqual(ctrl.tree_to_json(tree), tree)
        self.assertEqual(ctrl.tree_to_json((fns, main)), tree)
        self.assertEqual(ctrl.tree_from_json(tree), (fns, main))
        self.assertEqual(ctrl.tree_from_json((tree["functions"], tree["main"])),
                         (fns, main))

    def test_statement_lists_stay_lists(self):
        fns = [fn("g", "xy", ("loop", [], ("!=", "x", "y"),
                              [("if", ">", "x", "y",
                                [("set", "x", ("-", "x", "y"))],
                                [("set", "y", ("-", "y", "x"))])], "x"))]
        tree = ctrl.tree_to_json(fns, call("g", 84, 36))
        body = tree["functions"][0]["body"]
        self.assertIsInstance(body[1], list)          # inits
        self.assertIsInstance(body[3], list)          # statements
        self.assertIsInstance(body[3][0], list)       # one if statement
        self.assertIsInstance(body[3][0][4], list)    # then statements
        self.assertEqual(ctrl.tree_from_json(tree), (fns, call("g", 84, 36)))


if __name__ == "__main__":
    unittest.main(verbosity=2)