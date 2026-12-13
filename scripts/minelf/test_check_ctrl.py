#!/usr/bin/env python3
"""Tests for the independent ctrl-pilot checker (no ctrl/generator imports)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_ctrl_dataset as C  # noqa: E402
import elf  # noqa: E402

OLD5 = "9302a0001305000033055502130555009308d00573000000"
OLD_EXPR = ("9302a00013050000330555021305250093050000b385550293853500"
            "3305b5009308d00573000000")
IF_CODE = ("6f004005130305001305030093050000b385550293851500b385550293850500"
           "635eb5001305030093050000b3855502938515003305b5006f00800113050300"
           "93050000b3855502938525003305b502678000009302a0001305000033055502"
           "13054500eff01ffa9308d00573000000")
LOOP_CODE = ("6f0000061303050013050000130e0500130500003305550213051500"
             "930e050013850e009305030063c8a50213050e0093850e003305b500130e0500"
             "13850e0093050000b3855502938515003305b500930e05006ff0dffc13050e00"
             "678000009302a000130500003305550213053500eff05ff99308d00573000000")

IF_FN = [{"name": "f", "params": ["x"],
          "body": ["cond", "<", "x", 10, ["+", "x", 1], ["*", "x", 2]]}]
LOOP_FN = [{"name": "f", "params": ["x"],
            "body": ["loop", [["set", "u", 0], ["set", "v", 1]],
                     ["<=", "v", "x"],
                     [["set", "u", ["+", "u", "v"]],
                      ["set", "v", ["+", "v", 1]]], "u"]}]


def make_row(functions, main, prompt, row_id="t-0"):
    code = C.compile_full(functions, main)["code"]
    value, steps, _ = C.evaluate(functions, main)
    return {"id": row_id, "task": "ctrl", "prompt": prompt, "value": value,
            "target_hex": elf.to_hex(elf.build(code)), "code_hex": code.hex(),
            "steps": steps, "tree": {"functions": functions, "main": main},
            "wording": "formal", "program_id": "pid-" + row_id}


class CompilerTests(unittest.TestCase):
    def test_old_literal_and_expression(self):
        self.assertEqual(C.compile_old(5).hex(), OLD5)
        self.assertEqual(C.compile_old(["+", 2, 3]).hex(), OLD_EXPR)

    def test_if_bytes_match_reference(self):
        got = C.compile_full(IF_FN, ["call", "f", [4]])["code"]
        self.assertEqual(got.hex(), IF_CODE)

    def test_loop_bytes_match_reference(self):
        got = C.compile_full(LOOP_FN, ["call", "f", [3]])["code"]
        self.assertEqual(got.hex(), LOOP_CODE)

    def test_check_row_accepts_generated_row(self):
        row = make_row(IF_FN, ["call", "f", [4]],
                       "Define f(x) as (x + 1) if x < 10, otherwise (x * 2). "
                       "What is f(4)?")
        res = C.check_row(row)
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["parse"], "ok")

    def test_qemu_value(self):
        if not elf.qemu_available():
            self.skipTest("qemu-riscv64 not installed")
        code = C.compile_full(IF_FN, ["call", "f", [4]])["code"]
        run = elf.run(elf.build(code))
        self.assertEqual(run.exit_value, 5)
        self.assertFalse(run.timed_out)


class EvaluatorTests(unittest.TestCase):
    def test_if_values_and_steps(self):
        self.assertEqual(C.evaluate(IF_FN, ["call", "f", [4]])[:2], (5, 23))
        self.assertEqual(C.evaluate(IF_FN, ["call", "f", [20]])[0], 40)

    def test_loop_value_trips_steps(self):
        value, steps, stats = C.evaluate(LOOP_FN, ["call", "f", [3]])
        self.assertEqual((value, stats["trips"]), (6, 3))
        code = C.compile_full(LOOP_FN, ["call", "f", [3]])["code"]
        self.assertEqual(C.emu_run(code),
                         {"status": "exit", "value": 6, "steps": steps})

    def test_iteration_limit(self):
        with self.assertRaises(C.IterationLimit):
            C.evaluate(LOOP_FN, ["call", "f", [101]])

    def test_overflow(self):
        fn = [{"name": "f", "params": ["x"], "body": ["*", "x", "x"]}]
        with self.assertRaises(C.Int32Overflow):
            C.evaluate(fn, ["call", "f", [100000]])


class ParserTests(unittest.TestCase):
    def test_symbol_if(self):
        status, tree = C.parse_prompt({"prompt":
            "Define f(x) as (x + 1) if x < 10, otherwise (x * 2). "
            "What is f(4)?"})
        self.assertEqual(status, "ok")
        self.assertEqual(tree, {"functions": IF_FN,
                                "main": ["call", "f", [4]]})

    def test_word_if_and_main(self):
        status, tree = C.parse_prompt({"prompt":
            "Suppose f(x, y) = when y is less than 97, (x times y); "
            "otherwise ((x plus y) plus 1). What does 4 times "
            "(f(35, 98) plus 7) equal?"})
        self.assertEqual(status, "ok")
        self.assertEqual(tree["functions"][0]["body"],
                         ["cond", "<", "y", 97, ["*", "x", "y"],
                          ["+", ["+", "x", "y"], 1]])
        self.assertEqual(tree["main"],
                         ["*", 4, ["+", ["call", "f", [35, 98]], 7]])

    def test_loop_frames(self):
        for prompt, cmp_, start in (
            ("Define f(x) as the sum of (i plus 1) for i from 0 below x. "
             "What is f(9)?", "<", 0),
            ("When I write f(x), I mean the total of i as i goes from 1 to x. "
             "Build a program that outputs f(38)", "<=", 1),
        ):
            status, tree = C.parse_prompt({"prompt": prompt})
            self.assertEqual(status, "ok")
            body = tree["functions"][0]["body"]
            self.assertEqual(body[0], "loop")
            self.assertEqual(body[2], [cmp_, "v", "x"])
            self.assertEqual(body[1][1], ["set", "v", start])

    def test_old_expression_and_number(self):
        self.assertEqual(C.parse_prompt({"prompt":
            "A program computing (761 plus 27) times 32"}),
            ("ok", {"functions": [], "main": ["*", ["+", 761, 27], 32]}))
        self.assertEqual(C.parse_prompt({"prompt": "Exit with code 5492330"}),
                         ("ok", {"functions": [], "main": 5492330}))

    def test_held_unless_frame_swaps_arms(self):
        status, tree = C.parse_prompt({"prompt":
            "Say f(x) is (x * 2) unless x < 66, in which case (x + 1). "
            "Can you evaluate f(65)?"})
        self.assertEqual(status, "ok")
        self.assertEqual(tree["functions"][0]["body"],
                         ["cond", "<", "x", 66, ["+", "x", 1], ["*", "x", 2]])

    def test_unbracketed_two_operator_reading_fails(self):
        # Kai's 2026-12-13 bug: this must not silently mean x * (y + 1).
        status, tree = C.parse_prompt({"prompt":
            "Define f(x) as x times y plus 1. What is f(2)?"})
        self.assertEqual(status, "fail")
        self.assertIsNone(tree)
        status, _ = C.parse_prompt({"prompt":
            "Define f(x) as x * y + 1. What is f(2)?"})
        self.assertEqual(status, "fail")
        status, tree = C.parse_prompt({"prompt":
            "Define f(x) as (x times y) plus 1. What is f(2)?"})
        self.assertEqual(status, "ok")
        self.assertEqual(tree["functions"][0]["body"],
                         ["+", ["*", "x", "y"], 1])


class MutationTests(unittest.TestCase):
    def test_pair_catches_negation_but_not_boundary_comparison(self):
        rows = [make_row(IF_FN, ["call", "f", [9]], "p9", "p-0"),
                make_row(IF_FN, ["call", "f", [11]], "p11", "p-1")]
        for i, row in enumerate(rows):
            row.update({"pair": "pair-1", "pair_index": 7,
                        "arm": "then" if i == 0 else "else"})
        stats, uncaught, _ = C.mutation_test(
            {"test_branch_pairs": rows}, sample_rows=2)
        self.assertGreater(stats["non_equivalent"], 0)
        self.assertTrue(any(u["variant"] == "comparison <=" for u in uncaught))
        self.assertFalse(any(u["variant"] == "condition negated"
                             for u in uncaught))

    def test_skip_jump_falls_through_to_else(self):
        row = make_row(IF_FN, ["call", "f", [4]], "p", "p-0")
        tree = C._variant_tree(row, {"omit_jf": True})
        self.assertEqual(tree["functions"][0]["body"], ["*", "x", 2])
        self.assertEqual(C.evaluate(tree["functions"], tree["main"])[0], 8)


if __name__ == "__main__":
    unittest.main()