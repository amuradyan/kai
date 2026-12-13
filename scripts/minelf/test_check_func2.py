#!/usr/bin/env python3
"""Small hand-made rows that make the independent checks fail when they should."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
import check_func_dataset as C  # noqa: E402
import check_func2_dataset as K  # noqa: E402

CAT = [s for s in K.catalogue() if K.trained_size(s)]
SPLIT = K.compute_split(CAT)
FIVE, FOUR = K.beyond_pools()
IDX = K.layout_index(CAT, FIVE, FOUR)


def parse_row(prompt):
    parsed = K.parse_prompt(prompt)
    if parsed is None:
        raise AssertionError(f"prompt does not parse: {prompt}")
    fns, main = parsed["functions"], parsed["main"]
    built = C.build(fns, main)
    return {"fns": fns, "main": main, "built": built, "calls": built["calls"],
            "skeleton": K.skeleton(main), "layout": K.layout(main)}


def make_row(prompt, split="train_140k", index=0, value=None):
    p = parse_row(prompt)
    if value is None:
        value = C.ev(p["main"], {}, {f["name"]: f for f in p["fns"]})
    return {"id": f"{split}-{index:06d}", "task": "func", "prompt": prompt,
            "value": value, "target_hex": elf.to_hex(elf.build(p["built"]["code"])),
            "code_hex": p["built"]["code"].hex()}, p


class CheckFailures(unittest.TestCase):
    def test_split_is_reproduced_and_a_tier_b_leak_is_caught(self):
        self.assertEqual((len(SPLIT["trained"]), len(SPLIT["tier_b"]),
                          len(SPLIT["middle"]), len(SPLIT["protected"])),
                         (320, 59, 16, 107))
        leaked = sorted(SPLIT["tier_b"])[0]
        leaks = K.split_leaks({0: {"skeleton": leaked}}, SPLIT)
        self.assertEqual(leaks["tier_b"], [leaked])
        self.assertIn(leaked, leaks["not_trained"])
        clean = sorted(SPLIT["trained"])[0]
        self.assertEqual(K.split_leaks({0: {"skeleton": clean}}, SPLIT)["tier_b"], [])

    def test_renamed_duplicate_within_a_file_is_caught(self):
        r1, p1 = make_row("Define f(x) as x + x. Compute f(3)")
        r2, p2 = make_row("Define g(x) as x + x. Compute g(3)", index=1)
        data = {"train_140k": [r1, r2]}
        parsed = {"train_140k": {0: p1, 1: p2}}
        within, across = K.unique_programs(data, parsed)
        self.assertEqual(len(within), 1)
        self.assertEqual(across, [])

    def test_renamed_duplicate_across_files_is_caught(self):
        r1, p1 = make_row("Define f(x) as x + x. Compute f(3)")
        r2, p2 = make_row("Define g(x) as x + x. Compute g(3)",
                          split="test_new_values")
        data = {"train_140k": [r1], "test_new_values": [r2]}
        parsed = {"train_140k": {0: p1}, "test_new_values": {0: p2}}
        _, across = K.unique_programs(data, parsed)
        self.assertEqual(len(across), 1)

    def test_wrong_size_field_is_caught(self):
        row, p = make_row("Define f(x) as x + x. Compute f(3)")
        blob = bytearray.fromhex(row["target_hex"])
        struct.pack_into("<Q", blob, 96, len(blob) + 8)
        struct.pack_into("<Q", blob, 104, len(blob) + 8)
        row["target_hex"] = blob.hex()
        facts, _, _ = K.read_target(row, p["fns"], p["main"], IDX)
        self.assertFalse(facts["size fields equal file length"])
        self.assertFalse(facts["target_hex is header plus our code"])
        self.assertTrue(facts["code_hex is our compilation of the prompt"])

    def test_wrong_value_is_caught_by_execution(self):
        row, _ = make_row("Define f(x) as x + x. Compute f(3)", value=999)
        target, got, rc = K._run_target((row["target_hex"], row["value"]))
        self.assertEqual(got, 6)
        self.assertNotEqual(got, row["value"])
        self.assertEqual(rc, 6)

    def test_use_frame_with_equals_is_split_at_the_definition_boundary(self):
        parsed = K.parse_prompt(
            "Let g(x) be 6 * x. Let f(x, y) be y + (y * x). "
            "f(f(g(96), 28), 92) + 2 = ?")
        self.assertIsNotNone(parsed)
        self.assertEqual(C.render(parsed["main"]), "f(f(g(96), 28), 92) + 2")
        self.assertEqual(parsed["phrasing"], 39)
        self.assertEqual(parsed["def_phrasing"], 42)
        self.assertEqual(parsed["style"], "symbols")

    def test_new_bodies_may_use_the_held_out_body_combinations(self):
        row, parsed = make_row(
            "Define f(x) as (x + 3) - 2. Compute f(3) + 2")
        facts = K.grammar_row_facts(row, parsed, "test_new_bodies")
        self.assertTrue(facts["body grammar: shapes, trained combinations, "
                               "literals, parameters, grid"])
        facts = K.grammar_row_facts(row, parsed, "train_140k")
        self.assertFalse(facts["body grammar: shapes, trained combinations, "
                                "literals, parameters, grid"])

    def test_paired_control_must_match_ops_and_length(self):
        held, hp = make_row("Define f(x) as x + x. Compute f(3) + 4")
        ctrl, cp = make_row("Define f(x) as x + x. Compute f(3) * 4",
                            split="test_control")
        for row, parsed in ((held, hp), (ctrl, cp)):
            row.update({
                "functions": K.function_records(parsed["fns"]),
                "n_calls": len(parsed["calls"]),
                "ops": C.main_ops(parsed["main"]),
                "form_class": "anchor1",
                "skeleton": K.skeleton(parsed["main"]),
                "control_of": held["id"],
                "control_matched": 2,
            })
        self.assertEqual(held["skeleton"], "F(n) o n")
        self.assertIn(held["skeleton"], SPLIT["trained"])
        self.assertIn("same definitions, call count and operations",
                      K.control_row_bad(held, ctrl, SPLIT))
        fixed = dict(ctrl, ops=held["ops"], target_hex=held["target_hex"])
        self.assertEqual(K.control_row_bad(held, fixed, SPLIT), [])
        wrong_flag = dict(fixed, control_matched=1)
        self.assertIn("control_matched length flag",
                      K.control_row_bad(held, wrong_flag, SPLIT))

    def test_machine_blocks_and_skeleton_are_read_back(self):
        row, p = make_row("Define f(x) as x + x. Define g(x, y) as y - x. "
                          "What is f(3) + g(4, 5)?")
        facts, _, got = K.read_target(row, p["fns"], p["main"], IDX)
        self.assertTrue(all(facts.values()), [k for k, v in facts.items() if not v])
        self.assertEqual(got, "F(n) o F(n, n)")
        self.assertEqual(facts["machine-code call count"], 2)

    def test_rule17_flags_a_trained_skeleton_with_the_same_material(self):
        row, p = make_row("Define f(x) as x + x. Compute f(2) + 3")
        trained_by_key = {}
        for sk in SPLIT["trained"]:
            s = next(s for s in CAT if s["skeleton"] == sk)
            trained_by_key.setdefault(
                (tuple(sorted(s["arities"])), s["lits"], s["ops"]), []).append(s)
        bad = K.rule17_bad([row], {0: p}, trained_by_key)
        self.assertEqual(bad, [row["id"]])

    def test_rules_14_to_16_flag_a_dropped_call(self):
        # Rule 14: the call replaced by its argument keeps the value.
        row, p = make_row("Define f(x) as x * x. Compute f(3 - 2) + 2")
        self.assertEqual(row["value"], 3)
        self.assertTrue(K.rules_14_16_bad(p["fns"], p["main"], row["value"]))
        # Rule 15: a two-argument call replaced by arg0 + arg1 keeps the value.
        row, p = make_row("Define f(x, y) as x + y. Compute f(2, 2)")
        self.assertEqual(row["value"], 4)
        self.assertTrue(K.rules_14_16_bad(p["fns"], p["main"], row["value"]))
        # Rule 16: a B argument replaced by one of its literals keeps the value.
        row, p = make_row("Define f(x) as x + x. Compute f(4 - 2)")
        self.assertEqual(row["value"], 4)
        self.assertTrue(K.rules_14_16_bad(p["fns"], p["main"], row["value"]))
        row2, p2 = make_row("Define f(x) as (x * 3) + 2. Compute f(2) + 3")
        self.assertFalse(K.rules_14_16_bad(p2["fns"], p2["main"], row2["value"]))

    def test_body_grammar_is_recomputed_from_the_prompt(self):
        row, p = make_row("Define f(x) as (x * 3) * 2. Define g(x, y) as y - x. "
                          "What is f(3) + g(4, 5)?")
        facts = K.grammar_row_facts(row, p, "train_140k")
        self.assertTrue(all(facts.values()), [k for k, v in facts.items() if not v])
        bad, q = make_row("Define f(x) as x + 1. Compute f(3)")
        facts = K.grammar_row_facts(bad, q, "train_140k")
        self.assertFalse(facts["body grammar: shapes, trained combinations, "
                                "literals, parameters, grid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)