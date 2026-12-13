#!/usr/bin/env python3
"""Unit tests for the func2 generator's own grammar, split, sampling and rules."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_dataset as D  # noqa: E402
import generate_expr_dataset as G  # noqa: E402
import generate_func_dataset as F  # noqa: E402
import generate_func2_dataset as M  # noqa: E402

ALL3, CAT, BY, FIVE_POOL, FOUR_POOL = M.build_universe()
SPLIT = M.compute_split(CAT, BY)
FORM_CLASS, DOSE_QUOTA, DOSE_QUOTAS = M.assign_doses(SPLIT, BY)
FIVE_SEL, FOUR_SEL = M.select_beyond(FIVE_POOL, FOUR_POOL)


class GrammarAndSplit(unittest.TestCase):
    def test_universe_and_split_counts(self):
        self.assertEqual((len(CAT), len(FIVE_POOL), len(FOUR_POOL)), (395, 899, 68))
        self.assertEqual((len(SPLIT["trained"]), len(SPLIT["tier_b"]),
                          len(SPLIT["middle"]), len(SPLIT["protected"]),
                          len(SPLIT["anchors"])), (320, 59, 16, 107, 56))
        self.assertEqual(Counter(BY[n]["calls"] for n in SPLIT["trained"]),
                         {1: 38, 2: 130, 3: 152})
        self.assertEqual(Counter(BY[n]["calls"] for n in SPLIT["tier_b"]),
                         {1: 5, 2: 24, 3: 30})
        self.assertTrue(SPLIT["protected"] <= SPLIT["trained"])
        self.assertFalse(SPLIT["middle"] & SPLIT["anchors"])

    def test_mirror_closure_of_tier_b(self):
        for name in SPLIT["tier_b"]:
            group = M.twin_closure({name}, BY)
            self.assertFalse(group & SPLIT["trained"], (name, group & SPLIT["trained"]))

    def test_anchor_classes_and_doses(self):
        self.assertEqual(Counter(FORM_CLASS.values()),
                         {"anchor1": 18, "anchor2": 10, "anchor3": 28,
                          "bulk": 204, "d100": 30, "d30": 30})
        self.assertEqual(DOSE_QUOTAS["d30"], {1: 2, 2: 14, 3: 14})
        for name, cls in FORM_CLASS.items():
            self.assertEqual(DOSE_QUOTA[name], M.CLASS_QUOTA[cls])
        self.assertEqual(sum(DOSE_QUOTA.values()), 109_300)

    def test_beyond_selection(self):
        self.assertEqual((len(FIVE_SEL), len(FOUR_SEL)), (150, 68))
        self.assertEqual(sum(M.is_p3(s) for s in FIVE_SEL), 8)
        self.assertTrue(all(s["calls"] == 4 and s["ops"] == 0 for s in FOUR_SEL))

    def test_layout_and_arities(self):
        s = BY["F(F(n o n))"]
        self.assertEqual(s["calls"], 2)
        self.assertEqual(s["ops"], 1)
        self.assertEqual(s["arities"], [1, 1])
        self.assertEqual(s["layout"][0], "T0")
        self.assertEqual(s["layout"][-2:], ["A7", "ECALL"])
        self.assertEqual(M.skeleton(M.parse_expr("f(g(2 + 3), 4)")), "F(F(n o n), n)")


class Sampling(unittest.TestCase):
    def test_samples_compile_for_every_class_and_beyond(self):
        picks = [sorted(n for n in SPLIT["trained"] if FORM_CLASS[n] == cls)[0]
                 for cls in M.CLASSES]
        picks += [FIVE_SEL[0]["skeleton"], FOUR_SEL[0]["skeleton"]]
        for name in picks:
            s = BY.get(name)
            if s is None:
                s = next(x for x in FIVE_SEL + FOUR_SEL if x["skeleton"] == name)
            r = D.rng(M.SEED, "unit", name)
            x = M.sample_program(r, s, "train")
            self.assertIsNotNone(x, name)
            fns, main = x
            self.assertIsNotNone(F.value(fns, main), name)
            built = F.build(fns, main)
            self.assertEqual(len(built["calls"]), s["calls"])
            row = M.make_func2_row("unit", 0, fns, main, s, "bulk", "trained", 200,
                                   41, 25, False)
            self.assertEqual(row["shape"], str(s["calls"]))
            self.assertEqual(row["skeleton"], s["skeleton"])
            self.assertEqual(row["n_calls"], s["calls"])
            self.assertEqual(row["pattern"],
                             "".join(str(c["position"]) for c in row["calls"]))
            self.assertEqual(row["name_needed"],
                             row["n_functions"] == 2 and len({
                                 len(fns[c["position"]]["params"]) for c in row["calls"]}) == 1)
            self.assertLessEqual(len(row["target_hex"]), 1000)

    def test_same_arity_pair_sampling(self):
        name = next(n for n in SPLIT["trained"]
                    if len(BY[n]["arities"]) >= 2 and len(set(BY[n]["arities"])) == 1)
        s = BY[name]
        seen = set()
        for k in range(40):
            fns = F.sample_functions(D.rng(M.SEED, "arity", k), 2, "train",
                                     arities=M.choose_arities(D.rng(M.SEED, "arity", k), s,
                                                              force_two_same=True))
            seen.add(tuple(len(f["params"]) for f in fns))
        self.assertEqual(seen, {(s["arities"][0], s["arities"][0])})

    def test_new_body_only_on_called_functions(self):
        shape, ops = "LN", "+-"
        self.assertIn(tuple(ops), G.HELD_OUT[shape])
        r = D.rng(M.SEED, "relax")
        fns = M.sample_functions_fixed(r, (1, 1), "train", shape, ops)
        self.assertIsNotNone(fns)
        called_body = fns[0]["body"]
        out = M.relax_uncalled_bodies(r, fns, (0,), "train")
        self.assertIsNotNone(out)
        self.assertEqual(out[0]["body"], called_body)
        self.assertIn(f"{out[0]['shape']}:{out[0]['ops']}", G.HELD_OUT_COMBO_NAMES)
        self.assertNotIn(f"{out[1]['shape']}:{out[1]['ops']}", G.HELD_OUT_COMBO_NAMES)
        self.assertNotEqual(F.signature(out[0]), F.signature(out[1]))

    def test_reserved_literals_in_test_mode(self):
        name = sorted(SPLIT["trained"])[0]
        s = BY[name]
        for k in range(20):
            x = M.sample_program(D.rng(M.SEED, "reserved", k), s, "test")
            self.assertIsNotNone(x)
            for v in F.literals(x[1]):
                if v >= 10:
                    self.assertTrue(F.reserved2(v))


class Controls(unittest.TestCase):
    def test_control_ops_keep_the_held_top_level_signs(self):
        tree = M.parse_expr("f(g(2 + 3)) * 4")
        self.assertEqual(M.top_ops(tree), ["*"])
        self.assertEqual(M.internal_ops(tree), ["+"])
        r = D.rng(M.SEED, "control-test")
        self.assertEqual(M.control_ops(tree, "*", ["-"], r), ["-", "*"])
        assigned = M.assign_control_ops(tree, "*", ["-"])
        self.assertEqual(F.text(assigned), "f(g(2 - 3)) * 4")
        # A different internal slot count still keeps the top-level signs.
        ops = M.control_ops(tree, "+", [], r)
        self.assertEqual(len(ops), 2)
        self.assertEqual(ops[-1], "+")

    def test_control_options_may_differ_in_internal_ops(self):
        held_s = {"calls": 2, "ops": 2}
        fns = [{"params": ("x",)}, {"params": ("x",)}]
        opts = M.control_skeleton_options(held_s, fns, FORM_CLASS, SPLIT, BY)
        self.assertTrue(opts)
        self.assertTrue(any(s["ops"] != held_s["ops"] for s in opts))


class EnvelopeAndRules(unittest.TestCase):
    def test_envelope_is_per_call_count_and_ordinal(self):
        rows = [
            {"task": "func", "n_calls": 1, "target_hex": "00" * 200,
             "entry_offset": 24, "calls": [{"offset": -40}]},
            {"task": "func", "n_calls": 2, "target_hex": "00" * 200,
             "entry_offset": 24, "calls": [{"offset": -40}, {"offset": -44}]},
        ]
        env = M.compute_envelope(rows * M.ENVELOPE_FLOOR)
        self.assertTrue(M.row_in_envelope(rows[0], env))
        self.assertTrue(M.row_in_envelope(rows[1], env))
        bad = dict(rows[1], calls=[{"offset": -40}, {"offset": -48}])
        self.assertFalse(M.row_in_envelope(bad, env))
        self.assertEqual(M.len_rows_for(rows[1], env), M.ENVELOPE_FLOOR)

    def test_collapse_rules_14_to_16(self):
        # Rule 14: a call replaced by one of its arguments.
        fns = [{"name": "f", "params": ("x", "y"),
                "body": M.parse_expr("x", body=True), "shape": "B", "ops": ""}]
        main = M.parse_expr("f(3, 4)")
        self.assertFalse(M.collapse_ok(fns, main, F.value(fns, main)))
        # Rule 15: a two-argument call replaced by arg0 + arg1 (or arg0 * arg1).
        fns = [{"name": "f", "params": ("x", "y"),
                "body": M.parse_expr("x + y", body=True), "shape": "B", "ops": "+"}]
        main = M.parse_expr("f(3, 4)")
        self.assertFalse(M.collapse_ok(fns, main, F.value(fns, main)))
        # Rule 16: a B argument replaced by one of its literals.
        fns = [{"name": "f", "params": ("x", "y"),
                "body": M.parse_expr("(x - x) + y", body=True), "shape": "LN", "ops": "-+"}]
        main = M.parse_expr("f(2 + 3, 4)")
        self.assertFalse(M.collapse_ok(fns, main, F.value(fns, main)))
        # A plain non-collapsing row.
        fns = [{"name": "f", "params": ("x", "y"),
                "body": M.parse_expr("x - y", body=True), "shape": "B", "ops": "-"}]
        main = M.parse_expr("f(8, 3) + 5")
        self.assertTrue(M.collapse_ok(fns, main, F.value(fns, main)))

    def test_rule17_rejects_trained_material_answer(self):
        split = SPLIT
        index = M.build_rule17_index(split, BY)
        fns = [{"name": "f", "params": ("x",), "body": M.parse_expr("x + x", body=True),
                "shape": "B", "ops": "+"}]
        # F(F(n)) is trained and returns the same value as F(n) + F(n) for x+x.
        main = M.parse_expr("f(3) + f(3)")
        self.assertFalse(M.rule17_ok(fns, main, F.value(fns, main), index))

    def test_novel_ngram(self):
        sets = M.trained_ngram_sets(SPLIT, BY)
        for name in SPLIT["trained"]:
            self.assertEqual(M.novel_ngram(BY[name], sets), 0)
        for name in SPLIT["middle"]:
            self.assertEqual(M.novel_ngram(BY[name], sets), 3)
        self.assertIn(M.novel_ngram(BY[sorted(SPLIT["tier_b"])[0]], sets), (0, 4, 5))

    def test_parse_round_trip(self):
        for text in ("f(2 + 3, g(4))", "(f(2) + 3) * g(4)", "f(g(f(2)))"):
            tree = M.parse_expr(text)
            self.assertEqual(F.text(tree), text)


if __name__ == "__main__":
    unittest.main()