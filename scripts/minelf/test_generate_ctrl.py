#!/usr/bin/env python3
"""Tests for generate_ctrl_dataset.py (the pilot generator).

Small, deterministic and CPU-only; the full pilot and its QEMU sweep are run
by the generator itself, not by this suite.
"""
import json
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctrl  # noqa: E402
import generate_ctrl_dataset as M  # noqa: E402
import generate_func_dataset as F  # noqa: E402


def tree_of(row):
    return ctrl.tree_from_json(json.loads(json.dumps(row["tree"])))


def check_row(test, row):
    """Compile/value/emulator/cap/tree checks for one generated row."""
    fns, main = tree_of(row)
    test.assertLessEqual(len(row["target_hex"]), M.CAP)
    test.assertEqual(ctrl.value(fns, main), row["value"])
    built = ctrl.compile_program(fns, main)
    test.assertEqual(built["code"].hex(), row["code_hex"])
    emu = ctrl.emu_run(built["code"], max_steps=20_000)
    test.assertEqual(emu, {"status": "exit", "value": row["value"],
                           "steps": row["steps"]})
    test.assertEqual(built["layout"], row["layout"])


class ReplayTests(unittest.TestCase):
    def test_replay_skeletons(self):
        names, by, split = M.choose_replay_skeletons()
        self.assertEqual(len(names), 20)
        self.assertEqual(len(set(names)), 20)
        self.assertTrue(set(names) <= split["trained"])
        self.assertEqual(sum(by[n]["calls"] == 1 for n in names), 16)
        self.assertEqual(sum(by[n]["calls"] == 2 for n in names), 4)

    def test_replay_rows_are_byte_identical_to_run2(self):
        wanted = {"L": 12, "expr": 12, "func": 12}
        seen = Counter()
        with M.FUNC2_TRAIN.open() as f:
            for line in f:
                source = json.loads(line)
                kind = ("func" if source.get("task") == "func" else
                        "L" if source.get("shape") == "L" else "expr")
                if seen[kind] >= wanted[kind]:
                    continue
                seen[kind] += 1
                row = M.replay_row(source, "func2/train_140k.jsonl")
                self.assertEqual(row["code_hex"], source["code_hex"])
                self.assertEqual(row["target_hex"], source["target_hex"])
                self.assertEqual(row["prompt"], source["prompt"])
                self.assertEqual(row["value"], source["value"])
                self.assertEqual(row["id"], source["id"])
                self.assertEqual(row["wording"], "formal")
                fns, main = tree_of(row)
                self.assertEqual(ctrl.value(fns, main), row["value"])
                if all(seen[k] >= wanted[k] for k in wanted):
                    break
        self.assertEqual(seen, Counter(wanted))


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.fn = {"name": "f", "params": ("x",),
                   "body": ("cond", "<", "x", 10, ("+", "x", 1), ("*", "x", 2))}
        self.main = ("call", "f", (4,))

    def test_seen_conditional_frames_and_words(self):
        seen = [M.cond_body_text(i, "<", "x", 10, ("+", "x", 1),
                                 ("*", "x", 2), words=True)
                for i in range(6)]
        self.assertEqual(len(set(seen)), 6)
        for text in seen:
            self.assertIn("is less than", text)
            self.assertIn("(x plus 1)", text)
            self.assertIn("(x times 2)", text)
        symbolic = M.cond_body_text(0, "==", "x", 10, 1, 2, words=False)
        self.assertIn("x == 10", symbolic)

    def test_held_out_frames_and_words(self):
        held = [M.cond_body_text(i, "<=", "x", 10, ("+", "x", 1),
                                 ("*", "x", 2), words=True, held=True)
                for i in range(3)]
        self.assertEqual(len(set(held)), 3)
        for text in held:
            self.assertIn("is no more than", text)
        self.assertIn("provided that", held[0])
        self.assertIn("in case", held[1])
        self.assertIn("unless", held[2])

    def test_loop_frames(self):
        le = M.loop_body_text("<=", ("*", "v", "v"), words=False)
        lt = M.loop_body_text("<", ("+", "v", 1), words=False)
        held = M.loop_body_text("<=", "v", words=False, held=True)
        self.assertIn("from 1 to x", le)
        self.assertIn("from 0 below x", lt)
        self.assertIn("the total of", held)
        self.assertIn("(i * i)", le)
        self.assertIn("(i + 1)", lt)


class IfElseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = M.ifelse_rows(12_000, M.SEED, split="test-if",
                                 id_prefix="test-if")

    def test_counts_comparisons_and_caps(self):
        self.assertEqual(len(self.rows), 12_000)
        self.assertEqual(Counter(r["comparison"] for r in self.rows),
                         {c: 2_000 for c in M.CMPS})
        for row in self.rows[::47]:
            check_row(self, row)

    def test_arm_balance_and_equality_per_comparison(self):
        for cmp_ in M.CMPS:
            rows = [r for r in self.rows if r["comparison"] == cmp_]
            one = [r for r in rows if r["n_calls"] == 1]
            two = [r for r in rows if r["n_calls"] == 2]
            self.assertEqual(len(one), 1_600)
            self.assertEqual(len(two), 400)
            arms = Counter(r["arm"] for r in one)
            if cmp_ in ("<", ">", "<=", ">="):
                self.assertEqual(arms["then"], arms["else"])
            evaluations = sum(r["n_calls"] for r in rows)
            equal = sum(int(r["equal_sides"]) for r in rows)
            self.assertEqual(evaluations, 2_400)
            self.assertEqual(equal, 480)  # 20% of evaluations
            for row in two:
                self.assertEqual(row["arm"], "both")
                self.assertEqual(set(row["call_arms"]), {"then", "else"})
        one_all = [r for r in self.rows if r["n_calls"] == 1]
        self.assertEqual(Counter(r["arm"] for r in one_all),
                         {"then": 4_800, "else": 4_800})

    def test_arm_pairs_are_trained_and_offsets_supported(self):
        for arity in (1, 2):
            forms = M.arm_forms(arity)
            pairs = {tuple(r["arm_forms"]) for r in self.rows
                     if r["arity"] == arity}
            held_names = {(forms[i][0], forms[j][0])
                          for i, j in M.HELD_ARM_PAIRS}
            self.assertFalse(pairs & held_names)
            for name, _ in forms:
                self.assertTrue(any(r["arity"] == arity and r["arm_forms"][0] == name
                                    for r in self.rows), (arity, name, "then"))
                self.assertTrue(any(r["arity"] == arity and r["arm_forms"][1] == name
                                    for r in self.rows), (arity, name, "else"))
        for field in ("branch_offsets", "skip_offsets"):
            counts = Counter(off for r in self.rows for off in r[field])
            self.assertTrue(counts)
            self.assertGreaterEqual(min(counts.values()), 100, (field, counts))

    def test_determinism(self):
        again = M.ifelse_rows(12_000, M.SEED, split="test-if",
                              id_prefix="test-if")
        self.assertEqual(json.dumps(again[123], sort_keys=True),
                         json.dumps(self.rows[123], sort_keys=True))
        other = M.ifelse_rows(60, M.SEED + 1, split="test-if",
                              id_prefix="test-if")
        self.assertNotEqual(other[0]["prompt"], self.rows[0]["prompt"])


class LoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = M.loop_rows(6_000, M.SEED, split="test-loop",
                                id_prefix="test-loop")
        cls.test = M.loop_rows(600, M.SEED, split="test_loop_values",
                               test=True)

    def test_train_trip_counts(self):
        trips = Counter(r["trips"] for r in self.train)
        self.assertEqual(trips[0], 1_200)
        self.assertEqual(trips[1], 1_200)
        for n in M.LOOP_NONRESERVED:
            self.assertEqual(trips[n], 450)
        for n in M.LOOP_RESERVED:
            self.assertNotIn(n, trips)
        self.assertEqual(sum(trips.values()), 6_000)
        for row in self.train[::113]:
            check_row(self, row)

    def test_loop_values_groups_and_reserved_counts(self):
        self.assertEqual(len(self.test), 600)
        groups = Counter(r["group"] for r in self.test)
        self.assertEqual(groups["n=0"], 50)
        self.assertEqual(groups["n=1"], 50)
        for n in M.LOOP_RESERVED:
            self.assertEqual(groups[f"reserved_{n}"], 50)
        self.assertEqual(groups["13-40"], 350)
        trips = Counter(r["trips"] for r in self.test)
        for n in range(13, 41):
            self.assertIn(n, trips)
        self.assertLessEqual(max(r["trips"] for r in self.test), 40)
        self.assertLessEqual(max(r["steps"] for r in self.test), 5_000)
        for row in self.test[::17]:
            check_row(self, row)

    def test_loop_forms_and_prompts(self):
        self.assertEqual({r["comparison"] for r in self.train}, {"<=", "<"})
        self.assertEqual({r["body_form"] for r in self.train},
                         {name for name, _ in M.LOOP_BODY_FORMS})
        for row in self.train[::251]:
            if row["comparison"] == "<=":
                self.assertIn("from 1 to x", row["prompt"])
            else:
                self.assertIn("from 0 below x", row["prompt"])
        held = [r for r in self.test if r["phrasing_tier"] == "held_out"]
        self.assertTrue(held)
        self.assertTrue(any("the total of" in r["prompt"] for r in held))


class TestFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = M.branch_pair_rows(500, M.SEED, "test_branch_pairs",
                                       held_every=3)
        cls.boundary = M.boundary_rows(200, M.SEED, "test_branch_boundary",
                                       held_every=3)
        cls.new_arms = M.branch_pair_rows(
            300, M.SEED, "test_branch_new_arms",
            arm_pairs=sorted(M.HELD_ARM_PAIRS))

    def test_pairs_are_opposite_and_one_literal_changes(self):
        self.assertEqual(len(self.pairs), 1_000)
        self.assertEqual(len({r["pair"] for r in self.pairs}), 500)
        for i in range(0, len(self.pairs), 2):
            a, b = self.pairs[i], self.pairs[i + 1]
            self.assertEqual(a["pair"], b["pair"])
            self.assertNotEqual(a["arm"], b["arm"])
            fa, ma = tree_of(a)
            fb, mb = tree_of(b)
            self.assertEqual(fa, fb)
            la, lb = M.tree_literals(ma), M.tree_literals(mb)
            self.assertEqual(len(la), len(lb))
            self.assertEqual(sum(x != y for x, y in zip(la, lb)), 1)
            check_row(self, a)
            check_row(self, b)

    def test_boundary_triples(self):
        self.assertEqual(len(self.boundary), 600)
        self.assertEqual(len({r["triple"] for r in self.boundary}), 200)
        for i in range(0, len(self.boundary), 3):
            group = self.boundary[i:i + 3]
            self.assertEqual([r["boundary_offset"] for r in group], [-1, 0, 1])
            self.assertEqual(len({r["triple"] for r in group}), 1)
            self.assertEqual(len({json.dumps(r["tree"]["functions"],
                                             sort_keys=True) for r in group}), 1)
            for row in group:
                check_row(self, row)

    def test_new_arms_are_held_out_pairs(self):
        self.assertEqual(len(self.new_arms), 600)
        for arity in (1, 2):
            forms = M.arm_forms(arity)
            held = {(forms[i][0], forms[j][0]) for i, j in M.HELD_ARM_PAIRS}
            got = {tuple(r["arm_forms"]) for r in self.new_arms
                   if r["arity"] == arity}
            self.assertTrue(got <= held)
            self.assertTrue(got)

    def test_held_out_formal_wordings_only_in_tests(self):
        train = M.ifelse_rows(600, M.SEED, split="held-check",
                              id_prefix="held-check")
        train += M.loop_rows(600, M.SEED, split="held-check-loop",
                             id_prefix="held-check-loop")
        for row in train:
            self.assertNotIn("provided that", row["prompt"])
            self.assertNotIn("in case", row["prompt"])
            self.assertNotIn("unless", row["prompt"])
            self.assertNotIn("is below", row["prompt"])
            self.assertNotIn("is no more than", row["prompt"])
        for rows in (self.pairs, self.boundary):
            self.assertTrue(any(r["phrasing_tier"] == "held_out" for r in rows))
            self.assertTrue(any("provided that" in r["prompt"] or
                                "in case" in r["prompt"] or
                                "unless" in r["prompt"] for r in rows))


class NaturalTwinTests(unittest.TestCase):
    class FakeProse:
        @staticmethod
        def render(functions, main, rng, family=None, info=None):
            return f"natural {rng.randrange(10**9)}"

    class StubProse:
        @staticmethod
        def render(functions, main, rng, family=None, info=None):
            raise NotImplementedError

    def setUp(self):
        self.rows = M.branch_pair_rows(10, M.SEED, "twin-test")

    def test_twins_share_program_and_pair(self):
        out, stats = M.add_natural_twins(self.rows, M.SEED, self.FakeProse,
                                         n_groups=3)
        self.assertTrue(stats["available"])
        self.assertEqual(stats["twins"], 6)
        twins = [r for r in out if r["wording"] == "natural"]
        self.assertEqual(len(twins), 6)
        for twin in twins:
            original = next(r for r in self.rows if r["id"] == twin["natural_of"])
            self.assertEqual(twin["program_id"], original["program_id"])
            self.assertEqual(twin["pair"], original["pair"])
            self.assertEqual(twin["tree"], original["tree"])
            self.assertEqual(twin["natural_source"], "renderer")
            self.assertTrue(twin["prompt"].startswith("natural "))

    def test_stub_renderer_means_no_twins(self):
        out, stats = M.add_natural_twins(self.rows, M.SEED, self.StubProse)
        self.assertFalse(stats["available"])
        self.assertEqual(stats["twins"], 0)
        self.assertEqual(out, self.rows)


class ManifestTests(unittest.TestCase):
    def test_file_stats_and_flat_histogram(self):
        rows = M.ifelse_rows(60, M.SEED, split="manifest",
                             id_prefix="manifest")
        stats = M.file_stats(rows)
        for key in ("rows", "by_family", "by_wording", "by_comparison",
                    "by_arm", "by_target_hex_length", "by_trips",
                    "by_branch_offset", "by_skip_offset"):
            self.assertIn(key, stats)
        self.assertEqual(stats["rows"], 60)
        self.assertEqual(stats["by_wording"], {"formal": 60})
        flat = M.flat_hist(rows, "branch_offsets")
        self.assertEqual(sum(flat.values()), sum(
            len(r["branch_offsets"]) for r in rows))

    def test_full_mode_is_a_clear_stub(self):
        with self.assertRaises(NotImplementedError):
            M.build_full()


if __name__ == "__main__":
    unittest.main(verbosity=2)