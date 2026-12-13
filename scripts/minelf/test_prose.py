#!/usr/bin/env python3
"""Tests for prose.py: number words, depth gate, and 2,000 random trees.

The sanity check builds random trees in the tuple forms of ctrl.py and
checks that every rendering contains every literal (digits or words) and
every function name, and no phrase from the ambiguity catalogue.
"""
import random
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import formula as F  # noqa: E402
import prose  # noqa: E402

CMPS = ("<", ">", "<=", ">=", "==", "!=")
LITERALS = (0, 1, 2, 3, 4, 5, 7, 10, 16, 18, 42, 52, 99, 100, 105,
            999, 1000, 1001, 1200, 1000000, 10000000)


def fn(name, params, body):
    return {"name": name, "params": tuple(params), "body": body}


def call(name, *args):
    return ("call", name, tuple(args))


def random_expr(rng, variables, depth, callables=()):
    """A random expression; calls only when `callables` is non-empty."""
    leaves = [lambda: rng.choice(LITERALS)]
    if variables:
        leaves.append(lambda: rng.choice(variables))
    if depth <= 0 or rng.random() < 0.35:
        return rng.choice(leaves)()
    kinds = ["op", "cond"] + (["call"] if callables else [])
    kind = rng.choice(kinds)
    if kind == "op":
        return (rng.choice(prose.OPS), random_expr(rng, variables, depth - 1),
                random_expr(rng, variables, depth - 1))
    if kind == "cond":
        return ("cond", rng.choice(CMPS),
                random_expr(rng, variables, depth - 1),
                random_expr(rng, variables, depth - 1),
                random_expr(rng, variables, depth - 1),
                random_expr(rng, variables, depth - 1))
    name, arity = rng.choice(callables)
    return call(name, *(random_expr(rng, variables, depth - 1)
                        for _ in range(arity)))


def random_stmt(rng, variables, depth=1):
    if rng.random() < 0.55:
        return ("set", rng.choice(variables),
                random_expr(rng, variables, depth))
    then = [("set", rng.choice(variables),
             random_expr(rng, variables, depth)) for _ in range(rng.randrange(1, 3))]
    other = ([("set", rng.choice(variables),
               random_expr(rng, variables, depth))]
             if rng.random() < 0.7 else [])
    return ("if", rng.choice(CMPS), random_expr(rng, variables, depth),
            random_expr(rng, variables, depth), then, other)


def random_loop(rng, params):
    variables = tuple(dict.fromkeys(tuple(params) + ("u", "v")))
    inits = [("set", rng.choice(("u", "v")), random_expr(rng, variables, 1))
             for _ in range(rng.randrange(3))]
    stmts = [random_stmt(rng, variables) for _ in range(rng.randrange(1, 4))]
    return ("loop", inits,
            (rng.choice(CMPS), random_expr(rng, variables, 1),
             random_expr(rng, variables, 1)),
            stmts, random_expr(rng, variables, 1))


def random_tree(rng, allow_loop=True):
    """(functions, main) in the interface's forms, one or two functions."""
    n_funcs = rng.randrange(1, 3)
    functions = []
    callables = []
    for i in range(n_funcs):
        name = ("f", "g")[i]
        params = ("x",) if rng.random() < 0.5 else ("x", "y")
        callables.append((name, len(params)))
        if allow_loop and rng.random() < 0.35:
            body = random_loop(rng, params)
        else:
            body = random_expr(rng, tuple(params), 2)
        functions.append(fn(name, params, body))
    main = random_expr(rng, (), 2, callables)
    return functions, main


def literals_expr(e, out):
    if isinstance(e, int) and not isinstance(e, bool):
        out.append(e)
    elif isinstance(e, str):
        return
    elif e[0] == "call":
        for arg in e[2]:
            literals_expr(arg, out)
    elif e[0] in ("cond", "if"):
        _, left, right, then, other = prose.cond_parts(e)
        for part in (left, right, then, other):
            literals_expr(part, out)
    else:
        literals_expr(e[1], out)
        literals_expr(e[2], out)


def literals_stmt(s, out):
    parts = prose.stmt_parts(s)
    if parts[0] == "set":
        literals_expr(parts[2], out)
    else:
        _, _, left, right, then_stmts, else_stmts = parts
        literals_expr(left, out)
        literals_expr(right, out)
        for stmt in then_stmts + else_stmts:
            literals_stmt(stmt, out)


def tree_literals(functions, main):
    out = []
    for fn_ in functions:
        body = fn_["body"]
        if prose.is_loop(body):
            _, inits, cond, stmts, result = body
            for stmt in inits + stmts:
                literals_stmt(stmt, out)
            for part in cond[1:]:
                literals_expr(part, out)
            literals_expr(result, out)
        else:
            literals_expr(body, out)
    literals_expr(main, out)
    return out


def words_to_int(text):
    """Inverse of prose.number_words for the canonical test format."""
    values = {w: i for i, w in enumerate(prose._ONES)}
    values.update({w: 10 * i for i, w in enumerate(prose._TENS) if w})
    scales = {"thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
    sign = 1
    if text.startswith("minus "):
        sign, text = -1, text[6:]
    total = current = 0
    for token in text.replace("-", " ").split():
        if token in values:
            current += values[token]
        elif token == "hundred":
            current *= 100
        elif token in scales:
            total += current * scales[token]
            current = 0
        else:
            raise ValueError(f"bad number word: {token!r}")
    return sign * (total + current)


def literal_in(text, n):
    digits = re.search(rf"(?<![\w]){n}(?![\w])", text)
    words = re.search(rf"(?<![a-z]){re.escape(prose.number_words(n))}(?![a-z])",
                      text)
    return bool(digits or words)


def family_literal_in(text, n):
    """Natural speech may say "double" for 2, "once" for 1, and so on."""
    if literal_in(text, n):
        return True
    implicit = {1: ("once",), 2: ("twice", "double", "square"),
                3: ("triple",)}
    low = text.lower()
    return any(re.search(rf"\b{word}\b", low)
               for word in implicit.get(n, ()))


def family_render(functions, main, seed):
    """Render with a family: the detected one, or a forced fallback family."""
    detected, info = prose.detect_family(functions)
    family = detected
    if family is None:
        if any(prose.is_loop(f["body"]) for f in functions):
            family = "counted_sum"       # exercises the fallback path
        elif any(prose.is_cond(f["body"]) for f in functions):
            family = "if_else"
    text = prose.render(functions, main, random.Random(seed),
                        family=family, info=info)
    return family, detected, text


BOUNDARY_WORDS = {
    0: "zero", 1: "one", 9: "nine", 10: "ten", 11: "eleven", 19: "nineteen",
    20: "twenty", 21: "twenty-one", 42: "forty-two", 99: "ninety-nine",
    100: "one hundred", 101: "one hundred one", 105: "one hundred five",
    115: "one hundred fifteen", 999: "nine hundred ninety-nine",
    1000: "one thousand", 1001: "one thousand one",
    1010: "one thousand ten", 1100: "one thousand one hundred",
    1200: "one thousand two hundred", 10000: "ten thousand",
    100000: "one hundred thousand", 1000000: "one million",
    1000001: "one million one",
    1200105: "one million two hundred thousand one hundred five",
    10000000: "ten million",
}


class NumberWordsTest(unittest.TestCase):
    def test_boundaries(self):
        for n, expected in BOUNDARY_WORDS.items():
            self.assertEqual(prose.number_words(n), expected)

    def test_round_trip_zero_to_ten_million(self):
        values = list(range(0, 20001))
        values += list(BOUNDARY_WORDS)
        rng = random.Random(4711)
        values += [rng.randrange(0, 10_000_001) for _ in range(5000)]
        values += [10_000_000]
        for n in values:
            self.assertEqual(words_to_int(prose.number_words(n)), n)

    def test_no_commas_or_internal_and(self):
        for n in list(BOUNDARY_WORDS) + [1005, 1200000, 999999999]:
            text = prose.number_words(n)
            self.assertNotIn(",", text)
            self.assertNotIn(" and ", text)

    def test_negative_and_bad_input(self):
        self.assertEqual(prose.number_words(-42), "minus forty-two")
        with self.assertRaises(TypeError):
            prose.number_words(1.5)


class RendererTest(unittest.TestCase):
    def setUp(self):
        self.g = fn("g", ("x",), ("-", ("*", "x", 4), 3))
        self.f = fn("f", ("x", "y"), ("-", ("*", "y", "y"), "x"))
        self.main = call("f", ("-", 52, call("g", 16)), call("g", 18))

    def test_deterministic_given_seed(self):
        for seed in range(20):
            a = prose.render([self.g, self.f], self.main, random.Random(seed))
            b = prose.render([self.g, self.f], self.main, random.Random(seed))
            self.assertEqual(a, b)

    def test_varied_across_seeds(self):
        texts = {prose.render([self.g, self.f], self.main, random.Random(s))
                 for s in range(30)}
        self.assertGreater(len(texts), 5)

    def test_subtraction_order_is_explicit(self):
        ctx = prose.make_ctx()
        for seed in range(40):
            text = prose.op_text(("-", "x", 3), ctx, random.Random(seed))
            if "subtracting" in text:
                self.assertRegex(text, r"subtracting (three|3) from x")
            elif "minus" in text:
                self.assertRegex(text, r"x minus (three|3)")
            else:
                self.assertRegex(text, r"x decreased by (three|3)")
            self.assertNotIn("difference", text)

    def test_call_operand_cannot_absorb_an_operator(self):
        ctx = prose.make_ctx()
        trees = [("+", call("f", 1, 2), 3),
                 ("+", call("g", 1), 3),
                 ("*", call("g", 1), 3),
                 ("-", call("g", 1), 3)]
        for seed in range(40):
            for tree in trees:
                text = prose.op_text(tree, ctx, random.Random(seed))
                self.assertNotRegex(
                    text,
                    r"(f of 1 and 2|applying f to 1 and 2|g of 1|"
                    r"applying g to 1) (plus|minus|times|and|from) ")
        for seed in range(40):
            for op in ("+", "*"):
                text = prose.op_text((op, call("g", 1), 3), ctx,
                                     random.Random(seed))
                self.assertTrue("end quantity" in text
                                or "all of that" in text)

    def test_depth_gate(self):
        deep = ("+", ("*", ("-", "x", 1), 2), ("*", 3, 4))
        self.assertFalse(prose.prose_ok(deep))
        self.assertTrue(prose.prose_ok(("*", ("+", "x", 1), 2)))
        text = prose.render([], deep, random.Random(0))
        self.assertIn(F.render_expr(deep), text)

    def test_all_comparisons_render(self):
        for cmp_ in CMPS:
            body = ("cond", cmp_, "x", 3, ("+", "x", 1), ("-", "x", 2))
            text = prose.render([fn("f", ("x",), body)], call("f", 5),
                                random.Random(3))
            self.assertIn(prose.CMP_WORDS[cmp_], text)
            self.assertNotIn("less than", text)

    def test_loop_rendering_has_condition_and_steps(self):
        body = ("loop", [("set", "u", 0), ("set", "v", 1)], ("<=", "v", "x"),
                [("set", "u", ("+", "u", ("*", "v", "v"))),
                 ("set", "v", ("+", "v", 1))], "u")
        text = prose.render([fn("s", ("x",), body)], call("s", 9),
                            random.Random(5))
        self.assertTrue(any(w in text for w in ("while", "as long as")))
        self.assertTrue(any(w in text for w in ("repeat", "do this")))
        self.assertIn("u", text)
        self.assertIn("v", text)
        self.assertTrue(literal_in(text, 9))

    def test_gcd_if_statement(self):
        body = ("loop", [], ("!=", "x", "y"),
                [("if", ">", "x", "y", [("set", "x", ("-", "x", "y"))],
                  [("set", "y", ("-", "y", "x"))])], "x")
        text = prose.render([fn("g", ("x", "y"), body)], call("g", 84, 36),
                            random.Random(1))
        self.assertIn("otherwise", text)
        self.assertIn("is not", text)
        self.assertTrue(literal_in(text, 84))
        self.assertTrue(literal_in(text, 36))


class RandomTreeSanityTest(unittest.TestCase):
    def test_2000_random_trees(self):
        failures = []
        n_loops = n_conds = 0
        for i in range(2000):
            functions, main = random_tree(random.Random(10_000 + i))
            seed = 50_000 + i
            text = prose.render(functions, main, random.Random(seed))
            problems = []
            for n in tree_literals(functions, main):
                if not literal_in(text, n):
                    problems.append(f"missing literal {n}")
            for fn_ in functions:
                if not re.search(rf"\b{re.escape(fn_['name'])}\b", text):
                    problems.append(f"missing name {fn_['name']}")
                if prose.is_loop(fn_["body"]):
                    n_loops += 1
                elif prose.is_cond(fn_["body"]):
                    n_conds += 1
            low = text.lower()
            for phrase in prose.AMBIGUOUS_PHRASES:
                if phrase in low:
                    problems.append(f"ambiguous phrase {phrase!r}")
            if re.search(r"\bsubtract\b", low) or re.search(r"\bless\b", low):
                problems.append("bare subtract/less")
            if re.search(r"\brespectively\b", low):
                problems.append("respectively")
            if ",." in text or ".." in text:
                problems.append("bad punctuation")
            if not text.endswith((".", "?")):
                problems.append("no final punctuation")
            if i % 100 == 0:
                again = prose.render(functions, main, random.Random(seed))
                if again != text:
                    problems.append("not deterministic")
            if problems:
                failures.append((i, problems, text))
        self.assertGreater(n_loops, 100)
        self.assertGreater(n_conds, 50)
        self.assertEqual(
            [f[:2] for f in failures[:5]], [],
            f"{len(failures)} of 2000 renderings failed")

    def test_2000_random_trees_with_families(self):
        """The same trees through the family renderer and its fallbacks."""
        failures = []
        n_family = n_detected = 0
        for i in range(2000):
            functions, main = random_tree(random.Random(10_000 + i))
            seed = 150_000 + i
            family, detected, text = family_render(functions, main, seed)
            n_family += 1
            n_detected += detected is not None
            problems = []
            for n in tree_literals(functions, main):
                if not family_literal_in(text, n):
                    problems.append(f"missing literal {n}")
            low = text.lower()
            # "ten or less" is a deliberate natural comparison; the
            # catalogue's bare " less " is still excluded.
            scan = low.replace("or less ", "or less,")
            for phrase in prose.AMBIGUOUS_PHRASES:
                if phrase in scan:
                    problems.append(f"ambiguous phrase {phrase!r}")
            if re.search(r"\bsubtract\b", low) or re.search(
                    r"(?<!or )\bless\b", low):
                problems.append("bare subtract/less")
            if re.search(r"\brespectively\b", low):
                problems.append("respectively")
            if detected:
                for bad in (r"\bu\b", r"\bv\b", r"\bset\b", r"\breplace\b",
                            r"repeat the following while"):
                    if re.search(bad, low):
                        problems.append(f"family wording {bad}")
            if ",." in text or ".." in text:
                problems.append("bad punctuation")
            if not text.endswith((".", "?")):
                problems.append("no final punctuation")
            if i % 100 == 0:
                again = prose.render(functions, main, random.Random(seed),
                                     family=family,
                                     info=prose.detect_family(functions)[1])
                if again != text:
                    problems.append("not deterministic")
            if problems:
                failures.append((i, problems, text))
        self.assertEqual(n_family, 2000)
        self.assertGreater(n_detected, 0)
        self.assertEqual(
            [f[:2] for f in failures[:5]], [],
            f"{len(failures)} of 2000 family renderings failed")


class FamilyRenderingTest(unittest.TestCase):
    def cases(self):
        return [
            ("counted_sum", [fn("f", ("x",),
                ("loop", [("set", "u", 0), ("set", "v", 1)],
                 ("<=", "v", "x"),
                 [("set", "u", ("+", "u", ("*", 3, "v"))),
                  ("set", "v", ("+", "v", 1))], "u"))], call("f", 7)),
            ("counted_product", [fn("f", ("x",),
                ("loop", [("set", "u", 1), ("set", "v", 1)],
                 ("<=", "v", "x"),
                 [("set", "u", ("*", "u", "v")),
                  ("set", "v", ("+", "v", 1))], "u"))], call("f", 6)),
            ("repeat", [fn("f", ("x", "y"),
                ("loop", [("set", "u", 1), ("set", "v", 1)],
                 ("<=", "v", "y"),
                 [("set", "u", ("+", ("*", "u", 2), 1)),
                  ("set", "v", ("+", "v", 1))], "u"))],
             call("f", 0, 5)),
            ("doubling", [fn("f", ("x", "y"),
                ("loop", [("set", "u", "x")], ("<", "u", "y"),
                 [("set", "u", ("+", "u", "u"))], "u"))],
             call("f", 3, 100)),
            ("remainder", [fn("f", ("x", "y"),
                ("loop", [], (">=", "x", "y"),
                 [("set", "x", ("-", "x", "y"))], "x"))],
             call("f", 47, 6)),
            ("counting", [fn("f", ("x", "y"),
                ("loop", [("set", "u", "x"), ("set", "v", 0)],
                 (">=", "u", "y"),
                 [("set", "u", ("-", "u", "y")),
                  ("set", "v", ("+", "v", 1))], "v"))],
             call("f", 47, 6)),
            ("if_loop", [fn("f", ("x",),
                ("loop", [("set", "u", 0), ("set", "v", 1)],
                 ("<=", "v", "x"),
                 [("set", "u", ("+", "u", ("cond", "<", "v", 5, "v", 5))),
                  ("set", "v", ("+", "v", 1))], "u"))], call("f", 9)),
            ("gcd", [fn("g", ("x", "y"),
                ("loop", [], ("!=", "x", "y"),
                 [("if", ">", "x", "y", [("set", "x", ("-", "x", "y"))],
                   [("set", "y", ("-", "y", "x"))])], "x"))],
             call("g", 84, 36)),
        ]

    def test_detected_and_natural(self):
        for expected, functions, main in self.cases():
            family, info = prose.detect_family(functions)
            self.assertEqual(family, expected)
            for seed in range(20):
                text = prose.render(functions, main, random.Random(seed),
                                    family=family, info=info)
                low = text.lower()
                for bad in (r"\bu\b", r"\bv\b", r"\bset\b", r"\breplace\b",
                            "repeat the following while"):
                    self.assertNotRegex(low, bad)
                self.assertTrue(text.endswith((".", "?")))
                for n in tree_literals(functions, main):
                    if n in (0, 1) and expected != "if_else":
                        continue  # structural initialisers are implicit
                    self.assertTrue(family_literal_in(text, n),
                                    (expected, seed, n, text))

    def test_if_else_rule_and_comparisons(self):
        less = fn("f", ("x",), ("cond", "<", "x", 10, ("*", "x", 2),
                                ("-", "x", 3)))
        at_most = fn("f", ("x",), ("cond", "<=", "x", 10, ("*", "x", 2),
                                   ("-", "x", 3)))
        a = prose.render([less], call("f", 4), random.Random(0),
                         family="if_else", info={})
        b = prose.render([at_most], call("f", 4), random.Random(0),
                         family="if_else", info={})
        self.assertTrue("smaller than" in a or "under" in a)
        self.assertNotIn("or less", a)
        self.assertTrue("or less" in b or "at most" in b)
        self.assertNotIn("smaller than", b)
        self.assertNotIn("under", b)
        self.assertIn("double it", a)
        self.assertTrue("take away" in a or "take 3 away" in a)


# ---- the 40 samples for Kai --------------------------------------------------
def loop_samples():
    out = []
    out.append(("loop-sum", [fn("s", ("x",),
        ("loop", [("set", "u", 0), ("set", "v", 1)], ("<=", "v", "x"),
         [("set", "u", ("+", "u", ("*", "v", "v"))),
          ("set", "v", ("+", "v", 1))], "u"))], call("s", 7)))
    out.append(("loop-product", [fn("p", ("x",),
        ("loop", [("set", "u", 1), ("set", "v", 1)], ("<=", "v", "x"),
         [("set", "u", ("*", "u", "v")), ("set", "v", ("+", "v", 1))],
         "u"))], call("p", 6)))
    out.append(("loop-doubling", [fn("c", ("x", "y"),
        ("loop", [("set", "u", 0)], ("<", "x", "y"),
         [("set", "x", ("+", "x", "x")), ("set", "u", ("+", "u", 1))],
         "u"))], call("c", 3, 100)))
    out.append(("loop-remainder", [fn("r", ("x", "y"),
        ("loop", [], ("<=", "y", "x"),
         [("set", "x", ("-", "x", "y"))], "x"))], call("r", 47, 6)))
    out.append(("loop-counting", [fn("c", ("x", "y"),
        ("loop", [("set", "u", "x"), ("set", "v", 0)], (">=", "u", "y"),
         [("set", "u", ("-", "u", "y")), ("set", "v", ("+", "v", 1))],
         "v"))], call("c", 47, 6)))
    out.append(("loop-gcd", [fn("g", ("x", "y"),
        ("loop", [], ("!=", "x", "y"),
         [("if", ">", "x", "y", [("set", "x", ("-", "x", "y"))],
           [("set", "y", ("-", "y", "x"))])], "x"))], call("g", 84, 36)))
    out.append(("loop-if", [fn("h", ("x",),
        ("loop", [("set", "u", 0), ("set", "v", 1)], ("<=", "v", "x"),
         [("if", "<=", "v", 5, [("set", "u", ("+", "u", "v"))],
           [("set", "u", ("+", "u", 1))]),
          ("set", "v", ("+", "v", 1))], "u"))], call("h", 9)))
    out.append(("loop-repeat", [fn("r", ("x",),
        ("loop", [("set", "u", 0), ("set", "v", 0)], ("<", "v", 5),
         [("set", "u", ("+", "u", "x")), ("set", "v", ("+", "v", 1))],
         "u"))], call("r", 7)))
    return out


def sample_programs():
    """40 (label, functions, main) trees: straight, cond, loops, deep, mixed."""
    rng = random.Random(20261213)
    out = []
    for i in range(8):
        params = ("x",) if i % 2 == 0 else ("x", "y")
        body = random_expr(rng, params, 2)
        args = (52 - i,) if len(params) == 1 else (52 - i, 16 + i)
        out.append(("straight", [fn("f", params, body)], call("f", *args)))
    for i in range(8):
        params = ("x",) if i % 2 == 0 else ("x", "y")
        body = ("cond", CMPS[i % len(CMPS)], "x", 3 + i,
                random_expr(rng, params, 1), random_expr(rng, params, 1))
        args = (2 + i,) if len(params) == 1 else (2 + i, 8 + i)
        out.append(("cond", [fn("f", params, body)], call("f", *args)))
    out.extend(loop_samples())
    for i in range(8):
        fns = [fn("f", ("x",), random_expr(rng, ("x",), 2)),
               fn("g", ("x", "y"), random_expr(rng, ("x", "y"), 2))]
        main = call("f", call("g", random_expr(rng, (), 2),
                              random_expr(rng, (), 2)))
        out.append(("deep-main", fns, main))
    for i in range(8):
        functions, main = random_tree(rng)
        out.append(("mixed", functions, main))
    assert len(out) == 40
    return out


def write_samples(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Prose samples", "",
        "40 renderings from `prose.render`, with the formal tree for context.",
        "Generated by `test_prose.write_samples`.", "",
    ]
    for i, (label, functions, main) in enumerate(sample_programs(), 1):
        seed = 8000 + i
        text = prose.render(functions, main, random.Random(seed))
        formal = F.render_formal((functions, main))
        lines += [f"## {i}. {label} (seed {seed})", "", "Formal:", "```",
                  formal, "```", "", "Natural:", "", f"> {text}", ""]
    path.write_text("\n".join(lines))
    return path


if __name__ == "__main__":
    unittest.main()