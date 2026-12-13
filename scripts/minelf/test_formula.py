#!/usr/bin/env python3
"""Tests for formula.py: canonical render/parse round trips.

The main check is the brief's: parse(render_formal(tree)) == tree for 2,000
random interface trees, including conditionals, loops, set and if statements.
"""
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import formula  # noqa: E402

CMPS = ("<", ">", "<=", ">=", "==", "!=")
OPS = ("+", "-", "*")
VARS = ("x", "y", "u", "v")


def rand_expr(r, depth=0, variables=VARS, calls=("f", "g")):
    choices = ["int"]
    if variables:
        choices.append("var")
    if depth < 2:
        choices += ["op", "cond"]
    if calls:
        choices.append("call")
    kind = r.choice(choices)
    if kind == "int":
        return r.randrange(0, 100)
    if kind == "var":
        return r.choice(variables)
    if kind == "call":
        name = r.choice(calls)
        n = r.randrange(0, 3)
        return ("call", name, tuple(rand_expr(r, depth + 1, variables, ())
                                    for _ in range(n)))
    if kind == "cond":
        return ("cond", r.choice(CMPS),
                rand_expr(r, depth + 1, variables, ()),
                rand_expr(r, depth + 1, variables, ()),
                rand_expr(r, depth + 1, variables, ()),
                rand_expr(r, depth + 1, variables, ()))
    return (r.choice(OPS), rand_expr(r, depth + 1, variables, ()),
            rand_expr(r, depth + 1, variables, ()))


def rand_stmt(r, depth=0):
    if depth < 1 and r.random() < 0.4:
        return ("if", r.choice(CMPS),
                rand_expr(r, 1), rand_expr(r, 1),
                [rand_stmt(r, depth + 1) for _ in range(r.randrange(0, 3))],
                [rand_stmt(r, depth + 1) for _ in range(r.randrange(0, 3))])
    return ("set", r.choice(VARS), rand_expr(r))


def rand_loop(r):
    inits = [("set", "u", rand_expr(r, 1)),
             ("set", "v", rand_expr(r, 1))]
    stmts = [rand_stmt(r) for _ in range(r.randrange(0, 4))]
    return ("loop", inits, (r.choice(CMPS), rand_expr(r, 1), rand_expr(r, 1)),
            stmts, rand_expr(r, 1))


def rand_function(r, name):
    params = ("x",) if r.random() < 0.5 else ("x", "y")
    body = rand_loop(r) if r.random() < 0.5 else rand_expr(r)
    return {"name": name, "params": params, "body": body}


def rand_tree(r):
    functions = [rand_function(r, name)
                 for name in ("f", "g")[:r.randrange(0, 3)]]
    main = rand_expr(r, variables=(), calls=tuple(f["name"] for f in functions)
                     or ("f",))
    return functions, main


class FormulaRoundTrip(unittest.TestCase):
    def test_2000_random_trees(self):
        r = random.Random(20261213)
        for i in range(2000):
            tree = rand_tree(r)
            text = formula.render_formal(tree)
            got = formula.parse(text)
            self.assertEqual(got, tree, f"tree {i}\n{text}")

    def test_json_round_trip(self):
        r = random.Random(7)
        for _ in range(200):
            functions, main = rand_tree(r)
            obj = formula.tree_to_json(functions, main)
            self.assertEqual(formula.tree_from_json(obj), (functions, main))
            self.assertEqual(formula.parse(formula.render_formal(obj)),
                             (functions, main))


class HandExamples(unittest.TestCase):
    def test_conditional_and_calls(self):
        tree = ([{"name": "f", "params": ("x",),
                  "body": ("cond", "<", "x", 10, ("*", "x", 2),
                           ("-", "x", 3))}],
                ("call", "f", (4,)))
        text = formula.render_formal(tree)
        self.assertEqual(
            text,
            "def f(x) = (if x < 10 then (x * 2) otherwise (x - 3));\n"
            "main f(4)")
        self.assertEqual(formula.parse(text), tree)

    def test_loop_and_statements(self):
        body = ("loop",
                [("set", "u", 0), ("set", "v", 1)],
                ("<=", "v", "x"),
                [("set", "u", ("+", "u", ("*", "v", "v"))),
                 ("if", "<", "v", 5,
                  [("set", "u", ("+", "u", "v"))], [])],
                "u")
        tree = ([{"name": "f", "params": ("x",), "body": body}],
                ("call", "f", (9,)))
        text = formula.render_formal(tree)
        self.assertIn("loop { set u = 0; set v = 1; } while v <= x do {",
                      text)
        self.assertIn("if v < 5 then { set u = (u + v); } otherwise {};", text)
        self.assertTrue(text.endswith(" } return u;\nmain f(9)"))
        self.assertEqual(formula.parse(text), tree)

    def test_whitespace_and_grouping(self):
        text = """
            def f(x, y) = ( x + (y * 2) ) ;
            main  f(1, 2) + 3
        """
        functions, main = formula.parse(text)
        self.assertEqual(functions[0]["body"], ("+", "x", ("*", "y", 2)))
        self.assertEqual(main, ("+", ("call", "f", (1, 2)), 3))

    def test_prototype_aliases_render_canonically(self):
        tree = ([{"name": "f", "params": ("x",),
                  "body": ("if", ("<", "x", 5), "x", 0)},
                 {"name": "g", "params": ("x",),
                  "body": ("loop", [("u", 0)], ("<", "u", "x"),
                           [("ifs", (">", "u", 0),
                             [("set", "u", ("-", "u", 1))], [])], "u")}],
                ("call", "f", (3,)))
        text = formula.render_formal(tree)
        self.assertIn("(if x < 5 then x otherwise 0)", text)
        self.assertIn("loop { set u = 0; } while u < x do { if u > 0 then "
                      "{ set u = (u - 1); } otherwise {}; } return u;", text)
        self.assertEqual(formula.parse(text), (
            [{"name": "f", "params": ("x",),
              "body": ("cond", "<", "x", 5, "x", 0)},
             {"name": "g", "params": ("x",),
              "body": ("loop", [("set", "u", 0)], ("<", "u", "x"),
                       [("if", ">", "u", 0,
                         [("set", "u", ("-", "u", 1))], [])], "u")}],
            ("call", "f", (3,))))

    def test_bad_formulas(self):
        bad = [
            "main (x + )",
            "main x < y",
            "def f(x) = x main f(1)",
            "def f(x) = (if x < 1 then x); main f(2)",
            "main f(1) trailing",
            "main (if x < 1 then x else y",
            "def f(x) = loop {} while x < 1 do {} return x",
            "main @",
        ]
        for text in bad:
            with self.assertRaises(formula.FormulaError, msg=text):
                formula.parse(text)


if __name__ == "__main__":
    unittest.main(verbosity=2)