#!/usr/bin/env python3
"""Controlled natural-language rendering of kai program trees.

`render(functions, main, rng)` turns the tuple trees of interface.md into a
short English request.  It is correct by construction, not by paraphrase:

* every operand slot is filled by a self-delimiting phrase; a compound
  arithmetic or conditional operand is wrapped in the two-sided marker
  "the quantity ..., end quantity" (amb.out.md section 4);
* subtraction always names its order ("A minus B", "subtract B from A",
  "A decreased by B"); the catalogue's ambiguous forms are never emitted;
* a depth gate sends a subtree with more than 3 operator/call nodes or call
  depth greater than 2 to the fully parenthesised formula of formula.py;
* numbers are written as digits or as number words without commas and
  without an internal "and", so they cannot be split into two arguments.

Everything is chosen through the caller's `random.Random`, so a seed gives a
fixed wording.  No model, network or GPU is used.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formula as F  # noqa: E402

OPS = ("+", "-", "*")
CMPS = ("<", ">", "<=", ">=", "==", "!=")
MAX_OPS = 3
MAX_CALL_DEPTH = 2

# Phrases from the ambiguity catalogue (amb.out.md section 3) that must never
# appear.  The tests scan every rendering for them.
AMBIGUOUS_PHRASES = (
    "the difference of",
    " less ",
    "less than",
    "respectively",
    "its input",
    "the sum of a and b and c",
    "the product of a and b plus c",
)

# ---- numbers -----------------------------------------------------------------
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty",
         "seventy", "eighty", "ninety")
_SCALES = ("", " thousand", " million", " billion")


def _under_hundred(n):
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def _under_thousand(n):
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_ONES[hundreds]} hundred")
    if rest:
        parts.append(_under_hundred(rest))
    return " ".join(parts)


def number_words(n):
    """Short-scale English for an integer, without commas or internal "and".

    0 -> "zero", 105 -> "one hundred five", 1,200,105 -> "one million two
    hundred thousand one hundred five", 10,000,000 -> "ten million".
    """
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"not an integer: {n!r}")
    if n < 0:
        return "minus " + number_words(-n)
    if n == 0:
        return "zero"
    if n < 1000:
        return _under_thousand(n)
    groups, rest, scale = [], n, 0
    while rest:
        rest, rem = divmod(rest, 1000)
        if rem:
            groups.append(_under_thousand(rem) + _SCALES[scale])
        scale += 1
        if scale >= len(_SCALES) and rest:
            raise ValueError(f"number too large for words: {n}")
    return " ".join(reversed(groups))


def number_text(n, rng):
    """Digits or words; digits never carry thousands separators."""
    if rng.randrange(2):
        return str(n)
    try:
        return number_words(n)
    except ValueError:
        return str(n)


# ---- tree helpers ------------------------------------------------------------
def is_int(e):
    return isinstance(e, int) and not isinstance(e, bool)


def is_var(e):
    return isinstance(e, str)


def is_call(e):
    return isinstance(e, tuple) and len(e) == 3 and e[0] == "call"


def is_cond(e):
    return (isinstance(e, tuple) and
            ((e[0] == "cond" and len(e) == 6)
             or (e[0] == "if" and len(e) == 4)))


def is_op(e):
    return isinstance(e, tuple) and len(e) == 3 and e[0] in OPS


def cond_parts(e):
    """(cmp, left, right, then, else) for either interface spelling."""
    if not is_cond(e):
        raise ValueError(f"not a conditional expression: {e!r}")
    if e[0] == "cond":
        return e[1], e[2], e[3], e[4], e[5]
    return e[1][0], e[1][1], e[1][2], e[2], e[3]


def ops_count(e):
    """Operator/call/conditional nodes, the research depth measure."""
    if is_int(e) or is_var(e):
        return 0
    if is_call(e):
        return 1 + sum(ops_count(a) for a in e[2])
    if is_cond(e):
        cmp_, left, right, then, other = cond_parts(e)
        return 1 + sum(ops_count(x) for x in (left, right, then, other))
    if is_op(e):
        return 1 + ops_count(e[1]) + ops_count(e[2])
    raise ValueError(f"bad expression: {e!r}")


def call_depth(e):
    if is_int(e) or is_var(e):
        return 0
    if is_call(e):
        return 1 + max((call_depth(a) for a in e[2]), default=0)
    if is_cond(e):
        cmp_, left, right, then, other = cond_parts(e)
        return max(call_depth(x) for x in (left, right, then, other))
    if is_op(e):
        return max(call_depth(e[1]), call_depth(e[2]))
    raise ValueError(f"bad expression: {e!r}")


def prose_ok(e):
    """The depth gate: prose only for shallow, not-too-nested subtrees."""
    return ops_count(e) <= MAX_OPS and call_depth(e) <= MAX_CALL_DEPTH


# ---- phrases -----------------------------------------------------------------
# A context says how parameters are named: "decl" uses x/y, "proc" uses
# "the first input"/"the second input" ("the input" at arity one), "loop"
# uses the bare home names x/y/u/v.
def make_ctx(params=(), mode="decl"):
    return {"params": tuple(params), "mode": mode}


def var_text(name, ctx):
    params, mode = ctx["params"], ctx["mode"]
    if mode == "it":
        return "it" if name == "u" else name
    if mode == "natural":
        if name not in params:
            return name
        if len(params) == 1:
            return "the number"
        return {params[0]: "the first number",
                params[1]: "the second number"}.get(name, name)
    if mode != "proc" or name not in params:
        return name
    if len(params) == 1:
        return "the input"
    return {params[0]: "the first input", params[1]: "the second input"}[name]


def natural_ctx(params=()):
    return {"params": tuple(params), "mode": "natural"}


# Natural comparison words.  "<" and "<=" stay distinct: "smaller than ten"
# is not "ten or less".  "less than" is avoided because the ambiguity
# catalogue bans it; the other phrases are everyday English.
NATURAL_CMP = {
    "<": ("is smaller than", "is under"),
    "<=": ("is at most", "is no more than"),
    ">": ("is more than", "is greater than"),
    ">=": ("is at least", "is no smaller than"),
    "==": ("is the same as", "is exactly"),
    "!=": ("is different from", "is not"),
}
SWAP_CMP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}


def op_depth(e):
    """Nesting of operator nodes only; calls are self-delimiting."""
    if is_int(e) or is_var(e):
        return 0
    if is_call(e):
        return max((op_depth(a) for a in e[2]), default=0)
    if is_cond(e):
        _, left, right, then, other = cond_parts(e)
        return max(op_depth(x) for x in (left, right, then, other))
    if is_op(e):
        return 1 + max(op_depth(e[1]), op_depth(e[2]))
    raise ValueError(f"bad expression: {e!r}")


def natural_condition(cmp_, left, right, ctx, rng):
    """A condition about parameters, literals and at most one compound side.

    Literal bounds get the everyday forms "ten or less" / "ten or more",
    which stay distinct from "smaller than ten" / "more than ten".
    """
    cmp_ = F._norm_cmp(cmp_)
    if is_int(left) and is_var(right):
        left, right = right, left
        cmp_ = SWAP_CMP[cmp_]
    if is_var(left):
        subject = var_text(left, ctx)
        if is_int(right):
            n = number_text(right, rng)
            if cmp_ == "<=":
                return f"{subject} " + rng.choice(
                    [f"is {n} or less", f"is at most {n}",
                     f"is no more than {n}"])
            if cmp_ == ">=":
                return f"{subject} " + rng.choice(
                    [f"is {n} or more", f"is at least {n}",
                     f"is no smaller than {n}"])
            return f"{subject} {rng.choice(NATURAL_CMP[cmp_])} {n}"
        if is_var(right):
            return (f"{subject} {rng.choice(NATURAL_CMP[cmp_])} "
                    f"{var_text(right, ctx)}")
        return (f"{subject} {rng.choice(NATURAL_CMP[cmp_])} "
                f"{natural_operand(right, ctx, rng)}")
    return (f"{natural_operand(left, ctx, rng)} "
            f"{rng.choice(NATURAL_CMP[cmp_])} "
            f"{natural_operand(right, ctx, rng)}")


def natural_expr(e, ctx, rng):
    """A noun phrase for an expression in natural mode."""
    if is_int(e):
        return number_text(e, rng)
    if is_var(e):
        return var_text(e, ctx)
    if is_call(e):
        if not prose_ok(e):
            return F.render_expr(e)
        return natural_call(e, ctx, rng)
    if is_cond(e):
        if not prose_ok(e):
            return F.render_expr(e)
        return natural_cond_expr(e, ctx, rng)
    if is_op(e):
        if not prose_ok(e):
            return F.render_expr(e)
        op = e[0]
        if op == "*" and is_var(e[1]) and e[1] == e[2]:
            a = var_text(e[1], ctx)
            return rng.choice([f"the square of {a}", f"{a} times {a}"])
        a, b = natural_operand(e[1], ctx, rng), natural_operand(e[2], ctx, rng)
        if op == "+":
            return rng.choice([f"{a} plus {b}", f"the sum of {a} and {b}",
                               f"{a} and {b} added together"])
        if op == "-":
            return rng.choice([f"{a} minus {b}",
                               f"the result of subtracting {b} from {a}",
                               f"{a} decreased by {b}"])
        return rng.choice([f"{a} times {b}", f"the product of {a} and {b}",
                           f"{a} multiplied by {b}"])
    raise ValueError(f"bad expression: {e!r}")


def natural_gerund(e, ctx, rng):
    """An operator phrase that can follow "the result of"."""
    if is_cond(e):
        cmp_, left, right, then, other = cond_parts(e)
        return (f"the rule that gives {natural_expr(then, ctx, rng)} if "
                f"{natural_condition(cmp_, left, right, ctx, rng)}, and "
                f"{natural_expr(other, ctx, rng)} otherwise")
    if not is_op(e):
        return natural_expr(e, ctx, rng)
    a, b = natural_operand(e[1], ctx, rng), natural_operand(e[2], ctx, rng)
    if e[0] == "+":
        return rng.choice([f"adding {a} and {b}", f"adding {a} to {b}"])
    if e[0] == "-":
        return f"subtracting {b} from {a}"
    return f"multiplying {a} by {b}"


def natural_operand(e, ctx, rng):
    """An operand that cannot absorb a neighbouring operator.

    Shallow compounds become "the result of ..."; deep ones fall back to
    the two-sided quantity marker, as the brief allows.
    """
    if is_int(e) or is_var(e):
        return natural_expr(e, ctx, rng)
    if is_call(e):
        if not prose_ok(e):
            return F.render_expr(e)
        return natural_call(e, ctx, rng, close=True)
    if not prose_ok(e):
        return F.render_expr(e)
    if is_cond(e):
        return natural_expr(e, ctx, rng)
    if op_depth(e) <= 2:
        return f"the result of {natural_gerund(e, ctx, rng)}"
    return q_text(natural_expr(e, ctx, rng), rng)


def natural_cond_expr(e, ctx, rng):
    cmp_, left, right, then, other = cond_parts(e)
    c = natural_condition(cmp_, left, right, ctx, rng)
    t, o = natural_expr(then, ctx, rng), natural_expr(other, ctx, rng)
    return rng.choice([
        f"the value that is {t} if {c}, and {o} otherwise",
        f"{t} if {c}, and {o} otherwise",
    ])


def natural_call(e, ctx, rng, name=None, named=True, close=False):
    """A call as a noun phrase; `named=False` allows "the rule".

    `close=True` adds "alone"/"together" so a following operator cannot be
    absorbed into the last argument.
    """
    _, fname, args = e
    args = tuple(args)
    if name is None and ctx.get("rule_name"):
        name = ctx["rule_name"]
        named = ctx.get("rule_named", True)
    label = name if named else None
    if len(args) == 1:
        a = natural_operand(args[0], ctx, rng)
        tail = " alone" if close else ""
        if label:
            return rng.choice([f"the result of applying {label} to {a}{tail}",
                               f"what {label} gives for {a}{tail}"])
        return rng.choice(
            [f"the result of applying the rule to {a}{tail}",
             f"what the rule gives for {a}{tail}"])
    if len(args) == 2 and all(is_int(a) or is_var(a) for a in args):
        a, b = natural_expr(args[0], ctx, rng), natural_expr(args[1], ctx, rng)
        tail = " together" if close else ""
        if label:
            return f"the result of applying {label} to {a} and {b}{tail}"
        return f"the result of applying the rule to {a} and {b}{tail}"
    parts = [f"the result of applying {label or 'the rule'} to "
             f"{len(args)} numbers"]
    for i, arg in enumerate(args):
        label_i = ("first", "second", "third", "fourth")[i] \
            if i < 4 else f"number {i + 1}"
        parts.append(f"the {label_i} is {natural_operand(arg, ctx, rng)}")
    return ": ".join([parts[0], "; ".join(parts[1:])])


def q_text(text, rng):
    if rng.randrange(2):
        return f"the quantity {text}, end quantity"
    return f"the quantity {text}, all of that"


def group_needed(e):
    """A prose arithmetic/conditional operand needs the two-sided marker.

    Calls, atoms and formula fallbacks are already self-delimiting.
    """
    return (is_op(e) or is_cond(e)) and prose_ok(e)


def slot(e, ctx, rng, follow="", group=False):
    """An operand in a template; `follow` is the literal text after it.

    `group=True` marks a compound operator/comparison operand, where the
    marker is what keeps the tree unambiguous.  A clause-final value (a set
    value, a result, a request) needs no marker.  A closing marker takes a
    comma only when a word follows, so it never runs into the next operand
    and never ends in ",.".
    """
    text = expr_text(e, ctx, rng)
    marked = is_cond(e) and prose_ok(e)
    if group and group_needed(e):
        marked = True
    elif group and is_call(e) and prose_ok(e):
        # A call at a phrase edge is self-delimiting, but a following word
        # could be absorbed into its last argument: "the sum of f of 1 and
        # 2 and 3" could be f(1, 2+3) or f(1,2)+3.  Close it explicitly.
        marked = follow.lstrip()[:1].isalpha()
    if marked:
        text = q_text(text, rng)
        if follow.lstrip()[:1].isalpha():
            text += ","
    return text


CMP_WORDS = {
    "<": "is below",
    ">": "is above",
    "<=": "is at most",
    ">=": "is at least",
    "==": "is",
    "!=": "is not",
}


def cond_clause(cmp_, left, right, ctx, rng):
    cmp_ = F._norm_cmp(cmp_)
    words = CMP_WORDS[cmp_]
    return (f"{slot(left, ctx, rng, ' ' + words + ' ', group=True)} {words} "
            f"{slot(right, ctx, rng, group=True)}")


def expr_text(e, ctx, rng):
    if is_int(e):
        return number_text(e, rng)
    if is_var(e):
        return var_text(e, ctx)
    if is_call(e):
        return call_text(e, ctx, rng)
    if is_cond(e):
        return cond_text(e, ctx, rng)
    if is_op(e):
        return op_text(e, ctx, rng)
    raise ValueError(f"bad expression: {e!r}")


def op_text(e, ctx, rng):
    if not prose_ok(e):
        return F.render_expr(e)
    op = e[0]
    if op == "*" and is_var(e[1]) and e[1] == e[2]:
        a = var_text(e[1], ctx)
        return rng.choice([f"the square of {a}", f"{a} times {a}",
                           f"the product of {a} and {a}"])
    follow_a = {"+": " plus ", "-": " minus ", "*": " times "}[op]
    a = slot(e[1], ctx, rng, follow_a, group=True)
    b = slot(e[2], ctx, rng, group=True)
    if op == "+":
        return rng.choice([
            f"{a} plus {b}",
            f"the sum of {slot(e[1], ctx, rng, ' and ', group=True)} and {b}",
            f"the result of adding "
            f"{slot(e[1], ctx, rng, ' and ', group=True)} and {b}",
        ])
    if op == "-":
        return rng.choice([
            f"{a} minus {b}",
            f"the result of subtracting "
            f"{slot(e[2], ctx, rng, ' from ', group=True)} "
            f"from {slot(e[1], ctx, rng, group=True)}",
            f"{a} decreased by {b}",
        ])
    return rng.choice([
        f"{a} times {b}",
        f"the product of {slot(e[1], ctx, rng, ' and ', group=True)} and {b}",
        f"{a} multiplied by {b}",
    ])


def cond_text(e, ctx, rng):
    if not prose_ok(e):
        return F.render_expr(e)
    cmp_, left, right, then, other = cond_parts(e)
    c = cond_clause(cmp_, left, right, ctx, rng)
    kind = rng.randrange(4)
    if kind == 0:
        t = slot(then, ctx, rng, "; otherwise ")
        o = slot(other, ctx, rng)
        return f"if {c}, then {t}; otherwise {o}"
    if kind == 1:
        t = slot(then, ctx, rng, " when ", group=True)
        o = slot(other, ctx, rng)
        return f"{t} when {c}, and {o} otherwise"
    if kind == 2:
        t = slot(then, ctx, rng, " if ", group=True)
        o = slot(other, ctx, rng)
        return f"the value is {t} if {c}, and {o} otherwise"
    t = slot(then, ctx, rng, "; otherwise ")
    o = slot(other, ctx, rng)
    return f"when {c}, {t}; otherwise, {o}"


def call_text(e, ctx, rng):
    if not prose_ok(e):
        return F.render_expr(e)
    _, name, args = e
    args = tuple(args)
    if len(args) == 1:
        a = slot(args[0], ctx, rng, group=True)
        if is_int(args[0]) or is_var(args[0]):
            return rng.choice([f"the result of applying {name} to {a}",
                               f"{name} of {a}"])
        return rng.choice([f"the result of applying {name} to {a}",
                           f"{name} applied to {a}"])
    if len(args) == 2:
        if all(is_int(a) or is_var(a) for a in args):
            return rng.choice([
                f"the result of applying {name} to "
                f"{slot(args[0], ctx, rng, ' and ', group=True)} "
                f"and {slot(args[1], ctx, rng, group=True)}",
                f"{name} of {slot(args[0], ctx, rng, ' and ', group=True)} "
                f"and {slot(args[1], ctx, rng, group=True)}",
            ])
        return rng.choice([
            f"the result of applying {name} to two inputs: the first is "
            f"{slot(args[0], ctx, rng, '; the second is ', group=True)}; "
            f"the second is {slot(args[1], ctx, rng, group=True)}",
            f"{name} with two inputs: the first is "
            f"{slot(args[0], ctx, rng, '; the second is ', group=True)}; "
            f"the second is {slot(args[1], ctx, rng, group=True)}",
        ])
    parts = [f"the result of applying {name} to {len(args)} inputs"]
    for i, arg in enumerate(args):
        label = ("first", "second", "third", "fourth")[i] \
            if i < 4 else f"number {i + 1}"
        parts.append(f"the {label} is {slot(arg, ctx, rng, group=True)}")
    return ": ".join([parts[0], "; ".join(parts[1:])])


# ---- rules and recipes --------------------------------------------------------
def _arm_number(e, ctx, rng):
    return number_text(e, rng) if is_int(e) else var_text(e, ctx)


def arm_action(e, ctx, rng):
    """An imperative for a conditional arm, or None when it is not simple.

    Patterns are deliberately limited to the arm shapes the generator uses;
    anything else is rendered as a value by the caller.
    """
    params = ctx["params"]
    if not is_op(e) or not prose_ok(e):
        return None
    op, a, b = e
    p0 = params[0] if params else None
    p1 = params[1] if len(params) > 1 else None
    # One parameter and a literal.
    if len(params) == 1:
        if op == "+" and is_var(a) and a == b == p0:
            return "double it"
        if is_var(a) and a == p0 and is_int(b):
            n = number_text(b, rng)
            if op == "+":
                return rng.choice([f"add {n}", f"add {n} to it"])
            if op == "-":
                return rng.choice([f"take away {n}",
                                   f"take {n} away from it"])
            if b == 2:
                return "double it"
            if b == 3:
                return "triple it"
            return f"multiply it by {n}"
        if is_int(a) and is_var(b) and b == p0:
            n = number_text(a, rng)
            if op == "+":
                return f"add {n}"
            if op == "-":
                return f"take it away from {n}"
            if a == 2:
                return "double it"
            if a == 3:
                return "triple it"
            return f"multiply it by {n}"
        if op == "*" and is_var(a) and a == b == p0:
            return "square it"
        # Two operations in a chain, e.g. x*2+3, x+2-3, (x+1)*2.
        if is_op(a) and is_int(b):
            inner = arm_action(a, ctx, rng)
            if inner:
                tail = {("+", "+"): f"add {number_text(b, rng)}",
                        ("+", "-"): f"take away {number_text(b, rng)}",
                        ("+", "*"): f"multiply by {number_text(b, rng)}",
                        ("-", "+"): f"add {number_text(b, rng)}",
                        ("-", "-"): f"take away {number_text(b, rng)}",
                        ("*", "+"): f"add {number_text(b, rng)}",
                        ("*", "-"): f"take away {number_text(b, rng)}",
                        ("*", "*"): f"multiply by {number_text(b, rng)}"}
                return f"{inner}, then {tail[(a[0], op)]}"
        return None
    # Two parameters.
    if len(params) == 2 and is_var(a) and is_var(b):
        if {a, b} == {p0, p1}:
            if op == "+":
                return rng.choice(["add them", "add the two numbers"])
            if op == "*":
                return rng.choice(["multiply them",
                                   "multiply the two numbers"])
            if a == p0:
                return "take the second away from the first"
            return "take the first away from the second"
    if len(params) == 2:
        # Common two-parameter arm shapes.
        if op == "+" and is_op(a) and is_int(b):
            inner = arm_action(a, ctx, rng)
            if inner:
                return f"{inner}, then add {number_text(b, rng)}"
        if op == "*" and is_op(a) and is_int(b):
            inner = arm_action(a, ctx, rng)
            if inner:
                return f"{inner}, then multiply by {number_text(b, rng)}"
        if op == "+" and is_var(a) and a == p0 and is_op(b) \
                and b[0] == "*" and is_var(b[1]) and b[1] == p1 and is_int(b[2]):
            return (f"multiply the second number by {number_text(b[2], rng)} "
                    f"and add it to the first")
        if op == "+" and is_op(a) and a[0] == "*" and is_var(a[1]) \
                and a[1] == p0 and is_int(a[2]) and is_var(b) and b == p1:
            return (f"multiply the first number by {number_text(a[2], rng)} "
                    f"and add the second")
        if op == "*" and is_var(a) and a == p0 and is_op(b) \
                and b[0] == "+" and is_var(b[1]) and b[1] == p1 \
                and is_int(b[2]):
            return (f"add {number_text(b[2], rng)} to the second number, "
                    f"then multiply the first by it")
        if op == "-" and is_var(a) and a == p0 and is_op(b) \
                and b[0] == "+" and is_var(b[1]) and b[1] == p1 \
                and is_int(b[2]):
            return (f"add {number_text(b[2], rng)} to the second number, "
                    f"then take it away from the first")
        if op == "-" and is_op(a) and a[0] == "+" and is_var(a[1]) \
                and a[1] == p0 and is_int(a[2]) and is_var(b) and b == p1:
            return (f"add {number_text(a[2], rng)} to the first number, "
                    f"then take away the second")
    return None


def rule_text(fn, rng):
    """A conditional function as an everyday rule, or None."""
    if not is_cond(fn["body"]):
        return None
    params = tuple(fn["params"])
    ctx = natural_ctx(params)
    cmp_, left, right, then, other = cond_parts(fn["body"])
    condition = natural_condition(cmp_, left, right, ctx, rng)
    then_action = arm_action(then, ctx, rng)
    other_action = arm_action(other, ctx, rng)
    if then_action is None:
        then_action = f"the answer is {natural_expr(then, ctx, rng)}"
    if other_action is None:
        other_action = f"the answer is {natural_expr(other, ctx, rng)}"
    subject = "a number" if len(params) == 1 else "two numbers"
    name = fn["name"]
    style = rng.randrange(4)
    if style == 0:
        head, named = f"Here's a rule for {subject}", False
    elif style == 1:
        head, named = f"Here's a rule for {subject}, called {name}", True
    elif style == 2:
        head, named = f"Call this rule {name}. It works on {subject}", True
    else:
        head, named = f"{name} is a rule for {subject}", True
    text = f"{head}: if {condition}, {then_action}; otherwise {other_action}."
    return {"text": text, "name": name, "named": named, "ctx": ctx,
            "params": params}


def apply_phrase(call, rule, rng):
    """The request to run a rule on arguments."""
    _, fname, args = call
    args = tuple(args)
    if rule and fname == rule["name"]:
        label = rule["name"] if rule["named"] else None
    else:
        label = fname
    if not args:
        return f"use {label}" if label else "use the rule"
    if len(args) == 1:
        a = natural_operand(args[0], rule["ctx"] if rule else natural_ctx(), rng)
        if label:
            return rng.choice([f"apply {label} to {a}",
                               f"work out {label} of {a}"])
        return rng.choice([f"apply it to {a}", f"take {a} through the rule",
                           f"now do that for {a}",
                           f"work out what the rule gives for {a}"])
    if all(is_int(a) or is_var(a) for a in args):
        a = natural_expr(args[0], rule["ctx"] if rule else natural_ctx(), rng)
        b = natural_expr(args[1], rule["ctx"] if rule else natural_ctx(), rng)
        if label:
            return f"apply {label} to {a} and {b}"
        return rng.choice([f"apply it to {a} and {b}",
                           f"take {a} and {b} through the rule"])
    ctx = rule["ctx"] if rule else natural_ctx()
    first = natural_operand(args[0], ctx, rng)
    second = natural_operand(args[1], ctx, rng)
    who = label or "the rule"
    return (f"apply {who} to two numbers: the first is {first}; "
            f"the second is {second}")


def contains_call(e):
    if is_call(e):
        return True
    if is_int(e) or is_var(e):
        return False
    if is_cond(e):
        _, left, right, then, other = cond_parts(e)
        return any(contains_call(x) for x in (left, right, then, other))
    if is_op(e):
        return contains_call(e[1]) or contains_call(e[2])
    return False


def recipe_steps(e, ctx, rng):
    """Linearise a one-call main into (start call, then operator steps)."""
    if is_call(e):
        return [("start", e)]
    if not is_op(e) or not prose_ok(e):
        return None
    a, b = e[1], e[2]
    a_call, b_call = contains_call(a), contains_call(b)
    if a_call and not b_call:
        steps = recipe_steps(a, ctx, rng)
        if steps:
            return steps + [(e[0], "L", b)]
    if b_call and not a_call:
        steps = recipe_steps(b, ctx, rng)
        if steps:
            return steps + [(e[0], "R", a)]
    return None


def cap(text):
    return text[:1].upper() + text[1:] if text else text


def recipe_parts(steps, ctx, rng):
    parts = []
    for op, side, operand in steps[1:]:
        b = natural_operand(operand, ctx, rng)
        if op == "+":
            parts.append(rng.choice([f"add {b}", f"add {b} to the result"]))
        elif op == "-":
            if side == "L":
                parts.append(f"take away {b}")
            else:
                parts.append(f"take the result away from {b}")
        else:
            parts.append(rng.choice([f"multiply by {b}",
                                     f"multiply the whole thing by {b}"]))
    return parts


def rule_ctx(rule):
    if not rule:
        return natural_ctx()
    ctx = dict(rule["ctx"])
    ctx["rule_name"] = rule["name"]
    ctx["rule_named"] = rule["named"]
    return ctx


def recipe_text(main, rule, rng):
    """A natural request for a main with at most one call, or None."""
    ctx = rule_ctx(rule)
    steps = recipe_steps(main, ctx, rng)
    if not steps:
        return None
    parts = [apply_phrase(steps[0][1], rule, rng)]
    parts += recipe_parts(steps, ctx, rng)
    style = rng.randrange(3)
    if style == 0:
        return cap(", ".join(parts)) + "."
    if style == 1:
        return cap(", then ".join(parts)) + "."
    return " ".join(cap(p) + "." for p in parts)


def natural_request(main, rule, rng):
    text = recipe_text(main, rule, rng)
    if text:
        return text
    ctx = rule_ctx(rule)
    return rng.choice([f"Work out {natural_expr(main, ctx, rng)}.",
                       f"What is {natural_expr(main, ctx, rng)}?"])


def render_if_else(fn, main, rng):
    rule = rule_text(fn, rng)
    if rule is None:
        return None
    return f"{rule['text']} {natural_request(main, rule, rng)}"
def stmt_parts(s):
    """(kind, ...) for set and if, accepting the prototype spellings."""
    if not isinstance(s, tuple) or not s:
        raise ValueError(f"bad statement: {s!r}")
    if s[0] == "set" and len(s) == 3:
        return ("set", s[1], s[2])
    if s[0] == "if" and len(s) == 6:
        return ("if", s[1], s[2], s[3], s[4], s[5])
    if s[0] in ("if", "ifs") and len(s) == 4:
        return ("if", s[1][0], s[1][1], s[1][2], s[2], s[3])
    if len(s) == 2 and isinstance(s[0], str):
        return ("set", s[0], s[1])
    raise ValueError(f"bad statement: {s!r}")


def stmts_text(stmts, ctx, rng):
    return "; then ".join(stmt_text(s, ctx, rng) for s in stmts)


def stmt_text(s, ctx, rng):
    parts = stmt_parts(s)
    if parts[0] == "set":
        _, var, value = parts
        e = slot(value, ctx, rng)
        return rng.choice([f"set {var} to {e}", f"replace {var} by {e}",
                           f"let {var} be {e}"])
    _, cmp_, left, right, then_stmts, else_stmts = parts
    c = cond_clause(cmp_, left, right, ctx, rng)
    then = stmts_text(then_stmts, ctx, rng) or "do nothing"
    if not else_stmts:
        return rng.choice([f"if {c}, then {then}", f"when {c}, {then}"])
    other = stmts_text(else_stmts, ctx, rng)
    return rng.choice([f"if {c}, then {then}; otherwise {other}",
                       f"when {c}, {then}; if not, {other}"])


def is_loop(body):
    return isinstance(body, tuple) and len(body) == 5 and body[0] == "loop"


def _init_sets(inits):
    out = {}
    for s in inits:
        parts = stmt_parts(s)
        if parts[0] != "set":
            return None
        out[parts[1]] = parts[2]
    return out


def _body_sets(stmts):
    out = []
    for s in stmts:
        parts = stmt_parts(s)
        if parts[0] != "set":
            return None
        out.append((parts[1], parts[2]))
    return out


def _contains_var(e, name):
    if is_var(e):
        return e == name
    if is_int(e):
        return False
    if is_call(e):
        return any(_contains_var(a, name) for a in e[2])
    if is_cond(e):
        _, left, right, then, other = cond_parts(e)
        return any(_contains_var(x, name) for x in (left, right, then, other))
    if is_op(e):
        return _contains_var(e[1], name) or _contains_var(e[2], name)
    return False


def _contains_cond(e):
    if is_cond(e):
        return True
    if is_int(e) or is_var(e):
        return False
    if is_call(e):
        return any(_contains_cond(a) for a in e[2])
    if is_op(e):
        return _contains_cond(e[1]) or _contains_cond(e[2])
    return False


def _counter_step(stmts, counter="v"):
    for s in stmts:
        parts = stmt_parts(s)
        if parts[0] == "set" and parts[1] == counter \
                and parts[2] == ("+", counter, 1):
            return True
    return False


def _other_set(stmts, counter="v"):
    for s in stmts:
        parts = stmt_parts(s)
        if parts[0] == "set" and parts[1] != counter:
            return parts[1], parts[2]
        if parts[0] == "if":
            return "if", s
    return None


def _counted(fn, product=False):
    """Counted sum/product shape -> info, else None."""
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or cond[0] not in ("<=", "<") or cond[1] != "v":
        return None
    init = _init_sets(inits)
    if init is None or init.get("v") not in (0, 1) or "u" not in init:
        return None
    if not _counter_step(stmts) or len(stmts) != 2:
        return None
    other = _other_set(stmts)
    if other is None or other[0] != "u" or result != "u":
        return None
    var, update = other
    want_op = "*" if product else "+"
    if not (is_op(update) and update[0] == want_op and update[1] == "u"):
        return None
    term = update[2]
    if _contains_var(term, "u") or _contains_cond(term):
        return None
    expected_u = 1 if product else 0
    expected_v = 1 if cond[0] == "<=" else 0
    if init["u"] != expected_u or init["v"] != expected_v:
        return None
    return {"term": term, "cmp": cond[0], "start": expected_v,
            "bound": cond[2]}


def _repeat(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or cond[0] not in ("<=", "<") or cond[1] != "v":
        return None
    init = _init_sets(inits)
    if init is None or "u" not in init or init.get("v") not in (0, 1):
        return None
    if not _counter_step(stmts) or len(stmts) != 2:
        return None
    other = _other_set(stmts)
    if other is None or other[0] != "u" or result != "u":
        return None
    update = other[1]
    if not _contains_var(update, "u") or _contains_var(update, "v"):
        return None
    expected_v = 1 if cond[0] == "<=" else 0
    if init["v"] != expected_v:
        return None
    return {"init": init["u"], "update": update, "count": cond[2],
            "cmp": cond[0]}


def _doubling(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or cond[0] not in ("<=", "<") or cond[1] != "u":
        return None
    init = _init_sets(inits)
    if init is None or set(init) != {"u"}:
        return None
    sets = _body_sets(stmts)
    if sets != [("u", ("+", "u", "u"))] or result != "u":
        return None
    return {"init": init["u"], "bound": cond[2], "cmp": cond[0]}


def _remainder(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or cond[0] != ">=":
        return None
    var = cond[1]
    if var not in ("x", "u"):
        return None
    init = _init_sets(inits)
    if init is None:
        return None
    if var == "x" and init:
        return None
    if var == "u" and init != {"u": "x"}:
        return None
    sets = _body_sets(stmts)
    if sets != [(var, ("-", var, cond[2]))] or result != var:
        return None
    return {"var": var, "start": "x", "amount": cond[2]}


def _counting(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or result != "v":
        return None
    init = _init_sets(inits)
    if init is None or init.get("v") != 0 or "u" not in init:
        return None
    sets = _body_sets(stmts)
    if sets is None or len(sets) != 2:
        return None
    updates = dict(sets)
    if updates.get("v") != ("+", "v", 1):
        return None
    if cond[0] == ">=" and cond[1] == "u" \
            and updates.get("u") == ("-", "u", cond[2]):
        return {"kind": "quotient", "start": init["u"], "amount": cond[2]}
    if cond[0] == "<" and cond[1] == "u" \
            and updates.get("u") == ("+", "u", "u"):
        return {"kind": "doublings", "start": init["u"], "bound": cond[2]}
    if cond[0] in (">", "!=") and cond[1] == "u" \
            and updates.get("u") == ("-", "u", 1):
        return {"kind": "countdown", "start": init["u"]}
    return None


def _if_loop(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if len(cond) != 3 or cond[0] not in ("<=", "<") or cond[1] != "v":
        return None
    init = _init_sets(inits)
    if init is None or init.get("u") != 0 or init.get("v") not in (0, 1):
        return None
    if not _counter_step(stmts) or result != "u":
        return None
    other = _other_set(stmts)
    if other is None:
        return None
    if other[0] == "u" and is_op(other[1]) and other[1][0] == "+" \
            and other[1][1] == "u" and is_cond(other[1][2]):
        inner = other[1][2]
        cmp_, left, right, then, other_expr = cond_parts(inner)
        return {"outer": cond[0], "bound": cond[2], "start": init["v"],
                "cmp": cmp_, "left": left, "right": right,
                "then": then, "else": other_expr, "form": "expr"}
    if other[0] == "if":
        parts = stmt_parts(other[1])
        _, cmp_, left, right, then_stmts, else_stmts = parts
        then_sets = _body_sets(then_stmts)
        else_sets = _body_sets(else_stmts)
        if then_sets and else_sets and len(then_sets) == len(else_sets) == 1 \
                and then_sets[0][0] == else_sets[0][0] == "u":
            then_value, else_value = then_sets[0][1], else_sets[0][1]
            # The statement form adds an amount to u; speak about the
            # amount, not about the accumulator.
            if is_op(then_value) and then_value[0] == "+" \
                    and then_value[1] == "u":
                then_value = then_value[2]
            if is_op(else_value) and else_value[0] == "+" \
                    and else_value[1] == "u":
                else_value = else_value[2]
            return {"outer": cond[0], "bound": cond[2],
                    "start": init["v"], "cmp": cmp_, "left": left,
                    "right": right, "then": then_value,
                    "else": else_value, "form": "stmt"}
    return None


def _gcd(fn):
    body = fn["body"]
    if not is_loop(body):
        return None
    _, inits, cond, stmts, result = body
    if inits or len(cond) != 3 or cond[0] != "!=" or result not in ("x", "y"):
        return None
    if {cond[1], cond[2]} != {"x", "y"} or len(stmts) != 1:
        return None
    parts = stmt_parts(stmts[0])
    if parts[0] != "if":
        return None
    _, cmp_, left, right, then_stmts, else_stmts = parts
    if cmp_ not in (">", "<") or {left, right} != {"x", "y"}:
        return None
    then_sets, else_sets = _body_sets(then_stmts), _body_sets(else_stmts)
    if not then_sets or not else_sets or len(then_sets) != 1 \
            or len(else_sets) != 1:
        return None
    return {"result": result, "cmp": cmp_}


LOOP_DETECTORS = (
    ("counted_sum", lambda fn: _counted(fn, product=False)),
    ("counted_product", lambda fn: _counted(fn, product=True)),
    ("repeat", _repeat),
    ("doubling", _doubling),
    ("remainder", _remainder),
    ("counting", _counting),
    ("if_loop", _if_loop),
    ("gcd", _gcd),
)


def detect_family(functions):
    """(family, info) for one recognisable function, else (None, None)."""
    if len(functions) != 1:
        return None, None
    fn = functions[0]
    if is_cond(fn["body"]):
        return "if_else", {}
    if not is_loop(fn["body"]):
        return None, None
    for family, detect in LOOP_DETECTORS:
        info = detect(fn)
        if info is not None:
            return family, info
    return None, None


def loop_procedure(body, ctx, rng):
    """The inside of a loop definition, without its final period."""
    _, inits, cond, stmts, result = body
    if len(cond) != 3:
        raise ValueError(f"bad loop condition: {cond!r}")
    init_bits = []
    for init in inits:
        parts = stmt_parts(init)
        if parts[0] != "set":
            init_bits.append(stmt_text(init, ctx, rng))
            continue
        _, var, value = parts
        e = slot(value, ctx, rng)
        init_bits.append(rng.choice([
            f"start with {var} equal to {e}",
            f"let {var} be {e}",
            f"begin with {var} as {e}",
        ]))
    c = cond_clause(cond[0], cond[1], cond[2], ctx, rng)
    body_text = stmts_text(stmts, ctx, rng) or "leave everything as it is"
    r = slot(result, ctx, rng)
    result_text = rng.choice([f"the result is {r}", f"give {r}",
                              f"the answer is {r}"])
    head = ", and ".join(init_bits)
    frame = rng.randrange(3)
    if frame == 0:
        loop = f"as long as {c}, repeat: {body_text}"
    elif frame == 1:
        loop = f"while {c}, do this: {body_text}"
    else:
        loop = f"repeat the following while {c}: {body_text}"
    return f"{head}; {loop}; {result_text}" if head else f"{loop}; {result_text}"


# ---- natural loop family renderings ------------------------------------------
def subst(e, env):
    if is_int(e):
        return e
    if is_var(e):
        return env.get(e, e)
    if is_call(e):
        return ("call", e[1], tuple(subst(a, env) for a in e[2]))
    if is_cond(e):
        cmp_, left, right, then, other = cond_parts(e)
        return ("cond", cmp_, subst(left, env), subst(right, env),
                subst(then, env), subst(other, env))
    if is_op(e):
        return (e[0], subst(e[1], env), subst(e[2], env))
    raise ValueError(f"bad expression: {e!r}")


def arg_env(fn, args):
    return dict(zip(tuple(fn["params"]), tuple(args or ())))


def _times(n, rng):
    if is_int(n):
        if n == 1:
            return "once"
        if n == 2:
            return "twice"
        return f"{number_text(n, rng)} times"
    return f"{natural_expr(n, natural_ctx(), rng)} times"


def range_text(start, bound, cmp_, ctx, rng):
    a, b = natural_expr(start, ctx, rng), natural_expr(bound, ctx, rng)
    if cmp_ == "<=":
        return rng.choice([f"from {a} to {b}", f"from {a} through {b}",
                           f"from {a} up to {b}"])
    return rng.choice([f"from {a} up to, but not including, {b}",
                       f"from {a} to just below {b}"])


def _term_phrase(term, counter, range_, ctx, rng):
    if is_var(term) and term == counter:
        return rng.choice([f"every whole number {range_}",
                           f"the numbers {range_}",
                           f"each number {range_}"])
    if is_op(term) and term[0] == "*":
        a, b = term[1], term[2]
        if is_var(a) and a == counter and is_var(b) and b == counter:
            return rng.choice([f"the square of every number {range_}",
                               f"the squares of the numbers {range_}"])
        k = b if is_var(a) and a == counter else a
        if is_int(k):
            return f"{number_text(k, rng)} times every number {range_}"
    if is_op(term) and term[0] == "+" and is_var(term[1]) \
            and term[1] == counter and is_int(term[2]):
        n = number_text(term[2], rng)
        return f"the numbers {range_}, each with {n} added"
    if is_op(term) and term[0] == "+" and is_var(term[1]) \
            and term[1] == counter:
        other = natural_expr(term[2], ctx, rng)
        return f"the numbers {range_}, each plus {other}"
    inner_ctx = {"params": (counter,), "mode": "natural"}
    return (f"the value of {natural_expr(term, inner_ctx, rng)} "
            f"for each number {range_}")


def _update_phrase(update, ctx, rng):
    u_ctx = {"params": ("u",), "mode": "it"}
    if is_op(update) and update[0] == "+" and is_op(update[1]) \
            and update[1][0] == "*" and update[1][1] == "u" \
            and is_int(update[1][2]) and is_int(update[2]):
        k_num, n_num = update[1][2], update[2]
        k, n = number_text(k_num, rng), number_text(n_num, rng)
        if k_num == 2:
            return f"double it and add {n}"
        return f"multiply it by {k} and add {n}"
    if is_op(update) and update[0] == "*" and update[1] == "u" \
            and is_int(update[2]):
        if update[2] == 2:
            return "double it"
        return f"multiply it by {number_text(update[2], rng)}"
    if update == ("+", "u", "u"):
        return "double it"
    if is_op(update) and update[0] == "+" and update[1] == "u":
        return f"add {natural_expr(update[2], ctx, rng)} to it"
    if is_op(update) and update[0] == "-" and update[1] == "u":
        return f"take {natural_expr(update[2], ctx, rng)} away from it"
    return f"make it {natural_expr(update, u_ctx, rng)}"


def counted_base(family, info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    bound = subst(info["bound"], env)
    term = subst(info["term"], env)
    range_ = range_text(info["start"], bound, info["cmp"], ctx, rng)
    phrase = _term_phrase(term, "v", range_, ctx, rng)
    if family == "counted_sum":
        return rng.choice([f"Add up {phrase}",
                           f"What do you get if you add up {phrase}?",
                           f"Work out the total of {phrase}"])
    if is_int(term):
        return (f"Start with one and multiply by {number_text(term, rng)} "
                f"once for each number {range_}")
    return rng.choice([f"Multiply together {phrase}",
                       f"What is the product of {phrase}?"])


def repeat_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    init = natural_expr(subst(info["init"], env), ctx, rng)
    count = _times(subst(info["count"], env), rng)
    update = _update_phrase(subst(info["update"], env), ctx, rng)
    return rng.choice([
        f"Start at {init} and {update}, {count} over",
        f"Begin with {init}. {cap(update)} {count}. "
        f"What do you end up with?",
        f"Start with {init}, {update} {count}, and give the result",
    ])


def doubling_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    init = natural_expr(subst(info["init"], env), ctx, rng)
    bound = natural_expr(subst(info["bound"], env), ctx, rng)
    if info["cmp"] == "<":
        return rng.choice([
            f"Keep doubling {init} until it is at least {bound}",
            f"Start at {init} and double it again and again while it is "
            f"below {bound}; what do you get?",
        ])
    return rng.choice([
        f"Keep doubling {init} until it is more than {bound}",
        f"Start at {init} and double it again and again while it is at "
        f"most {bound}; what do you get?",
    ])


def remainder_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    start = natural_expr(subst("x", env), ctx, rng)
    amount = natural_expr(subst(info["amount"], env), ctx, rng)
    return rng.choice([
        f"What is left if you take {amount} away from {start} as often as "
        f"you can?",
        f"Work out the remainder when {start} is divided by {amount}",
        f"Take {amount} away from {start} again and again until you cannot "
        f"go any further; what is left?",
    ])


def counting_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    start = natural_expr(subst(info["start"], env), ctx, rng)
    if info["kind"] == "quotient":
        amount = natural_expr(subst(info["amount"], env), ctx, rng)
        return rng.choice([
            f"How many times can you take {amount} from {start}?",
            f"Count how many times {amount} goes into {start}",
        ])
    if info["kind"] == "doublings":
        bound = natural_expr(subst(info["bound"], env), ctx, rng)
        return (f"How many doublings does it take to get from {start} to "
                f"at least {bound}?")
    return (f"How many steps does it take to count down from {start} to "
            f"zero?")
def short_condition(cmp_, right, rng):
    """A subject-less condition for "anything ..." phrasings."""
    if not is_int(right):
        return None
    n = number_text(right, rng)
    return {
        "<": rng.choice([f"below {n}", f"smaller than {n}"]),
        "<=": rng.choice([f"{n} or less", f"at most {n}"]),
        ">": rng.choice([f"over {n}", f"more than {n}"]),
        ">=": rng.choice([f"{n} or more", f"at least {n}"]),
        "==": f"the same as {n}",
        "!=": f"different from {n}",
    }[cmp_]


def if_loop_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    counter_ctx = {"params": ("v",), "mode": "natural"}
    bound = subst(info["bound"], env)
    range_ = range_text(info["start"], bound, info["outer"], ctx, rng)
    left, right = subst(info["left"], env), subst(info["right"], env)
    then = subst(info["then"], env)
    other = subst(info["else"], env)
    condition = natural_condition(info["cmp"], left, right, counter_ctx, rng)
    then_phrase = ("the number itself" if then == "v"
                   else natural_expr(then, counter_ctx, rng))
    other_phrase = ("the number itself" if other == "v"
                    else natural_expr(other, counter_ctx, rng))
    if info["form"] == "stmt":
        return rng.choice([
            f"As you add up each number {range_}, whenever {condition}, "
            f"use {then_phrase} instead of {other_phrase}",
            f"Add up the numbers {range_}; for each one, if {condition}, "
            f"use {then_phrase}, and otherwise {other_phrase}",
        ])
    short = short_condition(info["cmp"], right, rng) \
        if is_var(left) and left == "v" else None
    if short and is_int(then) and other == "v":
        return rng.choice([
            f"Add the numbers {range_}, but count anything {short} as "
            f"{number_text(then, rng)}",
            f"Add up the numbers {range_}, counting anything {short} as "
            f"{number_text(then, rng)}",
        ])
    pronoun_condition = condition.replace("the number", "it", 1)
    return rng.choice([
        f"Add up each number {range_}, using {then_phrase} when "
        f"{condition}, and {other_phrase} otherwise",
        f"Add up each number {range_}, using {then_phrase} while "
        f"{pronoun_condition}, and {other_phrase} otherwise",
        f"Add the numbers {range_}, but use {then_phrase} when "
        f"{condition}, and {other_phrase} otherwise",
    ])


def gcd_base(info, fn, args, rng):
    env = arg_env(fn, args)
    ctx = natural_ctx(tuple(fn["params"]))
    x = natural_expr(subst("x", env), ctx, rng)
    y = natural_expr(subst("y", env), ctx, rng)
    return rng.choice([
        f"Find the greatest common divisor of {x} and {y} by repeated "
        f"subtraction",
        f"Keep subtracting the smaller of {x} and {y} from the larger until "
        f"the two are equal; what is the result?",
        f"Work out the largest number that divides both {x} and {y}",
    ])


FAMILY_BASE = {
    "counted_sum": lambda info, fn, args, rng: counted_base(
        "counted_sum", info, fn, args, rng),
    "counted_product": lambda info, fn, args, rng: counted_base(
        "counted_product", info, fn, args, rng),
    "repeat": repeat_base,
    "doubling": doubling_base,
    "remainder": remainder_base,
    "counting": counting_base,
    "if_loop": if_loop_base,
    "gcd": gcd_base,
}


def family_loop_text(family, info, fn, main, rng):
    """The whole request for a recognised loop family, or None."""
    base_fn = FAMILY_BASE.get(family)
    if base_fn is None or not info:
        return None
    name = fn["name"]
    target = main if is_call(main) and main[1] == name else None
    if target is None:
        calls = []

        def collect(e):
            if is_call(e):
                calls.append(e)
            elif is_op(e):
                collect(e[1])
                collect(e[2])
            elif is_cond(e):
                _, left, right, then, other = cond_parts(e)
                for part in (left, right, then, other):
                    collect(part)
        collect(main)
        if len(calls) == 1 and calls[0][1] == name:
            target = calls[0]
    if target is None:
        return None
    base = base_fn(info, fn, target[2], rng)
    if base is None:
        return None
    if is_call(main) and main[1] == name:
        return base if base.endswith((".", "?")) else base + "."
    ctx = natural_ctx(tuple(fn["params"]))
    steps = recipe_steps(main, ctx, rng)
    if not steps:
        return None
    tail = recipe_parts(steps, ctx, rng)
    if not tail:
        return base if base.endswith((".", "?")) else base + "."
    tail_text = ", then ".join(tail)
    if base.endswith("?"):
        return f"First, {lower_first(base)} Then, {cap(tail_text)}."
    return rng.choice([
        f"{base}, then {tail_text}.",
        f"{base}. Then, {cap(tail_text)}.",
    ])


def linearize(e):
    """(start leaf, steps) for a shallow straight-line body, else None.

    Each step is (op, side, operand): side "L" means accumulator op operand,
    "R" means operand op accumulator.  Only a leaf may be the other operand,
    so the spoken order is always the tree order.
    """
    if is_int(e) or is_var(e):
        return e, []
    if not is_op(e):
        return None
    op, a, b = e
    a_leaf, b_leaf = is_int(a) or is_var(a), is_int(b) or is_var(b)
    if b_leaf and not a_leaf:
        inner = linearize(a)
        if inner:
            return inner[0], inner[1] + [(op, "L", b)]
    if a_leaf and not b_leaf:
        inner = linearize(b)
        if inner:
            return inner[0], inner[1] + [(op, "R", a)]
    if a_leaf and b_leaf:
        return a, [(op, "L", b)]
    return None


def procedural_steps(body, ctx, rng):
    """A step clause for a body with at most two operations, or None."""
    if not is_op(body) or ops_count(body) > 2:
        return None
    found = linearize(body)
    if not found:
        return None
    start, steps = found
    if not steps:
        return None
    clauses = []
    if is_int(start):
        clauses.append(f"starts with {number_text(start, rng)}")
        current = None
    else:
        current = var_text(start, ctx)
    for op, side, operand in steps:
        b = var_text(operand, ctx) if is_var(operand) else number_text(operand, rng)
        if current is None:
            a, ref = None, "the result"
        else:
            a, ref = current, current
        if side == "L":
            if op == "+":
                clause = f"adds {ref} to {b}"
            elif op == "-":
                clause = f"subtracts {b} from {ref}"
            else:
                if current is not None and b == current:
                    clause = f"squares {ref}"
                else:
                    clause = f"multiplies {ref} by {b}"
        else:
            if op == "+":
                clause = f"adds {b} to {ref}"
            elif op == "-":
                clause = f"subtracts {ref} from {b}"
            else:
                clause = f"multiplies {b} by {ref}"
        clauses.append(clause)
        current = None
    return ", then ".join(clauses)


def procedural_definition(fn, rng):
    """(sentence, clause) for a linearisable body, else None."""
    params = tuple(fn["params"])
    ctx = make_ctx(params, "proc")
    steps = procedural_steps(fn["body"], ctx, rng)
    if steps is None:
        return None
    name = fn["name"]
    if len(params) == 1:
        sentence = f"The operation {name} takes one input and {steps}."
        clause = steps
    elif len(params) == 2:
        sentence = f"The operation {name} takes two inputs and {steps}."
        clause = f"takes two inputs and {steps}"
    else:
        return None
    return sentence, clause


# ---- definitions, requests, whole renderings ---------------------------------
def param_list(params):
    if len(params) == 1:
        return params[0]
    return ", ".join(params[:-1]) + " and " + params[-1]


def definition_parts(fn, rng):
    """(standalone sentence, clause after "which we will call NAME, ")."""
    name, params, body = fn["name"], tuple(fn["params"]), fn["body"]
    if is_loop(body):
        proc = loop_procedure(body, make_ctx(params, "loop"), rng)
        head = f"{name} of {param_list(params)}" if params else name
        return (f"To compute {head}: {proc}.",
                f"works as follows: {proc}")
    if rng.randrange(2):
        proc = procedural_definition(fn, rng)
        if proc is not None:
            return proc
    ctx = make_ctx(params, "decl")
    b = expr_text(body, ctx, rng)
    call = f"{name}({', '.join(params)})" if params else name
    if is_cond(body):
        sentence = f"Take {call} to be the following: {b}."
        count = {0: "no inputs", 1: "one input",
                 2: "two inputs"}.get(len(params), f"{len(params)} inputs")
        clause = f"takes {count}"
        if params:
            clause += f", {param_list(params)}"
        return sentence, clause + f", and gives the following: {b}"
    if len(params) == 1:
        sentence = rng.choice([f"Take {call} to be {b}.",
                               f"Let {name} of {params[0]} be {b}."])
        clause = f"takes one input, {params[0]}, and gives {b}"
    elif len(params) == 2:
        sentence = rng.choice([f"Take {call} to be {b}.",
                               f"Let {name} of {params[0]} and {params[1]} "
                               f"be {b}."])
        clause = (f"takes two inputs, {params[0]} and {params[1]}, "
                  f"and gives {b}")
    else:
        sentence = f"Take {name} to be {b}."
        clause = f"is {b}"
    return sentence, clause


def request_text(main, rng):
    ctx = make_ctx()
    if is_call(main):
        _, name, args = main
        args = tuple(args)
        if len(args) == 2:
            a = slot(args[0], ctx, rng)
            b = slot(args[1], ctx, rng)
            return rng.choice([
                f"Now compute {name} with the following inputs: the first "
                f"input is {a}, and the second input is {b}.",
                f"Please compute {name} with these inputs: the first is "
                f"{a}; the second is {b}.",
                f"What is {call_text(main, ctx, rng)}?",
            ])
        if len(args) == 1:
            phrase = call_text(main, ctx, rng)
            return rng.choice([f"Now compute {phrase}.",
                               f"What is {phrase}?",
                               f"Please evaluate {phrase}."])
    e = expr_text(main, ctx, rng)
    if is_cond(main):
        return rng.choice([f"Compute the following: {e}.",
                           f"Work out the following: {e}."])
    return rng.choice([f"Compute {e}.", f"What is {e}?",
                       f"Please evaluate {e}.", f"Work out {e}."])


def lower_first(text):
    return text[:1].lower() + text[1:] if text else text


def render(functions, main, rng, family=None, info=None):
    """Render (functions, main) as one controlled-English request.

    `functions` is a list of {"name", "params", "body"} dicts and `main` an
    expression in the tuple form of interface.md.  Deterministic in `rng`.

    With `family`, the renderer speaks at the level of intent: a recognised
    loop family or an if/else rule gets an everyday wording.  `info` carries
    what the caller knows about the family (the counted term and bounds, for
    example).  Without a family, or when the family shape is not recognised,
    the controlled rendering below is used unchanged.
    """
    functions = list(functions)
    if family and len(functions) == 1:
        if family == "if_else":
            text = render_if_else(functions[0], main, rng)
            if text:
                return text
        elif family in FAMILY_BASE:
            text = family_loop_text(family, info or {}, functions[0], main, rng)
            if text:
                return text
    defs = [definition_parts(fn, rng) for fn in functions]
    request = request_text(main, rng)
    if not functions:
        return request
    if len(functions) == 1:
        name = functions[0]["name"]
        sentence, clause = defs[0]
        style = rng.randrange(3)
        if style == 0:
            return f"{sentence} {request}"
        if style == 1:
            return f"Consider the operation {name}, which {clause}. {request}"
        return f"{request} For this, {lower_first(sentence)}"
    if len(functions) > 2:
        sentences = " ".join(d[0] for d in defs)
        if rng.randrange(2):
            return f"Consider the following operations. {sentences} {request}"
        return (f"{request} The operations are defined as follows. "
                f"{sentences}")
    first, second = defs[0], defs[1]
    style = rng.randrange(3)
    if style == 0:
        return (
            f"Consider two operations. The first operation, which we will "
            f"call {functions[0]['name']}, {first[1]}. The second operation, "
            f"which we will call {functions[1]['name']}, {second[1]}. "
            f"{request}")
    if style == 1:
        return f"{first[0]} {second[0]} {request}"
    if len(functions) == 2:
        return (f"{request} The operations are defined as follows. "
                f"{first[0]} {second[0]}")
    rest = " ".join(d[0] for d in defs[2:])
    return (f"{request} The operations are defined as follows. "
            f"{first[0]} {second[0]} {rest}")