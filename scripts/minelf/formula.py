#!/usr/bin/env python3
"""The formula language the round-trip checker must answer in.

Canonical, unambiguous, and whitespace-insensitive.  A program is zero or
more function definitions followed by one `main` expression:

    def f(x) = (if x < 10 then (x * 2) otherwise (x - 3));
    def g(x, y) = loop { set u = x; } while u >= y do {
        if u > y then { set u = (u - y); } otherwise { set y = (y - u); };
    } return u;
    main g(84, 36)

Grammar (keywords are reserved):

    program  := { "def" NAME "(" [NAME {"," NAME}] ")" "=" body ";" } "main" expr
    body     := expr | loop
    loop     := "loop" block "while" cond "do" block "return" expr
    block    := "{" { stmt } "}"
    stmt     := "set" NAME "=" expr ";"
             | "if" cond "then" block [ "otherwise" block ] ";"
    cond     := expr CMP expr
    expr     := INT | NAME | NAME "(" [expr {"," expr}] ")"
             | "(" expr OP expr ")" | "(if" cond "then" expr "otherwise" expr ")"
    CMP      := "<" | ">" | "<=" | ">=" | "==" | "!="
    OP       := "+" | "-" | "*"

Parsed trees are the tuples of ctrl.py / interface.md.  `render_formal` is
the canonical renderer, so parse(render_formal(tree)) == tree.  JSON helpers
convert the row serialisation (lists) to tuples and back.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

OPS = ("+", "-", "*")
CMPS = ("<", ">", "<=", ">=", "==", "!=")
CMP_ALIASES = {"=": "=="}
KEYWORDS = frozenset({
    "def", "main", "loop", "while", "do", "return", "set", "if", "then",
    "else", "otherwise",
})


class FormulaError(ValueError):
    """The text is not a formula of this grammar."""


# ---- tokenizer ---------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<int>[0-9]+)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>==|!=|<=|>=|[-+*()<>=,;{}]))")


class Token:
    __slots__ = ("kind", "value", "pos")

    def __init__(self, kind, value, pos):
        self.kind, self.value, self.pos = kind, value, pos

    def __repr__(self):
        return f"Token({self.kind!r}, {self.value!r}, {self.pos})"


def tokenize(text):
    tokens, pos, n = [], 0, len(text)
    while pos < n:
        m = _TOKEN_RE.match(text, pos)
        if not m:
            if text[pos:].strip() == "":
                break
            raise FormulaError(f"bad character at {pos}: {text[pos]!r}")
        pos = m.end()
        if m.lastgroup == "int":
            tokens.append(Token("int", int(m.group("int")), m.start()))
        elif m.lastgroup == "name":
            tokens.append(Token("name", m.group("name"), m.start()))
        else:
            tokens.append(Token("op", m.group("op"), m.start()))
    tokens.append(Token("eof", "<eof>", n))
    return tokens


# ---- parser ------------------------------------------------------------------
class Parser:
    def __init__(self, text):
        self.tokens = tokenize(text)
        self.i = 0

    @property
    def tok(self):
        return self.tokens[self.i]

    def accept(self, *values):
        if self.tok.value in values:
            value = self.tok.value
            self.i += 1
            return value
        return None

    def expect(self, value):
        if self.tok.value != value:
            raise FormulaError(
                f"expected {value!r} at {self.tok.pos}, got {self.tok.value!r}")
        self.i += 1
        return value

    def expect_name(self, what="name"):
        if self.tok.kind != "name" or self.tok.value in KEYWORDS:
            raise FormulaError(
                f"expected {what} at {self.tok.pos}, got {self.tok.value!r}")
        value = self.tok.value
        self.i += 1
        return value

    def parse_program(self):
        functions = []
        while self.accept("def"):
            functions.append(self.parse_def())
        self.expect("main")
        main = self.parse_expr()
        if self.tok.kind != "eof":
            raise FormulaError(
                f"trailing input at {self.tok.pos}: {self.tok.value!r}")
        return functions, main

    def parse_def(self):
        name = self.expect_name("function name")
        self.expect("(")
        params = []
        if self.tok.value != ")":
            params.append(self.expect_name("parameter"))
            while self.accept(","):
                params.append(self.expect_name("parameter"))
        self.expect(")")
        self.expect("=")
        if self.accept("loop"):
            body = self.parse_loop()
        else:
            body = self.parse_expr()
        self.expect(";")
        return {"name": name, "params": tuple(params), "body": body}

    def parse_loop(self):
        """After the `loop` keyword: block while cond do block return expr."""
        inits = self.parse_block()
        self.expect("while")
        cond = self.parse_cond()
        self.expect("do")
        stmts = self.parse_block()
        self.expect("return")
        result = self.parse_expr()
        return ("loop", inits, cond, stmts, result)

    def parse_block(self):
        self.expect("{")
        stmts = []
        while self.tok.value != "}":
            if self.tok.kind == "eof":
                raise FormulaError("unterminated block")
            stmts.append(self.parse_stmt())
        self.expect("}")
        return stmts

    def parse_stmt(self):
        if self.accept("set"):
            var = self.expect_name("variable")
            self.expect("=")
            expr = self.parse_expr()
            self.expect(";")
            return ("set", var, expr)
        if self.accept("if"):
            cond = self.parse_cond()
            self.expect("then")
            then_stmts = self.parse_block()
            else_stmts = (self.parse_block()
                          if self.accept("else", "otherwise") else [])
            self.expect(";")
            return ("if", cond[0], cond[1], cond[2], then_stmts, else_stmts)
        raise FormulaError(
            f"expected a statement at {self.tok.pos}, got {self.tok.value!r}")

    def parse_cond(self):
        left = self.parse_expr()
        cmp_ = self.tok.value
        if cmp_ not in CMPS and cmp_ not in CMP_ALIASES:
            raise FormulaError(
                f"expected a comparison at {self.tok.pos}, got {cmp_!r}")
        self.i += 1
        right = self.parse_expr()
        return (CMP_ALIASES.get(cmp_, cmp_), left, right)

    def parse_expr(self):
        """Precedence climbing: * binds tighter than + and -.

        Canonical renderings parenthesise every operation, but accepting the
        usual unparenthesised forms makes the checker's output less brittle.
        """
        left = self.parse_term()
        while self.tok.value in ("+", "-"):
            op = self.tok.value
            self.i += 1
            left = (op, left, self.parse_term())
        return left

    def parse_term(self):
        left = self.parse_atom()
        while self.tok.value == "*":
            self.i += 1
            left = ("*", left, self.parse_atom())
        return left

    def parse_atom(self):
        tok = self.tok
        if tok.kind == "int":
            self.i += 1
            return tok.value
        if tok.kind == "name":
            if tok.value in KEYWORDS:
                raise FormulaError(
                    f"expected an expression at {tok.pos}, got {tok.value!r}")
            self.i += 1
            if self.accept("("):
                args = []
                if self.tok.value != ")":
                    args.append(self.parse_expr())
                    while self.accept(","):
                        args.append(self.parse_expr())
                self.expect(")")
                return ("call", tok.value, tuple(args))
            return tok.value
        if self.accept("("):
            if self.accept("if"):
                cond = self.parse_cond()
                self.expect("then")
                then_expr = self.parse_expr()
                if not self.accept("else", "otherwise"):
                    raise FormulaError(
                        f"expected 'otherwise' at {self.tok.pos}, "
                        f"got {self.tok.value!r}")
                else_expr = self.parse_expr()
                self.expect(")")
                return ("cond", cond[0], cond[1], cond[2],
                        then_expr, else_expr)
            inner = self.parse_expr()
            self.expect(")")
            return inner
        raise FormulaError(
            f"expected an expression at {tok.pos}, got {tok.value!r}")


def parse(text):
    """Formula text -> (functions, main) in interface tuple form."""
    return Parser(text).parse_program()


# ---- renderer ----------------------------------------------------------------
def _cond_parts(e):
    """(cmp, left, right, then, else) for either interface spelling."""
    if e[0] == "cond" and len(e) == 6:
        return e[1], e[2], e[3], e[4], e[5]
    if e[0] == "if" and len(e) == 4:
        return e[1][0], e[1][1], e[1][2], e[2], e[3]
    raise FormulaError(f"bad conditional expression: {e!r}")


def _norm_cmp(cmp_):
    cmp_ = CMP_ALIASES.get(cmp_, cmp_)
    if cmp_ not in CMPS:
        raise FormulaError(f"bad comparison: {cmp_!r}")
    return cmp_


def render_expr(e):
    if isinstance(e, bool):
        raise FormulaError(f"bad expression: {e!r}")
    if isinstance(e, int):
        if e < 0:
            raise FormulaError(f"negative literal: {e}")
        return str(e)
    if isinstance(e, str):
        if e in KEYWORDS:
            raise FormulaError(f"reserved word used as a name: {e!r}")
        return e
    if not isinstance(e, tuple) or not e:
        raise FormulaError(f"bad expression: {e!r}")
    if e[0] == "call":
        if len(e) != 3:
            raise FormulaError(f"bad call: {e!r}")
        return f"{e[1]}({', '.join(render_expr(a) for a in e[2])})"
    if e[0] in ("cond", "if"):
        cmp_, left, right, then_expr, else_expr = _cond_parts(e)
        return (f"(if {render_cond(cmp_, left, right)} then "
                f"{render_expr(then_expr)} otherwise {render_expr(else_expr)})")
    if len(e) == 3 and e[0] in OPS:
        return f"({render_expr(e[1])} {e[0]} {render_expr(e[2])})"
    raise FormulaError(f"bad expression: {e!r}")


def render_cond(cmp_, left, right):
    return f"{render_expr(left)} {_norm_cmp(cmp_)} {render_expr(right)}"


def _render_stmt(s):
    if not isinstance(s, tuple) or not s:
        raise FormulaError(f"bad statement: {s!r}")
    if s[0] == "set":
        if len(s) != 3:
            raise FormulaError(f"bad assignment: {s!r}")
        return f"set {s[1]} = {render_expr(s[2])};"
    if s[0] in ("if", "ifs"):
        if s[0] == "if" and len(s) == 6:
            _, cmp_, left, right, then_stmts, else_stmts = s
        elif len(s) == 4:
            _, cond, then_stmts, else_stmts = s
            cmp_, left, right = cond
        else:
            raise FormulaError(f"bad if statement: {s!r}")
        return (f"if {render_cond(cmp_, left, right)} then "
                f"{_render_block(then_stmts)} otherwise "
                f"{_render_block(else_stmts)};")
    if len(s) == 2 and isinstance(s[0], str):       # prototype initialiser
        return f"set {s[0]} = {render_expr(s[1])};"
    raise FormulaError(f"bad statement: {s!r}")


def _render_block(stmts):
    body = " ".join(_render_stmt(s) for s in stmts)
    return "{ " + body + " }" if body else "{}"


def _is_loop(body):
    return isinstance(body, tuple) and len(body) == 5 and body[0] == "loop"


def render_body(body):
    if not _is_loop(body):
        return render_expr(body)
    _, inits, cond, stmts, result = body
    if len(cond) != 3:
        raise FormulaError(f"bad loop condition: {cond!r}")
    return (f"loop {_render_block(inits)} while "
            f"{render_cond(cond[0], cond[1], cond[2])} do "
            f"{_render_block(stmts)} return {render_expr(result)}")


def unpack_tree(tree):
    """Accept (functions, main) or the row dict {"functions", "main"}.

    Normalises through the context-aware JSON conversion, so a row tree and
    an in-memory tuple tree render identically.
    """
    return tree_from_json(tree)


def render_formal(tree):
    """Canonical formula text for (functions, main) or a row tree dict."""
    functions, main = unpack_tree(tree)
    lines = []
    for fn in functions:
        params = ", ".join(fn["params"])
        lines.append(
            f"def {fn['name']}({params}) = {render_body(fn['body'])};")
    lines.append(f"main {render_expr(main)}")
    return "\n".join(lines)


# ---- JSON row serialisation (interface.md, stage 2) ---------------------------
# JSON arrays stand for tuples, but loop inits/stmts and if arms are real
# lists, so the conversion is context-aware rather than a plain tuplify.
def _expr_from_json(e):
    if isinstance(e, bool):
        raise FormulaError(f"bad expression in tree: {e!r}")
    if isinstance(e, (int, str)):
        return e
    if not isinstance(e, (list, tuple)) or not e:
        raise FormulaError(f"bad expression in tree: {e!r}")
    if e[0] == "call":
        return ("call", e[1], tuple(_expr_from_json(a) for a in e[2]))
    if e[0] == "cond" and len(e) == 6:
        return ("cond", e[1], _expr_from_json(e[2]), _expr_from_json(e[3]),
                _expr_from_json(e[4]), _expr_from_json(e[5]))
    if e[0] == "if" and len(e) == 4:
        return ("if", (_expr_from_json(e[1][0]), _expr_from_json(e[1][1]),
                       _expr_from_json(e[1][2])),
                _expr_from_json(e[2]), _expr_from_json(e[3]))
    if len(e) == 3 and e[0] in OPS:
        return (e[0], _expr_from_json(e[1]), _expr_from_json(e[2]))
    raise FormulaError(f"bad expression in tree: {e!r}")


def _stmt_from_json(s):
    if not isinstance(s, (list, tuple)) or not s:
        raise FormulaError(f"bad statement in tree: {s!r}")
    if s[0] == "set":
        return ("set", s[1], _expr_from_json(s[2]))
    if s[0] == "if" and len(s) == 6:
        return ("if", s[1], _expr_from_json(s[2]), _expr_from_json(s[3]),
                [_stmt_from_json(t) for t in s[4]],
                [_stmt_from_json(t) for t in s[5]])
    if s[0] in ("if", "ifs") and len(s) == 4:
        cond = (_expr_from_json(s[1][0]), _expr_from_json(s[1][1]),
                _expr_from_json(s[1][2]))
        return (s[0], cond, [_stmt_from_json(t) for t in s[2]],
                [_stmt_from_json(t) for t in s[3]])
    if len(s) == 2 and isinstance(s[0], str):       # prototype initialiser
        return ("set", s[0], _expr_from_json(s[1]))
    raise FormulaError(f"bad statement in tree: {s!r}")


def _body_from_json(body):
    if (isinstance(body, (list, tuple)) and len(body) == 5
            and body[0] == "loop"):
        cond = body[2]
        return ("loop",
                [_stmt_from_json(s) for s in body[1]],
                (cond[0], _expr_from_json(cond[1]),
                 _expr_from_json(cond[2])),
                [_stmt_from_json(s) for s in body[3]],
                _expr_from_json(body[4]))
    return _expr_from_json(body)


def _listify(value):
    if isinstance(value, tuple):
        return [_listify(v) for v in value]
    if isinstance(value, list):
        return [_listify(v) for v in value]
    return value


def tree_from_json(obj):
    """Row tree (JSON arrays, or tuples) -> (functions, main) tuples."""
    if isinstance(obj, dict) and "functions" in obj and "main" in obj:
        functions, main = obj["functions"], obj["main"]
    elif isinstance(obj, (list, tuple)) and len(obj) == 2:
        functions, main = obj
    else:
        raise FormulaError("not a row tree")
    return ([{"name": f["name"], "params": tuple(f["params"]),
              "body": _body_from_json(f["body"])} for f in functions],
            _expr_from_json(main))


def tree_to_json(functions, main):
    """(functions, main) tuples -> the row's JSON tree (lists)."""
    return {
        "functions": [
            {"name": f["name"], "params": list(f["params"]),
             "body": _listify(f["body"])}
            for f in functions
        ],
        "main": _listify(main),
    }


# Compact grammar text for the checker prompt (roundtrip.py).
GRAMMAR = """\
program  := { "def" NAME "(" [NAME {"," NAME}] ")" "=" body ";" } "main" expr
body     := expr | loop
loop     := "loop" block "while" cond "do" block "return" expr
block    := "{" { stmt } "}"
stmt     := "set" NAME "=" expr ";" | "if" cond "then" block [ "otherwise" block ] ";"
cond     := expr CMP expr
expr     := INT | NAME | NAME "(" [expr {"," expr}] ")"
         | "(" expr OP expr ")" | "(if" cond "then" expr "otherwise" expr ")"
CMP      := "<" | ">" | "<=" | ">=" | "==" | "!="
OP       := "+" | "-" | "*"
"""


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        tree = json.loads(sys.argv[2])
        print(render_formal(tree_from_json(tree)))
    else:
        print(GRAMMAR)
        print("usage: formula.py check '{\"functions\": [...], \"main\": ...}'")