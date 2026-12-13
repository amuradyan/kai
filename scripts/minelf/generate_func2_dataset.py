#!/usr/bin/env python3
"""Generate the second functions minimal-ELF dataset (branch func2).

Trains every compiler-legal main of one to three calls and at most four nodes
(320 skeletons) with an anchor/dose mix, and tests new fillings, 59 new
skeletons (tier B), 16 new-triple skeletons (middle), five-node and four-call
forms (beyond), run 1's legacy rows, and retention.  Contract:
notes/A proposal for the second functions dataset.md and
notes/The row format of the second functions run.md.

The skeleton grammar and the split are ports of design/design-coverage and
design/chair/select_v4.py; the repository must not import from design/.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
import generate_dataset as D  # noqa: E402
import generate_expr_dataset as G  # noqa: E402
import generate_func_dataset as F  # noqa: E402

TASK = "func"
SEED = 20261211
ID_WIDTH = 6
OUT_DEFAULT = D.REPO / "dataset" / "processed" / "func2"
TRAIN_FILE = "train_140k"
CAP = 704
ENVELOPE_FLOOR = 100
VALIDATION_TAIL = 500
N_L, N_EXPR, N_FUNC, N_TRAIN = 10_000, 20_000, 110_000, 140_000
BASE_FUNC_ROWS = 109_300
TOPUP_ROWS = 700
MAX_NODES, MAX_CALLS = 4, 3
OPS = F.OPS
CLASS_QUOTA = {"anchor1": 1200, "anchor2": 1500, "anchor3": 1000,
               "bulk": 200, "d100": 100, "d30": 30}
CLASSES = ("anchor1", "anchor2", "anchor3", "bulk", "d100", "d30")
TEST_SPLITS = ("test_trained_forms", "test_new_values", "test_unseen_phrasings",
               "test_new_fillings", "test_new_bodies", "test_new_skeletons",
               "test_control", "test_new_triples", "test_new_triples_control",
               "test_beyond", "test_legacy", "test_retention")
PROBE_SPLITS = ("probe_new_skeletons", "probe_beyond")
PAIRED = [["test_new_values", "test_unseen_phrasings"],
          ["test_new_skeletons", "test_control"],
          ["test_new_triples", "test_new_triples_control"]]
EXPECTED_ROWS = {
    TRAIN_FILE: 140_000, "test_trained_forms": 2_400, "test_new_values": 2_000,
    "test_unseen_phrasings": 2_000, "test_new_fillings": 2_000,
    "test_new_bodies": 600, "test_new_skeletons": 1_947, "test_control": 1_947,
    "test_new_triples": 528, "test_new_triples_control": 528,
    "test_beyond": 1_498, "test_legacy": 2_000, "test_retention": 1_000,
    "probe_new_skeletons": 180, "probe_beyond": 100,
}
MIDDLE_TRIPLES = [("REST", "CALL", "SAVE"), ("OP1", "CALL", "SAVE"),
                  ("REST", "OP0", "SAVE")]
QUOTA_HELD = {1: 6, 2: 24, 3: 30}
MIN_SUPPORT = 5


def h(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


class Progress:
    """A long loop's heartbeat: rows done, rate, elapsed and ETA."""

    def __init__(self, total, label, every=5.0):
        self.total, self.label, self.every = total, label, every
        self.t0 = self.last = time.perf_counter()

    def tick(self, done):
        now = time.perf_counter()
        if now - self.last < self.every and done < self.total:
            return
        self.last = now
        elapsed = now - self.t0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else float("inf")
        D.say(f"  [{self.label}] {done:,}/{self.total:,} "
              f"({100 * done / max(self.total, 1):5.1f}%)  elapsed {elapsed:6.1f}s  "
              f"rate {rate:8,.1f}/s  ETA {eta:7.1f}s")


# --------------------------------------------------------------------------
# Skeleton grammar (port of design/design-coverage/grammar.py)
# --------------------------------------------------------------------------
LIT = 7
OP = "+"


def leaves(i, calls, saved, depth, max_depth):
    yield LIT, 0
    if i <= 1 and not (i == 1 and saved) and calls >= 1 and depth < max_depth:
        inner_saved = saved or i == 1
        for arity in (1, 2):
            if arity == 1:
                for a, ca in arg_exprs(0, calls - 1, inner_saved, depth + 1, max_depth):
                    yield ("call", "F", (a,)), ca + 1
            else:
                for a, ca in arg_exprs(0, calls - 1, inner_saved, depth + 1, max_depth):
                    for b, cb in arg_exprs(1, calls - 1 - ca, inner_saved, depth + 1, max_depth):
                        yield ("call", "F", (a, b)), ca + cb + 1


def arg_exprs(i, calls, saved, depth, max_depth):
    for a, ca in leaves(i, calls, saved, depth, max_depth):
        yield a, ca
    if i <= 1:
        for a, ca in leaves(i, calls, saved, depth, max_depth):
            for b, cb in leaves(i + 1, calls - ca, saved, depth, max_depth):
                yield (OP, a, b), ca + cb


def mains(max_calls, max_depth=3):
    L = lambda i, c: leaves(i, c, False, 0, max_depth)  # noqa: E731
    for a, ca in L(0, max_calls):
        if ca:
            yield "L", a, ca
    for a, ca in L(0, max_calls):
        for b, cb in L(1, max_calls - ca):
            if ca + cb:
                yield "B", (OP, a, b), ca + cb
    for a, ca in L(0, max_calls):
        for b, cb in L(1, max_calls - ca):
            for c, cc in L(1, max_calls - ca - cb):
                if ca + cb + cc:
                    yield "LN", (OP, (OP, a, b), c), ca + cb + cc
    for a, ca in L(0, max_calls):
        for b, cb in L(1, max_calls - ca):
            if ca + cb:
                yield "RN", (OP, a, (OP, b, LIT)), ca + cb


def skeleton(e):
    if isinstance(e, int):
        return "n"
    if F.is_call(e):
        return "F(" + ", ".join(skeleton(a) for a in e[2]) + ")"
    l, r = skeleton(e[1]), skeleton(e[2])
    l = f"({l})" if isinstance(e[1], tuple) and not F.is_call(e[1]) else l
    r = f"({r})" if isinstance(e[2], tuple) and not F.is_call(e[2]) else r
    return f"{l} o {r}"


def depth_of(e):
    if isinstance(e, int):
        return 0
    if F.is_call(e):
        return 1 + max(depth_of(a) for a in e[2])
    return max(depth_of(e[1]), depth_of(e[2]))


def n_ops(e):
    if isinstance(e, int):
        return 0
    if F.is_call(e):
        return sum(n_ops(a) for a in e[2])
    return 1 + n_ops(e[1]) + n_ops(e[2])


def n_lits(e):
    return len(F.literals(e))


def expr_blocks(e, i):
    if isinstance(e, int):
        return [f"L{i}"]
    return expr_blocks(e[1], i) + expr_blocks(e[2], i + 1) + [f"OP{i}"]


def blocks(e, i=0, saved=False):
    if not F.has_call(e):
        G.compile_expr(e, i)
        return expr_blocks(e, i)
    if F.is_call(e):
        if i > 1:
            raise ValueError("call at index 2")
        if i == 1 and saved:
            raise ValueError("s0 in use")
        out = ["SAVE"] if i == 1 else []
        for k, a in enumerate(e[2]):
            out += blocks(a, k, saved or i == 1)
        out.append("CALL")
        if i == 1:
            out += ["MVA1", "REST"]
        return out
    return blocks(e[1], i, saved) + blocks(e[2], i + 1, saved) + [f"OP{i}"]


def layout(e):
    return ["T0"] + blocks(e) + ["A7", "ECALL"]


def main_len(e, digits=1):
    n = 0
    for b in layout(e):
        n += (1 + 2 * digits) if b[0] == "L" and b[1:].isdigit() else 1
    return n


def arities(e):
    """Arities in code order (inner calls before the outer call)."""
    if isinstance(e, int):
        return []
    if F.is_call(e):
        return [x for a in e[2] for x in arities(a)] + [len(e[2])]
    return arities(e[1]) + arities(e[2])


def arities_text(e):
    """Arities in text order (outer call before its arguments)."""
    if isinstance(e, int):
        return []
    if F.is_call(e):
        return [len(e[2])] + [x for a in e[2] for x in arities_text(a)]
    return arities_text(e[1]) + arities_text(e[2])


def catalogue(max_calls=3, max_depth=3):
    seen = {}
    for top, tree, c in mains(max_calls, max_depth):
        sk = skeleton(tree)
        if sk in seen:
            continue
        try:
            lay = layout(tree)
        except ValueError:
            continue
        seen[sk] = {"skeleton": sk, "top": top, "tree": tree, "calls": c,
                    "depth": depth_of(tree), "ops": n_ops(tree), "lits": n_lits(tree),
                    "layout": lay, "arities": arities(tree),
                    "main_min": main_len(tree, 1), "main_max": main_len(tree, 2)}
    return list(seen.values())


def trained_size(s):
    return s["calls"] <= MAX_CALLS and s["calls"] + s["ops"] <= MAX_NODES


def ngrams(seq, n):
    return {tuple(seq[k:k + n]) for k in range(len(seq) - n + 1)}


def swaps(e):
    out = []
    if isinstance(e, int):
        return out
    if F.is_call(e):
        for k, a in enumerate(e[2]):
            for v in swaps(a):
                out.append(("call", e[1], e[2][:k] + (v,) + e[2][k + 1:]))
        return out
    out.append((e[0], e[2], e[1]))
    out += [(e[0], v, e[2]) for v in swaps(e[1])]
    out += [(e[0], e[1], v) for v in swaps(e[2])]
    return out


def twin_closure(names, by):
    group = set(names)
    changed = True
    while changed:
        changed = False
        for name in list(group):
            for v in swaps(by[name]["tree"]):
                sk = skeleton(v)
                if sk in by and sk not in group:
                    group.add(sk)
                    changed = True
    return group


def mirror_groups(cat):
    by = {s["skeleton"]: s for s in cat}
    unseen = set(by)
    groups = []
    while unseen:
        seed = min(unseen)
        group = twin_closure({seed}, by)
        groups.append(sorted(group))
        unseen -= group
    return sorted(groups, key=lambda g: g[0])


def neighbours(e):
    out = set()

    def walk(node, rebuild):
        if isinstance(node, int):
            return
        if F.is_call(node):
            args = node[2]
            for k, a in enumerate(args):
                if isinstance(a, int):
                    out.add(skeleton(rebuild(("call", "F", args[:k] + ((OP, LIT, LIT),) + args[k + 1:]))))
                elif not F.has_call(a):
                    out.add(skeleton(rebuild(("call", "F", args[:k] + (LIT,) + args[k + 1:]))))
                walk(a, lambda new, k=k: rebuild(("call", "F", args[:k] + (new,) + args[k + 1:])))
            if len(args) == 1:
                out.add(skeleton(rebuild(("call", "F", args + (LIT,)))))
            else:
                if isinstance(args[1], int):
                    out.add(skeleton(rebuild(("call", "F", args[:1]))))
                out.add(skeleton(rebuild(("call", "F", (args[1], args[0])))))
            return
        op, l, r = node
        walk(l, lambda new: rebuild((op, new, r)))
        walk(r, lambda new: rebuild((op, l, new)))

    walk(e, lambda new: new)
    out.discard(skeleton(e))
    return out


# --------------------------------------------------------------------------
# Representation-design skeleton algebra, only to reproduce the 56 anchors
# (port of design/design-representation/rlib.py and plan.py)
# --------------------------------------------------------------------------
R_L = "l"
R_B = ("B",)


def sk_calls(s):
    if s == R_L or s == R_B:
        return 0
    return (1 if s[0] in ("C1", "C2") else 0) + sum(sk_calls(c) for c in s[1:])


def sk_mixed(s):
    if s == R_L or s == R_B:
        return 0
    return (1 if s[0] == "o" else 0) + sum(sk_mixed(c) for c in s[1:])


def sk_bs(s):
    if s == R_L:
        return 0
    if s == R_B:
        return 1
    return sum(sk_bs(c) for c in s[1:])


def sk_lits(s):
    if s == R_L:
        return 1
    if s == R_B:
        return 2
    return sum(sk_lits(c) for c in s[1:])


def sk_text(s):
    if s == R_L:
        return "l"
    if s == R_B:
        return "B"
    if s[0] == "o":
        def w(c):
            t = sk_text(c)
            return f"({t})" if c != R_L and c[0] == "o" else t
        return f"{w(s[1])} o {w(s[2])}"
    return "F(" + ", ".join(sk_text(c) for c in s[1:]) + ")"


def sk_weight(s):
    return sk_calls(s) + sk_mixed(s) + sk_bs(s)


_W = {}


def by_weight(w):
    if w in _W:
        return _W[w]
    out = []
    if w == 0:
        out = [R_L]
    else:
        if w == 1:
            out.append(R_B)
        for a in by_weight(w - 1):
            out.append(("C1", a))
        for wa in range(w):
            for a in by_weight(wa):
                for b in by_weight(w - 1 - wa):
                    out.append(("C2", a, b))
                    if sk_calls(a) + sk_calls(b) >= 1:
                        out.append(("o", a, b))
    _W[w] = out
    return out


def universe(max_weight, max_calls):
    res = []
    for w in range(1, max_weight + 1):
        res += [s for s in by_weight(w) if 1 <= sk_calls(s) <= max_calls]
    return res


def topo(s):
    if s == R_L or s == R_B:
        return "_"
    if s[0] == "o":
        def w(c):
            t = topo(c)
            return f"({t})" if c not in (R_L, R_B) and c[0] == "o" else t
        return f"{w(s[1])} o {w(s[2])}"
    kids = [topo(c) for c in s[1:]]
    if all(k == "_" for k in kids):
        return "C"
    if len(kids) == 1 or kids[1] == "_":
        return f"F({kids[0]})"
    return f"F({kids[0]}, {kids[1]})"


def instantiate_r(s, names, lit=lambda: 5, op=lambda: "+"):
    if s == R_L:
        return lit()
    if s == R_B:
        return (op(), lit(), lit())
    if s[0] == "o":
        o = op()
        left = instantiate_r(s[1], names, lit, op)
        right = instantiate_r(s[2], names, lit, op)
        return (o, left, right)
    name = next(names)
    return ("call", name, tuple(instantiate_r(c, names, lit, op) for c in s[1:]))


def call_arities(s):
    if s == R_L or s == R_B:
        return []
    own = [len(s) - 1] if s[0] in ("C1", "C2") else []
    for c in s[1:]:
        own += call_arities(c)
    return own


def legal(s):
    names = iter(f"f{k}" for k in range(len(call_arities(s))))
    try:
        F.compile_main(instantiate_r(s, names), 0, [])
    except ValueError as e:
        return False, str(e)
    return True, ""


def legal_universe(max_weight=4, max_calls=3):
    return [s for s in universe(max_weight, max_calls) if legal(s)[0]]


PLAN_SEED = "kai-func2-20261211"


def plan_h(s):
    return int(hashlib.sha256((PLAN_SEED + "|" + sk_text(s)).encode()).hexdigest(), 16) % 1000


def old18():
    out = []
    for kinds in ((R_L,), (R_B,), (R_L, R_L), (R_L, R_B), (R_B, R_L), (R_B, R_B)):
        call = ("C1",) + kinds if len(kinds) == 1 else ("C2",) + kinds
        out += [call, ("o", call, R_L), ("o", R_L, call)]
    return out


def calls_lit(arity):
    return ("C1", R_L) if arity == 1 else ("C2", R_L, R_L)


def pure_two():
    out = []
    for a in (1, 2):
        for b in (1, 2):
            out.append(("o", calls_lit(a), calls_lit(b)))
            out.append(("C1", calls_lit(b)) if a == 1 else ("C2", calls_lit(b), R_L))
        out.append(("C2", R_L, calls_lit(a)))
    return out


def all_literal(s):
    return sk_bs(s) == 0


HELD_TOPOLOGIES = {
    1: ["_ o (C o _)"],
    2: ["_ o F(C)", "F(_ o C)"],
    3: ["C o F(C)", "F(C, C)", "F(F(_, C))"],
}
ANCHOR3_TOPOLOGIES = ["F(F(C))", "F(C) o C", "F(C o C)", "F(_, F(C))"]


def subtrees(s):
    out = [s]
    if s not in (R_L, R_B):
        for c in s[1:]:
            out += subtrees(c)
    return out


def contains_held(s, held_t):
    return any(t not in (R_L, R_B) and topo(t) in held_t for t in subtrees(s)[1:])


def plan_assign(U=None):
    U = U or legal_universe()
    held_t = {t for ts in HELD_TOPOLOGIES.values() for t in ts}
    a1, a2 = set(old18()), set(pure_two())
    out = {}
    for s in U:
        t = topo(s)
        if t in held_t:
            out[s] = "held_arrangement"
        elif contains_held(s, held_t):
            out[s] = "held_contains"
        elif s in a1:
            out[s] = "anchor1"
        elif s in a2:
            out[s] = "anchor2"
        elif t in ANCHOR3_TOPOLOGIES and all_literal(s):
            out[s] = "anchor3"
        else:
            k = plan_h(s)
            out[s] = "held_variant" if k < 150 else "d30" if k < 270 else "d100" if k < 390 else "bulk"
    return out


def cv(s):
    """Representation skeleton -> coverage tree."""
    if s == R_L:
        return LIT
    if s == R_B:
        return (OP, LIT, LIT)
    if s[0] == "o":
        return (OP, cv(s[1]), cv(s[2]))
    return ("call", "F", tuple(cv(a) for a in s[1:]))


# --------------------------------------------------------------------------
# Split (port of design/chair/select_v4.py) and contract
# --------------------------------------------------------------------------
def ops_held_out(sk, ops):
    if len(ops) < 2:
        return False
    return (OPS.index(ops[0]) + OPS.index(ops[1]) + h(SEED, "ops", sk)) % 3 == 0


def callee_classes(arities_):
    c = len(arities_)
    if len(set(arities_)) == 1:
        a = arities_[0]
        out = [(1, (a,), (0,) * c)]
        for bits in range(2 ** c):
            pat = tuple((bits >> k) & 1 for k in range(c))
            if len(set(pat)) == 2:
                out.append((2, (a, a), pat))
            elif pat[0] == 0:
                out.append((2, (a, None), pat))
            else:
                out.append((2, (None, a), pat))
        return out
    return [(2, (1, 2), tuple(0 if a == 1 else 1 for a in arities_)),
            (2, (2, 1), tuple(1 if a == 1 else 0 for a in arities_))]


def callee_held_out(sk, arities_, n, pat):
    c = len(arities_)
    if n != 2 or c < 2 or len(set(arities_)) != 1:
        return False
    code = sum(b << k for k, b in enumerate(pat))
    if c == 2:
        return code == h(SEED, "callee", sk) % 4
    pick = h(SEED, "callee", sk) % 4
    return code in (pick, 7 - pick)


def describe_tree(tree, top=None):
    return {"skeleton": skeleton(tree), "top": top, "tree": tree,
            "calls": arities(tree) and len(arities(tree)) or 0,
            "depth": depth_of(tree), "ops": n_ops(tree), "lits": n_lits(tree),
            "layout": layout(tree), "arities": arities(tree),
            "main_min": main_len(tree, 1), "main_max": main_len(tree, 2)}


def is_p3(s):
    t = s["tree"]
    return (s["top"] == "LN" and s["calls"] == 3 and s["ops"] == 2
            and F.is_call(t[2]) and F.is_call(t[1][1]) and F.is_call(t[1][2])
            and all(isinstance(a, int) for c in (t[2], t[1][1], t[1][2]) for a in c[2]))


def build_universe():
    all3 = catalogue(3, 3)
    cat = [s for s in all3 if trained_size(s)]
    by = {s["skeleton"]: s for s in cat}
    five_pool = [s for s in all3 if s["calls"] + s["ops"] == 5 and s["calls"] >= 2]
    four_pool = []
    for rs in by_weight(4):
        if sk_calls(rs) != 4:
            continue
        tree = cv(rs)
        try:
            s = describe_tree(tree)
        except ValueError:
            continue
        if s["skeleton"] not in {x["skeleton"] for x in four_pool}:
            four_pool.append(s)
    return all3, cat, by, five_pool, four_pool


def compute_split(cat, by):
    anchors = set()
    for rs, cls in plan_assign().items():
        if cls in ("anchor1", "anchor2", "anchor3"):
            anchors.add(skeleton(cv(rs)))
    assert len(anchors) == 56, len(anchors)
    assert anchors <= set(by), sorted(anchors - set(by))
    protected = {s["skeleton"] for s in cat if s["calls"] + s["ops"] <= 3} | anchors
    middle = {s["skeleton"] for s in cat
              if any(t in ngrams(s["layout"], 3) for t in MIDDLE_TRIPLES)}
    assert len(middle) == 16, len(middle)
    assert not (middle & anchors)

    def support_ok(held_b):
        trained = [s for s in cat if s["skeleton"] not in middle and s["skeleton"] not in held_b]
        sup = Counter()
        for s in trained:
            for n in (2, 3):
                for g in ngrams(s["layout"], n):
                    sup[g] += 1
        return all(sup[g] >= MIN_SUPPORT for name in held_b for n in (2, 3)
                   for g in ngrams(by[name]["layout"], n))

    def neighbours_ok(held_b):
        held = middle | held_b
        return all(len([m for m in neighbours(by[n]["tree"]) if m in by and m not in held]) >= 2
                   for n in held_b)

    def control_ok(held_b):
        held = middle | held_b
        return all([t for t in cat if t["skeleton"] not in held and t["calls"] == by[n]["calls"]
                    and t["ops"] == by[n]["ops"] and set(t["arities"]) <= set(by[n]["arities"])]
                   for n in held_b)

    order = sorted(cat, key=lambda s: h(SEED, "skeleton", s["skeleton"]))
    held_b = set()
    got = Counter()
    for s in order:
        name = s["skeleton"]
        if name in middle or name in protected or name in held_b:
            continue
        group = twin_closure({name}, by)
        if group & middle or group & protected:
            continue
        add = Counter(by[g]["calls"] for g in group)
        if any(got[c] + add[c] > QUOTA_HELD[c] for c in (1, 2, 3)):
            continue
        trial = held_b | group
        if not neighbours_ok(trial) or not support_ok(trial) or not control_ok(trial):
            continue
        held_b = trial
        got.update(add)
    trained = [s for s in cat if s["skeleton"] not in middle | held_b]
    assert len(trained) == 320, len(trained)
    assert Counter(s["calls"] for s in trained) == {1: 38, 2: 130, 3: 152}
    assert len(held_b) == 59
    assert sum(s["skeleton"] in protected for s in trained) == 107
    return {"anchors": anchors, "protected": protected, "middle": middle,
            "tier_b": held_b, "trained": {s["skeleton"] for s in trained}}


def assign_doses(split, by):
    """Non-anchor trained skeletons: d30/d100/bulk inside each call count."""
    nonanchor = defaultdict(list)
    for name in sorted(split["trained"] - split["anchors"]):
        nonanchor[by[name]["calls"]].append(name)
    total = sum(len(v) for v in nonanchor.values())
    assert total == 264, total
    quotas = {}
    for kind in ("d30", "d100"):
        raw = {c: 30 * len(v) / total for c, v in nonanchor.items()}
        q = {c: int(raw[c]) for c in raw}
        left = 30 - sum(q.values())
        for c in sorted(raw, key=lambda c: (-(raw[c] - q[c]), c))[:left]:
            q[c] += 1
        quotas[kind] = q
    assert quotas["d30"] == {1: 2, 2: 14, 3: 14}, quotas
    form_class, dose_quota = {}, {}
    for c, names in nonanchor.items():
        names.sort(key=lambda n: h(SEED, "dose", n))
        n30, n100 = quotas["d30"][c], quotas["d100"][c]
        for i, name in enumerate(names):
            cls = "d30" if i < n30 else "d100" if i < n30 + n100 else "bulk"
            form_class[name] = cls
            dose_quota[name] = CLASS_QUOTA[cls]
    for name in split["anchors"]:
        cls = next(c for c in ("anchor1", "anchor2", "anchor3")
                   if name in ANCHOR_NAMES[c])
        form_class[name] = cls
        dose_quota[name] = CLASS_QUOTA[cls]
    assert Counter(form_class.values()) == {"anchor1": 18, "anchor2": 10, "anchor3": 28,
                                            "bulk": 204, "d100": 30, "d30": 30}
    return form_class, dose_quota, quotas


def build_anchor_names():
    out = {c: set() for c in ("anchor1", "anchor2", "anchor3")}
    for rs, cls in plan_assign().items():
        if cls in out:
            out[cls].add(skeleton(cv(rs)))
    return out


ANCHOR_NAMES = build_anchor_names()


def select_beyond(five_pool, four_pool):
    p3 = [s for s in five_pool if is_p3(s)]
    assert len(p3) == 8, len(p3)
    rest = [s for s in five_pool if not is_p3(s)]
    rest.sort(key=lambda s: h(SEED, "beyond5", s["skeleton"]))
    chosen = p3 + rest[:150 - len(p3)]
    assert len(chosen) == 150
    return chosen, four_pool


def make_contract(split, by, form_class, dose_quota, dose_quotas, five_pool, five_sel,
                  four_pool):
    skels = {}
    for name in sorted(by):
        s = by[name]
        tier = "trained" if name in split["trained"] else "tier_b" if name in split["tier_b"] else "middle"
        ops = [a + b for a in OPS for b in OPS if ops_held_out(name, [a, b])] if s["ops"] >= 2 else []
        pats = []
        if s["calls"] >= 2 and len(set(s["arities"])) == 1:
            for bits in range(2 ** s["calls"]):
                pat = tuple((bits >> k) & 1 for k in range(s["calls"]))
                if callee_held_out(name, s["arities"], 2, pat):
                    pats.append(list(pat))
        entry = {"tier": tier, "calls": s["calls"], "operations": s["ops"],
                 "site_arities": s["arities"], "blocks": s["layout"],
                 "held_out_operator_pairs": ops if tier == "trained" else [],
                 "held_out_callee_patterns": pats if tier == "trained" else []}
        if tier == "trained":
            entry["form_class"] = form_class[name]
            entry["dose_quota"] = dose_quota[name]
        skels[name] = entry
    return {
        "seed": SEED, "max_nodes": MAX_NODES, "max_calls": MAX_CALLS,
        "quota": QUOTA_HELD, "min_support": MIN_SUPPORT,
        "hash": "first 8 bytes, big-endian, of sha256('|'.join(parts))",
        "split": {k: sorted(v) for k, v in split.items()},
        "mirror_groups": mirror_groups(list(by.values())),
        "skeletons": skels,
        "dose_quotas_by_calls": dose_quotas,
        "row_quotas": {"classes": CLASS_QUOTA, "base_function_rows": BASE_FUNC_ROWS,
                       "topup_fill": TOPUP_ROWS, "function_rows": N_FUNC,
                       "L": N_L, "expressions": N_EXPR, "total": N_TRAIN},
        "beyond": {"five_node_pool": [s["skeleton"] for s in five_pool],
                   "five_node_selected": [s["skeleton"] for s in five_sel],
                   "four_call": [s["skeleton"] for s in four_pool]},
    }


# --------------------------------------------------------------------------
# Sampling programs of a skeleton
# --------------------------------------------------------------------------
def choose_arities(r, s, force_two_same=False):
    ar = s["arities"]
    if len(set(ar)) == 1:
        a = ar[0]
        if force_two_same or r.random() < 0.5:
            return (a, a)
        return (a,)
    if force_two_same:
        return None
    return (1, 2) if r.random() < 0.5 else (2, 1)


def choose_pattern(r, s, fns, held=False):
    ar = s["arities"]
    c = len(ar)
    if len(fns) == 1:
        return (0,) * c
    if len(set(ar)) > 1:
        pos = {len(f["params"]): i for i, f in enumerate(fns)}
        return tuple(pos[a] for a in ar)
    pats = []
    for bits in range(2 ** c):
        pat = tuple((bits >> k) & 1 for k in range(c))
        if callee_held_out(s["skeleton"], ar, len(fns), pat) == held:
            pats.append(pat)
    if not pats:
        return None
    return r.choice(pats)


def choose_ops(r, s, held=False):
    n = s["ops"]
    if n == 0:
        return [] if not held else None
    if held and n < 2:
        return None
    for _ in range(1000):
        ops = [r.choice(OPS) for _ in range(n)]
        if ops_held_out(s["skeleton"], ops) == held:
            return ops
    return None


def instantiate_main(tree, names, ops, lit_fn):
    """Code-order instantiation: names and ops are consumed after children."""
    if isinstance(tree, int):
        return lit_fn()
    if F.is_call(tree):
        args = tuple(instantiate_main(a, names, ops, lit_fn) for a in tree[2])
        return ("call", next(names), args)
    left = instantiate_main(tree[1], names, ops, lit_fn)
    right = instantiate_main(tree[2], names, ops, lit_fn)
    return (next(ops), left, right)


def sample_body_fixed(r, arity, shape, ops, mode):
    params = ("x",) if arity == 1 else ("x", "y")
    n = 2 if shape == "B" else 3
    for _ in range(10_000):
        leaves_ = [r.choice(params) if r.random() < 0.5 else F.lit(r, mode) for _ in range(n)]
        if not all(p in leaves_ for p in params):
            continue
        fn = {"params": params, "body": G.build_tree(shape, ops, leaves_),
              "shape": shape, "ops": ops}
        if F.body_ok(fn):
            return fn
    return None


def sample_functions_fixed(r, arities_, mode, shape, ops):
    n = len(arities_)
    for _ in range(1000):
        names = r.choice((("f", "g"), ("g", "f")))[:n] if n == 2 else (r.choice(("f", "g")),)
        fns = []
        for name, arity in zip(names, arities_):
            body = sample_body_fixed(r, arity, shape, ops, mode)
            if body is None:
                break
            fns.append({"name": name, **body})
        else:
            if n == 2 and len(fns[0]["params"]) == len(fns[1]["params"]) \
                    and F.signature(fns[0]) == F.signature(fns[1]):
                continue
            return fns
    return None


def relax_uncalled_bodies(r, fns, pattern, mode):
    """Keep the held-out body on called functions; redraw the others normally.

    test_new_bodies is about the bodies that run.  An uncalled function is
    still written in full, so its body stays in the trained combinations.
    """
    called = set(pattern)
    if len(called) == len(fns):
        return fns
    for i, fn in enumerate(fns):
        if i in called:
            continue
        for _ in range(1000):
            body = F.sample_body(r, len(fn["params"]), mode)
            cand = {"name": fn["name"], **body}
            other = fns[1 - i]
            if len(fns) == 2 and len(cand["params"]) == len(other["params"]) \
                    and F.signature(cand) == F.signature(other):
                continue
            fns[i] = cand
            break
        else:
            return None
    return fns


def sample_program(r, s, mode="train", ops_held=False, callee_held=False,
                   force_two_same=False, fixed_body=None):
    for _ in range(200):
        arities_ = choose_arities(r, s, force_two_same)
        if arities_ is None:
            return None
        if fixed_body:
            fns = sample_functions_fixed(r, arities_, mode, fixed_body[0], fixed_body[1])
        else:
            fns = F.sample_functions(r, len(arities_), mode, arities=arities_)
        if fns is None:
            continue
        pat = choose_pattern(r, s, fns, callee_held)
        if pat is None:
            continue
        if fixed_body:
            fns = relax_uncalled_bodies(r, fns, pat, mode)
            if fns is None:
                continue
        ops = choose_ops(r, s, ops_held)
        if ops is None:
            continue
        names = iter(fns[p]["name"] for p in pat)
        main = instantiate_main(s["tree"], names, iter(ops), lambda: F.lit(r, mode))
        if F.value(fns, main) is None:
            continue
        return fns, main
    return None


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------
def make_func2_row(split, index, fns, main, s, form_class, tier, dose,
                   def_frame, use_frame, words, len_rows=0, novel_ngram=0,
                   control_of=None, control_matched=None, old_family=""):
    row = F.make_func_row(split, index, fns, main, str(s["calls"]), def_frame,
                          use_frame, words, combo=s["skeleton"])
    pattern = "".join(str(c["position"]) for c in row["calls"])
    call_arities_ = [len(fns[c["position"]]["params"]) for c in row["calls"]]
    row.update({
        "held_out_combo": tier not in ("trained", "old"),
        "skeleton": s["skeleton"],
        "form_class": form_class,
        "dose": dose,
        "tier": tier,
        "pattern": pattern,
        "novel_ngram": novel_ngram,
        "name_needed": row["n_functions"] == 2 and len(set(call_arities_)) == 1,
        "len_rows": len_rows,
        "control_of": control_of,
        "control_matched": control_matched,
        "old_family": old_family,
    })
    return row


def add_old_fields(row):
    row.update({"skeleton": "", "form_class": "old", "dose": 0, "n_calls": 0,
                "tier": "old", "pattern": "", "novel_ngram": 0,
                "name_needed": False, "len_rows": 0, "control_of": None,
                "control_matched": None, "old_family": row["shape"],
                "held_out_combo": False})
    return row


def compute_envelope(rows):
    counts_len, counts_entry, counts_off = Counter(), Counter(), Counter()
    overall_len, overall_entry, overall_off = Counter(), Counter(), Counter()
    for row in rows:
        if row["task"] != TASK:
            continue
        c = row["n_calls"]
        target_len = len(row["target_hex"])
        counts_len[(c, target_len)] += 1
        counts_entry[row["entry_offset"]] += 1
        overall_len[target_len] += 1
        overall_entry[row["entry_offset"]] += 1
        for k, call in enumerate(row["calls"]):
            counts_off[(c, k, call["offset"])] += 1
            overall_off[call["offset"]] += 1
    env = {
        "len": {k for k, v in counts_len.items() if v >= ENVELOPE_FLOOR},
        "entry": {k for k, v in counts_entry.items() if v >= ENVELOPE_FLOOR},
        "off": {k for k, v in counts_off.items() if v >= ENVELOPE_FLOOR},
        "overall_len": {k for k, v in overall_len.items() if v >= ENVELOPE_FLOOR},
        "overall_entry": {k for k, v in overall_entry.items() if v >= ENVELOPE_FLOOR},
        "overall_off": {k for k, v in overall_off.items() if v >= ENVELOPE_FLOOR},
        "counts_len": counts_len, "counts_entry": counts_entry, "counts_off": counts_off,
    }
    return env


def row_in_envelope(row, env):
    c = row["n_calls"]
    return ((c, len(row["target_hex"])) in env["len"]
            and row["entry_offset"] in env["entry"]
            and all((c, k, call["offset"]) in env["off"]
                    for k, call in enumerate(row["calls"])))


def row_in_overall(row, env):
    return (len(row["target_hex"]) in env["overall_len"]
            and row["entry_offset"] in env["overall_entry"]
            and all(call["offset"] in env["overall_off"] for call in row["calls"]))


def len_rows_for(row, env):
    return env["counts_len"].get((row["n_calls"], len(row["target_hex"])), 0)


# --------------------------------------------------------------------------
# Ambiguity rules 14-17
# --------------------------------------------------------------------------
def collapse_ok(fns, main, v):
    for path in F.calls_in(main):
        args = F.get_at(main, path)[2]
        for a in args:
            if F.value(fns, F.put_at(main, path, a)) == v:
                return False
        if len(args) == 2 and not any(F.has_call(a) for a in args):
            for op in "+*":
                if F.value(fns, F.put_at(main, path, (op, args[0], args[1]))) == v:
                    return False
        for k, a in enumerate(args):
            if isinstance(a, tuple) and not F.is_call(a):
                for lit in (a[1], a[2]):
                    if F.value(fns, F.put_at(main, path + (k,), lit)) == v:
                        return False
    return True


def infix_ops(e):
    if isinstance(e, (int, str)):
        return []
    if F.is_call(e):
        return [o for a in e[2] for o in infix_ops(a)]
    return infix_ops(e[1]) + [e[0]] + infix_ops(e[2])


def names_text(e):
    if isinstance(e, (int, str)):
        return []
    if F.is_call(e):
        return [e[1]] + [n for a in e[2] for n in names_text(a)]
    return names_text(e[1]) + names_text(e[2])


def op_slots(e):
    """Operations in code (instruction) order, calls included."""
    if isinstance(e, (int, str)):
        return []
    if F.is_call(e):
        return [o for a in e[2] for o in op_slots(a)]
    return op_slots(e[1]) + op_slots(e[2]) + [e[0]]


def top_ops(e):
    """Operations outside call arguments, in instruction order."""
    if isinstance(e, (int, str)) or F.is_call(e):
        return []
    return top_ops(e[1]) + top_ops(e[2]) + [e[0]]


def internal_ops(e):
    """Operations inside call arguments, in instruction order."""
    if isinstance(e, (int, str)):
        return []
    if F.is_call(e):
        return [o for a in e[2] for o in op_slots(a)]
    return internal_ops(e[1]) + internal_ops(e[2])


def assign_control_ops(tree, top, internal):
    """Fill a control skeleton's operation slots with the held row's signs.

    Top-level slots take the held row's `ops` string, so the control row's
    `ops` field is identical; slots inside arguments take the held row's
    internal operations in code order.  Returns None when the counts differ.
    """
    if len(top_ops(tree)) != len(top) or len(internal_ops(tree)) != len(internal):
        return None
    top_iter, internal_iter = iter(top), iter(internal)

    def go(e, inside_call):
        if isinstance(e, int):
            return e
        if F.is_call(e):
            return ("call", e[1], tuple(go(a, True) for a in e[2]))
        left = go(e[1], inside_call)
        right = go(e[2], inside_call)
        return (next(internal_iter) if inside_call else next(top_iter), left, right)

    return go(tree, False)


def control_ops(tree, top, internal, r):
    """Operation signs for a control skeleton, in code order.

    Top-level slots carry the held row's `ops` string exactly.  Internal slots
    take the held row's internal operations when the skeleton has the same
    number of them, otherwise fresh signs: a control must have the same `ops`
    field, not the same hidden operations.
    """
    slots = internal_ops(tree)
    use = list(internal) if len(slots) == len(internal) else [r.choice(OPS) for _ in slots]
    assigned = assign_control_ops(tree, top, use)
    if assigned is None:
        return None
    return op_slots(assigned)


def instantiate_text(tree, names, lits, ops):
    if isinstance(tree, int):
        return next(lits)
    if F.is_call(tree):
        name = next(names)
        return ("call", name, tuple(instantiate_text(a, names, lits, ops) for a in tree[2]))
    left = instantiate_text(tree[1], names, lits, ops)
    op = next(ops)
    right = instantiate_text(tree[2], names, lits, ops)
    return (op, left, right)


def rule17_ok(fns, main, v, by_key):
    names = names_text(main)
    lits = F.literals(main)
    ops = infix_ops(main)
    key = (tuple(sorted(arities(main))), len(lits), len(ops))
    arity_of = {f["name"]: len(f["params"]) for f in fns}
    for t in by_key.get(key, ()):
        want = arities_text(t["tree"])
        for perm in set(itertools.permutations(names)):
            if [arity_of[n] for n in perm] != want:
                continue
            cand = instantiate_text(t["tree"], iter(perm), iter(lits), iter(ops))
            if F.value(fns, cand) == v:
                return False
    return True


def build_rule17_index(split, by):
    by_key = defaultdict(list)
    for name in split["trained"]:
        s = by[name]
        by_key[(tuple(sorted(s["arities"])), s["lits"], s["ops"])].append(s)
    return by_key


def trained_ngram_sets(split, by):
    sets = {n: set() for n in (2, 3, 4, 5)}
    for name in split["trained"]:
        lay = by[name]["layout"]
        for n in sets:
            sets[n] |= ngrams(lay, n)
    return sets


def novel_ngram(s, sets):
    for n in (2, 3, 4, 5):
        if any(g not in sets[n] for g in ngrams(s["layout"], n)):
            return n
    return 0


# --------------------------------------------------------------------------
# Training rows: quotas, top-up, fill
# --------------------------------------------------------------------------
def draw_train_row(r, s, p, split_name, form_class, tier, dose, used_keys, used_code, stats):
    x = sample_program(r, s, "train")
    if x is None:
        stats["sample_failed"] += 1
        return None
    fns, main = x
    key = F.program_key(fns, main)
    if key in used_keys:
        stats["duplicate"] += 1
        return None
    built = F.build(fns, main)
    code_hex = built["code"].hex()
    if code_hex in used_code:
        stats["duplicate_code"] += 1
        return None
    target = elf.to_hex(elf.build(built["code"]))
    if len(target) > CAP:
        stats["over_cap"] += 1
        return None
    used_keys.add(key)
    used_code.add(code_hex)
    df, uf, words = F.func_phrasing(p, split_name, F.canon(fns, main))
    return make_func2_row(split_name, 0, fns, main, s, form_class, tier, dose,
                          df, uf, words)


def generate_base_training(p, split, by, form_class, dose_quota, used_keys, used_code):
    rows, doses, stats = [], Counter(), Counter()
    total = sum(CLASS_QUOTA[cls] * sum(1 for n in split["trained"] if form_class[n] == cls)
                for cls in CLASSES)
    prog = Progress(total, "base train")
    done = 0
    for cls in CLASSES:
        names = sorted(n for n in split["trained"] if form_class[n] == cls)
        for name in names:
            s = by[name]
            quota = CLASS_QUOTA[cls]
            r = D.rng(p.seed, "train", "skeleton", name)
            got = 0
            attempts = 0
            while got < quota:
                attempts += 1
                if attempts > quota * 2000 + 10_000:
                    raise RuntimeError(f"cannot fill {cls} {name}: {got}/{quota}")
                row = draw_train_row(r, s, p, TRAIN_FILE, cls, "trained", quota,
                                     used_keys, used_code, stats)
                if row is None:
                    continue
                rows.append(row)
                doses[name] += 1
                got += 1
                done += 1
                prog.tick(done)
            stats[f"{cls}_skeletons"] += 1
            stats[f"{cls}_rows"] += quota
    return rows, doses, stats


def generate_topup(p, split, by, form_class, dose_quota, used_keys, used_code,
                   base_rows, doses):
    env = compute_envelope(base_rows)
    thin_len = {k for k, c in env["counts_len"].items() if c < ENVELOPE_FLOOR}
    thin_off = {k for k, c in env["counts_off"].items() if c < ENVELOPE_FLOOR}
    counts_len = Counter(env["counts_len"])
    counts_off = Counter(env["counts_off"])
    stats = Counter()
    stats["thin_len_before"] = len(thin_len)
    stats["thin_off_before"] = len(thin_off)
    names = sorted(split["trained"])
    r = D.rng(p.seed, "train", "topup")
    rows = []
    attempts = 0
    prog = Progress(TOPUP_ROWS, "top-up")

    def thin_keys(row):
        c = row["n_calls"]
        keys_len = [(c, len(row["target_hex"]))]
        keys_off = [(c, k, call["offset"]) for k, call in enumerate(row["calls"])]
        return keys_len, keys_off

    def add_row(row):
        rows.append(row)
        doses[row["skeleton"]] += 1
        prog.tick(len(rows))
        keys_len, keys_off = thin_keys(row)
        for key in keys_len:
            counts_len[key] += 1
            if counts_len[key] >= ENVELOPE_FLOOR:
                thin_len.discard(key)
        for key in keys_off:
            counts_off[key] += 1
            if counts_off[key] >= ENVELOPE_FLOOR:
                thin_off.discard(key)

    while len(rows) < TOPUP_ROWS and (thin_len or thin_off) and attempts < 2_000_000:
        attempts += 1
        if attempts % 20_000 == 0:
            prog.tick(len(rows))
        name = names[r.randrange(len(names))]
        row = draw_train_row(r, by[name], p, TRAIN_FILE, form_class[name], "trained",
                             CLASS_QUOTA[form_class[name]], used_keys, used_code, stats)
        if row is None:
            continue
        keys_len, keys_off = thin_keys(row)
        if any(k in thin_len for k in keys_len) or any(k in thin_off for k in keys_off):
            add_row(row)
            stats["topup_kept"] += 1
    stats["topup_draws"] = attempts
    stats["thin_len_after"] = len(thin_len)
    stats["thin_off_after"] = len(thin_off)
    while len(rows) < TOPUP_ROWS:
        name = names[r.randrange(len(names))]
        row = draw_train_row(r, by[name], p, TRAIN_FILE, form_class[name], "trained",
                             CLASS_QUOTA[form_class[name]], used_keys, used_code, stats)
        if row is None:
            continue
        add_row(row)
        stats["fill"] += 1
    return rows, stats


# --------------------------------------------------------------------------
# Test candidates
# --------------------------------------------------------------------------
def candidate_from(fns, main, s):
    built = F.build(fns, main)
    return {"fns": fns, "main": main, "s": s, "v": F.value(fns, main),
            "built": built, "target": elf.to_hex(elf.build(built["code"])),
            "key": F.program_key(fns, main), "code": built["code"].hex()}


def make_candidate(r, s, mode="train", ops_held=False, callee_held=False,
                   force_two_same=False, fixed_body=None):
    x = sample_program(r, s, mode, ops_held, callee_held, force_two_same, fixed_body)
    if x is None:
        return None
    return candidate_from(x[0], x[1], s)


def stub_of(c):
    return {"task": TASK, "n_calls": len(c["built"]["calls"]),
            "target_hex": c["target"], "entry_offset": c["built"]["entry_offset"],
            "calls": [{"offset": call["offset"]} for call in c["built"]["calls"]]}


def check_candidate(c, env, used_keys, used_code, value_counts, rule17_index=None,
                    overall=False, ambiguity=True, unique=True):
    stub = stub_of(c)
    if overall:
        if not row_in_overall(stub, env):
            return "envelope"
    elif not row_in_envelope(stub, env):
        return "envelope"
    if unique and (c["key"] in used_keys or c["code"] in used_code):
        return "duplicate"
    if value_counts[c["v"]] >= 10:
        return "rule12"
    if ambiguity:
        if not F.cheap_ambiguity_ok(c["fns"], c["main"], c["v"]):
            return "ambiguous"
        if not F.machine_ambiguity_ok(c["fns"], c["main"], c["v"]):
            return "rule10"
        if not collapse_ok(c["fns"], c["main"], c["v"]):
            return "collapse"
    if rule17_index is not None and not rule17_ok(c["fns"], c["main"], c["v"], rule17_index):
        return "rule17"
    return None


def commit_candidate(c, p, split, index, form_class, tier, dose, env, used_keys,
                     used_code, value_counts, novel=0, old_family="",
                     def_frame=None, use_frame=None, words=None, unique=True):
    if def_frame is None:
        def_frame, use_frame, words = F.func_phrasing(p, split, F.canon(c["fns"], c["main"]))
    row = make_func2_row(split, index, c["fns"], c["main"], c["s"], form_class,
                         tier, dose, def_frame, use_frame, words,
                         len_rows=len_rows_for(stub_of(c), env), novel_ngram=novel,
                         old_family=old_family)
    row["in_envelope"] = True
    if unique:
        used_keys.add(c["key"])
        used_code.add(c["code"])
    value_counts[c["v"]] += 1
    return row


def gen_trained_forms(p, split, by, form_class, doses, env, used_keys, used_code):
    rows, stats = [], {}
    value_counts = Counter()
    prog = Progress(400 * len(CLASSES), "trained forms")
    for cls in CLASSES:
        names = sorted(n for n in split["trained"] if form_class[n] == cls)
        r = D.rng(p.seed, "test_trained_forms", cls)
        st = Counter()
        stats[cls] = st
        got = attempts = 0
        while got < 400:
            attempts += 1
            if attempts > 400 * 2000:
                raise RuntimeError(f"test_trained_forms {cls} stuck at {got}")
            name = names[(got + attempts - 1) % len(names)]
            c = make_candidate(r, by[name], "test")
            if c is None:
                st["sample"] += 1
                continue
            st["candidates"] += 1
            reason = check_candidate(c, env, used_keys, used_code, value_counts)
            if reason:
                st[reason] += 1
                continue
            rows.append(commit_candidate(c, p, "test_trained_forms", len(rows), cls,
                                         "trained", doses[name], env, used_keys,
                                         used_code, value_counts))
            got += 1
            st["accepted"] += 1
            prog.tick(len(rows))
    return rows, stats


def has_two_digit(e):
    if isinstance(e, int):
        return e >= 10
    if isinstance(e, str):
        return False
    if F.is_call(e):
        return any(has_two_digit(a) for a in e[2])
    return has_two_digit(e[1]) or has_two_digit(e[2])


def gen_new_values(p, split, by, form_class, doses, env, used_keys, used_code):
    rows, structures, stats = [], [], Counter()
    by_calls = {c: sorted(n for n in split["trained"] if by[n]["calls"] == c) for c in (1, 2, 3)}
    value_counts = Counter()
    pair_no = 0
    attempts = 0
    prog = Progress(1000, "new values")
    while pair_no < 1000:
        attempts += 1
        if attempts > 1000 * 5000:
            raise RuntimeError(f"test_new_values stuck at pair {pair_no}")
        c_calls = pair_no % 3 + 1
        names = by_calls[c_calls]
        name = names[(pair_no * 7 + attempts) % len(names)]
        s = by[name]
        r = D.rng(p.seed, "test_new_values", pair_no, attempts)
        c = make_candidate(r, s, "test")
        if c is None:
            stats["sample"] += 1
            continue
        called = F.get_at(c["main"], F.calls_in(c["main"])[0])[1]
        body = next(f["body"] for f in c["fns"] if f["name"] == called)
        if not (has_two_digit(c["main"]) or has_two_digit(body)):
            stats["no two-digit"] += 1
            continue
        stats["candidates"] += 1
        reason = check_candidate(c, env, used_keys, used_code, value_counts)
        if reason:
            stats[reason] += 1
            continue
        partner = None
        for _ in range(200):
            m2 = F.relit_main(c["main"], r)
            if F.main_lits(m2) == F.main_lits(c["main"]):
                continue
            c2 = candidate_from(c["fns"], m2, s)
            if c2["v"] is None or c2["v"] == c["v"]:
                continue
            if check_candidate(c2, env, used_keys, used_code, value_counts):
                continue
            if c2["key"] == c["key"]:
                continue
            partner = c2
            break
        if partner is None:
            stats["no partner"] += 1
            continue
        if value_counts[c["v"]] >= 10 or value_counts[partner["v"]] >= 10:
            stats["rule12"] += 1
            continue
        df, uf, words = F.func_phrasing(p, "test_new_values", F.canon(c["fns"], c["main"]))
        for cc in (c, partner):
            rows.append(commit_candidate(cc, p, "test_new_values", len(rows),
                                         form_class[name], "trained", doses[name], env,
                                         used_keys, used_code, value_counts,
                                         def_frame=df, use_frame=uf, words=words))
            structures.append((cc["fns"], cc["main"]))
        rows[-2]["pair"] = pair_no
        rows[-1]["pair"] = pair_no
        pair_no += 1
        stats["accepted"] += 1
        prog.tick(pair_no)
    return rows, structures, stats


def gen_unseen_phrasings(p, nv_rows, structures):
    rows = []
    for i, (nv, (fns, main)) in enumerate(zip(nv_rows, structures)):
        pair = nv["pair"]
        words = nv["style"] == "words"
        if h(SEED, "wording", pair) % 2 == 0:
            def_frame = 49 + h(SEED, "unseen-def", pair) % 4
            use_frame = nv["phrasing"]
            wording = "definition"
        else:
            def_frame = nv["def_phrasing"]
            use_frame = 37 + h(SEED, "unseen-use", pair) % 4
            wording = "use"
        s = {"skeleton": nv["skeleton"], "calls": nv["n_calls"]}
        row = make_func2_row("test_unseen_phrasings", i, fns, main, s,
                             nv["form_class"], nv["tier"], nv["dose"], def_frame,
                             use_frame, words, len_rows=nv["len_rows"],
                             novel_ngram=nv["novel_ngram"])
        row["in_envelope"] = True
        row["pair"] = pair
        row["wording"] = wording
        rows.append(row)
    return rows


def gen_new_fillings(p, split, by, form_class, doses, env, used_keys, used_code):
    rows = []
    stats = {"ops": Counter(), "callee": Counter()}
    value_counts = Counter()
    prog = Progress(2000, "new fillings")
    op_names = sorted(n for n in split["trained"] if by[n]["ops"] >= 2)
    callee_names = sorted(n for n in split["trained"]
                          if by[n]["calls"] >= 2 and len(set(by[n]["arities"])) == 1)
    for kind, names, want in (("ops", op_names, 1000), ("callee", callee_names, 1000)):
        r = D.rng(p.seed, "test_new_fillings", kind)
        st = stats[kind]
        got = attempts = 0
        while got < want:
            attempts += 1
            if attempts > want * 3000:
                raise RuntimeError(f"test_new_fillings {kind} stuck at {got}")
            name = names[(got + attempts - 1) % len(names)]
            s = by[name]
            c = make_candidate(r, s, "train", ops_held=(kind == "ops"),
                               callee_held=(kind == "callee"),
                               force_two_same=(kind == "callee"))
            if c is None:
                st["sample"] += 1
                continue
            st["candidates"] += 1
            reason = check_candidate(c, env, used_keys, used_code, value_counts)
            if reason:
                st[reason] += 1
                continue
            tier = "fill_ops" if kind == "ops" else "fill_functions"
            rows.append(commit_candidate(c, p, "test_new_fillings", len(rows),
                                         form_class[name], tier, doses[name], env,
                                         used_keys, used_code, value_counts))
            got += 1
            st["accepted"] += 1
            prog.tick(len(rows))
    return rows, stats


def gen_new_bodies(p, split, by, form_class, doses, env, used_keys, used_code):
    rows, stats = [], {}
    value_counts = Counter()
    names = sorted(split["trained"])
    prog = Progress(600, "new bodies")
    combos = [(shape, inner + outer) for shape in ("LN", "RN")
              for inner, outer in G.HELD_OUT[shape]]
    for shape, ops in combos:
        label = f"{shape}:{ops}"
        r = D.rng(p.seed, "test_new_bodies", label)
        st = Counter()
        stats[label] = st
        got = attempts = 0
        while got < 100:
            attempts += 1
            if attempts > 100 * 3000:
                raise RuntimeError(f"test_new_bodies {label} stuck at {got}")
            name = names[(got + attempts - 1) % len(names)]
            c = make_candidate(r, by[name], "train", fixed_body=(shape, ops))
            if c is None:
                st["sample"] += 1
                continue
            st["candidates"] += 1
            reason = check_candidate(c, env, used_keys, used_code, value_counts)
            if reason:
                st[reason] += 1
                continue
            rows.append(commit_candidate(c, p, "test_new_bodies", len(rows),
                                         form_class[name], "new_body", doses[name], env,
                                         used_keys, used_code, value_counts))
            got += 1
            st["accepted"] += 1
            prog.tick(len(rows))
    return rows, stats


def gen_skeleton_rows(p, split_name, names, count, by, form_class_value, dose_value,
                      env, used_keys, used_code, rule17_index, ngram_sets, tier,
                      value_counts, overall=False):
    rows, stats = [], {}
    prog = Progress(len(names) * count, split_name)
    for name in names:
        s = by[name]
        sk = s["skeleton"]
        r = D.rng(p.seed, split_name, sk)
        st = Counter()
        stats[sk] = st
        novel = novel_ngram(s, ngram_sets)
        got = attempts = 0
        while got < count:
            attempts += 1
            if attempts > count * 5000:
                raise RuntimeError(f"{split_name} {sk} stuck at {got}")
            c = make_candidate(r, s, "train")
            if c is None:
                st["sample"] += 1
                continue
            st["candidates"] += 1
            reason = check_candidate(c, env, used_keys, used_code, value_counts,
                                     rule17_index=rule17_index, overall=overall)
            if reason:
                st[reason] += 1
                continue
            rows.append(commit_candidate(c, p, split_name, len(rows), form_class_value,
                                         tier, dose_value, env, used_keys, used_code,
                                         value_counts, novel=novel))
            got += 1
            st["accepted"] += 1
            prog.tick(len(rows))
    return rows, stats


def gen_beyond(p, five_sel, four_pool, env, used_keys, used_code, rule17_index,
               ngram_sets):
    rows = []
    stats = {}
    value_counts = Counter()
    prog = Progress(len(five_sel) * 5 + len(four_pool) * 11, "beyond")
    for group, skeletons, count, tier in (("five_node", five_sel, 5, "beyond_op"),
                                          ("four_call", four_pool, 11, "beyond_call")):
        for s in skeletons:
            sk = s["skeleton"]
            r = D.rng(p.seed, "test_beyond", group, sk)
            st = Counter()
            stats[f"{group}:{sk}"] = st
            novel = novel_ngram(s, ngram_sets)
            got = attempts = 0
            while got < count:
                attempts += 1
                if attempts > count * 5000:
                    raise RuntimeError(f"test_beyond {sk} stuck at {got}")
                c = make_candidate(r, s, "train")
                if c is None:
                    st["sample"] += 1
                    continue
                st["candidates"] += 1
                reason = check_candidate(c, env, used_keys, used_code, value_counts,
                                         rule17_index=rule17_index, overall=True)
                if reason:
                    st[reason] += 1
                    continue
                rows.append(commit_candidate(c, p, "test_beyond", len(rows), "beyond",
                                             tier, 0, env, used_keys, used_code,
                                             value_counts, novel=novel))
                got += 1
                st["accepted"] += 1
                prog.tick(len(rows))
    return rows, stats


def gen_probes(p, split, by, env, used_keys, used_code, rule17_index, ngram_sets,
               five_sel, four_pool):
    probes = {}
    # 3 per tier-B skeleton, plus one extra for the first three by hash.
    names = sorted(split["tier_b"])
    extra = set(sorted(names, key=lambda n: h(SEED, "probe-extra", n))[:3])
    rows = []
    value_counts = Counter()
    prog = Progress(180, "probe new skeletons")
    for name in names:
        s = by[name]
        want = 3 + (name in extra)
        r = D.rng(p.seed, "probe_new_skeletons", name)
        novel = novel_ngram(s, ngram_sets)
        got = attempts = 0
        while got < want:
            attempts += 1
            if attempts > want * 5000:
                raise RuntimeError(f"probe_new_skeletons {name} stuck")
            c = make_candidate(r, s, "train")
            if c is None:
                continue
            if check_candidate(c, env, used_keys, used_code, value_counts,
                               rule17_index=rule17_index):
                continue
            rows.append(commit_candidate(c, p, "probe_new_skeletons", len(rows),
                                         "tier_b", "new_skeleton", 0, env,
                                         used_keys, used_code, value_counts, novel=novel))
            got += 1
            prog.tick(len(rows))
    probes["probe_new_skeletons"] = rows
    # 25 beyond skeletons x 4, mixed arms.
    pool = list(five_sel) + list(four_pool)
    pool.sort(key=lambda s: h(SEED, "probe-beyond", s["skeleton"]))
    chosen = pool[:25]
    rows = []
    value_counts = Counter()
    prog = Progress(100, "probe beyond")
    for s in chosen:
        tier = "beyond_op" if s in five_sel else "beyond_call"
        r = D.rng(p.seed, "probe_beyond", s["skeleton"])
        novel = novel_ngram(s, ngram_sets)
        got = attempts = 0
        while got < 4:
            attempts += 1
            if attempts > 4 * 5000:
                raise RuntimeError(f"probe_beyond {s['skeleton']} stuck")
            c = make_candidate(r, s, "train")
            if c is None:
                continue
            if check_candidate(c, env, used_keys, used_code, value_counts,
                               rule17_index=rule17_index, overall=True):
                continue
            rows.append(commit_candidate(c, p, "probe_beyond", len(rows), "beyond",
                                         tier, 0, env, used_keys, used_code,
                                         value_counts, novel=novel))
            got += 1
            prog.tick(len(rows))
    probes["probe_beyond"] = rows
    return probes


# --------------------------------------------------------------------------
# Parser for the canonical text of a body or main expression
# --------------------------------------------------------------------------
def parse_expr(text, body=False):
    tokens = re.findall(r"[A-Za-z]+|\d+|[+\-*,()]", text)
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        tok = peek()
        if tok is None:
            raise ValueError(f"unexpected end of {text!r}")
        pos[0] += 1
        return tok

    def primary():
        tok = take()
        if tok == "(":
            e = expression()
            if take() != ")":
                raise ValueError(f"missing ) in {text!r}")
            return e
        if tok.isdigit():
            return int(tok)
        if body and tok in ("x", "y"):
            return tok
        if tok in ("f", "g"):
            if take() != "(":
                raise ValueError(f"missing ( after {tok} in {text!r}")
            args = []
            if peek() != ")":
                while True:
                    args.append(expression())
                    if peek() == ",":
                        take()
                        continue
                    break
            if take() != ")":
                raise ValueError(f"missing ) in call in {text!r}")
            return ("call", tok, tuple(args))
        raise ValueError(f"unexpected token {tok!r} in {text!r}")

    def expression():
        left = primary()
        if peek() in OPS:
            op = take()
            return (op, left, primary())
        return left

    out = expression()
    if pos[0] != len(tokens):
        raise ValueError(f"trailing tokens in {text!r}: {tokens[pos[0]:]}")
    return out


def parse_functions(records):
    return [{"name": f["name"], "params": tuple(f["params"]),
             "body": parse_expr(f["body"], body=True), "shape": f["shape"],
             "ops": f["ops"]} for f in records]


# --------------------------------------------------------------------------
# Paired controls: same functions, a trained anchor/bulk skeleton with the
# same call and operation counts, the same target length where one exists.
# --------------------------------------------------------------------------
def control_skeleton_options(held_s, fns, form_class, split, by):
    have = {len(f["params"]) for f in fns}
    out = []
    for name in split["trained"]:
        cls = form_class[name]
        if cls not in ("anchor1", "anchor2", "anchor3", "bulk"):
            continue
        s = by[name]
        if s["calls"] != held_s["calls"]:
            continue
        # The `ops` field holds top-level operations only, so a control may
        # need a different number of internal operations to carry the same
        # top-level signs (66 tier-B rows have no top-level operation at all).
        if not set(s["arities"]) <= have:
            continue
        out.append(s)
    return out


def main_base_and_lits(s):
    n_lits_ = sum(1 for b in s["layout"] if b.startswith("L") and b[1:].isdigit())
    base = sum((1 + 2) if b.startswith("L") and b[1:].isdigit() else 1 for b in s["layout"])
    return base, n_lits_


def load_legacy_sources(legacy_dir):
    sources, hashes = {}, {}
    used_keys, used_code = set(), set()
    for fname in ("test_new_combinations", "test_deeper", "probe_new_combinations"):
        path = Path(legacy_dir) / f"{fname}.jsonl"
        hashes[fname] = hashlib.sha256(path.read_bytes()).hexdigest()
        parsed = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            fns = parse_functions(row["functions"])
            main = parse_expr(row["expr"])
            used_keys.add(F.program_key(fns, main))
            used_code.add(row["code_hex"])
            parsed.append((row, fns, main))
        sources[fname] = parsed
    return sources, used_keys, used_code, hashes


def build_legacy_rows(sources, split, by, form_class, doses, env, ngram_sets):
    rows = []
    for fname in ("test_new_combinations", "test_deeper"):
        for row, fns, main in sources[fname][::2]:
            sk = skeleton(main)
            s = by.get(sk)
            if s is None:
                s = describe_tree(main)
            if sk in split["trained"]:
                tier, fc = "trained", form_class[sk]
            elif sk in split["tier_b"]:
                tier, fc = "new_skeleton", "tier_b"
            elif sk in split["middle"]:
                tier, fc = "new_triple", "middle"
            else:
                tier, fc = "beyond_op", "beyond"
            out = dict(row)
            out["old_id"] = row["id"]
            out["old_combo"] = row["combo"]
            out["old_family"] = row["shape"]
            out["shape"] = str(row["n_calls"])
            out["skeleton"] = sk
            out["form_class"] = fc
            out["dose"] = doses.get(sk, 0)
            out["tier"] = tier
            out["pattern"] = "".join(str(c["position"]) for c in row["calls"])
            out["novel_ngram"] = novel_ngram(s, ngram_sets)
            arity_of = {f["name"]: len(f["params"]) for f in row["functions"]}
            out["name_needed"] = row["n_functions"] == 2 and len(
                {arity_of[c["target"]] for c in row["calls"]}) == 1
            out["len_rows"] = len_rows_for(row, env)
            out["in_envelope"] = row_in_envelope(row, env)
            out["held_out_combo"] = tier != "trained"
            out["control_of"] = None
            out["control_matched"] = None
            rows.append(out)
    return rows


def plan_old(p):
    used_old = set()
    retention = F.plan_retention(p, used_old)
    trees = F.plan_old_train(p, used_old)
    old = F.assign_old_rows(p, TRAIN_FILE, trees)
    for row in retention:
        add_old_fields(row)
    for row in old:
        add_old_fields(row)
    return retention, old, used_old


def validation_coverage2(rows):
    old = {r["shape"] for r in rows if r["task"] != TASK}
    missing = set()
    if old != {"L", "B", "LN", "RN"}:
        missing.add(("old", tuple(sorted({"L", "B", "LN", "RN"} - old))))
    counts = Counter(r["n_calls"] for r in rows if r["task"] == TASK)
    for c in (1, 2, 3):
        if counts[c] < 50:
            missing.add(("calls", c, counts[c]))
    return missing, {"old_shapes": dict(sorted(Counter(
        r["shape"] for r in rows if r["task"] != TASK).items())),
        "call_counts": dict(sorted(counts.items()))}


def reindex(split, rows):
    for i, row in enumerate(rows):
        row["id"] = f"{split}-{i:0{ID_WIDTH}d}"
    return rows


def check_skeleton_toolchain(cat, five_pool, four_pool):
    """Assemble, run and emulate 1,825 programs: every trained-size skeleton
    twice, all 899 five-node skeletons once, and every four-call skeleton twice.

    This is the toolchain gate of the proposal, which the chair measured as
    790 + 899 + 136 programs with zero differences.
    """
    objdump = next((t for t in D.OBJDUMPS if __import__("shutil").which(t)), None)
    if objdump is None:
        return {"ran": False, "reason": "no objdump"}
    mismatches = []
    examples = []
    jobs = ([(s, "trained", rep) for s in cat for rep in range(2)]
            + [(s, "five_node", 0) for s in five_pool]
            + [(s, "four_call", rep) for s in four_pool for rep in range(2)])
    prog = Progress(len(jobs), "skeleton toolchain")
    for i, (s, kind, rep) in enumerate(jobs):
        prog.tick(i + 1)
        r = random.Random(h(SEED, "toolchain", kind, s["skeleton"], rep))
        x = sample_program(r, s, "train")
        if x is None:
            mismatches.append({"sample": s["skeleton"]})
            continue
        fns, main = x
        built = F.build(fns, main)
        asm = G.assembled_bytes(F.asm_program(fns, main), objdump)
        v = F.value(fns, main)
        if asm != built["code"]:
            mismatches.append({"assembly": s["skeleton"]})
        got = elf.run(elf.build(built["code"])).exit_value
        if got != v:
            mismatches.append({"qemu": s["skeleton"], "want": v, "got": got})
        if F.emu_run(built["code"]) != v:
            mismatches.append({"emulator": s["skeleton"]})
        if len(examples) < 22:
            examples.append({"skeleton": s["skeleton"],
                             "prompt": F.prompt(fns, main, 41, 25, False),
                             "value": v, "target_hex": elf.to_hex(elf.build(built["code"]))})
    return {"ran": True, "skeletons": len(jobs), "programs": len(jobs),
            "examples": examples, "mismatch_count": len(mismatches),
            "mismatches": mismatches[:20]}


def self_checks(rows_by_split, split, by, p):
    errors = []
    if len(split["trained"]) != 320 or len(split["tier_b"]) != 59 or len(split["middle"]) != 16:
        errors.append("split counts differ from 320/59/16")
    missing_protected = split["protected"] - split["trained"]
    if missing_protected:
        errors.append(f"protected skeletons not trained: {sorted(missing_protected)[:5]}")
    train = rows_by_split[TRAIN_FILE]
    for row in train:
        if row["task"] != TASK:
            continue
        if row["skeleton"] not in split["trained"]:
            errors.append(f"held-out skeleton in training: {row['id']} {row['skeleton']}")
            break
        if any(t in ngrams(by[row["skeleton"]]["layout"], 3) for t in MIDDLE_TRIPLES):
            errors.append(f"reserved triple in training: {row['id']}")
            break
        if len(row["target_hex"]) > CAP:
            errors.append(f"training target over cap: {row['id']}")
            break
        if any(F.reserved(v) for v in row["operands"]):
            errors.append(f"reserved literal in training: {row['id']}")
            break
    for name, want in EXPECTED_ROWS.items():
        got = len(rows_by_split.get(name, []))
        if got != want:
            errors.append(f"{name}: {got} rows, expected {want}")
    seen = {}
    for name, rows in rows_by_split.items():
        for row in rows:
            other = seen.setdefault(row["target_hex"], (name, row["id"]))
            if other[1] != row["id"] and {other[0], name} != {"test_new_values",
                                                              "test_unseen_phrasings"}:
                errors.append(f"target of {row['id']} repeats {other[1]}")
                break
        if errors and errors[-1].startswith("target of"):
            break
    tail = train[-VALIDATION_TAIL:]
    missing, coverage = validation_coverage2(tail)
    if missing:
        errors.append(f"validation coverage: {sorted(missing)}")
    if any(len(r["target_hex"]) > 1000 for rows in rows_by_split.values() for r in rows):
        errors.append("a target is above 1000 hex digits")
    return {"errors": errors, "validation_coverage": coverage}


def jsonable_stats(stats):
    if isinstance(stats, Counter):
        return {str(k): v for k, v in sorted(stats.items(), key=lambda kv: str(kv[0]))}
    if isinstance(stats, dict):
        return {str(k): jsonable_stats(v) for k, v in stats.items()}
    return stats


def envelope_manifest(env):
    return {
        "target_lengths": sorted(f"{c},{v}" for c, v in env["len"]),
        "entry_offsets": sorted(env["entry"]),
        "call_distances": sorted(f"{c},{k},{v}" for c, k, v in env["off"]),
        "counts": {"len": {f"{c},{v}": n for (c, v), n in sorted(env["counts_len"].items())},
                   "entry": {str(v): n for v, n in sorted(env["counts_entry"].items())},
                   "off": {f"{c},{k},{v}": n for (c, k, v), n in sorted(env["counts_off"].items())}},
    }


def gen_controls(p, held_rows, split, by, form_class, doses, env, used_keys,
                 used_code, split_name):
    rows, stats = [], Counter()
    value_counts = Counter()
    prog = Progress(len(held_rows), f"{split_name} controls")
    for held in held_rows:
        fns = [{"name": f["name"], "params": tuple(f["params"]),
                "body": parse_expr(f["body"], body=True), "shape": f["shape"],
                "ops": f["ops"]} for f in held["functions"]]
        # The ops field of a row holds top-level operations only; the skeleton
        # record holds every operation, including those inside arguments.
        held_main = parse_expr(held["expr"])
        held_s = by.get(held["skeleton"])
        if held_s is None:
            held_s = {"calls": held["n_calls"], "ops": n_ops(held_main),
                      "arities": arities(held_main)}
        held_top = F.main_ops(held_main)
        held_internal = internal_ops(held_main)
        options = [s for s in control_skeleton_options(held_s, fns, form_class, split, by)
                   if len(top_ops(s["tree"])) == len(held_top)]
        if not options:
            raise RuntimeError(f"no control skeleton for {held['id']}")
        entry = held["entry_offset"]
        desired = len(held["target_hex"])
        held_total_ops = held_s["ops"]
        scored = []
        for s in options:
            base, n_lits_ = main_base_and_lits(s)
            full = 240 + 2 * entry + 8 * base
            diff = desired - full
            # A two-digit literal adds two instructions, hence 16 hex digits.
            exact = diff % 16 == 0 and 0 <= diff // 16 <= n_lits_
            scored.append((0 if exact else 1, abs(diff) if not exact else 0,
                           abs(s["ops"] - held_total_ops),
                           h(SEED, "control", held["id"], s["skeleton"]), s, diff // 16))
        scored.sort(key=lambda x: x[:4])
        found = None
        for exact_flag, _, _, _, s, d2 in scored:
            r = D.rng(p.seed, "control", held["id"], s["skeleton"])
            base, n_lits_ = main_base_and_lits(s)
            full = 240 + 2 * entry + 8 * base
            if exact_flag == 0:
                d_values = [d2]
            else:
                # The held length may be unreachable; try every literal count
                # so the control can still land inside the training envelope.
                d_values = sorted(range(n_lits_ + 1),
                                  key=lambda d: (abs(full + 16 * d - desired), d))
            for d in d_values:
                for _ in range(60):
                    # The control keeps the held row's function definitions, so
                    # the call sites must be assignable to those very functions.
                    pat = choose_pattern(r, s, fns, False)
                    if pat is None:
                        continue
                    if any(len(fns[pos]["params"]) != arity
                           for pos, arity in zip(pat, s["arities"])):
                        continue
                    ops = control_ops(s["tree"], held_top, held_internal, r)
                    if ops is None:
                        continue
                    two = set(r.sample(range(n_lits_), d)) if d else set()
                    counter = [0]

                    def lit_fn():
                        k = counter[0]
                        counter[0] += 1
                        return r.choice(F.UNRES2) if k in two else r.randint(2, 9)

                    names = iter(fns[p]["name"] for p in pat)
                    main = instantiate_main(s["tree"], names, iter(ops), lit_fn)
                    c = candidate_from(fns, main, s)
                    if c["v"] is None or len(c["target"]) > CAP:
                        continue
                    reason = check_candidate(c, env, used_keys, used_code, value_counts)
                    if reason:
                        continue
                    row = commit_candidate(c, p, split_name, len(rows), form_class[s["skeleton"]],
                                           "trained", doses[s["skeleton"]], env, used_keys,
                                           used_code, value_counts)
                    row["control_of"] = held["id"]
                    row["control_matched"] = 2 if len(c["target"]) == desired else 1
                    rows.append(row)
                    stats[f"matched_{row['control_matched']}"] += 1
                    prog.tick(len(rows))
                    found = row
                    break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            raise RuntimeError(f"no control for {held['id']} ({held['skeleton']})")
    return rows, stats


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--legacy-dir", type=Path,
                    default=Path("dataset/processed/func"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    p = parse_args(argv)
    t_start = time.perf_counter()
    timings = {}

    def timed(name, fn):
        t = time.perf_counter()
        result = fn()
        timings[name] = round(time.perf_counter() - t, 3)
        D.say(f"  done in {timings[name]:.1f}s")
        return result

    D.say(f"func2 minimal-ELF dataset -> {p.out}")
    D.say(f"seed {p.seed}, workers {p.workers}")
    if not elf.qemu_available():
        D.say(f"ERROR: {elf.QEMU} not on PATH")
        return 1

    D.say("\n[1/8] skeleton universe and split")
    all3, cat, by, five_pool, four_pool = build_universe()
    split = compute_split(cat, by)
    form_class, dose_quota, dose_quotas = assign_doses(split, by)
    five_sel, four_pool = select_beyond(five_pool, four_pool)
    assert len(five_pool) == 899 and len(four_pool) == 68, (len(five_pool), len(four_pool))
    contract = make_contract(split, by, form_class, dose_quota, dose_quotas,
                             five_pool, five_sel, four_pool)
    p.out.mkdir(parents=True, exist_ok=True)
    contract_text = json.dumps(contract, indent=1) + "\n"
    (p.out / "contract.json").write_text(contract_text)
    D.say(f"  trained {len(split['trained'])}, tier B {len(split['tier_b'])}, "
          f"middle {len(split['middle'])}, anchors {len(split['anchors'])}, "
          f"protected {len(split['protected'])}; beyond {len(five_sel)}+{len(four_pool)}")

    D.say("\n[2/8] toolchain: run 1 checks, then every skeleton")
    toolchain = timed("toolchain_s", lambda: F.check_toolchain(p.workers))
    if not toolchain.get("ran"):
        D.say(f"ERROR: toolchain check did not run: {toolchain.get('reason')}")
        return 1
    if toolchain["mismatch_count"]:
        D.say(f"ERROR: run 1 toolchain mismatches: {toolchain['mismatches']}")
        return 1
    skeleton_tc = timed("skeleton_toolchain_s",
                        lambda: check_skeleton_toolchain(cat, five_pool, four_pool))
    if not skeleton_tc.get("ran") or skeleton_tc["mismatch_count"]:
        D.say(f"ERROR: skeleton toolchain: {skeleton_tc.get('mismatches')}")
        return 1
    D.say(f"  {skeleton_tc['programs']} programs assembled and ran; "
          f"{len(skeleton_tc['examples'])} examples recorded")

    D.say("\n[3/8] legacy sources and old rows")
    sources, used_keys, used_code, source_hashes = load_legacy_sources(p.legacy_dir)
    legacy_excluded = len(used_keys)
    retention_rows, old_rows, used_old = plan_old(p)
    D.say(f"  legacy excluded programs {legacy_excluded:,}; retention {len(retention_rows):,}; "
          f"old training {len(old_rows):,}")

    D.say("\n[4/8] function training rows: quotas, top-up, fill")
    base_rows, doses, base_stats = timed(
        "base_train_s", lambda: generate_base_training(
            p, split, by, form_class, dose_quota, used_keys, used_code))
    topup_rows, topup_stats = timed(
        "topup_s", lambda: generate_topup(
            p, split, by, form_class, dose_quota, used_keys, used_code,
            base_rows, doses))
    func_rows = base_rows + topup_rows
    for row in func_rows:
        row["dose"] = doses[row["skeleton"]]
    D.say(f"  base {len(base_rows):,}, top-up kept {topup_stats['topup_kept']:,}, "
          f"fill {topup_stats['fill']:,}; thin len {topup_stats['thin_len_before']}->"
          f"{topup_stats['thin_len_after']}, thin off {topup_stats['thin_off_before']}->"
          f"{topup_stats['thin_off_after']}")

    D.say("\n[5/8] shuffle, validation tail, envelope")
    rows = old_rows + func_rows
    assert len(rows) == N_TRAIN
    for attempt in range(1000):
        order = G.shuffled(rows, D.rng(p.seed, "order", TRAIN_FILE, attempt))
        missing, coverage = validation_coverage2(order[-VALIDATION_TAIL:])
        if not missing:
            break
    else:
        D.say(f"ERROR: validation tail cannot cover: {sorted(missing)}")
        return 1
    train_rows = reindex(TRAIN_FILE, order)
    env = compute_envelope(train_rows[:N_TRAIN - VALIDATION_TAIL])
    for row in train_rows:
        if row["task"] == TASK:
            row["in_envelope"] = row_in_envelope(row, env)
            row["len_rows"] = len_rows_for(row, env)
    validation = {"file": TRAIN_FILE, "rows": VALIDATION_TAIL, "reshuffles": attempt,
                  "shape_histogram": D.count_by(r["shape"] for r in train_rows[-VALIDATION_TAIL:]),
                  "coverage": coverage}
    D.say(f"  envelope {len(env['len'])} (calls,length), {len(env['entry'])} entries, "
          f"{len(env['off'])} (calls,ordinal,distance); reshuffles {attempt}")
    ngram_sets = trained_ngram_sets(split, by)
    rule17_index = build_rule17_index(split, by)

    D.say("\n[6/8] test files and probes")
    trained_forms, tf_stats = timed(
        "trained_forms_s", lambda: gen_trained_forms(
            p, split, by, form_class, doses, env, used_keys, used_code))
    nv_rows, nv_structures, nv_stats = timed(
        "new_values_s", lambda: gen_new_values(
            p, split, by, form_class, doses, env, used_keys, used_code))
    nv_rows = reindex("test_new_values", nv_rows)
    unseen_rows = reindex("test_unseen_phrasings",
                          gen_unseen_phrasings(p, nv_rows, nv_structures))
    D.say(f"  test_new_values {len(nv_rows):,}; test_unseen_phrasings {len(unseen_rows):,}")
    fill_rows, fill_stats = timed(
        "new_fillings_s", lambda: gen_new_fillings(
            p, split, by, form_class, doses, env, used_keys, used_code))
    body_rows, body_stats = timed(
        "new_bodies_s", lambda: gen_new_bodies(
            p, split, by, form_class, doses, env, used_keys, used_code))
    new_skeletons, ns_stats = timed(
        "new_skeletons_s", lambda: gen_skeleton_rows(
            p, "test_new_skeletons", sorted(split["tier_b"]), 33, by, "tier_b", 0,
            env, used_keys, used_code, rule17_index, ngram_sets, "new_skeleton", Counter()))
    new_skeletons = reindex("test_new_skeletons", new_skeletons)
    control_rows, control_stats = timed(
        "control_s", lambda: gen_controls(
            p, new_skeletons, split, by, form_class, doses, env, used_keys,
            used_code, "test_control"))
    control_rows = reindex("test_control", control_rows)
    new_triples, nt_stats = timed(
        "new_triples_s", lambda: gen_skeleton_rows(
            p, "test_new_triples", sorted(split["middle"]), 33, by, "middle", 0,
            env, used_keys, used_code, rule17_index, ngram_sets, "new_triple", Counter()))
    new_triples = reindex("test_new_triples", new_triples)
    triple_control, triple_control_stats = timed(
        "triple_control_s", lambda: gen_controls(
            p, new_triples, split, by, form_class, doses, env, used_keys,
            used_code, "test_new_triples_control"))
    triple_control = reindex("test_new_triples_control", triple_control)
    beyond_rows, beyond_stats = timed(
        "beyond_s", lambda: gen_beyond(
            p, five_sel, four_pool, env, used_keys, used_code, rule17_index, ngram_sets))
    probes = timed("probes_s", lambda: gen_probes(
        p, split, by, env, used_keys, used_code, rule17_index, ngram_sets,
        five_sel, four_pool))
    legacy_rows = build_legacy_rows(sources, split, by, form_class, doses, env, ngram_sets)
    legacy_rows = reindex("test_legacy", legacy_rows)
    D.say(f"  trained forms {len(trained_forms):,}; fillings {len(fill_rows):,}; "
          f"bodies {len(body_rows):,}; new skeletons {len(new_skeletons):,}; "
          f"controls {len(control_rows):,}; triples {len(new_triples):,}; "
          f"beyond {len(beyond_rows):,}; legacy {len(legacy_rows):,}")

    rows_by_split = {
        TRAIN_FILE: train_rows,
        "test_trained_forms": trained_forms,
        "test_new_values": nv_rows,
        "test_unseen_phrasings": unseen_rows,
        "test_new_fillings": fill_rows,
        "test_new_bodies": body_rows,
        "test_new_skeletons": new_skeletons,
        "test_control": control_rows,
        "test_new_triples": new_triples,
        "test_new_triples_control": triple_control,
        "test_beyond": beyond_rows,
        "test_legacy": legacy_rows,
        "test_retention": retention_rows,
        "probe_new_skeletons": probes["probe_new_skeletons"],
        "probe_beyond": probes["probe_beyond"],
    }

    D.say("\n[7/8] self-checks")
    checks = self_checks(rows_by_split, split, by, p)
    if checks["errors"]:
        for err in checks["errors"][:20]:
            D.say(f"ERROR: {err}")
        return 1
    D.say("  split, protected, training, file sizes, targets, validation: OK")

    D.say("\n[8/8] QEMU on every distinct program, then write")
    execution = timed("execute_s", lambda: F.execute_all(p, rows_by_split))
    D.say(f"  {execution['distinct_programs']:,} distinct programs, "
          f"{execution['passed']:,} passed, {execution['failed']} failed")
    if execution["failed"] or execution["bad_returncode"]:
        D.say(f"ERROR: {execution['first_failures']}")
        return 1

    stats = {f"{name}.jsonl": F.file_stats(rows_) for name, rows_ in rows_by_split.items()}
    target_lengths = {name: sorted({len(r["target_hex"]) for r in rows_})
                      for name, rows_ in rows_by_split.items()}
    support = {str(n): {" ".join(g): c for g, c in sorted(Counter(
        g for name in split["trained"] for g in ngrams(by[name]["layout"], n)).items())}
        for n in (2, 3)}
    acceptance = {"test_trained_forms": tf_stats, "test_new_values": nv_stats,
                  "test_new_fillings": fill_stats, "test_new_bodies": body_stats,
                  "test_new_skeletons": ns_stats, "test_new_triples": nt_stats,
                  "test_beyond": beyond_stats}
    timings["total_s"] = round(time.perf_counter() - t_start, 3)
    manifest = {
        "task": TASK,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(p).items())},
        "seed": p.seed,
        "phrasings": G.ALL_PHRASINGS,
        "L_phrasings": list(D.PHRASINGS),
        "expr_frames": G.EXPR_FRAMES,
        "def_frames": F.DEF_FRAMES,
        "seen_phrasings": {"L": list(D.SEEN_PHRASINGS), "expr": list(G.EXPR_SEEN),
                           "def": list(F.DEF_SEEN)},
        "held_out_phrasings": {"L": list(D.HELD_OUT_PHRASINGS),
                               "expr": list(G.EXPR_HELD_OUT), "def": list(F.DEF_HELD)},
        "train_splits": [TRAIN_FILE],
        "test_splits": list(TEST_SPLITS),
        "probe_splits": list(PROBE_SPLITS),
        "paired_test_splits": PAIRED,
        "reserved_operands": {
            "rule": "v >= 1000 and splitmix64(v + 20261209) % 5 == 0, or "
                    "10 <= v <= 99 and splitmix64(v + 20261210) % 3 == 0",
            "old_seed": 20261209, "two_digit_seed": 20261210,
            "two_digit_values": F.RES2, "two_digit_unreserved_count": len(F.UNRES2)},
        "instruction_table": G.INSTRUCTION_TABLE + [
            {"asm": asm, "hex": blob.hex(), "source": "assembler"}
            for asm, blob in F.NEW_WORDS.items()],
        "jal_formula": "u = imm & 0x1FFFFF; word = ((u>>20)&1)<<31 | ((u>>1)&0x3FF)<<21 | "
                       "((u>>11)&1)<<20 | ((u>>12)&0xFF)<<12 | rd<<7 | 0x6F",
        "size_field": "true",
        "max_nodes": MAX_NODES,
        "contract_sha256": hashlib.sha256(contract_text.encode()).hexdigest(),
        "envelope_floor": ENVELOPE_FLOOR,
        "envelope": envelope_manifest(env),
        "training_mix": {"L": N_L, "expressions": N_EXPR, "functions": N_FUNC,
                         "classes": CLASS_QUOTA, "base_function_rows": BASE_FUNC_ROWS,
                         "topup_fill": TOPUP_ROWS, "cap": CAP},
        "topup": jsonable_stats(topup_stats),
        "base_training": jsonable_stats(base_stats),
        "skeleton_rows": {name: doses[name] for name in sorted(split["trained"])},
        "dose_by_skeleton": {name: doses[name] for name in sorted(split["trained"])},
        "rows_per_class": dict(Counter({
            cls: sum(doses[n] for n in split["trained"] if form_class[n] == cls)
            for cls in CLASSES})),
        "pair_triple_support": support,
        "acceptance": jsonable_stats(acceptance),
        "control": {"test_new_skeletons": jsonable_stats(control_stats),
                    "test_new_triples": jsonable_stats(triple_control_stats)},
        "source_hashes": source_hashes,
        "legacy": {"rows": len(legacy_rows),
                   "by_tier": D.count_by(r["tier"] for r in legacy_rows),
                   "by_old_family": D.count_by(r["old_family"] for r in legacy_rows),
                   "excluded_programs": legacy_excluded},
        "files": stats,
        "shape_histograms": {name: s["by_shape"] for name, s in stats.items()},
        "combo_histograms": {name: s["by_combo"] for name, s in stats.items()},
        "target_hex_lengths": target_lengths,
        "validation": validation,
        "checks": {"self": checks, "toolchain": toolchain,
                   "skeleton_toolchain": {k: v for k, v in skeleton_tc.items() if k != "examples"},
                   "examples": skeleton_tc["examples"], "execution": execution},
        "rows_planned": {f"{name}.jsonl": len(rows_) for name, rows_ in rows_by_split.items()},
        "git": {"commit": D.git("rev-parse", "HEAD"),
                "branch": D.git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(D.git("status", "--porcelain")),
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "elf_module_sha256": hashlib.sha256(Path(elf.__file__).read_bytes()).hexdigest()},
        "timings": timings,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    hashes = timed("write_s", lambda: F.write_outputs(p, rows_by_split, manifest))
    manifest["sha256"] = hashes
    (p.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    D.say("\nSummary (rows per file; function rows per call count)")
    for name, rows_ in rows_by_split.items():
        calls = Counter(r["n_calls"] for r in rows_ if r["task"] == TASK)
        D.say(f"  {name:28s} {len(rows_):7,}  calls "
              + " ".join(f"{k}={v}" for k, v in sorted(calls.items()))
              + f"  longest {max(len(r['target_hex']) for r in rows_)}")
    D.say("  train classes: " + " ".join(
        f"{c}={sum(1 for n in split['trained'] if form_class[n] == c)}"
        for c in CLASSES))
    D.say("timings: " + ", ".join(f"{k[:-2]} {v:.1f}s" for k, v in timings.items()))
    D.say(f"wall-clock {timings['total_s']:.1f}s, manifest {p.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())