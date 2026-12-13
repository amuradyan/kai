#!/usr/bin/env python3
"""Independent check of the second functions dataset (func2).

Reads only the written files, contract.json and manifest.json.  The skeleton
grammar, the 320/59/16 split, the anchors, the dose classes, the block reader,
the prompt parser, the compiler and rule 17 are implemented here.  Only
``elf.py`` and run 1's independent checker ``check_func_dataset.py`` (parser,
evaluator, compiler, block helpers) are shared.  Nothing is imported from the
generator or from ``design/``.

One line per check, ``ok`` or ``FAIL`` with counts and an example row id;
non-zero exit on any failure.  ``--skip-execution``, ``--skip-mutants`` and
``--skip-rule17`` exist for the small unit tests only.
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import re
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402
import check_func_dataset as C  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SEED = 20261211
MAX_NODES, MAX_CALLS = 4, 3
CAP = 704
TEST_CAP = 760
OPS = ("+", "-", "*")
LIT, OP = 7, "+"
QUOTA = {1: 6, 2: 24, 3: 30}
MIN_SUPPORT = 5
MIDDLE_TRIPLES = (("REST", "CALL", "SAVE"), ("OP1", "CALL", "SAVE"),
                  ("REST", "OP0", "SAVE"))
ANCHOR3_TOPOS = ("F(F(C))", "F(C) o C", "F(C o C)", "F(_, F(C))")
TRAIN = "train_140k"
TEST_SPLITS = ["test_trained_forms", "test_new_values", "test_unseen_phrasings",
               "test_new_fillings", "test_new_bodies", "test_new_skeletons",
               "test_control", "test_new_triples", "test_new_triples_control",
               "test_beyond", "test_legacy", "test_retention"]
PROBE_SPLITS = ["probe_new_skeletons", "probe_beyond"]
FILES = [TRAIN] + TEST_SPLITS + PROBE_SPLITS
EXPECTED_ROWS = {
    TRAIN: 140_000, "test_trained_forms": 2_400, "test_new_values": 2_000,
    "test_unseen_phrasings": 2_000, "test_new_fillings": 2_000,
    "test_new_bodies": 600, "test_new_skeletons": 1_947, "test_control": 1_947,
    "test_new_triples": 528, "test_new_triples_control": 528,
    "test_beyond": 1_498, "test_legacy": 2_000, "test_retention": 1_000,
    "probe_new_skeletons": 180, "probe_beyond": 100,
}
PAIRS = [["test_new_values", "test_unseen_phrasings"],
         ["test_new_skeletons", "test_control"],
         ["test_new_triples", "test_new_triples_control"]]
HELD_OUT_BODY = {"LN": (("+", "-"), ("-", "*"), ("*", "+")),
                 "RN": (("+", "*"), ("-", "+"), ("*", "-"))}
VALIDATION_TAIL = 500
ENVELOPE_FLOOR = 100
RUN1_DIR = Path("dataset/processed/func")


class Report:
    def __init__(self):
        self.n = 0
        self.failures = 0

    def check(self, name, bad, total=None):
        bad = list(bad)
        self.n += 1
        scope = f" ({total:,} checked)" if total is not None else ""
        if bad:
            self.failures += 1
            print(f"[{self.n:03d}] FAIL {name}{scope}: {len(bad):,} offending, "
                  f"e.g. {bad[:3]}", flush=True)
        else:
            print(f"[{self.n:03d}] ok   {name}{scope}", flush=True)

    def info(self, name, detail=""):
        print(f"      info {name}{': ' + detail if detail else ''}", flush=True)


def h(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def is_call(e):
    return isinstance(e, tuple) and len(e) == 3 and e[0] == "call"


def has_call(e):
    if is_call(e):
        return True
    if isinstance(e, tuple):
        return any(has_call(x) for x in e[1:])
    return False


def literals(e):
    if isinstance(e, int):
        return [e]
    if isinstance(e, str):
        return []
    if is_call(e):
        return [v for a in e[2] for v in literals(a)]
    return literals(e[1]) + literals(e[2])


def skeleton(e):
    if isinstance(e, int):
        return "n"
    if is_call(e):
        return "F(" + ", ".join(skeleton(a) for a in e[2]) + ")"
    l, r = skeleton(e[1]), skeleton(e[2])
    l = f"({l})" if isinstance(e[1], tuple) and not is_call(e[1]) else l
    r = f"({r})" if isinstance(e[2], tuple) and not is_call(e[2]) else r
    return f"{l} o {r}"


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


def depth_of(e):
    if isinstance(e, int):
        return 0
    if is_call(e):
        return 1 + max(depth_of(a) for a in e[2])
    return max(depth_of(e[1]), depth_of(e[2]))


def n_ops(e):
    if isinstance(e, int):
        return 0
    if is_call(e):
        return sum(n_ops(a) for a in e[2])
    return 1 + n_ops(e[1]) + n_ops(e[2])


def n_lits(e):
    return len(literals(e))


def expr_blocks(e, i):
    if isinstance(e, int):
        return [f"L{i}"]
    return expr_blocks(e[1], i) + expr_blocks(e[2], i + 1) + [f"OP{i}"]


def blocks(e, i=0, saved=False):
    if not has_call(e):
        C.compile_expr(e, i)  # raises when the compiler refuses the expression
        return expr_blocks(e, i)
    if is_call(e):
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
    return sum((1 + 2 * digits) if b[0] == "L" and b[1:].isdigit() else 1
               for b in layout(e))


def arities(e):
    """Call arities in code order (arguments before the call)."""
    if isinstance(e, int):
        return []
    if is_call(e):
        return [x for a in e[2] for x in arities(a)] + [len(e[2])]
    return arities(e[1]) + arities(e[2])


def arities_text(e):
    """Call arities in text order (outer call before its arguments)."""
    if isinstance(e, int):
        return []
    if is_call(e):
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


def call_free(e):
    return not has_call(e)


def max_call_free_leaves(e):
    if call_free(e):
        return n_lits(e)
    if is_call(e):
        return max([max_call_free_leaves(a) for a in e[2]] or [0])
    return max(max_call_free_leaves(e[1]), max_call_free_leaves(e[2]))


def topo(e):
    if call_free(e):
        return "_"
    if is_call(e):
        kids = [topo(a) for a in e[2]]
        if all(k == "_" for k in kids):
            return "C"
        if len(kids) == 1 or kids[1] == "_":
            return f"F({kids[0]})"
        return f"F({kids[0]}, {kids[1]})"

    def w(c):
        t = topo(c)
        return f"({t})" if not call_free(c) and not is_call(c) else t
    return f"{w(e[1])} o {w(e[2])}"


def anchor_class(s):
    e = s["tree"]
    c, ops = s["calls"], s["ops"]
    if c == 1:
        def args_ok(x):
            if is_call(x):
                return all(isinstance(a, int)
                           or (isinstance(a, tuple) and not is_call(a)
                               and isinstance(a[1], int) and isinstance(a[2], int))
                           for a in x[2])
            if isinstance(x, tuple):
                return args_ok(x[1]) and args_ok(x[2])
            return True
        if is_call(e):
            main_ok = True
        elif isinstance(e, tuple) and not is_call(e):
            main_ok = ((is_call(e[1]) and isinstance(e[2], int))
                       or (is_call(e[2]) and isinstance(e[1], int)))
        else:
            main_ok = False
        return "anchor1" if main_ok and args_ok(e) else None
    if c == 2:
        if ops <= 1 and max_call_free_leaves(e) <= 1 \
                and topo(e) in ("F(C)", "F(_, C)", "C o C"):
            return "anchor2"
        return None
    if c == 3:
        if ops <= 1 and max_call_free_leaves(e) <= 1 and topo(e) in ANCHOR3_TOPOS:
            return "anchor3"
        return None
    return None


def ngrams(lay, n):
    return {tuple(lay[k:k + n]) for k in range(len(lay) - n + 1)}


def swaps(e):
    out = []
    if isinstance(e, int):
        return out
    if is_call(e):
        for k, a in enumerate(e[2]):
            for v in swaps(a):
                out.append(("call", e[1], e[2][:k] + (v,) + e[2][k + 1:]))
        return out
    out.append((e[0], e[2], e[1]))
    out += [(e[0], v, e[2]) for v in swaps(e[1])]
    out += [(e[0], e[1], v) for v in swaps(e[2])]
    return out


def neighbours(e):
    out = set()

    def walk(node, rebuild):
        if isinstance(node, int):
            return
        if is_call(node):
            args = node[2]
            for k, a in enumerate(args):
                if isinstance(a, int):
                    out.add(skeleton(rebuild(("call", "F", args[:k] + ((OP, LIT, LIT),) + args[k + 1:]))))
                elif not has_call(a):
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


def mirror_components(cat):
    by = {s["skeleton"]: s for s in cat}
    unseen = set(by)
    groups = []
    while unseen:
        stack = [min(unseen)]
        group = set()
        while stack:
            name = stack.pop()
            if name in group:
                continue
            group.add(name)
            for v in swaps(by[name]["tree"]):
                sk = skeleton(v)
                if sk in by and sk not in group:
                    stack.append(sk)
        unseen -= group
        groups.append(sorted(group))
    return sorted(groups)


def compute_split(cat):
    by = {s["skeleton"]: s for s in cat}
    anchors = {}
    for s in cat:
        cls = anchor_class(s)
        if cls:
            anchors[s["skeleton"]] = cls
    protected = {s["skeleton"] for s in cat if s["calls"] + s["ops"] <= 3} | set(anchors)
    middle = {s["skeleton"] for s in cat
              if any(t in ngrams(s["layout"], 3) for t in MIDDLE_TRIPLES)}
    order = sorted(cat, key=lambda s: h(SEED, "skeleton", s["skeleton"]))
    held_b, got = set(), Counter()

    def twin_closure(names):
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

    def support_ok(hb):
        trained = [s for s in cat if s["skeleton"] not in middle
                   and s["skeleton"] not in hb]
        sup = Counter(g for s in trained for n in (2, 3) for g in ngrams(s["layout"], n))
        return all(sup[g] >= MIN_SUPPORT for name in hb for n in (2, 3)
                   for g in ngrams(by[name]["layout"], n))

    def neighbours_ok(hb):
        held = middle | hb
        return all(len([m for m in neighbours(by[n]["tree"]) if m in by and m not in held]) >= 2
                   for n in hb)

    def control_ok(hb):
        held = middle | hb
        return all([t for t in cat if t["skeleton"] not in held
                    and t["calls"] == by[n]["calls"] and t["ops"] == by[n]["ops"]
                    and set(t["arities"]) <= set(by[n]["arities"])] for n in hb)

    for s in order:
        name = s["skeleton"]
        if name in middle or name in protected or name in held_b:
            continue
        group = twin_closure({name})
        if group & middle or group & protected:
            continue
        add = Counter(by[g]["calls"] for g in group)
        if any(got[c] + add[c] > QUOTA[c] for c in (1, 2, 3)):
            continue
        trial = held_b | group
        if not neighbours_ok(trial) or not support_ok(trial) or not control_ok(trial):
            continue
        held_b = trial
        got.update(add)
    trained = set(by) - middle - held_b
    return {"anchors": anchors, "protected": protected, "middle": middle,
            "tier_b": held_b, "trained": trained}


def dose_classes(cat, split):
    """anchor1/2/3, then d30/d100/bulk by h(seed, "dose", skeleton)."""
    classes = dict(split["anchors"])
    for calls, q30, q100 in ((1, 2, 2), (2, 14, 14), (3, 14, 14)):
        rest = sorted((s for s in cat if s["calls"] == calls
                       and s["skeleton"] in split["trained"]
                       and s["skeleton"] not in classes),
                      key=lambda s: h(SEED, "dose", s["skeleton"]))
        for i, s in enumerate(rest):
            classes[s["skeleton"]] = "d30" if i < q30 else "d100" if i < q30 + q100 else "bulk"
    return classes


def held_out_operator_pairs(s):
    if s["ops"] < 2:
        return []
    return [a + b for a in OPS for b in OPS
            if (OPS.index(a) + OPS.index(b) + h(SEED, "ops", s["skeleton"])) % 3 == 0]


def callee_held_out(sk, arities_, n, pat):
    c = len(arities_)
    if n != 2 or c < 2 or len(set(arities_)) != 1:
        return False
    code = sum(b << k for k, b in enumerate(pat))
    if c == 2:
        return code == h(SEED, "callee", sk) % 4
    pick = h(SEED, "callee", sk) % 4
    return code in (pick, 7 - pick)


def held_out_callee_patterns(s):
    if s["calls"] < 2 or len(set(s["arities"])) != 1:
        return []
    return [list(pat) for bits in range(2 ** s["calls"])
            for pat in [tuple((bits >> k) & 1 for k in range(s["calls"]))]
            if callee_held_out(s["skeleton"], s["arities"], 2, pat)]


@lru_cache(None)
def call_only(calls):
    if calls == 0:
        return (LIT,)
    out = []
    for a in call_only(calls - 1):
        out.append(("call", "F", (a,)))
    for c0 in range(calls):
        for a in call_only(c0):
            for b in call_only(calls - 1 - c0):
                out.append(("call", "F", (a, b)))
    return tuple(out)


def p3_set():
    """The eight five-node P3 forms, three literal calls side by side."""
    return {s["skeleton"] for s in catalogue(3, 3)
            if s["calls"] == 3 and s["ops"] == 2
            and topo(s["tree"]) == "(C o C) o C"}


def beyond_pools():
    five_all = [s for s in catalogue(3, 3)
                if s["calls"] in (2, 3) and s["calls"] + s["ops"] == 5]
    p3 = sorted(p3_set())
    rest = sorted((s["skeleton"] for s in five_all if s["skeleton"] not in set(p3)),
                  key=lambda sk: h(SEED, "beyond5", sk))
    five = sorted(p3 + rest[:142])
    four = sorted({skeleton(t) for t in call_only(4)
                   if _legal(t)})
    return five, four


def _legal(tree):
    try:
        layout(tree)
        return True
    except ValueError:
        return False


def support_counts(cat, trained_names):
    sup = {2: Counter(), 3: Counter()}
    for s in cat:
        if s["skeleton"] in trained_names:
            for n in (2, 3):
                sup[n].update(ngrams(s["layout"], n))
    return sup


def contract_view(path):
    return json.loads(path.read_text())


def check_contract(rep, contract, cat, split, classes, five, four):
    """Compare the independently rebuilt contract with contract.json."""
    by = {s["skeleton"]: s for s in cat}
    sk = contract.get("skeletons")
    rep.check("contract has 395 skeletons", [] if isinstance(sk, dict) and len(sk) == 395
              else [len(sk) if isinstance(sk, dict) else type(sk).__name__])
    if not isinstance(sk, dict):
        return
    rep.check("contract skeleton set is the independent 395",
              sorted(set(sk) ^ set(by))[:5])
    sp = contract.get("split", {})
    for key in ("trained", "tier_b", "middle", "protected"):
        want = split[key]
        got = set(sp.get(key, []))
        rep.check(f"contract split {key} ({len(want)})", sorted(want ^ got)[:5])
    anchors = sp.get("anchors", contract.get("anchors", []))
    if isinstance(anchors, dict):
        anchors = set(anchors)
    rep.check("contract split anchors (56)", sorted(set(split["anchors"]) ^ set(anchors))[:5])
    groups = sorted(sorted(g) for g in contract.get("mirror_groups", []))
    rep.check("contract mirror groups", [] if groups == mirror_components(cat) else ["differ"])
    bad = []
    for name, s in by.items():
        rec = sk.get(name)
        if not isinstance(rec, dict):
            bad.append((name, "missing"))
            continue
        want_tier = ("trained" if name in split["trained"] else
                     "tier_b" if name in split["tier_b"] else "middle")
        if rec.get("tier") != want_tier:
            bad.append((name, "tier", rec.get("tier"), want_tier))
        for key, want in (("calls", s["calls"]), ("operations", s["ops"]),
                          ("site_arities", s["arities"]), ("blocks", s["layout"])):
            if rec.get(key) != want:
                bad.append((name, key))
        # The note lists these per skeleton; the generator records them only
        # for trained forms, where the filling tests use them, and leaves []
        # elsewhere.  Accept that convention but reject any other value.
        want_pairs = held_out_operator_pairs(s)
        got_pairs = rec.get("held_out_operator_pairs", [])
        if name in split["trained"]:
            if got_pairs != want_pairs:
                bad.append((name, "held_out_operator_pairs"))
        elif got_pairs not in ([], want_pairs):
            bad.append((name, "held_out_operator_pairs"))
        want_pats = held_out_callee_patterns(s)
        got_pats = [list(p) for p in rec.get("held_out_callee_patterns", [])]
        if name in split["trained"]:
            if got_pats != want_pats:
                bad.append((name, "held_out_callee_patterns"))
        elif got_pats not in ([], want_pats):
            bad.append((name, "held_out_callee_patterns"))
        if name in split["trained"]:
            if rec.get("form_class") != classes[name]:
                bad.append((name, "form_class", rec.get("form_class"), classes[name]))
            quota = {"anchor1": 1200, "anchor2": 1500, "anchor3": 1000,
                     "bulk": 200, "d100": 100, "d30": 30}[classes[name]]
            if rec.get("dose_quota") != quota:
                bad.append((name, "dose_quota", rec.get("dose_quota"), quota))
    rep.check("contract skeleton records", bad, len(by))
    beyond = contract.get("beyond", {})
    got5 = got4 = None
    if isinstance(beyond, dict):
        for k, v in beyond.items():
            if isinstance(v, list) and len(v) == 150:
                got5 = v
            if isinstance(v, list) and len(v) == 68:
                got4 = v
    rep.check("contract beyond five-node pool (150)",
              [] if got5 is not None and set(got5) == set(five) else ["differ"])
    rep.check("contract beyond four-call pool (68)",
              [] if got4 is not None and set(got4) == set(four) else ["differ"])
    rep.check("contract seed", [] if contract.get("seed") == SEED else [contract.get("seed")])
    rep.check("contract max_nodes", [] if contract.get("max_nodes") == MAX_NODES
              else [contract.get("max_nodes")])
    rep.check("contract max_calls", [] if contract.get("max_calls") == MAX_CALLS
              else [contract.get("max_calls")])
    rep.check("contract min_support", [] if contract.get("min_support") == MIN_SUPPORT
              else [contract.get("min_support")])
    rep.check("contract tier-B quota",
              [] if contract.get("quota") == {str(k): v for k, v in QUOTA.items()}
              else [contract.get("quota")])
    rep.check("contract dose quotas by call count",
              [] if contract.get("dose_quotas_by_calls") == {
                  "d30": {"1": 2, "2": 14, "3": 14},
                  "d100": {"1": 2, "2": 14, "3": 14}}
              else [contract.get("dose_quotas_by_calls")])
    rep.check("contract row quotas",
              [] if contract.get("row_quotas") == {
                  "classes": {"anchor1": 1200, "anchor2": 1500, "anchor3": 1000,
                              "bulk": 200, "d100": 100, "d30": 30},
                  "base_function_rows": 109300, "topup_fill": 700,
                  "function_rows": 110000, "L": 10000, "expressions": 20000,
                  "total": 140000} else [contract.get("row_quotas")])


def support_minimum(cat, split):
    """Minimum trained support for tier-B pairs/triples and middle pairs.

    A middle skeleton's reserved triple is new by design, so only its pairs
    are required to be trained.
    """
    by = {s["skeleton"]: s for s in cat}
    sup = support_counts(cat, split["trained"])
    tier_b = [sup[n][g] for name in split["tier_b"] for n in (2, 3)
              for g in ngrams(by[name]["layout"], n)]
    middle_pairs = [sup[2][g] for name in split["middle"]
                    for g in ngrams(by[name]["layout"], 2)]
    return {"tier_b": min(tier_b) if tier_b else 0,
            "middle_pairs": min(middle_pairs) if middle_pairs else 0}


def tier_b_mirror_leaks(cat, split):
    by = {s["skeleton"]: s for s in cat}
    bad = []
    for name in split["tier_b"]:
        for v in swaps(by[name]["tree"]):
            sk = skeleton(v)
            if sk in by and sk in split["trained"]:
                bad.append((name, sk))
    return bad


# --------------------------------------------------------------------------
# Prompt parser: the prompt is the source of truth, not the row fields.
# --------------------------------------------------------------------------
def _frame_pattern(frame, placeholder, group):
    return re.escape(frame).replace(re.escape(placeholder), group)


def _frame_patterns(frame, mapping):
    out = re.escape(frame)
    for placeholder, group in mapping.items():
        out = out.replace(re.escape(placeholder), group)
    return out


def _words_to_symbols(text):
    return re.sub(r"\bplus\b", "+", re.sub(r"\bminus\b", "-",
                  re.sub(r"\btimes\b", "*", text)))


def _parse_expr_text(text, body=False, prefer="symbols"):
    """Return (tree, style) for a canonical symbol or word expression.

    A call-only expression reads the same in both styles, so the caller's
    style decides which one is reported.
    """
    order = ("symbols", "words") if prefer == "symbols" else ("words", "symbols")
    for style in order:
        raw = text if style == "symbols" else _words_to_symbols(text)
        tree = C.parse(raw, body=body)
        if tree is None:
            continue
        if C.render(tree, words=(style == "words"), body=body) == text:
            return tree, style
    return None, None


def _parse_defs(def_text):
    """Parse the definition sentences; return (fns, def_frame, style) or None."""
    if not def_text:
        return [], None, None
    parts = def_text.split(". ")
    if parts[-1].endswith("."):
        parts[-1] = parts[-1][:-1]
    if not 1 <= len(parts) <= 2:
        return None
    for df in range(41, 53):
        frame = C.DEF_FRAMES[df - 41][:-1]  # drop the final full stop
        pat = re.compile("^" + _frame_patterns(
            frame, {"{h}": r"([fg]\([^)]*\))", "{b}": "(.+)"}) + "$")
        parsed = []
        for part in parts:
            m = pat.match(part)
            if not m:
                break
            head, body_text = m.group(1), m.group(2)
            hm = re.fullmatch(r"([fg])\((x(?:, y)?)\)", head)
            if not hm:
                break
            params = tuple(hm.group(2).split(", "))
            body, style = _parse_expr_text(body_text, body=True)
            if body is None:
                break
            parsed.append(({"name": hm.group(1), "params": params, "body": body},
                           style))
        if len(parsed) == len(parts):
            styles = {st for _, st in parsed}
            if len(styles) == 1:
                return [p for p, _ in parsed], df, styles.pop()
    return None


def parse_prompt(prompt):
    """Return dict(functions, main, style, def_phrasing, phrasing) or None.

    The use sentence is tried at every definition boundary.  A single greedy
    regular expression cannot split the prompt: for the frame ``{e} = ?`` the
    greedy prefix would swallow the main expression and leave only its last
    character as ``{e}``.
    """
    use_patterns = {uf: re.compile(
        "^" + _frame_patterns(C.ALL_PHRASINGS[uf], {"{e}": "(.+)"}) + "$")
        for uf in range(25, 41)}
    boundaries = [m.start() + 1 for m in re.finditer(r"\. ", prompt)]
    for uf, pat in use_patterns.items():
        for end in boundaries:
            um = pat.match(prompt[end + 1:])
            if not um:
                continue
            defs = _parse_defs(prompt[:end])
            if defs is None:
                continue
            fns, df, style = defs
            main, mstyle = _parse_expr_text(um.group(1), prefer=style or "symbols")
            if main is None or (style is not None and mstyle != style):
                continue
            if not fns:
                continue
            return {"functions": fns, "main": main, "style": style,
                    "def_phrasing": df, "phrasing": uf}
    return None


def function_records(fns):
    out = []
    for f in fns:
        body = f["body"]
        out.append({"name": f["name"], "params": list(f["params"]),
                    "body": C.render(body, body=True), "shape": C.body_shape(body),
                    "ops": C.body_ops(body), "size": len(C.compile_function(f))})
    return out


def main_infix_ops(e):
    if isinstance(e, (int, str)):
        return []
    if is_call(e):
        return [o for a in e[2] for o in main_infix_ops(a)]
    return main_infix_ops(e[1]) + [e[0]] + main_infix_ops(e[2])


def op_slots(e):
    if isinstance(e, (int, str)):
        return []
    if is_call(e):
        return [o for a in e[2] for o in op_slots(a)]
    return op_slots(e[1]) + op_slots(e[2]) + [e[0]]


def call_paths(e):
    return C.calls_in(e)


def get_at(e, path):
    return C.get_at(e, path)


def program_key(fns, main):
    pos = {f["name"]: f"#{i}" for i, f in enumerate(fns)}

    def rename(e):
        if isinstance(e, (int, str)):
            return e
        if is_call(e):
            return ("call", pos[e[1]], tuple(rename(a) for a in e[2]))
        return (e[0], rename(e[1]), rename(e[2]))

    return "; ".join(f"{pos[f['name']]}({', '.join(f['params'])}) = "
                     f"{C.render(f['body'], body=True)}" for f in fns) \
        + " | " + C.render(rename(main))


def name_needed(fns, main):
    """The note's definition: two functions and every call of one arity.

    On legacy rows this also covers a call to only one of two functions with
    different arities; the generator records the same value there.
    """
    if len(fns) != 2:
        return False
    called = {len(get_at(main, p)[2]) for p in call_paths(main)}
    return len(called) == 1


# --------------------------------------------------------------------------
# Machine-code block reader (independent of the compiler and of row fields).
# --------------------------------------------------------------------------
LI = {0x00000513: 0, 0x00000593: 1, 0x00000613: 2, 0x00000693: 3}
MUL_T0 = {0x02550533: 0, 0x025585B3: 1, 0x02560633: 2, 0x025686B3: 3}
OP_WORDS = {0x00B50533: (0, "+"), 0x40B50533: (0, "-"), 0x02B50533: (0, "*"),
            0x00C585B3: (1, "+"), 0x40C585B3: (1, "-"), 0x02C585B3: (1, "*"),
            0x00D60633: (2, "+"), 0x40D60633: (2, "-"), 0x02D60633: (2, "*")}
FIXED_WORDS = {0x00A00293: "T0", 0x05D00893: "A7", 0x00000073: "ECALL",
               0x00050413: "SAVE", 0x00050593: "MVA1", 0x00040513: "REST",
               0x00008067: "RET"}


def _addi_digit(w, i):
    op = w & 0x7F
    rd, f3, rs1 = (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31
    imm = w >> 20
    if op == 0x13 and f3 == 0 and rd == rs1 == 10 + i and 0 <= imm <= 9:
        return imm
    return None


def read_main_blocks(words):
    """Tokenize main words into block names; None if an unknown word appears."""
    out, k, n = [], 0, len(words)
    while k < n:
        w = words[k]
        if w in LI:
            i, j = LI[w], k + 1
            while j + 1 < n and MUL_T0.get(words[j]) == i \
                    and _addi_digit(words[j + 1], i) is not None:
                j += 2
            out.append(f"L{i}")
            k = j
            continue
        if w in OP_WORDS:
            out.append(f"OP{OP_WORDS[w][0]}")
        elif w in FIXED_WORDS:
            out.append(FIXED_WORDS[w])
        elif w & 0x7F == 0x6F:
            out.append("CALL" if (w >> 7) & 31 == 1 else "J")
        else:
            return None
        k += 1
    return out


def target_words(blob):
    if len(blob) < elf.HEADER_SIZE + 4 or (len(blob) - elf.HEADER_SIZE) % 4:
        return None
    return [int.from_bytes(blob[i:i + 4], "little")
            for i in range(elf.HEADER_SIZE, len(blob), 4)]


def layout_index(cat, five, four):
    """Block layout -> skeleton for trained-size, five-node and four-call mains."""
    idx = {tuple(s["layout"]): s["skeleton"] for s in cat}
    five = set(five)
    for s in catalogue(3, 3):
        if s["skeleton"] in five:
            idx[tuple(s["layout"])] = s["skeleton"]
    for tree in call_only(4):
        if _legal(tree):
            idx[tuple(layout(tree))] = skeleton(tree)
    return idx


def read_target(row, fns, main, idx):
    """Facts about the target's own bytes and the blocks of its main."""
    facts = {}
    target, code = row.get("target_hex", ""), row.get("code_hex", "")
    facts["hex is lowercase even-length"] = bool(
        re.fullmatch(r"(?:[0-9a-f]{2})+", target)
        and re.fullmatch(r"(?:[0-9a-f]{2})+", code))
    try:
        blob = bytes.fromhex(target)
    except ValueError:
        blob = b""
    facts["target is a well-formed ELF"] = bool(
        len(blob) >= elf.HEADER_SIZE + 4 and blob[:4] == b"\x7fELF"
        and blob[4] == 2 and blob[5] == 1
        and int.from_bytes(blob[16:18], "little") == 2
        and int.from_bytes(blob[18:20], "little") == 0xF3)
    facts["size fields equal file length"] = bool(
        len(blob) >= 112 and elf.size_fields(blob) == (len(blob), len(blob)))
    built = C.build(fns, main)
    facts["code_hex is our compilation of the prompt"] = code == built["code"].hex()
    facts["target_hex is header plus our code"] = target == elf.to_hex(elf.build(built["code"]))
    words = target_words(blob)
    got_blocks = None
    if words:
        first = words[0]
        if first & 0x7F == 0x6F and (first >> 7) & 31 == 0:
            imm = C.jimm(first)
            if imm > 0 and imm % 4 == 0 and imm // 4 < len(words):
                got_blocks = read_main_blocks(words[imm // 4:])
    want_blocks = layout(main)
    facts["main blocks read back from machine code"] = got_blocks == want_blocks
    got_skeleton = idx.get(tuple(got_blocks)) if got_blocks else None
    facts["machine-code skeleton is the prompt skeleton"] = got_skeleton == skeleton(main)
    facts["machine-code call count"] = (got_blocks or []).count("CALL")
    return facts, built, got_skeleton


FUNC_NEW_KEYS = ["skeleton", "form_class", "dose", "tier", "pattern", "novel_ngram",
                 "name_needed", "len_rows", "control_of", "control_matched", "old_family"]


def skeleton_tier(sk, split, five, four):
    if sk in split["trained"]:
        return "trained"
    if sk in split["tier_b"]:
        return "new_skeleton"
    if sk in split["middle"]:
        return "new_triple"
    if sk in five:
        return "beyond_op"
    if sk in four:
        return "beyond_call"
    return "beyond"


def expected_form_class(sk, split, classes, five, four):
    if sk in classes:
        return classes[sk]
    if sk in split["tier_b"]:
        return "tier_b"
    if sk in split["middle"]:
        return "middle"
    if sk in five or sk in four:
        return "beyond"
    return "old"


def row_facts(row, split, index, ctx):
    """Recompute a function row from its prompt and the target's machine code."""
    facts = {}
    required = set(C.OLD_KEYS) | set(C.FUNC_KEYS) | set(FUNC_NEW_KEYS)
    facts["row has the function schema"] = required <= set(row)
    facts["task is 'func'"] = row.get("task") == "func"
    facts["id is <split>-<index>"] = row.get("id") == f"{split}-{index:06d}"
    value = row.get("value")
    facts["value is int32"] = type(value) is int and C.INT_MIN <= value <= C.INT_MAX
    parsed = parse_prompt(row.get("prompt", ""))
    facts["prompt parses as definitions plus a use sentence"] = parsed is not None
    if parsed is None:
        return facts, None
    fns, main = parsed["functions"], parsed["main"]
    facts["style matches the prompt"] = row.get("style") == parsed["style"]
    facts["def_phrasing matches the prompt"] = row.get("def_phrasing") == parsed["def_phrasing"]
    facts["phrasing matches the prompt"] = row.get("phrasing") == parsed["phrasing"]
    facts["function records rebuild from the prompt"] = row.get("functions") == function_records(fns)
    facts["expr is the canonical main"] = row.get("expr") == C.render(main)
    positions = {f["name"]: i for i, f in enumerate(fns)}
    facts["function names are distinct"] = len(positions) == len(fns)
    try:
        built = C.build(fns, main)
    except (ValueError, KeyError, IndexError):
        facts["program builds within the s0 rule"] = False
        return facts, None
    facts["program builds within the s0 rule"] = True
    calls = [{"target": c["target"], "position": positions[c["target"]],
              "index": c["index"], "offset": c["offset"]} for c in built["calls"]]
    sk = skeleton(main)
    lay = layout(main)
    facts["entry_offset matches"] = row.get("entry_offset") == built["entry_offset"]
    facts["calls match"] = row.get("calls") == calls
    facts["n_calls matches"] = row.get("n_calls") == len(calls)
    facts["shape is the call count"] = row.get("shape") == str(len(calls))
    facts["call_orders match"] = row.get("call_orders") == [list(o) for o in C.call_orders(main, positions)]
    facts["ops match"] = row.get("ops") == C.main_ops(main)
    operands = [v for f in fns for v in literals(f["body"])] + literals(main)
    facts["operands match"] = row.get("operands") == operands
    facts["digits match"] = row.get("digits") == max(len(str(v)) for v in operands)
    facts["value evaluates"] = C.ev(main, {}, {f["name"]: f for f in fns}) == value
    facts["skeleton matches"] = row.get("skeleton") == sk
    if split == "test_legacy":
        facts["legacy combo is kept in old_combo"] = row.get("combo") == row.get("old_combo")
    else:
        facts["combo is the skeleton"] = row.get("combo") == sk
    tier = skeleton_tier(sk, ctx["split"], ctx["five"], ctx["four"])
    if split in ("test_new_fillings",):
        facts["tier is a filling tier"] = row.get("tier") in ("fill_ops", "fill_functions")
        tier = row.get("tier")
    elif split == "test_new_bodies":
        facts["tier is new_body"] = row.get("tier") == "new_body"
        tier = "new_body"
    else:
        facts["tier matches the skeleton and file"] = row.get("tier") == tier
    facts["held_out_combo matches"] = row.get("held_out_combo") is (tier != "trained")
    facts["form_class matches"] = row.get("form_class") == expected_form_class(
        sk, ctx["split"], ctx["classes"], ctx["five"], ctx["four"])
    dose = ctx["train_skeleton_counts"].get(sk, 0) if sk in ctx["split"]["trained"] else 0
    facts["dose is the trained row count"] = row.get("dose") == dose
    facts["pattern is the call positions"] = row.get("pattern") == "".join(
        str(c["position"]) for c in calls)
    facts["name_needed matches"] = row.get("name_needed") == name_needed(fns, main)
    facts["len_rows matches"] = row.get("len_rows") == ctx["len_counts"].get(
        (len(calls), len(row.get("target_hex", ""))), 0)
    novel = 0
    for n in range(2, 6):
        if any(g not in ctx["trained_ngrams"][n] for g in ngrams(lay, n)):
            novel = n
            break
    facts["novel_ngram matches"] = row.get("novel_ngram") == novel
    if split == "test_unseen_phrasings":
        facts["unseen phrasing frame is used"] = (
            parsed["def_phrasing"] in C.DEF_HELD or parsed["phrasing"] in C.EXPR_HELD)
    else:
        facts["seen wording only"] = (parsed["def_phrasing"] in C.DEF_SEEN
                                      and parsed["phrasing"] in C.EXPR_SEEN)
    t_facts, built2, got_sk = read_target(row, fns, main, ctx["layout_index"])
    facts.update(t_facts)
    facts["machine-code skeleton has the row's tier"] = skeleton_tier(
        got_sk, ctx["split"], ctx["five"], ctx["four"]) == skeleton_tier(
        sk, ctx["split"], ctx["five"], ctx["four"])
    return facts, {"fns": fns, "main": main, "built": built, "skeleton": sk,
                   "layout": lay, "calls": calls, "tier": tier}


def old_row_facts2(row, split, index):
    facts, tree = C.old_row_facts(row, split, index)
    facts.pop("keys are exactly the old fourteen fields", None)
    if tree is None:
        return facts
    facts["old row gains skeleton ''"] = row.get("skeleton") == ""
    facts["old row form_class is old"] = row.get("form_class") == "old"
    facts["old row dose is 0"] = row.get("dose") == 0
    facts["old row n_calls is 0"] = row.get("n_calls") == 0
    facts["old row tier is old"] = row.get("tier") == "old"
    facts["old row pattern is empty"] = row.get("pattern") == ""
    facts["old row novel_ngram is 0"] = row.get("novel_ngram") == 0
    facts["old row name_needed is false"] = row.get("name_needed") is False
    facts["old row len_rows is 0"] = row.get("len_rows") == 0
    facts["old row control fields are null"] = (row.get("control_of") is None
                                                and row.get("control_matched") is None)
    facts["old row old_family is its shape"] = row.get("old_family") == row.get("shape")
    return facts


def control_row_bad(src, r, split):
    """Why a paired control row does not match its held-out row.

    The proposal requires the same function definitions, call count and
    operations, and the same target length where one exists (``control_matched``
    2).  Controls come only from trained anchor/bulk forms.
    """
    bad = []
    if r.get("control_of") != src["id"]:
        bad.append("control_of")
    if r["functions"] != src["functions"] or r["n_calls"] != src["n_calls"] \
            or r["ops"] != src["ops"]:
        bad.append("same definitions, call count and operations")
    if r.get("control_matched") not in (1, 2):
        bad.append("control_matched is 1 or 2")
    elif (r["control_matched"] == 2) != (len(r["target_hex"]) == len(src["target_hex"])):
        bad.append("control_matched length flag")
    if r["form_class"] not in ("anchor1", "anchor2", "anchor3", "bulk") \
            or r["skeleton"] not in split["trained"]:
        bad.append("trained anchor/bulk form")
    return bad


def split_leaks(train_parsed, split):
    seen = {p["skeleton"] for p in train_parsed.values()}
    return {"not_trained": sorted(seen - split["trained"]),
            "tier_b": sorted(seen & split["tier_b"]),
            "middle": sorted(seen & split["middle"])}


def unique_programs(data, parsed_cache):
    """Duplicates under f/g renaming, within and across files."""
    keys = {}
    bad_within = []
    for name, rows in data.items():
        seen = {}
        for i, row in enumerate(rows):
            parsed = parsed_cache[name].get(i)
            if row.get("task") != "func" or parsed is None:
                continue
            key = program_key(parsed["fns"], parsed["main"])
            keys[(name, i)] = key
            if key in seen:
                bad_within.append((row.get("id"), seen[key]))
            seen[key] = row.get("id")
    bad_across = []
    items = list(keys.items())
    by_key = defaultdict(list)
    for (name, i), key in items:
        by_key[key].append((name, i))
    for key, where in by_key.items():
        files = {w[0] for w in where}
        if len(files) > 1 and files != {"test_new_values", "test_unseen_phrasings"}:
            bad_across.append(sorted(where)[:3])
    return bad_within, bad_across


def target_repeats(data):
    within, across = [], []
    sets = {}
    for name, rows in data.items():
        seen = {}
        for row in rows:
            t = row.get("target_hex")
            if t in seen:
                within.append((row.get("id"), seen[t]))
            seen[t] = row.get("id")
        sets[name] = set(seen)
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} == {"test_new_values", "test_unseen_phrasings"}:
                continue
            for t in sets[a] & sets[b]:
                across.append((a, b, t[240:272]))
    return within, across


def prompt_repeats(data):
    by_prompt = defaultdict(list)
    for name, rows in data.items():
        for row in rows:
            by_prompt[row.get("prompt")].append((name, row.get("id")))
    return [v for v in by_prompt.values() if len({n for n, _ in v}) > 1
            and {n for n, _ in v} != {"test_new_values", "test_unseen_phrasings"}]


def envelope_counts(train_rows, parsed_cache):
    counts = {"len": Counter(), "entry": Counter(), "off": Counter(), "overall": Counter()}
    for i, row in enumerate(train_rows[:len(train_rows) - VALIDATION_TAIL]):
        if row.get("task") != "func":
            continue
        parsed = parsed_cache.get(i)
        if parsed is None:
            continue
        n_calls = len(parsed["calls"])
        counts["len"][(n_calls, len(row["target_hex"]))] += 1
        counts["entry"][row["entry_offset"]] += 1
        counts["overall"][("len", len(row["target_hex"]))] += 1
        counts["overall"][("entry", row["entry_offset"])] += 1
        for k, c in enumerate(parsed["calls"]):
            counts["off"][(n_calls, k, c["offset"])] += 1
            counts["overall"][("off", c["offset"])] += 1
    return counts


def envelope_sets(counts):
    return {
        "len": {k for k, v in counts["len"].items() if v >= ENVELOPE_FLOOR},
        "entry": {k for k, v in counts["entry"].items() if v >= ENVELOPE_FLOOR},
        "off": {k for k, v in counts["off"].items() if v >= ENVELOPE_FLOOR},
        "overall_len": {k[1] for k, v in counts["overall"].items()
                        if k[0] == "len" and v >= ENVELOPE_FLOOR},
        "overall_entry": {k[1] for k, v in counts["overall"].items()
                          if k[0] == "entry" and v >= ENVELOPE_FLOOR},
        "overall_off": {k[1] for k, v in counts["overall"].items()
                        if k[0] == "off" and v >= ENVELOPE_FLOOR},
    }


def row_in_envelope(row, parsed, env, overall=False):
    if overall:
        return (len(row["target_hex"]) in env["overall_len"]
                and row["entry_offset"] in env["overall_entry"]
                and all(c["offset"] in env["overall_off"] for c in parsed["calls"]))
    n = len(parsed["calls"])
    return ((n, len(row["target_hex"])) in env["len"]
            and row["entry_offset"] in env["entry"]
            and all((n, k, c["offset"]) in env["off"]
                    for k, c in enumerate(parsed["calls"])))


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def progress(items, total, label, every=5.0):
    t0 = last = time.perf_counter()
    done = 0
    for done, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        if now - last >= every or done == total:
            last = now
            print(f"  [{label}] {done:>7,}/{total:,} ({100 * done / max(total, 1):5.1f}%)  "
                  f"elapsed {now - t0:6.1f}s rate {done / max(now - t0, 1e-9):8,.0f}/s "
                  f"ETA {(total - done) / max(done / max(now - t0, 1e-9), 1e-9):6.1f}s", flush=True)
    if not done:
        print(f"  [{label}] nothing to do", flush=True)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=REPO / "dataset" / "processed" / "func2")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-execution", action="store_true")
    ap.add_argument("--skip-mutants", action="store_true")
    ap.add_argument("--skip-rule17", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    rep = Report()
    contract_path = args.dir / "contract.json"
    manifest_path = args.dir / "manifest.json"
    if not contract_path.exists() or not manifest_path.exists():
        print(f"missing contract.json or manifest.json in {args.dir}", flush=True)
        return 2
    print(f"checking {args.dir}", flush=True)

    print("\nreproducing the contract", flush=True)
    cat = [s for s in catalogue() if trained_size(s)]
    split = compute_split(cat)
    classes = dose_classes(cat, split)
    five, four = beyond_pools()
    idx = layout_index(cat, five, four)
    rep.check("independent skeleton count", [] if len(cat) == 395 else [len(cat)])
    rep.check("independent split 320/59/16",
              [] if (len(split["trained"]), len(split["tier_b"]), len(split["middle"]))
              == (320, 59, 16) else [(len(split["trained"]), len(split["tier_b"]),
                                      len(split["middle"]))])
    rep.check("independent protected count", [] if len(split["protected"]) == 107
              else [len(split["protected"])])
    rep.check("independent anchor classes",
              [] if Counter(split["anchors"].values()) == {"anchor1": 18, "anchor2": 10,
                                                           "anchor3": 28} else ["differ"])
    rep.check("every protected skeleton is trained",
              sorted(split["protected"] - split["trained"])[:5])
    rep.check("tier B has no trained mirror", tier_b_mirror_leaks(cat, split))
    mins = support_minimum(cat, split)
    rep.check("tier B pair/triple support >= 5",
              [] if mins["tier_b"] >= MIN_SUPPORT else [mins["tier_b"]])
    rep.check("middle pair support >= 5 (its triple is new by design)",
              [] if mins["middle_pairs"] >= MIN_SUPPORT else [mins["middle_pairs"]])
    sup = support_counts(cat, split["trained"])
    want_support = {str(n): {" ".join(g): c for g, c in sorted(sup[n].items())}
                    for n in (2, 3)}
    contract = contract_view(contract_path)
    check_contract(rep, contract, cat, split, classes, five, four)
    manifest = json.loads(manifest_path.read_text())
    rep.check("manifest pair_triple_support",
              [] if manifest.get("pair_triple_support") == want_support else ["differ"])

    print("\nloading files", flush=True)
    data = {}
    missing = []
    for name in FILES:
        path = args.dir / f"{name}.jsonl"
        if not path.exists():
            rep.check(f"{name} exists", ["missing"])
            data[name] = []
            missing.append(name)
            continue
        data[name] = load(path)
        print(f"  {name}: {len(data[name]):,} rows", flush=True)
    check_manifest_basics(rep, manifest, data, contract_path)
    if missing:
        print(f"\n{len(missing)} data files missing; the remaining checks need "
              f"them: {missing}", flush=True)
        return 2

    print("\nparsing prompts", flush=True)
    parsed_cache = {name: {} for name in FILES}
    for name in FILES:
        rows = data[name]
        for i, row in enumerate(progress(rows, len(rows), f"parse {name}", every=10.0)):
            if row.get("task") != "func":
                continue
            parsed = parse_prompt(row.get("prompt", ""))
            if parsed is None:
                continue
            try:
                built = C.build(parsed["functions"], parsed["main"])
            except (ValueError, KeyError, IndexError):
                continue
            parsed_cache[name][i] = {
                "fns": parsed["functions"], "main": parsed["main"],
                "built": built, "calls": built["calls"],
                "skeleton": skeleton(parsed["main"]), "layout": layout(parsed["main"]),
            }
    train_parsed = parsed_cache[TRAIN]
    train_skeleton_counts = Counter(p["skeleton"] for p in train_parsed.values())
    env_counts = envelope_counts(data[TRAIN], train_parsed)
    # len_rows is read from the envelope counts, which exclude the 500-row
    # validation tail; counting all training rows would inflate it.
    len_counts = env_counts["len"]
    env = envelope_sets(env_counts)
    trained_ngrams = {n: set() for n in range(2, 6)}
    by_name = {s["skeleton"]: s for s in cat}
    for sk in split["trained"]:
        for n in range(2, 6):
            trained_ngrams[n] |= ngrams(by_name[sk]["layout"], n)
    ctx = {"split": split, "classes": classes, "five": set(five), "four": set(four),
           "layout_index": idx, "train_skeleton_counts": train_skeleton_counts,
           "len_counts": len_counts, "trained_ngrams": trained_ngrams}

    print("\nper-row invariants", flush=True)
    for name in FILES:
        rows = data[name]
        bad = defaultdict(list)
        for i, row in enumerate(progress(rows, len(rows), f"check {name}", every=10.0)):
            if row.get("task") == "func":
                facts, parsed = row_facts(row, name, i, ctx)
                if parsed is not None:
                    facts.update(grammar_row_facts(row, parsed, name))
            else:
                facts = old_row_facts2(row, name, i)
            for rule, ok in facts.items():
                if not ok:
                    bad[rule].append(row.get("id", i))
        for rule in sorted(bad):
            rep.check(f"{name}: {rule}", bad[rule], len(rows))

    print("\ntraining mix and split leaks", flush=True)
    train = data[TRAIN]
    train_func = [r for r in train if r.get("task") == "func"]
    train_old = [r for r in train if r.get("task") != "func"]
    old_shapes = Counter(r["shape"] for r in train_old)
    rep.check("train: 110,000 function rows", [] if len(train_func) == 110_000
              else [len(train_func)])
    rep.check("train: 10,000 L and 20,000 expression rows",
              [] if old_shapes["L"] == 10_000
              and old_shapes["B"] + old_shapes["LN"] + old_shapes["RN"] == 20_000
              else [dict(old_shapes)])
    rep.check("train: B 6,000 and LN/RN 14,000",
              [] if old_shapes["B"] == 6_000
              and old_shapes["LN"] + old_shapes["RN"] == 14_000 else [dict(old_shapes)])
    rep.check("train: no reserved literal in any row kind",
              [r["id"] for r in train for v in r.get("operands", []) if C.reserved(v)])
    rep.check("train: function targets within the 704 cap",
              [r["id"] for r in train_func if len(r["target_hex"]) > CAP])
    trained_seen = {p["skeleton"] for p in train_parsed.values()}
    leaks = split_leaks(train_parsed, split)
    rep.check("train: exactly the 320 trained skeletons",
              sorted(trained_seen ^ split["trained"])[:5])
    rep.check("train: no tier-B skeleton", leaks["tier_b"][:5])
    rep.check("train: no middle-tier skeleton", leaks["middle"][:5])
    reserved_triple = [r["id"] for i, r in enumerate(train) if r.get("task") == "func"
                       and i in train_parsed
                       and any(t in ngrams(train_parsed[i]["layout"], 3)
                               for t in MIDDLE_TRIPLES)]
    rep.check("train: no reserved middle triple", reserved_triple)
    quota = {"anchor1": 1200, "anchor2": 1500, "anchor3": 1000,
             "bulk": 200, "d100": 100, "d30": 30}
    per_class = Counter(r["form_class"] for r in train_func)
    rep.check("train: manifest rows_per_class",
              [] if manifest.get("rows_per_class") == dict(per_class)
              else [(manifest.get("rows_per_class"), dict(per_class))])
    rep.check("train: class quotas plus 700 top-up/fill rows",
              [] if sum(quota[c] * n for c, n in Counter(
                  classes[s] for s in split["trained"]).items())
              + 700 == len(train_func) else [dict(per_class)])
    tail = train[-VALIDATION_TAIL:]
    tail_old = Counter(r["shape"] for r in tail if r.get("task") != "func")
    tail_calls = Counter(r["n_calls"] for r in tail if r.get("task") == "func")
    rep.check("validation: every old shape and at least 50 rows per call count",
              [] if set(tail_old) == {"L", "B", "LN", "RN"}
              and all(tail_calls[c] >= 50 for c in (1, 2, 3))
              else [(dict(tail_old), dict(tail_calls))])
    man_val = manifest.get("validation", {})
    rep.check("validation: manifest coverage matches the tail",
              [] if man_val.get("rows") == VALIDATION_TAIL
              and man_val.get("coverage", {}).get("old_shapes") == dict(sorted(tail_old.items()))
              and man_val.get("coverage", {}).get("call_counts")
              == {str(k): v for k, v in sorted(tail_calls.items())}
              else [(man_val.get("coverage"), dict(tail_old), dict(tail_calls))])
    short = []
    for sk in split["trained"]:
        want = quota[classes[sk]]
        if train_skeleton_counts.get(sk, 0) < want:
            short.append((sk, train_skeleton_counts.get(sk, 0), want))
    rep.check("train: every skeleton reaches its dose quota", short)
    extras = sum(train_skeleton_counts.get(sk, 0) - quota[classes[sk]]
                 for sk in split["trained"])
    rep.check("train: top-up/fill is 700 rows", [] if extras == 700 else [extras])
    rep.check("train: manifest skeleton_rows match",
              [] if manifest.get("skeleton_rows") == {sk: train_skeleton_counts.get(sk, 0)
                                                      for sk in sorted(split["trained"])}
              else ["differ"])
    rep.check("train: manifest dose_by_skeleton match",
              [] if manifest.get("dose_by_skeleton") == {sk: train_skeleton_counts.get(sk, 0)
                                                         for sk in sorted(split["trained"])}
              else ["differ"])

    print("\nfile-specific composition", flush=True)
    ttf = data["test_trained_forms"]
    rep.check("test_trained_forms: 400 per class",
              [] if Counter(r["form_class"] for r in ttf)
              == Counter({c: 400 for c in ("anchor1", "anchor2", "anchor3",
                                           "bulk", "d100", "d30")})
              else [Counter(r["form_class"] for r in ttf)])
    rep.check("test_trained_forms: only trained skeletons",
              [r["id"] for r in ttf if r["skeleton"] not in split["trained"]])
    rep.check("test_trained_forms: every two-digit literal reserved",
              [r["id"] for r in ttf for v in r["operands"]
               if 10 <= v <= 99 and not (C.splitmix64(v + 20261210) % 3 == 0)])

    tnv = data["test_new_values"]
    rep.check("test_new_values: pair numbers 0..999",
              [] if [r.get("pair") for r in tnv] == [i // 2 for i in range(2000)]
              else ["differ"])
    rep.check("test_new_values: every two-digit literal reserved",
              [r["id"] for r in tnv for v in r["operands"]
               if 10 <= v <= 99 and not (C.splitmix64(v + 20261210) % 3 == 0)])
    rep.check("test_new_values: pair values differ",
              [tnv[i]["id"] for i in range(0, 2000, 2)
               if tnv[i]["value"] == tnv[i + 1]["value"]])
    rep.check("test_new_values: pair definitions/shape/ops agree",
              [tnv[i]["id"] for i in range(0, 2000, 2)
               if tnv[i]["functions"] != tnv[i + 1]["functions"]
               or tnv[i]["shape"] != tnv[i + 1]["shape"]
               or tnv[i]["ops"] != tnv[i + 1]["ops"]])
    rep.check("test_new_values: pair literal digit counts agree",
              [tnv[i]["id"] for i in range(0, 2000, 2)
               if [len(str(v)) for v in tnv[i]["operands"]]
               != [len(str(v)) for v in tnv[i + 1]["operands"]]])

    tun = data["test_unseen_phrasings"]
    rep.check("test_unseen_phrasings: same programs as test_new_values",
              [tun[i]["id"] for i in range(2000)
               if i not in parsed_cache["test_unseen_phrasings"]
               or i not in parsed_cache["test_new_values"]
               or program_key(parsed_cache["test_unseen_phrasings"][i]["fns"],
                              parsed_cache["test_unseen_phrasings"][i]["main"])
               != program_key(parsed_cache["test_new_values"][i]["fns"],
                              parsed_cache["test_new_values"][i]["main"])])
    rep.check("test_unseen_phrasings: same value and target",
              [tun[i]["id"] for i in range(2000)
               if tun[i]["value"] != tnv[i]["value"]
               or tun[i]["target_hex"] != tnv[i]["target_hex"]])
    want_wording = ["definition" if h(SEED, "wording", k) % 2 == 0 else "use"
                    for k in range(1000)]
    rep.check("test_unseen_phrasings: wording chosen by pair hash",
              [tun[2 * k]["id"] for k in range(1000)
               if tun[2 * k].get("wording") != want_wording[k]
               or tun[2 * k + 1].get("wording") != want_wording[k]])
    rep.check("test_unseen_phrasings: only the named frame changes",
              [tun[i]["id"] for i in range(2000)
               if (tun[i].get("wording") == "definition"
                   and not (tun[i]["def_phrasing"] in C.DEF_HELD
                            and tun[i]["phrasing"] == tnv[i]["phrasing"]))
               or (tun[i].get("wording") == "use"
                   and not (tun[i]["phrasing"] in C.EXPR_HELD
                            and tun[i]["def_phrasing"] == tnv[i]["def_phrasing"]))])

    tnf = data["test_new_fillings"]
    rep.check("test_new_fillings: 1,000 operator and 1,000 callee rows",
              [] if Counter(r["tier"] for r in tnf)
              == Counter({"fill_ops": 1000, "fill_functions": 1000})
              else [Counter(r["tier"] for r in tnf)])
    bad_ops, bad_cal = [], []
    for i, r in enumerate(tnf):
        p = parsed_cache["test_new_fillings"].get(i)
        if p is None or r["skeleton"] not in split["trained"]:
            (bad_ops if r["tier"] == "fill_ops" else bad_cal).append(r["id"])
            continue
        rec = contract.get("skeletons", {}).get(r["skeleton"], {})
        if r["tier"] == "fill_ops":
            pair = "".join(op_slots(p["main"])[:2])
            if pair not in rec.get("held_out_operator_pairs", []):
                bad_ops.append(r["id"])
        else:
            pat = [int(c) for c in r["pattern"]]
            if pat not in [list(x) for x in rec.get("held_out_callee_patterns", [])]:
                bad_cal.append(r["id"])
    rep.check("test_new_fillings: held-out operator pairs", bad_ops)
    rep.check("test_new_fillings: held-out callee patterns", bad_cal)

    tnb = data["test_new_bodies"]
    body_counts = Counter()
    for i, r in enumerate(tnb):
        p = parsed_cache["test_new_bodies"].get(i)
        if p is None:
            continue
        called = {c["target"] for c in p["calls"]}
        combos = {f"{C.body_shape(f['body'])}:{C.body_ops(f['body'])}"
                  for f in p["fns"] if f["name"] in called}
        for combo in combos:
            if combo in {f"{s}:{a}{b}" for s in HELD_OUT_BODY
                         for a, b in HELD_OUT_BODY[s]}:
                body_counts[combo] += 1
    rep.check("test_new_bodies: 100 rows of each held-out body combination",
              [] if body_counts == Counter({f"{s}:{a}{b}": 100 for s in HELD_OUT_BODY
                                            for a, b in HELD_OUT_BODY[s]})
              else [dict(body_counts)])

    tns = data["test_new_skeletons"]
    rep.check("test_new_skeletons: 33 rows of each tier-B skeleton",
              [] if Counter(r["skeleton"] for r in tns)
              == Counter({sk: 33 for sk in split["tier_b"]})
              else [Counter(r["skeleton"] for r in tns).most_common(3)])
    rep.check("test_new_skeletons: no other skeleton",
              [r["id"] for r in tns if r["skeleton"] not in split["tier_b"]])
    tnt = data["test_new_triples"]
    rep.check("test_new_triples: 33 rows of each middle skeleton",
              [] if Counter(r["skeleton"] for r in tnt)
              == Counter({sk: 33 for sk in split["middle"]})
              else [Counter(r["skeleton"] for r in tnt).most_common(3)])
    rep.check("test_new_triples: exactly one new triple per row",
              [r["id"] for i, r in enumerate(tnt)
               if i in parsed_cache["test_new_triples"]
               and sum(1 for g in ngrams(parsed_cache["test_new_triples"][i]["layout"], 3)
                       if g not in trained_ngrams[3]) != 1])
    rep.check("test_new_triples: the new triple is reserved",
              [r["id"] for i, r in enumerate(tnt)
               if i in parsed_cache["test_new_triples"]
               and not any(g in MIDDLE_TRIPLES and g not in trained_ngrams[3]
                           for g in ngrams(parsed_cache["test_new_triples"][i]["layout"], 3))])

    tb = data["test_beyond"]
    five_set, four_set = set(five), set(four)
    rep.check("test_beyond: five-node and four-call pools",
              [r["id"] for r in tb if r["skeleton"] not in five_set | four_set])
    rep.check("test_beyond: 750 five-node and 748 four-call rows",
              [] if (sum(r["skeleton"] in five_set for r in tb),
                     sum(r["skeleton"] in four_set for r in tb)) == (750, 748)
              else [Counter(r["skeleton"] in four_set for r in tb)])
    rep.check("test_beyond: 5 rows per five-node skeleton",
              [] if Counter(r["skeleton"] for r in tb if r["skeleton"] in five_set)
              == Counter({sk: 5 for sk in five_set}) else ["counts"])
    rep.check("test_beyond: 11 rows per four-call skeleton",
              [] if Counter(r["skeleton"] for r in tb if r["skeleton"] in four_set)
              == Counter({sk: 11 for sk in four_set}) else ["counts"])
    rep.check("test_beyond: within the 704 cap",
              [r["id"] for r in tb if len(r["target_hex"]) > CAP])

    for test_name, control_name in (("test_new_skeletons", "test_control"),
                                    ("test_new_triples", "test_new_triples_control")):
        held = data[test_name]
        ctrl = data[control_name]
        rep.check(f"{control_name}: same row count as {test_name}",
                  [] if len(ctrl) == len(held) else [(len(ctrl), len(held))])
        bad_link, bad_match, bad_class = [], [], []
        for i, r in enumerate(ctrl):
            src = held[i] if i < len(held) else None
            if src is None:
                bad_link.append(r["id"])
                continue
            problems = control_row_bad(src, r, split)
            if "control_of" in problems:
                bad_link.append(r["id"])
            if any(p in problems for p in ("same definitions, call count and operations",
                                           "control_matched is 1 or 2",
                                           "control_matched length flag")):
                bad_match.append(r["id"])
            if "trained anchor/bulk form" in problems:
                bad_class.append(r["id"])
        rep.check(f"{control_name}: control_of links the paired row", bad_link)
        rep.check(f"{control_name}: same definitions, calls, ops and length",
                  bad_match)
        rep.check(f"{control_name}: controls are trained anchor/bulk forms", bad_class)

    print("\nlegacy and retention", flush=True)
    legacy = data["test_legacy"]
    run1 = {}
    for src in ("test_new_combinations", "test_deeper"):
        path = RUN1_DIR / f"{src}.jsonl"
        if path.exists():
            run1[src] = load(path)
            hashes = manifest.get("source_hashes", {})
            digest = hashes.get(f"{src}.jsonl", hashes.get(src))
            rep.check(f"manifest source hash for {src}",
                      [] if digest == file_digest(path) else ["differs"])
        else:
            rep.check(f"run 1 {src} is available", ["missing"])
            run1[src] = []
    source_by_id = {r["id"]: (src, r) for src, rows in run1.items() for r in rows}
    bad_src, bad_fields = [], []
    for r in legacy:
        found = source_by_id.get(r.get("old_id"))
        if found is None:
            bad_src.append(r["id"])
            continue
        src, old = found
        if any(r.get(k) != old.get(k) for k in
               ("prompt", "value", "target_hex", "code_hex", "expr", "functions",
                "operands", "calls", "entry_offset")):
            bad_fields.append(r["id"])
        if r.get("old_combo") != old.get("combo") or r.get("old_family") != old.get("shape"):
            bad_fields.append(r["id"])
    rep.check("test_legacy: every row comes from a run-1 file", bad_src)
    rep.check("test_legacy: copied fields are unchanged", bad_fields)
    for src in ("test_new_combinations", "test_deeper"):
        ids = [r.get("old_id") for r in legacy if r.get("old_id", "").startswith(src + "-")]
        expected = {f"{src}-{i:06d}" for i in range(0, 2000, 2)}
        expected_odd = {f"{src}-{i:06d}" for i in range(1, 2000, 2)}
        rep.check(f"test_legacy: every second {src} row",
                  [] if set(ids) in (expected, expected_odd) and len(ids) == 1000
                  else [(len(ids), len(set(ids)))])
    train_keys = {program_key(p["fns"], p["main"]) for p in train_parsed.values()}
    legacy_keys = [program_key(parsed_cache["test_legacy"][i]["fns"],
                               parsed_cache["test_legacy"][i]["main"])
                   for i in range(len(legacy)) if i in parsed_cache["test_legacy"]]
    rep.check("test_legacy: programs absent from training",
              [legacy[i]["id"] for i in range(len(legacy))
               if i in parsed_cache["test_legacy"]
               and program_key(parsed_cache["test_legacy"][i]["fns"],
                               parsed_cache["test_legacy"][i]["main"]) in train_keys])
    p3 = p3_set()
    rep.check("test_legacy: only trained skeletons and P3",
              [r["id"] for r in legacy
               if r["skeleton"] not in split["trained"] and r["skeleton"] not in p3])

    ret = data["test_retention"]
    ret_shapes = Counter(r["shape"] for r in ret)
    rep.check("test_retention: 200 L, 300 B, 500 LN/RN",
              [] if ret_shapes["L"] == 200 and ret_shapes["B"] == 300
              and ret_shapes["LN"] + ret_shapes["RN"] == 500 else [dict(ret_shapes)])
    rep.check("test_retention: B rows 100 per operation",
              [] if Counter(r["ops"] for r in ret if r["shape"] == "B")
              == Counter({"+": 100, "-": 100, "*": 100}) else ["counts"])
    ret_nested = Counter(r["combo"] for r in ret if r["shape"] in ("LN", "RN"))
    rep.check("test_retention: twelve trained combinations, 8 x 42 and 4 x 41",
              [] if set(ret_nested) <= C.TRAIN_COMBOS
              and Counter(ret_nested.values()) == {42: 8, 41: 4} else [Counter(ret_nested.values())])
    rep.check("test_retention: every operand from the old reserved pool",
              [r["id"] for r in ret for v in r["operands"]
               if not (v >= 1000 and C.splitmix64(v + 20261209) % 5 == 0)])
    rep.check("test_retention: L operands 4-8 digits",
              [r["id"] for r in ret if r["shape"] == "L"
               and not 4 <= len(str(r["operands"][0])) <= 8])
    rep.check("test_retention: expression operands 4-6 digits",
              [r["id"] for r in ret if r["shape"] != "L"
               and not all(4 <= len(str(v)) <= 6 for v in r["operands"])])

    print("\nprobes", flush=True)
    pns = data["probe_new_skeletons"]
    rep.check("probe_new_skeletons: only tier-B skeletons",
              [r["id"] for r in pns if r["skeleton"] not in split["tier_b"]])
    pns_counts = Counter(r["skeleton"] for r in pns)
    extra = set(sorted(split["tier_b"],
                       key=lambda n: h(SEED, "probe-extra", n))[:3])
    want_pns = {sk: 3 + (sk in extra) for sk in split["tier_b"]}
    rep.check("probe_new_skeletons: 3 per skeleton plus the 3 hash-chosen extras",
              [] if pns_counts == want_pns else [pns_counts - Counter(want_pns),
                                                 Counter(want_pns) - pns_counts])
    pb = data["probe_beyond"]
    pb_counts = Counter(r["skeleton"] for r in pb)
    chosen = sorted(five + four, key=lambda sk: h(SEED, "probe-beyond", sk))[:25]
    rep.check("probe_beyond: 4 rows of each of the 25 hash-chosen skeletons",
              [] if pb_counts == Counter({sk: 4 for sk in chosen}) else [pb_counts])

    print("\nenvelope", flush=True)
    man_env = manifest.get("envelope", {})
    # The note calls this envelope_by_calls; the generator writes the same
    # counts under envelope.counts.  Accept either spelling.
    man = manifest.get("envelope_by_calls") or man_env.get("counts", {})
    rep.check("manifest envelope_by_calls lengths",
              [] if man.get("len") == {f"{c},{l}": n for (c, l), n in
                                       sorted(env_counts["len"].items())} else ["differ"])
    rep.check("manifest envelope_by_calls entry offsets",
              [] if man.get("entry") == {str(e): n for e, n in
                                         sorted(env_counts["entry"].items())} else ["differ"])
    rep.check("manifest envelope_by_calls call distances",
              [] if man.get("off") == {f"{c},{k},{o}": n for (c, k, o), n in
                                       sorted(env_counts["off"].items())} else ["differ"])
    rep.check("manifest envelope lengths by call count",
              [] if man_env.get("target_lengths")
              == sorted(f"{c},{l}" for c, l in env["len"]) else ["differ"])
    rep.check("manifest overall envelope entry offsets",
              [] if man_env.get("entry_offsets") == sorted(env["overall_entry"]) else ["differ"])
    rep.check("manifest envelope call distances by call count",
              [] if man_env.get("call_distances")
              == sorted(f"{c},{k},{o}" for c, k, o in env["off"]) else ["differ"])
    protected_files = ["test_trained_forms", "test_new_values", "test_unseen_phrasings",
                       "test_new_fillings", "test_new_bodies", "test_new_skeletons",
                       "test_control", "test_new_triples", "test_new_triples_control",
                       "test_beyond", "probe_new_skeletons", "probe_beyond"]
    for name in FILES:
        if name in (TRAIN, "test_retention"):
            continue
        bad = []
        for i, r in enumerate(data[name]):
            if r.get("task") != "func":
                continue
            p = parsed_cache[name].get(i)
            if p is None:
                bad.append(r["id"])
                continue
            overall = name in ("test_beyond", "probe_beyond")
            inside = row_in_envelope(r, p, env, overall=overall)
            if r.get("in_envelope") is not inside:
                bad.append(r["id"])
            if name in protected_files and not inside:
                bad.append(r["id"])
        rep.check(f"{name}: in_envelope recomputed" +
                  (" and enforced" if name in protected_files else ""), bad,
                  sum(r.get("task") == "func" for r in data[name]))

    print("\ncross-file uniqueness", flush=True)
    bad_within, bad_across = unique_programs(data, parsed_cache)
    rep.check("no program repeated under f/g renaming within a file", bad_within)
    rep.check("no program repeated under f/g renaming across files", bad_across)
    t_within, t_across = target_repeats(data)
    rep.check("no target repeated within a file", t_within)
    rep.check("no target repeated across files", t_across)
    rep.check("no prompt repeated across files", prompt_repeats(data))
    rep.check("no target above 1,000 hex digits",
              [r["id"] for rows in data.values() for r in rows
               if len(r["target_hex"]) > 1000])
    rep.check("no test target above 760 hex digits",
              [r["id"] for name in TEST_SPLITS + PROBE_SPLITS for r in data[name]
               if len(r["target_hex"]) > TEST_CAP])

    print("\nambiguity rules 1-16 on protected rows", flush=True)
    for name in protected_files:
        bad49, bad14, bad0 = [], [], []
        value_counts = Counter(r["value"] for r in data[name])
        for i, r in enumerate(data[name]):
            p = parsed_cache[name].get(i)
            if p is None:
                bad49.append(r["id"])
                continue
            if not C.cheap_ambiguity_ok(p["fns"], p["main"], r["value"]):
                bad49.append(r["id"])
            if rules_14_16_bad(p["fns"], p["main"], r["value"]):
                bad14.append(r["id"])
            if r["value"] == 0:
                bad0.append(r["id"])
        rep.check(f"{name}: rules 4-9 and 11", bad49, len(data[name]))
        rep.check(f"{name}: rule 11 (value is not 0)", bad0, len(data[name]))
        rep.check(f"{name}: rules 14-16", bad14, len(data[name]))
        rep.check(f"{name}: rule 12 (no value more than ten times)",
                  [v for v, c in value_counts.items() if c > 10])
    if args.skip_mutants:
        rep.info("rule 10", "SKIPPED (--skip-mutants)")
    else:
        print("\nrule 10: machine mutants under QEMU", flush=True)
        row_mutants, jobs = {}, set()
        for name in protected_files:
            for i, r in enumerate(data[name]):
                p = parsed_cache[name].get(i)
                if p is None:
                    continue
                try:
                    codes = [c.hex() for c in C.machine_mutants(p["fns"], p["main"])]
                except (ValueError, KeyError, IndexError):
                    codes = []
                row_mutants[(name, i)] = codes
                jobs.update(codes)
        items = sorted(jobs)
        with multiprocessing.Pool(args.workers) as pool:
            results = list(progress(pool.imap(_run_mutant, items, chunksize=64),
                                    len(items), "mutants"))
        got = dict(results)
        for name in protected_files:
            bad = [r["id"] for i, r in enumerate(data[name])
                   if any(got.get(code) == r["value"]
                          for code in row_mutants.get((name, i), []))]
            rep.check(f"{name}: rule 10 (machine mutants change the value)",
                      bad, len(data[name]))

    if args.skip_rule17:
        rep.info("rule 17", "SKIPPED (--skip-rule17)")
    else:
        print("\nrule 17: no trained skeleton with the same material", flush=True)
        trained_by_key = defaultdict(list)
        for sk in split["trained"]:
            s = by_name[sk]
            trained_by_key[(tuple(sorted(s["arities"])), s["lits"], s["ops"])].append(s)
        for name in ("test_new_skeletons", "test_new_triples", "test_beyond",
                     "probe_new_skeletons", "probe_beyond"):
            rep.check(f"{name}: rule 17",
                      rule17_bad(data[name], parsed_cache[name], trained_by_key),
                      len(data[name]))

    print("\nQEMU execution of every distinct target", flush=True)
    if args.skip_execution:
        rep.info("QEMU execution", "SKIPPED (--skip-execution)")
    else:
        distinct, conflict = {}, []
        for name, rows in data.items():
            for r in rows:
                key = r["target_hex"]
                if key in distinct and distinct[key] != r["value"]:
                    conflict.append(r["id"])
                distinct.setdefault(key, r["value"])
        rep.check("one value per distinct target", conflict)
        items = sorted(distinct.items())
        with multiprocessing.Pool(args.workers) as pool:
            results = list(progress(pool.imap(_run_target, items, chunksize=64),
                                    len(items), "qemu"))
        got = {t: (v, rc) for t, v, rc in results}
        for name in FILES:
            rep.check(f"{name}: exit value equals the row's value",
                      [(r["id"], r["value"], got[r["target_hex"]][0]) for r in data[name]
                       if got[r["target_hex"]][0] != r["value"]], len(data[name]))
            rep.check(f"{name}: process exit code is value mod 256",
                      [(r["id"], r["value"], got[r["target_hex"]][1]) for r in data[name]
                       if got[r["target_hex"]][1] != r["value"] % 256], len(data[name]))
        rep.info("distinct targets executed", f"{len(items):,}")

    elapsed = time.perf_counter() - t_start
    print(f"\n{rep.n} checks: {rep.n - rep.failures} passed, {rep.failures} failed, "
          f"{elapsed:.1f}s", flush=True)
    print("RESULT: " + ("FAIL" if rep.failures else "OK"), flush=True)
    return 1 if rep.failures else 0


def _run_target(item):
    target, value = item
    run = elf.run(bytes.fromhex(target))
    return target, run.exit_value, run.returncode


def _run_mutant(code):
    run = elf.run(elf.build(bytes.fromhex(code)), timeout=0.5)
    return code, run.exit_value


def check_manifest_basics(rep, manifest, data, contract_path):
    rep.check("manifest task", [] if manifest.get("task") == "func" else [manifest.get("task")])
    rep.check("manifest seed", [] if manifest.get("seed") == SEED else [manifest.get("seed")])
    rep.check("manifest train_splits", [] if manifest.get("train_splits") == [TRAIN]
              else [manifest.get("train_splits")])
    rep.check("manifest test_splits order", [] if manifest.get("test_splits") == TEST_SPLITS
              else [manifest.get("test_splits")])
    rep.check("manifest probe_splits", [] if manifest.get("probe_splits") == PROBE_SPLITS
              else [manifest.get("probe_splits")])
    rep.check("manifest paired_test_splits", [] if manifest.get("paired_test_splits") == PAIRS
              else [manifest.get("paired_test_splits")])
    rep.check("manifest size_field", [] if manifest.get("size_field") == "true"
              else [manifest.get("size_field")])
    rep.check("manifest max_nodes", [] if manifest.get("max_nodes") == MAX_NODES
              else [manifest.get("max_nodes")])
    rep.check("manifest envelope_floor",
              [] if manifest.get("envelope_floor") == ENVELOPE_FLOOR
              else [manifest.get("envelope_floor")])
    rep.check("manifest rows_planned",
              [] if manifest.get("rows_planned")
              == {f"{n}.jsonl": EXPECTED_ROWS[n] for n in FILES}
              else [manifest.get("rows_planned")])
    rep.check("manifest contract_sha256", [] if manifest.get("contract_sha256")
              == file_digest(contract_path) else ["differs"])
    names = [Path(f).stem for f in manifest.get("files", {})]
    rep.check("manifest lists exactly the fifteen data files",
              [] if sorted(names) == sorted(FILES) else [sorted(names)])
    rep.check("every listed file exists",
              [n for n in names if not (contract_path.parent / f"{n}.jsonl").exists()])
    rep.check("no unlisted .jsonl file",
              sorted(f.stem for f in contract_path.parent.glob("*.jsonl")
                     if f.stem not in names))
    for name in FILES:
        rec = manifest.get("files", {}).get(f"{name}.jsonl", {})
        rows = data[name]
        rep.check(f"{name}: manifest row count", [] if rec.get("rows") == len(rows)
                  else [(rec.get("rows"), len(rows))])
        rep.check(f"{name}: proposal row count", [] if len(rows) == EXPECTED_ROWS[name]
                  else [(len(rows), EXPECTED_ROWS[name])])
        rep.check(f"{name}: manifest longest target",
                  [] if rec.get("longest_target_hex")
                  == max((len(r["target_hex"]) for r in rows), default=0)
                  else ["differs"])
        path = contract_path.parent / f"{name}.jsonl"
        rep.check(f"{name}: sha256",
                  [] if path.exists() and manifest.get("sha256", {}).get(f"{name}.jsonl")
                  == file_digest(path) else ["missing" if not path.exists() else "differs"])
        rep.check(f"{name}: shape histogram",
                  [] if manifest.get("shape_histograms", {}).get(f"{name}.jsonl")
                  == {str(k): c for k, c in sorted(Counter(r["shape"] for r in rows).items())}
                  else ["differs"])
        rep.check(f"{name}: combo histogram",
                  [] if manifest.get("combo_histograms", {}).get(f"{name}.jsonl")
                  == {str(k): c for k, c in sorted(Counter(r["combo"] for r in rows).items())}
                  else ["differs"])
        rep.check(f"{name}: target length set",
                  [] if manifest.get("target_hex_lengths", {}).get(name)
                  == sorted({len(r["target_hex"]) for r in rows}) else ["differs"])


def rules_14_16_bad(fns, main, value):
    """Run 2's collapse answers: call -> any argument, two-argument call ->
    arg0 + arg1 / arg0 * arg1, B argument -> either literal."""
    by_name = {f["name"]: f for f in fns}
    for path in call_paths(main):
        call = get_at(main, path)
        args = call[2]
        for arg in args:
            if C.ev(C.put_at(main, path, arg), {}, by_name) == value:
                return True
        if len(args) == 2 and not any(has_call(a) for a in args):
            for op in ("+", "*"):
                if C.ev(C.put_at(main, path, (op, args[0], args[1])), {}, by_name) == value:
                    return True
        for k, arg in enumerate(args):
            if isinstance(arg, tuple) and not is_call(arg) \
                    and isinstance(arg[1], int) and isinstance(arg[2], int):
                for lit in (arg[1], arg[2]):
                    new_args = args[:k] + (lit,) + args[k + 1:]
                    if C.ev(C.put_at(main, path, ("call", call[1], new_args)),
                            {}, by_name) == value:
                        return True
    return False


def grammar_row_facts(row, parsed, split=""):
    fns, main = parsed["fns"], parsed["main"]
    facts = {}
    bodies = True
    for fn in fns:
        bshape = C.body_shape(fn["body"])
        ops = C.body_ops(fn["body"])
        bodies &= bshape in ("B", "LN", "RN")
        if bshape == "B":
            bodies &= len(ops) == 1 and ops in OPS
        elif bshape in ("LN", "RN"):
            # test_new_bodies deliberately uses the six combinations held out
            # since the expressions run; every other file uses trained ones.
            bodies &= len(ops) == 2 and all(o in OPS for o in ops)
            if split != "test_new_bodies":
                bodies &= f"{bshape}:{ops}" in C.TRAIN_COMBOS
        bodies &= all(2 <= v <= 99 for v in literals(fn["body"]))
        bodies &= all(p in C._walk(fn["body"]) for p in fn["params"])
        bodies &= C.body_ok(fn)
    if len(fns) == 2 and len(fns[0]["params"]) == len(fns[1]["params"]):
        bodies &= C.body_signature(fns[0]) != C.body_signature(fns[1])
    facts["body grammar: shapes, trained combinations, literals, parameters, grid"] = bodies
    operands = [v for f in fns for v in literals(f["body"])] + literals(main)
    facts["all function literals are 2..99"] = all(2 <= v <= 99 for v in operands)
    facts["function count is one or two"] = len(fns) in (1, 2)
    return facts


def rule17_bad(rows, parsed_cache, trained_by_key, fns_by_row=None):
    """Rows a trained skeleton with the same material can answer by value.

    The row's call names, literals and operation signs are filled into the
    trained skeleton in text order, exactly as the generator does it.
    """
    bad = []
    for i, row in enumerate(rows):
        parsed = parsed_cache.get(i)
        if parsed is None:
            bad.append(row.get("id"))
            continue
        fns, main = parsed["fns"], parsed["main"]
        names = [get_at(main, p)[1] for p in call_paths(main)]
        arity_of = {f["name"]: len(f["params"]) for f in fns}
        lits, ops = literals(main), main_infix_ops(main)
        key = (tuple(sorted(len(get_at(main, p)[2]) for p in call_paths(main))),
               len(lits), len(ops))
        hit = False
        for t in trained_by_key.get(key, []):
            want_arities = arities_text(t["tree"])
            for perm in set(itertools.permutations(names)):
                if [arity_of[q] for q in perm] != want_arities:
                    continue
                ni, li, oi = iter(perm), iter(lits), iter(ops)

                def fill(e):
                    if isinstance(e, int):
                        return next(li)
                    if is_call(e):
                        return ("call", next(ni), tuple(fill(a) for a in e[2]))
                    left = fill(e[1])
                    op = next(oi)
                    right = fill(e[2])
                    return (op, left, right)

                if C.ev(fill(t["tree"]), {}, {f["name"]: f for f in fns}) == row["value"]:
                    hit = True
                    break
            if hit:
                break
        if hit:
            bad.append(row.get("id"))
    return bad


if __name__ == "__main__":
    sys.exit(main())