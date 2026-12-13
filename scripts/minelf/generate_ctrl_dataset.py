#!/usr/bin/env python3
"""Generate the branches/loops pilot dataset (design/build/pilotgen.brief.md).

--pilot builds the 32,000-row pilot: 14,000 replayed run-2 rows, 12,000
one-conditional functions and 6,000 counted-loop rows, plus the five test
families.  Every row is compiled by ctrl.compile_program, valued by
ctrl.value and run under qemu-riscv64 before it is written.  The full-run
mode is deliberately left as a stub at the end of this file.

Replay rows come from run 2's own train_140k.jsonl (the run-2 generator and
its modules are imported); their trees are recovered with
generate_func2_dataset.parse_* and re-compiled, so their bytes are exactly
what run 2 produced.  Natural twins use prose.render when prose.py exists.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctrl  # noqa: E402
import elf  # noqa: E402
import generate_dataset as D  # noqa: E402
import generate_expr_dataset as G  # noqa: E402
import generate_func_dataset as F  # noqa: E402
import generate_func2_dataset as F2  # noqa: E402

TASK = "ctrl"
SEED = 20261213
CAP = 704
TRAIN_FILE = "train_32k"
PILOT_TOTAL = 32_000
REPLAY_ROWS = 14_000
IF_ROWS = 12_000
LOOP_ROWS = 6_000
VALIDATION_TAIL = 500
TWIN_RATE = 0.30
OUT_DEFAULT = D.REPO / "dataset" / "processed" / "ctrl_pilot"
FUNC2_DIR = D.REPO / "dataset" / "processed" / "func2"
FUNC2_TRAIN = FUNC2_DIR / "train_140k.jsonl"
RUN_LOG = D.REPO / "design" / "build" / "pilotgen.run.log"
NS = uuid.uuid5(uuid.NAMESPACE_URL, "kai-ctrl-pilot")

CMPS = ("<", ">", "<=", ">=", "==", "!=")
CMP_WORDS = {"<": "is less than", ">": "is greater than", "==": "equals",
             "!=": "is not equal to", "<=": "is at most", ">=": "is at least"}
CMP_WORDS_HELD = {"<": "is below", ">": "is above", "==": "is the same as",
                  "!=": "differs from", "<=": "is no more than",
                  ">=": "is no less than"}
COND_FRAMES_SEEN = (
    "{A} if {C}, otherwise {B}",
    "if {C} then {A} else {B}",
    "{A} when {C} and {B} otherwise",
    "{C} ? {A} : {B}",
    "{A} if {C} else {B}",
    "when {C}, {A}; otherwise {B}",
)
COND_FRAMES_HELD = (
    "{A} provided that {C}, and {B} if not",
    "in case {C}, {A}; else {B}",
    "{B} unless {C}, in which case {A}",
)
LOOP_FRAMES_SEEN = (
    "the sum of {E} for i from {A} {to} {B}",
    "add up {E} for every i from {A} {to} {B}",
)
LOOP_FRAME_HELD = "the total of {E} as i goes from {A} {to} {B}"

# Arm forms: trained run-2 body shapes (B, LN, RN), at most two operations,
# with fixed one-digit literals so every form's branch/skip offset is trained.
ARM_FORMS_1 = (
    ("x+1", ("+", "x", 1)),
    ("x-1", ("-", "x", 1)),
    ("x*2", ("*", "x", 2)),
    ("2*x", ("*", 2, "x")),
    ("2-x", ("-", 2, "x")),
    ("x+x", ("+", "x", "x")),
    ("x*x", ("*", "x", "x")),
    ("x*2+3", ("+", ("*", "x", 2), 3)),
    ("x+x*2", ("+", "x", ("*", "x", 2))),
    ("x+2-3", ("-", ("+", "x", 2), 3)),
    ("(x+1)*2", ("*", ("+", "x", 1), 2)),
    ("x*3+1", ("+", ("*", "x", 3), 1)),
)
ARM_FORMS_2 = (
    ("x+y", ("+", "x", "y")),
    ("x-y", ("-", "x", "y")),
    ("y-x", ("-", "y", "x")),
    ("x*y", ("*", "x", "y")),
    ("x+y+1", ("+", ("+", "x", "y"), 1)),
    ("(x+y)*2", ("*", ("+", "x", "y"), 2)),
    ("x+y*2", ("+", "x", ("*", "y", 2))),
    ("x*2+y", ("+", ("*", "x", 2), "y")),
    ("x*(y+1)", ("*", "x", ("+", "y", 1))),
    ("x*y+1", ("+", ("*", "x", "y"), 1)),
    ("x-(y+1)", ("-", "x", ("+", "y", 1))),
    ("x+1-y", ("-", ("+", "x", 1), "y")),
)
HELD_ARM_PAIRS = frozenset({(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4),
                            (6, 7), (7, 6), (8, 9), (9, 8), (10, 11), (11, 10)})

# Trained run-2 mains whose call arguments are all literal slots.  Values are
# zeroed; the generator fills the slots (call arguments are controlled).
MAIN_TEMPLATE_TEXT = {
    (1, 1): ("(f(65) - 9) - 21", "(91 + g(2)) - 8", "(8 - 3) + g(51)",
             "g(48)", "g(11) - (16 - 7)", "f(27) * 89", "35 * (g(5) + 5)",
             "2 - f(52)"),
    (1, 2): ("(f(58) * f(6)) * 4", "(g(8) - 19) * g(39)",
             "g(4) - (f(64) * 31)", "f(26) + f(3)"),
    (2, 1): ("(f(65, 27) + 45) - 6", "(8 + g(8, 5)) - 3",
             "(3 * 22) * f(2, 6)", "f(4, 3)", "g(5, 50) + (4 * 4)",
             "g(5, 8) * 69", "3 * (g(58, 17) + 7)", "8 + g(44, 8)"),
    (2, 2): ("(g(32, 3) * 4) - f(65, 93)", "f(24, 59) * (f(6, 89) - 7)",
             "f(82, 21) - f(2, 5)"),
}


def uid(*parts):
    """A real, deterministic UUID for a program/group key."""
    return str(uuid.uuid5(NS, "|".join(map(str, parts))))


def zero_literals(e):
    if isinstance(e, int):
        return 0
    if isinstance(e, str):
        return e
    if F.is_call(e):
        return ("call", e[1], tuple(zero_literals(a) for a in e[2]))
    return (e[0], zero_literals(e[1]), zero_literals(e[2]))


MAIN_TEMPLATES = {k: tuple(zero_literals(F2.parse_expr(t)) for t in texts)
                  for k, texts in MAIN_TEMPLATE_TEXT.items()}


def tree_literals(x, out=None):
    """Every integer literal of a tree, including loop statements."""
    out = [] if out is None else out
    if isinstance(x, int) and not isinstance(x, bool):
        out.append(x)
    elif isinstance(x, (tuple, list)):
        for v in x:
            tree_literals(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            tree_literals(v, out)
    return out


def arm_forms(arity):
    return ARM_FORMS_1 if arity == 1 else ARM_FORMS_2


def build_pilot(seed=SEED, workers=1, out=OUT_DEFAULT, skip_qemu=False):
    t_start = time.perf_counter()
    timings = {}
    out = Path(out)

    def timed(name, fn):
        t = time.perf_counter()
        result = fn()
        timings[name] = round(time.perf_counter() - t, 3)
        D.say(f"  {name}: {timings[name]:.1f}s")
        return result

    D.say(f"ctrl pilot -> {out}  seed {seed}  workers {workers}")
    prose, prose_status = load_prose()
    if prose is not None:
        try:
            probe = [{"name": "f", "params": ("x",), "body": ("+", "x", 1)}]
            prose.render(probe, ("call", "f", (1,)), random.Random(1))
        except Exception as exc:  # noqa: BLE001 - a stub is expected in parallel
            prose, prose_status = None, f"stub: {type(exc).__name__}: {exc}"
    D.say(f"prose: {prose_status}")

    skeletons, by, split_info = choose_replay_skeletons()
    replay, _ = timed("replay", lambda: build_replay(
        D.rng(seed, "replay"), skeletons=skeletons))
    if len(replay) != REPLAY_ROWS:
        raise RuntimeError(f"replay has {len(replay)} rows")

    # With renderer twins the family allocations include them; without the
    # renderer the same allocations are all formal rows.
    if_base = 9_234 if prose is not None else IF_ROWS
    loop_base = 4_610 if prose is not None else LOOP_ROWS
    if_rows = timed("if_else", lambda: ifelse_rows(
        if_base, seed, split=TRAIN_FILE, id_prefix=f"{TRAIN_FILE}-if"))
    loop_rows_ = timed("loops", lambda: loop_rows(
        loop_base, seed, split=TRAIN_FILE, id_prefix=f"{TRAIN_FILE}-loop"))
    twin_stats = {}
    if prose is not None:
        if_rows, twin_stats["if_else"] = add_natural_twins(
            if_rows, seed, prose, n_groups=IF_ROWS - if_base)
        loop_rows_, twin_stats["loop"] = add_natural_twins(
            loop_rows_, seed, prose, n_groups=LOOP_ROWS - loop_base)
    if len(if_rows) != IF_ROWS or len(loop_rows_) != LOOP_ROWS:
        raise RuntimeError(f"family sizes {len(if_rows)}, {len(loop_rows_)}")
    train_rows = replay + if_rows + loop_rows_
    if len(train_rows) != PILOT_TOTAL:
        raise RuntimeError(f"train has {len(train_rows)} rows")
    for attempt in range(100):
        order = D.rng(seed, "train-order", attempt)
        order.shuffle(train_rows)
        tail = train_rows[-VALIDATION_TAIL:]
        if ({r.get("family") for r in tail} >= {"functions", "if_else",
                                                "counted_sum"}
                and {r.get("comparison") for r in tail
                     if r.get("family") == "if_else"} == set(CMPS)):
            break
    else:
        raise RuntimeError("validation tail does not cover families/comparisons")
    validation = {"rows": VALIDATION_TAIL, "reshuffles": attempt,
                  "by_family": histogram(tail, lambda r: r.get("family")),
                  "by_comparison": histogram(tail, lambda r: r.get("comparison")),
                  "by_trips": histogram(tail, lambda r: r.get("trips", "none"))}

    D.say("test files")
    tests = {}
    tests["test_branch_pairs"] = timed("test_branch_pairs", lambda:
        branch_pair_rows(500, seed, "test_branch_pairs", held_every=3))
    tests["test_branch_boundary"] = timed("test_branch_boundary", lambda:
        boundary_rows(200, seed, "test_branch_boundary", held_every=3))
    tests["test_branch_new_arms"] = timed("test_branch_new_arms", lambda:
        branch_pair_rows(300, seed, "test_branch_new_arms",
                         arm_pairs=sorted(HELD_ARM_PAIRS)))
    tests["test_loop_values"] = timed("test_loop_values", lambda:
        loop_rows(600, seed, split="test_loop_values", test=True))
    tests["test_retention"] = timed("test_retention", retention_rows)
    tests["test_trained_forms"] = timed("test_trained_forms", lambda:
        trained_form_rows(skeletons, by, split_info, 300, seed,
                          "test_trained_forms"))
    if prose is not None:
        for name, rows_ in list(tests.items()):
            tests[name], twin_stats[name] = add_natural_twins(
                rows_, seed, prose)
    all_rows = train_rows + [r for rows_ in tests.values() for r in rows_]

    qemu_stats = {"skipped": True} if skip_qemu else timed(
        "qemu", lambda: qemu_check(all_rows, workers))
    return write_pilot(out, train_rows, tests, {
        "seed": seed, "workers": workers, "prose_status": prose_status,
        "prose_available": prose is not None, "twin_stats": twin_stats,
        "validation": validation, "qemu": qemu_stats, "timings": timings,
        "skeletons": skeletons, "t_start": t_start,
    })


def flat_hist(rows, field):
    return {str(k): v for k, v in sorted(Counter(
        value for r in rows for value in r.get(field, [])).items())}


def write_pilot(out, train_rows, tests, info):
    out.mkdir(parents=True, exist_ok=True)
    files, hashes = {}, {}
    for name, rows in [(TRAIN_FILE, train_rows)] + list(tests.items()):
        hashes[name] = D.write_jsonl(out / f"{name}.jsonl", rows)
        files[name] = file_stats(rows)
    total_s = round(time.perf_counter() - info["t_start"], 3)
    info["timings"]["total_s"] = total_s
    if_rows = [r for r in train_rows if r.get("family") == "if_else"]
    loop_rows_ = [r for r in train_rows if r.get("family") == "counted_sum"]
    manifest = {
        "task": TASK,
        "mode": "pilot",
        "seed": info["seed"],
        "cap": CAP,
        "parameters": {"workers": info["workers"],
                       "twin_rate": TWIN_RATE,
                       "validation_tail": VALIDATION_TAIL},
        "prose": {"available": info["prose_available"],
                  "status": info["prose_status"],
                  "twins": info["twin_stats"]},
        "replay": {"rows": REPLAY_ROWS, "numbers": 2_000,
                   "expressions": 3_000, "functions": 9_000,
                   "skeletons": info["skeletons"]},
        "rows_planned": {name: stats["rows"] for name, stats in files.items()},
        "train_rows": len(train_rows),
        "test_rows": {name: len(rows) for name, rows in tests.items()},
        # The trainer reads these to find its final test files.
        "test_splits": list(tests),
        "probe_splits": [],
        # test_loop_values n=0 and n=1 are trained trip counts on purpose: their
        # programs also occur in training (the independent checker lists them).
        "declared_train_overlap": {"test_loop_values": ["n=0", "n=1"]},
        "files": files,
        "sha256": hashes,
        "histograms": {
            "comparison": histogram(if_rows, lambda r: r["comparison"]),
            "arm": histogram(if_rows, lambda r: r.get("arm")),
            "equal_sides": histogram(if_rows, lambda r: r.get("equal_sides")),
            "length": histogram(train_rows, lambda r: len(r["target_hex"])),
            "trips": histogram(loop_rows_, lambda r: r["trips"]),
            "wording": histogram(train_rows, lambda r: r.get("wording")),
            "branch_offsets": flat_hist(if_rows, "branch_offsets"),
            "skip_offsets": flat_hist(if_rows, "skip_offsets"),
            "back_offsets": flat_hist(loop_rows_, "back_offsets"),
        },
        "pairs": {name: len({r["pair"] for r in rows if r.get("pair")})
                  for name, rows in tests.items()},
        "triples": {name: len({r["triple"] for r in rows if r.get("triple")})
                    for name, rows in tests.items()},
        "validation": info["validation"],
        "checks": {"qemu": info["qemu"]},
        "timings": info["timings"],
        "git": {"commit": D.git("rev-parse", "HEAD"),
                "branch": D.git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(D.git("status", "--porcelain"))},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    lines = [
        f"ctrl pilot run {manifest['generated_at']}",
        f"seed {info['seed']}  out {out}",
        f"prose {info['prose_status']}",
        f"train {len(train_rows):,}  " + "  ".join(
            f"{name} {len(rows):,}" for name, rows in tests.items()),
        "timings " + ", ".join(f"{k}={v:.1f}s" for k, v in info["timings"].items()),
        f"qemu {info['qemu']}",
    ]
    RUN_LOG.write_text("\n".join(lines) + "\n")
    D.say("\nSummary")
    for name, stats in files.items():
        D.say(f"  {name:24s} {stats['rows']:7,} rows  "
              f"longest {stats['longest_target_hex']}  "
              f"wording {stats['by_wording']}")
    D.say(f"  wall-clock {total_s:.1f}s; manifest {out / 'manifest.json'}")
    return 0


def build_full(*args, **kwargs):
    raise NotImplementedError(
        "full-run generation is not built yet; the pilot is --pilot")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true",
                    help="build the 32,000-row pilot")
    ap.add_argument("--full", action="store_true",
                    help="reserved for the full run (not implemented)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int,
                    default=min(16, os.cpu_count() or 1))
    ap.add_argument("--skip-qemu", action="store_true",
                    help="tests only: skip the required QEMU verification")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.full:
        build_full()
    if not args.pilot:
        D.say("ERROR: choose --pilot; full-run generation is not built yet")
        return 2
    return build_pilot(args.seed, args.workers, args.out, args.skip_qemu)


def expr_text_var(e, words=False, varmap=None):
    """Expression text with explicit grouping and an optional variable rename."""
    varmap = varmap or {}
    if isinstance(e, int):
        return str(e)
    if isinstance(e, str):
        return varmap.get(e, e)
    if F.is_call(e):
        return f"{e[1]}(" + ", ".join(expr_text_var(a, words, varmap)
                                     for a in e[2]) + ")"
    op = G.OP_WORDS[e[0]] if words else e[0]
    # Every compound child is bracketed, as run 2's F.text does, so that
    # x * (y + 1) is never written as "x times y plus 1".
    left, right = (f"({expr_text_var(c, words, varmap)})"
                   if isinstance(c, tuple) and not F.is_call(c)
                   else expr_text_var(c, words, varmap) for c in e[1:])
    return f"{left} {op} {right}"


def arm_text(e, words=False):
    text = expr_text_var(e, words)
    return f"({text})" if isinstance(e, tuple) and not F.is_call(e) else text


def cond_text(cmp_, left, right, words=False, held=False):
    left_s, right_s = arm_text(left, words), arm_text(right, words)
    if words:
        table = CMP_WORDS_HELD if held else CMP_WORDS
        return f"{left_s} {table[cmp_]} {right_s}"
    return f"{left_s} {cmp_} {right_s}"


def cond_body_text(frame_idx, cmp_, left, right, then, other, words=False,
                   held=False):
    frames = COND_FRAMES_HELD if held else COND_FRAMES_SEEN
    frame = frames[frame_idx % len(frames)]
    return frame.format(A=arm_text(then, words),
                        B=arm_text(other, words),
                        C=cond_text(cmp_, left, right, words, held))


def loop_body_text(cmp_, body, words=False, held=False, frame_idx=0):
    frame = LOOP_FRAME_HELD if held else LOOP_FRAMES_SEEN[frame_idx % 2]
    to = "to" if cmp_ == "<=" else "below"
    start = "1" if cmp_ == "<=" else "0"
    e_text = expr_text_var(body, words, {"v": "i"})
    if isinstance(body, tuple):
        e_text = f"({e_text})"
    return frame.format(E=e_text, A=start, B="x", to=to)


def assemble_prompt(head, body_text, main, def_frame, use_frame, words=False):
    definition = F.DEF_FRAMES[def_frame - 41].format(h=head, b=body_text)
    use = G.ALL_PHRASINGS[use_frame].format(e=F.text(main, words))
    return f"{definition} {use}"


def choose_phrasing(r, held=False):
    """(def frame, use frame, words, conditional/loop frame index)."""
    def_frame = r.choice(F.DEF_HELD if held else F.DEF_SEEN)
    use_frame = r.choice(G.EXPR_HELD_OUT if held else G.EXPR_SEEN)
    words = bool(r.getrandbits(1))
    frame = r.randrange(len(COND_FRAMES_HELD if held else COND_FRAMES_SEEN))
    return def_frame, use_frame, words, frame


def if_prompt(fn, main, def_frame, use_frame, words, frame_idx, held=False):
    _, cmp_, left, right, then, other = fn["body"]
    body = cond_body_text(frame_idx, cmp_, left, right, then, other, words, held)
    return assemble_prompt(F.head(fn), body, main, def_frame, use_frame, words)


def loop_prompt(fn, main, def_frame, use_frame, words, frame_idx, held=False):
    body = fn["body"]
    update = body[3][0][2]
    summand = update[2] if (isinstance(update, tuple) and update[0] == "+"
                            and update[1] == "u") else update
    text = loop_body_text(body[2][0], summand, words, held, frame_idx)
    return assemble_prompt(F.head(fn), text, main, def_frame, use_frame, words)


def literal_value(r, test=False, lo=10, hi=99):
    pool = F.RES2 if test else F.UNRES2
    choices = [v for v in pool if lo <= v <= hi]
    return r.choice(choices)


def small_literal(r, test=False):
    return literal_value(r, test, 10, 99)


def compile_row(functions, main):
    """Compile, value, cap and emulator-check one program."""
    built = ctrl.compile_program(functions, main)
    value, steps = ctrl.evaluate(functions, main)
    code = built["code"]
    target = elf.to_hex(elf.build(code))
    if len(target) > CAP:
        raise ValueError(f"target has {len(target)} hex digits, cap {CAP}")
    emu = ctrl.emu_run(code, max_steps=max(20_000, steps + 1))
    if emu != {"status": "exit", "value": value, "steps": steps}:
        raise ValueError(f"emulator disagrees: {emu} vs value {value} steps {steps}")
    return {"built": built, "value": value, "steps": steps, "code": code,
            "target": target}


def make_row(row_id, family, kind, functions, main, prompt, *, skeleton,
             def_frame, use_frame, words, frame_idx, wording="formal",
             natural_source=None, program_id=None, pair=None, triple=None,
             group=None, trips=None, phrasing_tier="seen", extra=None):
    facts = compile_row(functions, main)
    built = facts["built"]
    positions = {f["name"]: i for i, f in enumerate(functions)}
    calls = [dict(c, position=positions[c["target"]]) for c in built["calls"]]
    lits = tree_literals({"functions": functions, "main": main})
    row = {
        "id": row_id,
        "task": TASK,
        "prompt": prompt,
        "value": facts["value"],
        "target_hex": facts["target"],
        "code_hex": facts["code"].hex(),
        "digits": max((len(str(abs(v))) for v in lits), default=1),
        "phrasing": use_frame,
        "def_phrasing": def_frame,
        "style": "words" if words else "symbols",
        "cond_frame": frame_idx,
        "phrasing_tier": phrasing_tier,
        "expr": F.text(main),
        "functions": [{"name": f["name"], "params": list(f["params"]),
                       "body": ctrl._jsonable(f["body"])} for f in functions],
        "n_functions": len(functions),
        "n_calls": len(calls),
        "calls": calls,
        "entry_offset": built["entry_offset"],
        "function_sizes": built["function_sizes"],
        "family": family,
        "skeleton": skeleton,
        "kind": kind,
        "layout": built["layout"],
        "steps": facts["steps"],
        "branch_offsets": [b["offset"] for b in built["branches"]],
        "skip_offsets": [j["offset"] for j in built["jumps"]
                         if j["block"] == "JF"],
        "back_offsets": [j["offset"] for j in built["jumps"]
                         if j["block"] == "JB"],
        "wording": wording,
        "program_id": program_id or uid(row_id),
        "tree": ctrl.tree_to_json(functions, main),
    }
    if natural_source:
        row["natural_source"] = natural_source
    if pair:
        row["pair"] = pair
    if triple:
        row["triple"] = triple
    if group:
        row["group"] = group
    if trips is not None:
        row["trips"] = trips
    if extra:
        row.update(extra)
    return row


def replay_row(source, source_file):
    """A run-2 row, tree recovered, re-compiled and checked byte-identical."""
    if source.get("task") == "func":
        functions = F2.parse_functions(source["functions"])
        main = F2.parse_expr(source["expr"])
        family = "functions"
        skeleton = source.get("skeleton", "")
    else:
        functions = []
        main = F2.parse_expr(source["expr"])
        family = "numbers" if source.get("shape") == "L" else "expressions"
        skeleton = source.get("shape", "")
    if source.get("task") == "func":
        facts = compile_row(functions, main)
        code = facts["code"]
        value = facts["value"]
        layout = facts["built"]["layout"]
        steps = facts["steps"]
        branch_facts = facts["built"]
    else:
        # Run 2's main-only rows have no ENTRY jump; ctrl.compile_program
        # always emits one, so their bytes come from run 2's own builder.
        code = G.program(main)
        value = ctrl.value([], main)
        emu = ctrl.emu_run(code, max_steps=20_000)
        if emu["status"] != "exit" or emu["value"] != value:
            raise ValueError(f"replay emulator failed for {source['id']}: {emu}")
        built = ctrl.compile_program([], main)
        layout = built["layout"]
        if layout.startswith("ENTRY "):
            layout = layout[len("ENTRY "):]
        steps = emu["steps"]
        branch_facts = built
    if value != source["value"]:
        raise ValueError(f"replay value differs for {source['id']}")
    if code.hex() != source["code_hex"]:
        raise ValueError(f"replay code differs for {source['id']}")
    target = elf.to_hex(elf.build(code))
    if target != source["target_hex"]:
        raise ValueError(f"replay ELF differs for {source['id']}")
    row = dict(source)
    row.update({
        "source_id": source["id"],
        "source_file": source_file,
        "family": family,
        "skeleton": skeleton,
        "kind": "replay",
        "layout": layout,
        "steps": steps,
        "branch_offsets": [b["offset"] for b in branch_facts["branches"]],
        "skip_offsets": [j["offset"] for j in branch_facts["jumps"]
                         if j["block"] == "JF"],
        "back_offsets": [j["offset"] for j in branch_facts["jumps"]
                         if j["block"] == "JB"],
        "wording": "formal",
        "phrasing_tier": "seen",
        "program_id": uid("replay", source_file, source["id"]),
        "tree": ctrl.tree_to_json(functions, main),
    })
    return row


def trained_form_rows(skeletons, by, split_info, count, seed, split,
                      id_prefix=None):
    """New programs on the replayed run-2 skeletons, with reserved literals."""
    id_prefix = id_prefix or split
    form_class, dose_quota, _ = F2.assign_doses(split_info, by)
    rows = []
    per = count // len(skeletons)
    for name in skeletons:
        r = D.rng(seed, "trained-forms", name)
        seen = set()
        made = 0
        attempts = 0
        while made < per:
            attempts += 1
            if attempts > 20_000:
                raise RuntimeError(f"trained forms stuck on {name}")
            sampled = F2.sample_program(r, by[name], mode="test")
            if sampled is None:
                continue
            fns, main = sampled
            key = F.program_key(fns, main)
            if key in seen:
                continue
            seen.add(key)
            def_frame = r.choice(F.DEF_SEEN)
            use_frame = r.choice(G.EXPR_SEEN)
            words = bool(r.getrandbits(1))
            row = F2.make_func2_row(
                split, len(rows), fns, main, by[name], form_class[name],
                "trained", dose_quota[name], def_frame, use_frame, words)
            row["id"] = f"{id_prefix}-{len(rows):06d}"
            ctrl_row = replay_row(row, "generated:func2")
            ctrl_row["family"] = "trained_forms"
            ctrl_row["kind"] = "trained_forms"
            ctrl_row["program_id"] = uid("trained-forms", split, name, made)
            rows.append(ctrl_row)
            made += 1
    return rows


def load_prose():
    try:
        import prose
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        return None, f"unavailable: {type(exc).__name__}: {exc}"
    if not callable(getattr(prose, "render", None)):
        return None, "unavailable: prose.render is not callable"
    return prose, "available"


def add_natural_twins(rows, seed, prose, rate=TWIN_RATE, n_groups=None):
    """Add renderer twins for about `rate` of the program groups.

    A pair or triple is twinned as a group, so its rows stay comparable.
    Returns (rows, stats).  A stub renderer means no natural rows.
    """
    if prose is None:
        return rows, {"available": False, "twins": 0, "groups": 0}
    groups = {}
    for row in rows:
        if row.get("pair"):
            key = ("pair", row["pair"])
        elif row.get("triple"):
            key = ("triple", row["triple"])
        else:
            key = ("program", row["program_id"])
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    r = D.rng(seed, "natural-twins", len(rows))
    r.shuffle(keys)
    wanted = int(round(rate * len(keys))) if n_groups is None else n_groups
    if wanted > len(keys):
        raise ValueError(f"asked for {wanted} twin groups, only {len(keys)}")
    chosen = set(keys[:wanted])
    out = list(rows)
    made = 0
    errors = []
    for key in keys:
        if key not in chosen:
            continue
        for row in groups[key]:
            fns, main = ctrl.tree_from_json(row["tree"])
            try:
                # Natural twins speak at the level of intent: pass the
                # family the generator knows and what the renderer needs
                # (the counted term and bounds, for example).
                detect = getattr(prose, "detect_family", None)
                family, info = detect(fns) if callable(detect) else (None, None)
                if family is None:
                    family = row.get("family")
                prompt = prose.render(
                    fns, main, D.rng(seed, "prose", row["id"]),
                    family=family, info=info)
            except NotImplementedError:
                return rows, {"available": False, "twins": 0, "groups": 0,
                              "status": "prose.render is a stub"}
            except Exception as exc:  # noqa: BLE001 - reported
                errors.append(f"{row['id']}: {type(exc).__name__}: {exc}")
                continue
            twin = dict(row)
            twin.update({
                "id": f"{row['id']}-nat",
                "prompt": prompt,
                "wording": "natural",
                "natural_source": "renderer",
                "natural_of": row["id"],
                "phrasing_tier": "natural",
            })
            out.append(twin)
            made += 1
    return out, {"available": True, "twins": made,
                 "groups": len(chosen), "errors": errors[:20]}


def histogram(rows, fn):
    return {str(k): v for k, v in sorted(Counter(fn(r) for r in rows).items(),
                                          key=lambda kv: str(kv[0]))}


def file_stats(rows):
    return {
        "rows": len(rows),
        "by_family": histogram(rows, lambda r: r.get("family")),
        "by_kind": histogram(rows, lambda r: r.get("kind")),
        "by_wording": histogram(rows, lambda r: r.get("wording")),
        "by_comparison": histogram(rows, lambda r: r.get("comparison", "none")),
        "by_arm": histogram(rows, lambda r: r.get("arm", "none")),
        "by_target_hex_length": histogram(rows, lambda r: len(r["target_hex"])),
        "by_trips": histogram(rows, lambda r: r.get("trips", "none")),
        "by_group": histogram(rows, lambda r: r.get("group", "none")),
        "by_phrasing_tier": histogram(rows, lambda r: r.get("phrasing_tier")),
        "by_branch_offset": histogram(
            rows, lambda r: tuple(r.get("branch_offsets", []))),
        "by_skip_offset": histogram(
            rows, lambda r: tuple(r.get("skip_offsets", []))),
        "by_back_offset": histogram(
            rows, lambda r: tuple(r.get("back_offsets", []))),
        "value_min": min((r["value"] for r in rows), default=None),
        "value_max": max((r["value"] for r in rows), default=None),
        "longest_target_hex": max((len(r["target_hex"]) for r in rows),
                                  default=0),
    }


def _qemu_item(item):
    key, code_hex, value = item
    run = elf.run(elf.build(bytes.fromhex(code_hex)))
    return key, value, run.exit_value, run.returncode, run.timed_out


def qemu_check(rows, workers, label="qemu"):
    """Run every distinct program under QEMU; return stats or raise."""
    distinct = {}
    for row in rows:
        distinct.setdefault(row["code_hex"], row["value"])
    items = [(code, code, value) for code, value in sorted(distinct.items())]
    bad, bad_rc = [], []
    t0 = time.perf_counter()
    prog = F2.Progress(len(items), label)
    with multiprocessing.Pool(workers) as pool:
        for done, (key, value, got, rc, timed_out) in enumerate(
                pool.imap(_qemu_item, items, chunksize=16), 1):
            if got != value or timed_out:
                bad.append({"code": key[:32], "value": value, "exit": got,
                            "timed_out": timed_out})
            elif rc != value % 256:
                bad_rc.append({"code": key[:32], "value": value,
                               "returncode": rc})
            prog.tick(done)
    stats = {"distinct_programs": len(items), "rows": len(rows),
             "passed": len(items) - len(bad), "failed": len(bad),
             "bad_returncode": len(bad_rc),
             "first_failures": (bad + bad_rc)[:10],
             "seconds": round(time.perf_counter() - t0, 3)}
    if bad or bad_rc:
        raise RuntimeError(f"QEMU verification failed: {stats['first_failures']}")
    return stats


def retention_rows():
    """func2's test_retention, unchanged except the new control-flow fields."""
    rows = []
    for source in read_jsonl(FUNC2_DIR / "test_retention.jsonl"):
        row = replay_row(source, "func2/test_retention.jsonl")
        row["family"] = "retention"
        row["kind"] = "retention"
        row["program_id"] = uid("retention", source["id"])
        rows.append(row)
    return rows


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def replay_skeleton_counts():
    counts = Counter()
    with FUNC2_TRAIN.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("task") == "func":
                counts[row.get("skeleton")] += 1
    return counts


def choose_replay_skeletons():
    """20 trained run-2 skeletons with at least 450 training rows each."""
    _, cat, by, _, _ = F2.build_universe()
    split = F2.compute_split(cat, by)
    counts = replay_skeleton_counts()
    names = sorted((n for n in split["trained"] if counts[n] >= 450),
                   key=lambda n: F2.h(SEED, "replay-skeleton", n))
    one = [n for n in names if by[n]["calls"] == 1][:16]
    two = [n for n in names if by[n]["calls"] == 2][:4]
    if len(one) != 16 or len(two) != 4:
        raise ValueError(f"replay skeletons short: {len(one)} one-call, "
                         f"{len(two)} two-call")
    return one + two, by, split


def reservoir_add(res, seen, key, item, cap, r):
    seen[key] = seen.get(key, 0) + 1
    if len(res[key]) < cap:
        res[key].append(item)
    else:
        j = r.randrange(seen[key])
        if j < cap:
            res[key][j] = item


def build_replay(r, progress=True, skeletons=None):
    """14,000 run-2 rows: 2,000 numbers, 3,000 expressions, 9,000 functions."""
    skeletons = skeletons or choose_replay_skeletons()[0]
    wanted = set(skeletons)
    res = defaultdict(list)
    seen = {}
    t0 = time.perf_counter()
    with FUNC2_TRAIN.open() as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            if row.get("task") == "func":
                key = row.get("skeleton")
                if key in wanted:
                    reservoir_add(res, seen, key, row, 450, r)
            elif row.get("shape") == "L":
                reservoir_add(res, seen, "L", row, 2_000, r)
            else:
                reservoir_add(res, seen, "expr", row, 3_000, r)
            if progress and n % 20_000 == 0:
                D.say(f"  [replay scan] {n:,} rows, {time.perf_counter()-t0:.1f}s")
    missing = [k for k in skeletons if len(res[k]) != 450]
    if missing or len(res["L"]) != 2_000 or len(res["expr"]) != 3_000:
        raise ValueError(f"replay source short: {missing}, L={len(res['L'])}, "
                         f"expr={len(res['expr'])}")
    sources = res["L"] + res["expr"]
    for name in skeletons:
        sources += res[name]
    out = []
    prog = F2.Progress(len(sources), "replay rows")
    for i, source in enumerate(sources, 1):
        out.append(replay_row(source, "func2/train_140k.jsonl"))
        prog.tick(i)
    order = D.rng(SEED, "replay-order")
    order.shuffle(out)
    return out, skeletons


def fill_main(template, call_values, r, test=False):
    """Fill literal slots; call arguments are the controlled values given."""
    calls = iter(call_values)

    def fill(e):
        if isinstance(e, int):
            return r.randint(1, 9)
        if isinstance(e, str):
            return e
        if F.is_call(e):
            vals = next(calls)
            return ("call", "f", tuple(vals))
        return (e[0], fill(e[1]), fill(e[2]))
    return fill(template)


def relative_value(cmp_, r_val, truth):
    """An argument value on the requested side of a literal threshold."""
    if cmp_ == "<":
        return r_val - 1 if truth else r_val + 1
    if cmp_ == ">":
        return r_val + 1 if truth else r_val - 1
    if cmp_ == "<=":
        return r_val - 1 if truth else r_val + 1
    if cmp_ == ">=":
        return r_val + 1 if truth else r_val - 1
    if cmp_ == "==":
        return r_val if truth else r_val + 1
    return r_val + 1 if truth else r_val


def call_values_for(cmp_, left, r_kind, r_val, arity, truth, equal, r, test):
    if arity == 1:
        x = r_val if equal else relative_value(cmp_, r_val, truth)
        return (x,)
    if r_kind == "literal":
        other = literal_value(r, test)
        lv = r_val if equal else relative_value(cmp_, r_val, truth)
        return (lv, other) if left == "x" else (other, lv)
    rv = literal_value(r, test)
    lv = rv if equal else relative_value(cmp_, rv, truth)
    return (lv, rv) if left == "x" else (rv, lv)


def one_call_spec(cmp_, n):
    """(truth, equal) for a one-call row; global arm/equality schedule."""
    if cmp_ == "==":
        equal = n % 20 == 0
        return [(equal, equal)]
    if cmp_ == "!=":
        equal = n % 20 == 0
        return [(not equal, equal)]
    a_is_then = cmp_ in ("<=", ">=")
    if n % 10 in (0, 1):
        return [(a_is_then, True)]
    # Three non-equal rows to the equality arm, five to the other: over ten
    # one-call rows each arm occurs five times.
    truth = a_is_then if n % 10 in (2, 3, 4) else not a_is_then
    return [(truth, False)]


def two_call_specs(cmp_, n):
    """Two (truth, equal) calls on opposite arms for a two-call row."""
    if cmp_ == "==":
        specs = [(True, True), (False, False)]
    elif cmp_ == "!=":
        specs = [(True, False), (False, True)]
    else:
        a_is_then = cmp_ in ("<=", ">=")
        if n % 5 < 2:
            specs = [(a_is_then, True), (not a_is_then, False)]
        else:
            specs = [(True, False), (False, False)]
    if n % 2:
        specs.reverse()
    return specs


def arms_distinct(then, other, params, calls):
    for vals in calls:
        env = dict(zip(params, vals))
        a, b = F.ev(then, env, {}), F.ev(other, env, {})
        if a is None or b is None or a == b:
            return False
    return True


def allowed_arm_pairs(arity):
    n = len(arm_forms(arity))
    return [(i, j) for i in range(n) for j in range(n)
            if i != j and (i, j) not in HELD_ARM_PAIRS]


def ifelse_rows(count, seed, split="train", test=False, held_phrasing=False,
               id_prefix=None):
    """One-conditional functions called from trained plain mains."""
    r = D.rng(seed, "ifelse", split)
    id_prefix = id_prefix or split
    rows = []
    pair_counters = {1: 0, 2: 0}
    per_cmp = count // len(CMPS)
    for cmp_ in CMPS:
        made = 0
        n1 = n2 = 0
        while made < per_cmp:
            main_two = made % 5 == 4
            specs = two_call_specs(cmp_, n2) if main_two else one_call_spec(cmp_, n1)
            if main_two:
                n2 += 1
            else:
                n1 += 1
            block = made // 5
            arity = 1 if block % 5 < 3 else 2
            r_kind = "literal" if arity == 1 or block % 2 == 0 else "param"
            left = "x" if arity == 1 or block % 3 else "y"
            r_val = literal_value(r, test, 11, 98)
            forms = arm_forms(arity)
            calls = [call_values_for(cmp_, left, r_kind, r_val, arity,
                                     truth, equal, r, test)
                     for truth, equal in specs]
            for attempt in range(500):
                pair_idx = pair_counters[arity]
                pair_counters[arity] += 1
                allowed = allowed_arm_pairs(arity)
                ti, ei = allowed[pair_idx % len(allowed)]
                then, other = forms[ti][1], forms[ei][1]
                params = ("x",) if arity == 1 else ("x", "y")
                if arms_distinct(then, other, params, calls):
                    break
            else:
                raise RuntimeError("could not find distinct arms")
            body = ("cond", cmp_, left,
                    r_val if r_kind == "literal" else ("y" if left == "x" else "x"),
                    then, other)
            fn = {"name": "f", "params": params, "body": body}
            templates = MAIN_TEMPLATES[(arity, 2 if main_two else 1)]
            def_frame, use_frame, words, frame_idx = choose_phrasing(
                r, held_phrasing)
            actual = [truth for truth, _ in specs]
            arm = "both" if main_two else ("then" if actual[0] else "else")
            for layout_attempt in range(len(templates)):
                template = templates[(made // 5 + layout_attempt) % len(templates)]
                main = fill_main(template, calls, r, test)
                prompt = if_prompt(fn, main, def_frame, use_frame, words,
                                   frame_idx, held_phrasing)
                try:
                    row = make_row(
                        f"{id_prefix}-{len(rows):06d}", "if_else", "if_else",
                        [fn], main, prompt,
                        skeleton=f"if:{cmp_}:{left}:{r_kind}:{forms[ti][0]}:{forms[ei][0]}",
                        def_frame=def_frame, use_frame=use_frame, words=words,
                        frame_idx=frame_idx,
                        phrasing_tier="held_out" if held_phrasing else "seen",
                        extra={"arm": arm,
                               "call_arms": ["then" if t else "else" for t in actual],
                               "equal_sides": any(e for _, e in specs),
                               "comparison": cmp_, "arity": arity,
                               "arm_forms": [forms[ti][0], forms[ei][0]]})
                    break
                except ValueError as exc:
                    if "cap" not in str(exc):
                        raise
            else:
                raise RuntimeError(f"no main template fits cap for {cmp_} {forms[ti][0]}")
            rows.append(row)
            made += 1
    return rows


# The five pilot members of the loops design's counted-sum family
# (loops.out.md section 2): v, v+1, v*v, 3*v, v+x.
LOOP_BODY_FORMS = (
    ("v", False),
    ("v+1", False),
    ("v*v", False),
    ("3*v", False),
    ("v+x", False),
)
LOOP_NONRESERVED = (2, 4, 5, 7, 8, 9, 10, 12)
LOOP_RESERVED = (3, 6, 11)


def loop_body_expr(name, c):
    if name == "v":
        return "v"
    if name == "v+1":
        return ("+", "v", 1)
    if name == "v*v":
        return ("*", "v", "v")
    if name == "3*v":
        return ("*", 3, "v")
    if name == "v+x":
        return ("+", "v", "x")
    raise ValueError(name)


def loop_tree(cmp_, body):
    start = 1 if cmp_ == "<=" else 0
    return ("loop", [("set", "u", 0), ("set", "v", start)],
            (cmp_, "v", "x"),
            [("set", "u", ("+", "u", body)), ("set", "v", ("+", "v", 1))],
            "u")


def loop_schedule(r, test, per_skeleton):
    if test:
        if per_skeleton != 60:
            raise ValueError("the pilot test_loop_values schedule has 60 rows")
        items = ([(0, "n=0")] * 5 + [(1, "n=1")] * 5
                 + [(n, f"reserved_{n}") for n in LOOP_RESERVED for _ in range(5)]
                 + [(n, "13-40") for n in range(13, 41)]
                 + [(r.randint(13, 40), "13-40") for _ in range(7)])
    else:
        n0 = int(round(0.20 * per_skeleton))
        n1 = int(round(0.20 * per_skeleton))
        rest = per_skeleton - n0 - n1
        base, extra = divmod(rest, len(LOOP_NONRESERVED))
        items = ([(0, "n=0")] * n0 + [(1, "n=1")] * n1
                 + [(n, "train") for n in LOOP_NONRESERVED
                    for _ in range(base + (1 if LOOP_NONRESERVED.index(n) < extra else 0))])
    r.shuffle(items)
    return items


def loop_rows(count, seed, split="train", test=False, held_phrasing=False,
              id_prefix=None):
    """Counted sums: <= from 1 to x and < from 0 below x, five bodies."""
    r = D.rng(seed, "loop", split)
    id_prefix = id_prefix or split
    rows = []
    per_skeleton = count // (len(CMPS[:2]) * len(LOOP_BODY_FORMS))
    for cmp_ in ("<=", "<"):
        for form_name, needs_literal in LOOP_BODY_FORMS:
            schedule = loop_schedule(r, test, per_skeleton)
            if len(schedule) != per_skeleton:
                raise ValueError(f"loop schedule {len(schedule)} != {per_skeleton}")
            for made, (n, group) in enumerate(schedule):
                c = literal_value(r, test) if needs_literal else None
                body = loop_body_expr(form_name, c)
                fn = {"name": "f", "params": ("x",),
                      "body": loop_tree(cmp_, body)}
                main = ("call", "f", (n,))
                held = held_phrasing or (test and made % 3 == 0)
                def_frame, use_frame, words, frame_idx = choose_phrasing(r, held)
                prompt = loop_prompt(fn, main, def_frame, use_frame, words,
                                     frame_idx, held)
                row = make_row(
                    f"{id_prefix}-{len(rows):06d}", "counted_sum", "loop",
                    [fn], main, prompt,
                    skeleton=f"sum:{cmp_}:{form_name}",
                    def_frame=def_frame, use_frame=use_frame, words=words,
                    frame_idx=frame_idx, trips=n, group=group,
                    phrasing_tier="held_out" if held else "seen",
                    extra={"comparison": cmp_, "body_form": form_name,
                           "body_literal": c})
                rows.append(row)
    return rows


def pair_call_values(cmp_, left, r_kind, r_val, arity, r, test):
    """(then call, else call) with exactly one argument literal changed."""
    if arity == 1:
        return ((relative_value(cmp_, r_val, True),),
                (relative_value(cmp_, r_val, False),))
    if r_kind == "literal":
        other = literal_value(r, test)
        then_lv = relative_value(cmp_, r_val, True)
        else_lv = relative_value(cmp_, r_val, False)
        if left == "x":
            return (then_lv, other), (else_lv, other)
        return (other, then_lv), (other, else_lv)
    rv = literal_value(r, test)
    then_lv = relative_value(cmp_, rv, True)
    else_lv = relative_value(cmp_, rv, False)
    if left == "x":
        return (then_lv, rv), (else_lv, rv)
    return (rv, then_lv), (rv, else_lv)


def branch_pair_rows(pairs, seed, split, id_prefix=None, arm_pairs=None,
                     held_every=0):
    """Pairs of one-call rows on opposite arms; one literal changes."""
    r = D.rng(seed, "branch-pairs", split)
    id_prefix = id_prefix or split
    rows = []
    allowed = allowed_arm_pairs(1)
    held_pairs = sorted(HELD_ARM_PAIRS)
    for p in range(pairs):
        cmp_ = CMPS[p % len(CMPS)]
        arity = 1 if p % 5 < 3 else 2
        r_kind = "literal" if arity == 1 or p % 2 == 0 else "param"
        left = "x" if arity == 1 or p % 3 else "y"
        r_val = literal_value(r, True, 11, 98)
        forms = arm_forms(arity)
        calls = pair_call_values(cmp_, left, r_kind, r_val, arity, r, True)
        for attempt in range(500):
            if arm_pairs is None:
                ti, ei = allowed[(p + attempt) % len(allowed)]
            else:
                ti, ei = arm_pairs[(p + attempt) % len(arm_pairs)]
            then, other = forms[ti][1], forms[ei][1]
            params = ("x",) if arity == 1 else ("x", "y")
            if arms_distinct(then, other, params, calls):
                break
        else:
            raise RuntimeError("no distinct arm pair")
        body = ("cond", cmp_, left,
                r_val if r_kind == "literal" else ("y" if left == "x" else "x"),
                then, other)
        fn = {"name": "f", "params": params, "body": body}
        held = bool(held_every and p % held_every == 0)
        def_frame, use_frame, words, frame_idx = choose_phrasing(r, held)
        pair_id = uid(split, "pair", p)
        for k, (truth, call_args) in enumerate(zip((True, False), calls)):
            main = ("call", "f", tuple(call_args))
            prompt = if_prompt(fn, main, def_frame, use_frame, words,
                               frame_idx, held)
            rows.append(make_row(
                f"{id_prefix}-{len(rows):06d}", "if_else", "if_else", [fn],
                main, prompt,
                skeleton=f"if:{cmp_}:{left}:{r_kind}:{forms[ti][0]}:{forms[ei][0]}",
                def_frame=def_frame, use_frame=use_frame, words=words,
                frame_idx=frame_idx, pair=pair_id,
                phrasing_tier="held_out" if held else "seen",
                extra={"comparison": cmp_, "arity": arity,
                       "arm": "then" if truth else "else",
                       "call_arms": ["then" if truth else "else"],
                       "equal_sides": (cmp_ == "==" and truth) or
                                      (cmp_ == "!=" and not truth),
                       "arm_forms": [forms[ti][0], forms[ei][0]],
                       "pair_index": p}))
    return rows


def boundary_rows(triples, seed, split, id_prefix=None, held_every=0):
    """Triples at R-1, R, R+1 around a literal or parameter threshold."""
    r = D.rng(seed, "boundary", split)
    id_prefix = id_prefix or split
    rows = []
    allowed = allowed_arm_pairs(1)
    for t in range(triples):
        cmp_ = CMPS[t % len(CMPS)]
        arity = 1 if t % 5 < 3 else 2
        r_kind = "literal" if arity == 1 or t % 2 == 0 else "param"
        left = "x" if arity == 1 or t % 3 else "y"
        r_val = literal_value(r, True, 11, 98)
        forms = arm_forms(arity)
        check_calls = []
        for off in (-1, 0, 1):
            lv = r_val + off
            if arity == 1:
                check_calls.append((lv,))
            elif r_kind == "literal":
                check_calls.append((lv, r_val) if left == "x" else (r_val, lv))
            else:
                check_calls.append((lv, r_val) if left == "x" else (r_val, lv))
        for attempt in range(500):
            ti, ei = allowed[(t + attempt) % len(allowed)]
            then, other = forms[ti][1], forms[ei][1]
            params = ("x",) if arity == 1 else ("x", "y")
            if arms_distinct(then, other, params, check_calls):
                break
        body = ("cond", cmp_, left,
                r_val if r_kind == "literal" else ("y" if left == "x" else "x"),
                then, other)
        fn = {"name": "f", "params": params, "body": body}
        held = bool(held_every and t % held_every == 0)
        def_frame, use_frame, words, frame_idx = choose_phrasing(r, held)
        triple_id = uid(split, "triple", t)
        other_arg = literal_value(r, True)
        for off in (-1, 0, 1):
            lv = r_val + off
            if arity == 1:
                args = (lv,)
            elif r_kind == "literal":
                args = (lv, other_arg) if left == "x" else (other_arg, lv)
            else:
                args = (lv, r_val) if left == "x" else (r_val, lv)
            main = ("call", "f", args)
            prompt = if_prompt(fn, main, def_frame, use_frame, words,
                               frame_idx, held)
            truth = {"<": lv < (r_val if r_kind == "literal" else r_val),
                     ">": lv > r_val, "<=": lv <= r_val,
                     ">=": lv >= r_val, "==": lv == r_val,
                     "!=": lv != r_val}[cmp_]
            rows.append(make_row(
                f"{id_prefix}-{len(rows):06d}", "if_else", "if_else", [fn],
                main, prompt,
                skeleton=f"if:{cmp_}:{left}:{r_kind}:{forms[ti][0]}:{forms[ei][0]}",
                def_frame=def_frame, use_frame=use_frame, words=words,
                frame_idx=frame_idx, triple=triple_id,
                phrasing_tier="held_out" if held else "seen",
                extra={"comparison": cmp_, "arity": arity,
                       "arm": "then" if truth else "else",
                       "call_arms": ["then" if truth else "else"],
                       "equal_sides": off == 0,
                       "boundary_offset": off,
                       "arm_forms": [forms[ti][0], forms[ei][0]],
                       "triple_index": t}))
    return rows

if __name__ == "__main__":
    sys.exit(main())
