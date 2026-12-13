#!/usr/bin/env python3
"""Independent check of the "digit by digit" dataset written by generate_dataset.py.

Reads only the written files and asserts the rules of
notes/Decisions for the digit by digit run.md without importing the generator
(the program decoder and the quota arithmetic below are written separately),
then re-executes a random sample of rows per file under QEMU.
Exits non-zero on any failure. Standard library only.
"""
import argparse
import hashlib
import json
import math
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

REPO = Path(__file__).resolve().parents[2]
KEYS = ["id", "task", "prompt", "value", "target_hex", "code_hex", "digits", "phrasing"]
TYPES = {"id": str, "task": str, "prompt": str, "value": int, "target_hex": str,
         "code_hex": str, "digits": int, "phrasing": int}
TASK = "returns_digits"
HEX = re.compile(r"(?:[0-9a-f]{2})+")
NUMBER = re.compile(r"\d+")
BASE_PROMPT = "Write a program that returns {n}"
SEEN, HELD_OUT = range(0, 20), range(20, 25)
TESTS = ["test_random_in_range", "test_by_length", "test_longer", "test_unseen_phrasings"]
UNIFORM_TESTS = ("test_random_in_range", "test_unseen_phrasings")
PAIRED = ("test_random_in_range", "test_unseen_phrasings")     # same numbers, different phrasings
VALIDATION_TAIL, MIN_TAIL_DIGIT_COUNTS = 500, 4
MAX_SHOWN = 5
MIN_EXECUTED = 2000

# The spec's numbers. The manifest's parameters must equal them.
SPEC = {"train_min": 0, "train_max": 99_999_999,
        "longer_min": 100_000_000, "longer_max": 999_999_999,
        "train_sizes": [1000, 10000, 100000], "test_size": 2000,
        "small_stratum_below": 1000, "holdout_fraction": 0.2, "seed": 20261207}
VALUE_LIMIT = 2**31

# The spec's program, as hex text: li t0,10 ; li a0,0 ; (mul a0,a0,t0 ; addi a0,a0,d)+ ; li a7,93 ; ecall
PROGRAM = re.compile(r"9302a000" r"13050000" r"((?:33055502" r"1305[0-9]500)+)" r"9308d005" r"73000000")
BLOCK_HEX, FIXED_CODE_HEX, FIXED_TARGET_HEX = 16, 32, 272
DIGIT_AT = 12                   # position of d inside one "330555021305d500" block


def decoded_digits(code_hex: str):
    """Decimal digits the program adds, in order, or None when it is not the spec's program."""
    m = PROGRAM.fullmatch(code_hex)
    return m and m.group(1)[DIGIT_AT::BLOCK_HEX]


def say(msg=""):
    print(msg, flush=True)


def progress(items, total, label, every=1.0):
    t0 = last = time.perf_counter()
    for done, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        if now - last >= every or done == total:
            last = now
            say(f"  [{label}] {done:>7,}/{total:,}  elapsed {now - t0:6.1f}s  "
                f"rate {done / max(now - t0, 1e-9):8,.0f}/s")


def template_of(row) -> str:
    """Prompt with the value's digits replaced by {n} (first occurrence)."""
    return row["prompt"].replace(str(row["value"]), "{n}", 1)


def digit_count(n: int) -> int:
    return len(str(n))


def stratum_sizes(lo: int, hi: int) -> dict:
    """{digit count: how many values in lo..hi have that many digits}."""
    bounds = {d: (max(lo, 0 if d == 1 else 10 ** (d - 1)), min(hi, 10 ** d - 1))
              for d in range(digit_count(lo), digit_count(hi) + 1)}
    return {d: b - a + 1 for d, (a, b) in bounds.items()}


def equal_shares(total: int, capacity: dict) -> dict:
    """Equal quota per stratum by water level: every stratum gets min(capacity, level) for
    the highest level that fits; what is left goes one each to the strata still above
    the level, smallest digit count first."""
    filled = lambda level: sum(min(c, level) for c in capacity.values())
    level = max((l for l in {0, *capacity.values(), total // max(len(capacity), 1),
                             *(( total - sum(c for c in capacity.values() if c <= cut)) //
                               max(sum(c > cut for c in capacity.values()), 1)
                               for cut in capacity.values())}
                 if filled(l) <= total), default=0)
    above = sorted(d for d, c in capacity.items() if c > level)
    bonus = set(above[:total - filled(level)])
    return {d: min(c, level) + (d in bonus) for d, c in capacity.items()}


def histogram(values) -> dict:
    return dict(sorted(Counter(map(digit_count, values)).items()))


# Per-row invariants: (description, predicate(row, split, index)). All must hold.
ROW_RULES = [
    ("keys are exactly the schema, in order", lambda r, s, i: list(r) == KEYS),
    ("field types", lambda r, s, i: all(type(r[k]) is t for k, t in TYPES.items())),
    ("id is <split>-<zero-padded index>",
     lambda r, s, i: re.fullmatch(re.escape(s) + r"-\d{6,}", r["id"]) and int(r["id"].rsplit("-", 1)[1]) == i),
    (f"task is '{TASK}'", lambda r, s, i: r["task"] == TASK),
    (f"0 <= value < 2**31", lambda r, s, i: 0 <= r["value"] < VALUE_LIMIT),
    ("digits == decimal digit count of value", lambda r, s, i: r["digits"] == digit_count(r["value"])),
    ("target_hex is even-length lowercase hex", lambda r, s, i: HEX.fullmatch(r["target_hex"])),
    ("code_hex is even-length lowercase hex", lambda r, s, i: HEX.fullmatch(r["code_hex"])),
    ("hex uses only the token alphabet",
     lambda r, s, i: set(r["target_hex"] + r["code_hex"]) <= set(elf.HEX_ALPHABET)),
    ("target_hex == hex of elf.build(code)",
     lambda r, s, i: r["target_hex"] == elf.to_hex(elf.build(bytes.fromhex(r["code_hex"])))),
    ("elf.code_of(target) == code",
     lambda r, s, i: elf.code_of(bytes.fromhex(r["target_hex"])) == bytes.fromhex(r["code_hex"])),
    ("size fields equal the real file length",
     lambda r, s, i: elf.size_fields(bytes.fromhex(r["target_hex"])) == (len(r["target_hex"]) // 2,) * 2),
    ("code is the spec's instruction sequence", lambda r, s, i: decoded_digits(r["code_hex"])),
    ("decoded digits spell str(value)", lambda r, s, i: decoded_digits(r["code_hex"]) == str(r["value"])),
    ("code length is 32 + 16k hex digits (k = digits)",
     lambda r, s, i: len(r["code_hex"]) == FIXED_CODE_HEX + BLOCK_HEX * r["digits"]),
    ("target length is 272 + 16k hex digits (k = digits)",
     lambda r, s, i: len(r["target_hex"]) == FIXED_TARGET_HEX + BLOCK_HEX * r["digits"]),
    ("prompt contains the number exactly once, without leading zeros, and no other number",
     lambda r, s, i: NUMBER.findall(r["prompt"]) == [str(r["value"])]),
    ("phrasing index allowed for this file",
     lambda r, s, i: r["phrasing"] in (HELD_OUT if s == "test_unseen_phrasings" else SEEN)),
    ("phrasing 0 is exactly the base prompt",
     lambda r, s, i: r["phrasing"] != 0 or r["prompt"] == BASE_PROMPT.format(n=r["value"])),
]


def holds(rule, row, split, index) -> bool:
    try:
        return bool(rule(row, split, index))
    except Exception:
        return False


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _execute(item):
    key, value, target_hex = item
    r = elf.run(bytes.fromhex(target_hex))
    return key, value, r.exit_value, r.returncode


class Report:
    def __init__(self):
        self.failures = 0
        self.passed = 0

    def check(self, name: str, bad, total=None):
        """bad: list of offending items (empty means the check passed)."""
        bad = list(bad)
        scope = f" ({total:,} checked)" if total is not None else ""
        if bad:
            self.failures += 1
            say(f"  FAIL  {name}{scope}: {len(bad):,} offending, e.g. {bad[:MAX_SHOWN]}")
        else:
            self.passed += 1
            say(f"  ok    {name}{scope}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=REPO / "dataset" / "processed" / "digits")
    ap.add_argument("--sample", type=int, default=500, help="rows per file re-executed under QEMU")
    ap.add_argument("--seed", type=int, default=20261207, help="seed of the execution sample")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p = ap.parse_args(argv)
    t_start = time.perf_counter()
    rep = Report()

    say(f"checking {p.dir}")
    manifest = json.loads((p.dir / "manifest.json").read_text())
    params = manifest["parameters"]
    rep.check("manifest parameters equal the spec's numbers",
              [(k, params.get(k), v) for k, v in SPEC.items() if params.get(k) != v])
    rep.check(f"manifest task is '{TASK}'", [] if manifest.get("task") == TASK else [manifest.get("task")])
    rep.check(f"manifest test_splits is {TESTS}",
              [] if manifest.get("test_splits") == TESTS else [manifest.get("test_splits")])
    names = [Path(f).stem for f in manifest["files"]]
    trains = sorted((n for n in names if n.startswith("train_")),
                    key=lambda n: manifest["files"][f"{n}.jsonl"]["rows"])
    rep.check("manifest lists the four test files", [t for t in TESTS if t not in names])
    rep.check("manifest lists nothing but train_* and the four test files",
              [n for n in names if n not in TESTS and n not in trains])
    rep.check("manifest lists at least one training file", [] if trains else ["none"])
    rep.check("every listed file exists", [n for n in names if not (p.dir / f"{n}.jsonl").exists()])
    rep.check("no unlisted .jsonl file in the directory",
              sorted(f.stem for f in p.dir.glob("*.jsonl") if f.stem not in names))
    rep.check("sha256 of every file equals the manifest",
              [n for n in names if hashlib.sha256((p.dir / f"{n}.jsonl").read_bytes()).hexdigest()
               != manifest.get("sha256", {}).get(f"{n}.jsonl")])

    say("\nloading")
    data = {n: load(p.dir / f"{n}.jsonl") for n in progress(names, len(names), "load")}
    values = {n: [r["value"] for r in rows] for n, rows in data.items()}
    sets = {n: set(v) for n, v in values.items()}

    say("\nper-row invariants")
    for name, rows in data.items():
        say(f" {name}.jsonl ({len(rows):,} rows)")
        for description, rule in ROW_RULES:
            rep.check(description, (r.get("id", i) for i, r in enumerate(rows)
                                    if not holds(rule, r, name, i)), len(rows))
        rep.check("values are unique within the file",
                  sorted(v for v, c in Counter(values[name]).items() if c > 1), len(rows))
        rep.check("row count matches the manifest",
                  [] if manifest["files"][f"{name}.jsonl"]["rows"] == len(rows) else
                  [(manifest["files"][f"{name}.jsonl"]["rows"], len(rows))])
        rep.check("digit histogram matches the manifest",
                  [] if manifest.get("digit_histograms", {}).get(f"{name}.jsonl")
                  == {str(d): c for d, c in histogram(values[name]).items()} else ["differs"])
        rep.check("phrasing index set matches the manifest",
                  [] if manifest.get("phrasing_sets", {}).get(f"{name}.jsonl")
                  == sorted({r["phrasing"] for r in rows}) else ["differs"])

    say("\ncross-file invariants")
    expected = {**{f"train_{s // 1000}k" if s % 1000 == 0 else f"train_{s}": s for s in params["train_sizes"]},
                **{t: params["test_size"] for t in TESTS}}
    rep.check("row counts equal the requested sizes",
              [(n, len(data.get(n, [])), s) for n, s in expected.items() if len(data.get(n, [])) != s])
    for small, big in zip(trains, trains[1:]):
        rep.check(f"{small} values are a subset of {big}", sorted(sets[small] - sets[big]))
        by_value = {r["value"]: r for r in data[big]}
        rep.check(f"{small} rows equal the {big} rows for the same value (apart from id)",
                  [r["id"] for r in data[small]
                   if {**r, "id": 0} != {**by_value.get(r["value"], {}), "id": 0}])
    for test in TESTS:
        for train in trains:
            rep.check(f"{test} shares no value with {train}", sorted(sets[test] & sets[train]))
    for a, b in ((a, b) for i, a in enumerate(TESTS) for b in TESTS[i + 1:] if {a, b} != set(PAIRED)):
        rep.check(f"{a} shares no value with {b}", sorted(sets[a] & sets[b]))
    rep.check(f"{PAIRED[0]} and {PAIRED[1]} hold exactly the same values",
              sorted(sets[PAIRED[0]] ^ sets[PAIRED[1]]), len(sets[PAIRED[0]] | sets[PAIRED[1]]))
    by_value = {r["value"]: r for r in data[PAIRED[0]]}
    rep.check(f"{PAIRED[1]} rows differ from their {PAIRED[0]} twin only in id, prompt and phrasing",
              [r["id"] for r in data[PAIRED[1]]
               if {**r, "id": 0, "prompt": 0, "phrasing": 0}
               != {**by_value.get(r["value"], {}), "id": 0, "prompt": 0, "phrasing": 0}], len(data[PAIRED[1]]))

    lo, hi = params["train_min"], params["train_max"]
    for name in (*trains, "test_random_in_range", "test_by_length", "test_unseen_phrasings"):
        rep.check(f"{name} values lie in the training range {lo:,}..{hi:,}",
                  sorted(v for v in sets[name] if not lo <= v <= hi))
    llo, lhi = params["longer_min"], params["longer_max"]
    rep.check(f"test_longer values lie in {llo:,}..{lhi:,}",
              sorted(v for v in sets["test_longer"] if not llo <= v <= lhi))
    rep.check("test_longer values all have 9 digits", sorted(v for v in sets["test_longer"] if digit_count(v) != 9))

    say("\ndigit-count quotas")
    sizes = stratum_sizes(lo, hi)
    percent = round(params["holdout_fraction"] * 100)
    capacity = {d: n * percent // 100 if n < params["small_stratum_below"] else n for d, n in sizes.items()}
    want = equal_shares(params["test_size"], capacity)
    got = histogram(values["test_by_length"])
    rep.check(f"test_by_length has equal shares per digit count, small strata capped at {percent}%: "
              f"{ {d: q for d, q in want.items() if q} }",
              [(d, got.get(d, 0), q) for d, q in want.items() if got.get(d, 0) != q]
              + [d for d in got if d not in want])
    held_out = Counter(map(digit_count, set().union(*(sets[t] for t in TESTS))))
    remaining = {d: n - held_out.get(d, 0) for d, n in sizes.items()}
    for train in trains:
        want, got = equal_shares(len(data[train]), remaining), histogram(values[train])
        rep.check(f"{train} has equal shares per digit count over what the tests leave: "
                  f"{ {d: q for d, q in want.items() if q} }",
                  [(d, got.get(d, 0), q) for d, q in want.items() if got.get(d, 0) != q]
                  + [d for d in got if d not in want])
    tail = histogram(values[trains[-1]][-VALIDATION_TAIL:])
    rep.check(f"last {VALIDATION_TAIL} rows of {trains[-1]} (validation) hold at least "
              f"{MIN_TAIL_DIGIT_COUNTS} different digit counts: {tail}",
              [] if len(tail) >= MIN_TAIL_DIGIT_COUNTS else [tail])
    # drawn uniformly, not stratified: each digit count within 5 standard deviations of its share
    for name in UNIFORM_TESTS:
        got, n = histogram(values[name]), len(values[name])
        share = {d: n * size / (hi - lo + 1) for d, size in sizes.items()}
        rep.check(f"{name} digit counts are consistent with a uniform draw from the range",
                  [(d, got.get(d, 0), round(e, 1)) for d, e in share.items()
                   if abs(got.get(d, 0) - e) > 5 * math.sqrt(e) + 1])
    for name, rows in data.items():
        say(f"  info  {name}: digit counts {histogram(values[name])}, "
            f"target lengths {sorted({len(r['target_hex']) for r in rows})}")

    say("\nphrasings")
    templates = defaultdict(set)
    for name, rows in data.items():
        for r in rows:
            templates[r["phrasing"]].add(template_of(r))
    rep.check("each phrasing index maps to one template",
              [(i, sorted(t)) for i, t in sorted(templates.items()) if len(t) != 1])
    rep.check("all 25 phrasing indices occur", sorted(set(range(25)) - set(templates)))
    rep.check("templates are distinct across indices",
              [] if len({t for ts in templates.values() for t in ts}) == len(templates) else ["duplicate"])
    rep.check("templates equal the manifest's phrasing list",
              [(i, sorted(t)) for i, t in sorted(templates.items())
               if not 0 <= i < len(manifest["phrasings"]) or t != {manifest["phrasings"][i]}])
    rep.check("manifest names 0-19 as seen and 20-24 as held-out phrasings",
              [] if (manifest.get("seen_phrasings"), manifest.get("held_out_phrasings"))
              == (list(SEEN), list(HELD_OUT)) else ["differs"])
    rep.check("phrasing 0 template is the base prompt",
              [] if templates.get(0) == {BASE_PROMPT} else [sorted(templates.get(0, []))])
    held_templates = {t for i in HELD_OUT for t in templates.get(i, ())}
    rep.check("held-out templates never appear outside test_unseen_phrasings",
              [r["id"] for n, rows in data.items() if n != "test_unseen_phrasings"
               for r in rows if template_of(r) in held_templates])
    for name in (n for n in data if n != "test_unseen_phrasings"):
        rep.check(f"{name} uses only phrasings 0-19",
                  sorted({r["phrasing"] for r in data[name]} - set(SEEN)))
    rep.check("test_unseen_phrasings uses only phrasings 20-24, all of them",
              sorted({r["phrasing"] for r in data["test_unseen_phrasings"]} ^ set(HELD_OUT)))

    say(f"\nre-executing up to {p.sample:,} random rows per file under QEMU")
    if not elf.qemu_available():
        rep.check(f"{elf.QEMU} is on PATH", ["missing"])
    else:
        sample = [(f"{name}:{r['id']}", r["value"], r["target_hex"])
                  for name, rows in data.items()
                  for r in random.Random(f"{p.seed}/{name}").sample(rows, min(p.sample, len(rows)))]
        with multiprocessing.Pool(p.workers) as pool:
            results = list(progress(pool.imap(_execute, sample, chunksize=16), len(sample), "qemu"))
        rep.check(f"at least {MIN_EXECUTED:,} programs re-executed across all files",
                  [] if len(results) >= MIN_EXECUTED else [len(results)], len(results))
        for name in data:
            mine = [r for r in results if r[0].startswith(name + ":")]
            rep.check(f"{name}: exit value equals the row's value",
                      [(k, v, got) for k, v, got, _ in mine if got != v], len(mine))
            rep.check(f"{name}: process exit code equals value mod 256",
                      [(k, v, rc) for k, v, _, rc in mine if rc != v % 256], len(mine))

    say(f"\n{rep.passed} checks passed, {rep.failures} failed, {time.perf_counter() - t_start:.1f}s")
    say("RESULT: " + ("FAIL" if rep.failures else "OK"))
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
