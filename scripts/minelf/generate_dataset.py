#!/usr/bin/env python3
"""Generate the "digit by digit" minimal-ELF dataset (branch digits).

Each row pairs an English prompt with the hex of a complete minimal RISC-V ELF
(64-byte header + 56-byte program header + code) that calls exit(N). The code
builds N at run time, one instruction block per decimal digit:

    li t0, 10 ; li a0, 0 ; { mul a0, a0, t0 ; addi a0, a0, d } per digit ; li a7, 93 ; ecall

Contract: notes/Decisions for the digit by digit run.md

Pipeline, in order:
  1. check the encoder against the real assembler on a handful of values
  2. plan the splits (held-out values first, then the training pool)
  3. execute every distinct program under QEMU, keep rows whose exit value is N
  4. write the JSONL files, the manifest and a summary table

Standard library only. Same parameters and seed give byte-identical JSONL files
(manifest.json additionally records timings and the git commit, which vary).
"""
import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf  # noqa: E402

# --------------------------------------------------------------------------
# Phrasings. {n} is the number in decimal digits and appears exactly once.
# Index 0 is the historical prompt. 0-19: training and the three number tests.
# 20-24: ONLY test_unseen_phrasings.jsonl (same numbers as test_random_in_range.jsonl).
# --------------------------------------------------------------------------
PHRASINGS = [
    "Write a program that returns {n}",                        # 0
    "Write a program that exits with {n}",                     # 1
    "Write a program that exits with code {n}",                # 2
    "Write a program whose exit code is {n}",                  # 3
    "Write a program that exits with status {n}",              # 4
    "Create a program that returns {n}",                       # 5
    "Create a program whose exit status is {n}",               # 6
    "Make a program that exits with code {n}",                 # 7
    "Generate a program that returns {n}",                     # 8
    "Give me a program that exits with status {n}",            # 9
    "I need a program that returns {n}",                       # 10
    "Return {n} from a program",                               # 11
    "Exit with code {n}",                                      # 12
    "A program that returns {n}",                              # 13
    "Program returning {n} as its exit code",                  # 14
    "Write an executable that returns {n}",                    # 15
    "Build an executable whose exit code is {n}",              # 16
    "Write a program that terminates with exit status {n}",    # 17
    "Please write a program that returns the value {n}",       # 18
    "The program should exit with the value {n}",              # 19
    # ---- held out: never seen in training ----
    "Produce a program that finishes with exit code {n}",      # 20
    "Can you write a program that quits with status {n}?",     # 21
    "Write a binary whose return value is {n}",                # 22
    "I want an executable that ends by returning {n}",         # 23
    "Exit status {n} is what the program must report",         # 24
]
SEEN_PHRASINGS = tuple(range(0, 20))
HELD_OUT_PHRASINGS = tuple(range(20, 25))

TASK = "returns_digits"
ID_WIDTH = 6
REPO = Path(__file__).resolve().parents[2]
# Order in which the trainer reads the test files from the manifest.
TEST_SPLITS = ("test_random_in_range", "test_by_length", "test_longer", "test_unseen_phrasings")

DEFAULTS = dict(
    train_min=0, train_max=99_999_999,
    train_sizes="1000,10000,100000",
    test_size=2000,
    longer_min=100_000_000, longer_max=999_999_999,
    small_stratum_below=1000, holdout_fraction=0.2,
    seed=20261207,
)

# --------------------------------------------------------------------------
# Encoder: the instruction bytes of the spec's table, all 4 bytes, little-endian
# --------------------------------------------------------------------------
LI_T0_10 = bytes.fromhex("9302a000")        # li t0, 10
LI_A0_0 = bytes.fromhex("13050000")         # li a0, 0
MUL_A0_T0 = bytes.fromhex("33055502")       # mul a0, a0, t0
ADDI_A0 = {str(d): bytes.fromhex(f"1305{d}500") for d in range(10)}   # addi a0, a0, d
LI_A7_93 = bytes.fromhex("9308d005")        # li a7, 93
ENCODER_LIMIT = 2**31                       # from here up exit() no longer reads back


def encode(n: int) -> bytes:
    """Code bytes of the program that builds n digit by digit and calls exit(n)."""
    if type(n) is not int or not 0 <= n < ENCODER_LIMIT:
        raise ValueError(f"value {n!r} is outside the encoder range 0..{ENCODER_LIMIT - 1}")
    blocks = (MUL_A0_T0 + ADDI_A0[d] for d in str(n))
    return b"".join((LI_T0_10, LI_A0_0, *blocks, LI_A7_93, elf.ECALL))


def _execute(n):
    r = elf.run(elf.build(encode(n)))
    return n, r.exit_value, r.timed_out


# --------------------------------------------------------------------------
# Toolchain check: the assembler must produce the encoder's bytes
# --------------------------------------------------------------------------
AS = "riscv64-unknown-linux-gnu-as"
OBJDUMPS = ("riscv64-unknown-linux-gnu-objdump", "objdump")
AS_FLAGS = ("-march=rv64im",)               # no C extension: every instruction stays 4 bytes
TOOLCHAIN_VALUES = (0, 7, 10, 42, 4317, 1_000_000, 99_999_999, 123_456_789, 2**31 - 1)
DISASSEMBLED_WORD = re.compile(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", re.M)


def assembly(n: int) -> str:
    """The spec's program for n as assembler source."""
    blocks = (line for d in str(n) for line in ("mul a0, a0, t0", f"addi a0, a0, {d}"))
    return "\n".join(("li t0, 10", "li a0, 0", *blocks, "li a7, 93", "ecall")) + "\n"


def assembled(n: int, objdump: str) -> bytes:
    """Bytes the real assembler emits for assembly(n), read back through objdump."""
    with tempfile.TemporaryDirectory() as tmp:
        src, obj = os.path.join(tmp, "program.s"), os.path.join(tmp, "program.o")
        Path(src).write_text(assembly(n))
        subprocess.run([AS, *AS_FLAGS, src, "-o", obj], check=True, capture_output=True)
        listing = subprocess.run([objdump, "-d", obj], check=True, capture_output=True, text=True).stdout
    return b"".join(bytes.fromhex(word)[::-1] for word in DISASSEMBLED_WORD.findall(listing))


def tool_version(tool: str) -> str:
    out = subprocess.run([tool, "--version"], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else "unknown"


def check_toolchain() -> dict:
    """Assembler output == encode(n) for TOOLCHAIN_VALUES; skipped when the tools are missing."""
    objdump = next((t for t in OBJDUMPS if shutil.which(t)), None)
    missing = [name for name, found in ((AS, shutil.which(AS)), (" or ".join(OBJDUMPS), objdump)) if not found]
    if missing:
        say(f"  toolchain check SKIPPED: not on PATH: {', '.join(missing)}")
        return {"ran": False, "reason": f"not on PATH: {', '.join(missing)}"}
    try:
        got = {n: assembled(n, objdump) for n in progress(TOOLCHAIN_VALUES, len(TOOLCHAIN_VALUES), "toolchain")}
    except subprocess.CalledProcessError as e:
        reason = f"{Path(e.cmd[0]).name} failed: {(e.stderr or b'').strip()[:200]!r}"
        say(f"  toolchain check SKIPPED: {reason}")
        return {"ran": False, "reason": reason}
    bad = [{"value": n, "assembler": code.hex(), "encoder": encode(n).hex()}
           for n, code in got.items() if code != encode(n)]
    say(f"  {len(got)} values assembled, {len(bad)} mismatches")
    return {"ran": True, "assembler": tool_version(AS), "objdump": tool_version(objdump),
            "flags": list(AS_FLAGS), "values": list(TOOLCHAIN_VALUES),
            "compared": len(got), "mismatches": len(bad), "first_mismatches": bad[:10]}


# --------------------------------------------------------------------------
# Progress and small helpers
# --------------------------------------------------------------------------
def say(msg=""):
    print(msg, flush=True)


def progress(items, total, label, every=1.0):
    """Yield items, printing count, elapsed time and rate about once a second."""
    t0 = last = time.perf_counter()
    done = 0
    for done, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        if now - last >= every or done == total:
            last = now
            elapsed = now - t0
            say(f"  [{label}] {done:>7,}/{total:,} ({100 * done / max(total, 1):5.1f}%)  "
                f"elapsed {elapsed:6.1f}s  rate {done / max(elapsed, 1e-9):8,.0f}/s")
    if not done:
        say(f"  [{label}] nothing to do")


def digits_of(n: int) -> int:
    return len(str(n))


def rng(seed, *purpose):
    """Independent, reproducible random stream per purpose (string seeding is stable)."""
    return random.Random("/".join(map(str, (seed, *purpose))))


def shuffled(values, r):
    out = list(values)
    r.shuffle(out)
    return out


def draw(r, population: range, count: int, exclude=frozenset()) -> list:
    """`count` distinct values, uniform over `population` minus `exclude`, in random order.
    Small populations are listed and sampled; large ones are drawn with rejection."""
    if len(population) <= 4 * (count + len(exclude)):
        return r.sample([v for v in population if v not in exclude], count)
    seen = set(exclude)
    picks = (population[r.randrange(len(population))] for _ in itertools.count())
    return list(itertools.islice((v for v in picks if v not in seen and not seen.add(v)), count))


def strata_of(lo: int, hi: int) -> dict:
    """{digit count: range of values with that many digits} covering lo..hi."""
    return {d: range(max(lo, 0 if d == 1 else 10 ** (d - 1)), min(hi, 10 ** d - 1) + 1)
            for d in range(digits_of(lo), digits_of(hi) + 1)}


def allocate(total: int, capacity: dict) -> dict:
    """Equal quota per stratum; strata that run out give everything they have
    and the shortfall is spread over the larger ones (water-filling)."""
    if total > sum(capacity.values()):
        raise SystemExit(f"cannot allocate {total} values from capacities {capacity}")
    if not capacity:
        return {}
    share, extra = divmod(total, len(capacity))
    exhausted = {k: c for k, c in capacity.items() if c <= share}
    if not exhausted:
        return {k: share + (i < extra) for i, k in enumerate(sorted(capacity))}
    rest = {k: c for k, c in capacity.items() if k not in exhausted}
    return {**exhausted, **allocate(total - sum(exhausted.values()), rest)}


def train_name(size: int) -> str:
    return f"train_{size // 1000}k" if size % 1000 == 0 else f"train_{size}"


# --------------------------------------------------------------------------
# Split planning: values only, no programs yet
# --------------------------------------------------------------------------
def plan_splits(p) -> dict:
    """{split name: sorted list of values}. Held-out values are fixed first, in the
    order by_length, random_in_range, longer; training quotas are computed on what remains.
    test_unseen_phrasings reuses the values of test_random_in_range (a paired comparison),
    the only case of a value in two files other than the nested training files."""
    strata = strata_of(p.train_min, p.train_max)
    in_range = range(p.train_min, p.train_max + 1)

    # small strata may give at most holdout_fraction of their values to test_by_length
    capacity = {d: int(len(s) * p.holdout_fraction + 1e-9) if len(s) < p.small_stratum_below else len(s)
                for d, s in strata.items()}
    by_length = [v for d, q in sorted(allocate(p.test_size, capacity).items())
                 for v in draw(rng(p.seed, "by_length", d), strata[d], q)]
    random_in_range = draw(rng(p.seed, "random_in_range"), in_range, p.test_size, set(by_length))
    unseen_phrasings = random_in_range      # the same numbers, paired: only the phrasing differs
    in_range_held = {*by_length, *random_in_range}
    longer = draw(rng(p.seed, "longer"), range(p.longer_min, p.longer_max + 1), p.test_size, in_range_held)
    held = in_range_held | set(longer)

    # nested by construction: every training size takes a prefix of the same pool order
    remaining = {d: len(s) - sum(v in s for v in held) for d, s in strata.items()}
    quotas = {size: allocate(size, remaining) for size in p.train_sizes}
    pool = {d: draw(rng(p.seed, "train", d), s, max(q[d] for q in quotas.values()), held)
            for d, s in strata.items()}
    train = {train_name(size): [v for d, k in quota.items() for v in pool[d][:k]]
             for size, quota in quotas.items()}

    tests = {"test_random_in_range": random_in_range, "test_by_length": by_length,
             "test_longer": longer, "test_unseen_phrasings": unseen_phrasings}
    return {name: sorted(values) for name, values in {**train, **{t: tests[t] for t in TEST_SPLITS}}.items()}


def phrasing_for(seed, split: str, n: int) -> int:
    """A value keeps one phrasing in every file it appears in (keeps training files nested)."""
    choices = HELD_OUT_PHRASINGS if split == "test_unseen_phrasings" else SEEN_PHRASINGS
    return rng(seed, "phrasing", n).choice(choices)


def make_row(seed, split: str, index: int, n: int) -> dict:
    code = encode(n)
    phrasing = phrasing_for(seed, split, n)
    return {"id": f"{split}-{index:0{ID_WIDTH}d}", "task": TASK,
            "prompt": PHRASINGS[phrasing].format(n=n), "value": n,
            "target_hex": elf.to_hex(elf.build(code)), "code_hex": code.hex(),
            "digits": digits_of(n), "phrasing": phrasing}


def rows_of(seed, split: str, values, keep) -> list:
    """Rows of one file in a seeded shuffled order; values that failed execution are dropped."""
    kept = shuffled((v for v in values if v in keep), rng(seed, "order", split))
    return [make_row(seed, split, i, n) for i, n in enumerate(kept)]


def execute_all(pool, values) -> dict:
    """Run every distinct program under QEMU. {value: (exit_value, timed_out)}."""
    results = pool.imap(_execute, values, chunksize=32)
    return {n: (v, t) for n, v, t in progress(results, len(values), "qemu")}


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def count_by(keys) -> dict:
    return {str(k): c for k, c in sorted(Counter(keys).items())}


def file_stats(rows) -> dict:
    return {"rows": len(rows),
            "by_digits": count_by(r["digits"] for r in rows),
            "by_target_hex_length": count_by(len(r["target_hex"]) for r in rows),
            "by_phrasing": count_by(r["phrasing"] for r in rows),
            "value_min": min((r["value"] for r in rows), default=None),
            "value_max": max((r["value"] for r in rows), default=None)}


def write_jsonl(path: Path, rows) -> str:
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def git(*args) -> str:
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def summary_table(stats: dict) -> str:
    digit_keys = sorted({k for s in stats.values() for k in s["by_digits"]}, key=int)
    head = ["file", "rows"] + [f"{k}d" for k in digit_keys]
    body = [[name, s["rows"]] + [s["by_digits"].get(k, 0) for k in digit_keys] for name, s in stats.items()]
    table = [head] + [[c if isinstance(c, str) else f"{c:,}" for c in row] for row in body]
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    fmt = lambda row: "  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                                for i, (c, w) in enumerate(zip(row, widths)))
    return "\n".join([fmt(table[0]), "  ".join("-" * w for w in widths)] + [fmt(r) for r in table[1:]])


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def int_list(text: str) -> tuple:
    return tuple(int(t) for t in text.split(",") if t.strip())


def parse_args(argv=None):
    d = DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "dataset" / "processed" / "digits")
    ap.add_argument("--train-min", type=int, default=d["train_min"])
    ap.add_argument("--train-max", type=int, default=d["train_max"])
    ap.add_argument("--train-sizes", type=int_list, default=int_list(d["train_sizes"]),
                    help="comma-separated, nested (default %(default)s)")
    ap.add_argument("--test-size", type=int, default=d["test_size"], help="rows per test file")
    ap.add_argument("--longer-min", type=int, default=d["longer_min"])
    ap.add_argument("--longer-max", type=int, default=d["longer_max"])
    ap.add_argument("--small-stratum-below", type=int, default=d["small_stratum_below"],
                    help="strata with fewer values give at most --holdout-fraction of them to test_by_length")
    ap.add_argument("--holdout-fraction", type=float, default=d["holdout_fraction"])
    ap.add_argument("--seed", type=int, default=d["seed"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p = ap.parse_args(argv)
    p.train_sizes = tuple(sorted(p.train_sizes))
    if not 0 <= p.train_min <= p.train_max < p.longer_min <= p.longer_max < ENCODER_LIMIT:
        ap.error(f"need 0 <= train-min <= train-max < longer-min <= longer-max < {ENCODER_LIMIT}")
    return p


def main(argv=None) -> int:
    p = parse_args(argv)
    t_start = time.perf_counter()
    timings = {}

    def timed(name, fn):
        t = time.perf_counter()
        result = fn()
        timings[name] = round(time.perf_counter() - t, 3)
        say(f"  done in {timings[name]:.1f}s")
        return result

    say(f"digit-by-digit minimal-ELF dataset -> {p.out}")
    say(f"seed {p.seed}, training range {p.train_min}..{p.train_max}, sizes {list(p.train_sizes)}, "
        f"test size {p.test_size}, longer range {p.longer_min}..{p.longer_max}, workers {p.workers}")
    if not elf.qemu_available():
        say(f"ERROR: {elf.QEMU} not on PATH; rows cannot be verified")
        return 1
    bad_templates = [i for i, t in enumerate(PHRASINGS)
                     if t.count("{n}") != 1 or any(ch.isdigit() for ch in t)]
    if bad_templates or len(set(PHRASINGS)) != len(PHRASINGS) or PHRASINGS[0] != "Write a program that returns {n}":
        say(f"ERROR: phrasing table is invalid (indices {bad_templates})")
        return 1

    say(f"\n[1/4] toolchain check: assembler vs encoder on {len(TOOLCHAIN_VALUES)} values")
    toolchain = timed("check_toolchain_s", check_toolchain)
    if toolchain.get("mismatches"):
        say(f"\nERROR: the assembler disagrees with the encoder on {toolchain['mismatches']} "
            f"of {toolchain['compared']} values; first ones:")
        for m in toolchain["first_mismatches"]:
            say(f"  {m}")
        say("nothing written")
        return 1

    say("\n[2/4] planning splits")
    splits = timed("plan_s", lambda: plan_splits(p))
    distinct = sorted({v for values in splits.values() for v in values})
    say(f"  {sum(map(len, splits.values())):,} planned rows, {len(distinct):,} distinct values")

    say(f"\n[3/4] executing {len(distinct):,} distinct programs under QEMU")
    with multiprocessing.Pool(p.workers) as pool:
        executed = timed("execute_s", lambda: execute_all(pool, distinct))

    keep = {n for n, (value, _) in executed.items() if value == n}
    failed = {n: executed[n] for n in distinct if n not in keep}
    rows_failed = {name: sum(v in failed for v in values) for name, values in splits.items()}

    say("\n[4/4] writing files")
    p.out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    stats, hashes = {}, {}
    for name, values in progress(splits.items(), len(splits), "write"):
        rows = rows_of(p.seed, name, values, keep)
        hashes[f"{name}.jsonl"] = write_jsonl(p.out / f"{name}.jsonl", rows)
        stats[f"{name}.jsonl"] = file_stats(rows)
    timings["write_s"] = round(time.perf_counter() - t, 3)
    timings["total_s"] = round(time.perf_counter() - t_start, 3)

    target_lengths = sorted({int(k) for s in stats.values() for k in s["by_target_hex_length"]})
    manifest = {
        "task": TASK,
        "parameters": {k: (list(v) if isinstance(v, tuple) else str(v) if isinstance(v, Path) else v)
                       for k, v in sorted(vars(p).items())},
        "seed": p.seed,
        "phrasings": PHRASINGS,
        "seen_phrasings": list(SEEN_PHRASINGS),
        "held_out_phrasings": list(HELD_OUT_PHRASINGS),
        "train_splits": [name for name in splits if name not in TEST_SPLITS],
        "test_splits": list(TEST_SPLITS),
        "files": stats,
        "digit_histograms": {name: s["by_digits"] for name, s in stats.items()},
        "phrasing_sets": {name: sorted(map(int, s["by_phrasing"])) for name, s in stats.items()},
        "paired_test_splits": [["test_random_in_range", "test_unseen_phrasings"]],
        "sha256": hashes,
        "rows_planned": {f"{k}.jsonl": len(v) for k, v in splits.items()},
        "rows_failed_execution": {f"{k}.jsonl": c for k, c in rows_failed.items()},
        "checks": {
            "execution": {"distinct_programs_executed": len(distinct), "passed": len(keep),
                          "failed": len(failed),
                          "timed_out": sum(t for _, t in failed.values()),
                          "first_failures": [{"value": n, "exit_value": v, "timed_out": t}
                                             for n, (v, t) in list(failed.items())[:20]]},
            "toolchain": toolchain,
        },
        "target_hex_lengths": {"min": target_lengths[0], "max": target_lengths[-1], "distinct": target_lengths},
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain")),
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "elf_module_sha256": hashlib.sha256(Path(elf.__file__).read_bytes()).hexdigest()},
        "timings": timings,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (p.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    say("\nSummary (columns: rows, rows per decimal digit count)")
    say(summary_table(stats))
    say(f"\ntoolchain check : " + (f"{toolchain['compared']} values, {toolchain['mismatches']} mismatches "
                                    f"({toolchain['assembler']})" if toolchain["ran"]
                                    else f"SKIPPED ({toolchain['reason']})"))
    say(f"execution       : {len(distinct):,} distinct programs run, {len(keep):,} passed, "
        f"{len(failed)} failed; rows dropped per file: "
        + (", ".join(f"{k}={c}" for k, c in rows_failed.items() if c) or "none"))
    say(f"target lengths  : {target_lengths[0]}..{target_lengths[-1]} hex digits {target_lengths}")
    say("timings: " + ", ".join(f"{k[:-2]} {v:.1f}s" for k, v in timings.items()))
    say(f"wall-clock {timings['total_s']:.1f}s, manifest {p.out / 'manifest.json'}")
    if failed:
        say(f"WARNING: {len(failed)} programs failed execution and were dropped: "
            f"{[(n, v) for n, (v, _) in list(failed.items())[:20]]}")
    if not toolchain["ran"]:
        say("WARNING: the toolchain check was skipped; the files were still written and executed")
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
