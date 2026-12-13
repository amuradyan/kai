"""The README's outcome table: every answer falls into exactly one category.

    correct          runs, right exit value, and the reference structure
    wrong_structure  right exit value, but a different structure (flow layout, or block layout)
    wrong_value      runs and stops with a different exit value
    no_run           malformed, crashes, or never stops

plus byte_exact (identical to the reference file), a subset of correct.

    python scripts/minelf/outcomes.py --data dataset/processed/ctrl_pilot --preds runs/<run> \
        [--tests test_loop_values,test_branch_pairs,...]
Prints one JSON object: per test file, all rows, and per wording.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import score

CATEGORIES = ("correct", "wrong_structure", "wrong_value", "no_run")


def structure_ok(v: dict) -> bool:
    if v.get("control_flow"):
        return bool(v.get("flow_ok"))
    return bool(v.get("layout_exact", True))   # numbers and expressions: fixed by the value


def category(v: dict) -> str:
    if not v.get("runs"):
        return "no_run"
    if not v["value_correct"]:
        return "wrong_value"
    return "correct" if structure_ok(v) else "wrong_structure"


def rates(verdicts: list) -> dict:
    n = len(verdicts)
    counts = {c: sum(category(v) == c for v in verdicts) for c in CATEGORIES}
    return {"n": n, **{c: round(100 * k / n, 2) for c, k in counts.items()},
            "error_rate": round(100 * (n - counts["correct"]) / n, 2),
            "byte_exact": round(100 * sum(bool(v["exact"]) for v in verdicts) / n, 2)}


def _score(pair):
    return score.score_one(*pair)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset directory with the test files")
    ap.add_argument("--preds", type=Path, required=True, help="run directory with preds_<test>.jsonl")
    ap.add_argument("--tests", default=None, help="comma-separated test names (default: the manifest's test_splits)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)
    tests = args.tests.split(",") if args.tests else json.loads((args.data / "manifest.json").read_text())["test_splits"]
    t0, rows = time.perf_counter(), []
    for i, test in enumerate(tests, 1):
        refs = [json.loads(line) for line in open(args.data / f"{test}.jsonl")]
        preds = {p["id"]: p for p in map(json.loads, open(args.preds / f"preds_{test}.jsonl"))}
        with ProcessPoolExecutor(args.workers) as ex:
            verdicts = list(ex.map(_score, [(r, preds.get(r["id"])) for r in refs], chunksize=32))
        rows += [(test, r.get("wording", "formal"), v) for r, v in zip(refs, verdicts)]
        print(f"[outcomes] {i}/{len(tests)} {test}: {len(refs)} rows | elapsed {time.perf_counter() - t0:.1f}s",
              file=sys.stderr)
    groups = {test: [v for t, _, v in rows if t == test] for test in tests}
    groups["all"] = [v for _, _, v in rows]
    groups.update({f"all_{w}": [v for _, ww, v in rows if ww == w] for w in ("formal", "natural")})
    print(json.dumps({name: rates(vs) for name, vs in groups.items() if vs}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
