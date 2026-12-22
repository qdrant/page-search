"""One table of many runs, for comparing variants at a glance.

For each run: MRR and hit@1 on each full query set, MRR on its partial
queries, the unjudged share of the top 5, and p50 and p95 latency. With
`--split`, the dev and test halves of the real set are shown too: pick
settings on dev, report them on test. The generated set isn't used to tune,
because its queries are page titles and headings and favor heading boosts.

    uv run table.py results/old.jsonl results/new-*.jsonl [--split] [--labels data/real.labeled.jsonl]
"""

import argparse
import statistics
from pathlib import Path

from compare import scored
from labels import by_query
from metrics import answerable, percentile, split_of

FULL_SETS = ("real", "offsection", "generated")


def mean(results: list[dict], field: str) -> float:
    ok = [r for r in results if "error" not in r and answerable(r)]
    return statistics.mean(float(r[field]) for r in ok) if ok else float("nan")


def row(path: str, labels: dict | None, split: bool) -> list[str]:
    results = scored(path, labels)
    cells = [Path(path).stem]
    for name in FULL_SETS:
        full = [r for r in results if r["set"] == name]
        partial = [r for r in results if r["set"].startswith(name + ":")]
        cells += [f"{mean(full, 'rr'):.3f}", f"{mean(full, 'hit1'):.3f}", f"{mean(partial, 'rr'):.3f}"]
    real = [r for r in results if r["set"] == "real"]
    cells.append(f"{mean(real, 'unjudged5'):.1%}")
    if split:
        cells += [f"{mean([r for r in real if split_of(r['query']) == h], 'rr'):.3f}" for h in ("dev", "test")]
    ms = [r["ms"] for r in results if r["set"] in FULL_SETS and "ms" in r]
    cells += [f"{percentile(ms, 50):.0f}", f"{percentile(ms, 95):.0f}", str(sum("error" in r for r in results))]
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--split", action="store_true", help="add the dev and test halves of the real set")
    parser.add_argument("--labels", nargs="+", help="rescore every run against these label files")
    args = parser.parse_args()
    labels = by_query(args.labels) if args.labels else None
    head = ["Run"]
    for name in FULL_SETS:
        head += [f"{name} MRR", f"{name} hit@1", f"{name} partial MRR"]
    head.append("Real unjudged@5")
    if args.split:
        head += ["Dev MRR", "Test MRR"]
    head += ["p50 ms", "p95 ms", "Errors"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for path in args.files:
        print("| " + " | ".join(row(path, labels, args.split)) + " |")


if __name__ == "__main__":
    main()
