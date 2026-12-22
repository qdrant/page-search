"""Judge the pages a new system finds that nobody has judged yet (pooling).

Labels were judged from candidates the old system found, so a new system that
finds a good unlabeled page would be scored as wrong. Before trusting a run,
collect its unjudged top pages, judge them, and apply the judgments:

    uv run pool.py collect --labels data/real.labeled.jsonl --runs results/hybrid.jsonl -o data/pool.jsonl
    # write {query: {"relevant": [paths]}} for the pooled pages to data/pool.judgments.json
    uv run pool.py apply data/pool.jsonl data/pool.judgments.json --labels data/real.labeled.jsonl

`apply` marks every pooled page as judged, adds the relevant ones, and keeps a
`.bak` copy of each label file it changes. Saved runs are then rescored with
`compare.py --labels`, without running them again.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from labels import Labels, by_query, lookup, read_jsonl, write_jsonl
from metrics import TOP_K, page_key

Pooled = dict[tuple[str, str], dict[str, list[str]]]


def unjudged_pages(runs: list[str], labels: Labels, depth: int, partials: bool = False) -> Pooled:
    """For each labeled query and section, the unjudged pages in the top `depth` of any run, and the runs that returned them."""
    pooled: Pooled = defaultdict(dict)
    for run in runs:
        for result in read_jsonl(run):
            text = result.get("full") or result["query"]
            label = lookup(labels, text, result.get("section") or "")
            if label is None or "error" in result or (":" in result["set"] and not partials):
                continue
            seen = {page_key(p) for p in label.get("relevant", []) + label.get("judged", [])}
            key = (label["query"], label.get("section", ""))
            for page in result["pages"][:depth]:
                if page not in seen:
                    found = pooled[key]
                    found.setdefault(page, [])
                    if Path(run).stem not in found[page]:
                        found[page].append(Path(run).stem)
    return pooled


def collect(args: argparse.Namespace) -> None:
    from fetch import manifest

    pages = {p["path"]: p for p in manifest()}
    labels = by_query(args.labels)
    pooled = unjudged_pages(args.runs, labels, args.depth, args.partials)
    records = []
    for key, found in pooled.items():
        label = labels[key]
        records.append(
            {
                "query": key[0],
                "section": label.get("section", ""),
                "partition": label.get("partition", ""),
                "relevant": label.get("relevant", []),
                "pages": [
                    {
                        "path": p,
                        "title": pages.get(p, {}).get("title", "(not in manifest)"),
                        "description": pages.get(p, {}).get("description", ""),
                        "runs": runs,
                    }
                    for p, runs in found.items()
                ],
            }
        )
    write_jsonl(args.out, records)
    total = sum(len(r["pages"]) for r in records)
    print(f"{total} unjudged pages for {len(records)} queries in {args.out}")


def apply(args: argparse.Namespace) -> None:
    pool = {(r["query"], r["section"]): [p["path"] for p in r["pages"]] for r in read_jsonl(args.pool)}
    judgments = json.loads(Path(args.judgments).read_text())
    missing = [q for q, _ in pool if q not in judgments]
    if missing:
        raise SystemExit(f"{len(missing)} pooled queries have no judgment, such as {missing[0]!r}")
    for path in args.labels:
        records = read_jsonl(path)
        changed = 0
        for record in records:
            pooled = pool.get((record["query"], record.get("section", "")))
            if pooled is None:
                continue
            relevant = judgments[record["query"]]["relevant"]
            unknown = set(relevant) - set(pooled)
            if unknown:
                raise SystemExit(f"{record['query']!r}: relevant pages not in the pool: {sorted(unknown)}")
            record["judged"] = sorted(set(record.get("judged", [])) | set(pooled))
            record["relevant"] = record.get("relevant", []) + [p for p in relevant if p not in record["relevant"]]
            changed += 1
        if changed:
            shutil.copy(path, f"{path}.bak")
            write_jsonl(path, records)
            print(f"{path}: {changed} queries updated")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("--labels", nargs="+", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--depth", type=int, default=TOP_K)
    c.add_argument("--partials", action="store_true", help="also pool partial and typing queries")
    c.add_argument("-o", "--out", required=True)
    a = commands.add_parser("apply")
    a.add_argument("pool")
    a.add_argument("judgments")
    a.add_argument("--labels", nargs="+", required=True)
    args = parser.parse_args()
    collect(args) if args.command == "collect" else apply(args)


if __name__ == "__main__":
    main()
