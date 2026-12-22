"""Run labeled queries against a searcher and score the pages it returns.

    uv run run.py --searcher http://localhost:8005 --name old data/real.labeled.jsonl
    uv run run.py --searcher variants/hybrid.py:make --option fusion=dbsf --name hybrid-dbsf \\
        data/real.labeled.jsonl --split dev

Writes `results/<name>.jsonl` (one line per query, with the top pages, so the
run can be rescored after more pages are judged) and `results/<name>.summary.json`.
"""

import argparse
import json
import time
from pathlib import Path

import searchers
from metrics import TOP_K, score, split_of, summarize

KEPT_PAGES = 10
PARTIAL_LENGTHS = (3, 5, 8)
PASSED_FIELDS = ("set", "query", "full", "section", "partition", "relevant", "judged", "uncertain", "in_section")


def read_queries(paths: list[str], cut_partials: bool, split: str | None) -> list[dict]:
    queries = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            query = json.loads(line)
            query.setdefault("set", Path(path).stem.split(".")[0])
            if split and split_of(query.get("full") or query["query"]) != split:
                continue
            queries.append(query)
            if cut_partials:
                queries += cut(query)
    return queries


def cut(query: dict) -> list[dict]:
    """The query cut to 3, 5 and 8 characters, with the labels of the full query."""
    text = query["query"]
    return [
        {**query, "query": text[:n], "full": text, "set": f"{query['set']}:first-{n}"}
        for n in PARTIAL_LENGTHS
        if len(text) > n
    ]


def run_one(search: searchers.Searcher, query: dict) -> dict:
    result = {k: query[k] for k in PASSED_FIELDS if k in query}
    start = time.perf_counter()
    try:
        hits = search(query)
    except Exception as e:  # noqa: BLE001 - counted per set as an error
        return result | {"error": repr(e)}
    ms = (time.perf_counter() - start) * 1000
    pages = hits.pages[:KEPT_PAGES]
    return (
        result
        | {"pages": pages, "ms": ms, "server_ms": hits.server_ms}
        | score(pages, query.get("relevant", []), query.get("judged"))
    )


def markdown(rows: list[dict]) -> str:
    head = f"| Set | Queries | Answerable | Errors | MRR | hit@1 | hit@{TOP_K} | nDCG@{TOP_K} | Unjudged@{TOP_K} | p50 ms | p95 ms |"
    lines = [head, "|" + "---|" * 11]
    for r in rows:
        lines.append(
            f"| {r['set']} | {r['queries']} | {r['answerable']} | {r['errors']} | {r['mrr']:.3f} | {r['hit1']:.3f} | {r['hit5']:.3f} "
            f"| {r['ndcg5']:.3f} | {r['unjudged5']:.1%} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |"
        )
    return "\n".join(lines)


def parse_options(pairs: list[str]) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="labeled query files (.jsonl)")
    parser.add_argument("--searcher", "--url", required=True, help="http://host:port or file.py:factory")
    parser.add_argument("--option", action="append", default=[], help="key=value for a Python searcher")
    parser.add_argument("--name", required=True, help="a name for this run")
    parser.add_argument("--partials", action="store_true", help="also send each query cut to 3, 5 and 8 characters")
    parser.add_argument("--split", choices=("dev", "test"), help="only the dev or test half of the queries")
    parser.add_argument("--warmup", type=int, default=5, help="unscored searches first, for latency")
    parser.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    search = searchers.load(args.searcher, parse_options(args.option))
    queries = read_queries(args.files, args.partials, args.split)
    for query in queries[: args.warmup]:
        run_one(search, query)

    results = []
    for i, query in enumerate(queries, 1):
        results.append(run_one(search, query))
        if i % 100 == 0:
            print(f"{i}/{len(queries)}")

    rows = summarize(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (out / f"{args.name}.summary.json").write_text(json.dumps(rows, indent=2))
    print(markdown(rows))
    # The generated set labels only the source page, so its unjudged share is always high.
    unjudged = [r["set"] for r in rows if r["unjudged5"] > 0.10 and not r["set"].startswith("generated")]
    if unjudged:
        print(f"\nOver 10% of top-{TOP_K} pages unjudged in {', '.join(unjudged)}: run pool.py before trusting MRR.")
    print(f"\nPer-query results in {out / (args.name + '.jsonl')}")


if __name__ == "__main__":
    main()
