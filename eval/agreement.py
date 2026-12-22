"""How often two judges agree, on the queries both labeled.

Both files are `{query: {"relevant": [paths], ...}}`, as `label_candidates.py` reads them.

    uv run agreement.py data/real.judgments.json data/second-judge.json

Reports, over the shared queries: exact agreement (same set of relevant
pages), overlap (they share at least one relevant page, or both say none),
and the mean Jaccard similarity of the two sets. Lists the disagreements.
"""

import json
import statistics
import sys
from pathlib import Path


def jaccard(a: set[str], b: set[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def compare(first: dict[str, dict], second: dict[str, dict]) -> dict:
    shared = sorted(first.keys() & second.keys())
    pairs = [(q, set(first[q]["relevant"]), set(second[q]["relevant"])) for q in shared]
    return {
        "queries": len(pairs),
        "exact": statistics.mean(a == b for _, a, b in pairs) if pairs else float("nan"),
        "overlap": statistics.mean(bool(a & b) or a == b for _, a, b in pairs) if pairs else float("nan"),
        "jaccard": statistics.mean(jaccard(a, b) for _, a, b in pairs) if pairs else float("nan"),
        "disagreements": [(q, sorted(a), sorted(b)) for q, a, b in pairs if a != b],
    }


def main(first_path: str, second_path: str) -> None:
    result = compare(json.loads(Path(first_path).read_text()), json.loads(Path(second_path).read_text()))
    print(
        f"{result['queries']} shared queries: exact {result['exact']:.0%}, "
        f"overlap {result['overlap']:.0%}, mean Jaccard {result['jaccard']:.2f}\n"
    )
    for query, a, b in result["disagreements"]:
        print(f"- {query}\n  first:  {', '.join(a) or '(none)'}\n  second: {', '.join(b) or '(none)'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
