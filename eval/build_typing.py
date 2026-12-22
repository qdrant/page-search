"""Build the typing set: the partial queries people actually sent while typing a labeled query.

The search box searches as you type, so the log has the sequence of partial
queries for each search ("qu", "quan", "quantiz", ...). Rows of one user
agent belong to one sequence while each query extends or edits the previous
one within 10 seconds. When a sequence ends in a labeled query, each partial
query in it is scored with that query's labels.

    uv run build_typing.py ~/Downloads/searches.json data/typing.jsonl --labels data/real.labeled.jsonl data/offsection.labeled.jsonl

Each line: `{"query", "full", "set": "<set>:typing", "section", "partition",
"relevant", "judged", "pause_ms", "count"}`. `pause_ms` is the median time
before the person typed again (median over sequences), to study switching
models after a pause; `count` is how many sequences sent it.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qs

from build_real import normalize
from labels import by_query, write_jsonl

GAP_MS = 10_000
EDIT_SLACK = 3


def related(previous: str, current: str) -> bool:
    """Whether `current` was typed from `previous`: extended, shortened, or edited near the end."""
    common = 0
    for x, y in zip(previous, current, strict=False):
        if x != y:
            break
        common += 1
    return common >= min(len(previous), len(current)) - EDIT_SLACK and common > 0


def on_the_way(prefix: str, full: str) -> bool:
    """Whether `prefix` was typed on the way to `full`: no longer than it, and matching it but for a typo near the end."""
    return (
        len(prefix) <= len(full)
        and related(prefix, full)
        and full.startswith(prefix[: max(1, len(prefix) - EDIT_SLACK)])
    )


def sequences(rows: list[dict]) -> list[list[dict]]:
    """Rows grouped by user agent into typing sequences, in time order."""
    by_agent = defaultdict(list)
    for row in rows:
        if row.get("status") == 200 and row.get("q"):
            by_agent[row.get("ua")].append(row)
    found = []
    for agent_rows in by_agent.values():
        agent_rows.sort(key=lambda r: r["ts"])
        current = [agent_rows[0]]
        for row in agent_rows[1:]:
            previous = current[-1]
            if row["ts"] - previous["ts"] <= GAP_MS and related(previous["q"].lower(), row["q"].lower()):
                current.append(row)
            else:
                found.append(current)
                current = [row]
        found.append(current)
    return found


def typing_records(seqs: list[list[dict]], labels: dict[str, dict]) -> list[dict]:
    pauses: dict[tuple[str, str], list[float | None]] = defaultdict(list)
    filters: dict[tuple[str, str], tuple[str, str]] = {}
    for seq in seqs:
        full = normalize(seq[-1]["q"])
        if full not in labels:
            continue
        for i, row in enumerate(seq[:-1]):
            prefix = row["q"]
            if normalize(prefix) == full or not on_the_way(normalize(prefix), full):
                continue
            pauses[(prefix, full)].append(seq[i + 1]["ts"] - row["ts"])
            params = parse_qs(row.get("qs", ""))
            filters[(prefix, full)] = (params.get("section", [""])[0], params.get("partition", [""])[0])
    records = []
    for (prefix, full), waits in sorted(pauses.items()):
        label = labels[full]
        section, partition = filters[(prefix, full)]
        records.append(
            {
                "query": prefix,
                "full": full,
                "set": f"{label.get('set', 'real')}:typing",
                "section": section,
                "partition": partition,
                "relevant": label.get("relevant", []),
                "judged": label.get("judged", []),
                "pause_ms": statistics.median(w for w in waits if w is not None),
                "count": len(waits),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export")
    parser.add_argument("out")
    parser.add_argument("--labels", nargs="+", required=True)
    args = parser.parse_args()
    rows = json.loads(Path(args.export).read_text())
    # A typed query is matched to its label by text; the section of each keystroke row is kept.
    labels = {normalize(q): r for (q, _), r in by_query(args.labels).items()}
    seqs = sequences(rows)
    records = typing_records(seqs, labels)
    write_jsonl(args.out, records)
    print(
        f"{len(rows)} rows, {len(seqs)} sequences, {len(records)} partial queries "
        f"for {len({r['full'] for r in records})} labeled queries in {args.out}"
    )


if __name__ == "__main__":
    main()
