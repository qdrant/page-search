"""Labeled query files, and rescoring saved runs against the current labels."""

import json
from pathlib import Path

from metrics import score


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in records))


Labels = dict[tuple[str, str], dict]


def by_query(paths: list[str]) -> Labels:
    """Labeled queries by query text and section filter. Later files win."""
    return {(record["query"], record.get("section", "")): record for path in paths for record in read_jsonl(path)}


def lookup(labels: Labels, text: str, section: str = "") -> dict | None:
    """The label of a query and its section; the only label of the text if the section differs."""
    if (text, section) in labels:
        return labels[(text, section)]
    matches = [record for (query, _), record in labels.items() if query == text]
    return matches[0] if len(matches) == 1 else None


def rescore(results: list[dict], labels: Labels) -> list[dict]:
    """Scores the saved pages of a run again with the current labels, for runs made before pooling."""
    rescored = []
    for result in results:
        if "error" in result:
            rescored.append(result)
            continue
        # Queries with no label in `labels` keep the labels they were run with.
        label = lookup(labels, result.get("full") or result["query"], result.get("section") or "") or result
        relevant, judged = label.get("relevant", []), label.get("judged")
        rescored.append(result | {"relevant": relevant, "judged": judged} | score(result["pages"], relevant, judged))
    return rescored
