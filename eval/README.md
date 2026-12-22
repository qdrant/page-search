# Search evaluation

Offline evaluation of the qdrant.tech search bar. It sends labeled queries to
a system under test, one at a time, scores the pages it returns, and compares
systems with confidence intervals. It works for the current service and for
new designs that aren't a service yet.

**`data/` and `results/` stay out of git** (see `.gitignore`). They hold
queries that people typed into the search box, their labels, and the results
of running them. Don't commit them, paste them into issues, or send them
anywhere other than the system under test. The eval never runs against the
production search service: `run.py` and `label_candidates.py` refuse
`search.qdrant.tech`.

## Setup

```bash
cd eval
uv sync                 # dev tools: pytest, ruff, ty
uv sync --extra qdrant  # for searchers that query Qdrant directly
uv run pytest
```

## Query sets

| Set | File | Built by | Labels |
|---|---|---|---|
| real | `data/real.labeled.jsonl`, `data/real2.labeled.jsonl` | `build_real.py` from a log export, then labeled | judged by hand |
| offsection | `data/offsection.labeled.jsonl` | queries typed outside the docs, then labeled | judged by hand |
| handwritten | `data/handwritten.jsonl` | the 40 queries of PR #32 by KShivendu, written by hand (keyword, natural, typo, navigational) | his primary and acceptable pages |
| generated | `data/generated.jsonl` | `build_generated.py` from the site | the page the query came from |
| typing | `data/typing.jsonl` | `build_typing.py` from the log export | the labels of the query being typed |

Each line is `{"query", "section", "partition", "relevant": [paths], "judged": [paths], "set"}`.
`judged` lists every page a judge has looked at for the query, relevant or
not. Real queries also have `uncertain`, `note`, and `in_scope` (false when no
relevant page passes the query's own filters).

- **real**: the queries searched by the most people, plus random rarer ones,
  with the filters the frontend sent. Partial queries typed on the way to a
  longer one are dropped.
- **offsection**: queries typed on blog, course, and other non-docs pages, to
  measure section filters and boosts.
- **generated**: short queries made from page titles and headings. Labels are
  automatic, so use it as a check, never to tune: it favors heading matches.
- **typing**: the partial queries people actually sent while typing a labeled
  query (`"qu"`, `"quant"`, ...), with `pause_ms`, the time before they typed
  again. It scores search-as-you-type, and which model to use after a pause.

```bash
uv run build_real.py ~/Downloads/searches.json data/real_all.jsonl data/real.jsonl
uv run build_real.py ~/Downloads/searches.json data/real_all.jsonl data/real2.jsonl \
    --head 150 --tail 100 --exclude data/real.jsonl      # grow the set
uv run build_generated.py data/generated.jsonl
uv run build_typing.py ~/Downloads/searches.json data/typing.jsonl \
    --labels data/real.labeled.jsonl data/offsection.labeled.jsonl
```

None of these files are in git. The logged sets come from an export of the
admin dashboard's search log; the README's commands rebuild them. The
hand-written set is `site_search/eval_cases.yaml` of PR #32, converted to
the format above (three moved article paths remapped).

## Dev and test halves

Every query belongs to `dev` or `test` by a hash of its text (`metrics.split_of`),
so the split never changes when queries are added. Tune on dev
(`run.py --split dev`); report the chosen setting on test, once.

## Labeling

The rules judges follow are in [LABELING.md](LABELING.md).

```bash
uv run label_candidates.py --url http://localhost:8005 data/real.jsonl data/real.candidates.jsonl
uv run label_candidates.py apply data/real.candidates.jsonl data/real.judgments.json \
    data/real.labeled.jsonl data/real.review.md
```

`label_candidates.py` gathers candidate pages from the service under test, its
`/md` section search, and a local BM25 over titles and headings, so labels
don't only reflect what one system returns. A judge picks the relevant pages
(usually 1 to 3), the ones someone typing the query most likely wants, and
writes `{query: {"relevant": [paths], "uncertain": bool, "note": "..."}}`.
`apply` checks every path, records every candidate as `judged`, and lists the
uncertain queries in a review file.

### Pooling: judge what a new system finds

A new system can return a good page no judge has seen, and would be scored as
wrong. `run.py` reports `unjudged@5`, the share of top-5 pages no judge has
seen, and warns above 10%. Before trusting such a run:

```bash
uv run pool.py collect --labels data/real.labeled.jsonl --runs results/new.jsonl -o data/pool.jsonl
# judge the pooled pages: {query: {"relevant": [paths]}} in data/pool.judgments.json
uv run pool.py apply data/pool.jsonl data/pool.judgments.json --labels data/real.labeled.jsonl
uv run compare.py results/old.jsonl results/new.jsonl --labels data/real.labeled.jsonl
```

Saved runs keep their top 10 pages, so `--labels` rescores old runs against
the new judgments without running them again.

### A second judge

```bash
uv run agreement.py data/real.judgments.json data/second-judge.json
```

reports how often two judges chose the same pages, on the queries both labeled.

## Running and comparing

```bash
uv run run.py --searcher http://localhost:8005 --name old data/real.labeled.jsonl data/typing.jsonl
uv run run.py --searcher variants/hybrid.py:make --option fusion=dbsf --name hybrid-dbsf \
    data/real.labeled.jsonl --split dev
uv run compare.py results/old.jsonl results/hybrid-dbsf.jsonl
uv run table.py results/*.jsonl --split
```

`--searcher` is either a running service (`http://...`, its `/api/search`) or
`file.py:factory`, a Python function that returns a searcher: a function from
a query dict to `searchers.Hits(pages, server_ms)`. A Python searcher lets a
design be tested against Qdrant directly before it's built into the service.
`--option key=value` is passed to the factory.

Per query set, the report gives:

- **MRR**: mean of 1 / rank of the first relevant page, 0 if not in the top 5
- **hit@1, hit@5**: how often a relevant page is first, or in the top 5
- **nDCG@5**: credit for every relevant page in the top 5, by position
- **unjudged@5**: share of the top 5 that no judge has seen
- **p50, p95, p99 ms**: latency measured by the eval, including query encoding

Results count each page once: several hits on one page take one place.
`compare.py` gives the difference for each metric with a paired bootstrap 95%
interval over the same queries; a `*` marks a difference whose interval
excludes 0. Paired intervals are much narrower than the interval of one system's MRR
(about ±0.02 against ±0.04 on 400 queries), so always compare runs on the same queries.
