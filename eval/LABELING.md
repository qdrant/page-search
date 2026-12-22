# Labeling guidelines

How the relevant pages of each query are chosen, so new labels match the old ones.

## The decision

For each candidate page, one yes or no: **would someone typing this query into
the qdrant.tech search box want this page?** There are no graded scores. Most
queries have 1 to 3 relevant pages.

- **Be strict.** A page that only mentions the term isn't relevant. The page
  must be about it, or be where a person goes to do what the query asks.
- **API identifiers** (`client.search`, `vectorparams`, `set_payload`): the
  pages that document or mainly show that API.
- **Typos and cut-off words** (`colection`, `rerankin`, `upd`): judge the most
  likely intended query. If several readings are equally likely, mark the query
  uncertain.
- **The section matters.** `section` is where the person was when they typed.
  Someone on a course page may want the course lesson as well as the docs page.
- **No answer on the site** (other products, spam, probes): no relevant page,
  marked uncertain.
- **Broad queries** (`qdrant`, `api`, `vector`): the landing or overview page,
  marked uncertain.

## Candidates

Judge the candidates `label_candidates.py` gathers: the service under test,
the `/md` section search, and a keyword match over titles and headings. A
relevant page may also come from outside them: look it up in the page index
(`data/docs-manifest.json`). Read the cached page text in
`data/pages/<path>/index.md` when the title and description aren't enough.

## What is stored

- `relevant`: the chosen pages
- `judged`: every page a judge looked at, relevant or not. A page in neither
  list has never been seen, and is judged by pooling (`pool.py`) before a
  run's score is trusted.
- `uncertain` and `note`: the judge's doubt and reason

## Second judge

Uncertain queries get a second, independent judge (`agreement.py` compares
them). Same pages: keep them and clear `uncertain`. Partial overlap: keep both
judges' pages. No overlap: decide one by one, and record the second judge's
answer in `second_judge`.
