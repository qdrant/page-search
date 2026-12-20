# Indexers

The Python modules in `indexer` crawl the site and fill the Qdrant
collections. The service that answers searches is in `service`.

## Setup

- `pip install virtualenv` - install venv manager
- `virtualenv venv` - create virtual env
- `source venv/bin/activate` - enter venv
- `pip install poetry` - install package manager
- `poetry install` - install all dependencies

They read `QDRANT_HOST`, `QDRANT_PORT` (6333 by default) and `QDRANT_API_KEY`
from the environment or a `.env` file.

## Tests

The section-indexer regression tests run without a Qdrant server or model downloads:

```
python -m unittest discover -s tests -v
```

The indexer loads the embedding model and generates a sample vector before deleting
the existing sections collection. A failure during this preflight leaves the existing
index intact. Failures after deletion, such as crawling or upload errors, can still
leave an incomplete index.

## Run

### Site

Crawl the HTML of qdrant.tech into `data/abstracts.jsonl`, then embed it into
the `site` collection, one point per sentence. Each sentence is embedded after
its page title and headings (`Page title / Heading / sentence`); the payload
keeps the sentence alone.

```
poetry run python -m indexer.crawl
poetry run python -m indexer.encode
```

### Sections

Read the Markdown of every page into the `sections` collection, one point per
section. Text before the first heading, or a whole page without headings, is a
section without a title.

```
poetry run python -m indexer.sections
```

### Skills

Read skills.qdrant.tech into the `skills` collection:

```
poetry run python -m indexer.skills
```

### Rebuilding without downtime

`indexer.encode`, `indexer.sections` and `indexer.skills` don't rebuild their
collection in place. Each run (see `indexer/live.py`):

1. Builds a new collection named after the time, such as `site_20261202T235012`.
2. Checks it: if it's empty, or has fewer than 80% of the points of the live
   collection, the run fails and the alias stays where it was.
3. Points the `-live` alias (`site-live`, `sections-live`, `skills-live`) at it,
   in one atomic request. The service only reads the aliases.
4. Deletes older versions, keeping the one the alias pointed at until now.
   To roll back, point the alias at it again.

On a new Qdrant instance, the first run of each indexer creates its alias.

### Snippets

Read the code examples of every page into the `snippet-search` collection.
New examples get descriptions from OpenAI, so this needs `OPENAI_API_KEY`.

```
poetry run python -m indexer.snippets
```

## Docker

The update workflow builds the root `Dockerfile` and runs each module in it:

```
docker build -t page-search-indexer .
docker run --rm -e QDRANT_HOST -e QDRANT_API_KEY page-search-indexer python -m indexer.sections
```
