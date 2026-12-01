# Speedy Semantic Search

The search behind [qdrant.tech](https://qdrant.tech): the search box of the
documentation, Markdown pages for agents at `/md`, skills and code example
search, and a docs MCP server at `/mcp`. It runs at `https://search.qdrant.tech`.

It has two parts:

- **The service**, in Rust, in [`service`](./service). It answers every
  request from [Qdrant](https://qdrant.tech) collections. See its
  [README](./service/README.md).
- **The indexers**, which crawl qdrant.tech and skills.qdrant.tech every night and
  fill the collections. Most are in Python, in [`indexer`](./indexer),
  see [dev-docs.md](./dev-docs.md); `index_pages` and `index_prefix` are Rust
  binaries in `service`.

| Collection | Filled by | Used by |
|---|---|---|
| `site` (alias `site-live`) | `indexer.crawl`, then `indexer.encode` | `/api/search`, `search_docs` |
| `prefix-cache` | `index_prefix` (once, from `words.txt`) | `/api/search` for short queries |
| `sections` (alias `sections-live`) | `indexer.sections` | `/md`, `get_page` |
| `pages` | `index_pages`, from `/docs-manifest.json` | `list_docs`, page titles and old URLs, suggestions for missing pages |
| `skills` (alias `skills-live`) | `indexer.skills` | `/skills` |
| `snippet-search` | `indexer.snippets` | `/snippets/search`, `search_snippets` |

The service reads `site`, `sections` and `skills` through `-live` aliases.
Each night their indexers build a new collection, such as
`site_20261202T235012`, and point the alias at it once it's complete, so
searches never see a collection while it's rebuilt. See
[dev-docs.md](./dev-docs.md#rebuilding-without-downtime).

The [Update search index](./.github/workflows/update-search-index.yaml)
workflow runs the indexers nightly, and [Deploy](./.github/workflows/deploy.yml)
deploys the service on every push to `master`.
