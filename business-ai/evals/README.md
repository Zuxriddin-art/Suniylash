# Evals

Evals are held-out checks of assistant behaviour. Their cases are written apart from
the code and its unit tests, so they show how the assistant does on messages it was
not built around.

- `language_heldout.jsonl`: 30 made-up customer messages, 6 each labelled `uz_latn`,
  `uz_cyrl`, `ru`, `en` and `mixed`. `test_language_heldout.py` needs the language
  detector to get at least 85% of them right.
- `language_heldout.jsonl` must never be used to tune the detector's rules. Copying its
  messages or words into the rules or the unit tests counts as tuning. If it is ever
  used that way, add a fresh held-out set.

Run:

```bash
cd business-ai && pytest evals
```

Add `-rP` to print overall and per-class accuracy when the test passes.

## Catalog search

- `catalog_search_heldout.jsonl`: 40 made-up customer queries for product search on the
  demo shop (`src/suniylash_ai/demo/catalog.csv`). Each line has `query`, `expected`
  (the SKUs that count as a right answer) and `group`: 10 `uz_latn`, 8 `uz_cyrl`, 8 `ru`,
  4 `ru_translit` (Russian typed in Latin letters), 4 `en`, and 6 `none` (things the
  shop does not sell, with `expected` empty).
- A query is a hit when a right SKU is in the top 3 results; a `none` query is a hit only
  when the search returns nothing. `test_catalog_search_heldout.py` needs at least 85%
  hits overall and at least 5 of the 6 `none` queries to come back empty.
- The queries were written without reading the search code or its unit tests.
  `catalog_search_heldout.jsonl` must never be used to tune the search rules. Copying
  its queries or words into the rules, synonym lists or unit tests counts as tuning. If
  it is ever used that way, add a fresh held-out set.
- Missed queries are hidden in the output. `EVALS_SHOW_MISSES=1` lists them locally; keep
  them out of PRs, issues and the search code.
