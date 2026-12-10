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
