# Suniylash Business AI

Python service that runs AI assistants inside client businesses: answering customers,
taking orders and bookings, reports and documents in Uzbek (Latin and Cyrillic), Russian
and English. Design: [`docs/business-ai/ARCHITECTURE.md`](../docs/business-ai/ARCHITECTURE.md).

## Install and test

Requires Python 3.12+.

```bash
cd business-ai && pip install -e ".[dev]" && pytest
ruff check . && ruff format --check .
```

## Configuration

All settings come from environment variables. See [`.env.example`](.env.example) for the
full list with placeholders. Copy it to `business-ai/.env` and fill in real values
locally; `load_settings()` reads `.env` from the current directory (run from
`business-ai/`), and real environment variables override it. `.env` is git-ignored:
never commit keys or tokens. Tests need no keys.
