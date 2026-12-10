# Agent team progress log

Each run appends one entry at the top, newest first:

```
## YYYY-MM-DD HH:MM UTC — <task id> <short title>
- Did: ...
- PR: <link> (or "none")
- Tests: passed / failed (how) / not run (why)
- Blocked / needs founder: ... (keys, accounts, decisions)
- Next: ...
```

---

## 2026-12-09 18:00 UTC — B2 Core types and storage
- Did: `core/message.py` (Message, Conversation, Channel, Role, ConversationStatus), `storage/` with SQLAlchemy 2.0: tenants, conversations, messages, orders, audit log. Every repository call is scoped to one tenant, and the database also refuses rows that mix tenants. Duplicate Telegram webhook messages are stored once. Order totals checked, Postgres-safe big integers.
- PR: https://github.com/Zuxriddin-art/Suniylash/pull/3 (stacked on #2)
- Tests: passed locally — ruff clean, pytest 168 passed on Python 3.12.3 and 3.13.18. qa-security review PASS; its fixes applied.
- Blocked / needs founder: merge #1, #2, then this. No keys needed. 3 agent PRs now open, so no new features until one merges.
- Next: B3 language detection once a PR slot frees. Added B23 (Alembic migrations): `init_db` uses create_all, which cannot update an existing database.

## 2026-12-09 17:15 UTC — B1 Scaffold business-ai/
- Did: `business-ai/` package (`suniylash_ai`), settings from env vars + optional `.env` with secrets and DB passwords hidden in logs, `.env.example`, 63 pytest tests, ruff, GitHub Actions CI (`business-ai CI`). QA review fixed: DB password leak in repr, `.env` actually read, pinned pytest/ruff, no duplicate CI runs.
- PR: https://github.com/Zuxriddin-art/Suniylash/pull/2 (stacked on #1)
- Tests: passed locally — ruff check, ruff format --check, pytest 63 passed on Python 3.12.3 and 3.13.18. CI on GitHub not yet seen.
- Blocked / needs founder: merge #1 first, then this PR. No keys needed yet.
- Next: B2 (storage) and B3 (language detection), stacked on B1.

## 2026-12-09 — Setup
- Did: created the agent team (`.claude/agents/`), `CLAUDE.md`, roadmap and architecture.
- PR: setup PR
- Next: B1 scaffold `business-ai/`.
