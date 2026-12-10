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

## 2026-12-10 11:40 UTC — B3 Language detection
- Founder merged #1, #2, #3 (B1, B2 now done). CI and the Pages deploy on `main` passed.
- Did: `core/language.py`: rule-based, offline detector for uz-Latin, uz-Cyrillic, ru, en and mixed Uzbek–Russian, including Russian typed in Latin letters. It returns the language, a confidence and the language to reply in. `previous_reply` keeps a conversation's language on short messages ("ok", 👍) and never raises; a single "thanks"/"Rahmat" does not flip the reply language. Hardened against zero-width characters, combining marks, Latin/Cyrillic look-alikes and huge pastes (9.6 MB in 30 ms).
- Process: the first ai-engineer attempt stalled while planning (no code after 30 min) and was stopped. The redo split the work: one engineer built the detector, another wrote a 30-phrase held-out exam in `business-ai/evals/` that the detector engineer never saw. qa-security first returned FAIL (a crash for B4 after a 👍 or a mixed message; rule tests too weak); all 16 findings fixed.
- PR: https://github.com/Zuxriddin-art/Suniylash/pull/4
- Tests: passed locally on Python 3.12.3 and 3.13.18 — ruff clean, pytest 644 passed (114 sample phrases at 100%, 110 rule-level cases; deleting any of the 156 rules fails a test). Held-out eval 28/30 = 93% (gate 85%); both misses are mixed messages labelled Uzbek, with the correct reply language. CI now runs the evals with scores only (missed texts hidden).
- Blocked / needs founder: nothing. No keys needed.
- Next: B4 (Claude agent loop) stacked on this PR. Known limits: vocabulary-bound, so short messages made only of unlisted words fall back to the previous or default language (B4 will let Claude choose then); English words ending -llar (pillar, cellar) count as weak Uzbek evidence; Kazakh, Tajik and Turkish are not modelled.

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
