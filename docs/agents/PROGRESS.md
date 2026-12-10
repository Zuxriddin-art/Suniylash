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

## 2026-12-10 18:30 UTC — B5 Telegram channel
- Did: `channels/telegram.py` with aiogram 3.34: maps private Telegram messages (text and captions) to `Message`; polling mode for local tests; webhook mode (FastAPI) that checks a per-bot secret (HMAC of a 32+ char master secret) before anything else. Replies are plain text with link previews off, split at Telegram's limit, answered in order per chat, with rate-limit handling and backpressure (16 handlers at once, 10 queued per chat). No customer text, names or tokens in logs. Echo CLI for the founder's own test until B7.
- PR: https://github.com/Zuxriddin-art/Suniylash/pull/6 (stacked on #5; B4 merged into this branch so they merge cleanly in order)
- Tests: passed locally on Python 3.12.3 and 3.13.18 with B4 merged in — ruff clean, pytest 1269 passed (no deprecation warnings), evals 2 passed. qa-security first returned FAIL (one rare send error could log customer names and reply text); fixed with all 6 should-fix items and the nits; 99 of 99 code mutants are now caught. No real Telegram API call was made.
- Blocked / needs founder: merge #5, then this. The founder created a test bot; its token goes only in `business-ai/.env` on the founder's machine. For webhook mode later: a server with HTTPS and `TELEGRAM_WEBHOOK_SECRET`.
- Next: B6 tools (`search_catalog`, `create_order`), then B7 wires the assistant into Telegram for a live demo (needs an Anthropic API key).

## 2026-12-10 15:30 UTC — B4 Claude agent loop
- Founder merged #4 (B3 done). B5 (Telegram) is being built in parallel in a separate worktree, at the founder's request.
- Did: `core/llm.py` (Claude client behind a small interface + deterministic fake), `core/prompts.py` (versioned system prompt v2, per-turn note, fallback texts in uz-Latin/uz-Cyrillic/ru/en), `core/tools.py` (tool registry, strict schemas, tenant-bound `TenantScope`, built-in `handoff_to_human`), `core/agent.py` (`Assistant`: the conversation loop). Messages API with our own tool loop, `claude-sonnet-5-5`, effort `low` (`SUNIYLASH_EFFORT`), prompt caching on tools+system and the conversation, 90 s turn deadline. Any failure, refusal or step limit sends a fallback text in the customer's language and hands the chat to a human.
- PR: https://github.com/Zuxriddin-art/Suniylash/pull/5
- Tests: passed locally on Python 3.12.3 and 3.13.18 — ruff clean, pytest 937 passed, evals 2 passed. qa-security first returned FAIL (a failure after storing a message lost it; no test pinned which tenant a tool ran for) plus 16 smaller items; all fixed, and QA's surviving mutants now fail. No live Claude API call was made (no key, and agents do not spend money): caching hits and real model behaviour are unverified.
- Blocked / needs founder: nothing to merge it. An Anthropic API key is needed for the first live run (B7) and for live evals (B8).
- Next: B5 PR (stacked on this one), then B6 tools. Open question for B8: whether Sonnet 5.5 always calls `handoff_to_human` when it promises a manager.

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
