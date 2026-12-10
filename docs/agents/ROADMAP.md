# Agent team roadmap

The `product-lead` agent takes the **first task that is `todo` and whose
dependencies are `done` or `in-review`**, marks it `in-review (PR link)` in the same
PR, and marks it `done` once the founder merges.

**Stacking:** if a dependency is still `in-review`, create the new branch from that
dependency's PR branch (not from `main`), still open the PR against `main`, and start
the PR body with `Stacked on #N: merge #N first.` The 3-open-PR limit still applies,
so the team works at most 3 PRs ahead of the founder's merges. Add new tasks at the end of the right
phase with the next free id. Keep tasks small enough for one run (one PR).

Status: `todo` · `in-progress` · `in-review` · `done` · `blocked (reason)`

## Phase 1 — Business AI foundation

| ID | Task | Owner | Depends | Status |
|---|---|---|---|---|
| B1 | Scaffold `business-ai/`: pyproject, config from env, `.env.example`, pytest, GitHub Actions CI running tests | qa-security | — | done (#2) |
| B2 | Core `Message`/`Conversation` types and SQLAlchemy storage (tenants, conversations, messages, orders, audit log) with tests | ai-engineer | B1 | done (#3) |
| B3 | Language detection: uz-Latin, uz-Cyrillic, ru, en, mixed; tests with 40+ sample phrases | ai-engineer | B1 | done (#4) |
| B4 | Claude agent loop with tool use, tenant system prompt, prompt caching, fake LLM client for tests. Reply language from `detect_language` (store each turn's `reply_language`, pass it back as `previous_reply`; when confidence is low, let Claude pick the language from the message) | ai-engineer | B2, B3 | in-review (#5) |
| B5 | Telegram channel (aiogram 3): webhook + polling modes, maps updates to `Message` | integrations-engineer | B2 | done (#6) |
| B6 | Tools: `search_catalog` (from a tenant CSV/Google Sheet) and `create_order` on `TenantScope` (`handoff_to_human` is built into B4). `create_order` takes only sku + quantity from the model; prices come from the catalog, never from model input | ai-engineer | B4 | in-review (#7) |
| B7 | `DEMO_MODE=1`: one demo store tenant with sample catalog; run the bot end to end with fakes. Wire `Assistant` (B4) as the Telegram `ReplyHandler` (B5) in `python -m suniylash_ai.channels.telegram`; call `configure_logging()`; treat Telegram `first_name`/`username` as untrusted (never put them in system prompts); `/start` greeting. Use one `Repository` per process, or the catalog search cache never hits | product-lead | B5, B6 | todo |
| B8 | Evals: 30 scripted conversations in 4 languages with pass/fail checks; report in CI. Include: the assistant calls `handoff_to_human` whenever it promises a manager; never quotes a price without `search_catalog`; on "change/cancel my order" it calls `handoff_to_human` and creates no second order. Needs a live key: run on demand, not on every CI run | qa-security | B6 | todo |
| B23 | Database migrations with Alembic (initial schema from B2, plus B6's `products`, `catalogs` and `order_previews` tables), `init_db` for tests only; a cleanup of order previews older than 7 days | qa-security | B2 | todo |

## Phase 2 — Integrations that sell

| ID | Task | Owner | Depends | Status |
|---|---|---|---|---|
| B9 | Google Sheets integration: read catalog, append orders (service account), fake for tests. On export, write customer text as plain strings so a value starting with `=`, `+`, `-` or `@` is never run as a formula | integrations-engineer | B6 | todo |
| B10 | amoCRM: create lead + contact from an order; OAuth token refresh; fake | integrations-engineer | B6 | todo |
| B11 | Bitrix24: create deal from an order via webhook; fake | integrations-engineer | B6 | todo |
| B12 | Payme and Click payment links for orders (sandbox), payment status callback | integrations-engineer | B6 | todo |
| B13 | Booking tool: time slots per tenant, reminders | ai-engineer | B6 | todo |
| B14 | Daily 09:00 sales report to the owner's Telegram, plus "how were sales yesterday?" answered from data | ai-engineer | B9 | todo |
| B15 | 1C integration: read stock and prices via 1C HTTP service/OData; fake | integrations-engineer | B6 | todo |
| B16 | Instagram Direct channel (Meta Graph API webhook) | integrations-engineer | B5 | todo |

## Phase 3 — Admin panel and multi-tenant

| ID | Task | Owner | Depends | Status |
|---|---|---|---|---|
| B17 | Admin API (FastAPI): tenants CRUD, knowledge upload, tool toggles, API-key auth | web-engineer | B6 | todo |
| B18 | Admin web panel: conversations, handoff inbox, orders, settings (uz/ru/en UI) | web-engineer | B17 | todo |
| B19 | Website chat widget (one `<script>` tag) as a channel | web-engineer | B17 | todo |
| B20 | Document processing: read invoice/contract PDFs and scans into structured data | ai-engineer | B4 | todo |
| B21 | Dockerfile + deploy guide (one VPS, or Railway/Fly), health checks, logs | qa-security | B7 | todo |
| B22 | Voice: transcribe call recordings, summary + CRM note | ai-engineer | B10 | todo |

## Track W — Video-ads website (`index.html`)

Lower priority: take a W task only when all open Phase tasks are blocked or in review.

| ID | Task | Owner | Depends | Status |
|---|---|---|---|---|
| W1 | Audit `index.html`: Lighthouse performance/SEO/accessibility report, list fixes in this roadmap | web-engineer | — | todo |
| W2 | Add Open Graph / Twitter cards and structured data in uz/ru/en | web-engineer | W1 | todo |
| W3 | Lazy-load videos below the fold; check mobile data use | web-engineer | W1 | todo |
| W4 | Playwright smoke test: page loads, language switch works, order form validates; run in CI | qa-security | B1 | todo |
| W5 | Add a "Suniylash Business" section/link on the site pointing to the AI integration offer | web-engineer | W1 | todo |
