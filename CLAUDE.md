# Suniylash — instructions for Claude and the agent team

Suniylash is an AI company in Uzbekistan with two products:

1. **Suniylash Business** (priority): AI assistants that work inside companies.
   They answer customers, take orders and bookings, prepare reports and process
   documents in Uzbek (Latin and Cyrillic), Russian and English, connected to
   Telegram, Instagram, 1C, amoCRM, Bitrix24, Google Sheets, Payme and Click.
   Code lives in `business-ai/`. Design: `docs/business-ai/ARCHITECTURE.md`.
2. **Suniylash video ads**: cinematic AI video ads for brands. The live website is
   `index.html` at the repo root, served by GitHub Pages from `main`. Orders go to
   a Google Sheet through `google-apps-script.js`.

## The agent team

An autonomous agent team works on this repository on a schedule. The work plan is
`docs/agents/ROADMAP.md` and every run is logged in `docs/agents/PROGRESS.md`.
Specialist agents are defined in `.claude/agents/`:

| Agent | Owns |
|---|---|
| `product-lead` | Picks the next task from the roadmap, splits it, reviews the result, keeps the roadmap and log current |
| `ai-engineer` | Assistant brain: Claude API calls, prompts, tools, memory, language handling, evals |
| `integrations-engineer` | Telegram, Instagram, amoCRM, Bitrix24, 1C, Google Sheets, Payme, Click connectors |
| `web-engineer` | `index.html` site, admin panel UI, landing pages, SEO, speed, accessibility |
| `qa-security` | Tests, CI, code review, secrets and data-safety checks before any PR |

## Hard rules (every agent, every run)

- **Never push to `main`.** All work goes on a `claude/<topic>` branch and reaches
  `main` only through a pull request that the founder merges.
- **At most 3 open agent PRs.** If 3 are open, do not start new features: fix review
  comments on the open ones, add tests, or refine the roadmap instead.
- **Never commit secrets.** API keys, bot tokens and passwords go in `.env` (ignored)
  with a placeholder in `.env.example`. Never print a secret in logs or PRs.
- **Never break the live site.** Changes to `index.html` must keep all three
  languages working and the order form posting to `CONFIG.orderEndpoint`.
- **Customer data is private.** No real customer names, phones or messages in code,
  tests, fixtures or PR text. Use made-up sample data.
- **Tests must pass** before opening a PR. Never skip, delete or weaken a test to
  get green.
- **No fake results.** If something could not be built or tested (missing key,
  blocked host), say so in the PR and in `PROGRESS.md`.
- Do not send messages, post on social media, email customers or spend money.
  Build and test only.

## Stack for `business-ai/`

- Python 3.12, `aiogram` 3 for Telegram, `FastAPI` for webhooks and the admin API,
  SQLite in development (Postgres-ready through SQLAlchemy), `pytest` for tests.
- LLM: the Anthropic Claude API through the official `anthropic` SDK. Before writing
  any LLM code, load the `claude-api` skill and follow it for model ids, tool use,
  prompt caching and streaming. Default model `claude-sonnet-5-5`; use
  `claude-haiku-5-5` for cheap routing and classification.
- Config from environment variables only (`ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`,
  ...). Every external service must have a fake/mock so tests run with no keys.

## Commands

```bash
cd business-ai && pip install -e ".[dev]" && pytest -q
```

## Writing style for PRs and docs

Plain, short English. Say what changed, why, and how it was tested. The founder
reads PRs on a phone, so put the one-line summary first.
