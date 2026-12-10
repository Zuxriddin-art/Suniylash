# Suniylash Business AI — architecture

Goal: one platform that runs an AI assistant for many client businesses
("tenants"). Each tenant gets its own knowledge, prices, rules, channels and
integrations, configured without code.

## Components

```
Customer (Telegram / Instagram / WhatsApp / website widget)
        │
        ▼
 channels/        adapters that turn each channel's messages into one Message type
        │
        ▼
 core/router      finds the tenant + conversation, loads history and settings
        │
        ▼
 core/agent       Claude call with the tenant's system prompt, knowledge and tools
        │   tools: search_catalog, create_order, book_slot, payment_link,
        │          crm_create_lead, sales_report, handoff_to_human
        ▼
 integrations/    amoCRM, Bitrix24, 1C, Google Sheets, Payme, Click (each with a fake)
        │
        ▼
 storage/         tenants, conversations, messages, products, orders, audit log (SQLAlchemy)

 admin/           FastAPI admin API + simple web panel: tenants, knowledge base,
                  conversations, handoffs, daily report settings
 jobs/            scheduled work: 09:00 daily sales report to the owner's Telegram
```

## Folder layout

```
business-ai/
  pyproject.toml
  .env.example
  src/suniylash_ai/
    config.py
    catalog/{products,csv_import,matching,cli}.py   product type, CSV import, search
    channels/{base,telegram,instagram,web_widget}.py
    core/{message,router,agent,prompts,tools,shop_tools,language,llm}.py
    integrations/{base,amocrm,bitrix24,onec,google_sheets,payme,click}.py
    storage/{models,db,repo}.py
    admin/{api,panel}.py
    jobs/daily_report.py
  tests/
  evals/          sample conversations in uz-latn, uz-cyrl, ru, en with expected outcomes
```

## Key decisions

- **Language**: detect per message (uz Latin, uz Cyrillic, ru, en, mixed) and reply in
  the customer's language and script. Never transliterate a customer's own words.
- **Safety**: the assistant only uses tools the tenant has enabled, never invents
  prices or stock (it must call `search_catalog`), and calls `handoff_to_human` when
  unsure, when the customer asks for a person, or on complaints.
- **Fakes first**: every integration has an in-memory fake used by tests and by a
  `DEMO_MODE=1` run, so the whole flow works with no real accounts.
- **Prompt caching** on the tenant system prompt and knowledge to keep cost low.
- **Audit log**: every tool call and handoff is stored for the admin panel. Phone-like
  numbers (nine digits or more) are masked in everything stored, for every tool, keeping
  the last two digits; in `items[].sku` only phone-shaped ones (a leading `+`, nine
  digits, or 998 and nine digits), so barcodes stay readable. A tool can redact more
  first (`create_order` masks its phone field).
- **Orders** take two steps. `create_order` with `confirmed=false` returns the summary
  and saves its fingerprint (items, catalog prices, name, phone, address, note) in
  `order_previews`. `confirmed=true` creates the order only for that exact fingerprint
  and only after a newer customer message, so a summary and its "yes" are never in the
  same turn. Confirming the same order again within 3 hours returns its number; changes,
  cancellations and a second identical order in that time go to a person
  (`handoff_to_human`). Confirmations in one conversation run one at a time: the
  transaction starts with a write to the conversation row (SQLite's write lock, a row
  lock on Postgres), re-checks for the order, and claims every open summary of it.
- **Catalog search** is plain Python (no LLM call): one Latin "skeleton" spelling for
  Uzbek Latin/Cyrillic, Russian and English, stems, typo tolerance and a minimum score, so
  a product the shop does not sell gives no result. The method is documented in
  `catalog/matching.py`. A tenant's prepared catalog is cached by catalog version (every
  import that changes the catalog bumps it) within a process-wide budget, and the
  search runs in a worker thread, off the event loop. An import whose catalog has more
  than 500,000 different words and word forms (half the budget) is refused in
  `replace_catalog`, the path every importer takes.
