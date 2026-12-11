# Suniylash Business AI

Python service that runs AI assistants inside client businesses: answering customers,
taking orders and bookings, reports and documents in Uzbek (Latin and Cyrillic), Russian
and English. Design: [`docs/business-ai/ARCHITECTURE.md`](../docs/business-ai/ARCHITECTURE.md).

## Install and test

Requires Python 3.12+.

```bash
cd business-ai && pip install -e ".[dev]" && pytest
ruff check . && ruff format --check .
pytest evals -rP   # held-out evals with an accuracy report (also run in CI)
```

`evals/` holds held-out sets written apart from the code they measure. Never tune rules
or prompts to them; see [`evals/README.md`](evals/README.md).

## Configuration

All settings come from environment variables. See [`.env.example`](.env.example) for the
full list with placeholders. Copy it to `business-ai/.env` and fill in real values
locally; `load_settings()` reads `.env` from the current directory (run from
`business-ai/`), and real environment variables override it. `.env` is git-ignored:
never commit keys or tokens. Tests need no keys.

## Product catalog and shop tools

Each client business has its own product catalog. The assistant answers "how much is X /
do you have X?" and takes orders only from it, through two tools:

- `search_catalog` finds products from the customer's words in Uzbek (Latin or
  Cyrillic), Russian (also typed in Latin letters) or English, with typos, sizes and
  filler words ("qora krossovka 42 bormi?"). It takes a few keywords (at most 100
  characters or 10 words). When nothing fits, it says so, so the assistant never offers
  a product the shop does not sell.
- `create_order` takes SKUs and quantities; names, prices and the total always come from
  the catalog. It works in two steps: first it returns the summary and total for the
  customer to see; the order is created only when that exact order (same items, prices
  and details) is confirmed after the customer has answered. Confirming the same order
  again within 3 hours gives the same order number, not a second order; a change, a
  cancellation or a second identical order in that time goes to a person. Later the
  same order is simply a new order (bread or lunch every day). It checks stock, but does
  not reduce it yet (stock will come from 1C or Google Sheets).
- Phone numbers are masked in the audit log, in every tool's input. In an order item's
  SKU only phone-shaped numbers are masked, so barcodes and 1C codes stay readable.

Turn them on for a business in its tenant settings: `"tools": ["search_catalog",
"create_order"]`.

**Catalog file.** A CSV file in UTF-8 (in Excel: "CSV UTF-8"), with a header row:

| column | required | value |
|---|---|---|
| `sku` | yes | product code, unique in the file (letter case ignored) |
| `name` | yes | the name customers see, e.g. `Oq futbolka (M)` |
| `price_som` | yes | whole so'm, digits only: `89000` or `89 000` |
| `aliases` | no | other names separated by `;`, e.g. `белая футболка; white t-shirt` |
| `category` | no | e.g. `Kiyim` |
| `stock` | no | how many are left; empty when unknown |
| `unit` | no | `dona`, `juft`, `kg`, ... |

Aliases in other languages make search better. A made-up sample is
[`src/suniylash_ai/demo/catalog.csv`](src/suniylash_ai/demo/catalog.csv).

**Import** (uses `DATABASE_URL`; the tenant must exist):

```bash
cd business-ai && python -m suniylash_ai.catalog import --tenant demo catalog.csv --dry-run
python -m suniylash_ai.catalog import --tenant demo catalog.csv
```

The whole file is checked first: any problem is listed with its line and column, and
nothing is saved. Then new SKUs are added, changed ones updated, and SKUs missing from the
file are deactivated (never deleted, because past orders refer to them). `--dry-run` shows
the counts without saving. A catalog with more than 500,000 different words and word forms
in its names, aliases and categories is refused: search could not keep it ready.

## Telegram bot

Each client business gets its own Telegram bot. Customers write to it in a private chat.
The bot reads text and the captions of photos, files, videos, GIFs, audio and voice
messages. Stickers, voice notes without a caption and other non-text messages get a short
"please type your question" note in Uzbek, Russian or English. Photos or files sent as an
album without any caption get no reply. Groups, channels and edited messages are
ignored. Replies are sent as plain text without link previews, split if longer than
Telegram allows (at most 10 messages).

1. **Create a bot.** In Telegram, message [@BotFather](https://t.me/BotFather), send
   `/newbot` and follow the steps. Put the token in `business-ai/.env` as
   `TELEGRAM_BOT_TOKEN=...`. Never commit or share it.
2. **Test on your computer (polling).** No public address is needed:

   ```bash
   cd business-ai && python -m suniylash_ai.channels.telegram --mode polling
   ```

   Write to your bot. It answers `Bot ishlayapti ✅ Siz yozdingiz: <your text>`. Stop it
   with Ctrl+C. Polling removes any webhook the bot had. Use a test bot: while this runs,
   anyone who writes to the bot gets the echo.
3. **Run on a server (webhook).** The server needs a public HTTPS address on port 443,
   80, 88 or 8443 (a reverse proxy such as Caddy or nginx can forward to the app). Add to
   `business-ai/.env`:

   ```
   TELEGRAM_MODE=webhook
   PUBLIC_BASE_URL=https://bot.example.com
   # make the secret with: python -c "import secrets; print(secrets.token_urlsafe(32))"
   TELEGRAM_WEBHOOK_SECRET=<the generated secret>
   ```

   Then run `python -m suniylash_ai.channels.telegram --mode webhook --slug demo`. Once
   the server listens on `127.0.0.1:8080` (change with `--host` and `--port`), it calls
   `set_webhook`, so Telegram posts updates to `PUBLIC_BASE_URL/telegram/demo`. Each bot
   gets its own secret, derived from `TELEGRAM_WEBHOOK_SECRET`, which Telegram sends in
   the `X-Telegram-Bot-Api-Secret-Token` header. Requests without it get 401.
   `GET /healthz` is for uptime checks.

   - Run **one worker process**: the order of each chat's messages and the limits are
     kept in memory.
   - Make sure the proxy does **not log the `X-Telegram-Bot-Api-Secret-Token` header**.

**For developers:** a customer's `first_name` and `username` (in `Message.meta`) are
chosen by the customer. Treat them as untrusted text, never as instructions, and never
log them.

**Not done yet:** the bot only echoes and does not store messages. Task B7 connects it
to the real assistant and storage.
