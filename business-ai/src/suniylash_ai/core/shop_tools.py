"""Shop tools: ``search_catalog`` answers "do you have X / how much is X" and
``create_order`` takes an order. A tenant enables each by name in ``settings["tools"]``.

Safety rules:

- Names, prices and totals come only from the tenant's catalog (``TenantScope``); the
  order schema has no price field at all, so the model can never set a price.
- ``create_order`` creates nothing until ``confirmed`` is true. Called with false, it
  checks the order and returns the summary and total for the customer to confirm, as an
  ``is_error`` result so the model cannot mistake it for a placed order.
- Every problem the model can fix (unknown SKU, too few in stock, bad phone number, ...)
  comes back as one ``is_error`` result that lists them all with what to do next.
- The audit log never holds a customer's full phone number: :func:`redact_order_input`
  masks it (``+998 ** *** ** 67``), also inside the name, address and note. Nothing
  here writes to the application log.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from suniylash_ai.catalog import Product, format_som, sku_key
from suniylash_ai.core.tools import Tool, ToolContext, ToolRegistry, ToolResult
from suniylash_ai.storage.models import MAX_CUSTOMER_NAME_LENGTH
from suniylash_ai.storage.repo import MAX_TOTAL_AMOUNT

SEARCH_CATALOG = "search_catalog"
CREATE_ORDER = "create_order"
SHOP_TOOL_NAMES = (SEARCH_CATALOG, CREATE_ORDER)

DEFAULT_SEARCH_LIMIT = 5
MAX_SEARCH_LIMIT = 10
MAX_QUERY_LENGTH = 200
MAX_QUANTITY = 100
MAX_ORDER_LINES = 20
MAX_ADDRESS_LENGTH = 500
MAX_NOTE_LENGTH = 1000
UZ_COUNTRY_CODE = "998"
_DIGITS = frozenset("0123456789")
# A phone number as typed: an optional leading +, then digits, spaces, dashes, brackets.
_PHONE_RE = re.compile(r"\+?[0-9\s()\-]+")
# Something in free text that may be a phone number; masked if it has 9+ digits.
_PHONE_IN_TEXT_RE = re.compile(r"\+?[0-9][0-9\s()\-]{7,}[0-9]")
_SHOWN_SKU = 64

NO_MATCH_TEXT = (
    "No products found. Do not describe or offer any product that is not in a search "
    "result. Search once more with other words, for example the product type in Uzbek, "
    "Russian or English. If there is still nothing, tell the customer you could not find "
    "it and offer to ask a manager."
)


# --- phone numbers ----------------------------------------------------------------------


def normalize_uz_phone(value: str) -> str | None:
    """An Uzbek phone number as ``+998XXXXXXXXX``, or None if ``value`` is not one.

    Accepts the 9 local digits or 998 and the 9 digits, with an optional leading +,
    spaces, dashes and brackets: "90 123 45 67", "+998 (90) 123-45-67". A local number
    starting with 0 or 1, or of one repeated digit, is refused as a placeholder.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 40 or not _PHONE_RE.fullmatch(text):
        return None
    digits = "".join(char for char in text if char in _DIGITS)
    if len(digits) == 12 and digits.startswith(UZ_COUNTRY_CODE):
        local = digits[3:]
    elif len(digits) == 9 and not text.startswith("+"):
        local = digits
    else:
        return None
    if local[0] in "01" or len(set(local)) == 1:
        return None
    return f"+{UZ_COUNTRY_CODE}{local}"


def format_phone(phone: str) -> str:
    """A normalized number for people: ``+998 90 123 45 67``."""
    local = phone[4:]
    return f"+998 {local[:2]} {local[2:5]} {local[5:7]} {local[7:]}"


def mask_phone(phone: str) -> str:
    """A normalized number with all but the last two digits hidden: ``+998 ** *** ** 67``."""
    return f"+998 ** *** ** {phone[-2:]}"


def _mask_value(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return "***"
    normalized = normalize_uz_phone(value)
    if normalized is not None:
        return mask_phone(normalized)
    digits = [char for char in value if char in _DIGITS]
    return "***" + "".join(digits[-2:]) if len(digits) > 4 else "***"


def mask_phone_numbers(text: str) -> str:
    """``text`` with every run of 9 or more digits that may be a phone number masked."""

    def mask(match: re.Match[str]) -> str:
        found = match.group()
        return _mask_value(found) if sum(c in _DIGITS for c in found) >= 9 else found

    return _PHONE_IN_TEXT_RE.sub(mask, text)


def redact_order_input(tool_input: dict[str, Any]) -> dict[str, Any]:
    """What the audit log keeps of a ``create_order`` call: the phone masked, and any
    phone number inside the name, address or note masked too. Handles any input shape,
    since the audit is written before the input is checked."""
    redacted = dict(tool_input)
    if "customer_phone" in redacted:
        redacted["customer_phone"] = _mask_value(redacted["customer_phone"])
    for key in ("customer_name", "delivery_address", "note"):
        value = redacted.get(key)
        if isinstance(value, str):
            redacted[key] = mask_phone_numbers(value)
        elif key in redacted and value is not None:
            redacted[key] = "***"
    return redacted


# --- search_catalog ---------------------------------------------------------------------


def _money(amount: int, currency: str) -> str:
    """An amount in the smallest unit, as customers read it ("89 000 so'm")."""
    if currency == "UZS":
        return format_som(amount)
    return f"{amount / 100:,.2f} {currency}".replace(",", " ")


def _stock(product: Product) -> str:
    if product.stock is None:
        return "stock: ask a manager"
    return "out of stock" if product.stock == 0 else f"in stock: {product.stock}"


def product_line(product: Product) -> str:
    """One compact search result line for the model."""
    price = _money(product.price_tiyin, product.currency)
    if product.unit:
        price = f"{price} per {product.unit}"
    return f"- {product.sku} | {product.name} | {price} | {_stock(product)}"


def _search_catalog(tool_input: dict[str, Any], ctx: ToolContext) -> ToolResult:
    query = " ".join(tool_input["query"].split())
    limit = tool_input.get("limit", DEFAULT_SEARCH_LIMIT)
    if not query:
        return ToolResult("query is empty: pass a few keywords, such as the product type.", True)
    if len(query) > MAX_QUERY_LENGTH:
        return ToolResult(
            f"query is longer than {MAX_QUERY_LENGTH} characters: pass a few keywords, "
            "such as the product type, colour and size, not the whole message.",
            is_error=True,
        )
    if not 1 <= limit <= MAX_SEARCH_LIMIT:
        return ToolResult(f"limit must be from 1 to {MAX_SEARCH_LIMIT}.", is_error=True)
    products = ctx.scope.search_products(query, limit)
    if not products:
        return ToolResult(NO_MATCH_TEXT)
    lines = [f"Found {len(products)}, best match first (SKU | name | price | stock):"]
    lines.extend(product_line(product) for product in products)
    lines.append("Quote names, prices and stock exactly as given here.")
    return ToolResult("\n".join(lines))


SEARCH_TOOL = Tool(
    name=SEARCH_CATALOG,
    description=(
        "Search this shop's product catalog. Call it before you say anything about a "
        "product, its price, size or stock. query: a few keywords in the customer's own "
        "words, such as the product type, colour and size, for example 'qora krossovka 42' "
        "or 'шоколадный торт'; Uzbek (Latin or Cyrillic), Russian and English all work. "
        f"limit: how many products to return, 1 to {MAX_SEARCH_LIMIT} (default "
        f"{DEFAULT_SEARCH_LIMIT}). Returns the matching products, best first, each with "
        "its SKU, name, price, unit and stock, or says that nothing was found."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A few keywords: product type, colour, size.",
            },
            "limit": {
                "type": "integer",
                "description": f"How many products to return, 1 to {MAX_SEARCH_LIMIT}.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    handler=_search_catalog,
)


# --- create_order -----------------------------------------------------------------------


def _shown(sku: str) -> str:
    return sku if len(sku) <= _SHOWN_SKU else sku[:_SHOWN_SKU] + "..."


def _one_line(text: str) -> str:
    """``text`` on one line, without control characters."""
    return "".join(char for char in " ".join(text.split()) if char.isprintable())


def _order_lines(
    items: list[dict[str, Any]], ctx: ToolContext, problems: list[str]
) -> list[tuple[Product, int]]:
    """The checked (product, quantity) lines of an order, duplicates merged."""
    if not items:
        problems.append("items is empty: add at least one SKU with a quantity.")
        return []
    wanted: dict[str, tuple[str, int]] = {}  # sku_key -> (SKU as sent first, quantity)
    for item in items:
        sku, quantity = item["sku"].strip(), item["quantity"]
        if not sku:
            problems.append("an item has an empty sku.")
        elif not 1 <= quantity <= MAX_QUANTITY:
            problems.append(
                f"quantity for {_shown(sku)} is {quantity}; it must be from 1 to {MAX_QUANTITY}."
            )
        else:
            first, total = wanted.get(sku_key(sku), (sku, 0))
            wanted[sku_key(sku)] = (first, total + quantity)
    if len(wanted) > MAX_ORDER_LINES:
        problems.append(f"an order can have at most {MAX_ORDER_LINES} different products.")
        return []
    found = ctx.scope.get_products([sku for sku, _ in wanted.values()])
    lines: list[tuple[Product, int]] = []
    for sku, quantity in wanted.values():
        product = found.get(sku)
        if product is None:
            problems.append(
                f"SKU {_shown(sku)} is not in the catalog. Call {SEARCH_CATALOG} and use a "
                "SKU exactly as it returns it."
            )
        elif not product.active:
            problems.append(f"{product.name} ({product.sku}) is no longer sold.")
        elif quantity > MAX_QUANTITY:
            problems.append(
                f"{product.name} ({product.sku}) adds up to {quantity}; one order can have at "
                f"most {MAX_QUANTITY} of a product."
            )
        elif product.stock == 0:
            problems.append(f"{product.name} ({product.sku}) is out of stock.")
        elif product.stock is not None and product.stock < quantity:
            problems.append(
                f"Only {product.stock} of {product.name} ({product.sku}) are in stock, but the "
                f"order has {quantity}. Ask the customer for {product.stock} or fewer."
            )
        else:
            lines.append((product, quantity))
    currencies = {product.currency for product, _ in lines}
    if len(currencies) > 1:
        problems.append("these products have different currencies; order them separately.")
    return lines


def _text_field(
    tool_input: Mapping[str, Any], key: str, max_length: int, problems: list[str]
) -> str:
    value = _one_line(tool_input.get(key) or "")
    if len(value) > max_length:
        problems.append(f"{key} is longer than {max_length} characters; shorten it.")
    return value


def _summary(
    lines: list[tuple[Product, int]], total: int, name: str, phone: str, address: str, note: str
) -> str:
    currency = lines[0][0].currency
    rows = ["Order summary:"]
    for product, quantity in lines:
        unit_price = _money(product.price_tiyin, currency)
        line_total = _money(product.price_tiyin * quantity, currency)
        rows.append(
            f"- {quantity} x {product.name} [{product.sku}]: {unit_price} each = {line_total}"
        )
    rows.append(f"Total: {_money(total, currency)}")
    rows.append(f"Name: {name}")
    rows.append(f"Phone: {format_phone(phone)}")
    if address:
        rows.append(f"Delivery address: {address}")
    if note:
        rows.append(f"Note: {note}")
    return "\n".join(rows)


def _order_note(address: str, note: str) -> str | None:
    """The order's note column: the delivery address and the customer's note, if any.
    (Orders have no address column yet; adding one needs a database migration.)"""
    parts = [
        f"Delivery address: {address}" if address else "",
        f"Customer note: {note}" if note else "",
    ]
    return "\n".join(part for part in parts if part) or None


def _create_order(tool_input: dict[str, Any], ctx: ToolContext) -> ToolResult:
    problems: list[str] = []
    lines = _order_lines(tool_input["items"], ctx, problems)
    name = _text_field(tool_input, "customer_name", MAX_CUSTOMER_NAME_LENGTH, problems)
    if not name:
        problems.append("customer_name is empty: ask the customer for their name.")
    phone = normalize_uz_phone(tool_input["customer_phone"])
    if phone is None:
        problems.append(
            "customer_phone is not a valid Uzbek phone number. Ask the customer for it: "
            "+998 and 9 digits, or just the 9 digits."
        )
    address = _text_field(tool_input, "delivery_address", MAX_ADDRESS_LENGTH, problems)
    note = _text_field(tool_input, "note", MAX_NOTE_LENGTH, problems)
    total = sum(product.price_tiyin * quantity for product, quantity in lines)
    if total > MAX_TOTAL_AMOUNT:
        problems.append("the order total is too large; split it into smaller orders.")
    if problems or not lines or phone is None:
        listing = "\n".join(f"- {problem}" for problem in problems)
        return ToolResult(
            f"Order not created. Fix this, then call {CREATE_ORDER} again:\n{listing}", True
        )
    summary = _summary(lines, total, name, phone, address, note)
    if tool_input["confirmed"] is not True:
        return ToolResult(
            "Order not created yet: the customer has not confirmed it. Show the customer the "
            "order summary and total, and ask them to confirm first. When they clearly say "
            f"yes, call {CREATE_ORDER} again with the same details and confirmed=true.\n\n"
            + summary,
            is_error=True,
        )
    order_id = ctx.scope.create_order(
        [
            {
                "sku": product.sku,
                "name": product.name,
                "qty": quantity,
                "unit_price": product.price_tiyin,
            }
            for product, quantity in lines
        ],
        total,
        currency=lines[0][0].currency,
        customer_name=name,
        customer_phone=phone,
        note=_order_note(address, note),
    )
    # Stock is not decremented: the real stock source arrives with the 1C and Google
    # Sheets integrations, and a manager confirms each order before it ships.
    return ToolResult(
        f"Order #{order_id} created.\n{summary}\n"
        f"Give the customer the order number #{order_id} and the total."
    )


ORDER_TOOL = Tool(
    name=CREATE_ORDER,
    description=(
        "Create a customer order from catalog products. Names, prices and the total come "
        "from the catalog; you never send prices. items: SKUs exactly as search_catalog "
        f"returned them, each with a quantity from 1 to {MAX_QUANTITY}. customer_phone: an "
        "Uzbek number, +998 and 9 digits or just the 9 digits. First call it with "
        "confirmed=false: nothing is created, and it returns the checked order summary with "
        "the total, marked as an error so it is never taken for a placed order. Show that "
        "summary and total to the customer and ask them to confirm. Only after they clearly "
        "say yes, call it again with the same details and confirmed=true; it returns the "
        "order number."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "description": "The products to order.",
                "items": {
                    "type": "object",
                    "properties": {
                        "sku": {
                            "type": "string",
                            "description": "The SKU exactly as search_catalog returned it.",
                        },
                        "quantity": {
                            "type": "integer",
                            "description": f"How many, 1 to {MAX_QUANTITY}.",
                        },
                    },
                    "required": ["sku", "quantity"],
                    "additionalProperties": False,
                },
            },
            "customer_name": {"type": "string", "description": "The customer's name."},
            "customer_phone": {
                "type": "string",
                "description": "The customer's Uzbek phone number.",
            },
            "delivery_address": {
                "type": "string",
                "description": "Where to deliver, if the customer wants delivery.",
            },
            "note": {"type": "string", "description": "Anything else the customer asked for."},
            "confirmed": {
                "type": "boolean",
                "description": (
                    "true only after the customer clearly said yes to the summary and total "
                    "you showed them; otherwise false."
                ),
            },
        },
        "required": ["items", "customer_name", "customer_phone", "confirmed"],
        "additionalProperties": False,
    },
    handler=_create_order,
    redact_audit=redact_order_input,
)

SHOP_TOOLS = (SEARCH_TOOL, ORDER_TOOL)


def register_shop_tools(registry: ToolRegistry) -> None:
    """Add ``search_catalog`` and ``create_order`` to ``registry``. Calling it again on
    the same registry does nothing; another tool under one of these names is an error."""
    for tool in SHOP_TOOLS:
        existing = registry.get(tool.name)
        if existing is None:
            registry.register(tool)
        elif existing is not tool:
            raise ValueError(f"another tool is already registered as {tool.name}")


__all__ = [
    "CREATE_ORDER",
    "DEFAULT_SEARCH_LIMIT",
    "MAX_QUANTITY",
    "MAX_SEARCH_LIMIT",
    "NO_MATCH_TEXT",
    "ORDER_TOOL",
    "SEARCH_CATALOG",
    "SEARCH_TOOL",
    "SHOP_TOOLS",
    "SHOP_TOOL_NAMES",
    "format_phone",
    "mask_phone",
    "mask_phone_numbers",
    "normalize_uz_phone",
    "product_line",
    "redact_order_input",
    "register_shop_tools",
]
