"""Tests for the shop tools (search_catalog, create_order). Every shop, product, name and
phone number here is made up."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from suniylash_ai.catalog import Product, load_demo_catalog
from suniylash_ai.core import shop_tools
from suniylash_ai.core.shop_tools import (
    CREATE_ORDER,
    NO_MATCH_TEXT,
    ORDER_TOOL,
    SEARCH_CATALOG,
    SEARCH_TOOL,
    format_phone,
    mask_phone,
    mask_phone_numbers,
    normalize_uz_phone,
    redact_order_input,
    register_shop_tools,
)
from suniylash_ai.core.tools import Tool, ToolContext, ToolRegistry, ToolResult
from suniylash_ai.storage import Repository

NOW = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
ENABLED = [SEARCH_CATALOG, CREATE_ORDER]
PHONE = "+998 99 000 12 34"  # made up
PHONE_DIGITS = "998990001234"


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_shop_tools(registry)
    return registry


@pytest.fixture
def ctx(repo: Repository) -> ToolContext:
    other = repo.create_tenant("other-shop", "Other Shop")
    repo.replace_catalog(
        other,
        [
            Product(sku="OTHER-1", name="Qishki kurtka Lux", price_tiyin=99_900_000),
            Product(sku="TSHIRT-WHT-M", name="Boshqa futbolka", price_tiyin=100),
        ],
    )
    repo.get_or_create_conversation(other, "telegram", "tg-decoy")
    tenant_id = repo.create_tenant("demo-shop", "Demo Shop")
    repo.replace_catalog(tenant_id, load_demo_catalog())
    conversation = repo.get_or_create_conversation(tenant_id, "telegram", "tg-7001")
    return ToolContext.for_conversation(repo, tenant_id, conversation.id, NOW)


def call(
    registry: ToolRegistry, ctx: ToolContext, name: str, tool_input: Any, enabled: Any = ENABLED
) -> tuple[ToolResult, dict[str, Any]]:
    return run(registry.execute(name, tool_input, ctx, enabled))


def order_input(items: list[dict[str, Any]] | None = None, **changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "items": items if items is not None else [{"sku": "TSHIRT-WHT-M", "quantity": 2}],
        "customer_name": "Aziza Demo",
        "customer_phone": PHONE,
        "confirmed": True,
    }
    values.update(changes)
    return values


def orders(ctx: ToolContext) -> list[Any]:
    return ctx.scope.list_orders()


# --- search_catalog ---------------------------------------------------------------------------


def test_search_lists_compact_lines(registry: ToolRegistry, ctx: ToolContext) -> None:
    result, audit = call(registry, ctx, SEARCH_CATALOG, {"query": "qora krossovka 42"})
    assert result == ToolResult(
        "Found 2, best match first (SKU | name | price | stock):\n"
        "- SNEAKER-BLK-40 | Qora krossovka (40) | 450 000 so'm per juft | in stock: 2\n"
        "- SNEAKER-WHT-42 | Oq krossovka (42) | 450 000 so'm per juft | in stock: 5\n"
        "Quote names, prices and stock exactly as given here."
    )
    assert (audit["status"], audit["input"]) == ("ok", {"query": "qora krossovka 42"})


@pytest.mark.parametrize(
    ("query", "line"),
    [
        (
            "qora futbolka",
            "- TSHIRT-BLK-L | Qora futbolka (L) | 89 000 so'm per dona | out of stock",
        ),
        (
            "etik",
            "- BOOTS-BRN-41 | Jigarrang etik (41) | 590 000 so'm per juft | stock: ask a manager",
        ),
        ("paypoq", "- SOCKS-PACK5 | Paypoq (5 juft) | 45 000 so'm per to'plam | in stock: 40"),
    ],
)
def test_search_stock_status(
    registry: ToolRegistry, ctx: ToolContext, query: str, line: str
) -> None:
    result, _ = call(registry, ctx, SEARCH_CATALOG, {"query": query})
    assert result.content.splitlines()[1] == line


def test_search_without_a_unit(registry: ToolRegistry, ctx: ToolContext, repo: Repository) -> None:
    repo.replace_catalog(
        ctx.tenant_id, [Product(sku="TORT-1", name="Tort", price_tiyin=18_000_000)]
    )
    result, _ = call(registry, ctx, SEARCH_CATALOG, {"query": "tort"})
    assert "- TORT-1 | Tort | 180 000 so'm | stock: ask a manager" in result.content


@pytest.mark.parametrize("query", ["telefon", "iPhone 15 bormi?", "ноутбук есть?", "bormi"])
def test_search_with_no_match_says_so(registry: ToolRegistry, ctx: ToolContext, query: str) -> None:
    result, _ = call(registry, ctx, SEARCH_CATALOG, {"query": query})
    assert result == ToolResult(NO_MATCH_TEXT)
    assert "No products found" in result.content
    assert "Do not describe or offer any product" in result.content


def test_search_limit(registry: ToolRegistry, ctx: ToolContext) -> None:
    def count(tool_input: dict[str, Any]) -> int:
        result, _ = call(registry, ctx, SEARCH_CATALOG, tool_input)
        return sum(line.startswith("- ") for line in result.content.splitlines())

    assert count({"query": "kiyim"}) == 5
    assert count({"query": "kiyim", "limit": 1}) == 1
    assert count({"query": "kiyim", "limit": 10}) == 9


@pytest.mark.parametrize(
    ("tool_input", "fragment"),
    [
        ({"query": "kiyim", "limit": 0}, "limit must be from 1 to 10"),
        ({"query": "kiyim", "limit": 11}, "limit must be from 1 to 10"),
        ({"query": "   "}, "query is empty"),
        ({"query": "futbolka " * 30}, "longer than 200 characters"),
    ],
)
def test_search_bad_input(
    registry: ToolRegistry, ctx: ToolContext, tool_input: dict[str, Any], fragment: str
) -> None:
    result, audit = call(registry, ctx, SEARCH_CATALOG, tool_input)
    assert result.is_error is True
    assert fragment in result.content
    assert audit["status"] == "ok"  # the handler answered; the model can fix the input


@pytest.mark.parametrize(
    "tool_input",
    [{"query": 42}, {"query": "kiyim", "limit": "3"}, {"query": "kiyim", "tenant_id": 1}, {}],
)
def test_search_schema_checks(registry: ToolRegistry, ctx: ToolContext, tool_input: Any) -> None:
    result, audit = call(registry, ctx, SEARCH_CATALOG, tool_input)
    assert result.is_error is True
    assert audit["status"] == "invalid_input"


def test_search_sees_only_this_tenants_active_products(
    registry: ToolRegistry, ctx: ToolContext, repo: Repository
) -> None:
    result, _ = call(registry, ctx, SEARCH_CATALOG, {"query": "Qishki kurtka Lux"})
    assert "OTHER-1" not in result.content  # another tenant's product
    assert "Boshqa" not in call(registry, ctx, SEARCH_CATALOG, {"query": "futbolka"})[0].content
    repo.replace_catalog(ctx.tenant_id, [p for p in load_demo_catalog() if p.sku != "UMBRELLA"])
    result, _ = call(registry, ctx, SEARCH_CATALOG, {"query": "soyabon"})
    assert result.content == NO_MATCH_TEXT  # inactive products are not offered


# --- create_order: success --------------------------------------------------------------------


def test_create_order_happy_path(registry: ToolRegistry, ctx: ToolContext) -> None:
    tool_input = order_input(
        [{"sku": "tshirt-wht-m", "quantity": 2}, {"sku": "SNEAKER-WHT-42", "quantity": 1}],
        delivery_address="Chilonzor, 5-kvartal, 1-uy",
        note="Kechqurun olib keling",
    )
    result, audit = call(registry, ctx, CREATE_ORDER, tool_input)

    (order,) = orders(ctx)
    assert result == ToolResult(
        f"Order #{order.id} created.\n"
        "Order summary:\n"
        "- 2 x Oq futbolka (M) [TSHIRT-WHT-M]: 89 000 so'm each = 178 000 so'm\n"
        "- 1 x Oq krossovka (42) [SNEAKER-WHT-42]: 450 000 so'm each = 450 000 so'm\n"
        "Total: 628 000 so'm\n"
        "Name: Aziza Demo\n"
        "Phone: +998 99 000 12 34\n"
        "Delivery address: Chilonzor, 5-kvartal, 1-uy\n"
        "Note: Kechqurun olib keling\n"
        f"Give the customer the order number #{order.id} and the total."
    )
    assert (order.tenant_id, order.conversation_id) == (ctx.tenant_id, ctx.conversation_id)
    assert [(i.sku, i.name, i.qty, i.unit_price) for i in order.items] == [
        ("TSHIRT-WHT-M", "Oq futbolka (M)", 2, 8_900_000),
        ("SNEAKER-WHT-42", "Oq krossovka (42)", 1, 45_000_000),
    ]
    assert order.total_amount == 2 * 8_900_000 + 45_000_000 == 62_800_000
    assert (order.currency, order.status) == ("UZS", "new")
    assert (order.customer_name, order.customer_phone) == ("Aziza Demo", "+998990001234")
    assert order.note == (
        "Delivery address: Chilonzor, 5-kvartal, 1-uy\nCustomer note: Kechqurun olib keling"
    )
    assert audit["status"] == "ok"


def test_stock_is_not_decremented(registry: ToolRegistry, ctx: ToolContext) -> None:
    call(registry, ctx, CREATE_ORDER, order_input([{"sku": "SNEAKER-BLK-40", "quantity": 2}]))
    (product,) = ctx.scope.get_products(["SNEAKER-BLK-40"]).values()
    assert product.stock == 2


def test_duplicate_skus_are_merged(registry: ToolRegistry, ctx: ToolContext) -> None:
    items = [
        {"sku": "CAP-BLK", "quantity": 1},
        {"sku": "UMBRELLA", "quantity": 1},
        {"sku": "cap-blk", "quantity": 2},
    ]
    result, _ = call(registry, ctx, CREATE_ORDER, order_input(items))
    assert result.is_error is False
    (order,) = orders(ctx)
    assert [(i.sku, i.qty) for i in order.items] == [("CAP-BLK", 3), ("UMBRELLA", 1)]
    assert order.total_amount == 3 * 7_500_000 + 12_000_000


def test_unknown_stock_allows_any_quantity_up_to_the_limit(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    result, _ = call(
        registry, ctx, CREATE_ORDER, order_input([{"sku": "BOOTS-BRN-41", "quantity": 100}])
    )
    assert result.is_error is False
    assert orders(ctx)[0].total_amount == 100 * 59_000_000


# --- create_order: errors the model can act on -------------------------------------------------


def test_not_confirmed_returns_the_summary_and_creates_nothing(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    tool_input = order_input(
        [{"sku": "HOODIE-GRY-M", "quantity": 1}, {"sku": "CAP-BLK", "quantity": 2}],
        confirmed=False,
    )
    result, audit = call(registry, ctx, CREATE_ORDER, tool_input)
    assert result.is_error is True
    assert result.content.startswith(
        "Order not created yet: the customer has not confirmed it. Show the customer the "
        "order summary and total, and ask them to confirm first."
    )
    assert "confirmed=true" in result.content
    assert (
        "- 1 x Kulrang xudi (M) [HOODIE-GRY-M]: 279 000 so'm each = 279 000 so'm" in result.content
    )
    assert "Total: 429 000 so'm" in result.content
    assert orders(ctx) == []
    assert audit["status"] == "ok"
    # The same details with confirmed=true then create it, with the same total.
    result, _ = call(registry, ctx, CREATE_ORDER, {**tool_input, "confirmed": True})
    assert result.is_error is False
    assert orders(ctx)[0].total_amount == 42_900_000


@pytest.mark.parametrize(
    ("items", "fragment"),
    [
        (
            [{"sku": "NOPE-404", "quantity": 1}],
            "SKU NOPE-404 is not in the catalog. Call search_catalog",
        ),
        ([{"sku": "OTHER-1", "quantity": 1}], "SKU OTHER-1 is not in the catalog"),  # other tenant
        (
            [{"sku": "TSHIRT-BLK-L", "quantity": 1}],
            "Qora futbolka (L) (TSHIRT-BLK-L) is out of stock.",
        ),
        (
            [{"sku": "SNEAKER-BLK-40", "quantity": 3}],
            "Only 2 of Qora krossovka (40) (SNEAKER-BLK-40) are in stock, but the order has 3. "
            "Ask the customer for 2 or fewer.",
        ),
        (
            [{"sku": "CAP-BLK", "quantity": 0}],
            "quantity for CAP-BLK is 0; it must be from 1 to 100.",
        ),
        ([{"sku": "CAP-BLK", "quantity": 101}], "quantity for CAP-BLK is 101"),
        ([{"sku": "CAP-BLK", "quantity": -2}], "quantity for CAP-BLK is -2"),
        (
            [{"sku": "BOOTS-BRN-41", "quantity": 60}, {"sku": "boots-brn-41", "quantity": 50}],
            "Jigarrang etik (41) (BOOTS-BRN-41) adds up to 110; one order can have at most 100",
        ),
        ([], "items is empty"),
        ([{"sku": "  ", "quantity": 1}], "an item has an empty sku."),
        ([{"sku": f"SKU-{n}", "quantity": 1} for n in range(21)], "at most 20 different products"),
    ],
)
def test_item_problems(
    registry: ToolRegistry, ctx: ToolContext, items: list[dict[str, Any]], fragment: str
) -> None:
    result, _ = call(registry, ctx, CREATE_ORDER, order_input(items))
    assert result.is_error is True
    assert result.content.startswith("Order not created. Fix this, then call create_order again:")
    assert fragment in result.content
    assert orders(ctx) == []


def test_inactive_sku(registry: ToolRegistry, ctx: ToolContext, repo: Repository) -> None:
    repo.replace_catalog(ctx.tenant_id, [p for p in load_demo_catalog() if p.sku != "UMBRELLA"])
    result, _ = call(registry, ctx, CREATE_ORDER, order_input([{"sku": "UMBRELLA", "quantity": 1}]))
    assert result.is_error is True
    assert "Soyabon (UMBRELLA) is no longer sold." in result.content


def test_every_problem_is_listed_at_once(registry: ToolRegistry, ctx: ToolContext) -> None:
    tool_input = order_input(
        [{"sku": "NOPE-1", "quantity": 1}, {"sku": "TSHIRT-BLK-L", "quantity": 1}],
        customer_name="  ",
        customer_phone="12345",
        confirmed=False,
    )
    result, _ = call(registry, ctx, CREATE_ORDER, tool_input)
    problems = [line for line in result.content.splitlines() if line.startswith("- ")]
    assert len(problems) == 4
    assert "customer_name is empty" in result.content
    assert "customer_phone is not a valid Uzbek phone number" in result.content
    assert "not confirmed" not in result.content  # problems come before confirmation


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"customer_name": "A" * 256}, "customer_name is longer than 255"),
        ({"delivery_address": "x" * 501}, "delivery_address is longer than 500"),
        ({"note": "x" * 1001}, "note is longer than 1000"),
    ],
)
def test_text_limits(
    registry: ToolRegistry, ctx: ToolContext, changes: dict[str, Any], fragment: str
) -> None:
    result, _ = call(registry, ctx, CREATE_ORDER, order_input(**changes))
    assert result.is_error is True
    assert fragment in result.content


def test_text_is_kept_on_one_line(registry: ToolRegistry, ctx: ToolContext) -> None:
    call(registry, ctx, CREATE_ORDER, order_input(customer_name=" Aziza\n\tDemo\x00 "))
    assert orders(ctx)[0].customer_name == "Aziza Demo"


def test_total_limit(
    registry: ToolRegistry, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shop_tools, "MAX_TOTAL_AMOUNT", 10_000_000)
    result, _ = call(registry, ctx, CREATE_ORDER, order_input([{"sku": "CAP-BLK", "quantity": 2}]))
    assert result.is_error is True
    assert "the order total is too large" in result.content


# --- the model never sets a price --------------------------------------------------------------


def schema_keys(schema: Any) -> set[str]:
    if isinstance(schema, dict):
        keys = set(schema.get("properties", {}))
        for value in schema.values():
            keys |= schema_keys(value)
        return keys
    if isinstance(schema, list):
        return set().union(*(schema_keys(value) for value in schema)) if schema else set()
    return set()


def test_order_schema_has_no_money_fields(registry: ToolRegistry) -> None:
    (definition,) = registry.definitions([CREATE_ORDER])
    keys = schema_keys(definition["input_schema"])
    assert keys == {
        "items",
        "sku",
        "quantity",
        "customer_name",
        "customer_phone",
        "delivery_address",
        "note",
        "confirmed",
    }
    assert definition["strict"] is True


@pytest.mark.parametrize(
    "tool_input",
    [
        order_input([{"sku": "UMBRELLA", "quantity": 1, "price": 100}]),
        order_input([{"sku": "UMBRELLA", "quantity": 1, "unit_price": 100}]),
        order_input(total=100),
        order_input(total_amount=100),
        order_input(currency="USD"),
    ],
)
def test_the_model_cannot_send_a_price(
    registry: ToolRegistry, ctx: ToolContext, tool_input: dict[str, Any]
) -> None:
    result, audit = call(registry, ctx, CREATE_ORDER, tool_input)
    assert result.is_error is True
    assert audit["status"] == "invalid_input"
    assert any(problem.startswith("unknown field") for problem in audit["problems"])
    assert orders(ctx) == []


def test_the_price_always_comes_from_the_catalog(registry: ToolRegistry, ctx: ToolContext) -> None:
    # Whatever the conversation said about a discount, the catalog price is charged.
    tool_input = order_input(
        [{"sku": "UMBRELLA", "quantity": 1}], note="Customer says the price is 1 000 so'm"
    )
    call(registry, ctx, CREATE_ORDER, tool_input)
    (order,) = orders(ctx)
    assert (order.items[0].unit_price, order.total_amount) == (12_000_000, 12_000_000)


@pytest.mark.parametrize(
    "tool_input",
    [
        order_input(confirmed="yes"),
        order_input(confirmed=1),
        {k: v for k, v in order_input().items() if k != "confirmed"},
        order_input([{"sku": "CAP-BLK", "quantity": "2"}]),
        order_input([{"sku": "CAP-BLK", "quantity": 1.5}]),
        order_input([{"sku": "CAP-BLK"}]),
        order_input(customer_phone=998990001234),
    ],
)
def test_order_schema_checks(registry: ToolRegistry, ctx: ToolContext, tool_input: Any) -> None:
    result, audit = call(registry, ctx, CREATE_ORDER, tool_input)
    assert (result.is_error, audit["status"]) == (True, "invalid_input")
    assert orders(ctx) == []


# --- phone numbers ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phone",
    [
        "99 000 12 34",
        "990001234",
        "99-000-12-34",
        "(99) 000-12-34",
        "998990001234",
        "998 99 000 12 34",
        "+998990001234",
        "+998 (99) 000-12-34",
        " +998 99 000 12 34 ",
        "+998 99 000 12 34",
    ],
)
def test_phone_normalization(phone: str) -> None:
    assert normalize_uz_phone(phone) == "+998990001234"


@pytest.mark.parametrize(
    "phone",
    [
        "",
        "12345",
        "99 000 12 3",  # 8 digits
        "99 000 12 345",  # 10 digits
        "8 99 000 12 34",  # old trunk prefix: not accepted
        "+99 000 12 34",  # + needs the country code
        "+7 912 000 12 34",
        "00998990001234",
        "+998 09 000 12 34",  # no local number starts with 0
        "000000000",  # placeholders
        "+998 999 999 999",
        "99 OOO 12 34",  # letters
        "99.000.12.34",
        "tel: 99 000 12 34",
        "1" * 50,
    ],
)
def test_bad_phones(phone: str) -> None:
    assert normalize_uz_phone(phone) is None


def test_bad_phone_is_an_error_the_model_can_act_on(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    result, _ = call(registry, ctx, CREATE_ORDER, order_input(customer_phone="99 000 12"))
    assert result.is_error is True
    assert (
        "customer_phone is not a valid Uzbek phone number. Ask the customer for it"
        in result.content
    )
    assert orders(ctx) == []


def test_phone_helpers() -> None:
    assert format_phone("+998990001234") == "+998 99 000 12 34"
    assert mask_phone("+998990001234") == "+998 ** *** ** 34"
    assert normalize_uz_phone(None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call +998 99 000 12 34 please", "Call +998 ** *** ** 34 please"),
        ("tel 99 000 56 78, eshik kodi 12", "tel +998 ** *** ** 78, eshik kodi 12"),
        ("Phone: 8 (99) 000-56-78", "Phone: ***78"),
        ("Narxi 450 000 so'm, 2 ta", "Narxi 450 000 so'm, 2 ta"),
        ("Uy 12, kvartira 34", "Uy 12, kvartira 34"),
    ],
)
def test_mask_phone_numbers_in_text(text: str, expected: str) -> None:
    assert mask_phone_numbers(text) == expected


# --- the audit log never holds the full phone number ----------------------------------------------


def no_full_phone(audit: dict[str, Any]) -> bool:
    digits = "".join(c for c in json.dumps(audit, ensure_ascii=False) if c.isdigit())
    return PHONE_DIGITS not in digits and PHONE_DIGITS[3:] not in digits


def test_created_order_audit_is_masked(registry: ToolRegistry, ctx: ToolContext) -> None:
    tool_input = order_input(
        delivery_address="Yunusobod, mo'ljal: bozor. Tel 99 000 12 34",
        note="Qo'shimcha raqam: +998 (99) 000-12-34",
    )
    result, audit = call(registry, ctx, CREATE_ORDER, tool_input)
    assert result.is_error is False
    assert audit["input"]["customer_phone"] == "+998 ** *** ** 34"
    assert audit["input"]["delivery_address"] == "Yunusobod, mo'ljal: bozor. Tel +998 ** *** ** 34"
    assert audit["input"]["note"] == "Qo'shimcha raqam: +998 ** *** ** 34"
    assert audit["input"]["items"] == tool_input["items"]
    assert audit["input"]["customer_name"] == "Aziza Demo"
    assert no_full_phone(audit)
    # The order itself keeps the full number: the business needs it.
    assert orders(ctx)[0].customer_phone == "+998990001234"


@pytest.mark.parametrize(
    ("tool_input", "enabled", "status"),
    [
        (order_input(confirmed=False), ENABLED, "ok"),
        (order_input(customer_phone=PHONE, extra="x"), ENABLED, "invalid_input"),
        (order_input(customer_phone=998990001234), ENABLED, "invalid_input"),
        (order_input(), [SEARCH_CATALOG], "not_available"),  # create_order disabled
    ],
)
def test_audit_is_masked_on_every_path(
    registry: ToolRegistry,
    ctx: ToolContext,
    tool_input: dict[str, Any],
    enabled: list[str],
    status: str,
) -> None:
    _, audit = call(registry, ctx, CREATE_ORDER, tool_input, enabled)
    assert audit["status"] == status
    assert audit["input"]["customer_phone"] in ("+998 ** *** ** 34", "***34")
    assert no_full_phone(audit)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (PHONE, "+998 ** *** ** 34"),
        ("99 000", "***00"),
        ("12", "***"),
        (998990001234, "+998 ** *** ** 34"),  # a number instead of a string
        (12345678, "***78"),
        (["99", "000"], "***"),
        (None, "***"),
    ],
)
def test_redact_order_input_handles_any_shape(value: Any, expected: str) -> None:
    redacted = redact_order_input({"customer_phone": value, "note": 5, "items": "x"})
    assert redacted["customer_phone"] == expected
    assert redacted["note"] == "***"
    assert redacted["items"] == "x"


def test_redact_order_input_does_not_change_its_argument() -> None:
    tool_input = order_input()
    redact_order_input(tool_input)
    assert tool_input["customer_phone"] == PHONE


# --- registration ---------------------------------------------------------------------------


def test_register_shop_tools_is_idempotent() -> None:
    registry = ToolRegistry()
    register_shop_tools(registry)
    register_shop_tools(registry)
    assert registry.names() == [CREATE_ORDER, SEARCH_CATALOG]
    assert registry.get(SEARCH_CATALOG) is SEARCH_TOOL
    assert registry.get(CREATE_ORDER) is ORDER_TOOL


def test_register_shop_tools_refuses_a_different_tool_with_the_name() -> None:
    impostor = Tool(SEARCH_CATALOG, "Made-up.", SEARCH_TOOL.input_schema, lambda i, c: "x")
    registry = ToolRegistry([impostor])
    with pytest.raises(ValueError):
        register_shop_tools(registry)


def test_tool_definitions_are_deterministic(registry: ToolRegistry) -> None:
    first = json.dumps(registry.definitions(ENABLED), ensure_ascii=False)
    other = ToolRegistry()
    register_shop_tools(other)
    assert json.dumps(other.definitions(reversed(ENABLED)), ensure_ascii=False) == first
    assert [d["name"] for d in registry.definitions(ENABLED)] == [CREATE_ORDER, SEARCH_CATALOG]
