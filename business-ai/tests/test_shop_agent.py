"""The assistant with the real shop tools, on FakeLLMClient and an in-memory database.

The model is scripted, so these tests check the plumbing around it: the tool results it
gets, what is stored and audited, and that prices come only from the catalog. Every
business, customer, name and phone number here is made up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

import pytest

from suniylash_ai.catalog import load_demo_catalog
from suniylash_ai.config import Settings
from suniylash_ai.core.agent import Assistant
from suniylash_ai.core.llm import FakeLLMClient, LLMRequest, LLMResponse, fake_text, fake_tool_use
from suniylash_ai.core.message import Channel, Message, Role
from suniylash_ai.core.prompts import SYSTEM_PROMPT_VERSION
from suniylash_ai.core.shop_tools import register_shop_tools
from suniylash_ai.core.tools import ToolRegistry
from suniylash_ai.storage import Repository

NOW = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
SHOP_SETTINGS = {
    "description": "Toshkentdagi kiyim do'koni. Made-up demo shop.",
    "knowledge": ["Yetkazib berish: Toshkent bo'ylab."],
    "tools": ["search_catalog", "create_order"],
    "default_language": "uz_latn",
}
PHONE_TYPED = "+998 99 000 12 34"
PHONE_DIGITS = "998990001234"


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def shop(repo: Repository) -> int:
    decoy = repo.create_tenant("decoy-shop", "Decoy Shop", {})
    repo.get_or_create_conversation(decoy, "telegram", "tg-decoy")
    tenant_id = repo.create_tenant("demo-kiyim", "Demo Kiyim", SHOP_SETTINGS)
    repo.replace_catalog(tenant_id, load_demo_catalog())
    return tenant_id


def assistant(repo: Repository, script: list[Any]) -> tuple[Assistant, FakeLLMClient]:
    registry = ToolRegistry()
    register_shop_tools(registry)
    fake = FakeLLMClient(script)
    bot = Assistant(
        llm=fake,
        repo=repo,
        registry=registry,
        settings=Settings(effort="low"),
        clock=lambda: NOW,
    )
    return bot, fake


def customer(tenant_id: int, text: str, message_id: str) -> Message:
    return Message(
        tenant_id=tenant_id,
        channel=Channel.TELEGRAM,
        external_user_id="tg-8001",
        role=Role.CUSTOMER,
        text=text,
        external_message_id=message_id,
        created_at=NOW,
    )


def last_tool_result(request: LLMRequest) -> dict[str, Any]:
    (result,) = request.messages[-1]["content"]
    assert result["type"] == "tool_result"
    return result


def test_search_then_answer(repo: Repository, shop: int) -> None:
    def answer(request: LLMRequest) -> LLMResponse:
        result = last_tool_result(request)
        assert "SNEAKER-BLK-40" in result["content"]
        return fake_text("Ha, qora krossovka bor: 40 razmer, 450 000 so'm. 42 razmer faqat oq.")

    bot, fake = assistant(
        repo,
        [
            fake_tool_use("search_catalog", {"query": "qora krossovka 42"}, tool_id="toolu_s1"),
            answer,
        ],
    )
    reply = run(
        bot.handle(customer(shop, "Assalomu alaykum, qora krossovka 42 razmer bormi?", "m1"))
    )

    assert reply.outcome == "answered"
    assert reply.text.startswith("Ha, qora krossovka bor")
    first, second = fake.requests
    assert [tool["name"] for tool in first.tools] == [
        "create_order",
        "handoff_to_human",
        "search_catalog",
    ]
    rules = first.system[0]["text"]
    assert "Products: before you answer anything about products" in rules
    assert "Orders: to take an order" in rules
    assert second.system == first.system and second.tools == first.tools  # cache prefix kept
    result = last_tool_result(second)
    assert result["tool_use_id"] == "toolu_s1"
    assert "is_error" not in result
    assert result["content"].splitlines()[1:3] == [
        "- SNEAKER-BLK-40 | Qora krossovka (40) | 450 000 so'm per juft | in stock: 2",
        "- SNEAKER-WHT-42 | Oq krossovka (42) | 450 000 so'm per juft | in stock: 5",
    ]
    (entry,) = repo.list_audit(shop)
    assert (entry.action, entry.details["tool"], entry.details["status"]) == (
        "tool_call",
        "search_catalog",
        "ok",
    )
    stored = repo.history(shop, reply.conversation_id, 10)
    assert stored[-1].meta["prompt_version"] == SYSTEM_PROMPT_VERSION == "v3"


def test_search_with_no_match_gives_the_model_a_clear_answer(repo: Repository, shop: int) -> None:
    def answer(request: LLMRequest) -> LLMResponse:
        assert last_tool_result(request)["content"].startswith("No products found.")
        return fake_text("Kechirasiz, bizda telefon yo'q.")

    bot, _ = assistant(repo, [fake_tool_use("search_catalog", {"query": "telefon"}), answer])
    reply = run(bot.handle(customer(shop, "iPhone 15 bormi?", "m1")))
    assert reply.outcome == "answered"


def test_search_then_order_after_the_customer_confirms(
    repo: Repository, shop: int, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    order = {
        "items": [{"sku": "SNEAKER-BLK-40", "quantity": 2}],
        "customer_name": "Aziza Demo",
        "customer_phone": PHONE_TYPED,
        "delivery_address": "Chilonzor tumani, 9-kvartal",
    }

    def ask_to_confirm(request: LLMRequest) -> LLMResponse:
        result = last_tool_result(request)
        assert result["is_error"] is True  # a summary to confirm, not a placed order
        assert "Total: 900 000 so'm" in result["content"]
        return fake_text("2 juft qora krossovka (40), jami 900 000 so'm. Tasdiqlaysizmi?")

    def give_order_number(request: LLMRequest) -> LLMResponse:
        result = last_tool_result(request)
        assert "is_error" not in result
        number = re.search(r"Order #(\d+) created", result["content"])
        assert number is not None
        return fake_text(f"Rahmat! Buyurtmangiz qabul qilindi, raqami #{number.group(1)}.")

    bot, fake = assistant(
        repo,
        [
            # Turn 1: the customer asks; the model checks the catalog and asks for details.
            fake_tool_use("search_catalog", {"query": "qora krossovka 40"}),
            fake_text("Bor, 450 000 so'm. Ismingiz va telefon raqamingizni yozing."),
            # Turn 2: details given; the model gets the summary and total to show.
            fake_tool_use("create_order", {**order, "confirmed": False}),
            ask_to_confirm,
            # Turn 3: the customer clearly says yes; the order is created.
            fake_tool_use("create_order", {**order, "confirmed": True}),
            give_order_number,
        ],
    )
    first = run(bot.handle(customer(shop, "Qora krossovka 40 razmer, 2 juft olmoqchiman", "m1")))
    assert first.outcome == "answered"
    assert repo.list_orders(shop) == []

    second = run(
        bot.handle(customer(shop, f"Aziza Demo, {PHONE_TYPED}, Chilonzor tumani, 9-kvartal", "m2"))
    )
    assert second.text.endswith("Tasdiqlaysizmi?")
    assert repo.list_orders(shop) == []  # not confirmed yet: nothing created

    third = run(bot.handle(customer(shop, "Ha, tasdiqlayman", "m3")))
    (stored,) = repo.list_orders(shop)
    assert third.text == f"Rahmat! Buyurtmangiz qabul qilindi, raqami #{stored.id}."
    assert fake.remaining == 0

    # The stored total is the catalog price times the quantity, never a model number.
    (product,) = repo.get_products(shop, ["SNEAKER-BLK-40"]).values()
    assert [(i.sku, i.name, i.qty, i.unit_price) for i in stored.items] == [
        ("SNEAKER-BLK-40", "Qora krossovka (40)", 2, product.price_tiyin)
    ]
    assert stored.total_amount == product.price_tiyin * 2 == 90_000_000
    assert (stored.currency, stored.customer_phone) == ("UZS", "+998990001234")
    assert stored.conversation_id == first.conversation_id == third.conversation_id
    assert stored.note == "Delivery address: Chilonzor tumani, 9-kvartal"

    # Audit: three tool calls, the phone always masked; the logs never hold it either.
    calls = [e for e in reversed(repo.list_audit(shop)) if e.action == "tool_call"]
    assert [e.details["tool"] for e in calls] == ["search_catalog", "create_order", "create_order"]
    for entry in calls[1:]:
        assert entry.details["input"]["customer_phone"] == "+998 ** *** ** 34"
        assert entry.details["input"]["items"] == order["items"]
    audit_text = json.dumps([e.details for e in repo.list_audit(shop)], ensure_ascii=False)
    assert PHONE_DIGITS[3:] not in "".join(c for c in audit_text if c.isdigit())
    assert PHONE_DIGITS[3:] not in "".join(c for c in caplog.text if c.isdigit())


def test_disabled_order_tool_is_not_offered_or_run(repo: Repository) -> None:
    tenant_id = repo.create_tenant("search-only", "Search Only", {"tools": ["search_catalog"]})
    repo.replace_catalog(tenant_id, load_demo_catalog())
    order = {
        "items": [{"sku": "CAP-BLK", "quantity": 1}],
        "customer_name": "Test Mijoz",
        "customer_phone": PHONE_TYPED,
        "confirmed": True,
    }
    bot, fake = assistant(repo, [fake_tool_use("create_order", order), fake_text("Kechirasiz.")])
    run(bot.handle(customer(tenant_id, "Kepka olaman", "m1")))
    assert [tool["name"] for tool in fake.requests[0].tools] == [
        "handoff_to_human",
        "search_catalog",
    ]
    assert "Orders:" not in fake.requests[0].system[0]["text"]
    assert last_tool_result(fake.requests[1])["is_error"] is True
    assert repo.list_orders(tenant_id) == []
    (entry,) = [e for e in repo.list_audit(tenant_id) if e.action == "tool_call"]
    assert entry.details["status"] == "not_available"
    assert entry.details["input"]["customer_phone"] == "+998 ** *** ** 34"


ORDER = {
    "items": [{"sku": "SNEAKER-BLK-40", "quantity": 2}],
    "customer_name": "Aziza Demo",
    "customer_phone": PHONE_TYPED,
    "delivery_address": "Chilonzor tumani, 9-kvartal",
}


def order_number(request: LLMRequest) -> str:
    result = last_tool_result(request)
    assert "is_error" not in result
    number = re.search(r"Order #(\d+) created", result["content"])
    assert number is not None
    return number.group(1)


def place_order_script() -> list[Any]:
    """Two turns: the summary to confirm, then the customer's yes and the order number."""
    return [
        fake_tool_use("create_order", {**ORDER, "confirmed": False}),
        fake_text("2 juft qora krossovka (40), jami 900 000 so'm. Tasdiqlaysizmi?"),
        fake_tool_use("create_order", {**ORDER, "confirmed": True}),
        lambda request: fake_text(f"Rahmat! Buyurtma raqami #{order_number(request)}."),
    ]


def place_order(bot: Assistant, shop: int) -> int:
    run(bot.handle(customer(shop, f"Aziza Demo, {PHONE_TYPED}, Chilonzor tumani, 9-kvartal", "m1")))
    reply = run(bot.handle(customer(shop, "Ha, tasdiqlayman", "m2")))
    number = re.search(r"#(\d+)", reply.text)
    assert number is not None
    return int(number.group(1))


def test_changing_the_address_after_ordering_hands_off_instead_of_a_second_order(
    repo: Repository, shop: int
) -> None:
    moved = {**ORDER, "delivery_address": "Yunusobod tumani, 4-kvartal, 12-uy"}
    note = "Buyurtma bor; mijoz yetkazish manzilini o'zgartirmoqchi."

    def hand_off(request: LLMRequest) -> LLMResponse:
        # The model tried to order again with the new address: nothing is created, and the
        # result points it to the existing order and the hand-off.
        result = last_tool_result(request)
        assert result["is_error"] is True
        content = result["content"]
        assert content.startswith("Order not created")
        assert f"This chat already has order #{order_id}" in content
        assert "do not create another order: call handoff_to_human" in content
        assert "Yunusobod" in content  # the summary shows what would change
        return fake_tool_use("handoff_to_human", {"reason": "customer_asked", "note": note})

    bot, fake = assistant(
        repo,
        [
            *place_order_script(),
            fake_tool_use("create_order", {**moved, "confirmed": True}),
            hand_off,
            fake_text("Menejerimiz manzilni o'zgartirib, sizga yozadi."),
        ],
    )
    order_id = place_order(bot, shop)
    reply = run(
        bot.handle(
            customer(
                shop, "Manzilni o'zgartirsa bo'ladimi? Yunusobod tumani, 4-kvartal, 12-uy", "m3"
            )
        )
    )

    assert fake.remaining == 0
    assert (reply.outcome, reply.handed_off) == ("answered", True)
    (stored,) = repo.list_orders(shop)
    assert stored.id == order_id
    assert stored.note == "Delivery address: Chilonzor tumani, 9-kvartal"
    assert repo.get_conversation(shop, reply.conversation_id).status.value == "handoff"
    (handoff,) = [e for e in repo.list_audit(shop) if e.action == "handoff"]
    assert handoff.details == {"reason": "customer_asked", "note": note, "by": "tool"}


def test_a_second_yes_gives_the_same_order_number(repo: Repository, shop: int) -> None:
    def same_number(request: LLMRequest) -> LLMResponse:
        result = last_tool_result(request)
        assert "is_error" not in result  # not an error: the order exists
        assert result["content"].startswith(f"Order #{order_id} already exists")
        return fake_text(f"Buyurtmangiz allaqachon qabul qilingan: #{order_id}.")

    bot, fake = assistant(
        repo,
        [
            *place_order_script(),
            fake_tool_use("create_order", {**ORDER, "confirmed": True}),
            same_number,
        ],
    )
    order_id = place_order(bot, shop)
    reply = run(bot.handle(customer(shop, "Ha ha, tasdiqladim!", "m3")))
    assert fake.remaining == 0
    assert reply.text == f"Buyurtmangiz allaqachon qabul qilingan: #{order_id}."
    assert [order.id for order in repo.list_orders(shop)] == [order_id]


def test_summary_and_confirmation_in_one_turn_create_nothing(repo: Repository, shop: int) -> None:
    def not_answered(request: LLMRequest) -> LLMResponse:
        result = last_tool_result(request)
        assert result["is_error"] is True
        assert result["content"].startswith("Order not created: the customer has not answered")
        return fake_text("2 juft qora krossovka (40), jami 900 000 so'm. Tasdiqlaysizmi?")

    bot, fake = assistant(
        repo,
        [
            fake_tool_use("create_order", {**ORDER, "confirmed": False}),
            fake_tool_use("create_order", {**ORDER, "confirmed": True}),  # no answer yet
            not_answered,
        ],
    )
    reply = run(
        bot.handle(customer(shop, f"Aziza Demo, {PHONE_TYPED}, Chilonzor tumani, 9-kvartal", "m1"))
    )
    assert fake.remaining == 0
    assert reply.text.endswith("Tasdiqlaysizmi?")
    assert repo.list_orders(shop) == []


def test_enabling_orders_also_offers_the_catalog_search(repo: Repository) -> None:
    tenant_id = repo.create_tenant("orders-only", "Orders Only", {"tools": ["create_order"]})
    repo.replace_catalog(tenant_id, load_demo_catalog())
    bot, fake = assistant(
        repo,
        [
            fake_tool_use("search_catalog", {"query": "kepka"}),
            lambda request: fake_text(
                "Bor." if "CAP-" in last_tool_result(request)["content"] else "Yo'q."
            ),
        ],
    )
    reply = run(bot.handle(customer(tenant_id, "Kepka bormi?", "m1")))
    assert reply.text == "Bor."
    assert [tool["name"] for tool in fake.requests[0].tools] == [
        "create_order",
        "handoff_to_human",
        "search_catalog",
    ]
    rules = fake.requests[0].system[0]["text"]
    assert "Products: before you answer anything about products" in rules
    assert "Orders: to take an order" in rules
