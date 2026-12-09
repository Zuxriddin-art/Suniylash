"""Tests for storage: schema, repository, tenant isolation. All data is made up."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import Engine, inspect, select
from sqlalchemy.exc import IntegrityError

from suniylash_ai.config import load_settings
from suniylash_ai.core import Channel, ConversationStatus, Message, Role
from suniylash_ai.storage import (
    NotFound,
    OrderItem,
    Repository,
    from_settings,
    init_db,
    make_engine,
    make_session_factory,
)
from suniylash_ai.storage.models import ConversationRow, MessageRow

ITEMS = [
    {"sku": "TEA-01", "name": "Ko'k choy 100g", "qty": 2, "unit_price": 15_000},
    {"sku": "NON-02", "name": "Тандир нон", "qty": 3, "unit_price": 4_000},
]
ITEMS_TOTAL = 2 * 15_000 + 3 * 4_000


def msg(tenant_id: int, text: str, **overrides) -> Message:
    values = dict(
        tenant_id=tenant_id,
        channel=Channel.TELEGRAM,
        external_user_id="tg-1001",
        role=Role.CUSTOMER,
        text=text,
    )
    values.update(overrides)
    return Message(**values)


@pytest.fixture
def tenant(repo: Repository) -> int:
    return repo.create_tenant("demo-shop", "Demo Shop", {"languages": ["uz", "ru"]})


@pytest.fixture
def other_tenant(repo: Repository) -> int:
    return repo.create_tenant("other-cafe", "Other Cafe")


# --- schema ----------------------------------------------------------------------------


def test_schema_creates_all_tables(engine: Engine) -> None:
    tables = set(inspect(engine).get_table_names())
    assert {"tenants", "conversations", "messages", "orders", "audit_log"} <= tables
    indexes = {ix["name"] for ix in inspect(engine).get_indexes("messages")}
    assert "ix_messages_conversation_created" in indexes


def test_init_db_is_idempotent(engine: Engine) -> None:
    init_db(engine)
    init_db(engine)


def test_foreign_keys_enforced(engine: Engine, repo: Repository, tenant: int) -> None:
    factory = make_session_factory(engine)
    with pytest.raises(IntegrityError):
        with factory() as session, session.begin():
            session.add(
                MessageRow(tenant_id=tenant, conversation_id=9999, role="customer", text="x")
            )
    with pytest.raises(IntegrityError):
        with factory() as session, session.begin():
            session.add(ConversationRow(tenant_id=9999, channel="web", external_user_id="web-1"))


def test_db_refuses_message_mixing_tenants(
    engine: Engine, repo: Repository, tenant: int, other_tenant: int
) -> None:
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    factory = make_session_factory(engine)
    with pytest.raises(IntegrityError):
        with factory() as session, session.begin():
            session.add(
                MessageRow(
                    tenant_id=other_tenant, conversation_id=conv.id, role="customer", text="x"
                )
            )


# --- tenants ---------------------------------------------------------------------------


def test_tenant_create_and_lookup(repo: Repository, tenant: int) -> None:
    assert repo.get_tenant_id("demo-shop") == tenant
    assert repo.get_tenant_id("missing") is None


def test_duplicate_tenant_slug_rejected(repo: Repository, tenant: int) -> None:
    with pytest.raises(ValueError, match="already exists"):
        repo.create_tenant("demo-shop", "Another")


def test_tenant_slug_required(repo: Repository) -> None:
    with pytest.raises(ValueError):
        repo.create_tenant("", "No slug")


# --- conversations ---------------------------------------------------------------------


def test_get_or_create_conversation_is_idempotent(repo: Repository, tenant: int) -> None:
    first = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    second = repo.get_or_create_conversation(tenant, "telegram", "tg-1001")
    assert first.id == second.id
    assert first.status is ConversationStatus.OPEN
    assert first.tenant_id == tenant
    assert first.created_at.tzinfo is not None


def test_different_channel_or_user_gives_new_conversation(repo: Repository, tenant: int) -> None:
    tg = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "1001")
    ig = repo.get_or_create_conversation(tenant, Channel.INSTAGRAM, "1001")
    other = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "1002")
    assert len({tg.id, ig.id, other.id}) == 3


def test_same_user_id_in_two_tenants_is_two_conversations(
    repo: Repository, tenant: int, other_tenant: int
) -> None:
    a = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    b = repo.get_or_create_conversation(other_tenant, Channel.TELEGRAM, "tg-1001")
    assert a.id != b.id
    assert b.tenant_id == other_tenant


def test_get_or_create_conversation_recovers_from_race(
    repo: Repository, tenant: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = repo.get_or_create_conversation(tenant, Channel.WEB, "web-55")
    calls = {"n": 0}
    real_find = repo._find_conversation

    def find_misses_once(*args):
        calls["n"] += 1
        # The first read misses, as if another worker inserted right after it.
        return None if calls["n"] == 1 else real_find(*args)

    monkeypatch.setattr(repo, "_find_conversation", find_misses_once)
    again = repo.get_or_create_conversation(tenant, Channel.WEB, "web-55")
    assert again.id == existing.id
    assert calls["n"] == 2


def test_conversation_for_unknown_tenant(repo: Repository) -> None:
    with pytest.raises(NotFound):
        repo.get_or_create_conversation(9999, Channel.WEB, "web-1")


def test_set_conversation_status(repo: Repository, tenant: int) -> None:
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    updated = repo.set_conversation_status(tenant, conv.id, ConversationStatus.HANDOFF)
    assert updated.status is ConversationStatus.HANDOFF
    assert updated.updated_at >= conv.updated_at
    assert repo.get_conversation(tenant, conv.id).status is ConversationStatus.HANDOFF
    repo.set_conversation_status(tenant, conv.id, "closed")
    assert repo.get_conversation(tenant, conv.id).status is ConversationStatus.CLOSED
    with pytest.raises(ValueError):
        repo.set_conversation_status(tenant, conv.id, "archived")
    with pytest.raises(NotFound):
        repo.set_conversation_status(tenant, 9999, ConversationStatus.OPEN)


# --- messages --------------------------------------------------------------------------


def test_add_and_list_messages_round_trip(repo: Repository, tenant: int) -> None:
    first = msg(
        tenant,
        "Salom, narxi qancha?",
        language="uz-Latn",
        external_message_id="501",
        meta={"chat_type": "private", "tags": ["narx"]},
    )
    repo.add_message(first)
    repo.add_message(msg(tenant, "Сколько стоит доставка?", language="ru"))
    repo.add_message(msg(tenant, "", role=Role.ASSISTANT, meta={"tool": "search_catalog"}))

    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    messages = repo.list_messages(tenant, conv.id)
    assert [m.text for m in messages] == ["Salom, narxi qancha?", "Сколько стоит доставка?", ""]
    assert messages[0] == first  # every field round-trips, created_at included
    assert messages[0].meta == {"chat_type": "private", "tags": ["narx"]}
    assert messages[1].language == "ru"
    assert messages[2].role is Role.ASSISTANT
    for m in messages:
        assert m.created_at.tzinfo is not None
        assert m.created_at.utcoffset() == timedelta(0)


def test_add_message_creates_conversation_and_bumps_updated_at(
    repo: Repository, tenant: int
) -> None:
    repo.add_message(msg(tenant, "Assalomu alaykum"))
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    before = conv.updated_at
    repo.add_message(msg(tenant, "Yetkazib berish bormi?"))
    after = repo.get_conversation(tenant, conv.id).updated_at
    assert after >= before
    assert after.tzinfo is not None


def test_add_message_returns_distinct_ids(repo: Repository, tenant: int) -> None:
    ids = {repo.add_message(msg(tenant, f"xabar {i}")) for i in range(3)}
    assert len(ids) == 3


def test_list_messages_orders_by_created_at_and_limits(repo: Repository, tenant: int) -> None:
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    # Inserted out of order on purpose.
    for minute in [3, 0, 4, 1, 2]:
        repo.add_message(msg(tenant, f"m{minute}", created_at=base + timedelta(minutes=minute)))
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    assert [m.text for m in repo.list_messages(tenant, conv.id)] == [
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
    ]
    assert [m.text for m in repo.list_messages(tenant, conv.id, limit=2)] == ["m3", "m4"]
    with pytest.raises(ValueError):
        repo.list_messages(tenant, conv.id, limit=0)


def test_non_utc_created_at_stored_as_utc(repo: Repository, tenant: int) -> None:
    tashkent = timezone(timedelta(hours=5))
    when = datetime(2026, 3, 1, 14, 0, tzinfo=tashkent)
    repo.add_message(msg(tenant, "Ertaga ochiqmisizlar?", created_at=when))
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    [stored] = repo.list_messages(tenant, conv.id)
    assert stored.created_at == when
    assert stored.created_at.tzinfo == UTC
    assert stored.created_at.hour == 9


def test_list_messages_unknown_conversation_is_empty(repo: Repository, tenant: int) -> None:
    assert repo.list_messages(tenant, 9999) == []


def test_add_message_unknown_tenant(repo: Repository) -> None:
    with pytest.raises(NotFound):
        repo.add_message(msg(9999, "salom"))


# --- tenant isolation ------------------------------------------------------------------


def test_tenant_isolation(repo: Repository, tenant: int, other_tenant: int) -> None:
    repo.add_message(msg(tenant, "Salom, narxi qancha?"))
    conv_a = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    repo.create_order(tenant, ITEMS, ITEMS_TOTAL, conversation_id=conv_a.id)
    repo.log_audit(tenant, "assistant", "tool_call", {"tool": "search_catalog"}, conv_a.id)

    # B cannot read A's messages.
    assert repo.list_messages(other_tenant, conv_a.id) == []
    # B cannot change A's conversation, and A's status is untouched.
    with pytest.raises(NotFound):
        repo.set_conversation_status(other_tenant, conv_a.id, ConversationStatus.CLOSED)
    with pytest.raises(NotFound):
        repo.get_conversation(other_tenant, conv_a.id)
    assert repo.get_conversation(tenant, conv_a.id).status is ConversationStatus.OPEN
    # B cannot attach an order or audit entry to A's conversation.
    with pytest.raises(NotFound):
        repo.create_order(other_tenant, ITEMS, ITEMS_TOTAL, conversation_id=conv_a.id)
    with pytest.raises(NotFound):
        repo.log_audit(other_tenant, "system", "handoff", conversation_id=conv_a.id)
    # B sees none of A's orders or audit entries.
    assert repo.list_orders(other_tenant) == []
    assert repo.list_audit(other_tenant) == []
    assert len(repo.list_orders(tenant)) == 1
    assert len(repo.list_audit(tenant)) == 1


# --- orders ----------------------------------------------------------------------------


def test_create_and_list_order(repo: Repository, tenant: int) -> None:
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    order_id = repo.create_order(
        tenant,
        ITEMS,
        ITEMS_TOTAL,
        conversation_id=conv.id,
        customer_name="Test Mijoz",
        customer_phone="+998 90 000 00 00",
        note="Eshik oldiga qoldiring",
    )
    [order] = repo.list_orders(tenant)
    assert order.id == order_id
    assert order.tenant_id == tenant
    assert order.conversation_id == conv.id
    assert order.status == "new"
    assert order.currency == "UZS"
    assert order.total_amount == 42_000
    assert order.items == (
        OrderItem("TEA-01", "Ko'k choy 100g", 2, 15_000),
        OrderItem("NON-02", "Тандир нон", 3, 4_000),
    )
    assert order.customer_name == "Test Mijoz"
    assert order.note == "Eshik oldiga qoldiring"
    assert order.created_at.tzinfo is not None


def test_order_without_conversation_and_custom_currency(repo: Repository, tenant: int) -> None:
    repo.create_order(tenant, [{"sku": "GIFT", "name": "Gift card", "qty": 1, "unit_price": 0}], 0)
    repo.create_order(
        tenant, [{"sku": "X", "name": "Item", "qty": 1, "unit_price": 500}], 500, currency="USD"
    )
    orders = repo.list_orders(tenant)
    assert [o.conversation_id for o in orders] == [None, None]
    assert [o.currency for o in orders] == ["UZS", "USD"]


def item(**overrides) -> dict:
    base = {"sku": "TEA-01", "name": "Choy", "qty": 1, "unit_price": 1000}
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("items", "total", "message"),
    [
        ([], 0, "at least one item"),
        ([item(qty=0)], 0, "qty"),
        ([item(qty=-1)], -1000, "qty"),
        ([item(qty=1.5)], 1500, "qty"),
        ([item(qty=True)], 1000, "qty"),
        ([item(qty="2")], 2000, "qty"),
        ([item(unit_price=-1)], -1, "unit_price"),
        ([item(unit_price=999.5)], 999, "unit_price"),
        ([item(sku="")], 1000, "sku"),
        ([{"sku": "A", "qty": 1, "unit_price": 1}], 1, "missing name"),
        (["not a mapping"], 0, "mapping"),
        ([item()], 999, "does not match"),
        ([item(qty=2)], 1000, "does not match"),
        ([item()], 1000.0, "total_amount"),
    ],
)
def test_order_validation(repo: Repository, tenant: int, items, total, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        repo.create_order(tenant, items, total)
    assert repo.list_orders(tenant) == []


def test_order_unknown_conversation_or_tenant(repo: Repository, tenant: int) -> None:
    with pytest.raises(NotFound):
        repo.create_order(tenant, ITEMS, ITEMS_TOTAL, conversation_id=9999)
    with pytest.raises(NotFound):
        repo.create_order(9999, ITEMS, ITEMS_TOTAL)


# --- audit log -------------------------------------------------------------------------


def test_audit_round_trip_and_ordering(repo: Repository, tenant: int) -> None:
    conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
    first = repo.log_audit(
        tenant, "assistant", "tool_call", {"tool": "search_catalog", "query": "choy"}, conv.id
    )
    second = repo.log_audit(tenant, "human:7", "handoff", conversation_id=conv.id)
    third = repo.log_audit(tenant, "system", "daily_report")

    entries = repo.list_audit(tenant)
    assert [e.id for e in entries] == [third, second, first]  # newest first
    newest, middle, oldest = entries
    assert oldest.actor == "assistant"
    assert oldest.details == {"tool": "search_catalog", "query": "choy"}
    assert oldest.conversation_id == conv.id
    assert middle.details == {}
    assert newest.conversation_id is None
    assert all(e.created_at.tzinfo is not None for e in entries)
    assert [e.id for e in repo.list_audit(tenant, limit=2)] == [third, second]


def test_audit_validation(repo: Repository, tenant: int) -> None:
    with pytest.raises(ValueError):
        repo.log_audit(tenant, "", "handoff")
    with pytest.raises(ValueError):
        repo.log_audit(tenant, "system", " ")
    with pytest.raises(NotFound):
        repo.log_audit(tenant, "system", "handoff", conversation_id=9999)
    with pytest.raises(NotFound):
        repo.log_audit(9999, "system", "handoff")


# --- file-based database ---------------------------------------------------------------


def test_file_database_persists_across_reopen(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'test.db'}"
    engine = make_engine(url)
    init_db(engine)
    repo = Repository(make_session_factory(engine))
    tenant = repo.create_tenant("demo-shop", "Demo Shop")
    repo.add_message(msg(tenant, "Salom, narxi qancha?", language="uz-Latn"))
    engine.dispose()

    engine = make_engine(url)
    init_db(engine)  # reopening an existing database must not fail or wipe data
    repo = Repository(make_session_factory(engine))
    try:
        assert repo.get_tenant_id("demo-shop") == tenant
        conv = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001")
        [stored] = repo.list_messages(tenant, conv.id)
        assert stored.text == "Salom, narxi qancha?"
        assert stored.created_at.tzinfo is not None
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    finally:
        engine.dispose()


def test_from_settings(tmp_path: Path) -> None:
    settings = load_settings({"DATABASE_URL": f"sqlite:///{tmp_path / 'settings.db'}"})
    engine, factory = from_settings(settings)
    try:
        assert isinstance(engine, Engine)
        assert factory.kw["bind"] is engine
        repo = Repository(factory)
        tenant = repo.create_tenant("demo-shop", "Demo Shop")
        with factory() as session:
            assert session.scalar(select(ConversationRow.id)) is None
        assert repo.get_tenant_id("demo-shop") == tenant
    finally:
        engine.dispose()
    assert (tmp_path / "settings.db").is_file()
