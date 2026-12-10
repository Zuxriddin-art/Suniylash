"""Storage hardening: id types, webhook dedup, order limits, atomicity. Made-up data only."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import BigInteger, Engine, String, event, func, inspect, select
from sqlalchemy.exc import IntegrityError

from suniylash_ai.core import Channel, Message, Role
from suniylash_ai.storage import Repository, make_session_factory
from suniylash_ai.storage.models import MessageRow, OrderRow
from suniylash_ai.storage.repo import MAX_QTY, MAX_TOTAL_AMOUNT, MAX_UNIT_PRICE

ITEMS = [{"sku": "TEA-01", "name": "Ko'k choy", "qty": 2, "unit_price": 15_000}]
TOTAL = 30_000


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
    return repo.create_tenant("demo-shop", "Demo Shop")


@pytest.fixture
def conv_id(repo: Repository, tenant: int) -> int:
    return repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-1001").id


def count_messages(engine: Engine) -> int:
    with make_session_factory(engine)() as session:
        return session.scalar(select(func.count()).select_from(MessageRow))


# --- id type checks on every public method -----------------------------------------

BAD_IDS = [True, "1", 1.0]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_bad_tenant_id_rejected_everywhere(repo: Repository, conv_id: int, bad: object) -> None:
    calls = [
        lambda: repo.get_or_create_conversation(bad, Channel.WEB, "web-1"),
        lambda: repo.get_conversation(bad, conv_id),
        lambda: repo.set_conversation_status(bad, conv_id, "closed"),
        lambda: repo.list_messages(bad, conv_id),
        lambda: repo.create_order(bad, ITEMS, TOTAL),
        lambda: repo.list_orders(bad),
        lambda: repo.log_audit(bad, "system", "handoff"),
        lambda: repo.list_audit(bad),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="tenant_id"):
            call()


@pytest.mark.parametrize("bad", BAD_IDS)
def test_bad_conversation_id_rejected_everywhere(
    repo: Repository, tenant: int, bad: object
) -> None:
    calls = [
        lambda: repo.get_conversation(tenant, bad),
        lambda: repo.set_conversation_status(tenant, bad, "closed"),
        lambda: repo.list_messages(tenant, bad),
        lambda: repo.create_order(tenant, ITEMS, TOTAL, conversation_id=bad),
        lambda: repo.log_audit(tenant, "system", "handoff", conversation_id=bad),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="conversation_id"):
            call()
    assert repo.list_orders(tenant) == []
    assert repo.list_audit(tenant) == []


def test_add_message_requires_message(repo: Repository) -> None:
    with pytest.raises(TypeError, match="Message"):
        repo.add_message({"tenant_id": 1, "text": "salom"})  # type: ignore[arg-type]


# --- duplicate webhooks ------------------------------------------------------------


def test_duplicate_external_message_id_stored_once(
    engine: Engine, repo: Repository, tenant: int
) -> None:
    first = repo.add_message(msg(tenant, "Salom, narxi qancha?", external_message_id="501"))
    again = repo.add_message(msg(tenant, "Salom, narxi qancha?", external_message_id="501"))
    assert again == first
    assert count_messages(engine) == 1


def test_messages_without_external_id_are_not_deduplicated(
    engine: Engine, repo: Repository, tenant: int
) -> None:
    ids = {repo.add_message(msg(tenant, "Assalomu alaykum")) for _ in range(3)}
    assert len(ids) == 3
    assert count_messages(engine) == 3


def test_same_external_id_in_other_conversation_is_separate(
    engine: Engine, repo: Repository, tenant: int
) -> None:
    a = repo.add_message(msg(tenant, "Привет", external_message_id="77"))
    b = repo.add_message(
        msg(tenant, "Привет", external_message_id="77", external_user_id="tg-2002")
    )
    c = repo.add_message(msg(tenant, "Привет", external_message_id="77", channel=Channel.INSTAGRAM))
    assert len({a, b, c}) == 3
    assert count_messages(engine) == 3


def test_same_external_id_in_other_tenant_is_separate(
    engine: Engine, repo: Repository, tenant: int
) -> None:
    other = repo.create_tenant("other-cafe", "Other Cafe")
    a = repo.add_message(msg(tenant, "Salom", external_message_id="9"))
    b = repo.add_message(msg(other, "Salom", external_message_id="9"))
    assert a != b
    assert count_messages(engine) == 2


def test_unique_index_enforced_by_database(engine: Engine, tenant: int, conv_id: int) -> None:
    factory = make_session_factory(engine)
    with factory() as session, session.begin():
        session.add(
            MessageRow(
                tenant_id=tenant,
                conversation_id=conv_id,
                role="customer",
                text="a",
                external_message_id="501",
            )
        )
    with pytest.raises(IntegrityError):
        with factory() as session, session.begin():
            session.add(
                MessageRow(
                    tenant_id=tenant,
                    conversation_id=conv_id,
                    role="customer",
                    text="a",
                    external_message_id="501",
                )
            )
    indexes = {ix["name"]: ix for ix in inspect(engine).get_indexes("messages")}
    assert indexes["uq_messages_external_id"]["unique"]


def test_duplicate_webhook_race_returns_existing_id(
    engine: Engine, repo: Repository, tenant: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = repo.add_message(msg(tenant, "Salom", external_message_id="501"))
    real_find = repo._find_message_id
    calls = {"n": 0}

    def find_misses_once(*args):
        calls["n"] += 1
        # The pre-insert check misses, as if the other webhook committed right after it.
        return None if calls["n"] == 1 else real_find(*args)

    monkeypatch.setattr(repo, "_find_message_id", find_misses_once)
    assert repo.add_message(msg(tenant, "Salom", external_message_id="501")) == first
    assert calls["n"] == 2
    assert count_messages(engine) == 1


# --- atomicity ---------------------------------------------------------------------


def test_failed_message_insert_leaves_nothing_behind(
    engine: Engine, tenant: int, conv_id: int
) -> None:
    factory = make_session_factory(engine)
    repo = Repository(factory)
    before = repo.get_conversation(tenant, conv_id).updated_at

    @event.listens_for(factory, "before_flush")
    def fail_on_message(session, _ctx, _instances) -> None:
        if any(isinstance(obj, MessageRow) for obj in session.new):
            raise IntegrityError("forced failure", None, Exception("forced"))

    with pytest.raises(IntegrityError):
        repo.add_message(msg(tenant, "Bu saqlanmasligi kerak", external_message_id="900"))
    with pytest.raises(IntegrityError):
        repo.add_message(msg(tenant, "Bu ham saqlanmasligi kerak"))
    assert count_messages(engine) == 0
    # The updated_at bump was in the same transaction, so it rolled back too.
    assert repo.get_conversation(tenant, conv_id).updated_at == before


# --- order limits and fields -------------------------------------------------------


def test_order_amount_columns_are_sized() -> None:
    columns = OrderRow.__table__.c
    assert isinstance(columns.total_amount.type, BigInteger)
    for name, length in [
        ("currency", 3),
        ("customer_name", 255),
        ("customer_phone", 64),
        ("note", 2000),
    ]:
        assert isinstance(columns[name].type, String)
        assert columns[name].type.length == length
    assert MessageRow.__table__.c.language.type.length == 16


def test_large_but_allowed_amounts_round_trip(repo: Repository, tenant: int) -> None:
    price = MAX_TOTAL_AMOUNT // 2
    repo.create_order(
        tenant, [{"sku": "B", "name": "Big", "qty": 2, "unit_price": price}], 2 * price
    )
    [order] = repo.list_orders(tenant)
    assert order.total_amount == MAX_TOTAL_AMOUNT


@pytest.mark.parametrize(
    ("qty", "unit_price", "total", "message"),
    [
        (MAX_QTY + 1, 1, MAX_QTY + 1, "qty"),
        (1, MAX_UNIT_PRICE + 1, MAX_UNIT_PRICE + 1, "unit_price"),
        (1, 10**30, 10**30, "unit_price"),
        (1000, MAX_UNIT_PRICE, 1000 * MAX_UNIT_PRICE, "total_amount"),
        (1, 1, 10**30, "total_amount"),
        (1, 0, -1, "total_amount"),
    ],
)
def test_huge_amounts_raise_value_error(
    repo: Repository, tenant: int, qty: int, unit_price: int, total: int, message: str
) -> None:
    items = [{"sku": "X", "name": "Item", "qty": qty, "unit_price": unit_price}]
    with pytest.raises(ValueError, match=message):
        repo.create_order(tenant, items, total)
    assert repo.list_orders(tenant) == []


@pytest.mark.parametrize("currency", ["uzs", "US", "USDT", "", "U2S", " UZS", None, 860])
def test_currency_must_be_three_upper_letters(
    repo: Repository, tenant: int, currency: object
) -> None:
    with pytest.raises(ValueError, match="currency"):
        repo.create_order(tenant, ITEMS, TOTAL, currency=currency)


@pytest.mark.parametrize(
    ("field", "limit"), [("customer_name", 255), ("customer_phone", 64), ("note", 2000)]
)
def test_order_text_fields_type_and_length(
    repo: Repository, tenant: int, field: str, limit: int
) -> None:
    repo.create_order(tenant, ITEMS, TOTAL, **{field: "x" * limit})
    with pytest.raises(ValueError, match=field):
        repo.create_order(tenant, ITEMS, TOTAL, **{field: "x" * (limit + 1)})
    with pytest.raises(ValueError, match=field):
        repo.create_order(tenant, ITEMS, TOTAL, **{field: 998901234567})
    assert len(repo.list_orders(tenant)) == 1


def test_customer_phone_round_trips(repo: Repository, tenant: int) -> None:
    repo.create_order(tenant, ITEMS, TOTAL, customer_phone="+998 00 000-00-00")
    repo.create_order(tenant, ITEMS, TOTAL)
    assert [o.customer_phone for o in repo.list_orders(tenant)] == ["+998 00 000-00-00", None]


def test_list_orders_limit_keeps_latest_oldest_first(
    engine: Engine, repo: Repository, tenant: int
) -> None:
    ids = [repo.create_order(tenant, ITEMS, TOTAL, note=f"n{i}") for i in range(5)]
    # Give them out-of-order timestamps so ordering is by created_at, not by id.
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    minutes = {ids[0]: 4, ids[1]: 0, ids[2]: 3, ids[3]: 1, ids[4]: 2}
    with make_session_factory(engine)() as session, session.begin():
        for order_id, minute in minutes.items():
            session.get(OrderRow, order_id).created_at = base + timedelta(minutes=minute)
    assert [o.note for o in repo.list_orders(tenant)] == ["n1", "n3", "n4", "n2", "n0"]
    assert [o.note for o in repo.list_orders(tenant, limit=2)] == ["n2", "n0"]
    with pytest.raises(ValueError, match="limit"):
        repo.list_orders(tenant, limit=0)


@pytest.mark.parametrize("dialect_name", ["sqlite", "postgresql"])
def test_external_id_index_is_partial(dialect_name: str) -> None:
    from sqlalchemy.dialects import postgresql, sqlite
    from sqlalchemy.schema import CreateIndex

    dialect = {"sqlite": sqlite.dialect(), "postgresql": postgresql.dialect()}[dialect_name]
    [index] = [i for i in MessageRow.__table__.indexes if i.name == "uq_messages_external_id"]
    ddl = str(CreateIndex(index).compile(dialect=dialect))
    assert "UNIQUE" in ddl
    assert ddl.endswith("WHERE external_message_id IS NOT NULL")
