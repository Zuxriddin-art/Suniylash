"""Tests for the order_previews table and the repository's preview and catalog version
methods. Made-up data only."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import Engine, event
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session

from suniylash_ai.catalog import Product
from suniylash_ai.core.message import Channel, Message, Role
from suniylash_ai.storage import NotFound, OrderPreview, Repository, make_session_factory
from suniylash_ai.storage.models import OrderRow
from suniylash_ai.storage.repo import MAX_TOTAL_AMOUNT

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
ITEMS = [{"sku": "KEP-01", "name": "Kepka", "qty": 2, "unit_price": 6_500_000}]
TOTAL = 13_000_000


def fp(text: str = "order") -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def shop(repo: Repository) -> int:
    repo.create_tenant("decoy-shop", "Decoy Shop")  # so the real id is not 1
    return repo.create_tenant("demo-shop", "Demo Shop")


def say(repo: Repository, tenant_id: int, user: str, text: str, role: Role = Role.CUSTOMER) -> int:
    stored = repo.store_message(
        Message(
            tenant_id=tenant_id,
            channel=Channel.TELEGRAM,
            external_user_id=user,
            role=role,
            text=text,
        )
    )
    return stored.id


def conversation(repo: Repository, tenant_id: int, user: str = "tg-1001") -> int:
    return repo.get_or_create_conversation(tenant_id, Channel.TELEGRAM, user).id


def preview(
    repo: Repository,
    tenant_id: int,
    conv: int,
    fingerprint: str | None = None,
    *,
    total: int = TOTAL,
    at: datetime = T0,
    after: int | None = None,
) -> OrderPreview:
    return repo.save_order_preview(
        tenant_id, conv, fingerprint or fp(), total, after_message_id=after, created_at=at
    )


def confirm(
    repo: Repository, tenant_id: int, conv: int, preview_id: int, **extra: Any
) -> tuple[int, bool]:
    values: dict[str, Any] = {"confirmed_at": T0 + timedelta(minutes=5)}
    values.update(extra)
    items = values.pop("items", ITEMS)
    total = values.pop("total", TOTAL)
    return repo.confirm_order_preview(tenant_id, conv, preview_id, items, total, **values)


def test_order_previews_table_shape(engine: Engine) -> None:
    columns = {c["name"]: c for c in sa_inspect(engine).get_columns("order_previews")}
    assert set(columns) == {
        "id",
        "tenant_id",
        "conversation_id",
        "fingerprint",
        "total",
        "created_at",
        "preview_after_message_id",
        "order_id",
        "confirmed_at",
    }
    for nullable in ("preview_after_message_id", "order_id", "confirmed_at"):
        assert columns[nullable]["nullable"] is True
    assert "BIGINT" in str(columns["total"]["type"]).upper()
    foreign = {
        (fk["referred_table"], tuple(fk["constrained_columns"]))
        for fk in sa_inspect(engine).get_foreign_keys("order_previews")
    }
    assert ("tenants", ("tenant_id",)) in foreign
    assert ("orders", ("order_id",)) in foreign
    assert ("conversations", ("conversation_id", "tenant_id")) in foreign or (
        "conversations",
        ("tenant_id", "conversation_id"),
    ) in foreign


def test_save_and_find_a_preview(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    message_id = say(repo, shop, "tg-1001", "2 ta kepka olaman")
    saved = preview(repo, shop, conv, after=message_id)
    assert saved == OrderPreview(
        id=saved.id,
        fingerprint=fp(),
        total=TOTAL,
        created_at=T0,
        after_message_id=message_id,
        order_id=None,
        confirmed_at=None,
    )
    assert repo.find_order_preview(shop, conv, fp(), since=T0) == saved
    assert repo.find_order_preview(shop, conv, fp(), since=T0 - timedelta(days=1)) == saved
    assert repo.find_order_preview(shop, conv, fp(), since=T0 + timedelta(seconds=1)) is None
    assert repo.find_order_preview(shop, conv, fp("other"), since=T0) is None


def test_the_newest_preview_is_found(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    preview(repo, shop, conv, at=T0)
    newer = preview(repo, shop, conv, at=T0 + timedelta(minutes=1), after=7)
    assert repo.find_order_preview(shop, conv, fp(), since=T0) == newer


def test_confirm_creates_the_order_once(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    saved = preview(repo, shop, conv)
    order_id, created = confirm(
        repo, shop, conv, saved.id, customer_name="Aziza", customer_phone="+998990001234"
    )
    assert created is True
    (order,) = repo.list_orders(shop)
    assert (order.id, order.conversation_id, order.total_amount) == (order_id, conv, TOTAL)
    assert order.customer_name == "Aziza"
    # The preview became the order: it is no longer waiting, and it answers "already ordered".
    assert repo.find_order_preview(shop, conv, fp(), since=T0) is None
    assert repo.find_confirmed_order(shop, conv, fp(), since=T0) == order_id
    assert repo.confirmed_order_ids(shop, conv, since=T0) == [order_id]
    # Confirming again (a retry, or a second "yes") changes nothing.
    assert confirm(repo, shop, conv, saved.id) == (order_id, False)
    assert len(repo.list_orders(shop)) == 1


def test_confirm_checks_the_total_and_saves_nothing_on_error(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    saved = preview(repo, shop, conv, total=TOTAL - 1)
    with pytest.raises(ValueError, match="differs from the confirmed preview"):
        confirm(repo, shop, conv, saved.id)
    bad_items = [dict(ITEMS[0], qty=0)]
    with pytest.raises(ValueError, match="qty"):
        confirm(repo, shop, conv, saved.id, items=bad_items, total=0)
    assert repo.list_orders(shop) == []
    assert repo.find_order_preview(shop, conv, fp(), since=T0) == saved


def test_a_preview_of_another_conversation_or_tenant_cannot_be_confirmed(
    repo: Repository, shop: int
) -> None:
    other_shop = repo.create_tenant("other-shop", "Other Shop")
    conv = conversation(repo, shop)
    other_conv = conversation(repo, shop, "tg-2002")
    saved = preview(repo, shop, conv)
    with pytest.raises(NotFound):
        confirm(repo, shop, other_conv, saved.id)
    with pytest.raises(NotFound):
        confirm(repo, other_shop, conv, saved.id)
    with pytest.raises(NotFound):
        confirm(repo, shop, conv, saved.id + 100)
    assert repo.list_orders(shop) == [] == repo.list_orders(other_shop)


def test_previews_are_scoped_to_tenant_and_conversation(repo: Repository, shop: int) -> None:
    other_shop = repo.create_tenant("other-shop", "Other Shop")
    conv = conversation(repo, shop)
    other_conv = conversation(repo, shop, "tg-2002")
    saved = preview(repo, shop, conv)
    order_id, _ = confirm(repo, shop, conv, saved.id)
    assert repo.find_confirmed_order(shop, other_conv, fp(), since=T0) is None
    assert repo.confirmed_order_ids(shop, other_conv, since=T0) == []
    assert repo.find_confirmed_order(other_shop, conv, fp(), since=T0) is None
    assert repo.confirmed_order_ids(other_shop, conv, since=T0) == []
    preview(repo, shop, other_conv, fp("b"))
    assert repo.find_order_preview(other_shop, other_conv, fp("b"), since=T0) is None
    # A conversation of another tenant cannot hold this tenant's preview.
    with pytest.raises(NotFound):
        preview(repo, other_shop, conv)
    assert repo.find_confirmed_order(shop, conv, fp(), since=T0) == order_id


def test_confirmed_orders_respect_the_time_window(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    first = preview(repo, shop, conv, fp("a"))
    first_id, _ = confirm(repo, shop, conv, first.id, confirmed_at=T0 + timedelta(minutes=1))
    second = preview(repo, shop, conv, fp("b"), at=T0 + timedelta(hours=2))
    second_id, _ = confirm(repo, shop, conv, second.id, confirmed_at=T0 + timedelta(hours=3))
    assert repo.confirmed_order_ids(shop, conv, since=T0) == [second_id, first_id]
    later = T0 + timedelta(hours=1)
    assert repo.confirmed_order_ids(shop, conv, since=later) == [second_id]
    assert repo.find_confirmed_order(shop, conv, fp("a"), since=later) is None
    assert repo.find_confirmed_order(shop, conv, fp("b"), since=later) == second_id


def test_many_newer_previews_do_not_hide_a_confirmed_order(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    saved = preview(repo, shop, conv)
    order_id, _ = confirm(repo, shop, conv, saved.id)
    for n in range(60):  # the customer keeps asking for changes
        preview(repo, shop, conv, fp(f"change {n}"), at=T0 + timedelta(minutes=10 + n))
    assert repo.confirmed_order_ids(shop, conv, since=T0) == [order_id]
    assert repo.find_confirmed_order(shop, conv, fp(), since=T0) == order_id
    assert repo.find_order_preview(shop, conv, fp("change 0"), since=T0) is not None


@pytest.mark.parametrize(
    "fingerprint", ["", "abc", fp().upper(), fp() + "0", fp()[:-1] + "g", 123, None]
)
def test_bad_fingerprints_are_refused(repo: Repository, shop: int, fingerprint: object) -> None:
    conv = conversation(repo, shop)
    with pytest.raises(ValueError, match="fingerprint"):
        repo.save_order_preview(
            shop,
            conv,
            fingerprint,
            TOTAL,
            after_message_id=None,
            created_at=T0,  # type: ignore[arg-type]
        )
    for find in (repo.find_order_preview, repo.find_confirmed_order):
        with pytest.raises(ValueError, match="fingerprint"):
            find(shop, conv, fingerprint, since=T0)  # type: ignore[arg-type]


@pytest.mark.parametrize("total", [-1, MAX_TOTAL_AMOUNT + 1, True, 1.0, "100"])
def test_bad_totals_are_refused(repo: Repository, shop: int, total: object) -> None:
    conv = conversation(repo, shop)
    with pytest.raises(ValueError, match="total"):
        preview(repo, shop, conv, total=total)  # type: ignore[arg-type]


def test_times_must_be_timezone_aware(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    naive = datetime(2026, 12, 1, 10, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        preview(repo, shop, conv, at=naive)
    with pytest.raises(TypeError, match="datetime"):
        preview(repo, shop, conv, at="2026-12-01")  # type: ignore[arg-type]
    for find in (repo.find_order_preview, repo.find_confirmed_order):
        with pytest.raises(ValueError, match="timezone-aware"):
            find(shop, conv, fp(), since=naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.confirmed_order_ids(shop, conv, since=naive)
    saved = preview(repo, shop, conv)
    with pytest.raises(ValueError, match="timezone-aware"):
        confirm(repo, shop, conv, saved.id, confirmed_at=naive)


def test_times_in_other_zones_are_stored_as_utc(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    tashkent = timezone(timedelta(hours=5))
    saved = preview(repo, shop, conv, at=datetime(2026, 12, 1, 15, 0, tzinfo=tashkent))
    assert saved.created_at == T0 and saved.created_at.tzinfo is UTC
    assert repo.find_order_preview(shop, conv, fp(), since=T0) == saved


@pytest.mark.parametrize("bad", [True, "1", 1.0])
@pytest.mark.parametrize(
    "call",
    [
        lambda repo, bad: repo.latest_customer_message_id(bad, 1),
        lambda repo, bad: repo.latest_customer_message_id(1, bad),
        lambda repo, bad: repo.find_order_preview(bad, 1, fp(), since=T0),
        lambda repo, bad: repo.find_confirmed_order(1, bad, fp(), since=T0),
        lambda repo, bad: repo.confirmed_order_ids(bad, 1, since=T0),
        lambda repo, bad: repo.save_order_preview(
            1, 1, fp(), TOTAL, after_message_id=bad, created_at=T0
        ),
        lambda repo, bad: repo.confirm_order_preview(1, 1, bad, ITEMS, TOTAL, confirmed_at=T0),
        lambda repo, bad: repo.catalog_version(bad),
    ],
)
def test_bad_ids_are_refused(repo: Repository, call: Callable[..., object], bad: object) -> None:
    with pytest.raises(TypeError):
        call(repo, bad)


def test_latest_customer_message_id(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    assert repo.latest_customer_message_id(shop, conv) is None
    first = say(repo, shop, "tg-1001", "Salom, kepka bormi?")
    say(repo, shop, "tg-1001", "Bor, 65 000 so'm.", role=Role.ASSISTANT)
    assert repo.latest_customer_message_id(shop, conv) == first
    say(repo, shop, "tg-2002", "Assalomu alaykum")  # another customer
    assert repo.latest_customer_message_id(shop, conv) == first
    second = say(repo, shop, "tg-1001", "Ha, 2 ta olaman")
    assert repo.latest_customer_message_id(shop, conv) == second > first
    other_shop = repo.create_tenant("other-shop", "Other Shop")
    assert repo.latest_customer_message_id(other_shop, conv) is None


def test_preview_methods_are_conversation_scoped() -> None:
    for name in (
        "latest_customer_message_id",
        "save_order_preview",
        "find_order_preview",
        "find_confirmed_order",
        "confirmed_order_ids",
        "confirm_order_preview",
    ):
        parameters = list(inspect.signature(getattr(Repository, name)).parameters)
        assert parameters[:3] == ["self", "tenant_id", "conversation_id"], name


# --- catalog version ------------------------------------------------------------------------


def product(sku: str, name: str = "Mahsulot", price_tiyin: int = 1_000_000) -> Product:
    return Product(sku=sku, name=name, price_tiyin=price_tiyin)


def test_catalog_version_goes_up_only_when_the_catalog_changes(repo: Repository, shop: int) -> None:
    other_shop = repo.create_tenant("other-shop", "Other Shop")
    assert repo.catalog_version(shop) == 0
    repo.replace_catalog(shop, [product("A-1"), product("B-1")], dry_run=True)
    assert repo.catalog_version(shop) == 0  # a dry run saves nothing
    repo.replace_catalog(shop, [product("A-1"), product("B-1")])
    assert repo.catalog_version(shop) == 1
    repo.replace_catalog(shop, [product("A-1"), product("B-1")])
    assert repo.catalog_version(shop) == 1  # the same file again changes nothing
    repo.replace_catalog(shop, [product("A-1", price_tiyin=1_100_000), product("B-1")])
    assert repo.catalog_version(shop) == 2  # a price changed
    repo.replace_catalog(shop, [product("A-1", price_tiyin=1_100_000)])
    assert repo.catalog_version(shop) == 3  # B-1 was deactivated
    repo.replace_catalog(shop, [product("A-1", price_tiyin=1_100_000)], dry_run=True)
    repo.replace_catalog(shop, [product("C-1")], dry_run=True)
    assert repo.catalog_version(shop) == 3
    assert repo.catalog_version(other_shop) == 0
    repo.replace_catalog(other_shop, [product("A-1")])
    assert (repo.catalog_version(shop), repo.catalog_version(other_shop)) == (3, 1)


def test_two_confirmations_at_once_create_one_order(engine: Engine) -> None:
    factory = make_session_factory(engine)
    repo = Repository(factory)
    shop = repo.create_tenant("demo-shop", "Demo Shop")
    conv = conversation(repo, shop)
    saved = preview(repo, shop, conv)
    other: list[tuple[int, bool]] = []

    def meanwhile(session: Session, flush_context: object, instances: object) -> None:
        # Another worker confirms the same preview after this one read it as unconfirmed
        # and before it writes its order (SQLite has no row lock to stop that).
        if not other and any(isinstance(obj, OrderRow) for obj in session.new):
            other.append((0, False))  # a marker, so the other worker does not recurse
            other[0] = confirm(repo, shop, conv, saved.id)

    event.listen(factory, "before_flush", meanwhile)
    try:
        late = confirm(repo, shop, conv, saved.id)
    finally:
        event.remove(factory, "before_flush", meanwhile)
    first_id, created = other[0]
    assert created is True
    assert late == (first_id, False)
    assert [order.id for order in repo.list_orders(shop)] == [first_id]
    assert repo.find_confirmed_order(shop, conv, fp(), since=T0) == first_id


def test_two_open_previews_of_one_order_make_one_order(repo: Repository, shop: int) -> None:
    # QA's interleaving: the summary was shown twice. Turn B finds no order yet, turn A
    # confirms the newer summary, then B goes on with the older one.
    conv = conversation(repo, shop)
    older = preview(repo, shop, conv, at=T0)
    newer = preview(repo, shop, conv, at=T0 + timedelta(minutes=1))
    since = T0 - timedelta(hours=3)
    assert repo.find_confirmed_order(shop, conv, fp(), since=since) is None  # B's check
    assert repo.find_order_preview(shop, conv, fp(), since=since) == newer  # A's summary
    order_id, created = confirm(repo, shop, conv, newer.id, repeat_since=since)
    assert created is True
    # A's order took every open summary of the same order with it ...
    assert repo.find_order_preview(shop, conv, fp(), since=since) is None
    # ... so B's older one names A's order, with or without the repeat check.
    assert confirm(repo, shop, conv, older.id, repeat_since=since) == (order_id, False)
    assert confirm(repo, shop, conv, older.id) == (order_id, False)
    assert [order.id for order in repo.list_orders(shop)] == [order_id]


def test_a_confirmed_order_inside_the_repeat_window_is_returned(
    repo: Repository, shop: int
) -> None:
    conv = conversation(repo, shop)
    first = preview(repo, shop, conv, at=T0)
    order_id, _ = confirm(repo, shop, conv, first.id, confirmed_at=T0)
    # A new summary of the same order, saved later (as after the repeat window).
    second = preview(repo, shop, conv, at=T0 + timedelta(hours=4))
    later = T0 + timedelta(hours=4, minutes=5)
    inside = later - timedelta(hours=5)
    assert confirm(repo, shop, conv, second.id, repeat_since=inside, confirmed_at=later) == (
        order_id,
        False,
    )
    assert repo.find_order_preview(shop, conv, fp(), since=T0) == second  # still open
    outside = later - timedelta(hours=3)
    new_id, created = confirm(repo, shop, conv, second.id, repeat_since=outside, confirmed_at=later)
    assert created is True and new_id != order_id
    assert [order.id for order in repo.list_orders(shop)] == [order_id, new_id]


def test_repeat_since_must_be_timezone_aware(repo: Repository, shop: int) -> None:
    conv = conversation(repo, shop)
    saved = preview(repo, shop, conv)
    with pytest.raises(ValueError, match="timezone-aware"):
        confirm(repo, shop, conv, saved.id, repeat_since=datetime(2026, 12, 1, 7, 0))
    assert repo.list_orders(shop) == []
