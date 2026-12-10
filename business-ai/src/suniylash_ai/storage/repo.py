"""Tenant-scoped data access.

Every method takes ``tenant_id`` (directly or on the :class:`Message`) and filters on
it, so one tenant can never read or change another tenant's rows. Queries are built
with the ORM only; no SQL text is assembled from input.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Select, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from suniylash_ai.catalog.matching import check_catalog_size
from suniylash_ai.catalog.products import Product, sku_key
from suniylash_ai.core.message import (
    Channel,
    Conversation,
    ConversationStatus,
    Message,
    Role,
    utc_now,
)
from suniylash_ai.core.validation import require_id
from suniylash_ai.storage.models import (
    MAX_CUSTOMER_NAME_LENGTH,
    MAX_CUSTOMER_PHONE_LENGTH,
    MAX_ORDER_NOTE_LENGTH,
    AuditRow,
    CatalogRow,
    ConversationRow,
    MessageRow,
    OrderPreviewRow,
    OrderRow,
    ProductRow,
    TenantRow,
)

# Order limits. Amounts are in the smallest currency unit and must fit a 64-bit column.
MAX_QTY = 10**6
MAX_UNIT_PRICE = 10**15
MAX_TOTAL_AMOUNT = 10**15
_CURRENCY_RE = re.compile(r"[A-Z]{3}")
# At most this many SKUs per get_products call (one SQL IN list).
MAX_SKU_LOOKUP = 500
# Order preview lookups read at most this many recent rows of one conversation.
_PREVIEW_ROWS = 50
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{64}")


class _AlreadyConfirmed(Exception):
    """Another confirmation of the same order preview got there first."""


class NotFound(LookupError):
    """The row does not exist, or does not belong to the given tenant."""


@dataclass(frozen=True)
class Tenant:
    id: int
    slug: str
    name: str
    settings: dict[str, Any]


@dataclass(frozen=True)
class StoredMessage:
    """Result of :meth:`Repository.store_message`."""

    id: int
    conversation_id: int
    created: bool  # False when the message was already stored (same external_message_id)


@dataclass(frozen=True)
class OrderItem:
    sku: str
    name: str
    qty: int
    unit_price: int  # smallest currency unit


@dataclass(frozen=True)
class Order:
    id: int
    tenant_id: int
    conversation_id: int | None
    status: str
    items: tuple[OrderItem, ...]
    total_amount: int  # smallest currency unit
    currency: str
    customer_name: str | None
    customer_phone: str | None
    note: str | None
    created_at: datetime


@dataclass(frozen=True)
class ImportReport:
    """What :meth:`Repository.replace_catalog` changed (or would change, on a dry run)."""

    added: int
    updated: int
    deactivated: int
    unchanged: int = 0


@dataclass(frozen=True)
class OrderPreview:
    """An order summary shown to the customer to confirm (see ``order_previews``)."""

    id: int
    fingerprint: str
    total: int
    created_at: datetime
    after_message_id: int | None  # the customer's latest message when it was made
    order_id: int | None  # set once the customer confirmed and the order was created
    confirmed_at: datetime | None


@dataclass(frozen=True)
class AuditEntry:
    id: int
    tenant_id: int
    conversation_id: int | None
    actor: str
    action: str
    details: dict[str, Any]
    created_at: datetime


def as_utc(value: datetime) -> datetime:
    """Return ``value`` as an aware UTC datetime. Naive values (SQLite) are UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_empty(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _optional_text(name: str, value: object, max_length: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    if len(value) > max_length:
        raise ValueError(f"{name} must be at most {max_length} characters")
    return value


def _check_limit(limit: object) -> int:
    if not _is_int(limit) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    return limit


def _to_conversation(row: ConversationRow) -> Conversation:
    return Conversation(
        id=row.id,
        tenant_id=row.tenant_id,
        channel=Channel(row.channel),
        external_user_id=row.external_user_id,
        status=ConversationStatus(row.status),
        created_at=as_utc(row.created_at),
        updated_at=as_utc(row.updated_at),
    )


def _to_message(row: MessageRow, conv: ConversationRow) -> Message:
    return Message(
        tenant_id=row.tenant_id,
        channel=Channel(conv.channel),
        external_user_id=conv.external_user_id,
        role=Role(row.role),
        text=row.text,
        language=row.language,
        external_message_id=row.external_message_id,
        meta=dict(row.meta or {}),
        created_at=as_utc(row.created_at),
    )


def _product_values(product: Product) -> dict[str, Any]:
    """The columns of a products row that come from ``product``."""
    return {
        "sku": product.sku,
        "name": product.name,
        "aliases": list(product.aliases),
        "category": product.category,
        "price_tiyin": product.price_tiyin,
        "currency": product.currency,
        "stock": product.stock,
        "unit": product.unit,
        "active": product.active,
    }


# The products columns that make a Product, in product_from_row's order.
_PRODUCT_COLUMNS = (
    ProductRow.sku,
    ProductRow.name,
    ProductRow.aliases,
    ProductRow.category,
    ProductRow.price_tiyin,
    ProductRow.currency,
    ProductRow.stock,
    ProductRow.unit,
    ProductRow.active,
)


def product_from_row(row: Sequence[Any]) -> Product:
    """The :class:`Product` for one row of :meth:`Repository.product_rows`. It checks
    every field again, which is CPU work: async code does it off the event loop."""
    sku, name, aliases, category, price_tiyin, currency, stock, unit, active = row
    return Product(
        sku=sku,
        name=name,
        aliases=tuple(aliases or ()),
        category=category,
        price_tiyin=price_tiyin,
        currency=currency,
        stock=stock,
        unit=unit,
        active=active,
    )


def _to_product(row: ProductRow) -> Product:
    return product_from_row([getattr(row, column.key) for column in _PRODUCT_COLUMNS])


def _catalog_items(products: Iterable[Product]) -> list[Product]:
    if isinstance(products, str | bytes | Mapping):
        raise TypeError("products must be a collection of Product objects")
    items = list(products)
    seen: set[str] = set()
    for product in items:
        if not isinstance(product, Product):
            raise TypeError("products must be a collection of Product objects")
        if product.key in seen:
            raise ValueError(f"SKU {product.sku!r} appears more than once")
        seen.add(product.key)
    return items


def _to_preview(row: OrderPreviewRow) -> OrderPreview:
    return OrderPreview(
        id=row.id,
        fingerprint=row.fingerprint,
        total=row.total,
        created_at=as_utc(row.created_at),
        after_message_id=row.preview_after_message_id,
        order_id=row.order_id,
        confirmed_at=None if row.confirmed_at is None else as_utc(row.confirmed_at),
    )


def _aware_utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _fingerprint(value: object) -> str:
    if not isinstance(value, str) or not _FINGERPRINT_RE.fullmatch(value):
        raise ValueError("fingerprint must be 64 lower-case hex characters (sha256)")
    return value


def _previews_query(
    tenant_id: int, conversation_id: int, fingerprint: str | None, *, confirmed: bool
) -> Select[tuple[OrderPreviewRow]]:
    query = select(OrderPreviewRow).where(
        OrderPreviewRow.tenant_id == tenant_id,
        OrderPreviewRow.conversation_id == conversation_id,
        OrderPreviewRow.order_id.is_not(None) if confirmed else OrderPreviewRow.order_id.is_(None),
    )
    if fingerprint is not None:
        query = query.where(OrderPreviewRow.fingerprint == _fingerprint(fingerprint))
    return query.order_by(OrderPreviewRow.id.desc()).limit(_PREVIEW_ROWS)


def _confirmed_since(previews: Iterable[OrderPreview], since: datetime) -> int | None:
    """The order id of the newest preview confirmed at or after ``since``."""
    for preview in previews:
        if preview.confirmed_at is not None and preview.confirmed_at >= since:
            return preview.order_id
    return None


def _validate_items(items: Sequence[Mapping[str, Any]]) -> list[OrderItem]:
    if isinstance(items, str | bytes) or not isinstance(items, Sequence) or not items:
        raise ValueError("an order needs at least one item")
    parsed: list[OrderItem] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"item {index} must be a mapping")
        missing = {"sku", "name", "qty", "unit_price"} - item.keys()
        if missing:
            raise ValueError(f"item {index} is missing {', '.join(sorted(missing))}")
        qty, unit_price = item["qty"], item["unit_price"]
        if not _is_int(qty) or not 0 < qty <= MAX_QTY:
            raise ValueError(f"item {index}: qty must be an integer from 1 to {MAX_QTY}")
        if not _is_int(unit_price) or not 0 <= unit_price <= MAX_UNIT_PRICE:
            raise ValueError(
                f"item {index}: unit_price must be an integer from 0 to {MAX_UNIT_PRICE}"
            )
        parsed.append(
            OrderItem(
                sku=_non_empty(f"item {index} sku", item["sku"]),
                name=_non_empty(f"item {index} name", item["name"]),
                qty=qty,
                unit_price=unit_price,
            )
        )
    return parsed


def _new_order_row(
    tenant_id: int,
    conversation_id: int | None,
    items: Sequence[Mapping[str, Any]],
    total_amount: int,
    currency: str,
    customer_name: str | None,
    customer_phone: str | None,
    note: str | None,
) -> OrderRow:
    """A checked, not yet added order row (see :meth:`Repository.create_order`)."""
    parsed = _validate_items(items)
    if not _is_int(total_amount) or not 0 <= total_amount <= MAX_TOTAL_AMOUNT:
        raise ValueError(f"total_amount must be an integer from 0 to {MAX_TOTAL_AMOUNT}")
    expected = sum(item.qty * item.unit_price for item in parsed)
    if total_amount != expected:
        raise ValueError(f"total_amount {total_amount} does not match items total {expected}")
    if not isinstance(currency, str) or not _CURRENCY_RE.fullmatch(currency):
        raise ValueError("currency must be a 3-letter upper-case code such as UZS")
    return OrderRow(
        tenant_id=tenant_id,
        conversation_id=conversation_id,
        status="new",
        items=[
            {"sku": i.sku, "name": i.name, "qty": i.qty, "unit_price": i.unit_price} for i in parsed
        ],
        total_amount=total_amount,
        currency=currency,
        customer_name=_optional_text("customer_name", customer_name, MAX_CUSTOMER_NAME_LENGTH),
        customer_phone=_optional_text("customer_phone", customer_phone, MAX_CUSTOMER_PHONE_LENGTH),
        note=_optional_text("note", note, MAX_ORDER_NOTE_LENGTH),
    )


class Repository:
    """Storage operations. Each call runs in its own short transaction(s); only
    ``add_message`` uses two (see its docstring)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory
        # Identifies this repository's database in process-wide caches (see
        # TenantScope.search_products), so equal tenant ids of two databases never mix.
        self.cache_token = object()

    # --- tenants -------------------------------------------------------------------

    def create_tenant(self, slug: str, name: str, settings: Mapping[str, Any] | None = None) -> int:
        _non_empty("slug", slug)
        _non_empty("name", name)
        row = TenantRow(slug=slug, name=name, settings=dict(settings or {}))
        try:
            with self._session_factory() as session, session.begin():
                session.add(row)
                session.flush()
                return row.id
        except IntegrityError as exc:
            raise ValueError(f"tenant slug {slug!r} already exists") from exc

    def get_tenant_id(self, slug: str) -> int | None:
        with self._session_factory() as session:
            return session.scalar(select(TenantRow.id).where(TenantRow.slug == slug))

    def get_tenant(self, tenant_id: int) -> Tenant:
        """The tenant with a copy of its settings; raises NotFound if it does not exist."""
        require_id("tenant_id", tenant_id)
        with self._session_factory() as session:
            row = session.get(TenantRow, tenant_id)
            if row is None:
                raise NotFound(f"tenant {tenant_id} not found")
            return Tenant(
                id=row.id,
                slug=row.slug,
                name=row.name,
                settings=copy.deepcopy(dict(row.settings or {})),
            )

    # --- conversations ---------------------------------------------------------------

    def get_or_create_conversation(
        self, tenant_id: int, channel: Channel | str, external_user_id: str
    ) -> Conversation:
        require_id("tenant_id", tenant_id)
        channel = Channel(channel)
        _non_empty("external_user_id", external_user_id)
        existing = self._find_conversation(tenant_id, channel, external_user_id)
        if existing is not None:
            return existing
        try:
            with self._session_factory() as session, session.begin():
                self._require_tenant(session, tenant_id)
                now = utc_now()
                row = ConversationRow(
                    tenant_id=tenant_id,
                    channel=channel.value,
                    external_user_id=external_user_id,
                    status=ConversationStatus.OPEN.value,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
                session.flush()
                return _to_conversation(row)
        except IntegrityError:
            # Another writer created the same conversation between our read and insert.
            existing = self._find_conversation(tenant_id, channel, external_user_id)
            if existing is None:
                raise
            return existing

    def get_conversation(self, tenant_id: int, conversation_id: int) -> Conversation:
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        with self._session_factory() as session:
            return _to_conversation(self._load_conversation(session, tenant_id, conversation_id))

    def set_conversation_status(
        self, tenant_id: int, conversation_id: int, status: ConversationStatus | str
    ) -> Conversation:
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        status = ConversationStatus(status)
        with self._session_factory() as session, session.begin():
            row = self._load_conversation(session, tenant_id, conversation_id)
            row.status = status.value
            row.updated_at = utc_now()
            session.flush()
            return _to_conversation(row)

    # --- messages --------------------------------------------------------------------

    def add_message(self, message: Message) -> int:
        """Store ``message`` in its conversation (created if needed); return the row id.

        If a message with the same ``external_message_id`` is already stored in that
        conversation (a channel delivered the same webhook twice), nothing is inserted
        and the existing row id is returned.

        This deliberately uses two transactions: the conversation is found or created
        first (committed on its own, so concurrent first messages from one customer
        resolve to one conversation), then the message is inserted and the
        conversation's ``updated_at`` bumped together. If the second step fails, the
        conversation may exist with no new message, but no partial message is stored.

        :meth:`store_message` does the same and also says whether a row was inserted.
        """
        return self.store_message(message).id

    def store_message(self, message: Message) -> StoredMessage:
        """Store ``message`` like :meth:`add_message`; also return its conversation id and
        ``created``, which is False when the same ``external_message_id`` was already
        stored in that conversation (a channel retry) and nothing was inserted."""
        if not isinstance(message, Message):
            raise TypeError("message must be a Message")
        require_id("tenant_id", message.tenant_id)
        conversation = self.get_or_create_conversation(
            message.tenant_id, message.channel, message.external_user_id
        )
        try:
            message_id, created = self._insert_message(message, conversation.id)
        except IntegrityError:
            # A concurrent duplicate webhook won the race on the unique index.
            if message.external_message_id is None:
                raise
            with self._session_factory() as session:
                existing = self._find_message_id(
                    session, message.tenant_id, conversation.id, message.external_message_id
                )
            if existing is None:
                raise
            return StoredMessage(existing, conversation.id, created=False)
        return StoredMessage(message_id, conversation.id, created=created)

    def _insert_message(self, message: Message, conversation_id: int) -> tuple[int, bool]:
        with self._session_factory() as session, session.begin():
            conv_row = self._load_conversation(session, message.tenant_id, conversation_id)
            if message.external_message_id is not None:
                existing = self._find_message_id(
                    session, message.tenant_id, conversation_id, message.external_message_id
                )
                if existing is not None:
                    return existing, False
            row = MessageRow(
                tenant_id=message.tenant_id,
                conversation_id=conversation_id,
                role=message.role.value,
                text=message.text,
                language=message.language,
                external_message_id=message.external_message_id,
                meta=dict(message.meta),
                created_at=as_utc(message.created_at),
            )
            session.add(row)
            conv_row.updated_at = utc_now()
            session.flush()
            return row.id, True

    def list_messages(self, tenant_id: int, conversation_id: int, limit: int = 50) -> list[Message]:
        """The last ``limit`` messages, oldest first. Empty for another tenant's conversation."""
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        _check_limit(limit)
        with self._session_factory() as session:
            conv = session.scalar(
                select(ConversationRow).where(
                    ConversationRow.id == conversation_id,
                    ConversationRow.tenant_id == tenant_id,
                )
            )
            if conv is None:
                return []
            rows = session.scalars(
                select(MessageRow)
                .where(
                    MessageRow.tenant_id == tenant_id,
                    MessageRow.conversation_id == conversation_id,
                )
                .order_by(MessageRow.created_at.desc(), MessageRow.id.desc())
                .limit(limit)
            ).all()
            return [
                Message(
                    tenant_id=row.tenant_id,
                    channel=Channel(conv.channel),
                    external_user_id=conv.external_user_id,
                    role=Role(row.role),
                    text=row.text,
                    language=row.language,
                    external_message_id=row.external_message_id,
                    meta=dict(row.meta or {}),
                    created_at=as_utc(row.created_at),
                )
                for row in reversed(rows)
            ]

    def count_messages(self, tenant_id: int, conversation_id: int) -> int:
        """How many messages the conversation holds; 0 for another tenant's conversation."""
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        with self._session_factory() as session:
            count = session.scalar(
                select(func.count())
                .select_from(MessageRow)
                .where(
                    MessageRow.tenant_id == tenant_id,
                    MessageRow.conversation_id == conversation_id,
                )
            )
            return int(count or 0)

    def history(self, tenant_id: int, conversation_id: int, limit: int = 50) -> list[Message]:
        """The last ``limit`` messages in the order they were stored (row id), oldest first.

        Unlike :meth:`list_messages`, which sorts by ``created_at`` (set by each channel's
        clock), this is the order the messages were processed in, so a conversation
        replayed from it only ever grows at the end. Empty for another tenant's
        conversation.
        """
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        _check_limit(limit)
        with self._session_factory() as session:
            conv = session.scalar(
                select(ConversationRow).where(
                    ConversationRow.id == conversation_id,
                    ConversationRow.tenant_id == tenant_id,
                )
            )
            if conv is None:
                return []
            rows = session.scalars(
                select(MessageRow)
                .where(
                    MessageRow.tenant_id == tenant_id,
                    MessageRow.conversation_id == conversation_id,
                )
                .order_by(MessageRow.id.desc())
                .limit(limit)
            ).all()
            return [_to_message(row, conv) for row in reversed(rows)]

    # --- orders ----------------------------------------------------------------------

    def create_order(
        self,
        tenant_id: int,
        items: Sequence[Mapping[str, Any]],
        total_amount: int,
        conversation_id: int | None = None,
        currency: str = "UZS",
        customer_name: str | None = None,
        customer_phone: str | None = None,
        note: str | None = None,
    ) -> int:
        """Validate and store a new order; return its id.

        Amounts are integers in the smallest currency unit. ``total_amount`` must equal
        the sum of ``qty * unit_price`` and be at most ``MAX_TOTAL_AMOUNT``.
        """
        require_id("tenant_id", tenant_id)
        if conversation_id is not None:
            require_id("conversation_id", conversation_id)
        row = _new_order_row(
            tenant_id,
            conversation_id,
            items,
            total_amount,
            currency,
            customer_name,
            customer_phone,
            note,
        )
        with self._session_factory() as session, session.begin():
            self._require_tenant(session, tenant_id)
            if conversation_id is not None:
                self._load_conversation(session, tenant_id, conversation_id)
            session.add(row)
            session.flush()
            return row.id

    def list_orders(self, tenant_id: int, limit: int = 100) -> list[Order]:
        """This tenant's most recent ``limit`` orders, returned oldest first."""
        require_id("tenant_id", tenant_id)
        _check_limit(limit)
        with self._session_factory() as session:
            rows = session.scalars(
                select(OrderRow)
                .where(OrderRow.tenant_id == tenant_id)
                .order_by(OrderRow.created_at.desc(), OrderRow.id.desc())
                .limit(limit)
            ).all()
            rows = list(reversed(rows))
            return [
                Order(
                    id=row.id,
                    tenant_id=row.tenant_id,
                    conversation_id=row.conversation_id,
                    status=row.status,
                    items=tuple(OrderItem(**item) for item in row.items),
                    total_amount=row.total_amount,
                    currency=row.currency,
                    customer_name=row.customer_name,
                    customer_phone=row.customer_phone,
                    note=row.note,
                    created_at=as_utc(row.created_at),
                )
                for row in rows
            ]

    # --- catalog ---------------------------------------------------------------------

    def replace_catalog(
        self, tenant_id: int, products: Iterable[Product], *, dry_run: bool = False
    ) -> ImportReport:
        """Make ``products`` this tenant's catalog and report what changed.

        Products are matched to stored rows by SKU, ignoring letter case: new SKUs are
        added, changed rows updated (a returning SKU is made active again), and active
        SKUs missing from ``products`` are deactivated. Rows are never deleted, because
        past orders name their SKUs. If anything changed, the tenant's catalog version
        goes up by one (see :meth:`catalog_version`). Everything happens in one
        transaction; with ``dry_run`` the report is worked out and nothing is saved.
        Raises ``ValueError`` if a SKU appears twice in ``products``, and
        ``CatalogTooLarge`` (a ``ValueError``) if the catalog has more different words
        than search can keep prepared (see ``catalog.check_catalog_size``); every
        importer comes through here, so none can skip that check.
        """
        require_id("tenant_id", tenant_id)
        items = _catalog_items(products)
        check_catalog_size(items)
        now = utc_now()
        with self._session_factory() as session:
            self._require_tenant(session, tenant_id)
            rows = session.scalars(
                select(ProductRow).where(ProductRow.tenant_id == tenant_id)
            ).all()
            by_key = {row.sku_key: row for row in rows}
            added = updated = unchanged = deactivated = 0
            for product in items:
                values = _product_values(product)
                row = by_key.get(product.key)
                if row is None:
                    session.add(
                        ProductRow(
                            tenant_id=tenant_id, sku_key=product.key, updated_at=now, **values
                        )
                    )
                    added += 1
                elif any(getattr(row, column) != value for column, value in values.items()):
                    for column, value in values.items():
                        setattr(row, column, value)
                    row.updated_at = now
                    updated += 1
                else:
                    unchanged += 1
            kept = {product.key for product in items}
            for row in rows:
                if row.active and row.sku_key not in kept:
                    row.active = False
                    row.updated_at = now
                    deactivated += 1
            if added or updated or deactivated:
                catalog = session.get(CatalogRow, tenant_id)
                if catalog is None:
                    session.add(CatalogRow(tenant_id=tenant_id, version=1, updated_at=now))
                else:
                    catalog.version += 1
                    catalog.updated_at = now
            if dry_run:
                session.rollback()
            else:
                session.commit()
        return ImportReport(added, updated, deactivated, unchanged)

    def catalog_version(self, tenant_id: int) -> int:
        """How many times an import has changed this tenant's catalog (0: never)."""
        require_id("tenant_id", tenant_id)
        with self._session_factory() as session:
            version = session.scalar(
                select(CatalogRow.version).where(CatalogRow.tenant_id == tenant_id)
            )
            return int(version or 0)

    def list_products(self, tenant_id: int, active_only: bool = True) -> list[Product]:
        """This tenant's products in the order they were first imported; only the
        active ones unless ``active_only`` is False."""
        return [product_from_row(row) for row in self.product_rows(tenant_id, active_only)]

    def product_rows(self, tenant_id: int, active_only: bool = True) -> list[tuple[Any, ...]]:
        """:meth:`list_products` as plain column values, one tuple per product (see
        :func:`product_from_row`). Reading them is the cheap part of loading a catalog,
        so async code reads them on its event loop and makes the products elsewhere."""
        require_id("tenant_id", tenant_id)
        query = select(*_PRODUCT_COLUMNS).where(ProductRow.tenant_id == tenant_id)
        if active_only:
            query = query.where(ProductRow.active.is_(True))
        with self._session_factory() as session:
            return [tuple(row) for row in session.execute(query.order_by(ProductRow.id))]

    def get_products(self, tenant_id: int, skus: Iterable[str]) -> dict[str, Product]:
        """This tenant's products with the given SKUs, active or not, keyed by each SKU
        exactly as it was passed. SKUs match ignoring letter case; unknown SKUs and
        other tenants' products are left out."""
        require_id("tenant_id", tenant_id)
        if isinstance(skus, str | bytes):
            raise TypeError("skus must be a collection of SKUs, not one string")
        wanted = list(skus)
        if not all(isinstance(sku, str) for sku in wanted):
            raise TypeError("each SKU must be a string")
        if len(wanted) > MAX_SKU_LOOKUP:
            raise ValueError(f"at most {MAX_SKU_LOOKUP} SKUs can be looked up at once")
        keys = {sku: sku_key(sku) for sku in wanted}
        if not keys:
            return {}
        with self._session_factory() as session:
            rows = session.scalars(
                select(ProductRow).where(
                    ProductRow.tenant_id == tenant_id,
                    ProductRow.sku_key.in_(set(keys.values())),
                )
            ).all()
            found = {row.sku_key: _to_product(row) for row in rows}
        return {sku: found[key] for sku, key in keys.items() if key in found}

    # --- order previews --------------------------------------------------------------

    def latest_customer_message_id(self, tenant_id: int, conversation_id: int) -> int | None:
        """The id of the customer's latest message in the conversation, or None."""
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        with self._session_factory() as session:
            return session.scalar(
                select(func.max(MessageRow.id)).where(
                    MessageRow.tenant_id == tenant_id,
                    MessageRow.conversation_id == conversation_id,
                    MessageRow.role == Role.CUSTOMER.value,
                )
            )

    def save_order_preview(
        self,
        tenant_id: int,
        conversation_id: int,
        fingerprint: str,
        total: int,
        *,
        after_message_id: int | None,
        created_at: datetime,
    ) -> OrderPreview:
        """Remember that the customer was shown the order with this fingerprint."""
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        if after_message_id is not None:
            require_id("after_message_id", after_message_id)
        if not _is_int(total) or not 0 <= total <= MAX_TOTAL_AMOUNT:
            raise ValueError(f"total must be an integer from 0 to {MAX_TOTAL_AMOUNT}")
        row = OrderPreviewRow(
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            fingerprint=_fingerprint(fingerprint),
            total=total,
            created_at=_aware_utc("created_at", created_at),
            preview_after_message_id=after_message_id,
        )
        with self._session_factory() as session, session.begin():
            self._load_conversation(session, tenant_id, conversation_id)
            session.add(row)
            session.flush()
            return _to_preview(row)

    def _recent_previews(
        self, tenant_id: int, conversation_id: int, fingerprint: str | None, *, confirmed: bool
    ) -> list[OrderPreview]:
        """The newest previews in the conversation that were (or were not yet)
        confirmed, at most ``_PREVIEW_ROWS``. Times are compared by the callers, in
        Python, because SQLite keeps no time zone."""
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        query = _previews_query(tenant_id, conversation_id, fingerprint, confirmed=confirmed)
        with self._session_factory() as session:
            return [_to_preview(row) for row in session.scalars(query).all()]  # newest first

    def find_order_preview(
        self, tenant_id: int, conversation_id: int, fingerprint: str, *, since: datetime
    ) -> OrderPreview | None:
        """The newest not yet confirmed preview of this order made at or after ``since``."""
        fingerprint = _fingerprint(fingerprint)
        since = _aware_utc("since", since)
        previews = self._recent_previews(tenant_id, conversation_id, fingerprint, confirmed=False)
        for preview in previews:
            if preview.created_at >= since:
                return preview
        return None

    def find_confirmed_order(
        self, tenant_id: int, conversation_id: int, fingerprint: str, *, since: datetime
    ) -> int | None:
        """The id of an order created from this exact order (same fingerprint) in the
        conversation at or after ``since``, or None."""
        fingerprint = _fingerprint(fingerprint)
        since = _aware_utc("since", since)
        previews = self._recent_previews(tenant_id, conversation_id, fingerprint, confirmed=True)
        return _confirmed_since(previews, since)

    def confirmed_order_ids(
        self, tenant_id: int, conversation_id: int, *, since: datetime
    ) -> list[int]:
        """Ids of the orders confirmed in the conversation at or after ``since``, newest
        first."""
        since = _aware_utc("since", since)
        return [
            preview.order_id
            for preview in self._recent_previews(tenant_id, conversation_id, None, confirmed=True)
            if preview.order_id is not None
            and preview.confirmed_at is not None
            and preview.confirmed_at >= since
        ]

    def confirm_order_preview(
        self,
        tenant_id: int,
        conversation_id: int,
        preview_id: int,
        items: Sequence[Mapping[str, Any]],
        total_amount: int,
        *,
        currency: str = "UZS",
        customer_name: str | None = None,
        customer_phone: str | None = None,
        note: str | None = None,
        confirmed_at: datetime,
        repeat_since: datetime | None = None,
    ) -> tuple[int, bool]:
        """Create the order for a preview and mark the preview confirmed, in one
        transaction. Returns ``(order_id, created)``. Nothing is created, and an existing
        order's id comes back with False, when the preview was already confirmed or, with
        ``repeat_since``, when an order with the same fingerprint was confirmed in the
        conversation at or after that time. The total must equal the preview's (the
        fingerprint covers the rest).

        Confirmations in one conversation run one at a time. The transaction starts by
        writing to the conversation's row, so on SQLite it holds the database's write
        lock before it reads anything, and on Postgres a lock on that row; the checks
        above then see every confirmation that finished before. The new order claims
        every open preview of the same fingerprint in the conversation, so none of them
        can make a second order. Should this preview still turn out to belong to another
        order, this one is rolled back and that one returned.
        """
        require_id("tenant_id", tenant_id)
        require_id("conversation_id", conversation_id)
        require_id("preview_id", preview_id)
        confirmed_at = _aware_utc("confirmed_at", confirmed_at)
        if repeat_since is not None:
            repeat_since = _aware_utc("repeat_since", repeat_since)
        row = _new_order_row(
            tenant_id,
            conversation_id,
            items,
            total_amount,
            currency,
            customer_name,
            customer_phone,
            note,
        )
        try:
            with self._session_factory() as session, session.begin():
                self._lock_conversation(session, tenant_id, conversation_id)
                preview = session.scalar(
                    select(OrderPreviewRow).where(
                        OrderPreviewRow.id == preview_id,
                        OrderPreviewRow.tenant_id == tenant_id,
                        OrderPreviewRow.conversation_id == conversation_id,
                    )
                )
                if preview is None:
                    raise NotFound(f"order preview {preview_id} not found in this conversation")
                if preview.order_id is not None:
                    return preview.order_id, False
                if repeat_since is not None:
                    confirmed = session.scalars(
                        _previews_query(
                            tenant_id, conversation_id, preview.fingerprint, confirmed=True
                        )
                    ).all()
                    earlier = _confirmed_since(map(_to_preview, confirmed), repeat_since)
                    if earlier is not None:
                        return earlier, False
                if preview.total != total_amount:
                    raise ValueError("total_amount differs from the confirmed preview")
                session.add(row)
                session.flush()
                session.execute(
                    update(OrderPreviewRow)
                    .where(
                        OrderPreviewRow.tenant_id == tenant_id,
                        OrderPreviewRow.conversation_id == conversation_id,
                        OrderPreviewRow.fingerprint == preview.fingerprint,
                        OrderPreviewRow.order_id.is_(None),
                    )
                    .values(order_id=row.id, confirmed_at=confirmed_at)
                    .execution_options(synchronize_session=False)
                )
                claimed_by = session.scalar(
                    select(OrderPreviewRow.order_id).where(OrderPreviewRow.id == preview_id)
                )
                if claimed_by == row.id:
                    return row.id, True
                raise _AlreadyConfirmed  # rolls this order back
        except _AlreadyConfirmed:
            pass
        with self._session_factory() as session:
            winner = session.scalar(
                select(OrderPreviewRow.order_id).where(OrderPreviewRow.id == preview_id)
            )
        if winner is None:  # cannot happen: the claim failed because it was set
            raise NotFound(f"order preview {preview_id} lost its order")
        return winner, False

    @staticmethod
    def _lock_conversation(session: Session, tenant_id: int, conversation_id: int) -> None:
        """Write to the conversation's row (changing nothing) as the transaction's first
        statement, so the rest of the transaction runs alone for this conversation."""
        locked = session.execute(
            update(ConversationRow)
            .where(ConversationRow.id == conversation_id, ConversationRow.tenant_id == tenant_id)
            .values(updated_at=ConversationRow.updated_at)
            .execution_options(synchronize_session=False)
        ).rowcount
        if locked != 1:
            raise NotFound(f"conversation {conversation_id} not found for tenant {tenant_id}")

    # --- audit log -------------------------------------------------------------------

    def log_audit(
        self,
        tenant_id: int,
        actor: str,
        action: str,
        details: Mapping[str, Any] | None = None,
        conversation_id: int | None = None,
    ) -> int:
        require_id("tenant_id", tenant_id)
        if conversation_id is not None:
            require_id("conversation_id", conversation_id)
        _non_empty("actor", actor)
        _non_empty("action", action)
        with self._session_factory() as session, session.begin():
            self._require_tenant(session, tenant_id)
            if conversation_id is not None:
                self._load_conversation(session, tenant_id, conversation_id)
            row = AuditRow(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                actor=actor,
                action=action,
                details=dict(details or {}),
            )
            session.add(row)
            session.flush()
            return row.id

    def list_audit(self, tenant_id: int, limit: int = 100) -> list[AuditEntry]:
        """This tenant's latest ``limit`` audit entries, newest first."""
        require_id("tenant_id", tenant_id)
        _check_limit(limit)
        with self._session_factory() as session:
            rows = session.scalars(
                select(AuditRow)
                .where(AuditRow.tenant_id == tenant_id)
                .order_by(AuditRow.created_at.desc(), AuditRow.id.desc())
                .limit(limit)
            ).all()
            return [
                AuditEntry(
                    id=row.id,
                    tenant_id=row.tenant_id,
                    conversation_id=row.conversation_id,
                    actor=row.actor,
                    action=row.action,
                    details=dict(row.details or {}),
                    created_at=as_utc(row.created_at),
                )
                for row in rows
            ]

    # --- helpers ---------------------------------------------------------------------

    def _find_conversation(
        self, tenant_id: int, channel: Channel, external_user_id: str
    ) -> Conversation | None:
        with self._session_factory() as session:
            row = session.scalar(
                select(ConversationRow).where(
                    ConversationRow.tenant_id == tenant_id,
                    ConversationRow.channel == channel.value,
                    ConversationRow.external_user_id == external_user_id,
                )
            )
            return None if row is None else _to_conversation(row)

    @staticmethod
    def _find_message_id(
        session: Session, tenant_id: int, conversation_id: int, external_message_id: str
    ) -> int | None:
        return session.scalar(
            select(MessageRow.id).where(
                MessageRow.tenant_id == tenant_id,
                MessageRow.conversation_id == conversation_id,
                MessageRow.external_message_id == external_message_id,
            )
        )

    @staticmethod
    def _require_tenant(session: Session, tenant_id: int) -> None:
        if session.get(TenantRow, tenant_id) is None:
            raise NotFound(f"tenant {tenant_id} not found")

    @staticmethod
    def _load_conversation(
        session: Session, tenant_id: int, conversation_id: int
    ) -> ConversationRow:
        row = session.scalar(
            select(ConversationRow).where(
                ConversationRow.id == conversation_id,
                ConversationRow.tenant_id == tenant_id,
            )
        )
        if row is None:
            raise NotFound(f"conversation {conversation_id} not found for tenant {tenant_id}")
        return row
