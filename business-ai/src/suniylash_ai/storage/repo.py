"""Tenant-scoped data access.

Every method takes ``tenant_id`` (directly or on the :class:`Message`) and filters on
it, so one tenant can never read or change another tenant's rows. Queries are built
with the ORM only; no SQL text is assembled from input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from suniylash_ai.core.message import (
    Channel,
    Conversation,
    ConversationStatus,
    Message,
    Role,
    utc_now,
)
from suniylash_ai.storage.models import (
    AuditRow,
    ConversationRow,
    MessageRow,
    OrderRow,
    TenantRow,
)


class NotFound(LookupError):
    """The row does not exist, or does not belong to the given tenant."""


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
        if not _is_int(qty) or qty <= 0:
            raise ValueError(f"item {index}: qty must be a positive integer")
        if not _is_int(unit_price) or unit_price < 0:
            raise ValueError(f"item {index}: unit_price must be a non-negative integer")
        parsed.append(
            OrderItem(
                sku=_non_empty(f"item {index} sku", item["sku"]),
                name=_non_empty(f"item {index} name", item["name"]),
                qty=qty,
                unit_price=unit_price,
            )
        )
    return parsed


class Repository:
    """Storage operations. Each call runs in its own short transaction."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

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

    # --- conversations ---------------------------------------------------------------

    def get_or_create_conversation(
        self, tenant_id: int, channel: Channel | str, external_user_id: str
    ) -> Conversation:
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
        with self._session_factory() as session:
            return _to_conversation(self._load_conversation(session, tenant_id, conversation_id))

    def set_conversation_status(
        self, tenant_id: int, conversation_id: int, status: ConversationStatus | str
    ) -> Conversation:
        status = ConversationStatus(status)
        with self._session_factory() as session, session.begin():
            row = self._load_conversation(session, tenant_id, conversation_id)
            row.status = status.value
            row.updated_at = utc_now()
            session.flush()
            return _to_conversation(row)

    # --- messages --------------------------------------------------------------------

    def add_message(self, message: Message) -> int:
        """Store ``message`` in its conversation (created if needed); return the row id."""
        conversation = self.get_or_create_conversation(
            message.tenant_id, message.channel, message.external_user_id
        )
        with self._session_factory() as session, session.begin():
            conv_row = self._load_conversation(session, message.tenant_id, conversation.id)
            row = MessageRow(
                tenant_id=message.tenant_id,
                conversation_id=conversation.id,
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
            return row.id

    def list_messages(self, tenant_id: int, conversation_id: int, limit: int = 50) -> list[Message]:
        """The last ``limit`` messages, oldest first. Empty for another tenant's conversation."""
        if not _is_int(limit) or limit <= 0:
            raise ValueError("limit must be a positive integer")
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
        parsed = _validate_items(items)
        if not _is_int(total_amount):
            raise ValueError("total_amount must be an integer")
        expected = sum(item.qty * item.unit_price for item in parsed)
        if total_amount != expected:
            raise ValueError(f"total_amount {total_amount} does not match items total {expected}")
        _non_empty("currency", currency)
        with self._session_factory() as session, session.begin():
            self._require_tenant(session, tenant_id)
            if conversation_id is not None:
                self._load_conversation(session, tenant_id, conversation_id)
            row = OrderRow(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                status="new",
                items=[
                    {
                        "sku": i.sku,
                        "name": i.name,
                        "qty": i.qty,
                        "unit_price": i.unit_price,
                    }
                    for i in parsed
                ],
                total_amount=total_amount,
                currency=currency,
                customer_name=customer_name,
                customer_phone=customer_phone,
                note=note,
            )
            session.add(row)
            session.flush()
            return row.id

    def list_orders(self, tenant_id: int) -> list[Order]:
        """This tenant's orders, oldest first."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(OrderRow)
                .where(OrderRow.tenant_id == tenant_id)
                .order_by(OrderRow.created_at, OrderRow.id)
            ).all()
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

    # --- audit log -------------------------------------------------------------------

    def log_audit(
        self,
        tenant_id: int,
        actor: str,
        action: str,
        details: Mapping[str, Any] | None = None,
        conversation_id: int | None = None,
    ) -> int:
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
        if not _is_int(limit) or limit <= 0:
            raise ValueError("limit must be a positive integer")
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
