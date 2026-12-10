"""SQLAlchemy 2.0 ORM models.

All datetimes are written as UTC. Rows that belong to a conversation carry both
``tenant_id`` and ``conversation_id`` and reference ``conversations(id, tenant_id)``
together, so the database itself refuses a row that mixes two tenants. Product rows are
never deleted: past orders name their SKUs.

There are no migrations yet: ``init_db`` creates missing tables (so new tables such as
``catalogs`` and ``order_previews`` appear in existing development databases) but never
adds columns to existing ones.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from suniylash_ai.catalog.products import (
    MAX_CATEGORY_LENGTH,
    MAX_NAME_LENGTH,
    MAX_SKU_LENGTH,
    MAX_UNIT_LENGTH,
)
from suniylash_ai.core.message import (
    MAX_EXTERNAL_ID_LENGTH,
    MAX_LANGUAGE_LENGTH,
    ConversationStatus,
    utc_now,
)

# Column sizes, shared with the repository's input checks.
CURRENCY_LENGTH = 3
MAX_CUSTOMER_NAME_LENGTH = 255
MAX_CUSTOMER_PHONE_LENGTH = 64
MAX_ORDER_NOTE_LENGTH = 2000
# casefold() can make a SKU longer ("ß" -> "ss"), so its compare key gets more room.
MAX_SKU_KEY_LENGTH = 4 * MAX_SKU_LENGTH


class Base(DeclarativeBase):
    pass


def _utc_column(**kwargs: Any) -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, **kwargs)


class TenantRow(Base):
    __tablename__ = "tenants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = _utc_column()


class ConversationRow(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        UniqueConstraint("tenant_id", "channel", "external_user_id", name="uq_conversation_user"),
        # Target for the composite foreign keys below.
        UniqueConstraint("id", "tenant_id", name="uq_conversation_id_tenant"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    external_user_id: Mapped[str] = mapped_column(String(MAX_EXTERNAL_ID_LENGTH), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ConversationStatus.OPEN.value
    )
    created_at: Mapped[datetime] = _utc_column()
    updated_at: Mapped[datetime] = _utc_column()


def _conversation_fk() -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        ["conversation_id", "tenant_id"], ["conversations.id", "conversations.tenant_id"]
    )


class MessageRow(Base):
    __tablename__ = "messages"
    __table_args__ = (
        _conversation_fk(),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        # A channel may deliver the same webhook twice; store each external id once per
        # conversation. Messages without an external id are never deduplicated.
        Index(
            "uq_messages_external_id",
            "tenant_id",
            "conversation_id",
            "external_message_id",
            unique=True,
            sqlite_where=text("external_message_id IS NOT NULL"),
            postgresql_where=text("external_message_id IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    conversation_id: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str | None] = mapped_column(String(MAX_LANGUAGE_LENGTH), nullable=True)
    external_message_id: Mapped[str | None] = mapped_column(
        String(MAX_EXTERNAL_ID_LENGTH), nullable=True
    )
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = _utc_column()


class OrderRow(Base):
    __tablename__ = "orders"
    __table_args__ = (
        _conversation_fk(),
        Index("ix_orders_tenant_created", "tenant_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="new")
    # List of {"sku", "name", "qty", "unit_price"}; prices in the smallest currency unit.
    items: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    # BigInteger: sums in UZS tiyin overflow a 32-bit Postgres integer quickly.
    total_amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    currency: Mapped[str] = mapped_column(String(CURRENCY_LENGTH), nullable=False, default="UZS")
    customer_name: Mapped[str | None] = mapped_column(
        String(MAX_CUSTOMER_NAME_LENGTH), nullable=True
    )
    customer_phone: Mapped[str | None] = mapped_column(
        String(MAX_CUSTOMER_PHONE_LENGTH), nullable=True
    )
    note: Mapped[str | None] = mapped_column(String(MAX_ORDER_NOTE_LENGTH), nullable=True)
    created_at: Mapped[datetime] = _utc_column()


class AuditRow(Base):
    __tablename__ = "audit_log"
    __table_args__ = (
        _conversation_fk(),
        Index("ix_audit_tenant_created", "tenant_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = _utc_column()


class ProductRow(Base):
    """One product of a tenant's catalog, as last imported. Prices are in tiyin."""

    __tablename__ = "products"
    __table_args__ = (
        # sku_key is the SKU as it is compared (letter case and dash variants ignored),
        # so a tenant cannot have both "abc-1" and "ABC-1".
        UniqueConstraint("tenant_id", "sku_key", name="uq_product_tenant_sku"),
        Index("ix_products_tenant_active", "tenant_id", "active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    sku: Mapped[str] = mapped_column(String(MAX_SKU_LENGTH), nullable=False)
    sku_key: Mapped[str] = mapped_column(String(MAX_SKU_KEY_LENGTH), nullable=False)
    name: Mapped[str] = mapped_column(String(MAX_NAME_LENGTH), nullable=False)
    aliases: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    category: Mapped[str] = mapped_column(String(MAX_CATEGORY_LENGTH), nullable=False, default="")
    price_tiyin: Mapped[int] = mapped_column(BigInteger, nullable=False)
    currency: Mapped[str] = mapped_column(String(CURRENCY_LENGTH), nullable=False, default="UZS")
    stock: Mapped[int | None] = mapped_column(Integer, nullable=True)  # None: unknown
    unit: Mapped[str] = mapped_column(String(MAX_UNIT_LENGTH), nullable=False, default="")
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = _utc_column()


class CatalogRow(Base):
    """A tenant's catalog version. Every import that changes a product bumps it, so a
    cached copy of the catalog knows when it is out of date."""

    __tablename__ = "catalogs"

    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = _utc_column()


class OrderPreviewRow(Base):
    """An order summary the customer was shown to confirm (``create_order`` with
    confirmed=false), identified by its fingerprint, and the order it became."""

    __tablename__ = "order_previews"
    __table_args__ = (
        _conversation_fk(),
        Index("ix_order_previews_lookup", "tenant_id", "conversation_id", "fingerprint"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), nullable=False)
    conversation_id: Mapped[int] = mapped_column(Integer, nullable=False)
    # sha256 hex of the checked order: lines with catalog prices, name, phone, address, note.
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    total: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = _utc_column()
    # The customer's latest message when the summary was made. The order is created only
    # after a newer customer message (their answer), never in the same turn.
    preview_after_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    order_id: Mapped[int | None] = mapped_column(ForeignKey("orders.id"), nullable=True)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
