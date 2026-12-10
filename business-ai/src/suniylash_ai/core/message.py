"""Channel-neutral message and conversation types (stdlib only, no SQLAlchemy).

Every channel adapter turns its incoming updates into :class:`Message` objects, so the
rest of the system never needs to know whether a message came from Telegram or the web.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from suniylash_ai.core.validation import require_id

# Upper bounds that match the storage column sizes.
MAX_EXTERNAL_ID_LENGTH = 255
MAX_LANGUAGE_LENGTH = 16


class Channel(StrEnum):
    TELEGRAM = "telegram"
    INSTAGRAM = "instagram"
    WHATSAPP = "whatsapp"
    WEB = "web"


class Role(StrEnum):
    CUSTOMER = "customer"
    ASSISTANT = "assistant"
    HUMAN_AGENT = "human_agent"
    SYSTEM = "system"
    TOOL = "tool"


class ConversationStatus(StrEnum):
    OPEN = "open"
    HANDOFF = "handoff"
    CLOSED = "closed"


def utc_now() -> datetime:
    """Current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def _require_aware(name: str, value: object) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"{name} must be timezone-aware")


@dataclass(frozen=True)
class Message:
    """One message in a conversation, from any channel and any role.

    ``channel`` and ``role`` accept enum members or their string values; strings are
    converted to the enum (an unknown value raises ``ValueError``).
    """

    tenant_id: int
    channel: Channel
    external_user_id: str
    role: Role
    text: str
    language: str | None = None
    external_message_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        require_id("tenant_id", self.tenant_id)
        object.__setattr__(self, "channel", Channel(self.channel))
        object.__setattr__(self, "role", Role(self.role))
        if not isinstance(self.external_user_id, str) or not self.external_user_id.strip():
            raise ValueError("external_user_id must be a non-empty string")
        if len(self.external_user_id) > MAX_EXTERNAL_ID_LENGTH:
            raise ValueError(f"external_user_id must be at most {MAX_EXTERNAL_ID_LENGTH} chars")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if self.language is not None and (
            not isinstance(self.language, str) or not self.language.strip()
        ):
            raise ValueError("language must be a non-empty string or None")
        if self.language is not None and len(self.language) > MAX_LANGUAGE_LENGTH:
            raise ValueError(f"language must be at most {MAX_LANGUAGE_LENGTH} chars")
        if self.external_message_id is not None and not isinstance(self.external_message_id, str):
            raise TypeError("external_message_id must be a string or None")
        if (
            self.external_message_id is not None
            and len(self.external_message_id) > MAX_EXTERNAL_ID_LENGTH
        ):
            raise ValueError(f"external_message_id must be at most {MAX_EXTERNAL_ID_LENGTH} chars")
        if not isinstance(self.meta, dict):
            raise TypeError("meta must be a dict")
        # Copy so later changes to the caller's dict do not leak into this message.
        object.__setattr__(self, "meta", dict(self.meta))
        _require_aware("created_at", self.created_at)


@dataclass(frozen=True)
class Conversation:
    """A conversation between one tenant and one customer on one channel."""

    id: int
    tenant_id: int
    channel: Channel
    external_user_id: str
    status: ConversationStatus
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        require_id("id", self.id)
        require_id("tenant_id", self.tenant_id)
        object.__setattr__(self, "channel", Channel(self.channel))
        object.__setattr__(self, "status", ConversationStatus(self.status))
        _require_aware("created_at", self.created_at)
        _require_aware("updated_at", self.updated_at)
