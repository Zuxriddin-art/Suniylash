"""Tests for the core Message/Conversation types."""

import dataclasses
from datetime import UTC, datetime, timedelta, timezone

import pytest

from suniylash_ai.core import Channel, Conversation, ConversationStatus, Message, Role


def make(**overrides) -> Message:
    values = dict(
        tenant_id=1,
        channel=Channel.TELEGRAM,
        external_user_id="tg-1001",
        role=Role.CUSTOMER,
        text="Salom, narxi qancha?",
    )
    values.update(overrides)
    return Message(**values)


def test_defaults() -> None:
    m = make()
    assert m.language is None
    assert m.external_message_id is None
    assert m.meta == {}
    assert m.created_at.tzinfo is not None
    assert m.created_at.utcoffset() == timedelta(0)
    assert abs(datetime.now(UTC) - m.created_at) < timedelta(seconds=5)


def test_frozen() -> None:
    m = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.text = "boshqa"  # type: ignore[misc]


def test_meta_is_copied_and_not_shared() -> None:
    meta = {"chat_type": "private"}
    m = make(meta=meta)
    meta["chat_type"] = "group"
    assert m.meta == {"chat_type": "private"}
    assert make().meta is not make().meta


@pytest.mark.parametrize("user_id", ["", "   "])
def test_empty_external_user_id_rejected(user_id: str) -> None:
    with pytest.raises(ValueError, match="external_user_id"):
        make(external_user_id=user_id)


def test_non_string_external_user_id_rejected() -> None:
    with pytest.raises(ValueError, match="external_user_id"):
        make(external_user_id=1001)


def test_text_must_be_str_but_may_be_empty() -> None:
    assert make(text="").text == ""
    with pytest.raises(TypeError, match="text"):
        make(text=None)
    with pytest.raises(TypeError, match="text"):
        make(text=b"bytes")


def test_naive_created_at_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        make(created_at=datetime(2026, 1, 5, 9, 30))


def test_aware_non_utc_created_at_kept() -> None:
    tashkent = timezone(timedelta(hours=5))
    when = datetime(2026, 1, 5, 14, 30, tzinfo=tashkent)
    assert make(created_at=when).created_at == when


@pytest.mark.parametrize("tenant_id", ["1", 1.0, True, None])
def test_tenant_id_must_be_int(tenant_id: object) -> None:
    with pytest.raises(TypeError, match="tenant_id"):
        make(tenant_id=tenant_id)


def test_strings_coerced_to_enums() -> None:
    m = make(channel="instagram", role="assistant", text="Сколько стоит доставка?")
    assert m.channel is Channel.INSTAGRAM
    assert m.role is Role.ASSISTANT


def test_unknown_enum_values_rejected() -> None:
    with pytest.raises(ValueError):
        make(channel="fax")
    with pytest.raises(ValueError):
        make(role="manager")


def test_blank_language_rejected() -> None:
    with pytest.raises(ValueError, match="language"):
        make(language=" ")


@pytest.mark.parametrize("enum_cls", [Channel, Role, ConversationStatus])
def test_enums_round_trip(enum_cls) -> None:
    for member in enum_cls:
        assert enum_cls(member.value) is member
        assert enum_cls(str(member)) is member
        assert member == member.value


def test_enum_values() -> None:
    assert {c.value for c in Channel} == {"telegram", "instagram", "whatsapp", "web"}
    assert {r.value for r in Role} == {"customer", "assistant", "human_agent", "system", "tool"}
    assert {s.value for s in ConversationStatus} == {"open", "handoff", "closed"}


def test_conversation_validation() -> None:
    now = datetime.now(UTC)
    c = Conversation(1, 2, "web", "web-77", "open", now, now)
    assert c.channel is Channel.WEB
    assert c.status is ConversationStatus.OPEN
    with pytest.raises(ValueError):
        Conversation(1, 2, "web", "web-77", "open", now.replace(tzinfo=None), now)


def test_language_length_limit() -> None:
    assert make(language="x" * 16).language == "x" * 16
    with pytest.raises(ValueError, match="language"):
        make(language="x" * 17)


def test_external_id_length_limits() -> None:
    assert make(external_user_id="u" * 255, external_message_id="m" * 255)
    with pytest.raises(ValueError, match="external_user_id"):
        make(external_user_id="u" * 256)
    with pytest.raises(ValueError, match="external_message_id"):
        make(external_message_id="m" * 256)


@pytest.mark.parametrize("bad", [True, "1", 1.0])
def test_require_id_rejects_non_int(bad: object) -> None:
    from suniylash_ai.core.validation import require_id

    assert require_id("tenant_id", 7) == 7
    with pytest.raises(TypeError, match="tenant_id"):
        require_id("tenant_id", bad)
