"""Tests for the repository methods the assistant needs: get_tenant, store_message and
history. Sample data is made up."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from suniylash_ai.core.message import Channel, Message, Role
from suniylash_ai.storage import NotFound, Repository, StoredMessage, Tenant

T0 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)


def msg(tenant_id: int, text: str, **overrides: object) -> Message:
    values: dict[str, object] = {
        "tenant_id": tenant_id,
        "channel": Channel.TELEGRAM,
        "external_user_id": "tg-2002",
        "role": Role.CUSTOMER,
        "text": text,
    }
    values.update(overrides)
    return Message(**values)  # type: ignore[arg-type]


@pytest.fixture
def tenant(repo: Repository) -> int:
    return repo.create_tenant(
        "demo-bakery", "Demo Bakery", {"tools": ["search_catalog"], "knowledge": ["Non: 4000"]}
    )


# --- get_tenant -------------------------------------------------------------------------


def test_get_tenant(repo: Repository, tenant: int) -> None:
    found = repo.get_tenant(tenant)
    assert found == Tenant(
        id=tenant,
        slug="demo-bakery",
        name="Demo Bakery",
        settings={"tools": ["search_catalog"], "knowledge": ["Non: 4000"]},
    )


def test_get_tenant_settings_are_a_copy(repo: Repository, tenant: int) -> None:
    repo.get_tenant(tenant).settings["tools"].append("refund_all")
    assert repo.get_tenant(tenant).settings["tools"] == ["search_catalog"]


def test_get_tenant_missing_or_bad_id(repo: Repository) -> None:
    with pytest.raises(NotFound):
        repo.get_tenant(424242)
    with pytest.raises(TypeError):
        repo.get_tenant(True)  # type: ignore[arg-type]


# --- store_message ----------------------------------------------------------------------


def test_store_message_reports_new_and_duplicate(repo: Repository, tenant: int) -> None:
    first = repo.store_message(msg(tenant, "Salom, non bormi?", external_message_id="301"))
    conversation = repo.get_or_create_conversation(tenant, Channel.TELEGRAM, "tg-2002")
    assert first == StoredMessage(first.id, conversation.id, created=True)
    again = repo.store_message(msg(tenant, "Salom, non bormi?", external_message_id="301"))
    assert again == StoredMessage(first.id, conversation.id, created=False)
    assert len(repo.history(tenant, conversation.id)) == 1


def test_store_message_without_external_id_always_inserts(repo: Repository, tenant: int) -> None:
    a = repo.store_message(msg(tenant, "Rahmat"))
    b = repo.store_message(msg(tenant, "Rahmat"))
    assert a.created and b.created
    assert a.id != b.id
    assert a.conversation_id == b.conversation_id


def test_add_message_still_returns_the_id(repo: Repository, tenant: int) -> None:
    first = repo.add_message(msg(tenant, "Привет", external_message_id="77"))
    assert repo.add_message(msg(tenant, "Привет", external_message_id="77")) == first
    assert repo.store_message(msg(tenant, "Привет", external_message_id="77")).id == first


def test_store_message_race_reports_duplicate(
    repo: Repository, tenant: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = repo.store_message(msg(tenant, "Salom", external_message_id="501"))
    real_find = repo._find_message_id
    calls = {"n": 0}

    def find_misses_once(*args: object) -> int | None:
        calls["n"] += 1
        return None if calls["n"] == 1 else real_find(*args)

    monkeypatch.setattr(repo, "_find_message_id", find_misses_once)
    again = repo.store_message(msg(tenant, "Salom", external_message_id="501"))
    assert again == StoredMessage(first.id, first.conversation_id, created=False)


def test_store_message_needs_a_message(repo: Repository) -> None:
    with pytest.raises(TypeError):
        repo.store_message({"text": "salom"})  # type: ignore[arg-type]


# --- history -------------------------------------------------------------------------------


def test_history_keeps_insertion_order_when_clocks_disagree(repo: Repository, tenant: int) -> None:
    # The channel's timestamp for the second customer message is earlier than our reply.
    stored = repo.store_message(msg(tenant, "Non bormi?", created_at=T0))
    repo.store_message(
        msg(tenant, "Ha, bor.", role=Role.ASSISTANT, created_at=T0 + timedelta(seconds=3))
    )
    repo.store_message(msg(tenant, "Narxi qancha?", created_at=T0 + timedelta(seconds=1)))
    texts = [m.text for m in repo.history(tenant, stored.conversation_id)]
    assert texts == ["Non bormi?", "Ha, bor.", "Narxi qancha?"]
    by_time = [m.text for m in repo.list_messages(tenant, stored.conversation_id)]
    assert by_time == ["Non bormi?", "Narxi qancha?", "Ha, bor."]


def test_history_limit_keeps_the_latest(repo: Repository, tenant: int) -> None:
    for i in range(5):
        conversation_id = repo.store_message(msg(tenant, f"xabar {i}")).conversation_id
    assert [m.text for m in repo.history(tenant, conversation_id, limit=2)] == [
        "xabar 3",
        "xabar 4",
    ]
    with pytest.raises(ValueError):
        repo.history(tenant, conversation_id, limit=0)


def test_history_round_trips_fields(repo: Repository, tenant: int) -> None:
    stored = repo.store_message(
        msg(
            tenant,
            "Javob",
            role=Role.ASSISTANT,
            language="ru",
            meta={"outcome": "answered"},
            created_at=T0,
        )
    )
    (message,) = repo.history(tenant, stored.conversation_id)
    assert message.role is Role.ASSISTANT
    assert (message.language, message.meta, message.created_at) == (
        "ru",
        {"outcome": "answered"},
        T0,
    )


def test_history_is_tenant_scoped(repo: Repository, tenant: int) -> None:
    other = repo.create_tenant("other-shop", "Other Shop")
    stored = repo.store_message(msg(tenant, "Salom"))
    assert repo.history(other, stored.conversation_id) == []


def test_count_messages(repo: Repository, tenant: int) -> None:
    other = repo.create_tenant("count-other", "Count Other")
    stored = repo.store_message(msg(tenant, "bir"))
    repo.store_message(msg(tenant, "ikki"))
    repo.store_message(msg(other, "boshqa"))
    assert repo.count_messages(tenant, stored.conversation_id) == 2
    assert repo.count_messages(other, stored.conversation_id) == 0
    with pytest.raises(TypeError):
        repo.count_messages(tenant, True)  # type: ignore[arg-type]
