"""Tests for the pure Telegram update -> Message mapping. All data is made up."""

from datetime import UTC, datetime

import pytest
from telegram_fakes import CHAT_ID, KIND_PAYLOADS, SENT_AT, SERVICE_PAYLOADS, make_update

from suniylash_ai.channels.telegram import (
    CAPTION_KINDS,
    TEXT_ONLY_NOTE,
    CannedText,
    customer_message,
    needs_text_only_note,
    note_language,
    update_to_message,
)
from suniylash_ai.core import Channel, Language, Message, Role

TENANT_ID = 3


def test_private_text_message_is_mapped() -> None:
    update = make_update(update_id=5001, message_id=41, text="Salom, narxi qancha?")
    message = update_to_message(update, TENANT_ID)
    assert isinstance(message, Message)
    assert message.tenant_id == TENANT_ID
    assert message.channel is Channel.TELEGRAM
    assert message.role is Role.CUSTOMER
    assert message.text == "Salom, narxi qancha?"
    assert message.external_user_id == str(CHAT_ID)
    assert message.external_message_id == "41"
    assert message.language is None


def test_meta_fields() -> None:
    update = make_update(
        update_id=5002,
        text="Hello",
        language_code="en-US",
        first_name="Test",
        username="test_customer",
    )
    message = update_to_message(update, TENANT_ID)
    assert message is not None
    assert message.meta == {
        "update_id": 5002,
        "kind": "text",
        "from_language_code": "en-US",
        "first_name": "Test",
        "username": "test_customer",
    }
    assert all(type(key) is str for key in message.meta)
    assert type(message.meta["kind"]) is str


def test_meta_keeps_missing_optional_fields_as_none() -> None:
    update = make_update(text="Privet", language_code=None, username=None)
    message = update_to_message(update, TENANT_ID)
    assert message is not None
    assert message.meta["from_language_code"] is None
    assert message.meta["username"] is None


def test_created_at_is_utc_aware() -> None:
    message = update_to_message(make_update(text="Salom"), TENANT_ID)
    assert message is not None
    assert message.created_at == SENT_AT
    assert message.created_at.tzinfo is UTC


def test_created_at_from_naive_date_is_taken_as_utc() -> None:
    update = make_update(text="Salom")
    naive = update.model_copy(
        update={"message": update.message.model_copy(update={"date": datetime(2025, 1, 2, 3, 4)})}
    )
    message = update_to_message(naive, TENANT_ID)
    assert message is not None
    assert message.created_at == datetime(2025, 1, 2, 3, 4, tzinfo=UTC)


CAPTIONED = ["photo", "document", "video", "animation", "audio", "voice"]


def test_caption_kinds_are_the_six_media_kinds() -> None:
    assert sorted(CAPTION_KINDS) == sorted(CAPTIONED)


@pytest.mark.parametrize("kind", CAPTIONED)
def test_caption_of_media_is_the_text(kind: str) -> None:
    update = make_update(caption="Bu ko'k rangda bormi?", **KIND_PAYLOADS[kind])
    message = update_to_message(update, TENANT_ID)
    assert message is not None
    assert message.text == "Bu ko'k rangda bormi?"
    assert message.meta["kind"] == kind
    assert not needs_text_only_note(update)


@pytest.mark.parametrize(
    "kind", ["sticker", "voice", "video_note", "location", "contact", "photo", "document"]
)
def test_unsupported_kinds_give_none(kind: str) -> None:
    update = make_update(**KIND_PAYLOADS[kind])
    assert update_to_message(update, TENANT_ID) is None
    # Still a customer message: the channel answers it with the text-only note.
    assert customer_message(update) is not None


@pytest.mark.parametrize("kind", ["sticker", "video_note", "location", "contact"])
def test_captions_are_read_only_on_media_kinds(kind: str) -> None:
    # Telegram does not caption these; if one ever came, it is not read.
    update = make_update(caption="Narxi qancha?", **KIND_PAYLOADS[kind])
    assert update_to_message(update, TENANT_ID) is None
    assert customer_message(update) is not None


def test_blank_caption_gives_none() -> None:
    update = make_update(caption="   ", **KIND_PAYLOADS["photo"])
    assert update_to_message(update, TENANT_ID) is None


def test_message_from_a_bot_is_ignored() -> None:
    update = make_update(text="I am a bot", is_bot=True)
    assert update_to_message(update, TENANT_ID) is None
    assert customer_message(update) is None


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
def test_group_chats_are_ignored(chat_type: str) -> None:
    update = make_update(text="Salom hammaga", chat_type=chat_type, chat_id=-1000123)
    assert update_to_message(update, TENANT_ID) is None
    assert customer_message(update) is None


def test_edited_message_is_ignored() -> None:
    update = make_update(text="Tuzatilgan matn", field="edited_message")
    assert update.edited_message is not None
    assert update_to_message(update, TENANT_ID) is None
    assert customer_message(update) is None


def test_channel_post_is_ignored() -> None:
    update = make_update(text="Kanal posti", field="channel_post", chat_type="channel")
    assert update.channel_post is not None
    assert update_to_message(update, TENANT_ID) is None
    assert customer_message(update) is None


def test_bad_tenant_id_rejected() -> None:
    with pytest.raises(TypeError):
        update_to_message(make_update(text="Salom"), "3")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("ru", Language.RU),
        ("ru-RU", Language.RU),
        ("RU", Language.RU),
        ("en", Language.EN),
        ("en-GB", Language.EN),
        ("en_US", Language.EN),
        ("uz", Language.UZ_LATN),
        ("de", Language.UZ_LATN),
        ("kk", Language.UZ_LATN),
        ("", Language.UZ_LATN),
        (None, Language.UZ_LATN),
    ],
)
def test_note_language(code: str | None, expected: Language) -> None:
    assert note_language(code) is expected


def test_text_only_note_versioned_and_in_three_languages() -> None:
    assert isinstance(TEXT_ONLY_NOTE, CannedText)
    assert TEXT_ONLY_NOTE.version >= 1
    texts = {TEXT_ONLY_NOTE.uz_latn, TEXT_ONLY_NOTE.ru, TEXT_ONLY_NOTE.en}
    assert len(texts) == 3
    assert all(text.strip() and len(text) < 300 for text in texts)
    assert TEXT_ONLY_NOTE.for_language_code("ru-RU") == TEXT_ONLY_NOTE.ru
    assert TEXT_ONLY_NOTE.for_language_code("en") == TEXT_ONLY_NOTE.en
    assert TEXT_ONLY_NOTE.for_language_code(None) == TEXT_ONLY_NOTE.uz_latn


@pytest.mark.parametrize("kind", sorted(KIND_PAYLOADS))
def test_unreadable_kinds_need_the_note(kind: str) -> None:
    assert needs_text_only_note(make_update(**KIND_PAYLOADS[kind]))


@pytest.mark.parametrize("kind", ["sticker", "video_note"])
def test_unread_captions_still_need_the_note(kind: str) -> None:
    assert needs_text_only_note(make_update(caption="Narxi?", **KIND_PAYLOADS[kind]))


@pytest.mark.parametrize("kind", sorted(SERVICE_PAYLOADS))
def test_service_messages_are_ignored_without_note(kind: str) -> None:
    update = make_update(**SERVICE_PAYLOADS[kind])
    assert customer_message(update) is not None
    assert update_to_message(update, TENANT_ID) is None
    assert not needs_text_only_note(update)


def test_album_items_without_caption_get_no_note() -> None:
    update = make_update(media_group_id="album-1", **KIND_PAYLOADS["photo"])
    assert update_to_message(update, TENANT_ID) is None
    assert not needs_text_only_note(update)


@pytest.mark.parametrize("kind", ["photo", "video"])
def test_album_item_with_caption_is_mapped(kind: str) -> None:
    update = make_update(media_group_id="album-1", caption="Shu ikkisi", **KIND_PAYLOADS[kind])
    message = update_to_message(update, TENANT_ID)
    assert message is not None
    assert message.text == "Shu ikkisi"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text": "Salom"},
        {"caption": "Bu nima?", **KIND_PAYLOADS["photo"]},
        {"caption": "Bu nima?", **KIND_PAYLOADS["document"]},
        {"chat_type": "group", "chat_id": -100123, **KIND_PAYLOADS["sticker"]},
        {"field": "edited_message", **KIND_PAYLOADS["sticker"]},
        {"is_bot": True, **KIND_PAYLOADS["sticker"]},
    ],
    ids=["text", "photo_caption", "document_caption", "group", "edited", "bot"],
)
def test_no_note_for_readable_or_ignored_updates(kwargs: dict) -> None:
    assert not needs_text_only_note(make_update(**kwargs))
