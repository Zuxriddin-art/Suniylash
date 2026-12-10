"""Offline helpers for the Telegram tests: made-up updates and a recording fake session.

Every id, name, phone number and text here is made up. Nothing talks to Telegram.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime
from typing import Any

from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import GetMe, GetUpdates, SendMessage, TelegramMethod
from aiogram.types import BotFullInfo, Chat, Update
from aiogram.types import Message as TelegramMessage

FAKE_TOKEN = "123456:FAKE-test-token-not-real"
CHAT_ID = 700_000_001
OTHER_CHAT_ID = 700_000_002
SENT_AT = datetime(2025, 12, 10, 10, 0, tzinfo=UTC)

# Minimal valid Telegram objects for each message kind (file ids are made up).
_FILE = {"file_id": "fake-file-id", "file_unique_id": "fake-unique-id"}
KIND_PAYLOADS: dict[str, dict[str, Any]] = {
    "sticker": {
        "sticker": {
            **_FILE,
            "type": "regular",
            "width": 512,
            "height": 512,
            "is_animated": False,
            "is_video": False,
        }
    },
    "voice": {"voice": {**_FILE, "duration": 3}},
    "video_note": {"video_note": {**_FILE, "length": 240, "duration": 5}},
    "location": {"location": {"latitude": 41.0, "longitude": 69.0}},
    "contact": {"contact": {"phone_number": "+998900000000", "first_name": "Test"}},
    "photo": {"photo": [{**_FILE, "width": 90, "height": 90}]},
    "document": {"document": {**_FILE, "file_name": "price-list.pdf"}},
    "video": {"video": {**_FILE, "width": 640, "height": 360, "duration": 4}},
    "audio": {"audio": {**_FILE, "duration": 30}},
    # Telegram sends a GIF with both fields set.
    "animation": {
        "animation": {**_FILE, "width": 320, "height": 240, "duration": 2},
        "document": {**_FILE, "file_name": "clip.mp4"},
    },
}
# Service messages a private chat can produce; the bot must stay silent on them.
SERVICE_PAYLOADS: dict[str, dict[str, Any]] = {
    "auto_delete_timer": {"message_auto_delete_timer_changed": {"message_auto_delete_time": 86400}},
    "write_access_allowed": {"write_access_allowed": {}},
}


def update_payload(
    *,
    update_id: int = 5001,
    message_id: int = 41,
    chat_id: int = CHAT_ID,
    chat_type: str = "private",
    is_bot: bool = False,
    language_code: str | None = "uz",
    first_name: str = "Test",
    username: str | None = "test_customer",
    field: str = "message",
    date: datetime = SENT_AT,
    **content: Any,
) -> dict[str, Any]:
    """A raw Telegram update as JSON-ready data. ``content`` adds e.g. ``text=...``."""
    sender: dict[str, Any] = {"id": chat_id, "is_bot": is_bot, "first_name": first_name}
    if username is not None:
        sender["username"] = username
    if language_code is not None:
        sender["language_code"] = language_code
    chat: dict[str, Any] = {"id": chat_id, "type": chat_type}
    if chat_type == "private":
        chat["first_name"] = first_name
    else:
        chat["title"] = "Test group"
    message: dict[str, Any] = {
        "message_id": message_id,
        "date": int(date.timestamp()),
        "chat": chat,
        "from": sender,
        **content,
    }
    if field.startswith("edited_"):
        message["edit_date"] = int(date.timestamp()) + 60
    return {"update_id": update_id, field: message}


def make_update(**kwargs: Any) -> Update:
    return Update.model_validate(update_payload(**kwargs))


class FakeSession(BaseSession):
    """Answers Bot API calls offline and records each one in ``calls``.

    ``fail_with`` maps a method class (e.g. ``SendMessage``) to a list of exceptions or
    exception factories; each call of that method pops and raises the next one, so a
    test can make Telegram fail once and then succeed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[TelegramMethod[Any]] = []
        self.fail_with: dict[type, list[BaseException | Callable[[Any], BaseException]]] = {}
        self.closed = False
        self._next_message_id = 9000
        self.on_call: Callable[[TelegramMethod[Any]], None] | None = None
        # Returned by the next getUpdates call (polling tests).
        self.pending_updates: list[Update] = []

    async def close(self) -> None:
        self.closed = True

    async def make_request(
        self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None
    ) -> Any:
        self.calls.append(method)
        if self.on_call is not None:
            self.on_call(method)
        failures = self.fail_with.get(type(method))
        if failures:
            failure = failures.pop(0)
            raise failure if isinstance(failure, BaseException) else failure(method)
        if isinstance(method, SendMessage):
            self._next_message_id += 1
            return TelegramMessage(
                message_id=self._next_message_id,
                date=SENT_AT,
                chat=Chat(id=int(method.chat_id or 0), type="private"),
                text=method.text,
            )
        if isinstance(method, GetMe):
            return bot_info()
        if isinstance(method, GetUpdates):
            if self.pending_updates:
                updates, self.pending_updates = self.pending_updates, []
                return updates
            await asyncio.sleep(0.01)  # an empty long poll
            return []
        # sendChatAction, setWebhook and deleteWebhook all return True.
        return True

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes, None]:
        raise AssertionError("tests never download files")
        yield b""  # pragma: no cover

    # --- helpers for assertions --------------------------------------------------------

    def of(self, method_type: type) -> list[Any]:
        return [call for call in self.calls if isinstance(call, method_type)]

    def sent_texts(self, chat_id: int | None = None) -> list[str]:
        return [
            call.text for call in self.of(SendMessage) if chat_id is None or call.chat_id == chat_id
        ]


def bot_info() -> BotFullInfo:
    """What getMe returns for the fake bot (every required flag False)."""
    flags = {
        name: False
        for name, field in BotFullInfo.model_fields.items()
        if field.is_required() and field.annotation in (bool, "bool")
    }
    return BotFullInfo.model_validate(
        {**flags, "id": 123456, "is_bot": True, "first_name": "Test bot", "username": "test_bot"}
    )


def wire_fields(bot: Bot, method: TelegramMethod[Any]) -> dict[str, Any]:
    """The form fields aiogram's HTTP session would send for ``method``: the same steps
    as AiohttpSession.build_form_data, through BaseSession.prepare_value."""
    files: dict[str, Any] = {}
    fields: dict[str, Any] = {}
    for key, value in method.model_dump(warnings=False).items():
        prepared = bot.session.prepare_value(value, bot=bot, files=files)
        if prepared:
            fields[key] = prepared
    return fields


def make_bot(session: FakeSession | None = None) -> Bot:
    return Bot(FAKE_TOKEN, session=session or FakeSession())


def run(coro: Any) -> Any:
    """Run a coroutine in a fresh event loop (the tests have no async plugin)."""
    return asyncio.run(coro)
