"""Tests for TelegramChannel with a fake Bot API session. Offline; all data is made up."""

from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.exceptions import (
    ClientDecodeError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.methods import SendChatAction, SendMessage
from telegram_fakes import (
    CHAT_ID,
    FAKE_TOKEN,
    KIND_PAYLOADS,
    OTHER_CHAT_ID,
    SERVICE_PAYLOADS,
    FakeSession,
    make_bot,
    make_update,
    run,
    wire_fields,
)

from suniylash_ai.channels import telegram as tg
from suniylash_ai.channels.telegram import (
    TELEGRAM_TEXT_LIMIT,
    TEXT_ONLY_NOTE,
    TelegramChannel,
    split_text,
)
from suniylash_ai.core import Channel, Message, Role

TENANT_ID = 7
# Distinctive made-up values, so the log checks cannot pass by accident.
SECRET_TEXT = "Maxfiy savol 4417: narxi qancha?"
SECRET_REPLY = "Maxfiy javob 9921"
SECRET_NAME = "SampleFirstName4417"
SECRET_USERNAME = "sample_user_7781"


def make_channel(
    handler, session: FakeSession | None = None
) -> tuple[TelegramChannel, FakeSession]:
    session = session or FakeSession()
    channel = TelegramChannel(FAKE_TOKEN, TENANT_ID, handler, bot=make_bot(session))
    return channel, session


def recording_handler(reply: str | None = "Javob"):
    received: list[Message] = []

    async def handler(message: Message) -> str | None:
        received.append(message)
        return reply

    return handler, received


def assert_logs_private(caplog: pytest.LogCaptureFixture) -> None:
    text = caplog.text
    for private in (
        SECRET_TEXT,
        SECRET_REPLY,
        SECRET_NAME,
        SECRET_USERNAME,
        FAKE_TOKEN,
        str(CHAT_ID),
    ):
        assert private not in text


def squash(text: str) -> str:
    """``text`` without any whitespace, to compare split parts with the original."""
    return "".join(text.split())


def retry_after(seconds: float):
    return lambda method: TelegramRetryAfter(
        method=method, message="Too Many Requests: retry later", retry_after=seconds
    )


# --- replies ------------------------------------------------------------------------------


def test_reply_sent_to_the_right_chat_through_the_dispatcher() -> None:
    handler, received = recording_handler("Assalomu alaykum! Narxi 120 000 so'm.")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(make_update(text="Salom, narxi qancha?", message_id=41))
        return session

    session = run(scenario())
    assert len(received) == 1
    message = received[0]
    assert message.tenant_id == TENANT_ID
    assert message.channel is Channel.TELEGRAM
    assert message.role is Role.CUSTOMER
    assert message.text == "Salom, narxi qancha?"
    assert message.external_user_id == str(CHAT_ID)
    assert message.external_message_id == "41"

    sends = session.of(SendMessage)
    assert len(sends) == 1
    assert sends[0].chat_id == CHAT_ID
    assert sends[0].text == "Assalomu alaykum! Narxi 120 000 so'm."


def test_replies_are_plain_text_even_if_the_bot_default_is_html() -> None:
    handler, _ = recording_handler("<b>bold?</b> *star* _under_")

    async def scenario() -> FakeSession:
        session = FakeSession()
        bot = Bot(FAKE_TOKEN, session=session, default=DefaultBotProperties(parse_mode="HTML"))
        channel = TelegramChannel(FAKE_TOKEN, TENANT_ID, handler, bot=bot)
        await channel.handle_update(make_update(text="Salom"))
        return session

    session = run(scenario())
    (send,) = session.of(SendMessage)
    assert send.parse_mode is None
    assert send.entities is None
    assert send.text == "<b>bold?</b> *star* _under_"


@pytest.mark.parametrize("default_mode", [None, "HTML"])
def test_what_goes_over_the_wire_is_plain_text_without_previews(default_mode: str | None) -> None:
    reply = "<b>Narxlar</b> https://example.com/narx *bold*"

    async def scenario() -> tuple[Bot, SendMessage]:
        session = FakeSession()
        bot = Bot(
            FAKE_TOKEN, session=session, default=DefaultBotProperties(parse_mode=default_mode)
        )
        channel = TelegramChannel(FAKE_TOKEN, TENANT_ID, recording_handler(reply)[0], bot=bot)
        await channel.handle_update(make_update(text="Narxlar?"))
        (send,) = session.of(SendMessage)
        return bot, send

    bot, send = run(scenario())
    assert wire_fields(bot, send) == {
        "chat_id": str(CHAT_ID),
        "text": reply,
        "link_preview_options": '{"is_disabled": true}',
    }


def test_text_only_note_has_no_link_preview_either() -> None:
    async def scenario() -> SendMessage:
        channel, session = make_channel(recording_handler()[0])
        await channel.handle_update(make_update(**KIND_PAYLOADS["sticker"]))
        (send,) = session.of(SendMessage)
        return send

    send = run(scenario())
    assert send.link_preview_options.is_disabled is True
    assert send.parse_mode is None


def test_default_bot_has_no_parse_mode() -> None:
    channel = TelegramChannel(FAKE_TOKEN, TENANT_ID, recording_handler()[0])
    assert channel.bot.default.parse_mode is None
    assert channel.bot.token == FAKE_TOKEN


def test_long_reply_is_split_in_order() -> None:
    paragraphs = [f"{i}-qism. " + "Bu uzun javob. " * 120 for i in range(1, 6)]
    long_reply = "\n\n".join(paragraphs)
    assert len(long_reply) > 2 * TELEGRAM_TEXT_LIMIT
    handler, _ = recording_handler(long_reply)

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text="Hammasini ayting"))
        return session

    session = run(scenario())
    parts = session.sent_texts(CHAT_ID)
    assert len(parts) >= 3
    assert all(0 < len(part) <= TELEGRAM_TEXT_LIMIT for part in parts)
    # Cut at paragraph breaks: every part starts a paragraph, nothing is lost.
    assert all(part[0].isdigit() for part in parts)
    assert squash("".join(parts)) == squash(long_reply)


def test_none_reply_sends_nothing() -> None:
    handler, received = recording_handler(None)

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text="Operator bilan gaplashmoqchiman"))
        return session

    session = run(scenario())
    assert len(received) == 1
    assert session.of(SendMessage) == []


@pytest.mark.parametrize("blank", ["", "   ", "\n\n"])
def test_blank_reply_sends_nothing(blank: str) -> None:
    handler, _ = recording_handler(blank)

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text="Salom"))
        return session

    assert run(scenario()).of(SendMessage) == []


def test_typing_is_shown_while_the_handler_runs() -> None:
    async def scenario() -> tuple[FakeSession, list[str]]:
        typing_seen = asyncio.Event()
        order: list[str] = []
        session = FakeSession()

        def on_call(method) -> None:
            if isinstance(method, SendChatAction):
                order.append("typing")
                typing_seen.set()

        session.on_call = on_call

        async def handler(message: Message) -> str:
            await asyncio.wait_for(typing_seen.wait(), timeout=2)
            order.append("handler done")
            return "Tayyor"

        channel, _ = make_channel(handler, session)
        await channel.handle_update(make_update(text="Salom"))
        order.append("sent" if session.of(SendMessage) else "not sent")
        return session, order

    session, order = run(scenario())
    (action,) = session.of(SendChatAction)
    assert action.chat_id == CHAT_ID
    assert action.action == "typing"
    assert order == ["typing", "handler done", "sent"]
    # Typing comes before the reply in the recorded API calls.
    kinds = [type(call).__name__ for call in session.calls]
    assert kinds.index("SendChatAction") < kinds.index("SendMessage")


def test_typing_failure_stops_typing_but_not_the_reply(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tg, "TYPING_INTERVAL_SECONDS", 0.01)
    caplog.set_level(logging.DEBUG)

    async def handler(message: Message) -> str:
        await asyncio.sleep(0.15)  # long enough for many renewals, had typing gone on
        return SECRET_REPLY

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        session.fail_with[SendChatAction] = [
            lambda method: TelegramNetworkError(method=method, message="Request timeout error")
        ]
        await channel.handle_update(make_update(text=SECRET_TEXT))
        return session

    session = run(scenario())
    assert session.sent_texts(CHAT_ID) == [SECRET_REPLY]
    assert len(session.of(SendChatAction)) == 1  # it stopped trying after the failure
    assert "typing action failed with TelegramNetworkError" in caplog.text
    assert_logs_private(caplog)


def test_typing_is_renewed_while_the_handler_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "TYPING_INTERVAL_SECONDS", 0.01)

    async def handler(message: Message) -> str:
        await asyncio.sleep(0.15)
        return "Tayyor"

    async def scenario() -> tuple[int, int]:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text="Salom"))
        actions = len(session.of(SendChatAction))
        await asyncio.sleep(0.05)  # and it stops once the reply is ready
        return actions, len(session.of(SendChatAction))

    during, after = run(scenario())
    assert during >= 3
    assert after == during


# --- unsupported kinds and ignored updates ------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "language_code", "expected"),
    [
        ("sticker", "ru", TEXT_ONLY_NOTE.ru),
        ("voice", "en-US", TEXT_ONLY_NOTE.en),
        ("video_note", "uz", TEXT_ONLY_NOTE.uz_latn),
        ("location", None, TEXT_ONLY_NOTE.uz_latn),
        ("contact", "ru-RU", TEXT_ONLY_NOTE.ru),
        ("photo", "de", TEXT_ONLY_NOTE.uz_latn),
    ],
)
def test_unsupported_kind_gets_text_only_note(
    kind: str, language_code: str | None, expected: str
) -> None:
    handler, received = recording_handler("should not be sent")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(
            make_update(language_code=language_code, **KIND_PAYLOADS[kind])
        )
        return session

    session = run(scenario())
    assert received == []
    assert session.sent_texts(CHAT_ID) == [expected]
    assert session.of(SendChatAction) == []


@pytest.mark.parametrize(
    "update_kwargs",
    [
        {"chat_type": "group", "chat_id": -1000123},
        {"chat_type": "supergroup", "chat_id": -1000124},
        {"field": "edited_message"},
        {"field": "channel_post", "chat_type": "channel", "chat_id": -1000125},
        {"is_bot": True},
    ],
)
def test_ignored_updates_send_nothing(update_kwargs: dict) -> None:
    handler, received = recording_handler("should not be sent")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(make_update(text="Salom", **update_kwargs))
        return session

    session = run(scenario())
    assert received == []
    assert session.calls == []


@pytest.mark.parametrize("kind", sorted(SERVICE_PAYLOADS))
def test_service_messages_get_no_reply(kind: str) -> None:
    handler, received = recording_handler("should not be sent")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(make_update(**SERVICE_PAYLOADS[kind]))
        return session

    session = run(scenario())
    assert received == []
    assert session.calls == []


@pytest.mark.parametrize("first", ["photo", "video"])
def test_album_gets_one_answer_and_no_notes(first: str) -> None:
    handler, received = recording_handler("Ha, ikkalasi ham bor")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        items = [(first, "Shular bormi?"), ("photo", None), ("video", None)]
        for index, (kind, caption) in enumerate(items, start=1):
            extra = {"caption": caption} if caption else {}
            await channel.process_update(
                make_update(
                    message_id=index, media_group_id="album-7", **KIND_PAYLOADS[kind], **extra
                )
            )
        return session

    session = run(scenario())
    assert [m.text for m in received] == ["Shular bormi?"]
    assert session.sent_texts(CHAT_ID) == ["Ha, ikkalasi ham bor"]


def test_captioned_video_question_reaches_the_handler() -> None:
    handler, received = recording_handler("Narxi 90 000 so'm")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(make_update(caption="Narxi qancha?", **KIND_PAYLOADS["video"]))
        return session

    session = run(scenario())
    assert [m.text for m in received] == ["Narxi qancha?"]
    assert session.sent_texts(CHAT_ID) == ["Narxi 90 000 so'm"]


def test_unsupported_kind_in_a_group_is_ignored() -> None:
    handler, _ = recording_handler()

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(
            make_update(chat_type="group", chat_id=-1000123, **KIND_PAYLOADS["sticker"])
        )
        return session

    assert run(scenario()).calls == []


# --- Telegram errors ----------------------------------------------------------------------


def test_retry_after_is_retried_once() -> None:
    handler, _ = recording_handler("Javob")

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(handler)
        session.fail_with[SendMessage] = [retry_after(0)]
        await channel.handle_update(make_update(text="Salom"))
        return session, not channel._chat_locks

    session, unlocked = run(scenario())
    assert session.sent_texts(CHAT_ID) == ["Javob", "Javob"]  # failed try, then success
    assert unlocked


def test_retry_after_twice_drops_the_reply(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(recording_handler(SECRET_REPLY)[0])
        session.fail_with[SendMessage] = [retry_after(0), retry_after(0), retry_after(0)]
        ok = await channel.send_text(CHAT_ID, SECRET_REPLY)
        return session, ok

    session, ok = run(scenario())
    assert ok is False
    assert len(session.of(SendMessage)) == 2  # one retry only
    assert "rate limit" in caplog.text
    assert_logs_private(caplog)


def test_retry_after_over_the_cap_drops_the_reply_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(recording_handler()[0])
        session.fail_with[SendMessage] = [retry_after(31)]  # default cap is 30 s
        ok = await asyncio.wait_for(channel.send_text(CHAT_ID, SECRET_REPLY), timeout=5)
        return session, ok

    started = time.monotonic()
    session, ok = run(scenario())
    assert ok is False
    assert time.monotonic() - started < 1  # no waiting at all
    assert len(session.of(SendMessage)) == 1  # and no retry
    assert "over the 30 s cap" in caplog.text
    assert_logs_private(caplog)


@pytest.mark.parametrize("wait", [0.2, 0.25], ids=["below_cap", "at_cap"])
def test_retry_after_within_the_cap_waits_the_full_time(
    monkeypatch: pytest.MonkeyPatch, wait: float
) -> None:
    monkeypatch.setattr(tg, "RETRY_AFTER_CAP_SECONDS", 0.25)

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(recording_handler()[0])
        # Telegram sends whole seconds; fractions keep this test fast.
        session.fail_with[SendMessage] = [retry_after(wait)]
        ok = await asyncio.wait_for(channel.send_text(CHAT_ID, "Javob"), timeout=5)
        return session, ok

    started = time.monotonic()
    session, ok = run(scenario())
    assert ok is True
    assert time.monotonic() - started >= wait
    assert session.sent_texts(CHAT_ID) == ["Javob", "Javob"]  # failed try, then the retry


def test_default_retry_cap_is_30_seconds() -> None:
    assert tg.RETRY_AFTER_CAP_SECONDS == 30


@pytest.mark.parametrize(
    "error",
    [
        lambda m: TelegramForbiddenError(
            method=m, message="Forbidden: bot was blocked by the user"
        ),
        lambda m: TelegramBadRequest(method=m, message="Bad Request: chat not found"),
        lambda m: TelegramNetworkError(method=m, message="Request timeout error"),
        lambda m: TelegramServerError(method=m, message="Internal Server Error"),
    ],
    ids=["forbidden", "bad_request", "network", "server"],
)
def test_send_errors_are_logged_and_dropped(error, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    handler, received = recording_handler(SECRET_REPLY)

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(handler)
        session.fail_with[SendMessage] = [error]
        await channel.handle_update(
            make_update(text=SECRET_TEXT, first_name=SECRET_NAME, username=SECRET_USERNAME)
        )
        return session, not channel._chat_locks

    session, unlocked = run(scenario())
    assert len(received) == 1
    assert len(session.of(SendMessage)) == 1  # no retry
    assert unlocked
    assert f"tenant {TENANT_ID}" in caplog.text
    assert_logs_private(caplog)


def test_other_telegram_errors_get_their_own_log_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> bool:
        channel, session = make_channel(recording_handler()[0])
        session.fail_with[SendMessage] = [
            lambda m: TelegramServerError(method=m, message="Internal Server Error")
        ]
        return await channel.send_text(CHAT_ID, SECRET_REPLY)

    assert run(scenario()) is False
    assert "Telegram API error TelegramServerError while sending a reply" in caplog.text


def decode_error(method) -> ClientDecodeError:
    """What aiogram raises when Telegram's answer does not fit its model. Its text holds
    the raw answer: here the customer's name, username, chat id and our reply."""
    chat = {"id": CHAT_ID, "first_name": SECRET_NAME, "username": SECRET_USERNAME}
    raw_answer = json.dumps({"ok": True, "result": {"chat": chat, "text": SECRET_REPLY}})
    return ClientDecodeError("Failed to deserialize object", ValueError("bad"), raw_answer)


def test_decode_error_is_dropped_without_leaking(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    assert SECRET_NAME in str(decode_error(None))  # the error text really is private

    async def scenario() -> FakeSession:
        channel, session = make_channel(recording_handler(SECRET_REPLY)[0])
        session.fail_with[SendMessage] = [decode_error]
        await channel.handle_update(make_update(text=SECRET_TEXT))  # must not raise
        return session

    session = run(scenario())
    assert len(session.of(SendMessage)) == 1
    assert "ClientDecodeError" in caplog.text
    assert_logs_private(caplog)


def test_send_text_returns_false_on_decode_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> bool:
        channel, session = make_channel(recording_handler()[0])
        session.fail_with[SendMessage] = [decode_error]
        return await channel.send_text(CHAT_ID, SECRET_REPLY)  # must not raise

    assert run(scenario()) is False
    assert "aiogram error ClientDecodeError" in caplog.text
    assert_logs_private(caplog)


def test_handle_update_never_raises(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> FakeSession:
        channel, session = make_channel(recording_handler(SECRET_REPLY)[0])
        session.fail_with[SendMessage] = [RuntimeError(f"{SECRET_NAME} {SECRET_REPLY}")]
        await channel.handle_update(make_update(text=SECRET_TEXT))
        return session

    run(scenario())
    assert "RuntimeError" in caplog.text
    assert_logs_private(caplog)


def test_failed_part_stops_the_rest_of_a_long_reply() -> None:
    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(recording_handler()[0])
        session.fail_with[SendMessage] = [
            lambda m: TelegramForbiddenError(method=m, message="Forbidden: bot was blocked")
        ]
        ok = await channel.send_text(CHAT_ID, "A" * 5000 + "\n\n" + "B" * 5000)
        return session, ok

    session, ok = run(scenario())
    assert ok is False
    assert len(session.of(SendMessage)) == 1


# --- handler failures ---------------------------------------------------------------------


def test_handler_error_is_logged_without_text_and_next_message_works(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    calls: list[str] = []

    async def handler(message: Message) -> str:
        calls.append(message.text)
        if len(calls) == 1:
            raise RuntimeError(f"failed on {message.text} for {SECRET_NAME}")
        return "Ikkinchisiga javob"

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.process_update(
            make_update(text=SECRET_TEXT, first_name=SECRET_NAME, message_id=1)
        )
        await channel.process_update(make_update(text="Yana savol", message_id=2))
        return session

    session = run(scenario())
    assert session.sent_texts(CHAT_ID) == ["Ikkinchisiga javob"]
    assert "RuntimeError" in caplog.text
    assert "test_telegram_channel.py" in caplog.text  # code location is kept for debugging
    assert_logs_private(caplog)


def test_stuck_handler_times_out_and_the_chat_keeps_working(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tg, "HANDLER_TIMEOUT_SECONDS", 0.05)
    caplog.set_level(logging.DEBUG)

    async def handler(message: Message) -> str:
        if message.text == SECRET_TEXT:
            await asyncio.sleep(3600)
        return "Keyingisiga javob"

    async def scenario() -> tuple[FakeSession, int]:
        channel, session = make_channel(handler)
        await asyncio.wait_for(
            asyncio.gather(
                channel.process_update(make_update(text=SECRET_TEXT, message_id=1)),
                channel.process_update(make_update(text="Keyingi savol", message_id=2)),
            ),
            timeout=5,
        )
        return session, len(channel._chat_locks)

    session, locks_left = run(scenario())
    assert session.sent_texts(CHAT_ID) == ["Keyingisiga javob"]
    assert locks_left == 0
    assert "took over" in caplog.text
    assert_logs_private(caplog)


def test_handlers_own_timeout_error_is_not_called_a_stuck_handler(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    async def handler(message: Message) -> str:
        raise TimeoutError("upstream API timed out")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text=SECRET_TEXT))
        return session

    session = run(scenario())
    assert session.of(SendMessage) == []
    assert "failed with TimeoutError" in caplog.text
    assert "took over" not in caplog.text


def test_default_handler_timeout_is_generous() -> None:
    assert tg.HANDLER_TIMEOUT_SECONDS >= 60


def test_handler_returning_non_text_sends_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def handler(message: Message):
        return {"text": SECRET_REPLY}

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await channel.handle_update(make_update(text=SECRET_TEXT))
        return session

    session = run(scenario())
    assert session.of(SendMessage) == []
    assert "dict" in caplog.text
    assert_logs_private(caplog)


def test_successful_flow_logs_nothing_private(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def scenario() -> FakeSession:
        channel, session = make_channel(recording_handler(SECRET_REPLY)[0])
        await channel.process_update(
            make_update(text=SECRET_TEXT, first_name=SECRET_NAME, username=SECRET_USERNAME)
        )
        await channel.process_update(
            make_update(first_name=SECRET_NAME, username=SECRET_USERNAME, **KIND_PAYLOADS["voice"])
        )
        return session

    session = run(scenario())
    assert session.sent_texts(CHAT_ID) == [SECRET_REPLY, TEXT_ONLY_NOTE.uz_latn]
    assert_logs_private(caplog)


# --- ordering -----------------------------------------------------------------------------


def test_quick_messages_in_one_chat_are_answered_in_order() -> None:
    async def scenario() -> tuple[FakeSession, list[str], int]:
        events: list[str] = []

        async def handler(message: Message) -> str:
            events.append(f"start {message.text}")
            # The first answer is slow; without the chat lock the second would overtake it.
            await asyncio.sleep(0.05 if message.text == "birinchi" else 0)
            events.append(f"end {message.text}")
            return f"javob: {message.text}"

        channel, session = make_channel(handler)
        await asyncio.gather(
            channel.process_update(make_update(text="birinchi", message_id=1, update_id=1)),
            channel.process_update(make_update(text="ikkinchi", message_id=2, update_id=2)),
            channel.process_update(make_update(text="uchinchi", message_id=3, update_id=3)),
        )
        return session, events, len(channel._chat_locks)

    session, events, locks_left = run(scenario())
    assert events == [
        "start birinchi",
        "end birinchi",
        "start ikkinchi",
        "end ikkinchi",
        "start uchinchi",
        "end uchinchi",
    ]
    assert session.sent_texts(CHAT_ID) == ["javob: birinchi", "javob: ikkinchi", "javob: uchinchi"]
    assert locks_left == 0


def test_different_chats_are_not_serialized() -> None:
    async def scenario() -> FakeSession:
        async def handler(message: Message) -> str:
            await asyncio.sleep(0.05 if message.external_user_id == str(CHAT_ID) else 0)
            return f"javob {message.external_user_id}"

        channel, session = make_channel(handler)
        await asyncio.gather(
            channel.process_update(make_update(text="sekin", chat_id=CHAT_ID)),
            channel.process_update(make_update(text="tez", chat_id=OTHER_CHAT_ID)),
        )
        return session

    session = run(scenario())
    # The other chat's fast answer does not wait for the slow one.
    assert session.sent_texts() == [f"javob {OTHER_CHAT_ID}", f"javob {CHAT_ID}"]


# --- backpressure -------------------------------------------------------------------------


def test_default_backpressure_limits() -> None:
    assert tg.MAX_CONCURRENT_HANDLERS == 16
    assert tg.MAX_PENDING_PER_CHAT == 10


def test_handler_calls_are_capped_across_chats_and_bots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "MAX_CONCURRENT_HANDLERS", 2)
    active = 0
    peak = 0

    async def handler(message: Message) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return "javob"

    async def scenario() -> list[FakeSession]:
        # Two tenants' bots share the process-wide cap.
        bots = [make_channel(handler), make_channel(handler)]
        await asyncio.gather(
            *(
                channel.process_update(make_update(text="Salom", chat_id=CHAT_ID + index))
                for channel, _ in bots
                for index in range(3)
            )
        )
        return [session for _, session in bots]

    sessions = run(scenario())
    assert peak == 2
    assert sum(len(session.sent_texts()) for session in sessions) == 6  # all answered


def test_handler_timeout_starts_once_it_has_a_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "MAX_CONCURRENT_HANDLERS", 1)
    monkeypatch.setattr(tg, "HANDLER_TIMEOUT_SECONDS", 0.15)

    async def handler(message: Message) -> str:
        await asyncio.sleep(0.1)  # under the timeout, but two in a row are over it
        return "javob"

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        await asyncio.gather(
            channel.process_update(make_update(text="a", chat_id=CHAT_ID)),
            channel.process_update(make_update(text="b", chat_id=OTHER_CHAT_ID)),
        )
        return session

    session = run(scenario())
    assert len(session.sent_texts()) == 2  # the second one's wait for a slot did not count


def test_flooding_chat_keeps_only_the_first_ten(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    answered: list[str] = []

    async def scenario() -> tuple[FakeSession, int]:
        release = asyncio.Event()

        async def handler(message: Message) -> str:
            await release.wait()  # the first message holds the chat until all have arrived
            answered.append(message.text)
            return "javob"

        channel, session = make_channel(handler)
        tasks = [
            asyncio.create_task(
                channel.process_update(make_update(text=f"{SECRET_TEXT} #{n}", message_id=n))
            )
            for n in range(1, 14)
        ]
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(*tasks)
        return session, len(channel._chat_locks)

    session, locks_left = run(scenario())
    assert answered == [f"{SECRET_TEXT} #{n}" for n in range(1, 11)]
    assert len(session.sent_texts(CHAT_ID)) == 10
    assert caplog.text.count("a new one was dropped") == 3
    assert locks_left == 0
    assert_logs_private(caplog)


def test_cap_frees_up_once_the_queue_drains() -> None:
    handler, received = recording_handler()

    async def scenario() -> None:
        channel, _ = make_channel(handler)
        for n in range(1, 13):  # one after another: never more than one queued
            await channel.process_update(make_update(text=f"xabar {n}", message_id=n))

    run(scenario())
    assert len(received) == 12


# --- construction -------------------------------------------------------------------------


def test_bad_tenant_id_rejected() -> None:
    with pytest.raises(TypeError):
        TelegramChannel(FAKE_TOKEN, "7", recording_handler()[0])  # type: ignore[arg-type]


def test_handler_must_be_callable() -> None:
    with pytest.raises(TypeError):
        TelegramChannel(FAKE_TOKEN, TENANT_ID, "not a function")  # type: ignore[arg-type]


def test_bot_with_other_token_rejected_without_leaking() -> None:
    other = "654321:FAKE-other-token"
    with pytest.raises(ValueError) as exc:
        TelegramChannel(other, TENANT_ID, recording_handler()[0], bot=make_bot())
    assert FAKE_TOKEN not in str(exc.value)
    assert other not in str(exc.value)


def test_repr_hides_token() -> None:
    channel = TelegramChannel(FAKE_TOKEN, TENANT_ID, recording_handler()[0], bot=make_bot())
    assert FAKE_TOKEN not in repr(channel)
    assert "tenant_id=7" in repr(channel)


def test_close_closes_the_session() -> None:
    channel, session = make_channel(recording_handler()[0])
    run(channel.close())
    assert session.closed


# --- split_text ---------------------------------------------------------------------------


def test_split_short_text_is_one_part() -> None:
    assert split_text("Salom") == ["Salom"]
    assert split_text("  Salom \n") == ["Salom"]


@pytest.mark.parametrize("blank", ["", "  ", "\n\n"])
def test_split_blank_text_is_empty(blank: str) -> None:
    assert split_text(blank) == []


def test_split_prefers_paragraph_breaks() -> None:
    text = "aaa bbb\nccc\n\nddd eee"
    assert split_text(text, limit=16) == ["aaa bbb\nccc", "ddd eee"]


def test_split_uses_line_breaks_without_paragraphs() -> None:
    assert split_text("aaa bbb\nccc ddd", limit=10) == ["aaa bbb", "ccc ddd"]


def test_split_uses_spaces_without_line_breaks() -> None:
    assert split_text("aaa bbb ccc", limit=8) == ["aaa bbb", "ccc"]


def test_split_cuts_long_words() -> None:
    assert split_text("abcdefghij", limit=4) == ["abcd", "efgh", "ij"]


def test_split_separator_right_at_the_limit() -> None:
    assert split_text("abcd\n\nefgh", limit=4) == ["abcd", "efgh"]
    assert split_text("abcd efgh", limit=4) == ["abcd", "efgh"]


def test_split_counts_emoji_as_two_units() -> None:
    parts = split_text("😀" * 5, limit=4)
    assert parts == ["😀😀", "😀😀", "😀"]


def test_split_parts_never_exceed_the_limit() -> None:
    text = ("Narxi 120 000 so'm. 😀 " * 50 + "\n") * 40 + "x" * 9000
    parts = split_text(text)
    assert all(0 < len(p.encode("utf-16-le")) // 2 <= TELEGRAM_TEXT_LIMIT for p in parts)
    assert squash("".join(parts)) == squash(text)


FAMILY = "\U0001f468\u200d\U0001f469\u200d\U0001f467"  # man, woman, girl joined by ZWJ
THUMBS_UP_MEDIUM = "\U0001f44d\U0001f3fd"  # with a skin tone
FLAG_UZ = "\U0001f1fa\U0001f1ff"  # two regional indicator letters
KEYCAP_ONE = "1\ufe0f\u20e3"


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("ab" + FAMILY + "cd", 8, ["ab", FAMILY, "cd"]),
        ("abc" + THUMBS_UP_MEDIUM, 5, ["abc", THUMBS_UP_MEDIUM]),
        ("abcde\u0301", 5, ["abcd", "e\u0301"]),  # e with a combining acute accent
        ("a" + FLAG_UZ * 2, 7, ["a" + FLAG_UZ, FLAG_UZ]),
        (KEYCAP_ONE * 3, 4, [KEYCAP_ONE] * 3),
        ("ab" + chr(0xD83D) + chr(0xDE00) + "cd", 3, ["ab", chr(0xD83D) + chr(0xDE00) + "c", "d"]),
    ],
    ids=["zwj_family", "skin_tone", "combining_accent", "flags", "keycaps", "surrogate_pair"],
)
def test_split_never_cuts_inside_a_character_sequence(
    text: str, limit: int, expected: list[str]
) -> None:
    assert split_text(text, limit=limit) == expected


def test_split_cuts_a_sequence_longer_than_a_part() -> None:
    # It cannot fit anywhere, so it is cut rather than looping forever.
    parts = split_text(FAMILY * 2, limit=6)
    assert "".join(parts) == FAMILY * 2
    assert all(len(p.encode("utf-16-le")) // 2 <= 6 for p in parts)


def test_reply_is_capped_at_max_parts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    paragraph = "Bu juda uzun javob. " * 200  # about 4000 characters
    long_reply = "\n\n".join(f"{n}-qism. {paragraph}" for n in range(1, 13))
    assert len(split_text(long_reply)) == 12

    async def scenario() -> FakeSession:
        channel, session = make_channel(recording_handler(long_reply)[0])
        await channel.handle_update(make_update(text="Hammasini ayting"))
        return session

    session = run(scenario())
    parts = session.sent_texts(CHAT_ID)
    assert tg.MAX_PARTS == 10
    assert len(parts) == 10
    assert parts[0].startswith("1-qism.") and parts[-1].startswith("10-qism.")
    assert "a reply needs 12 messages; only the first 10 are sent" in caplog.text


def test_split_rejects_tiny_limit() -> None:
    with pytest.raises(ValueError):
        split_text("abc", limit=1)
