"""Tests for TelegramChannel with a fake Bot API session. Offline; all data is made up."""

from __future__ import annotations

import asyncio
import logging
import time

import pytest
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.exceptions import (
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


def retry_after(seconds: int):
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


def test_typing_failure_does_not_stop_the_reply(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def handler(message: Message) -> str:
        await asyncio.sleep(0.01)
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
    assert_logs_private(caplog)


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


def test_album_gets_one_answer_and_no_notes() -> None:
    handler, received = recording_handler("Ha, ikkalasi ham bor")

    async def scenario() -> FakeSession:
        channel, session = make_channel(handler)
        photo = KIND_PAYLOADS["photo"]
        for index, caption in enumerate(["Shular bormi?", None, None], start=1):
            extra = {"caption": caption} if caption else {}
            await channel.process_update(
                make_update(message_id=index, media_group_id="album-7", **photo, **extra)
            )
        return session

    session = run(scenario())
    assert [m.text for m in received] == ["Shular bormi?"]
    assert session.sent_texts(CHAT_ID) == ["Ha, ikkalasi ham bor"]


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


def test_retry_after_wait_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "RETRY_AFTER_CAP_SECONDS", 0.05)

    async def scenario() -> tuple[FakeSession, bool]:
        channel, session = make_channel(recording_handler()[0])
        session.fail_with[SendMessage] = [retry_after(3600)]
        ok = await asyncio.wait_for(channel.send_text(CHAT_ID, "Javob"), timeout=5)
        return session, ok

    started = time.monotonic()
    session, ok = run(scenario())
    assert ok is True
    assert time.monotonic() - started < 2
    assert len(session.of(SendMessage)) == 2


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


def test_split_rejects_tiny_limit() -> None:
    with pytest.raises(ValueError):
        split_text("abc", limit=1)
