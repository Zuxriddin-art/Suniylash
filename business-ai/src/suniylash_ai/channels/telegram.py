"""Telegram channel: each client business (tenant) has its own Telegram bot.

Customers write to the bot in a private chat. :func:`update_to_message` maps each
Telegram update to a channel-neutral :class:`Message`; :class:`TelegramChannel` calls the
tenant's :data:`ReplyHandler` and sends the reply back.

Privacy: message text, bot tokens, the webhook secret, chat ids and the customer details
kept in ``Message.meta`` (names, usernames, language codes) are never logged.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import sys
import traceback
import unicodedata
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import uvicorn
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ChatType, ContentType
from aiogram.exceptions import (
    AiogramError,
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
)
from aiogram.types import LinkPreviewOptions, Update
from aiogram.types import Message as TelegramMessage
from aiogram.utils.token import TokenValidationError
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

from suniylash_ai.channels.base import ReplyHandler
from suniylash_ai.config import (
    MIN_WEBHOOK_SECRET_LENGTH,
    TELEGRAM_MODES,
    WEBHOOK_SECRET_RE,
    ConfigError,
    is_public_base_url,
    load_settings,
)
from suniylash_ai.core.language import Language
from suniylash_ai.core.message import Channel, Message, Role
from suniylash_ai.core.validation import require_id

logger = logging.getLogger(__name__)

# sendMessage accepts 1-4096 characters. Parts are measured in UTF-16 code units (an
# emoji counts as two), which is never less than Telegram's own count.
TELEGRAM_TEXT_LIMIT = 4096
# A reply is sent as at most this many messages; the rest is dropped.
MAX_PARTS = 10
# On a flood-control error, Telegram says how long to wait. Up to this long, the reply
# waits that time and is retried once; a longer wait drops it at once.
RETRY_AFTER_CAP_SECONDS = 30.0
# Telegram shows "typing..." for up to 5 seconds, so it is renewed a bit sooner.
TYPING_INTERVAL_SECONDS = 4.0
# A reply handler that takes longer is stopped, so one stuck call cannot block the
# chat's later messages forever.
HANDLER_TIMEOUT_SECONDS = 120.0
# At most this many reply handlers (assistant calls) run at once in one process, across
# all tenants' bots; the rest wait their turn. Keeps a burst of customers from
# overloading the assistant and its API limits.
MAX_CONCURRENT_HANDLERS = 16
# At most this many messages of one chat are queued, the one being answered included.
# More are dropped, so one flooding sender cannot pile up unbounded work.
MAX_PENDING_PER_CHAT = 10

# Webhook mode.
SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"
MAX_WEBHOOK_BODY_BYTES = 1024 * 1024
# The only update type the bot asks Telegram for (setWebhook and getUpdates).
ALLOWED_UPDATES = ("message",)
# On shutdown, updates still being answered get this long to finish; cancelled ones then
# get CANCEL_GRACE_SECONDS to unwind before shutdown goes on without them.
SHUTDOWN_GRACE_SECONDS = 10.0
CANCEL_GRACE_SECONDS = 5.0
# Tenant slugs appear in the webhook URL path.
SLUG_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Kinds whose caption is read as the customer's text.
CAPTION_KINDS = frozenset(
    kind.value
    for kind in (
        ContentType.PHOTO,
        ContentType.DOCUMENT,
        ContentType.VIDEO,
        ContentType.ANIMATION,
        ContentType.AUDIO,
        ContentType.VOICE,
    )
)
# Kinds a customer sends on purpose that the assistant cannot read yet. Without readable
# text they get TEXT_ONLY_NOTE. Service messages (a new chat background, an auto-delete
# timer, ...) and unknown kinds are ignored silently.
UNSUPPORTED_KINDS = frozenset(
    kind.value
    for kind in (
        ContentType.ANIMATION,
        ContentType.AUDIO,
        ContentType.CHECKLIST,
        ContentType.CONTACT,
        ContentType.DICE,
        ContentType.DOCUMENT,
        ContentType.GAME,
        ContentType.LIVE_PHOTO,
        ContentType.LOCATION,
        ContentType.PAID_MEDIA,
        ContentType.PHOTO,
        ContentType.POLL,
        ContentType.STICKER,
        ContentType.STORY,
        ContentType.VENUE,
        ContentType.VIDEO,
        ContentType.VIDEO_NOTE,
        ContentType.VOICE,
    )
)


@dataclass(frozen=True)
class CannedText:
    """A fixed text in each language the bot can answer in before the assistant runs.

    Bump ``version`` whenever any wording changes.
    """

    version: int
    uz_latn: str
    ru: str
    en: str

    def for_language_code(self, language_code: str | None) -> str:
        """The text for a Telegram ``language_code`` such as ``ru`` or ``en-US``."""
        language = note_language(language_code)
        if language is Language.RU:
            return self.ru
        if language is Language.EN:
            return self.en
        return self.uz_latn


TEXT_ONLY_NOTE = CannedText(
    version=1,
    uz_latn=(
        "Kechirasiz, hozircha faqat matnli xabarlarni tushunaman. "
        "Iltimos, savolingizni yozib yuboring."
    ),
    ru=(
        "Извините, пока я понимаю только текстовые сообщения. "
        "Пожалуйста, напишите ваш вопрос текстом."
    ),
    en="Sorry, for now I can only read text messages. Please type your question.",
)


def note_language(language_code: str | None) -> Language:
    """Pick uz_latn, ru or en from Telegram's ``language_code`` (an IETF tag).

    Only the primary subtag counts (``ru-RU`` is ``ru``). Anything else, including a
    missing code, gives uz_latn.
    """
    primary = (language_code or "").strip().lower().replace("_", "-").split("-", 1)[0]
    if primary == "ru":
        return Language.RU
    if primary == "en":
        return Language.EN
    return Language.UZ_LATN


def customer_message(update: Update) -> TelegramMessage | None:
    """The update's new message if a person (not a bot) sent it in a private chat.

    Edited messages, channel posts, group chats and every other update type give None:
    the bot ignores them and sends nothing.
    """
    message = update.message
    if message is None or message.chat.type != ChatType.PRIVATE:
        return None
    user = message.from_user
    if user is None or user.is_bot:
        return None
    return message


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)  # Telegram dates are Unix time, so UTC
    return value.astimezone(UTC)


def _readable_text(tg_message: TelegramMessage) -> str | None:
    """The message text, or the caption of a photo, file, video, GIF, audio or voice
    message; None if blank."""
    if tg_message.text is not None:
        text: str | None = tg_message.text
    elif str(tg_message.content_type) in CAPTION_KINDS:
        text = tg_message.caption
    else:
        text = None
    return text if text is not None and text.strip() else None


def needs_text_only_note(update: Update) -> bool:
    """True if the customer sent something the assistant cannot read (a sticker, voice
    note, photo without caption, ...), so the channel answers with TEXT_ONLY_NOTE.

    Photos and files in an album without a caption get no note: one album would get
    one note per item. Ignored updates (see :func:`customer_message`) and service
    messages get no note either.
    """
    tg_message = customer_message(update)
    if tg_message is None or _readable_text(tg_message) is not None:
        return False
    return str(tg_message.content_type) in UNSUPPORTED_KINDS and tg_message.media_group_id is None


def update_to_message(update: Update, tenant_id: int) -> Message | None:
    """Map a Telegram update to a customer :class:`Message`, or None.

    Only ``message`` updates in private chats from people are mapped, and only when
    they carry text: the message text, or a caption (see :data:`CAPTION_KINDS`). Every
    other update gives None; :func:`needs_text_only_note` says which of those get
    :data:`TEXT_ONLY_NOTE`.

    ``meta`` holds ``update_id``, ``kind`` (Telegram's content type), and the sender's
    ``from_language_code``, ``first_name`` and ``username``. Never log it.
    """
    tg_message = customer_message(update)
    if tg_message is None or tg_message.from_user is None:
        return None
    text = _readable_text(tg_message)
    if text is None:
        return None
    kind = str(tg_message.content_type)
    user = tg_message.from_user
    return Message(
        tenant_id=tenant_id,
        channel=Channel.TELEGRAM,
        external_user_id=str(tg_message.chat.id),
        role=Role.CUSTOMER,
        text=text,
        external_message_id=str(tg_message.message_id),
        meta={
            "update_id": update.update_id,
            "kind": kind,
            "from_language_code": user.language_code,
            "first_name": user.first_name,
            "username": user.username,
        },
        created_at=_as_utc(tg_message.date),
    )


# --- sending ------------------------------------------------------------------------------


def _utf16_units(char: str) -> int:
    return 2 if ord(char) > 0xFFFF else 1


def _fitting_prefix(text: str, limit: int) -> int:
    """How many characters of ``text`` fit in ``limit`` UTF-16 code units."""
    units = 0
    for index, char in enumerate(text):
        units += _utf16_units(char)
        if units > limit:
            return index
    return len(text)


_ZWJ = "\u200d"


def _attaches_to_previous(text: str, index: int) -> bool:
    """True if ``text[index]`` belongs with the character before it, so no cut may go
    between them: a combining mark, variation selector or keycap mark, an emoji skin
    tone or tag, either side of a zero-width joiner, the low half of a surrogate pair,
    or the second letter of a flag."""
    char, before = text[index], text[index - 1]
    code = ord(char)
    if (
        unicodedata.category(char).startswith("M")
        or char == _ZWJ
        or before == _ZWJ
        or 0x1F3FB <= code <= 0x1F3FF  # skin tones
        or 0xE0020 <= code <= 0xE007F  # tags (subdivision flags)
        or (0xDC00 <= code <= 0xDFFF and 0xD800 <= ord(before) <= 0xDBFF)
    ):
        return True
    if _is_regional_indicator(char) and _is_regional_indicator(before):
        # Flags are pairs of these letters: count the run to see where pairs start.
        run = 0
        while index - 1 - run >= 0 and _is_regional_indicator(text[index - 1 - run]):
            run += 1
        return run % 2 == 1
    return False


def _is_regional_indicator(char: str) -> bool:
    return 0x1F1E6 <= ord(char) <= 0x1F1FF


def _safe_cut(text: str, cut: int) -> int:
    """Move a mid-word cut back to the start of the character sequence it would split.
    Keeps ``cut`` when the whole sequence is longer than a part (it cannot fit)."""
    position = cut
    while 0 < position < len(text) and _attaches_to_previous(text, position):
        position -= 1
    return position if position > 0 else cut


def split_text(text: str, limit: int = TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split ``text`` into parts of at most ``limit`` UTF-16 code units.

    Each cut is made at the last paragraph break (blank line) that fits, else the last
    line break, else the last space, else mid-word, never inside an emoji sequence, a
    letter with its accents or a surrogate pair (see :func:`_safe_cut`). Whitespace
    around a cut is dropped. Blank text gives an empty list.
    """
    if limit < 2:
        raise ValueError("limit must be at least 2")
    parts: list[str] = []
    rest = text.strip()
    while rest:
        fit = _fitting_prefix(rest, limit)
        if fit == len(rest):
            parts.append(rest)
            break
        cut = _safe_cut(rest, fit)
        for separator in ("\n\n", "\n", " "):
            # A separator may start right at the limit: it is dropped, not sent.
            position = rest.rfind(separator, 0, fit + len(separator))
            if position > 0:
                cut = position
                break
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return parts


@dataclass
class _ChatLock:
    lock: asyncio.Lock
    users: int = 0


class _LoopSemaphore:
    """One semaphore shared by every channel running in the current event loop.

    asyncio primitives belong to one event loop, so a new loop (a restart, or each test)
    gets a fresh semaphore, sized by MAX_CONCURRENT_HANDLERS at that moment.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def get(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_HANDLERS)
        return self._semaphore


_handler_slots = _LoopSemaphore()


class TelegramChannel:
    """One tenant's Telegram bot: receives customer messages and sends the replies.

    Wraps an aiogram :class:`~aiogram.Bot` (the Bot API client) and a
    :class:`~aiogram.Dispatcher` that routes ``message`` updates to
    :meth:`handle_update`. Feed updates with :func:`run_polling` (local testing) or the
    app from :func:`create_webhook_app` (production).

    Replies are sent as plain text: no ``parse_mode``, so model output can never inject
    HTML or Markdown, and with link previews off. Messages from one chat are handled one
    at a time in arrival order; different chats are handled concurrently.

    ``bot`` replaces the Bot made from ``token``; tests pass one with a fake session.
    It must use the same token.
    """

    def __init__(
        self, token: str, tenant_id: int, on_message: ReplyHandler, *, bot: Bot | None = None
    ) -> None:
        require_id("tenant_id", tenant_id)
        if not callable(on_message):
            raise TypeError("on_message must be an async function")
        if bot is None:
            bot = Bot(token, default=DefaultBotProperties(parse_mode=None))
        elif bot.token != token:
            raise ValueError("bot was created with a different token")
        self.tenant_id = tenant_id
        self.bot = bot
        self._on_message = on_message
        self._chat_locks: dict[int, _ChatLock] = {}
        # FSM is off: conversation state lives in our storage, not in aiogram.
        self.dispatcher = Dispatcher(disable_fsm=True)
        self.dispatcher.message.register(self._on_dispatched_message)

    def __repr__(self) -> str:
        return f"TelegramChannel(tenant_id={self.tenant_id})"

    async def process_update(self, update: Update) -> None:
        """Feed one update through the dispatcher, as polling does."""
        await self.dispatcher.feed_update(self.bot, update)

    async def _on_dispatched_message(self, message: TelegramMessage, event_update: Update) -> None:
        await self.handle_update(event_update)

    async def handle_update(self, update: Update) -> None:
        """Answer one update. Errors are logged (type only), never raised.

        Updates that are not a person's new message in a private chat are ignored, and
        so are service messages. A message the assistant cannot read (sticker, voice,
        ...) gets :data:`TEXT_ONLY_NOTE` in the customer's Telegram language.
        """
        try:
            await self._handle(update)
        except Exception as exc:
            # Some errors quote Telegram's raw answer (names, chat id, our reply), so only
            # the type is logged. Not raising also keeps aiogram from logging str(exc).
            logger.error(
                "tenant %s: answering an update failed with %s",
                self.tenant_id,
                type(exc).__name__,
            )

    async def _handle(self, update: Update) -> None:
        tg_message = customer_message(update)
        if tg_message is None:
            return
        message = update_to_message(update, self.tenant_id)
        if message is None and not needs_text_only_note(update):
            return  # e.g. a service message or a photo in an album without a caption
        chat_id = tg_message.chat.id
        async with self._chat_turn(chat_id) as admitted:
            if not admitted:
                logger.warning(
                    "tenant %s: a chat already has %d messages queued; a new one was dropped",
                    self.tenant_id,
                    MAX_PENDING_PER_CHAT,
                )
                return
            if message is None:
                user = tg_message.from_user
                language_code = user.language_code if user is not None else None
                await self.send_text(chat_id, TEXT_ONLY_NOTE.for_language_code(language_code))
                return
            reply = await self._ask(chat_id, message)
            if reply is not None:
                await self.send_text(chat_id, reply)

    async def _ask(self, chat_id: int, message: Message) -> str | None:
        """Call the reply handler while showing "typing..."; None on any failure.

        The call waits for one of MAX_CONCURRENT_HANDLERS slots first; its timeout starts
        once it has one.
        """
        deadline: asyncio.Timeout | None = None
        try:
            async with self._typing(chat_id), _handler_slots.get():
                deadline = asyncio.timeout(HANDLER_TIMEOUT_SECONDS)
                async with deadline:
                    reply = await self._on_message(message)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and deadline is not None and deadline.expired():
                logger.error(
                    "tenant %s: reply handler took over %.0f s and was stopped; no reply sent",
                    self.tenant_id,
                    HANDLER_TIMEOUT_SECONDS,
                )
            else:
                # The error's message may quote the customer's text, so only its type
                # and the code locations are logged.
                logger.error(
                    "tenant %s: reply handler failed with %s\n%s",
                    self.tenant_id,
                    type(exc).__name__,
                    "".join(traceback.format_tb(exc.__traceback__)).rstrip(),
                )
            return None
        if reply is not None and not isinstance(reply, str):
            logger.error(
                "tenant %s: reply handler returned %s, not str or None",
                self.tenant_id,
                type(reply).__name__,
            )
            return None
        return reply

    async def send_text(self, chat_id: int, text: str) -> bool:
        """Send ``text`` as plain text, split to Telegram's limit.

        Returns True if every part was sent. Blank text sends nothing and returns True.
        After a part fails, the rest are not sent. At most MAX_PARTS parts are sent.
        """
        parts = split_text(text)
        if len(parts) > MAX_PARTS:
            logger.warning(
                "tenant %s: a reply needs %d messages; only the first %d are sent",
                self.tenant_id,
                len(parts),
                MAX_PARTS,
            )
            parts = parts[:MAX_PARTS]
        for part in parts:
            if not await self._send_part(chat_id, part):
                return False
        return True

    async def _send_part(self, chat_id: int, text: str) -> bool:
        retried = False
        while True:
            try:
                await self.bot.send_message(
                    chat_id=chat_id,
                    text=text,
                    parse_mode=None,
                    # No preview cards for links the reply (model output) may contain.
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                )
                return True
            except TelegramRetryAfter as exc:
                if retried:
                    logger.warning(
                        "tenant %s: Telegram rate limit again after a retry; reply dropped",
                        self.tenant_id,
                    )
                    return False
                delay = max(float(exc.retry_after), 0.0)
                if delay > RETRY_AFTER_CAP_SECONDS:
                    logger.warning(
                        "tenant %s: Telegram rate limit asks for %.0f s, over the %.0f s cap; "
                        "reply dropped",
                        self.tenant_id,
                        delay,
                        RETRY_AFTER_CAP_SECONDS,
                    )
                    return False
                retried = True
                logger.warning(
                    "tenant %s: Telegram rate limit; retrying once in %.0f s",
                    self.tenant_id,
                    delay,
                )
                await asyncio.sleep(delay)
            except TelegramForbiddenError:
                logger.info(
                    "tenant %s: the customer blocked the bot; reply dropped", self.tenant_id
                )
                return False
            except TelegramBadRequest:
                logger.warning(
                    "tenant %s: Telegram rejected the reply (bad request); dropped", self.tenant_id
                )
                return False
            except TelegramNetworkError:
                logger.warning(
                    "tenant %s: network error while sending a reply; dropped", self.tenant_id
                )
                return False
            except TelegramAPIError as exc:
                logger.error(
                    "tenant %s: Telegram API error %s while sending a reply; dropped",
                    self.tenant_id,
                    type(exc).__name__,
                )
                return False
            except AiogramError as exc:
                # E.g. ClientDecodeError, whose text holds Telegram's raw answer with the
                # customer's name and our reply: log the type only.
                logger.error(
                    "tenant %s: aiogram error %s while sending a reply; dropped",
                    self.tenant_id,
                    type(exc).__name__,
                )
                return False

    @asynccontextmanager
    async def _typing(self, chat_id: int) -> AsyncIterator[None]:
        """Show "typing..." in the chat until the block exits."""
        task = asyncio.create_task(self._keep_typing(chat_id))
        try:
            yield
        finally:
            task.cancel()
            # wait() never raises the task's result, and still lets our own
            # cancellation through.
            await asyncio.wait([task])

    async def _keep_typing(self, chat_id: int) -> None:
        while True:
            try:
                await self.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except Exception as exc:  # only cosmetic: stop showing it, the reply still goes
                logger.debug(
                    "tenant %s: typing action failed with %s", self.tenant_id, type(exc).__name__
                )
                return
            await asyncio.sleep(TYPING_INTERVAL_SECONDS)

    @asynccontextmanager
    async def _chat_turn(self, chat_id: int) -> AsyncIterator[bool]:
        """Hold the chat's lock, so its messages are answered one at a time, in order.

        Yields False at once, without the lock, when MAX_PENDING_PER_CHAT messages of the
        chat are already queued. asyncio.Lock wakes waiters first-come first-served. The
        lock is removed when no task holds or waits for it, so idle chats use no memory.
        """
        entry = self._chat_locks.get(chat_id)
        if entry is None:
            entry = self._chat_locks[chat_id] = _ChatLock(asyncio.Lock())
        elif entry.users >= MAX_PENDING_PER_CHAT:
            yield False
            return
        entry.users += 1
        try:
            async with entry.lock:
                yield True
        finally:
            entry.users -= 1
            if entry.users == 0:
                self._chat_locks.pop(chat_id, None)

    async def close(self) -> None:
        """Close the Bot API HTTP session."""
        await self.bot.session.close()


# --- webhook mode -------------------------------------------------------------------------


def _check_secret(secret: object) -> str:
    if (
        not isinstance(secret, str)
        or not WEBHOOK_SECRET_RE.fullmatch(secret)
        or len(secret) < MIN_WEBHOOK_SECRET_LENGTH
    ):
        raise ValueError("webhook secret must be 32-256 characters of A-Z, a-z, 0-9, _ and -")
    return secret


def _check_slug(slug: object) -> str:
    if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug):
        raise ValueError("tenant slug must be 1-64 characters of A-Z, a-z, 0-9, _ and -")
    return slug


def tenant_webhook_secret(master_secret: str, slug: str) -> str:
    """The webhook secret for one tenant's bot, derived from the master secret.

    It is base64url without padding of HMAC-SHA256(master_secret, slug): 43 characters
    that Telegram accepts. Each bot gets its own, so a leaked secret exposes one bot
    only, and the master secret is never sent to Telegram.
    """
    key = _check_secret(master_secret).encode("ascii")
    digest = hmac.new(key, _check_slug(slug).encode("ascii"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _valid_content_length(value: str) -> bool:
    # isdigit() alone accepts non-ASCII digits such as "²", and a huge number of digits
    # would make int() slow or fail.
    return value.isascii() and value.isdigit() and len(value) <= 12


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None as soon as it grows over ``limit`` bytes."""
    body = bytearray()
    async with aclosing(request.stream()) as chunks:
        async for chunk in chunks:
            body += chunk
            if len(body) > limit:
                return None
    return bytes(body)


async def _process_in_background(channel: TelegramChannel, update: Update) -> None:
    try:
        await channel.process_update(update)
    except Exception as exc:
        logger.error(
            "tenant %s: processing an update failed with %s",
            channel.tenant_id,
            type(exc).__name__,
        )


async def _finish(tasks: set[asyncio.Task[None]], grace: float) -> None:
    """Let in-flight updates finish for up to ``grace`` seconds, then cancel the rest."""
    if not tasks:
        return
    _, late = await asyncio.wait(set(tasks), timeout=grace)
    if late:
        logger.warning("cancelling %d update(s) still running at shutdown", len(late))
        for task in late:
            task.cancel()
        _, stuck = await asyncio.wait(late, timeout=CANCEL_GRACE_SECONDS)
        if stuck:
            logger.error(
                "%d update(s) did not stop when cancelled; shutting down anyway", len(stuck)
            )


def create_webhook_app(channels: Mapping[str, TelegramChannel], secret: str) -> FastAPI:
    """A FastAPI app that receives Telegram webhooks for several tenants' bots.

    ``POST /telegram/{tenant_slug}`` takes the updates for ``channels[tenant_slug]``:

    - The ``X-Telegram-Bot-Api-Secret-Token`` header must equal that tenant's secret,
      ``tenant_webhook_secret(secret, tenant_slug)`` (compared in constant time), else
      401 and nothing is read or processed. :func:`set_webhook` gives Telegram the same
      secret. The check comes first, so unknown slugs are not revealed.
    - Then, in order: unknown slug, 404; a Content-Length that is not a plain number,
      400; a body over 1 MB, 413; invalid JSON or not an update, 400. An object with a
      number ``update_id`` that still fails validation is a real update this aiogram
      cannot read: it gets 200 and is dropped, because Telegram would redeliver it
      after any other answer.
    - Otherwise 200 at once; the update is answered in a background task, so Telegram
      never times out and redelivers. If it does redeliver, the storage layer stores
      each ``external_message_id`` once.

    ``GET /healthz`` answers ``{"status": "ok"}``. On shutdown, updates still being
    answered get ``SHUTDOWN_GRACE_SECONDS`` to finish and are then cancelled (they get
    ``CANCEL_GRACE_SECONDS`` to unwind); then every bot's HTTP session is closed.
    """
    _check_secret(secret)
    routes = dict(channels)
    for slug in routes:
        _check_slug(slug)
    # References to running tasks: asyncio keeps only weak ones.
    tasks: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await _finish(tasks, SHUTDOWN_GRACE_SECONDS)
            for channel in routes.values():
                try:
                    await channel.close()
                except Exception as exc:  # close the other bots anyway
                    logger.error(
                        "tenant %s: closing the bot session failed with %s",
                        channel.tenant_id,
                        type(exc).__name__,
                    )

    # No /docs or /openapi.json: this app is reachable from the internet. FastAPI's
    # OpenTelemetry is off, so no request data can reach an exporter set up elsewhere.
    app = FastAPI(
        title="Suniylash Telegram webhook",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        },
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/telegram/{tenant_slug}")
    async def receive_update(tenant_slug: str, request: Request) -> Response:
        given = request.headers.get(SECRET_HEADER)
        # Starlette decodes header bytes as latin-1, so encoding back gives the raw bytes.
        if (
            given is None
            or not SLUG_RE.fullmatch(tenant_slug)
            or not hmac.compare_digest(
                given.encode("latin-1"),
                tenant_webhook_secret(secret, tenant_slug).encode("ascii"),
            )
        ):
            logger.info("webhook request with a missing or wrong secret rejected")
            raise HTTPException(status_code=401, detail="unauthorized")
        channel = routes.get(tenant_slug)
        if channel is None:
            logger.info("webhook request for an unknown bot rejected")
            raise HTTPException(status_code=404, detail="unknown bot")
        declared = request.headers.get("content-length")
        if declared is not None:
            if not _valid_content_length(declared):
                logger.info("tenant %s: bad Content-Length rejected", channel.tenant_id)
                raise HTTPException(status_code=400, detail="bad content-length")
            if int(declared) > MAX_WEBHOOK_BODY_BYTES:
                logger.info("tenant %s: webhook body over 1 MB rejected", channel.tenant_id)
                raise HTTPException(status_code=413, detail="body too large")
        try:
            body = await _read_body(request, MAX_WEBHOOK_BODY_BYTES)
        except ClientDisconnect:
            raise HTTPException(status_code=400, detail="incomplete body") from None
        if body is None:
            logger.info("tenant %s: webhook body over 1 MB rejected", channel.tenant_id)
            raise HTTPException(status_code=413, detail="body too large")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError) as exc:  # bad JSON or UTF-8, or nested too deep
            logger.info(
                "tenant %s: webhook body is not JSON (%s)", channel.tenant_id, type(exc).__name__
            )
            raise HTTPException(status_code=400, detail="invalid update") from None
        try:
            update = Update.model_validate(data, context={"bot": channel.bot})
        except (ValueError, RecursionError) as exc:  # pydantic's ValidationError is a ValueError
            # The error text quotes the input (customer text): log its type only.
            update_id = data.get("update_id") if isinstance(data, dict) else None
            if type(update_id) is int:
                # A real update this aiogram version cannot read. Answering 400 would make
                # Telegram deliver it again and again, so it is dropped.
                logger.warning(
                    "tenant %s: update %d does not validate (%s); dropped",
                    channel.tenant_id,
                    update_id,
                    type(exc).__name__,
                )
                return Response(status_code=200)
            logger.info(
                "tenant %s: webhook body is not an update (%s)",
                channel.tenant_id,
                type(exc).__name__,
            )
            raise HTTPException(status_code=400, detail="invalid update") from None
        task = asyncio.create_task(_process_in_background(channel, update))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return Response(status_code=200)

    return app


# --- running a bot ------------------------------------------------------------------------


def webhook_url(base_url: str, slug: str) -> str:
    """``{base_url}/telegram/{slug}``. ``base_url`` must pass the PUBLIC_BASE_URL rules:
    https, and a port Telegram calls."""
    if not is_public_base_url(base_url):
        raise ValueError(
            "base_url must be an https:// URL on port 443, 80, 88 or 8443 (see PUBLIC_BASE_URL)"
        )
    return f"{base_url.rstrip('/')}/telegram/{_check_slug(slug)}"


async def set_webhook(channel: TelegramChannel, base_url: str, slug: str, secret: str) -> str:
    """Ask Telegram to post this bot's updates to ``{base_url}/telegram/{slug}``.

    Telegram then sends ``tenant_webhook_secret(secret, slug)`` in the
    ``X-Telegram-Bot-Api-Secret-Token`` header, and only ``message`` updates, over one
    connection at a time, so one chat's updates arrive in order (the endpoint answers in
    milliseconds). Returns the webhook URL. This calls the real Bot API.
    """
    url = webhook_url(base_url, slug)
    await channel.bot.set_webhook(
        url=url,
        secret_token=tenant_webhook_secret(secret, slug),
        allowed_updates=list(ALLOWED_UPDATES),
        max_connections=1,
    )
    return url


async def run_polling(channel: TelegramChannel) -> None:
    """Fetch updates by long polling until Ctrl+C. Meant for local testing.

    Any webhook is deleted first, because Telegram refuses polling while one is set.
    Updates still being answered at shutdown get ``SHUTDOWN_GRACE_SECONDS`` to finish.
    """
    try:
        await channel.bot.delete_webhook(drop_pending_updates=False)
    except BaseException:
        await channel.close()  # start_polling would have closed it; it never ran
        raise
    await channel.dispatcher.start_polling(
        channel.bot,
        allowed_updates=list(ALLOWED_UPDATES),
        tasks_shutdown_timeout=SHUTDOWN_GRACE_SECONDS,
    )


def configure_logging(level: str) -> None:
    """Log to stderr at ``level``, keeping aiogram's per-update logs out.

    ``aiogram.event`` writes a line with the id of every update, and at DEBUG level the
    whole update with the customer's text, so it is held at WARNING whatever ``level``.
    """
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)


# --- command line: check a bot token with an echo reply -----------------------------------

DEMO_TENANT_ID = 1
ECHO_PREFIX = "Bot ishlayapti ✅ Siz yozdingiz: "


async def echo_reply(message: Message) -> str:
    """Stand-in ReplyHandler that repeats the customer's text, until task B7 wires in
    the real assistant."""
    return ECHO_PREFIX + message.text


async def _serve_webhook(
    channel: TelegramChannel, slug: str, secret: str, base_url: str, host: str, port: int
) -> None:
    """Serve the webhook app, and set the webhook once the server is listening (Telegram
    may post right away). If setting it fails, the server stops and the error is raised."""
    app = create_webhook_app({slug: channel}, secret)
    level = logging.getLevelName(logging.getLogger().getEffectiveLevel()).lower()
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level=level))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        if serving.done():
            await serving  # it stopped before listening (e.g. port taken): raise why
            return
        await asyncio.sleep(0.05)
    try:
        url = await set_webhook(channel, base_url, slug, secret)
    except BaseException:
        server.should_exit = True
        await serving
        raise
    logger.info("webhook set: Telegram will post updates to %s", url)
    await serving


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m suniylash_ai.channels.telegram``: run one bot with the echo reply."""
    parser = argparse.ArgumentParser(
        prog="python -m suniylash_ai.channels.telegram",
        description=(
            "Run the Telegram bot from TELEGRAM_BOT_TOKEN with an echo reply, to check the "
            "token and the setup. It answers real messages: use a test bot."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=sorted(TELEGRAM_MODES),
        help="polling (local test) or webhook (server); default: TELEGRAM_MODE, else polling",
    )
    parser.add_argument("--slug", default="demo", help="webhook URL path part (default: demo)")
    parser.add_argument("--host", default="127.0.0.1", help="webhook mode: listen address")
    parser.add_argument("--port", type=int, default=8080, help="webhook mode: listen port")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        mode = args.mode or settings.telegram_mode
        token = settings.require("TELEGRAM_BOT_TOKEN")
        if mode == "webhook":
            secret = settings.require("TELEGRAM_WEBHOOK_SECRET")
            base_url = settings.require("PUBLIC_BASE_URL")
            _check_slug(args.slug)
        channel = TelegramChannel(token, DEMO_TENANT_ID, echo_reply)
    except (ConfigError, ValueError, TokenValidationError) as exc:
        # These messages never contain secret values.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    configure_logging(settings.log_level)
    try:
        if mode == "webhook":
            asyncio.run(_serve_webhook(channel, args.slug, secret, base_url, args.host, args.port))
        else:
            asyncio.run(run_polling(channel))
    except TelegramAPIError as exc:
        # aiogram keeps the token out of these messages.
        print(f"error: Telegram refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
