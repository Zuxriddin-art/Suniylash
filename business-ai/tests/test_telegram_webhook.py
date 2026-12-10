"""Tests for the Telegram webhook app via FastAPI's TestClient. Offline; all data is made up.

Leaving ``with TestClient(app)`` runs the app's shutdown, which waits for the
background tasks, so assertions after the block see the finished work.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage
from fastapi.testclient import TestClient
from telegram_fakes import CHAT_ID, FakeSession, update_payload

from suniylash_ai.channels import telegram as tg
from suniylash_ai.channels.telegram import (
    MAX_WEBHOOK_BODY_BYTES,
    SECRET_HEADER,
    TelegramChannel,
    create_webhook_app,
)
from suniylash_ai.core import Message

# Made-up values, built at runtime so secret scanners do not flag them.
SECRET = "fake" + "-webhook_secret-" + "0123456789"
TOKENS = {"shop-a": "111111:FAKE-token-shop-a", "shop-b": "222222:FAKE-token-shop-b"}
URL = "/telegram/shop-a"
GOOD = {SECRET_HEADER: SECRET}


class Recorder:
    """A ReplyHandler that records the messages it gets."""

    def __init__(self, reply: str | None = "Javob") -> None:
        self.reply = reply
        self.messages: list[Message] = []

    async def __call__(self, message: Message) -> str | None:
        self.messages.append(message)
        return self.reply


class Tenants:
    def __init__(self, handlers: dict[str, object]) -> None:
        self.handlers = handlers
        self.sessions = {slug: FakeSession() for slug in handlers}
        self.channels = {
            slug: TelegramChannel(
                TOKENS[slug],
                tenant_id=index + 1,
                on_message=handler,
                bot=Bot(TOKENS[slug], session=self.sessions[slug]),
            )
            for index, (slug, handler) in enumerate(handlers.items())
        }

    def app(self):
        return create_webhook_app(self.channels, SECRET)


def one_tenant(handler: object | None = None) -> tuple[Tenants, Recorder | object]:
    handler = handler or Recorder()
    return Tenants({"shop-a": handler}), handler


def test_valid_update_returns_200_and_is_answered_once() -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, json=update_payload(text="Salom"), headers=GOOD)
        assert response.status_code == 200
    assert [m.text for m in handler.messages] == ["Salom"]
    session = tenants.sessions["shop-a"]
    assert session.sent_texts(CHAT_ID) == ["Javob"]
    assert len(session.of(SendMessage)) == 1
    assert session.closed  # shutdown closed the bot's HTTP session


def test_200_comes_back_before_the_reply_is_ready() -> None:
    started = threading.Event()
    release = threading.Event()

    async def slow(message: Message) -> str:
        started.set()
        for _ in range(500):  # at most ~5 s, so a broken app fails instead of hanging
            if release.is_set():
                break
            await asyncio.sleep(0.01)
        return "Kech javob"

    tenants, _ = one_tenant(slow)
    session = tenants.sessions["shop-a"]
    with TestClient(tenants.app()) as client:
        response = client.post(URL, json=update_payload(text="Salom"), headers=GOOD)
        assert response.status_code == 200
        assert started.wait(5)
        assert session.of(SendMessage) == []  # still being answered in the background
        release.set()
    assert session.sent_texts(CHAT_ID) == ["Kech javob"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {SECRET_HEADER: ""},
        {SECRET_HEADER: "wrong-secret"},
        {SECRET_HEADER: SECRET.upper()},
        {SECRET_HEADER: SECRET + "x"},
        {SECRET_HEADER: SECRET[:-1]},
        {SECRET_HEADER: "sécret".encode("latin-1")},
        {"X-Other-Header": SECRET},
    ],
    ids=["missing", "empty", "wrong", "case", "longer", "shorter", "non_ascii", "other_header"],
)
def test_missing_or_wrong_secret_is_401_and_nothing_is_processed(headers: dict) -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, json=update_payload(text="Salom"), headers=headers)
        assert response.status_code == 401
    assert handler.messages == []
    assert tenants.sessions["shop-a"].calls == []


def test_secret_is_checked_before_slug_and_body() -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        unknown = client.post("/telegram/nope", json=update_payload(text="Salom"))
        huge = client.post(URL, content=b" " * (MAX_WEBHOOK_BODY_BYTES + 1))
        bad = client.post(URL, content=b"{not json", headers={SECRET_HEADER: "wrong"})
    assert [unknown.status_code, huge.status_code, bad.status_code] == [401, 401, 401]
    assert handler.messages == []


def test_unknown_slug_is_404() -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post("/telegram/shop-z", json=update_payload(text="Salom"), headers=GOOD)
        assert response.status_code == 404
    assert handler.messages == []


@pytest.mark.parametrize(
    "body",
    [
        b"{not json",
        b"",
        b"\xff\xfe\x00",
        b"[1, 2, 3]",
        b"null",
        b'{"hello": "world"}',
        b'{"update_id": "not a number"}',
        b"[" * 100_000 + b"]" * 100_000,
    ],
    ids=["bad_json", "empty", "bad_utf8", "list", "null", "no_update_id", "bad_id", "deep"],
)
def test_invalid_json_or_update_is_400(body: bytes) -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(
            URL, content=body, headers={**GOOD, "Content-Type": "application/json"}
        )
        assert response.status_code == 400
    assert handler.messages == []
    assert tenants.sessions["shop-a"].calls == []


def test_oversized_body_is_413() -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, content=b" " * (MAX_WEBHOOK_BODY_BYTES + 1), headers=GOOD)
        assert response.status_code == 413
    assert handler.messages == []


def test_oversized_streamed_body_without_length_is_413() -> None:
    tenants, handler = one_tenant()
    chunk = b" " * (256 * 1024)

    def chunks():
        for _ in range(5):  # 1.25 MB in total, sent without a Content-Length
            yield chunk

    with TestClient(tenants.app()) as client:
        response = client.post(URL, content=chunks(), headers=GOOD)
        assert response.status_code == 413
    assert handler.messages == []


def test_body_of_exactly_one_megabyte_is_accepted() -> None:
    tenants, handler = one_tenant()
    body = json.dumps(update_payload(text="Salom")).encode()
    body += b" " * (MAX_WEBHOOK_BODY_BYTES - len(body))
    assert len(body) == MAX_WEBHOOK_BODY_BYTES
    with TestClient(tenants.app()) as client:
        response = client.post(URL, content=body, headers=GOOD)
        assert response.status_code == 200
    assert [m.text for m in handler.messages] == ["Salom"]


def test_each_slug_goes_to_its_own_bot() -> None:
    a, b = Recorder("A javob"), Recorder("B javob")
    tenants = Tenants({"shop-a": a, "shop-b": b})
    with TestClient(tenants.app()) as client:
        assert (
            client.post(
                "/telegram/shop-b", json=update_payload(text="B ga", update_id=2), headers=GOOD
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/telegram/shop-a", json=update_payload(text="A ga", update_id=1), headers=GOOD
            ).status_code
            == 200
        )
    assert [m.text for m in a.messages] == ["A ga"]
    assert [m.text for m in b.messages] == ["B ga"]
    assert a.messages[0].tenant_id == 1
    assert b.messages[0].tenant_id == 2
    assert tenants.sessions["shop-a"].sent_texts() == ["A javob"]
    assert tenants.sessions["shop-b"].sent_texts() == ["B javob"]


def test_ignored_update_is_200_with_no_reply() -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        payload = update_payload(text="Tahrir", field="edited_message")
        assert client.post(URL, json=payload, headers=GOOD).status_code == 200
    assert handler.messages == []
    assert tenants.sessions["shop-a"].calls == []


def test_shutdown_cancels_updates_that_take_too_long(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "SHUTDOWN_GRACE_SECONDS", 0.1)
    started = threading.Event()

    async def stuck(message: Message) -> str:
        started.set()
        await asyncio.sleep(3600)
        return "never"

    tenants, _ = one_tenant(stuck)
    with TestClient(tenants.app()) as client:
        assert client.post(URL, json=update_payload(text="Salom"), headers=GOOD).status_code == 200
        assert started.wait(5)
    session = tenants.sessions["shop-a"]
    assert session.of(SendMessage) == []
    assert session.closed


def test_webhook_logs_nothing_private(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    tenants, _ = one_tenant(Recorder("Maxfiy javob 5531"))
    with TestClient(tenants.app()) as client:
        client.post(
            URL,
            json=update_payload(text="Maxfiy savol 8812", first_name="SampleFirstName8812"),
            headers=GOOD,
        )
        client.post(URL, content=b"{bad", headers=GOOD)
        client.post(URL, json=update_payload(text="x"), headers={SECRET_HEADER: "wrong-guess"})
    for private in (
        "Maxfiy savol 8812",
        "Maxfiy javob 5531",
        "SampleFirstName8812",
        SECRET,
        "wrong-guess",
        TOKENS["shop-a"],
        str(CHAT_ID),
    ):
        assert private not in caplog.text


def test_healthz() -> None:
    tenants, _ = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_docs_are_not_exposed(path: str) -> None:
    tenants, _ = one_tenant()
    with TestClient(tenants.app()) as client:
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("secret", ["", "has space", "x" * 257, "bad/char", None])
def test_bad_secret_rejected_without_leaking(secret: object) -> None:
    tenants, _ = one_tenant()
    with pytest.raises(ValueError) as exc:
        create_webhook_app(tenants.channels, secret)  # type: ignore[arg-type]
    if secret:
        assert str(secret) not in str(exc.value)


@pytest.mark.parametrize("slug", ["", "has/slash", "has space", "x" * 65, "nuqta.bor"])
def test_bad_slug_rejected(slug: str) -> None:
    tenants, _ = one_tenant()
    with pytest.raises(ValueError):
        create_webhook_app({slug: tenants.channels["shop-a"]}, SECRET)
