"""Tests for the Telegram webhook app via FastAPI's TestClient. Offline; all data is made up.

Leaving ``with TestClient(app)`` runs the app's shutdown, which waits for the
background tasks, so assertions after the block see the finished work.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import threading
import time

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
    tenant_webhook_secret,
)
from suniylash_ai.core import Message

# Made-up values, built at runtime so secret scanners do not flag them.
SECRET = "fake" + "-webhook_secret-" + "0123456789" + "abcdef"  # the master secret, 36 chars
TOKENS = {"shop-a": "111111:FAKE-token-shop-a", "shop-b": "222222:FAKE-token-shop-b"}
URL = "/telegram/shop-a"


def header_for(slug: str) -> dict[str, str]:
    """The header Telegram sends for this tenant's bot."""
    return {SECRET_HEADER: tenant_webhook_secret(SECRET, slug)}


GOOD = header_for("shop-a")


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
        {SECRET_HEADER: GOOD[SECRET_HEADER].upper()},
        {SECRET_HEADER: GOOD[SECRET_HEADER] + "x"},
        {SECRET_HEADER: GOOD[SECRET_HEADER][:-1]},
        {SECRET_HEADER: "sécret".encode("latin-1")},
        {"X-Other-Header": GOOD[SECRET_HEADER]},
        {SECRET_HEADER: SECRET},  # the master secret is never what Telegram sends
        header_for("shop-b"),  # another tenant's secret
    ],
    ids=[
        "missing",
        "empty",
        "wrong",
        "case",
        "longer",
        "shorter",
        "non_ascii",
        "other_header",
        "master",
        "other_tenant",
    ],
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
        response = client.post(
            "/telegram/shop-z", json=update_payload(text="Salom"), headers=header_for("shop-z")
        )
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


def unreadable_update(update_id: object) -> dict:
    """An update-shaped object that fails validation (message_id is not a number), with
    private markers in it."""
    payload = update_payload(text="Maxfiy savol 6643", first_name="SampleFirstName6643")
    payload["update_id"] = update_id
    payload["message"]["message_id"] = "not-a-number"
    return payload


def test_update_that_fails_validation_is_200_and_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, json=unreadable_update(6643), headers=GOOD)
        assert response.status_code == 200
    assert handler.messages == []
    assert tenants.sessions["shop-a"].calls == []
    assert "update 6643 does not validate (ValidationError); dropped" in caplog.text
    for private in ("Maxfiy savol 6643", "SampleFirstName6643", "not-a-number", str(CHAT_ID)):
        assert private not in caplog.text


@pytest.mark.parametrize("update_id", ["6643", True, None, 6643.0, [6643]])
def test_invalid_update_without_a_number_id_is_400(
    update_id: object, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, json=unreadable_update(update_id), headers=GOOD)
        assert response.status_code == 400
    assert handler.messages == []
    assert "not an update (ValidationError)" in caplog.text
    for private in ("Maxfiy savol 6643", "SampleFirstName6643", "not-a-number"):
        assert private not in caplog.text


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
                "/telegram/shop-b",
                json=update_payload(text="B ga", update_id=2),
                headers=header_for("shop-b"),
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


def test_shutdown_cancels_updates_that_take_too_long(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tg, "SHUTDOWN_GRACE_SECONDS", 0.1)
    caplog.set_level(logging.DEBUG)
    started = threading.Event()
    cancelled = threading.Event()

    async def stuck(message: Message) -> str:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    tenants, _ = one_tenant(stuck)
    session = tenants.sessions["shop-a"]
    cancelled_before_close: list[bool] = []
    real_close = session.close

    async def close() -> None:
        cancelled_before_close.append(cancelled.is_set())
        await real_close()

    session.close = close
    with TestClient(tenants.app()) as client:
        assert client.post(URL, json=update_payload(text="Salom"), headers=GOOD).status_code == 200
        assert started.wait(5)
    # Our shutdown cancelled the handler before closing the bot, not a later teardown.
    assert cancelled_before_close == [True]
    assert "cancelling 1 update(s) still running at shutdown" in caplog.text
    assert session.of(SendMessage) == []
    assert session.closed


def test_every_bot_is_closed_even_if_one_close_fails(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    tenants = Tenants({"shop-a": Recorder(), "shop-b": Recorder()})

    async def broken_close() -> None:
        raise RuntimeError("close failed")

    tenants.sessions["shop-a"].close = broken_close
    with TestClient(tenants.app()):
        pass
    assert tenants.sessions["shop-b"].closed
    assert "tenant 1: closing the bot session failed with RuntimeError" in caplog.text


def test_shutdown_does_not_wait_forever_for_a_task_that_ignores_cancel(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(tg, "SHUTDOWN_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(tg, "CANCEL_GRACE_SECONDS", 0.05)
    caplog.set_level(logging.DEBUG)
    started = threading.Event()

    async def stubborn(message: Message) -> str:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.5)  # slow to stop; a second cancel ends it
            raise
        return "never"

    tenants, _ = one_tenant(stubborn)
    with TestClient(tenants.app()) as client:
        assert client.post(URL, json=update_payload(text="Salom"), headers=GOOD).status_code == 200
        assert started.wait(5)
        shutdown_began = time.monotonic()
    assert time.monotonic() - shutdown_began < 0.45  # did not wait for the 0.5 s unwinding
    assert "1 update(s) did not stop when cancelled" in caplog.text
    assert tenants.sessions["shop-a"].closed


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


def test_error_responses_are_fixed_and_never_echo_a_secret() -> None:
    tenants, _ = one_tenant()
    with TestClient(tenants.app()) as client:
        responses = {
            "unauthorized": client.post(
                URL, json=update_payload(text="x"), headers={SECRET_HEADER: SECRET}
            ),
            "unknown bot": client.post(
                "/telegram/shop-z", json=update_payload(text="x"), headers=header_for("shop-z")
            ),
            "body too large": client.post(
                URL, content=b" " * (MAX_WEBHOOK_BODY_BYTES + 1), headers=GOOD
            ),
            "invalid update": client.post(URL, content=b"{bad", headers=GOOD),
            "bad content-length": client.post(
                URL, content=b"{}", headers={**GOOD, "content-length": "-1"}
            ),
        }
        ok = client.post(URL, json=update_payload(text="x"), headers=GOOD)
    codes = {name: response.status_code for name, response in responses.items()}
    assert codes == {
        "unauthorized": 401,
        "unknown bot": 404,
        "body too large": 413,
        "invalid update": 400,
        "bad content-length": 400,
    }
    for detail, response in responses.items():
        assert response.json() == {"detail": detail}
    assert ok.status_code == 200
    assert ok.content == b""
    secrets = (SECRET, GOOD[SECRET_HEADER], header_for("shop-z")[SECRET_HEADER])
    for response in [*responses.values(), ok]:
        for secret in secrets:
            assert secret not in response.text
            assert secret not in str(response.headers)


def test_background_failure_logs_only_the_error_type(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    tenants, _ = one_tenant()

    async def broken(update) -> None:
        raise RuntimeError("Maxfiy savol 7711 from SampleFirstName7711")

    monkeypatch.setattr(tenants.channels["shop-a"], "process_update", broken)
    with TestClient(tenants.app()) as client:
        assert client.post(URL, json=update_payload(text="x"), headers=GOOD).status_code == 200
    assert "processing an update failed with RuntimeError" in caplog.text
    assert "Maxfiy savol 7711" not in caplog.text
    assert "SampleFirstName7711" not in caplog.text


def test_secret_is_compared_with_compare_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[bytes, bytes]] = []
    real = hmac.compare_digest

    def spy(given: bytes, expected: bytes) -> bool:
        calls.append((given, expected))
        return real(given, expected)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    tenants, _ = one_tenant()
    right = GOOD[SECRET_HEADER].encode()
    with TestClient(tenants.app()) as client:
        assert client.post(URL, json=update_payload(text="x"), headers=GOOD).status_code == 200
        wrong = client.post(URL, json=update_payload(text="x"), headers={SECRET_HEADER: "nope"})
        assert wrong.status_code == 401
    assert calls == [(right, right), (b"nope", right)]


def test_declared_length_over_the_limit_is_413_before_reading() -> None:
    tenants, handler = one_tenant()
    small = json.dumps(update_payload(text="Salom")).encode()
    declared = str(MAX_WEBHOOK_BODY_BYTES + 1)
    with TestClient(tenants.app()) as client:
        response = client.post(URL, content=small, headers={**GOOD, "content-length": declared})
        assert response.status_code == 413
    assert handler.messages == []


@pytest.mark.parametrize("value", ["-1", " 10", "", "1e3", "0x10", "1" * 13, "1" * 5000])
def test_bad_content_length_is_400(value: str) -> None:
    tenants, handler = one_tenant()
    with TestClient(tenants.app()) as client:
        response = client.post(URL, content=b"{}", headers={**GOOD, "content-length": value})
        assert response.status_code == 400
    assert handler.messages == []


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("0", True),
        ("1048576", True),
        ("123456789012", True),
        ("1234567890123", False),
        ("\u00b2", False),  # a superscript two: isdigit() is True, but it is no ASCII digit
        ("\u0661\u0662", False),  # Arabic-Indic digits
        ("-1", False),
        ("", False),
    ],
)
def test_content_length_validator(value: str, ok: bool) -> None:
    assert tg._valid_content_length(value) is ok


def test_fastapi_telemetry_is_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # With these set, FastAPI would try to set up OTLP exporters unless told not to.
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    caplog.set_level(logging.DEBUG)
    tenants, _ = one_tenant()
    app = tenants.app()
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
    assert "telemetry" not in caplog.text
    # FastAPI 0.166 keeps the resolved telemetry settings here.
    flags = ("tracing", "metrics", "logs", "operation_spans", "auto_configure")
    assert {flag: app._telemetry[flag] for flag in flags} == dict.fromkeys(flags, False)


def test_rejected_requests_log_at_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="suniylash_ai")
    tenants, _ = one_tenant()
    with TestClient(tenants.app()) as client:
        client.post(URL, json=update_payload(text="x"), headers={SECRET_HEADER: "nope"})
        client.post("/telegram/shop-z", json={}, headers=header_for("shop-z"))
        client.post(URL, content=b"{}", headers={**GOOD, "content-length": "-1"})
        client.post(URL, content=b" " * (MAX_WEBHOOK_BODY_BYTES + 1), headers=GOOD)
        client.post(URL, content=b"{bad", headers=GOOD)
        client.post(URL, json={"hello": "world"}, headers=GOOD)
    ours = [r for r in caplog.records if r.name == "suniylash_ai.channels.telegram"]
    assert len(ours) == 6
    assert {r.levelname for r in ours} == {"INFO"}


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
