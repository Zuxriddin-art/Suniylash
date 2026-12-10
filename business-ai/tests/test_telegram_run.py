"""Tests for polling, set_webhook and the command line. Offline: the Bot API is a fake, and
the CLI's runners are replaced, so no test ever reaches Telegram. All data is made up."""

from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import subprocess
import sys

import pytest
from aiogram.exceptions import TelegramUnauthorizedError
from aiogram.methods import DeleteWebhook, GetMe, GetUpdates, SendMessage, SetWebhook
from telegram_fakes import CHAT_ID, FAKE_TOKEN, FakeSession, make_bot, make_update, run

from suniylash_ai.channels import telegram as tg
from suniylash_ai.channels.telegram import (
    DEMO_TENANT_ID,
    ECHO_PREFIX,
    TelegramChannel,
    configure_logging,
    echo_reply,
    main,
    run_polling,
    set_webhook,
    webhook_url,
)
from suniylash_ai.config import ENV_VARS
from suniylash_ai.core import Channel, Message, Role

# Built at runtime so secret scanners do not flag it.
SECRET = "fake" + "-webhook_secret-" + "42"


def make_channel(session: FakeSession) -> TelegramChannel:
    return TelegramChannel(FAKE_TOKEN, DEMO_TENANT_ID, echo_reply, bot=make_bot(session))


# --- polling ------------------------------------------------------------------------------


def test_run_polling_deletes_webhook_first_then_answers_updates() -> None:
    async def scenario() -> FakeSession:
        session = FakeSession()
        channel = make_channel(session)
        session.pending_updates = [make_update(text="Salom", update_id=10)]
        replied = asyncio.Event()
        session.on_call = lambda method: replied.set() if isinstance(method, SendMessage) else None
        polling = asyncio.create_task(run_polling(channel))
        await asyncio.wait_for(replied.wait(), timeout=5)
        await asyncio.wait_for(channel.dispatcher.stop_polling(), timeout=5)
        await asyncio.wait_for(polling, timeout=5)
        return session

    session = run(scenario())
    first = session.calls[0]
    assert isinstance(first, DeleteWebhook)
    assert first.drop_pending_updates is False
    assert session.of(GetMe)
    polls = session.of(GetUpdates)
    assert polls and all(call.allowed_updates == ["message"] for call in polls)
    assert session.calls.index(first) < session.calls.index(polls[0])
    assert session.sent_texts(CHAT_ID) == [ECHO_PREFIX + "Salom"]
    assert session.closed


# --- set_webhook --------------------------------------------------------------------------


def test_set_webhook_sends_url_secret_and_allowed_updates() -> None:
    async def scenario() -> tuple[FakeSession, str]:
        session = FakeSession()
        url = await set_webhook(make_channel(session), "https://bot.example.com/", "shop-a", SECRET)
        return session, url

    session, url = run(scenario())
    assert url == "https://bot.example.com/telegram/shop-a"
    (call,) = session.calls
    assert isinstance(call, SetWebhook)
    assert call.url == url
    assert call.secret_token == SECRET
    assert call.allowed_updates == ["message"]


@pytest.mark.parametrize(
    ("base_url", "slug", "secret"),
    [
        ("http://bot.example.com", "shop-a", SECRET),
        ("bot.example.com", "shop-a", SECRET),
        ("https://bot.example.com", "shop/a", SECRET),
        ("https://bot.example.com", "", SECRET),
        ("https://bot.example.com", "shop-a", "bad secret"),
        ("https://bot.example.com", "shop-a", ""),
    ],
)
def test_set_webhook_rejects_bad_input_without_calling_telegram(
    base_url: str, slug: str, secret: str
) -> None:
    session = FakeSession()
    with pytest.raises(ValueError):
        run(set_webhook(make_channel(session), base_url, slug, secret))
    assert session.calls == []


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://bot.example.com", "https://bot.example.com/telegram/shop-a"),
        ("https://bot.example.com/", "https://bot.example.com/telegram/shop-a"),
        ("https://example.com/suniylash/", "https://example.com/suniylash/telegram/shop-a"),
        ("https://bot.example.com:8443", "https://bot.example.com:8443/telegram/shop-a"),
    ],
)
def test_webhook_url(base_url: str, expected: str) -> None:
    assert webhook_url(base_url, "shop-a") == expected


# --- echo handler and logging -------------------------------------------------------------


def test_echo_reply() -> None:
    message = Message(
        tenant_id=1,
        channel=Channel.TELEGRAM,
        external_user_id=str(CHAT_ID),
        role=Role.CUSTOMER,
        text="Salom, {ism}!",
    )
    assert run(echo_reply(message)) == "Bot ishlayapti ✅ Siz yozdingiz: Salom, {ism}!"


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    event = logging.getLogger("aiogram.event")
    saved = (root.level, list(root.handlers), event.level)
    yield
    root.setLevel(saved[0])
    root.handlers[:] = saved[1]
    event.setLevel(saved[2])


@pytest.mark.usefixtures("restore_logging")
@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
def test_configure_logging_keeps_aiogram_update_logs_out(level: str) -> None:
    configure_logging(level)
    assert logging.getLogger("aiogram.event").level == logging.WARNING


# --- command line -------------------------------------------------------------------------


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pytest.MonkeyPatch:
    """No settings from the real environment or a .env file."""
    monkeypatch.chdir(tmp_path)
    for name in ENV_VARS.values():
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def recorded_runs(clean_env: pytest.MonkeyPatch, restore_logging) -> list[tuple]:
    """Replace the runners, so main() is tested without reaching Telegram."""
    runs: list[tuple] = []

    async def fake_polling(channel: TelegramChannel) -> None:
        runs.append(("polling", channel))

    async def fake_webhook(channel, slug, secret, base_url, host, port) -> None:
        runs.append(("webhook", channel, slug, secret, base_url, host, port))

    clean_env.setattr(tg, "run_polling", fake_polling)
    clean_env.setattr(tg, "_serve_webhook", fake_webhook)
    return runs


def test_main_polling_uses_token_and_echo(
    recorded_runs: list[tuple], clean_env: pytest.MonkeyPatch
) -> None:
    clean_env.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    assert main([]) == 0
    ((mode, channel),) = recorded_runs
    assert mode == "polling"
    assert channel.bot.token == FAKE_TOKEN
    assert channel.tenant_id == DEMO_TENANT_ID
    assert channel._on_message is echo_reply


def test_main_mode_flag_wins_over_env(
    recorded_runs: list[tuple], clean_env: pytest.MonkeyPatch
) -> None:
    clean_env.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    clean_env.setenv("TELEGRAM_MODE", "webhook")
    assert main(["--mode", "polling"]) == 0
    assert recorded_runs[0][0] == "polling"


def test_main_webhook_passes_settings(
    recorded_runs: list[tuple], clean_env: pytest.MonkeyPatch
) -> None:
    clean_env.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    clean_env.setenv("TELEGRAM_MODE", "webhook")
    clean_env.setenv("TELEGRAM_WEBHOOK_SECRET", SECRET)
    clean_env.setenv("PUBLIC_BASE_URL", "https://bot.example.com")
    assert main(["--slug", "shop-a", "--port", "9000"]) == 0
    ((mode, channel, slug, secret, base_url, host, port),) = recorded_runs
    assert (mode, slug, secret, base_url, host, port) == (
        "webhook",
        "shop-a",
        SECRET,
        "https://bot.example.com",
        "127.0.0.1",
        9000,
    )
    assert channel.bot.token == FAKE_TOKEN


@pytest.mark.parametrize(
    ("env", "args", "named"),
    [
        ({}, [], "TELEGRAM_BOT_TOKEN"),
        ({"TELEGRAM_BOT_TOKEN": "not-a-token"}, [], "Token is invalid"),
        ({"TELEGRAM_BOT_TOKEN": FAKE_TOKEN}, ["--mode", "webhook"], "TELEGRAM_WEBHOOK_SECRET"),
        (
            {"TELEGRAM_BOT_TOKEN": FAKE_TOKEN, "TELEGRAM_WEBHOOK_SECRET": SECRET},
            ["--mode", "webhook"],
            "PUBLIC_BASE_URL",
        ),
        (
            {
                "TELEGRAM_BOT_TOKEN": FAKE_TOKEN,
                "TELEGRAM_WEBHOOK_SECRET": SECRET,
                "PUBLIC_BASE_URL": "https://bot.example.com",
            },
            ["--mode", "webhook", "--slug", "bad/slug"],
            "slug",
        ),
        ({"TELEGRAM_BOT_TOKEN": FAKE_TOKEN, "TELEGRAM_WEBHOOK_SECRET": "bad secret"}, [], "1-256"),
    ],
)
def test_main_setup_errors_exit_2_without_leaking(
    recorded_runs: list[tuple],
    clean_env: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env: dict[str, str],
    args: list[str],
    named: str,
) -> None:
    for name, value in env.items():
        clean_env.setenv(name, value)
    assert main(args) == 2
    assert recorded_runs == []
    err = capsys.readouterr().err
    assert named in err
    for secret in (FAKE_TOKEN, SECRET, "not-a-token", "bad secret"):
        assert secret not in err


def test_main_reports_telegram_errors_without_leaking(
    clean_env: pytest.MonkeyPatch, restore_logging, capsys: pytest.CaptureFixture[str]
) -> None:
    async def refused(channel: TelegramChannel) -> None:
        raise TelegramUnauthorizedError(method=GetMe(), message="Unauthorized")

    clean_env.setattr(tg, "run_polling", refused)
    clean_env.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    assert main([]) == 1
    err = capsys.readouterr().err
    assert "TelegramUnauthorizedError" in err
    assert FAKE_TOKEN not in err


def test_main_rejects_unknown_mode(recorded_runs: list[tuple]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--mode", "push"])
    assert exc.value.code == 2
    assert recorded_runs == []


def _run_module(args: list[str], cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    # No Telegram settings at all, so the bot can never start for real.
    env = {key: value for key, value in os.environ.items() if key not in ENV_VARS.values()}
    return subprocess.run(
        [sys.executable, "-m", "suniylash_ai.channels.telegram", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_module_entry_point_help(tmp_path: pathlib.Path) -> None:
    result = _run_module(["--help"], tmp_path)
    assert result.returncode == 0
    assert "--mode" in result.stdout


def test_module_entry_point_without_token_exits_2(tmp_path: pathlib.Path) -> None:
    result = _run_module(["--mode", "polling"], tmp_path)
    assert result.returncode == 2
    assert "TELEGRAM_BOT_TOKEN" in result.stderr
