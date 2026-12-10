"""Tests for the Telegram channel settings. All secret values here are made-up placeholders."""

import dataclasses
import pathlib

import pytest

from suniylash_ai.config import (
    ConfigError,
    Settings,
    is_public_base_url,
    load_settings,
    read_env_file,
)

# Built at runtime so secret scanners do not flag it.
FAKE_SECRET = "fake" + "-webhook_" + "Secret0123" + "456789abcdef"  # 35 chars
FAKE_TOKEN = "123456:FAKE-telegram-token-xyz"


def test_defaults() -> None:
    s = load_settings({})
    assert s.telegram_webhook_secret is None
    assert s.telegram_mode == "polling"
    assert s.public_base_url is None
    assert s == Settings()


def test_values_read() -> None:
    s = load_settings(
        {
            "TELEGRAM_WEBHOOK_SECRET": FAKE_SECRET,
            "TELEGRAM_MODE": "webhook",
            "PUBLIC_BASE_URL": "https://bot.example.com",
        }
    )
    assert s.telegram_webhook_secret == FAKE_SECRET
    assert s.telegram_mode == "webhook"
    assert s.public_base_url == "https://bot.example.com"


def test_webhook_secret_masked_in_repr_and_str() -> None:
    s = load_settings({"TELEGRAM_WEBHOOK_SECRET": FAKE_SECRET, "TELEGRAM_BOT_TOKEN": FAKE_TOKEN})
    for text in (repr(s), str(s), f"{s}", f"{s!r}"):
        assert FAKE_SECRET not in text
        assert FAKE_TOKEN not in text
        assert "telegram_webhook_secret='***'" in text
        # Non-secret Telegram settings stay visible for debugging.
        assert "telegram_mode='polling'" in text


def test_unset_webhook_secret_repr_as_none() -> None:
    assert "telegram_webhook_secret=None" in repr(load_settings({}))


@pytest.mark.parametrize("secret", ["a" * 32, "A" * 256, "abc_DEF-123" * 3, "-_-" * 11])
def test_webhook_secret_allowed_formats(secret: str) -> None:
    assert load_settings({"TELEGRAM_WEBHOOK_SECRET": secret}).telegram_webhook_secret == secret


@pytest.mark.parametrize(
    "secret",
    [
        "A" * 257,
        "Qz7_short",  # too short; distinctive so the no-leak check is meaningful
        "a" * 31,  # shorter than MIN_WEBHOOK_SECRET_LENGTH
        "abc_DEF-123",
        "-_-",
        "has space",
        "dot.not.allowed",
        "plus+sign",
        "slash/no",
        "equals=no",
        "kirillиca",
        "tab\tinside",
    ],
)
def test_webhook_secret_bad_format_raises_without_leaking(secret: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"TELEGRAM_WEBHOOK_SECRET": secret})
    message = str(exc.value)
    assert "TELEGRAM_WEBHOOK_SECRET" in message
    assert secret not in message


@pytest.mark.parametrize("blank", ["", "  ", "\n"])
def test_blank_webhook_secret_is_none(blank: str) -> None:
    assert load_settings({"TELEGRAM_WEBHOOK_SECRET": blank}).telegram_webhook_secret is None


def test_webhook_secret_whitespace_stripped() -> None:
    s = load_settings({"TELEGRAM_WEBHOOK_SECRET": f"  {FAKE_SECRET}\n"})
    assert s.telegram_webhook_secret == FAKE_SECRET


@pytest.mark.parametrize(
    ("value", "expected"),
    [("polling", "polling"), ("webhook", "webhook"), (" WEBHOOK ", "webhook"), ("", "polling")],
)
def test_telegram_mode(value: str, expected: str) -> None:
    assert load_settings({"TELEGRAM_MODE": value}).telegram_mode == expected


@pytest.mark.parametrize("value", ["push", "poll", "webhooks", "1"])
def test_telegram_mode_invalid_raises(value: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"TELEGRAM_MODE": value})
    assert "TELEGRAM_MODE" in str(exc.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://bot.example.com",
        "https://bot.example.com/",
        "https://bot.example.com:8443",
        "https://bot.example.com:443",
        "https://bot.example.com:80",
        "https://bot.example.com:88/",
        "https://[2001:db8::1]:8443",
        "https://example.com/suniylash",
        "HTTPS://bot.example.com",
    ],
)
def test_public_base_url_accepted(url: str) -> None:
    assert load_settings({"PUBLIC_BASE_URL": url}).public_base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "http://bot.example.com",
        "bot.example.com",
        "https://",
        "https:///path-only",
        "ftp://bot.example.com",
        "https://bot.example.com/?x=1",
        "https://bot.example.com/#top",
        "https://bot.example.com/?",
        "https://bot.example.com/#",
        "https://bot.example.com?",
        "https://user@bot.example.com",
        "https://:pw@bot.example.com",
        "https://bot.example.com:99999",
        "https://bot.example.com:port",
        "https://bot.example.com:22",
        "https://bot.example.com:8080",
        "https://bot.example.com:0443",
        "https://bot.example.com:",
        "https://bot.example.com/a b",
        "https://bot.example.com/a\tb",
        "https://bot.example.com/\x00",
        "https://bot.example.com/\x7f",
        "https://bot.example.com/\u200b",
        "https://bot.example.com/\u00a0x",
    ],
)
def test_public_base_url_rejected(url: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"PUBLIC_BASE_URL": url})
    assert "PUBLIC_BASE_URL" in str(exc.value)


def test_blank_public_base_url_is_none() -> None:
    assert load_settings({"PUBLIC_BASE_URL": "  "}).public_base_url is None


def test_require_new_settings() -> None:
    s = load_settings(
        {"TELEGRAM_WEBHOOK_SECRET": FAKE_SECRET, "PUBLIC_BASE_URL": "https://bot.example.com"}
    )
    assert s.require("TELEGRAM_WEBHOOK_SECRET") == FAKE_SECRET
    assert s.require("telegram_webhook_secret") == FAKE_SECRET
    assert s.require("PUBLIC_BASE_URL") == "https://bot.example.com"
    assert s.require("TELEGRAM_MODE") == "polling"


@pytest.mark.parametrize("name", ["TELEGRAM_WEBHOOK_SECRET", "PUBLIC_BASE_URL"])
def test_require_missing_new_setting_raises(name: str) -> None:
    s = load_settings({"TELEGRAM_BOT_TOKEN": FAKE_TOKEN})
    with pytest.raises(ConfigError) as exc:
        s.require(name)
    assert name in str(exc.value)
    assert FAKE_TOKEN not in str(exc.value)


def test_new_settings_from_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    for name in ("TELEGRAM_WEBHOOK_SECRET", "TELEGRAM_MODE", "PUBLIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"TELEGRAM_WEBHOOK_SECRET={FAKE_SECRET}\n"
        "TELEGRAM_MODE=webhook\n"
        "PUBLIC_BASE_URL=https://bot.example.com\n",
        encoding="utf-8",
    )
    s = load_settings(env_file=env_file)
    assert s.telegram_webhook_secret == FAKE_SECRET
    assert s.telegram_mode == "webhook"
    assert s.public_base_url == "https://bot.example.com"


def test_new_settings_frozen() -> None:
    s = load_settings({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.telegram_mode = "webhook"  # type: ignore[misc]


def test_env_example_lists_the_telegram_settings_and_loads() -> None:
    example = pathlib.Path(__file__).resolve().parents[1] / ".env.example"
    values = read_env_file(example)
    for name in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_WEBHOOK_SECRET",
        "TELEGRAM_MODE",
        "PUBLIC_BASE_URL",
    ):
        assert name in values
    settings = load_settings(values)  # the example must not raise ConfigError
    assert settings.telegram_mode == "polling"
    assert settings.telegram_webhook_secret is None  # no usable sample secret
    assert settings.public_base_url is None


def test_public_base_url_rule_is_shared_with_the_webhook_url() -> None:
    from suniylash_ai.channels.telegram import webhook_url

    for bad in ("https://bot.example.com:22", "https://bot.example.com/?", "https://x.uz/a b"):
        assert not is_public_base_url(bad)
        with pytest.raises(ValueError):
            webhook_url(bad, "shop-a")
    assert is_public_base_url("https://bot.example.com:8443")
