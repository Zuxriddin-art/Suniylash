"""Tests for suniylash_ai.config. All secret values here are made-up placeholders."""

import dataclasses
import pathlib

import pytest

from suniylash_ai.config import (
    ENV_VARS,
    ConfigError,
    Settings,
    load_settings,
    read_env_file,
    redact_url,
)

FAKE_KEY = "sk-ant-test-FAKE-0123456789abcdef"
FAKE_TOKEN = "123456:FAKE-telegram-token-xyz"
FAKE_DB_URL = "postgresql://localhost/test"
# Built at runtime so secret scanners do not flag a URL with a literal password.
FAKE_DB_PASSWORD = "not" + "-a-real-" + "pw"

ALL_VARS = (
    "ANTHROPIC_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "DATABASE_URL",
    "SUNIYLASH_DEFAULT_MODEL",
    "SUNIYLASH_ROUTER_MODEL",
    "SUNIYLASH_EFFORT",
    "DEMO_MODE",
    "LOG_LEVEL",
    "TELEGRAM_WEBHOOK_SECRET",
    "TELEGRAM_MODE",
    "PUBLIC_BASE_URL",
)


def full_env() -> dict[str, str]:
    return {
        "ANTHROPIC_API_KEY": FAKE_KEY,
        "TELEGRAM_BOT_TOKEN": FAKE_TOKEN,
        "DATABASE_URL": FAKE_DB_URL,
        "SUNIYLASH_DEFAULT_MODEL": "model-a",
        "SUNIYLASH_ROUTER_MODEL": "model-b",
        "SUNIYLASH_EFFORT": "HIGH",
        "DEMO_MODE": "true",
        "LOG_LEVEL": "debug",
    }


def test_defaults_with_empty_env() -> None:
    s = load_settings({})
    assert s.anthropic_api_key is None
    assert s.telegram_bot_token is None
    assert s.database_url == "sqlite:///./suniylash.db"
    assert s.default_model == "claude-sonnet-5-5"
    assert s.router_model == "claude-haiku-5-5"
    assert s.effort == "low"
    assert s.demo_mode is False
    assert s.log_level == "INFO"
    assert s == Settings()


def test_all_values_read() -> None:
    s = load_settings(full_env())
    assert s.anthropic_api_key == FAKE_KEY
    assert s.telegram_bot_token == FAKE_TOKEN
    assert s.database_url == FAKE_DB_URL
    assert s.default_model == "model-a"
    assert s.router_model == "model-b"
    assert s.effort == "high"
    assert s.demo_mode is True
    assert s.log_level == "DEBUG"


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_secrets_are_none(blank: str) -> None:
    s = load_settings({"ANTHROPIC_API_KEY": blank, "TELEGRAM_BOT_TOKEN": blank})
    assert s.anthropic_api_key is None
    assert s.telegram_bot_token is None


def test_blank_non_secret_strings_use_defaults() -> None:
    s = load_settings(
        {
            "DATABASE_URL": " ",
            "SUNIYLASH_DEFAULT_MODEL": "",
            "SUNIYLASH_ROUTER_MODEL": "  ",
            "SUNIYLASH_EFFORT": " ",
            "LOG_LEVEL": "",
        }
    )
    assert s == Settings()


def test_whitespace_stripped() -> None:
    env = {name: f"  {value}\n" for name, value in full_env().items()}
    s = load_settings(env)
    assert s == load_settings(full_env())
    assert s.anthropic_api_key == FAKE_KEY
    assert s.telegram_bot_token == FAKE_TOKEN


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "True", "yes", "YES", "on", "On", " 1 "])
def test_demo_mode_true_variants(value: str) -> None:
    assert load_settings({"DEMO_MODE": value}).demo_mode is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "No", "off", "OFF", "", "  "])
def test_demo_mode_false_variants(value: str) -> None:
    assert load_settings({"DEMO_MODE": value}).demo_mode is False


@pytest.mark.parametrize("value", ["2", "maybe", "y", "n", "truee", "enable"])
def test_demo_mode_invalid_raises(value: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"DEMO_MODE": value})
    assert "DEMO_MODE" in str(exc.value)
    assert isinstance(exc.value, ValueError)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("debug", "DEBUG"),
        ("Info", "INFO"),
        ("warning", "WARNING"),
        ("ERROR", "ERROR"),
        (" critical ", "CRITICAL"),
    ],
)
def test_log_level_case_insensitive(value: str, expected: str) -> None:
    assert load_settings({"LOG_LEVEL": value}).log_level == expected


@pytest.mark.parametrize("value", ["verbose", "WARN", "trace", "10"])
def test_log_level_invalid_raises(value: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"LOG_LEVEL": value})
    assert "LOG_LEVEL" in str(exc.value)


def test_secrets_not_in_repr_or_str() -> None:
    s = load_settings(full_env())
    for text in (repr(s), str(s), f"{s}", f"{s!r}"):
        assert FAKE_KEY not in text
        assert FAKE_TOKEN not in text
        assert "anthropic_api_key='***'" in text
        assert "telegram_bot_token='***'" in text
        # Non-secret fields stay visible for debugging.
        assert "model-a" in text


def test_unset_secrets_repr_as_none() -> None:
    text = repr(load_settings({}))
    assert "anthropic_api_key=None" in text
    assert "telegram_bot_token=None" in text
    assert "***" not in text


def test_require_returns_value() -> None:
    s = load_settings(full_env())
    assert s.require("anthropic_api_key") == FAKE_KEY
    assert s.require("ANTHROPIC_API_KEY") == FAKE_KEY
    assert s.require("telegram_bot_token") == FAKE_TOKEN
    assert s.require("TELEGRAM_BOT_TOKEN") == FAKE_TOKEN
    assert s.require("database_url") == FAKE_DB_URL


@pytest.mark.parametrize(
    ("name", "env_var"),
    [
        ("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
        ("telegram_bot_token", "TELEGRAM_BOT_TOKEN"),
        ("TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"),
    ],
)
def test_require_missing_raises_with_env_var_name(name: str, env_var: str) -> None:
    # The other secret is set, to check it does not leak into the message.
    s = load_settings({"ANTHROPIC_API_KEY": FAKE_KEY, "TELEGRAM_BOT_TOKEN": FAKE_TOKEN})
    field_name = {
        "ANTHROPIC_API_KEY": "anthropic_api_key",
        "TELEGRAM_BOT_TOKEN": "telegram_bot_token",
    }
    s = dataclasses.replace(s, **{field_name.get(name, name): None})
    with pytest.raises(ConfigError) as exc:
        s.require(name)
    message = str(exc.value)
    assert env_var in message
    assert ".env.example" in message
    assert FAKE_KEY not in message
    assert FAKE_TOKEN not in message


def test_require_unknown_name_raises() -> None:
    with pytest.raises(ConfigError):
        load_settings(full_env()).require("NOT_A_SETTING")


def test_require_non_text_setting_raises() -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"DEMO_MODE": "1"}).require("demo_mode")
    assert "DEMO_MODE" in str(exc.value)


def test_load_settings_defaults_to_os_environ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env file here
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    assert load_settings() == Settings()

    for name, value in full_env().items():
        monkeypatch.setenv(name, value)
    assert load_settings() == load_settings(full_env())


def test_invalid_env_error_does_not_leak_secret() -> None:
    env = full_env() | {"DEMO_MODE": "garbage"}
    with pytest.raises(ConfigError) as exc:
        load_settings(env)
    assert FAKE_KEY not in str(exc.value)
    assert FAKE_TOKEN not in str(exc.value)


def test_settings_is_frozen() -> None:
    s = load_settings({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.anthropic_api_key = FAKE_KEY  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.demo_mode = True  # type: ignore[misc]


def _db_url_with_password() -> str:
    return f"postgresql://app:{FAKE_DB_PASSWORD}@db.example:5432/shop"


def test_database_password_not_in_repr() -> None:
    s = load_settings({"DATABASE_URL": _db_url_with_password()})
    assert s.database_url == _db_url_with_password()
    for text in (repr(s), str(s)):
        assert FAKE_DB_PASSWORD not in text
        assert "postgresql://app:***@db.example:5432/shop" in text


@pytest.mark.parametrize(
    "url", ["sqlite:///./suniylash.db", "postgresql://localhost/test", "postgresql://app@db/x"]
)
def test_redact_url_keeps_urls_without_password(url: str) -> None:
    assert redact_url(url) == url


def test_blank_demo_mode_uses_default() -> None:
    assert load_settings({"DEMO_MODE": "  "}).demo_mode is False


def test_env_file_is_read(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "\n"
        f"ANTHROPIC_API_KEY={FAKE_KEY}\n"
        f'export TELEGRAM_BOT_TOKEN="{FAKE_TOKEN}"\n'
        "DEMO_MODE='1'\n"
        "LOG_LEVEL = warning\n",
        encoding="utf-8",
    )
    s = load_settings(env_file=env_file)
    assert s.anthropic_api_key == FAKE_KEY
    assert s.telegram_bot_token == FAKE_TOKEN
    assert s.demo_mode is True
    assert s.log_level == "WARNING"

    monkeypatch.chdir(tmp_path)  # default env_file is ./.env
    assert load_settings() == s


def test_environment_wins_over_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=DEBUG\nDEMO_MODE=1\n", encoding="utf-8")
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    monkeypatch.delenv("DEMO_MODE", raising=False)
    s = load_settings(env_file=env_file)
    assert s.log_level == "ERROR"
    assert s.demo_mode is True


def test_env_file_ignored_when_env_given(tmp_path: pathlib.Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=DEBUG\n", encoding="utf-8")
    assert load_settings({}, env_file=env_file).log_level == "INFO"


def test_missing_env_file_is_empty(tmp_path: pathlib.Path) -> None:
    assert read_env_file(tmp_path / "nope.env") == {}


def test_bad_env_file_line_does_not_leak(tmp_path: pathlib.Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"LOG_LEVEL=INFO\n{FAKE_KEY}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        read_env_file(env_file)
    assert "line 2" in str(exc.value)
    assert FAKE_KEY not in str(exc.value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("low", "low"),
        ("Medium", "medium"),
        ("HIGH", "high"),
        (" xhigh ", "xhigh"),
        ("Max", "max"),
    ],
)
def test_effort_case_insensitive(value: str, expected: str) -> None:
    assert load_settings({"SUNIYLASH_EFFORT": value}).effort == expected


@pytest.mark.parametrize("value", ["minimal", "none", "hi", "x-high", "3", "low medium"])
def test_effort_invalid_raises_naming_variable(value: str) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings({"SUNIYLASH_EFFORT": value})
    assert "SUNIYLASH_EFFORT" in str(exc.value)


def test_env_example_lists_every_setting() -> None:
    example = pathlib.Path(__file__).resolve().parents[1] / ".env.example"
    keys = set(read_env_file(example))
    assert keys == set(ENV_VARS.values())
