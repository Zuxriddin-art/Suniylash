"""Settings loaded from environment variables and an optional ``.env`` file (stdlib only).

Secrets (API keys, tokens, database passwords) never appear in ``repr()``/``str()`` or
in error messages.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DEFAULT_DATABASE_URL = "sqlite:///./suniylash.db"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_ROUTER_MODEL = "claude-haiku-5-5"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_ENV_FILE = ".env"
LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
# Claude effort levels, lowest first. "low" suits chat (fast, little thinking).
EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "low"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

# Field name -> environment variable name.
ENV_VARS: dict[str, str] = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "telegram_bot_token": "TELEGRAM_BOT_TOKEN",
    "database_url": "DATABASE_URL",
    "default_model": "SUNIYLASH_DEFAULT_MODEL",
    "router_model": "SUNIYLASH_ROUTER_MODEL",
    "effort": "SUNIYLASH_EFFORT",
    "demo_mode": "DEMO_MODE",
    "log_level": "LOG_LEVEL",
}
SECRET_FIELDS = frozenset({"anthropic_api_key", "telegram_bot_token"})


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid. Never contains secret values."""


@dataclass(frozen=True, repr=False)
class Settings:
    """Immutable application settings. Build with :func:`load_settings`."""

    anthropic_api_key: str | None = None
    telegram_bot_token: str | None = None
    database_url: str = DEFAULT_DATABASE_URL
    default_model: str = DEFAULT_MODEL
    router_model: str = DEFAULT_ROUTER_MODEL
    effort: str = DEFAULT_EFFORT
    demo_mode: bool = False
    log_level: str = DEFAULT_LOG_LEVEL

    def __repr__(self) -> str:
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in SECRET_FIELDS and value is not None:
                parts.append(f"{f.name}='***'")
            elif f.name == "database_url":
                parts.append(f"{f.name}={redact_url(value)!r}")
            else:
                parts.append(f"{f.name}={value!r}")
        return f"Settings({', '.join(parts)})"

    __str__ = __repr__

    def require(self, name: str) -> str:
        """Return a string setting by field or env var name, or raise ConfigError if unset.

        Settings with defaults (database URL, models) are always set, so this only
        raises for them if the name is unknown.
        """
        field_name = _resolve_field(name)
        env_var = ENV_VARS[field_name]
        value = getattr(self, field_name)
        if not isinstance(value, str) and value is not None:
            raise ConfigError(f"{env_var} is not a text setting and cannot be required")
        if not value:
            raise ConfigError(
                f"{env_var} is not set; add it to business-ai/.env (see .env.example)"
            )
        return value


def redact_url(url: str) -> str:
    """Return ``url`` with any password replaced by ``***`` (host and path stay visible)."""
    try:
        parts = urlsplit(url)
        if parts.password is None:
            return url
        userinfo, _, hostinfo = parts.netloc.rpartition("@")
        user = userinfo.split(":", 1)[0]
        return urlunsplit(parts._replace(netloc=f"{user}:***@{hostinfo}"))
    except ValueError:
        return "***"


def _resolve_field(name: str) -> str:
    """Map a field name or env var name to a field name."""
    if name in ENV_VARS:
        return name
    for field_name, env_var in ENV_VARS.items():
        if env_var == name:
            return field_name
    raise ConfigError(f"unknown setting: {name!r}")


def _get(env: Mapping[str, str], field_name: str) -> str | None:
    """Return the stripped env value, or None if missing or blank."""
    raw = env.get(ENV_VARS[field_name])
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def _parse_bool(env: Mapping[str, str], field_name: str, default: bool) -> bool:
    raw = env.get(ENV_VARS[field_name])
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ConfigError(f"{ENV_VARS[field_name]} must be one of 1/true/yes/on or 0/false/no/off")


def _parse_log_level(env: Mapping[str, str]) -> str:
    value = _get(env, "log_level")
    if value is None:
        return DEFAULT_LOG_LEVEL
    level = value.upper()
    if level not in LOG_LEVELS:
        raise ConfigError(f"LOG_LEVEL must be one of {', '.join(sorted(LOG_LEVELS))}")
    return level


def _parse_effort(env: Mapping[str, str]) -> str:
    value = _get(env, "effort")
    if value is None:
        return DEFAULT_EFFORT
    effort = value.lower()
    if effort not in EFFORT_LEVELS:
        raise ConfigError(f"SUNIYLASH_EFFORT must be one of {', '.join(EFFORT_LEVELS)}")
    return effort


def read_env_file(path: str | Path) -> dict[str, str]:
    """Parse a simple ``.env`` file: ``KEY=value`` lines, ``#`` comments, optional
    ``export`` prefix and matching surrounding quotes. A missing file gives ``{}``.

    Errors name the line number only, never the line's content (it may hold a secret).
    """
    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key.isidentifier():
            raise ConfigError(f"{path.name} line {number} is not KEY=value")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_settings(
    env: Mapping[str, str] | None = None, *, env_file: str | Path | None = DEFAULT_ENV_FILE
) -> Settings:
    """Build Settings from ``env``.

    With no ``env``, read ``env_file`` (default ``.env`` in the current directory, if it
    exists) and then ``os.environ``; real environment variables win over the file.
    ``env_file`` is ignored when ``env`` is given. Pass ``env_file=None`` to skip it.
    """
    if env is None:
        merged = read_env_file(env_file) if env_file is not None else {}
        merged.update(os.environ)
        env = merged
    return Settings(
        anthropic_api_key=_get(env, "anthropic_api_key"),
        telegram_bot_token=_get(env, "telegram_bot_token"),
        database_url=_get(env, "database_url") or DEFAULT_DATABASE_URL,
        default_model=_get(env, "default_model") or DEFAULT_MODEL,
        router_model=_get(env, "router_model") or DEFAULT_ROUTER_MODEL,
        effort=_parse_effort(env),
        demo_mode=_parse_bool(env, "demo_mode", default=False),
        log_level=_parse_log_level(env),
    )
