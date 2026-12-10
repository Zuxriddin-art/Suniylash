"""The one module that talks to the Claude API. Nothing else imports ``anthropic``.

The agent depends only on :class:`LLMClient`, :class:`LLMRequest` and
:class:`LLMResponse`, so every test runs on :class:`FakeLLMClient` with no key and no
network.

Request shape (Messages API, our own tool loop; see the ``claude-api`` skill):

- ``model``, ``max_tokens`` and ``output_config={"effort": ...}`` are always sent.
- No ``thinking``: adaptive thinking is the default on Claude Sonnet 5.5 and
  ``{"type": "disabled"}`` is a 400 there. Effort is the only depth control.
- No ``tool_choice``: ``auto`` is the default and ``any``/``tool`` are a 400.
- No ``temperature``, ``top_p`` or ``top_k``: API version 2026-10-21 (anthropic 2.x)
  rejects them on every model.
- Refusal fallback (off by default, see :class:`AnthropicLLMClient`): the beta endpoint
  with ``betas=["server-side-fallback-2026-07-01"]`` and ``fallbacks="default"``, so a
  policy decline is re-run server-side on a fallback model in the same call.

Prompt caching (shared/prompt-caching.md). Render order is tools -> system -> messages
and caching is a prefix match, so:

- One explicit breakpoint goes on the LAST system block. It caches tools + system
  together, the part shared by every conversation of a tenant, and it stays a valid
  read point whatever happens later in ``messages``.
- Top-level automatic caching (``cache_control`` on the request) adds a second
  breakpoint that the API moves to the last cacheable block of the conversation. Each
  tool-loop step and each new customer turn then reads the history the previous
  request wrote. This is the doc's "robust combination for agent loops".
- That uses 2 of the 4 allowed breakpoints; callers may add at most 2 more (checked).
- Both use the default 5-minute TTL. Tool-loop steps are seconds apart, and the
  1-hour TTL (2x write price) only pays off for 5-60 minute gaps; measure before
  switching. A 1-hour marker must then come before the 5-minute one.
- Per-turn facts (date, reply language) belong in a ``{"role": "system"}`` message
  inside ``messages``, never in ``system``, so the cached prefix stays byte-identical.
"""

from __future__ import annotations

import copy
import itertools
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic

from suniylash_ai.config import EFFORT_LEVELS

DEFAULT_MAX_TOKENS = 16000
DEFAULT_EFFORT = "low"
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_CACHE_BREAKPOINTS = 4
_EPHEMERAL = {"type": "ephemeral"}
# Breakpoints this module adds itself: the last system block plus automatic caching.
_OWN_BREAKPOINTS = 2
# At DEBUG the SDK logs request options, which hold customer messages; keep these quiet.
_QUIET_LOGGERS = ("anthropic", "httpx2", "httpcore2")

Block = dict[str, Any]


@dataclass(frozen=True)
class LLMRequest:
    """One Messages API call.

    ``system`` is the frozen system prompt (text blocks, no ``cache_control``: the
    client adds it). ``tools`` are tool definitions, already sorted and serialized
    deterministically. ``messages`` is the conversation, appended to and never edited:
    earlier turns, thinking blocks included, must be sent back unchanged.

    Keep ``model``, ``system``, ``tools`` and ``effort`` the same for a whole
    conversation: changing any of them invalidates the prompt cache.
    """

    model: str
    system: tuple[Block, ...]
    tools: tuple[Block, ...]
    messages: list[Block]
    max_tokens: int = DEFAULT_MAX_TOKENS
    effort: str = DEFAULT_EFFORT

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        object.__setattr__(self, "system", tuple(self.system))
        object.__setattr__(self, "tools", tuple(self.tools))
        if not self.system:
            raise ValueError("system must have at least one block")
        for name, blocks in (("system", self.system), ("tools", self.tools)):
            if not all(isinstance(block, dict) for block in blocks):
                raise TypeError(f"{name} must hold dicts")
        if not isinstance(self.messages, list) or not self.messages:
            raise ValueError("messages must be a non-empty list")
        if not all(isinstance(message, dict) for message in self.messages):
            raise TypeError("messages must hold dicts")
        if (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
            or self.max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer")
        if self.effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {', '.join(EFFORT_LEVELS)}")


@dataclass(frozen=True)
class Usage:
    """Token counts of the attempt that produced the response (``usage`` in the API).

    Total prompt size is ``input_tokens + cache_read_input_tokens +
    cache_creation_input_tokens``; ``input_tokens`` is only the uncached remainder.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """A model response with its content blocks as plain JSON dicts.

    ``content`` is exactly what the API returned, so the agent appends it UNCHANGED as
    the assistant turn: thinking blocks keep their signatures and ``fallback`` blocks
    their position. Read blocks by ``type``, never by position: a response can start
    with a (possibly empty) thinking block. Non-streaming responses leave out the
    partial output of a model that declined mid-answer, so there is nothing to strip.

    Branch on ``stop_reason`` before reading ``content``: ``end_turn``, ``tool_use``,
    ``max_tokens``, ``refusal`` (``content`` may be empty or partial; do not use it)
    and, rarely, ``pause_turn`` or ``model_context_window_exceeded``.
    ``refusal_category`` is set only for ``refusal`` and can be None even then.
    ``model`` is the model that produced the message (a fallback model, if one ran).
    """

    content: list[Block]
    stop_reason: str
    refusal_category: str | None
    usage: Usage
    model: str
    request_id: str | None

    def text(self) -> str:
        """The text blocks, joined as paragraphs (separate blocks are separate remarks;
        citations, which split one sentence over blocks, are not used)."""
        parts = [block.get("text", "") for block in self.content if block.get("type") == "text"]
        return "\n\n".join(part for part in parts if part.strip())

    def tool_uses(self) -> list[Block]:
        """Copies of the ``tool_use`` blocks (``id``, ``name``, ``input``), in order."""
        return [copy.deepcopy(block) for block in self.content if block.get("type") == "tool_use"]


# --- errors -----------------------------------------------------------------------------


class LLMError(Exception):
    """A failed Claude API call. Messages never hold the API key or request content.

    ``status_code``, ``error_type`` (the API's ``error.type``) and ``request_id`` (give
    it to Anthropic support) are kept for logs; the SDK exception is not chained,
    because its text can echo parts of the request.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.request_id = request_id


class LLMUnavailableError(LLMError):
    """Temporary: rate limited, overloaded, 5xx, connection failure or timeout.
    The SDK has already retried; trying again later can work."""


class LLMConfigError(LLMError):
    """Credentials or account problem (401, 403, no credentials, spend limit reached).
    Retrying does not help; an operator must fix the setup."""


class LLMRequestError(LLMError):
    """The API rejected the request (another 4xx): a bug in how it was built."""


def _status_error(cls: type[LLMError], what: str, exc: anthropic.APIStatusError) -> LLMError:
    error_type = exc.type if isinstance(exc.type, str) else None
    return cls(
        f"Claude API {what} (HTTP {exc.status_code}, {error_type or 'unknown error type'})",
        status_code=exc.status_code,
        error_type=error_type,
        request_id=exc.request_id,
    )


# --- client interface -------------------------------------------------------------------


class LLMClient(Protocol):
    """What the agent needs from a language model."""

    async def create(self, request: LLMRequest) -> LLMResponse:
        """Run one request. Raises an :class:`LLMError` subclass on failure."""
        ...


def _count_cache_markers(blocks: Iterable[Any]) -> int:
    return sum(1 for block in blocks if isinstance(block, dict) and "cache_control" in block)


def build_params(request: LLMRequest) -> dict[str, Any]:
    """The Messages API parameters for ``request`` (without the fallback options).

    Copies what it changes, so ``request`` is never modified.
    """
    system = [dict(block) for block in request.system]
    # A caller's own marker on the last block (for example a 1-hour TTL) is kept.
    system[-1].setdefault("cache_control", dict(_EPHEMERAL))
    caller_markers = _count_cache_markers(request.system[:-1]) + _count_cache_markers(request.tools)
    for message in request.messages:
        content = message.get("content")
        if isinstance(content, list):
            caller_markers += _count_cache_markers(content)
    if caller_markers + _OWN_BREAKPOINTS > MAX_CACHE_BREAKPOINTS:
        raise ValueError(
            f"at most {MAX_CACHE_BREAKPOINTS - _OWN_BREAKPOINTS} cache_control markers "
            f"may be added to a request; found {caller_markers}"
        )
    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "system": system,
        "messages": list(request.messages),
        "output_config": {"effort": request.effort},
        "cache_control": dict(_EPHEMERAL),
    }
    if request.tools:
        params["tools"] = list(request.tools)
    return params


def _to_response(message: Any) -> LLMResponse:
    """Convert an SDK ``Message``/``BetaMessage`` to an :class:`LLMResponse`."""
    # to_dict() keeps the API's field names (``from``, not ``from_``) and only the
    # fields the API sent, so each dict equals the response JSON for that block.
    content = [block.to_dict(mode="json") for block in message.content]
    category = None
    stop_details = getattr(message, "stop_details", None)
    if message.stop_reason == "refusal" and stop_details is not None:
        category = stop_details.category
    usage = message.usage
    return LLMResponse(
        content=content,
        stop_reason=message.stop_reason or "",
        refusal_category=category,
        usage=Usage(
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
        ),
        model=message.model,
        request_id=message._request_id,
    )


class AnthropicLLMClient:
    """:class:`LLMClient` on the official ``anthropic`` SDK (async, non-streaming).

    ``api_key`` None lets the SDK find credentials itself (``ANTHROPIC_API_KEY``,
    ``ANTHROPIC_AUTH_TOKEN`` or an ``ant auth login`` profile); with none at all the
    constructor raises :class:`LLMConfigError`. ``http_client`` is an
    ``httpx2.AsyncClient``, normally ``anthropic.DefaultAsyncHttpxClient(...)`` (a
    proxy, or a mock transport in tests). The SDK retries 408/409/429/5xx and
    connection errors itself, ``max_retries`` times.

    ``refusal_fallback`` is off by default. Server-side fallback re-runs a declined
    request on Claude Sonnet 5, which does not support the mid-conversation system
    messages the agent sends, and that cannot be checked without a live call. A refusal
    already ends in a fallback text and a hand-off to a person, which suits a support
    bot. Creating a client sets the SDK's loggers to WARNING: at DEBUG they log request
    bodies, which hold customer messages.
    """

    def __init__(
        self,
        api_key: str | None,
        *,
        timeout: float = 60.0,
        max_retries: int = 1,
        refusal_fallback: bool = False,
        http_client: Any = None,
    ) -> None:
        if api_key is not None and not api_key.strip():
            raise LLMConfigError("the Claude API key is blank")
        for name in _QUIET_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
        options: dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
        if api_key is not None:
            options["api_key"] = api_key
        if http_client is not None:
            options["http_client"] = http_client
        try:
            client = anthropic.AsyncAnthropic(**options)
        except anthropic.CredentialsError:
            # A profile was selected (ANTHROPIC_PROFILE / ANTHROPIC_CONFIG_DIR) but is broken.
            raise LLMConfigError(
                "the Claude credentials profile could not be loaded; run `ant auth login`"
            ) from None
        if client.api_key is None and client.auth_token is None and client.credentials is None:
            raise LLMConfigError(
                "no Claude API credentials: set ANTHROPIC_API_KEY or run `ant auth login`"
            )
        self._client = client
        self._refusal_fallback = refusal_fallback

    async def create(self, request: LLMRequest) -> LLMResponse:
        params = build_params(request)
        try:
            if self._refusal_fallback:
                message = await self._client.beta.messages.create(
                    **params, betas=[REFUSAL_FALLBACK_BETA], fallbacks="default"
                )
            else:
                message = await self._client.messages.create(**params)
        # Most specific first: each subclass is caught before its parent class.
        except anthropic.APITimeoutError:
            raise LLMUnavailableError("Claude API request timed out") from None
        except anthropic.APIConnectionError:
            raise LLMUnavailableError("could not connect to the Claude API") from None
        except anthropic.EnforcedSpendLimitReachedError as exc:
            # A 429 that is the account's monthly spend cap, not a rate limit.
            raise _status_error(LLMConfigError, "spend limit reached", exc) from None
        except anthropic.RateLimitError as exc:
            raise _status_error(LLMUnavailableError, "rate limited", exc) from None
        except anthropic.InternalServerError as exc:  # every 5xx, including 503, 504 and 529
            raise _status_error(LLMUnavailableError, "unavailable", exc) from None
        except (anthropic.RequestTimeoutError, anthropic.ConflictError) as exc:  # 408, 409
            raise _status_error(LLMUnavailableError, "busy", exc) from None
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise _status_error(LLMConfigError, "rejected the credentials", exc) from None
        except anthropic.PaymentRequiredError as exc:  # 402
            raise _status_error(LLMConfigError, "billing problem", exc) from None
        except anthropic.APIStatusError as exc:
            raise _status_error(LLMRequestError, "rejected the request", exc) from None
        except anthropic.CredentialsError:
            # A profile token could not be loaded or refreshed for this request.
            raise LLMConfigError(
                "the Claude credentials could not be used; run `ant auth login`"
            ) from None
        except anthropic.AnthropicError as exc:
            raise LLMError(f"Claude API call failed ({type(exc).__name__})") from None
        return _to_response(message)

    async def aclose(self) -> None:
        """Close the underlying HTTP connections."""
        await self._client.close()


# --- fake for tests ---------------------------------------------------------------------

ScriptItem = LLMResponse | BaseException | type[BaseException] | Callable[[LLMRequest], Any]


class FakeLLMClient:
    """Deterministic :class:`LLMClient` for tests: plays a script, one item per call.

    An item is an :class:`LLMResponse` (returned as a copy), an exception (raised) or a
    callable ``request -> LLMResponse``. Each request is recorded as a deep copy in
    ``.requests``, so later changes by the caller do not show up. A call after the
    script is used up raises ``AssertionError``.
    """

    def __init__(self, script: Iterable[ScriptItem] = ()) -> None:
        self._script: list[ScriptItem] = list(script)
        self.requests: list[LLMRequest] = []

    @property
    def remaining(self) -> int:
        """How many script items have not been used yet."""
        return len(self._script)

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(copy.deepcopy(request))
        if not self._script:
            raise AssertionError(
                f"FakeLLMClient script ran out: call {len(self.requests)} has no response"
            )
        item = self._script.pop(0)
        if isinstance(item, BaseException) or (
            isinstance(item, type) and issubclass(item, BaseException)
        ):
            raise item
        if isinstance(item, LLMResponse):
            return copy.deepcopy(item)
        if callable(item):
            result = item(copy.deepcopy(request))
            if not isinstance(result, LLMResponse):
                raise TypeError("a FakeLLMClient callable must return an LLMResponse")
            return result
        raise TypeError(f"unsupported FakeLLMClient script item: {type(item).__name__}")


_fake_ids = itertools.count(1)
FAKE_MODEL = "fake-model"


def _fake_response(
    content: list[Block], stop_reason: str, category: str | None = None
) -> LLMResponse:
    return LLMResponse(
        content=content,
        stop_reason=stop_reason,
        refusal_category=category,
        usage=Usage(),
        model=FAKE_MODEL,
        request_id=None,
    )


def fake_text(text: str) -> LLMResponse:
    """A final answer: one text block, ``stop_reason="end_turn"``."""
    return _fake_response([{"type": "text", "text": text}], "end_turn")


def fake_tool_use(
    name: str, input: dict[str, Any], tool_id: str | None = None, text: str | None = None
) -> LLMResponse:
    """A response that calls one tool (after an optional text block)."""
    content: list[Block] = []
    if text is not None:
        content.append({"type": "text", "text": text})
    content.append(
        {
            "type": "tool_use",
            "id": tool_id or f"toolu_fake_{next(_fake_ids):04d}",
            "name": name,
            "input": copy.deepcopy(input),
        }
    )
    return _fake_response(content, "tool_use")


def fake_refusal(category: str | None = None) -> LLMResponse:
    """A declined request: empty content, ``stop_reason="refusal"``."""
    return _fake_response([], "refusal", category)


__all__ = [
    "DEFAULT_EFFORT",
    "DEFAULT_MAX_TOKENS",
    "REFUSAL_FALLBACK_BETA",
    "AnthropicLLMClient",
    "FakeLLMClient",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMRequest",
    "LLMRequestError",
    "LLMResponse",
    "LLMUnavailableError",
    "Usage",
    "build_params",
    "fake_refusal",
    "fake_text",
    "fake_tool_use",
]
