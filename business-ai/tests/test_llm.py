"""Tests for suniylash_ai.core.llm. No network and no real key: the real SDK client runs
against an httpx2 mock transport. All keys, ids and customer texts are made up."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import pathlib
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from suniylash_ai.core.llm import (
    REFUSAL_FALLBACK_BETA,
    AnthropicLLMClient,
    FakeLLMClient,
    LLMConfigError,
    LLMError,
    LLMRequest,
    LLMRequestError,
    LLMResponse,
    LLMUnavailableError,
    Usage,
    build_params,
    fake_refusal,
    fake_text,
    fake_tool_use,
)

FAKE_KEY = "sk-ant-test-FAKE-llm-0123456789"
FAKE_ENV_KEY = "sk-ant-test-FAKE-env-9876543210"
CUSTOMER_TEXT = "Assalomu alaykum, olmaning narxi qancha? Dostavka bormi?"
SYSTEM = (
    {"type": "text", "text": "You are the assistant of Demo Shop."},
    {"type": "text", "text": "Knowledge: made-up sample data."},
)
TOOLS = (
    {
        "name": "a_tool",
        "description": "First tool.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "b_tool",
        "description": "Second tool.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
)
RESPONSE_JSON: dict[str, Any] = {
    "id": "msg_fake_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "ZmFrZS1zaWduYXR1cmU="},
        {"type": "text", "text": "Hozir narxini tekshiraman."},
        {
            "type": "tool_use",
            "id": "toolu_fake_01",
            "name": "search_catalog",
            "input": {"query": "olma", "limit": 3, "in_stock": True, "tags": ["meva"]},
        },
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "stop_details": None,
    "usage": {
        "input_tokens": 12,
        "output_tokens": 34,
        "cache_read_input_tokens": 1500,
        "cache_creation_input_tokens": 56,
    },
}
FORBIDDEN_KEYS = ("temperature", "top_p", "top_k", "thinking", "tool_choice")


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def make_request(**overrides: Any) -> LLMRequest:
    values: dict[str, Any] = {
        "model": "claude-sonnet-5-5",
        "system": SYSTEM,
        "tools": TOOLS,
        "messages": [{"role": "user", "content": CUSTOMER_TEXT}],
    }
    values.update(overrides)
    return LLMRequest(**values)


class Recorder:
    """An httpx2 mock transport handler that records requests and replies from a script."""

    def __init__(self, reply: Callable[[httpx2.Request], httpx2.Response] | None = None) -> None:
        self.requests: list[httpx2.Request] = []
        self._reply = reply or (lambda request: json_response(RESPONSE_JSON))

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._reply(request)

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)

    @property
    def headers(self) -> httpx2.Headers:
        return self.requests[-1].headers


def json_response(payload: dict[str, Any], status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=payload, headers={"request-id": "req_fake_123"})


def make_client(recorder: Recorder, **options: Any) -> AnthropicLLMClient:
    options.setdefault("max_retries", 0)  # no retry sleeps in tests
    http_client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(recorder))
    return AnthropicLLMClient(FAKE_KEY, http_client=http_client, **options)


def call(recorder: Recorder, request: LLMRequest | None = None, **options: Any) -> LLMResponse:
    async def go() -> LLMResponse:
        client = make_client(recorder, **options)
        try:
            return await client.create(request or make_request())
        finally:
            await client.aclose()

    return run(go())


# --- request shape ------------------------------------------------------------------------


def test_request_shape_with_refusal_fallback() -> None:
    recorder = Recorder()
    request = make_request()
    call(recorder, request, refusal_fallback=True)
    body, headers = recorder.body, recorder.headers

    assert recorder.requests[-1].url.path == "/v1/messages"
    # anthropic 2.x sends an API key as a bearer token.
    assert headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 16000
    assert body["output_config"] == {"effort": "low"}
    assert body["messages"] == [{"role": "user", "content": CUSTOMER_TEXT}]
    # Explicit breakpoint on the last system block only, plus automatic caching.
    assert body["system"][-1] == {**SYSTEM[-1], "cache_control": {"type": "ephemeral"}}
    assert body["system"][0] == SYSTEM[0]
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["tools"] == list(TOOLS)
    assert [tool["name"] for tool in body["tools"]] == ["a_tool", "b_tool"]
    assert all(tool["strict"] is True for tool in body["tools"])
    # Refusal fallback, when turned on, uses this exact beta and the default chain.
    assert REFUSAL_FALLBACK_BETA == "server-side-fallback-2026-07-01"
    assert headers["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert body["fallbacks"] == "default"
    for key in FORBIDDEN_KEYS:
        assert key not in body
    # The caller's request was not modified.
    assert request.system == SYSTEM
    assert "cache_control" not in request.system[-1]


def test_request_shape_without_refusal_fallback() -> None:
    recorder = Recorder()
    call(recorder)  # off by default
    body, headers = recorder.body, recorder.headers
    assert "fallbacks" not in body
    assert "betas" not in body
    assert "anthropic-beta" not in headers
    assert body["output_config"] == {"effort": "low"}
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert body["cache_control"] == {"type": "ephemeral"}
    for key in FORBIDDEN_KEYS:
        assert key not in body


def test_effort_and_max_tokens_are_sent() -> None:
    recorder = Recorder()
    call(recorder, make_request(effort="high", max_tokens=1234))
    assert recorder.body["output_config"] == {"effort": "high"}
    assert recorder.body["max_tokens"] == 1234


def test_no_tools_means_no_tools_parameter() -> None:
    recorder = Recorder()
    call(recorder, make_request(tools=()))
    assert "tools" not in recorder.body


def test_system_prefix_bytes_identical_across_requests() -> None:
    recorder = Recorder()
    call(recorder)
    first = recorder.requests[-1].content
    call(recorder)
    second = recorder.requests[-1].content
    assert first == second


# --- response conversion ------------------------------------------------------------------


def test_content_round_trips_exactly() -> None:
    response = call(Recorder())
    assert response.content == RESPONSE_JSON["content"]
    assert json.dumps(response.content, sort_keys=True) == json.dumps(
        RESPONSE_JSON["content"], sort_keys=True
    )
    assert response.content[0]["signature"] == "ZmFrZS1zaWduYXR1cmU="
    assert response.stop_reason == "tool_use"
    assert response.refusal_category is None
    assert response.model == "claude-sonnet-5-5"
    assert response.request_id == "req_fake_123"
    assert response.usage == Usage(
        input_tokens=12,
        output_tokens=34,
        cache_read_input_tokens=1500,
        cache_creation_input_tokens=56,
    )
    assert response.text() == "Hozir narxini tekshiraman."
    assert [block["name"] for block in response.tool_uses()] == ["search_catalog"]


def test_fallback_block_round_trips_with_api_field_names() -> None:
    payload = copy.deepcopy(RESPONSE_JSON)
    fallback = {
        "type": "fallback",
        "from": {"model": "claude-sonnet-5-5"},
        "to": {"model": "claude-sonnet-5"},
        "trigger": {"type": "refusal", "category": "cyber"},
    }
    payload["content"] = [fallback, {"type": "text", "text": "Mana javob."}]
    payload["stop_reason"] = "end_turn"
    payload["model"] = "claude-sonnet-5"
    for fallback_on in (True, False):
        response = call(
            Recorder(lambda request: json_response(payload)), refusal_fallback=fallback_on
        )
        assert response.content == payload["content"]
        assert response.model == "claude-sonnet-5"


def test_missing_cache_usage_counts_as_zero() -> None:
    payload = copy.deepcopy(RESPONSE_JSON)
    payload["usage"] = {"input_tokens": 5, "output_tokens": 6}
    response = call(Recorder(lambda request: json_response(payload)))
    assert response.usage == Usage(input_tokens=5, output_tokens=6)


@pytest.mark.parametrize(
    ("stop_details", "expected"),
    [
        ({"type": "refusal", "category": "cyber", "explanation": "Made-up reason."}, "cyber"),
        ({"type": "refusal", "category": None, "explanation": None}, None),
        (None, None),
    ],
)
def test_refusal_category(stop_details: dict[str, Any] | None, expected: str | None) -> None:
    payload = copy.deepcopy(RESPONSE_JSON)
    payload.update(content=[], stop_reason="refusal", stop_details=stop_details)
    response = call(Recorder(lambda request: json_response(payload)))
    assert response.stop_reason == "refusal"
    assert response.refusal_category == expected
    assert response.content == []
    assert response.text() == ""


# --- errors -------------------------------------------------------------------------------


def error_body(error_type: str, error_code: str | None = None) -> dict[str, Any]:
    # The API message deliberately echoes the key and the customer's words, so the test
    # proves our error text never passes the API's message on.
    error: dict[str, Any] = {"type": error_type, "message": f"echo {FAKE_KEY} {CUSTOMER_TEXT}"}
    if error_code is not None:
        error["details"] = {"error_code": error_code}
    return {"type": "error", "error": error}


@pytest.mark.parametrize(
    ("status", "error_type", "error_code", "expected"),
    [
        (429, "rate_limit_error", None, LLMUnavailableError),
        (529, "overloaded_error", None, LLMUnavailableError),
        (500, "api_error", None, LLMUnavailableError),
        (503, "api_error", None, LLMUnavailableError),
        (504, "timeout_error", None, LLMUnavailableError),
        (401, "authentication_error", None, LLMConfigError),
        (403, "permission_error", None, LLMConfigError),
        (429, "rate_limit_error", "enforced_spend_limit_reached", LLMConfigError),
        (400, "invalid_request_error", None, LLMRequestError),
        (404, "not_found_error", None, LLMRequestError),
        (413, "request_too_large", None, LLMRequestError),
        (402, "billing_error", None, LLMConfigError),
        (408, "timeout_error", None, LLMUnavailableError),
        (409, "conflict_error", None, LLMUnavailableError),
        (422, "invalid_request_error", None, LLMRequestError),
    ],
)
def test_status_errors_are_mapped(
    status: int, error_type: str, error_code: str | None, expected: type[LLMError]
) -> None:
    recorder = Recorder(lambda request: json_response(error_body(error_type, error_code), status))
    with pytest.raises(LLMError) as exc:
        call(recorder)
    error = exc.value
    assert type(error) is expected
    assert error.status_code == status
    assert error.error_type == error_type
    assert error.request_id == "req_fake_123"
    for text in (str(error), repr(error)):
        assert FAKE_KEY not in text
        assert CUSTOMER_TEXT not in text
        assert "olma" not in text
    # The SDK exception (whose text echoes the request) is not chained.
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


@pytest.mark.parametrize(
    ("raised", "expected_text"),
    [
        (httpx2.ConnectError("connection refused"), "connect"),
        (httpx2.ReadTimeout("read timed out"), "timed out"),
    ],
)
def test_network_errors_are_unavailable(raised: Exception, expected_text: str) -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        raise raised

    with pytest.raises(LLMUnavailableError) as exc:
        call(Recorder(reply))
    assert expected_text in str(exc.value)
    assert FAKE_KEY not in str(exc.value)
    assert exc.value.__cause__ is None


def test_sdk_retries_are_used() -> None:
    attempts: list[int] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx2.Response(
                529, json=error_body("overloaded_error"), headers={"retry-after-ms": "1"}
            )
        return json_response(RESPONSE_JSON)

    response = call(Recorder(reply), max_retries=1)
    assert response.stop_reason == "tool_use"
    assert len(attempts) == 2


def test_credentials_error_during_a_request_is_config(monkeypatch: pytest.MonkeyPatch) -> None:
    async def go() -> None:
        client = make_client(Recorder())

        async def refresh_fails(**kwargs: Any) -> Any:
            raise anthropic.CredentialsError(f"token refresh failed for {FAKE_KEY}")

        monkeypatch.setattr(client._client.messages, "create", refresh_fails)
        try:
            await client.create(make_request())
        finally:
            await client.aclose()

    with pytest.raises(LLMConfigError) as exc:
        run(go())
    assert FAKE_KEY not in str(exc.value)
    assert exc.value.__cause__ is None


def test_client_defaults() -> None:
    client = AnthropicLLMClient(FAKE_KEY)
    assert client._client.max_retries == 1
    assert client._refusal_fallback is False


def test_sdk_debug_logs_never_hold_customer_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    for name in ("anthropic", "httpx2"):
        logging.getLogger(name).setLevel(logging.DEBUG)  # as ANTHROPIC_LOG=debug would
    call(Recorder())  # creating the client pins the SDK loggers to WARNING
    assert logging.getLogger("anthropic").level == logging.WARNING
    assert logging.getLogger("httpx2").level == logging.WARNING
    assert CUSTOMER_TEXT not in caplog.text
    assert "olmaning" not in caplog.text


def test_caller_cache_control_on_last_system_block_is_kept() -> None:
    hour = {"type": "ephemeral", "ttl": "1h"}
    system = (SYSTEM[0], {**SYSTEM[1], "cache_control": hour})
    recorder = Recorder()
    call(recorder, make_request(system=system))
    assert recorder.body["system"][-1]["cache_control"] == hour
    assert recorder.body["cache_control"] == {"type": "ephemeral"}


# --- credentials --------------------------------------------------------------------------

CREDENTIAL_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
)


@pytest.fixture
def no_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    for name in (*CREDENTIAL_VARS, "ANTHROPIC_CONFIG_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no `ant auth login` profile on disk
    return tmp_path


@pytest.mark.usefixtures("no_credentials")
def test_no_credentials_raise_config_error() -> None:
    with pytest.raises(LLMConfigError) as exc:
        AnthropicLLMClient(None)
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_broken_profile_raises_config_error(
    no_credentials: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A config dir that is set but holds no profile is an error the SDK surfaces.
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(no_credentials))
    with pytest.raises(LLMConfigError) as exc:
        AnthropicLLMClient(None)
    assert exc.value.__cause__ is None
    assert str(no_credentials) not in str(exc.value)


@pytest.mark.usefixtures("no_credentials")
def test_api_key_none_lets_the_sdk_find_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ENV_KEY)
    recorder = Recorder()

    async def go() -> None:
        http_client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(recorder))
        client = AnthropicLLMClient(None, max_retries=0, http_client=http_client)
        await client.create(make_request())
        await client.aclose()

    run(go())
    assert recorder.headers["authorization"] == f"Bearer {FAKE_ENV_KEY}"


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_api_key_rejected(blank: str) -> None:
    with pytest.raises(LLMConfigError):
        AnthropicLLMClient(blank)


# --- build_params and LLMRequest ----------------------------------------------------------


def marked(block: dict[str, Any]) -> dict[str, Any]:
    return {**block, "cache_control": {"type": "ephemeral"}}


def test_two_caller_breakpoints_allowed_three_rejected() -> None:
    two = [
        {"role": "user", "content": [marked({"type": "text", "text": "a"})]},
        {"role": "assistant", "content": [{"type": "text", "text": "b"}]},
        {"role": "user", "content": [marked({"type": "text", "text": "c"})]},
    ]
    build_params(make_request(messages=two))
    with pytest.raises(ValueError, match="cache_control"):
        build_params(make_request(messages=two, tools=(marked(TOOLS[0]), TOOLS[1])))


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": ""},
        {"system": ()},
        {"messages": []},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"effort": "minimal"},
        {"effort": "LOW"},
    ],
)
def test_invalid_request_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_request(**overrides)


def test_request_accepts_lists_for_system_and_tools() -> None:
    request = make_request(system=list(SYSTEM), tools=list(TOOLS))
    assert request.system == SYSTEM
    assert request.tools == TOOLS


# --- LLMResponse helpers ------------------------------------------------------------------


def test_text_joins_text_blocks_only() -> None:
    response = LLMResponse(
        content=[
            {"type": "thinking", "thinking": "", "signature": "c2ln"},
            {"type": "text", "text": "Assalomu alaykum!"},
            {"type": "text", "text": "  "},
            {"type": "text", "text": "Narxi 12 000 so'm."},
        ],
        stop_reason="end_turn",
        refusal_category=None,
        usage=Usage(),
        model="m",
        request_id=None,
    )
    assert response.text() == "Assalomu alaykum!\n\nNarxi 12 000 so'm."


def test_tool_uses_are_copies() -> None:
    response = fake_tool_use("search_catalog", {"query": "non"}, tool_id="toolu_1")
    blocks = response.tool_uses()
    blocks[0]["input"]["query"] = "changed"
    assert response.content[0]["input"] == {"query": "non"}


# --- FakeLLMClient ------------------------------------------------------------------------


def test_fake_plays_script_in_order_and_records_deep_copies() -> None:
    fake = FakeLLMClient([fake_text("Salom!"), fake_refusal("cyber")])
    messages = [{"role": "user", "content": "Salom"}]
    request = make_request(messages=messages)
    first = run(fake.create(request))
    messages.append({"role": "assistant", "content": first.content})
    second = run(fake.create(request))

    assert first.text() == "Salom!"
    assert first.stop_reason == "end_turn"
    assert second.stop_reason == "refusal"
    assert second.refusal_category == "cyber"
    assert len(fake.requests[0].messages) == 1  # recorded before the append
    assert len(fake.requests[1].messages) == 2
    assert fake.remaining == 0


def test_fake_raises_scripted_exceptions() -> None:
    fake = FakeLLMClient([LLMUnavailableError("down"), RuntimeError])
    with pytest.raises(LLMUnavailableError):
        run(fake.create(make_request()))
    with pytest.raises(RuntimeError):
        run(fake.create(make_request()))


def test_fake_calls_callables_with_the_request() -> None:
    def respond(request: LLMRequest) -> LLMResponse:
        return fake_text(f"effort={request.effort}")

    fake = FakeLLMClient([respond])
    assert run(fake.create(make_request(effort="medium"))).text() == "effort=medium"


def test_fake_callable_must_return_response() -> None:
    fake = FakeLLMClient([lambda request: "not a response"])
    with pytest.raises(TypeError):
        run(fake.create(make_request()))


def test_fake_raises_when_script_runs_out() -> None:
    fake = FakeLLMClient([fake_text("bir")])
    run(fake.create(make_request()))
    with pytest.raises(AssertionError, match="ran out"):
        run(fake.create(make_request()))
    assert len(fake.requests) == 2


def test_fake_returns_fresh_copies() -> None:
    scripted = fake_text("Salom")
    fake = FakeLLMClient([scripted, scripted])
    first = run(fake.create(make_request()))
    first.content.append({"type": "text", "text": "extra"})
    second = run(fake.create(make_request()))
    assert second.content == [{"type": "text", "text": "Salom"}]


def test_fake_builders() -> None:
    plain = fake_tool_use("search_catalog", {"query": "olma"})
    with_text = fake_tool_use("search_catalog", {"query": "nok"}, tool_id="toolu_x", text="Bir zum")
    assert plain.stop_reason == "tool_use"
    assert plain.content[0]["type"] == "tool_use"
    assert plain.content[0]["id"].startswith("toolu_fake_")
    assert plain.content[0]["id"] != fake_tool_use("x", {}).content[0]["id"]
    assert [block["type"] for block in with_text.content] == ["text", "tool_use"]
    assert with_text.content[1]["id"] == "toolu_x"
    assert with_text.text() == "Bir zum"
    refusal = fake_refusal()
    assert (refusal.stop_reason, refusal.refusal_category, refusal.content) == ("refusal", None, [])


def test_fake_satisfies_the_protocol_shape() -> None:
    # The agent only calls `await client.create(request)`; both clients provide it.
    assert asyncio.iscoroutinefunction(FakeLLMClient.create)
    assert asyncio.iscoroutinefunction(AnthropicLLMClient.create)


# --- module boundary ----------------------------------------------------------------------


def test_only_llm_module_imports_anthropic() -> None:
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "suniylash_ai"
    offenders = []
    for path in src.rglob("*.py"):
        if path.name == "llm.py" and path.parent.name == "core":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(("import anthropic", "from anthropic")):
                offenders.append(str(path.relative_to(src)))
    assert offenders == []


# --- integration with the tool registry and prompts -----------------------------------------


def test_registry_tools_and_system_prompt_reach_the_wire_sorted_and_strict() -> None:
    from suniylash_ai.core.prompts import BusinessProfile, build_system_blocks
    from suniylash_ai.core.tools import Tool, ToolRegistry

    def schema(field: str) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {field: {"type": "string"}},
            "required": [field],
            "additionalProperties": False,
        }

    registry = ToolRegistry()
    for name in ("search_catalog", "book_slot", "create_order"):  # not in name order
        registry.register(Tool(name, f"Made-up {name}.", schema("query"), lambda i, c: "ok"))
    enabled = ["search_catalog", "create_order"]
    profile = BusinessProfile("Demo Shop", "Made-up shop.", "Made-up knowledge.")
    request = make_request(system=build_system_blocks(profile), tools=registry.definitions(enabled))
    recorder = Recorder()
    call(recorder, request)
    first = recorder.requests[-1].content
    body = recorder.body
    assert [tool["name"] for tool in body["tools"]] == ["create_order", "search_catalog"]
    assert all(tool["strict"] is True for tool in body["tools"])
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in block for block in body["system"][:-1])
    # Rebuilt from scratch, the same tenant setup gives the same request bytes.
    again = make_request(
        system=build_system_blocks(
            BusinessProfile("Demo Shop", "Made-up shop.", "Made-up knowledge.")
        ),
        tools=registry.definitions(reversed(enabled)),
    )
    call(recorder, again)
    assert recorder.requests[-1].content == first
