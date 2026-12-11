"""The conversation loop: one customer message in, one reply (or nothing) out.

:class:`Assistant` stores the customer's message, detects the reply language, adds a
per-turn system note, asks Claude (running tools in our own loop) and stores the reply.
The model hands a conversation to a person with the built-in ``handoff_to_human``
tool. When the assistant cannot answer at all, it sends a fixed fallback text that says
a manager will reply, and hands the conversation off itself.

Once the customer's message is stored, every failure ends in that fallback text and a
hand-off: a channel that re-delivers the message would get "duplicate" and nothing
else, so an exception there would leave the customer without any answer.

History sent to the model
-------------------------
Each request replays recent stored messages, in the order they were stored, as plain
text: customer -> ``user``, assistant and human agent -> ``assistant``, turn notes ->
``{"role": "system"}``. Other system rows are not sent. Thinking and tool blocks are
never stored, so earlier turns are never replayed with them. Within one turn, the
model's response content goes back unchanged, followed by one user message with every
tool result.

Why this keeps the caches and passes the preserved-thinking check:

- ``system`` and ``tools`` depend only on the tenant (its profile and enabled tools)
  and are serialized deterministically, so every request of a tenant starts with the
  same bytes and reads them from the prompt cache (the breakpoint on the last system
  block), whatever happened in the conversation.
- Stored messages are never edited and the rendering is deterministic, so a turn's
  history is the previous turn's history plus new rows at the end, and the automatic
  breakpoint written at the start of the previous turn stays a valid read point. Past
  ``history_limit`` rows, old rows are dropped in steps of ``HISTORY_TRIM_STEP`` (or
  half the limit, if smaller), so the start of the window moves once per step
  instead of on every turn.
- Claude checks that the system prompt, the tools and every earlier message are
  unchanged since a thinking block it is sent back was produced. Across turns no
  thinking block is sent back, so there is nothing to check. Within a turn the blocks
  go back unchanged after exactly the messages, system prompt and tools that produced
  them, so the check passes.
- The per-turn note (time and reply language) is a stored system message, kept in the
  history after its customer message, never deleted, so it never rewrites the prefix.

Placement rules of the Messages API are enforced when rendering: the first message is
a user message, and a system message follows a user message and is either last or
followed by an assistant turn. Rows that would break this are left out.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from suniylash_ai.config import EFFORT_LEVELS, Settings
from suniylash_ai.core.language import Language, detect_language
from suniylash_ai.core.llm import (
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMRequest,
    LLMResponse,
)
from suniylash_ai.core.message import ConversationStatus, Message, Role, utc_now
from suniylash_ai.core.prompts import (
    SYSTEM_PROMPT_VERSION,
    BusinessProfile,
    build_system_blocks,
    build_turn_context,
    fallback_text,
)
from suniylash_ai.core.shop_tools import CREATE_ORDER, SEARCH_CATALOG
from suniylash_ai.core.tools import (
    HANDOFF_TOOL,
    HANDOFF_TOOL_NAME,
    TenantScope,
    ToolContext,
    ToolRegistry,
)

if TYPE_CHECKING:
    from suniylash_ai.storage.repo import Repository

logger = logging.getLogger(__name__)

# Detector confidence from which the reply language is stated firmly. One word such as
# "Rahmat" or "Hello" scores 0.5: below this the model judges the language itself,
# with the detector's reply language as the fallback.
CONFIDENT_AT = 0.6
REPLY_LANGUAGES = (Language.UZ_LATN, Language.UZ_CYRL, Language.RU, Language.EN)
DEFAULT_LANGUAGE = Language.UZ_LATN
# Output cap of one chat reply. Thinking counts toward max_tokens too; at low effort a
# messenger reply and its thinking fit well within it.
CHAT_MAX_TOKENS = 4096
# Wall-clock limit for all model calls and tools of one turn.
TURN_TIMEOUT_SECONDS = 90
# Past history_limit, old rows are dropped this many at a time (see the module doc).
HISTORY_TRIM_STEP = 20
TURN_CONTEXT_KIND = "turn_context"

# Outcomes of a turn. Every outcome except ANSWERED sends a fallback and hands off.
ANSWERED = "answered"
REFUSAL = "refusal"
LLM_ERROR = "llm_error"  # an LLMError, or the turn deadline passed
TOO_MANY_STEPS = "too_many_steps"
EMPTY_ANSWER = "empty_answer"
# max_tokens, model_context_window_exceeded, pause_turn (this agent has no server tools,
# and re-sending a trailing assistant turn would be a prefill), tool_use without a
# tool_use block, or an unknown stop reason.
INCOMPLETE = "incomplete"
INTERNAL_ERROR = "internal_error"  # any other exception once the message is stored
_FALLBACK_KIND = {REFUSAL: "refusal", TOO_MANY_STEPS: "too_many_steps"}  # others: "error"

_API_ROLES = {
    Role.CUSTOMER: "user",
    Role.ASSISTANT: "assistant",
    Role.HUMAN_AGENT: "assistant",
    Role.SYSTEM: "system",
}
_EMPTY_TOOL_RESULT = "(empty result)"


@dataclass(frozen=True)
class Reply:
    """What :meth:`Assistant.handle` sends back for one customer message."""

    text: str
    language: Language
    conversation_id: int
    handed_off: bool
    outcome: str


def _renders(message: Message) -> bool:
    if message.role not in _API_ROLES or not message.text.strip():
        return False
    return message.role is not Role.SYSTEM or message.meta.get("kind") == TURN_CONTEXT_KIND


def render_history(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Stored messages (oldest first) as Messages API messages, text only.

    Tool rows, empty texts and system rows other than turn notes are skipped. Leading
    non-user messages are dropped, and a turn note is kept only right after a user
    message and when it is last or followed by an assistant message. The same input
    always gives the same output.
    """
    items = [(_API_ROLES[m.role], m.text) for m in messages if _renders(m)]
    first_user = next((i for i, (role, _) in enumerate(items) if role == "user"), len(items))
    items = items[first_user:]
    rendered: list[dict[str, Any]] = []
    for index, (role, text) in enumerate(items):
        if role == "system":
            previous = rendered[-1]["role"] if rendered else None
            following = items[index + 1][0] if index + 1 < len(items) else None
            if previous != "user" or following not in (None, "assistant"):
                continue
        rendered.append({"role": role, "content": text})
    return rendered


def _enabled_tools(tenant_id: int, settings: dict[str, Any]) -> frozenset[str]:
    """The tenant's enabled tools plus the built-in hand-off tool. Enabling create_order
    also enables search_catalog: an order needs SKUs from the catalog."""
    value = settings.get("tools", [])
    if isinstance(value, list | tuple) and all(isinstance(name, str) for name in value):
        enabled = frozenset(value) | {HANDOFF_TOOL_NAME}
        return enabled | {SEARCH_CATALOG} if CREATE_ORDER in enabled else enabled
    logger.warning("tenant %s: settings 'tools' is not a list of names; ignored", tenant_id)
    return frozenset({HANDOFF_TOOL_NAME})


def _default_language(settings: dict[str, Any]) -> Language:
    value = settings.get("default_language", DEFAULT_LANGUAGE.value)
    if not isinstance(value, str):
        return DEFAULT_LANGUAGE
    try:
        language = Language(value)
    except ValueError:
        return DEFAULT_LANGUAGE
    return language if language in REPLY_LANGUAGES else DEFAULT_LANGUAGE


def _total_usage(responses: Sequence[LLMResponse]) -> dict[str, int]:
    fields = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    return {name: sum(getattr(r.usage, name) for r in responses) for name in fields}


@dataclass
class _TurnState:
    """What is known about one turn so far; filled in step by step."""

    message: Message
    conversation_id: int
    scope: TenantScope
    default_language: Language = DEFAULT_LANGUAGE
    language: Language | None = None  # set once detection has run
    profile: BusinessProfile | None = None
    enabled: frozenset[str] = frozenset({HANDOFF_TOOL_NAME})
    now: datetime | None = None
    responses: list[LLMResponse] = field(default_factory=list)
    rounds: int = 0
    outcome: str | None = None
    error: Exception | None = None
    handed_off_by_tool: bool = False

    @property
    def tenant_id(self) -> int:
        return self.message.tenant_id

    @property
    def reply_language(self) -> Language:
        return self.language or self.default_language


def _positive_int(name: str, value: object, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


class Assistant:
    """Answers customer messages for every tenant.

    ``await assistant(message)`` returns the reply text or None (send nothing), so an
    Assistant can be a channel's reply handler. Callers must serialize calls per
    conversation (the Telegram channel does): two turns of one conversation running at
    the same time would interleave their stored messages and break the history.

    The built-in ``handoff_to_human`` tool is added to ``registry`` and is always
    enabled. ``settings`` must hold a valid model and effort; this is checked here, so
    bad configuration fails at startup rather than on a customer's message.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        repo: Repository,
        registry: ToolRegistry,
        settings: Settings,
        clock: Callable[[], datetime] = utc_now,
        max_tool_rounds: int = 6,
        history_limit: int = 40,
        turn_timeout: float = TURN_TIMEOUT_SECONDS,
    ) -> None:
        self._max_tool_rounds = _positive_int("max_tool_rounds", max_tool_rounds, 1)
        self._history_limit = _positive_int("history_limit", history_limit, 2)
        if (
            not isinstance(turn_timeout, int | float)
            or isinstance(turn_timeout, bool)
            or turn_timeout <= 0
        ):
            raise ValueError("turn_timeout must be a positive number of seconds")
        if settings.effort not in EFFORT_LEVELS:
            raise ValueError(f"settings.effort must be one of {', '.join(EFFORT_LEVELS)}")
        if not isinstance(settings.default_model, str) or not settings.default_model.strip():
            raise ValueError("settings.default_model must be a model id")
        existing = registry.get(HANDOFF_TOOL_NAME)
        if existing is None:
            registry.register(HANDOFF_TOOL)
        elif existing is not HANDOFF_TOOL:
            raise ValueError(f"{HANDOFF_TOOL_NAME} is a built-in tool; use another name")
        self._llm = llm
        self._repo = repo
        self._registry = registry
        self._settings = settings
        self._clock = clock
        self._turn_timeout = turn_timeout
        # Small limits (tests) use a smaller step, so the window keeps at least 2 rows.
        self._trim_step = min(HISTORY_TRIM_STEP, max(1, history_limit // 2))

    async def __call__(self, message: Message) -> str | None:
        reply = await self.handle(message)
        return None if reply is None else reply.text

    async def handle(self, message: Message) -> Reply | None:
        """Answer one customer message; None when nothing should be sent.

        Nothing is sent for a duplicate delivery, an empty message, or a conversation a
        human has taken over (status HANDOFF). A CLOSED conversation is reopened.
        """
        if not isinstance(message, Message):
            raise TypeError("message must be a Message")
        if message.role is not Role.CUSTOMER:
            raise ValueError("the assistant only handles customer messages")
        stored = self._repo.store_message(message)
        if not stored.created or not message.text.strip():
            return None
        state = _TurnState(
            message=message,
            conversation_id=stored.conversation_id,
            scope=TenantScope(self._repo, message.tenant_id, stored.conversation_id),
        )
        try:
            return await self._answer(state)
        except Exception as exc:  # CancelledError is not an Exception and passes through
            return self._fail(state, exc)

    # --- steps ----------------------------------------------------------------------------

    async def _answer(self, state: _TurnState) -> Reply | None:
        status = self._repo.get_conversation(state.tenant_id, state.conversation_id).status
        if status is ConversationStatus.HANDOFF:
            return None
        if status is ConversationStatus.CLOSED:
            state.scope.set_conversation_status(ConversationStatus.OPEN)
        self._prepare(state)
        await self._run_with_deadline(state)
        return self._finish(state)

    def _prepare(self, state: _TurnState) -> None:
        tenant = self._repo.get_tenant(state.tenant_id)
        state.default_language = _default_language(tenant.settings)
        state.profile = BusinessProfile.from_tenant_settings(tenant.name, tenant.settings)
        state.enabled = _enabled_tools(state.tenant_id, tenant.settings)
        recent = self._repo.history(state.tenant_id, state.conversation_id, self._history_limit)
        previous_reply = next(
            (m.language for m in reversed(recent) if m.role is Role.ASSISTANT), None
        )
        detection = detect_language(
            state.message.text, default=state.default_language, previous_reply=previous_reply
        )
        confident = (
            detection.language is not Language.UNKNOWN and detection.confidence >= CONFIDENT_AT
        )
        state.language = detection.reply_language
        state.now = self._clock()
        note = build_turn_context(state.language, confident, state.now)
        self._store(state, Role.SYSTEM, note, created_at=state.now, kind=TURN_CONTEXT_KIND)

    def _window(self, state: _TurnState) -> list[Message]:
        """The stored rows to replay, trimmed in steps past ``history_limit``."""
        total = self._repo.count_messages(state.tenant_id, state.conversation_id)
        keep = total
        if total > self._history_limit:
            excess = total - self._history_limit
            keep = total - math.ceil(excess / self._trim_step) * self._trim_step
        return self._repo.history(state.tenant_id, state.conversation_id, max(keep, 1))

    async def _run_with_deadline(self, state: _TurnState) -> None:
        deadline = asyncio.timeout(self._turn_timeout)
        try:
            async with deadline:
                await self._run_model(state)
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            # Treated like an unavailable API: fallback text and hand-off.
            state.outcome, state.error = LLM_ERROR, exc
            self._log_llm_error(state, exc)

    async def _run_model(self, state: _TurnState) -> None:
        """The tool loop: at most ``max_tool_rounds`` model calls."""
        assert state.profile is not None and state.now is not None
        tools = self._registry.definitions(state.enabled)
        # The rules mention only tools the model is actually offered (enabled for the
        # tenant and known to this build), so the prompt never names a missing tool.
        system = build_system_blocks(state.profile, [tool["name"] for tool in tools])
        messages = render_history(self._window(state))
        ctx = ToolContext(state.tenant_id, state.conversation_id, state.scope, state.now)
        while state.rounds < self._max_tool_rounds:
            state.rounds += 1
            request = LLMRequest(
                model=self._settings.default_model,
                system=system,
                tools=tools,
                messages=list(messages),
                max_tokens=CHAT_MAX_TOKENS,
                effort=self._settings.effort,
            )
            try:
                response = await self._llm.create(request)
            except LLMError as exc:
                state.outcome, state.error = LLM_ERROR, exc
                self._log_llm_error(state, exc)
                return
            state.responses.append(response)
            stop = response.stop_reason  # always checked before the content is used
            if stop == "refusal":
                state.outcome = REFUSAL
                return
            if stop in ("end_turn", "stop_sequence"):
                state.outcome = ANSWERED if response.text().strip() else EMPTY_ANSWER
                return
            tool_uses = response.tool_uses()
            if stop != "tool_use" or not tool_uses:
                state.outcome = INCOMPLETE
                return
            if state.rounds == self._max_tool_rounds:
                # No round is left to use tool results, so tools are not run (no side
                # effects the model could not report to the customer).
                state.outcome = TOO_MANY_STEPS
                return
            messages.append({"role": "assistant", "content": response.content})
            results = [await self._run_tool(block, ctx, state) for block in tool_uses]
            messages.append({"role": "user", "content": results})
        state.outcome = TOO_MANY_STEPS

    async def _run_tool(
        self, block: dict[str, Any], ctx: ToolContext, state: _TurnState
    ) -> dict[str, Any]:
        """Run one tool_use block (in order, one at a time) and audit it."""
        result, audit = await self._registry.execute(
            block.get("name"), block.get("input"), ctx, state.enabled
        )
        ctx.scope.log_audit("tool_call", audit)
        if audit["tool"] == HANDOFF_TOOL_NAME and audit["status"] == "ok" and not result.is_error:
            state.handed_off_by_tool = True
        tool_result: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block["id"],
            "content": result.content or _EMPTY_TOOL_RESULT,
        }
        if result.is_error:
            tool_result["is_error"] = True
        return tool_result

    def _log_llm_error(self, state: _TurnState, exc: Exception) -> None:
        details = {
            "error": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "request_id": getattr(exc, "request_id", None),
        }
        state.scope.log_audit("llm_error", details)
        level = logging.ERROR if isinstance(exc, LLMConfigError) else logging.WARNING
        logger.log(
            level,
            "Claude API call failed for tenant %s: %s (status %s, request_id %s)",
            state.tenant_id,
            details["error"],
            details["status_code"],
            details["request_id"],
        )

    def _finish(self, state: _TurnState) -> Reply | None:
        status = self._repo.get_conversation(state.tenant_id, state.conversation_id).status
        if status is ConversationStatus.HANDOFF and not state.handed_off_by_tool:
            # A person took the chat over while the model was answering: stay quiet.
            state.scope.log_audit(
                "reply_suppressed", {"reason": "human_took_over", "outcome": state.outcome}
            )
            return None
        outcome = state.outcome or INCOMPLETE
        last = state.responses[-1] if state.responses else None
        if outcome == ANSWERED and last is not None:
            text, handed_off = last.text().strip(), state.handed_off_by_tool
        else:
            text = fallback_text(_FALLBACK_KIND.get(outcome, "error"), state.reply_language)
            handed_off = True
        self._store(
            state, Role.ASSISTANT, text, created_at=self._clock(), meta=self._meta(state, outcome)
        )
        if outcome != ANSWERED:
            self._hand_off(state, outcome)
        return Reply(text, state.reply_language, state.conversation_id, handed_off, outcome)

    def _fail(self, state: _TurnState, exc: Exception) -> Reply:
        """Any unexpected error: log its class only, then fallback text and hand-off."""
        name = type(exc).__name__
        logger.error("assistant turn failed for tenant %s: %s", state.tenant_id, name)
        text = fallback_text("error", state.reply_language)
        self._safely(state, lambda: state.scope.log_audit("internal_error", {"error": name}))
        self._safely(
            state,
            lambda: self._store(
                state,
                Role.ASSISTANT,
                text,
                created_at=utc_now(),
                meta=self._meta(state, INTERNAL_ERROR),
            ),
        )
        self._safely(state, lambda: self._hand_off(state, INTERNAL_ERROR))
        return Reply(text, state.reply_language, state.conversation_id, True, INTERNAL_ERROR)

    @staticmethod
    def _safely(state: _TurnState, action: Callable[[], object]) -> None:
        try:
            action()
        except Exception as exc:  # the store itself may be what failed
            logger.error(
                "could not record a failed turn for tenant %s: %s",
                state.tenant_id,
                type(exc).__name__,
            )

    def _hand_off(self, state: _TurnState, reason: str) -> None:
        state.scope.set_conversation_status(ConversationStatus.HANDOFF)
        state.scope.log_audit("handoff", {"reason": reason, "by": "fallback"})

    def _meta(self, state: _TurnState, outcome: str) -> dict[str, Any]:
        last = state.responses[-1] if state.responses else None
        if state.error is not None:
            request_id = getattr(state.error, "request_id", None)
        else:
            request_id = last.request_id if last is not None else None
        return {
            "model": last.model if last is not None else self._settings.default_model,
            "stop_reason": last.stop_reason if last is not None else None,
            "refusal_category": last.refusal_category if last is not None else None,
            "usage": _total_usage(state.responses),
            "request_id": request_id,
            "rounds": state.rounds,
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "outcome": outcome,
        }

    def _store(
        self,
        state: _TurnState,
        role: Role,
        text: str,
        *,
        created_at: datetime,
        meta: dict[str, Any] | None = None,
        kind: str | None = None,
    ) -> None:
        if kind is not None:
            meta = {**(meta or {}), "kind": kind}
        language = state.reply_language.value if role is Role.ASSISTANT else None
        self._repo.store_message(
            Message(
                tenant_id=state.tenant_id,
                channel=state.message.channel,
                external_user_id=state.message.external_user_id,
                role=role,
                text=text,
                language=language,
                meta=meta or {},
                created_at=created_at,
            )
        )


__all__ = [
    "ANSWERED",
    "CHAT_MAX_TOKENS",
    "EMPTY_ANSWER",
    "HISTORY_TRIM_STEP",
    "INCOMPLETE",
    "INTERNAL_ERROR",
    "LLM_ERROR",
    "REFUSAL",
    "TOO_MANY_STEPS",
    "TURN_TIMEOUT_SECONDS",
    "Assistant",
    "Reply",
    "render_history",
]
