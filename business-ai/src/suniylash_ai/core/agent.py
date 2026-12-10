"""The conversation loop: one customer message in, one reply (or nothing) out.

:class:`Assistant` stores the customer's message, detects the reply language, adds a
per-turn system note, asks Claude (running tools in our own loop) and stores the reply.
When it cannot answer, it sends a fixed fallback text that says a manager will reply,
and hands the conversation off to a human.

History sent to the model
-------------------------
Each request replays the last ``history_limit`` stored messages, in the order they were
stored, as plain text: customer -> ``user``, assistant and human agent -> ``assistant``,
turn notes -> ``{"role": "system"}``. Thinking and tool blocks are never stored, so
earlier turns are never replayed with them. Within one turn, the model's response
content goes back unchanged, followed by one user message with every tool result.

Why this keeps the caches and passes the preserved-thinking check:

- ``system`` and ``tools`` depend only on the tenant (its profile and enabled tools)
  and are serialized deterministically, so every request of a tenant starts with the
  same bytes and reads them from the prompt cache (the breakpoint on the last system
  block), whatever happened in the conversation.
- Stored messages are never edited and the rendering is deterministic, so a turn's
  history is the previous turn's history plus new rows at the end. The automatic
  breakpoint written at the start of the previous turn stays a valid read point. Once
  the conversation is longer than ``history_limit`` the window slides and only
  system + tools are reused.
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

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from suniylash_ai.config import Settings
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
from suniylash_ai.core.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from suniylash_ai.storage.repo import Repository

logger = logging.getLogger(__name__)

AUDIT_ACTOR = "assistant"
# Detector confidence from which the reply language is stated firmly. One word such as
# "Rahmat" or "Hello" scores 0.5: below this the model judges the language itself,
# with the detector's reply language as the fallback.
CONFIDENT_AT = 0.6
REPLY_LANGUAGES = (Language.UZ_LATN, Language.UZ_CYRL, Language.RU, Language.EN)
DEFAULT_LANGUAGE = Language.UZ_LATN

# Outcomes of a turn. Every outcome except ANSWERED sends a fallback and hands off.
ANSWERED = "answered"
REFUSAL = "refusal"
LLM_ERROR = "llm_error"
TOO_MANY_STEPS = "too_many_steps"
EMPTY_ANSWER = "empty_answer"
INCOMPLETE = "incomplete"  # max_tokens, model_context_window_exceeded or an unknown stop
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


def render_history(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Stored messages (oldest first) as Messages API messages, text only.

    Tool rows and empty texts are skipped. Leading non-user messages are dropped, and a
    system message is kept only right after a user message and when it is last or
    followed by an assistant message. The same input always gives the same output.
    """
    items = [
        (_API_ROLES[m.role], m.text) for m in messages if m.role in _API_ROLES and m.text.strip()
    ]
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
    value = settings.get("tools", [])
    if isinstance(value, list | tuple) and all(isinstance(name, str) for name in value):
        return frozenset(value)
    logger.warning(
        "tenant %s: settings 'tools' is not a list of names; no tools enabled", tenant_id
    )
    return frozenset()


def _default_language(settings: dict[str, Any]) -> Language:
    try:
        language = Language(settings.get("default_language", DEFAULT_LANGUAGE.value))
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


@dataclass(frozen=True)
class _Turn:
    message: Message
    tenant_id: int
    conversation_id: int
    profile: BusinessProfile
    enabled: frozenset[str]
    language: Language
    now: datetime


class Assistant:
    """Answers customer messages for every tenant.

    ``await assistant(message)`` returns the reply text or None (send nothing), so an
    Assistant can be a channel's reply handler. Callers must serialize calls per
    conversation (the Telegram channel does): two turns of one conversation running at
    the same time would interleave their stored messages and break the history.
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
    ) -> None:
        for name, value, minimum in (
            ("max_tool_rounds", max_tool_rounds, 1),
            ("history_limit", history_limit, 2),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        self._llm = llm
        self._repo = repo
        self._registry = registry
        self._settings = settings
        self._clock = clock
        self._max_tool_rounds = max_tool_rounds
        self._history_limit = history_limit

    async def __call__(self, message: Message) -> str | None:
        reply = await self.handle(message)
        return None if reply is None else reply.text

    async def handle(self, message: Message) -> Reply | None:
        """Answer one customer message; None when nothing should be sent.

        Nothing is sent for a duplicate delivery, an empty message, or a conversation a
        human has taken over (status HANDOFF). A CLOSED conversation is reopened.
        """
        turn = self._start_turn(message)
        if turn is None:
            return None
        outcome, responses, rounds, error = await self._run_model(turn)
        return self._finish(turn, outcome, responses, rounds, error)

    # --- steps ----------------------------------------------------------------------------

    def _start_turn(self, message: Message) -> _Turn | None:
        if not isinstance(message, Message):
            raise TypeError("message must be a Message")
        if message.role is not Role.CUSTOMER:
            raise ValueError("the assistant only handles customer messages")
        stored = self._repo.store_message(message)
        if not stored.created or not message.text.strip():
            return None
        tenant_id, conversation_id = message.tenant_id, stored.conversation_id
        status = self._repo.get_conversation(tenant_id, conversation_id).status
        if status is ConversationStatus.HANDOFF:
            return None
        if status is ConversationStatus.CLOSED:
            self._repo.set_conversation_status(tenant_id, conversation_id, ConversationStatus.OPEN)

        tenant = self._repo.get_tenant(tenant_id)
        # Built before anything is written, so a malformed setting raises with no note stored.
        profile = BusinessProfile.from_tenant_settings(tenant.name, tenant.settings)
        enabled = _enabled_tools(tenant_id, tenant.settings)
        history = self._repo.history(tenant_id, conversation_id, limit=self._history_limit)
        previous_reply = next(
            (m.language for m in reversed(history) if m.role is Role.ASSISTANT), None
        )
        detection = detect_language(
            message.text, default=_default_language(tenant.settings), previous_reply=previous_reply
        )
        confident = (
            detection.language is not Language.UNKNOWN and detection.confidence >= CONFIDENT_AT
        )
        now = self._clock()
        note = build_turn_context(detection.reply_language, confident, now)
        self._store(message, Role.SYSTEM, note, created_at=now, meta={"kind": "turn_context"})
        return _Turn(
            message=message,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            profile=profile,
            enabled=enabled,
            language=detection.reply_language,
            now=now,
        )

    async def _run_model(self, turn: _Turn) -> tuple[str, list[LLMResponse], int, LLMError | None]:
        """The tool loop: at most ``max_tool_rounds`` model calls."""
        system = build_system_blocks(turn.profile)
        tools = self._registry.definitions(turn.enabled)
        history = self._repo.history(turn.tenant_id, turn.conversation_id, self._history_limit)
        messages = render_history(history)
        ctx = ToolContext(turn.tenant_id, turn.conversation_id, self._repo, turn.now)
        responses: list[LLMResponse] = []
        for rounds in range(1, self._max_tool_rounds + 1):
            request = LLMRequest(
                model=self._settings.default_model,
                system=system,
                tools=tools,
                messages=list(messages),
                effort=self._settings.effort,
            )
            try:
                response = await self._llm.create(request)
            except LLMError as exc:
                self._log_llm_error(turn, exc)
                return LLM_ERROR, responses, rounds, exc
            responses.append(response)
            stop = response.stop_reason  # always checked before the content is used
            if stop == "refusal":
                return REFUSAL, responses, rounds, None
            if stop in ("end_turn", "stop_sequence"):
                answered = bool(response.text().strip())
                return (ANSWERED if answered else EMPTY_ANSWER), responses, rounds, None
            if stop not in ("tool_use", "pause_turn"):
                return INCOMPLETE, responses, rounds, None
            if rounds == self._max_tool_rounds:
                # No round is left to use tool results, so tools are not run (no side
                # effects the model could not report to the customer).
                return TOO_MANY_STEPS, responses, rounds, None
            messages.append({"role": "assistant", "content": response.content})
            if stop == "tool_use":
                tool_uses = response.tool_uses()
                if not tool_uses:
                    return INCOMPLETE, responses, rounds, None
                results = [await self._run_tool(block, ctx, turn.enabled) for block in tool_uses]
                messages.append({"role": "user", "content": results})
        return TOO_MANY_STEPS, responses, self._max_tool_rounds, None

    async def _run_tool(
        self, block: dict[str, Any], ctx: ToolContext, enabled: frozenset[str]
    ) -> dict[str, Any]:
        """Run one tool_use block (in order, one at a time) and audit it."""
        result, audit = await self._registry.execute(
            block.get("name"), block.get("input"), ctx, enabled
        )
        self._repo.log_audit(
            ctx.tenant_id,
            AUDIT_ACTOR,
            "tool_call",
            details=audit,
            conversation_id=ctx.conversation_id,
        )
        tool_result: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block["id"],
            "content": result.content or _EMPTY_TOOL_RESULT,
        }
        if result.is_error:
            tool_result["is_error"] = True
        return tool_result

    def _log_llm_error(self, turn: _Turn, exc: LLMError) -> None:
        details = {
            "error": type(exc).__name__,
            "status_code": exc.status_code,
            "request_id": exc.request_id,
        }
        self._repo.log_audit(
            turn.tenant_id, AUDIT_ACTOR, "llm_error", details, conversation_id=turn.conversation_id
        )
        level = logging.ERROR if isinstance(exc, LLMConfigError) else logging.WARNING
        logger.log(
            level,
            "Claude API call failed for tenant %s: %s (status %s, request_id %s)",
            turn.tenant_id,
            details["error"],
            exc.status_code,
            exc.request_id,
        )

    def _finish(
        self,
        turn: _Turn,
        outcome: str,
        responses: list[LLMResponse],
        rounds: int,
        error: LLMError | None,
    ) -> Reply:
        last = responses[-1] if responses else None
        if outcome == ANSWERED and last is not None:
            text, handed_off = last.text().strip(), False
        else:
            text = fallback_text(_FALLBACK_KIND.get(outcome, "error"), turn.language)
            handed_off = True
        if error is not None:
            request_id = error.request_id
        else:
            request_id = last.request_id if last is not None else None
        meta = {
            "model": last.model if last is not None else self._settings.default_model,
            "stop_reason": last.stop_reason if last is not None else None,
            "usage": _total_usage(responses),
            "request_id": request_id,
            "rounds": rounds,
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "outcome": outcome,
        }
        self._store(
            turn.message,
            Role.ASSISTANT,
            text,
            created_at=self._clock(),
            meta=meta,
            language=turn.language,
        )
        if handed_off:
            self._repo.set_conversation_status(
                turn.tenant_id, turn.conversation_id, ConversationStatus.HANDOFF
            )
            self._repo.log_audit(
                turn.tenant_id,
                AUDIT_ACTOR,
                "handoff",
                {"reason": outcome},
                conversation_id=turn.conversation_id,
            )
        return Reply(text, turn.language, turn.conversation_id, handed_off, outcome)

    def _store(
        self,
        customer_message: Message,
        role: Role,
        text: str,
        *,
        created_at: datetime,
        meta: dict[str, Any],
        language: Language | None = None,
    ) -> None:
        self._repo.store_message(
            Message(
                tenant_id=customer_message.tenant_id,
                channel=customer_message.channel,
                external_user_id=customer_message.external_user_id,
                role=role,
                text=text,
                language=None if language is None else language.value,
                meta=meta,
                created_at=created_at,
            )
        )


__all__ = [
    "ANSWERED",
    "EMPTY_ANSWER",
    "INCOMPLETE",
    "LLM_ERROR",
    "REFUSAL",
    "TOO_MANY_STEPS",
    "Assistant",
    "Reply",
    "render_history",
]
