"""Tool framework: definitions the model sees, input checks and safe execution.

The shop tools (``search_catalog``, ``create_order``) are in
:mod:`suniylash_ai.core.shop_tools`. One tool is built in: :data:`HANDOFF_TOOL`
(``handoff_to_human``), which the assistant always enables.

Safety rules, enforced by :meth:`ToolRegistry.execute`:

- Only tools the tenant enabled can run. Any other name gets an ``is_error`` result
  and its handler is never called, whatever the conversation asked for.
- Input is checked against the tool's schema (required and unknown fields, basic JSON
  types, enums) before the handler runs.
- ``tenant_id`` and ``conversation_id`` come only from :class:`ToolContext`. A schema
  may not declare fields with those names at any depth, and unknown fields are
  rejected, so model input can never carry them.
- Handlers reach storage only through :class:`TenantScope`, which is bound to the
  conversation's tenant and never takes a tenant id.
- Schemas may use only the keywords the input check enforces (no ``anyOf``, ``$ref``,
  ...), so no part of a schema escapes these checks.
- A handler exception becomes a generic ``is_error`` result. The audit details keep
  only the exception class name; its message may hold internals.

``execute`` returns audit details instead of writing them, so the caller stores them
with ``Repository.log_audit`` together with the tenant and conversation ids. Strings in
the audited input are cut to ``AUDIT_MAX_STRING`` characters. A tool may set
``redact_audit`` to remove private data (a customer's phone number) from the input
before it is audited; it runs on every audit path of a registered tool, also when the
tenant has not enabled it or the input is invalid.
"""

from __future__ import annotations

import copy
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from suniylash_ai.catalog import DEFAULT_LIMIT, Product, search
from suniylash_ai.core.message import ConversationStatus
from suniylash_ai.core.validation import require_id

if TYPE_CHECKING:
    from suniylash_ai.storage.repo import Order, Repository

# Our naming convention (not an API limit): lowercase snake_case, so a name the model
# writes in another letter case matches at most one tool.
TOOL_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
RESERVED_FIELDS = frozenset({"tenant_id", "conversation_id"})
# The schema keywords the input check understands and enforces. Anything else (anyOf,
# oneOf, allOf, $ref, not, pattern, ...) is refused at registration.
SCHEMA_KEYWORDS = frozenset(
    {"type", "description", "properties", "required", "additionalProperties", "items", "enum"}
)
AUDIT_ACTOR = "assistant"
AUDIT_MAX_STRING = 500
_MAX_SHOWN_NAME = 64
_MAX_PROBLEMS = 10

_JSON_TYPES: Mapping[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


class TenantScope:
    """What a tool may read or change, bound to one tenant and one conversation.

    It keeps the repository private and none of its methods takes a tenant id, so a
    tool cannot reach another tenant's data. B6 adds methods as its tools need them.
    """

    __slots__ = ("_conversation_id", "_repo", "_tenant_id")

    def __init__(self, repo: Repository, tenant_id: int, conversation_id: int) -> None:
        self._repo = repo
        self._tenant_id = require_id("tenant_id", tenant_id)
        self._conversation_id = require_id("conversation_id", conversation_id)

    @property
    def tenant_id(self) -> int:
        return self._tenant_id

    @property
    def conversation_id(self) -> int:
        return self._conversation_id

    def set_conversation_status(self, status: ConversationStatus | str) -> None:
        self._repo.set_conversation_status(self._tenant_id, self._conversation_id, status)

    def log_audit(self, action: str, details: Mapping[str, Any] | None = None) -> int:
        return self._repo.log_audit(
            self._tenant_id, AUDIT_ACTOR, action, details, conversation_id=self._conversation_id
        )

    def create_order(
        self,
        items: list[Mapping[str, Any]],
        total_amount: int,
        *,
        currency: str = "UZS",
        customer_name: str | None = None,
        customer_phone: str | None = None,
        note: str | None = None,
    ) -> int:
        return self._repo.create_order(
            self._tenant_id,
            items,
            total_amount,
            conversation_id=self._conversation_id,
            currency=currency,
            customer_name=customer_name,
            customer_phone=customer_phone,
            note=note,
        )

    def list_orders(self, limit: int = 100) -> list[Order]:
        """This tenant's latest orders, oldest first."""
        return self._repo.list_orders(self._tenant_id, limit)

    def search_products(self, query: str, limit: int = DEFAULT_LIMIT) -> list[Product]:
        """This tenant's active products that ``query`` is about, best match first, and
        an empty list when none is relevant (see :func:`suniylash_ai.catalog.search`)."""
        return search(self._repo.list_products(self._tenant_id, active_only=True), query, limit)

    def get_products(self, skus: Iterable[str]) -> dict[str, Product]:
        """This tenant's products with these SKUs (any letter case), active or not,
        keyed by each SKU as passed. Unknown SKUs are left out."""
        return self._repo.get_products(self._tenant_id, skus)


@dataclass(frozen=True)
class ToolContext:
    """Who a tool call is for, and the :class:`TenantScope` it may use."""

    tenant_id: int
    conversation_id: int
    scope: TenantScope
    now: datetime

    def __post_init__(self) -> None:
        require_id("tenant_id", self.tenant_id)
        require_id("conversation_id", self.conversation_id)
        if not isinstance(self.scope, TenantScope):
            raise TypeError("scope must be a TenantScope")
        if (self.scope.tenant_id, self.scope.conversation_id) != (
            self.tenant_id,
            self.conversation_id,
        ):
            raise ValueError("scope is bound to another tenant or conversation")
        if not isinstance(self.now, datetime):
            raise TypeError("now must be a datetime")
        if self.now.tzinfo is None or self.now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")

    @classmethod
    def for_conversation(
        cls, repo: Repository, tenant_id: int, conversation_id: int, now: datetime
    ) -> ToolContext:
        return cls(tenant_id, conversation_id, TenantScope(repo, tenant_id, conversation_id), now)


@dataclass(frozen=True)
class ToolResult:
    """What goes back to the model in the ``tool_result`` block."""

    content: str
    is_error: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if not isinstance(self.is_error, bool):
            raise TypeError("is_error must be a bool")


ToolHandler = Callable[
    [dict[str, Any], ToolContext], ToolResult | str | Awaitable[ToolResult | str]
]
AuditRedactor = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    """A tool: its name, the description and JSON schema the model sees, and the handler.

    ``handler(input, ctx)`` gets a copy of the checked input and returns a
    :class:`ToolResult` or a string; it may be a plain or an ``async`` function.

    ``redact_audit(input)``, if set, gets a copy of the input exactly as the model sent
    it (it may not match the schema) and returns what the audit log keeps, for example
    with a phone number masked. If it raises, no input is audited at all.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: ToolHandler
    redact_audit: AuditRedactor | None = None


# --- schema checks at registration ------------------------------------------------------


def _schema_types(schema: Mapping[str, Any], path: str) -> list[str]:
    declared = schema.get("type")
    if declared is None:
        return []
    names = [declared] if isinstance(declared, str) else declared
    if not isinstance(names, list) or not names or not all(n in _JSON_TYPES for n in names):
        raise ValueError(f"{path}: type must be a JSON type or a list of them")
    return names


def _validate_schema(schema: Any, path: str, *, top: bool = False) -> None:
    if not isinstance(schema, Mapping):
        raise ValueError(f"{path} must be an object")
    unsupported = sorted(str(key) for key in schema if key not in SCHEMA_KEYWORDS)
    if unsupported:
        raise ValueError(f"{path}: unsupported schema keywords: {', '.join(unsupported)}")
    types = _schema_types(schema, path)
    if top and types != ["object"]:
        raise ValueError(f"{path}: type must be 'object'")
    if "description" in schema and not isinstance(schema["description"], str):
        raise ValueError(f"{path}: description must be a string")
    object_keys = {"properties", "required", "additionalProperties"} & schema.keys()
    if object_keys and "object" not in types:
        raise ValueError(f"{path}: {', '.join(sorted(object_keys))} need type 'object'")
    if "items" in schema and "array" not in types:
        raise ValueError(f"{path}: items needs type 'array'")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError(f"{path}: enum must be a non-empty list")
    if "object" in types:
        if schema.get("additionalProperties") is not False:
            raise ValueError(f"{path}: additionalProperties must be false")
        properties = schema.get("properties")
        if not isinstance(properties, Mapping):
            raise ValueError(f"{path}: properties must be an object")
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise ValueError(f"{path}: required must be a list of field names")
        if len(set(required)) != len(required):
            raise ValueError(f"{path}: required has duplicates")
        missing = sorted(set(required) - set(properties))
        if missing:
            raise ValueError(f"{path}: required names unknown properties: {', '.join(missing)}")
        for key, sub_schema in properties.items():
            if key in RESERVED_FIELDS:
                raise ValueError(f"{path}: {key} is set by the system and cannot be a field")
            _validate_schema(sub_schema, f"{path}.{key}")
    if "array" in types and "items" in schema:
        _validate_schema(schema["items"], f"{path}[]")


def _validate_tool(tool: Tool) -> dict[str, Any]:
    """Check ``tool`` and return its schema as a canonical (key-sorted) copy."""
    if not isinstance(tool, Tool):
        raise TypeError("tool must be a Tool")
    if not isinstance(tool.name, str) or not TOOL_NAME_RE.fullmatch(tool.name):
        raise ValueError("tool name must be lowercase snake_case, at most 64 characters")
    if not isinstance(tool.description, str) or not tool.description.strip():
        raise ValueError(f"tool {tool.name}: description must be a non-empty string")
    if not callable(tool.handler):
        raise TypeError(f"tool {tool.name}: handler must be callable")
    if tool.redact_audit is not None and not callable(tool.redact_audit):
        raise TypeError(f"tool {tool.name}: redact_audit must be callable or None")
    _validate_schema(tool.input_schema, f"{tool.name}.input_schema", top=True)
    try:
        return json.loads(json.dumps(tool.input_schema, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError):
        raise ValueError(f"tool {tool.name}: input_schema must be plain JSON") from None


# --- input checks at execution ----------------------------------------------------------


def _same_json(a: Any, b: Any) -> bool:
    # In Python True == 1, but in JSON true and 1 are different values.
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _field(path: str, key: str) -> str:
    shown = key if len(key) <= _MAX_SHOWN_NAME else key[:_MAX_SHOWN_NAME] + "..."
    return f"{path}.{shown}" if path else shown


def _check_value(value: Any, schema: Mapping[str, Any], path: str, problems: list[str]) -> None:
    types = schema.get("type")
    names = [types] if isinstance(types, str) else list(types or [])
    if names and not any(_JSON_TYPES[name](value) for name in names):
        problems.append(f"'{path}' must be {' or '.join(names)}")
        return
    if "enum" in schema and not any(_same_json(value, option) for option in schema["enum"]):
        options = ", ".join(json.dumps(option, ensure_ascii=False) for option in schema["enum"])
        problems.append(f"'{path}' must be one of {options}")
        return
    if isinstance(value, dict) and "object" in names:
        _check_object(value, schema, path, problems)
    elif isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        for index, item in enumerate(value):
            _check_value(item, schema["items"], f"{path}[{index}]", problems)


def _check_object(
    value: dict[str, Any], schema: Mapping[str, Any], path: str, problems: list[str]
) -> None:
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in value:
            problems.append(f"missing required field '{_field(path, key)}'")
    for key in sorted(value, key=str):
        if key not in properties:
            problems.append(f"unknown field '{_field(path, str(key))}'")
        else:
            _check_value(value[key], properties[key], _field(path, key), problems)


def _input_problems(value: Any, schema: Mapping[str, Any]) -> list[str]:
    if not isinstance(value, dict):
        return ["input must be an object"]
    problems: list[str] = []
    _check_object(value, schema, "", problems)
    return problems


def _cap_strings(value: Any) -> Any:
    """A copy of ``value`` with every string (keys too) cut to ``AUDIT_MAX_STRING``."""
    if isinstance(value, str):
        if len(value) <= AUDIT_MAX_STRING:
            return value
        return value[: AUDIT_MAX_STRING - 3] + "..."
    if isinstance(value, dict):
        return {_cap_strings(key): _cap_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cap_strings(item) for item in value]
    return value


# --- registry ---------------------------------------------------------------------------


def _shown_name(name: Any) -> str:
    text = name if isinstance(name, str) else repr(name)
    return text if len(text) <= _MAX_SHOWN_NAME else text[:_MAX_SHOWN_NAME] + "..."


def _enabled_set(enabled: Iterable[str]) -> frozenset[str]:
    if isinstance(enabled, str):
        raise TypeError("enabled must be a collection of tool names, not one string")
    return frozenset(enabled)


class ToolRegistry:
    """All tools this build knows. Each tenant enables a subset by name."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self._definitions: dict[str, str] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Add ``tool`` after checking its name, description and schema. The schema must
        be an object with ``additionalProperties: false`` (also on nested objects) and
        ``required`` naming only its properties. A name can be registered once."""
        schema = _validate_tool(tool)
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name} is already registered")
        definition = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": schema,
            "strict": True,
        }
        self._tools[tool.name] = tool
        self._schemas[tool.name] = schema
        self._definitions[tool.name] = json.dumps(definition, sort_keys=True, ensure_ascii=False)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool | None:
        """The registered tool with exactly this name, or None."""
        return self._tools.get(name)

    def definitions(self, enabled: Iterable[str]) -> tuple[dict[str, Any], ...]:
        """Definitions of the enabled tools, sorted by name, each with ``strict: true``.

        Keys are sorted at every level, so the same enabled set always serializes to
        the same bytes and the prompt cache holds. Names this build does not know are
        skipped. Fresh copies are returned on every call.
        """
        names = sorted(_enabled_set(enabled) & self._tools.keys())
        return tuple(json.loads(self._definitions[name]) for name in names)

    def _resolve(self, name: Any, names: Iterable[str]) -> str | None:
        available = frozenset(names)
        if not isinstance(name, str):
            return None
        if name in available:
            return name
        # Models sometimes change the letter case of a tool name; accept a unique match.
        matches = [tool for tool in available if tool.lower() == name.lower()]
        return matches[0] if len(matches) == 1 else None

    def _audit_input(self, name: Any, tool_input: Any) -> tuple[Any, str | None]:
        """The input as the audit log keeps it, and the error class name if redaction
        failed. The registered tool's ``redact_audit`` runs even if it is not enabled."""
        if not isinstance(tool_input, dict):
            return None, None
        resolved = self._resolve(name, self._tools)
        redact = self._tools[resolved].redact_audit if resolved is not None else None
        if redact is None:
            return _cap_strings(tool_input), None
        try:
            redacted = redact(copy.deepcopy(tool_input))
        except Exception as exc:  # never fall back to the unredacted input
            return None, type(exc).__name__
        if not isinstance(redacted, dict):
            return None, "TypeError"
        return _cap_strings(redacted), None

    async def execute(
        self, name: str, input: Any, ctx: ToolContext, enabled: Iterable[str]
    ) -> tuple[ToolResult, dict[str, Any]]:
        """Run one tool call from the model; never raises for model mistakes.

        Returns the result for the model and audit details: ``tool`` (the resolved
        name or None), ``requested_name``, ``input``, ``status`` (``ok``,
        ``not_available``, ``invalid_input`` or ``error``), ``is_error``,
        ``duration_ms``, plus ``problems`` or ``error`` (an exception class name).
        """
        if not isinstance(ctx, ToolContext):
            raise TypeError("ctx must be a ToolContext")
        started = time.perf_counter()
        resolved = self._resolve(name, _enabled_set(enabled) & self._tools.keys())
        audit_input, redaction_error = self._audit_input(name, input)
        audit: dict[str, Any] = {
            "tool": resolved,
            "requested_name": _shown_name(name),
            "input": audit_input,
        }
        if redaction_error is not None:
            audit["redaction_error"] = redaction_error

        def finish(result: ToolResult, status: str, **extra: Any) -> tuple[ToolResult, dict]:
            audit.update(status=status, is_error=result.is_error, **extra)
            audit["duration_ms"] = round((time.perf_counter() - started) * 1000)
            return result, audit

        if resolved is None:
            text = f"Tool {_shown_name(name)} is not available."
            return finish(ToolResult(text, is_error=True), "not_available")
        problems = _input_problems(input, self._schemas[resolved])
        if problems:
            shown = problems[:_MAX_PROBLEMS]
            if len(problems) > _MAX_PROBLEMS:
                shown.append(f"{len(problems) - _MAX_PROBLEMS} more problems")
            text = f"Invalid input for tool {resolved}: {'; '.join(shown)}."
            return finish(ToolResult(text, is_error=True), "invalid_input", problems=shown)
        try:
            outcome = self._tools[resolved].handler(copy.deepcopy(input), ctx)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if isinstance(outcome, str):
                outcome = ToolResult(outcome)
            if not isinstance(outcome, ToolResult):
                raise TypeError("a tool handler must return a ToolResult or a string")
        except Exception as exc:  # any handler failure becomes an error result
            text = f"Tool {resolved} failed with an internal error."
            return finish(ToolResult(text, is_error=True), "error", error=type(exc).__name__)
        return finish(outcome, "ok")


# --- built-in tools -------------------------------------------------------------------

HANDOFF_TOOL_NAME = "handoff_to_human"
HANDOFF_REASONS = ("customer_asked", "complaint", "unsure", "other")


def _handoff(tool_input: dict[str, Any], ctx: ToolContext) -> str:
    ctx.scope.set_conversation_status(ConversationStatus.HANDOFF)
    ctx.scope.log_audit(
        "handoff",
        {
            "reason": tool_input["reason"],
            "note": _cap_strings(tool_input.get("note")),
            "by": "tool",
        },
    )
    return "Done: a manager now has this conversation. Tell the customer a manager will reply soon."


# Always enabled by the assistant, whatever the tenant's settings say.
HANDOFF_TOOL = Tool(
    name=HANDOFF_TOOL_NAME,
    description=(
        "Hand this conversation to a human manager of the business. Use it when the "
        "customer asks for a person, when they complain, or when you are unsure or "
        "cannot find the answer in your tools or knowledge. After calling it, tell the "
        "customer that a manager will reply soon."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "enum": list(HANDOFF_REASONS),
                "description": "Why a person is needed.",
            },
            "note": {
                "type": "string",
                "description": "One short line for the manager: what the customer needs.",
            },
        },
        "required": ["reason"],
        "additionalProperties": False,
    },
    handler=_handoff,
)


__all__ = [
    "AUDIT_ACTOR",
    "AUDIT_MAX_STRING",
    "AuditRedactor",
    "HANDOFF_REASONS",
    "HANDOFF_TOOL",
    "HANDOFF_TOOL_NAME",
    "RESERVED_FIELDS",
    "SCHEMA_KEYWORDS",
    "TenantScope",
    "Tool",
    "ToolContext",
    "ToolHandler",
    "ToolRegistry",
    "ToolResult",
]
