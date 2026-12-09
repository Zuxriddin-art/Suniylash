"""Small shared argument checks used by core types and storage."""

from __future__ import annotations


def require_id(name: str, value: object) -> int:
    """Return ``value`` if it is an int id; raise ``TypeError`` otherwise.

    ``bool`` is a subclass of ``int``, so it is rejected explicitly: ``True`` must never
    be taken as id 1. Strings and floats such as ``"1"`` or ``1.0`` are rejected too.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int")
    return value
