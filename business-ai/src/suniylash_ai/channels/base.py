"""The contract between channel adapters and the assistant.

A channel (Telegram, Instagram, web widget, ...) turns each incoming customer message
into a channel-neutral :class:`~suniylash_ai.core.message.Message` and passes it to a
:data:`ReplyHandler`. The channel then sends the returned text back to the same customer
on the same channel.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from suniylash_ai.core.message import Message

ReplyHandler = Callable[[Message], Awaitable[str | None]]
"""Async function a channel calls once for each customer message.

- It receives a :class:`Message` with ``role=CUSTOMER``, the channel set, and
  channel-specific details in ``meta``. ``meta`` may hold names and usernames, so it
  must never be logged.
- It returns the reply text. The channel sends it as plain text (never HTML or
  Markdown) and splits it if it is longer than the channel allows.
- It returns ``None`` to send nothing, for example while a human operator has the chat.
  A blank string is treated the same way, because channels reject empty messages.
- Within one chat, a channel calls it for one message at a time, in the order the
  messages arrived, so a reply never overtakes the answer to an earlier message.
- If it raises, the channel logs only the error type and sends nothing. A handler that
  wants the customer to get an answer even on errors must catch them itself and return
  a fallback text.
- A channel may stop a handler that runs too long (Telegram: after 120 seconds) and
  send nothing, so that one stuck call cannot hold up the chat's later messages.
"""
