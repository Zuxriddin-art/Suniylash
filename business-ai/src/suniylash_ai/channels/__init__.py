"""Channel adapters: turn each channel's updates into one Message type and send replies.

Adapters live in their own modules (``channels.telegram``, ...) and are imported from
there, so importing this package does not load any channel's client library.
"""

from suniylash_ai.channels.base import ReplyHandler

__all__ = ["ReplyHandler"]
