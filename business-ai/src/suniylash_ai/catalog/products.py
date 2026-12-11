"""The product type of a shop catalog, SKU keys and price formatting (stdlib only).

Prices are whole numbers in tiyin (1 so'm = 100 tiyin), like order amounts in storage,
so no float ever touches money. Only so'm (UZS) for now. A :class:`Product` checks its
own fields, so a product that exists is always valid, whether it came from a CSV file or
from the database. Its texts never hold line breaks, tabs, invisible characters
(zero-width spaces, text-direction marks) or, in the fields the assistant shows in
search results, the ``|`` that separates those fields.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CURRENCY = "UZS"
TIYIN_PER_SOM = 100

MAX_SKU_LENGTH = 64
MAX_NAME_LENGTH = 255
MAX_ALIAS_LENGTH = 255
MAX_ALIASES = 30
MAX_CATEGORY_LENGTH = 255
MAX_UNIT_LENGTH = 32
# 5 billion so'm per item: an order of 20 products x 100 items at this price is exactly
# the orders table's MAX_TOTAL_AMOUNT (10**15 tiyin), so no valid order can exceed it.
MAX_PRICE_SOM = 5 * 10**9
MAX_PRICE_TIYIN = MAX_PRICE_SOM * TIYIN_PER_SOM
MAX_STOCK = 10**9
# The separator of fields in search results: not allowed in the fields shown there.
FIELD_SEPARATOR = "|"
# Unicode categories that are invisible or break lines: control (Cc), format (Cf: zero-
# width characters, text-direction marks, soft hyphen) and line/paragraph separators.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})
# Dash look-alikes that phones and office programs put into codes such as "TSHIRT-WHT-M".
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_SPACES_RE = re.compile(r"\s+")


def sku_key(sku: str) -> str:
    """The form SKUs are compared in: letter case, dash variants, repeated spaces and
    invisible characters do not matter, so "tshirt-wht-m" and "TSHIRT-WHT-M" typed with
    en dashes or a zero-width space name the same product."""
    if not isinstance(sku, str):
        raise TypeError("sku must be a string")
    visible = "".join(char for char in sku if not _is_invisible(char))
    return _SPACES_RE.sub(" ", visible.translate(_DASHES)).strip().casefold()


def clean_sku(sku: str) -> str:
    """``sku`` with surrounding spaces removed and inner runs of spaces made single."""
    return _SPACES_RE.sub(" ", sku).strip()


def _is_invisible(char: str) -> bool:
    return unicodedata.category(char) in _INVISIBLE_CATEGORIES


def has_invisible_characters(text: str) -> bool:
    """True if ``text`` holds a line break, tab, other control character, zero-width
    character, text-direction mark or line/paragraph separator (U+2028, U+2029)."""
    return any(_is_invisible(char) for char in text)


def format_som(amount_tiyin: int) -> str:
    """An amount in tiyin as customers read it: ``8900000`` -> ``"89 000 so'm"``.

    Thousands are grouped with spaces; tiyin, if any, follow a comma ("1 500,50 so'm").
    """
    if not isinstance(amount_tiyin, int) or isinstance(amount_tiyin, bool):
        raise TypeError("amount_tiyin must be an int")
    if amount_tiyin < 0:
        raise ValueError("amount_tiyin must not be negative")
    # Integers only: so'm and tiyin are split with divmod, never through a float.
    som, tiyin = divmod(amount_tiyin, TIYIN_PER_SOM)
    text = f"{som:,}".replace(",", " ")
    if tiyin:
        text += f",{tiyin:02d}"
    return f"{text} so'm"


def _text(name: str, value: object, max_length: int, *, required: bool, shown: bool = True) -> str:
    """Check one text field. ``shown`` fields appear in search results, so they may not
    contain the ``|`` that separates the fields there."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if has_invisible_characters(value):
        raise ValueError(
            f"{name} must not contain line breaks, tabs, control or invisible characters"
        )
    if value != value.strip():
        raise ValueError(f"{name} must not start or end with spaces")
    if required and not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > max_length:
        raise ValueError(f"{name} must be at most {max_length} characters")
    if shown and FIELD_SEPARATOR in value:
        raise ValueError(f"{name} must not contain {FIELD_SEPARATOR!r}")
    return value


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, kw_only=True)
class Product:
    """One product of a tenant's catalog. Construct with keyword arguments.

    ``price_tiyin`` is the price of one ``unit`` (dona, juft, kg, ...) in tiyin, and
    ``currency`` is always UZS for now.
    ``stock`` is how many are left, or None when unknown. ``aliases`` are other names
    customers use (other languages, synonyms); a list is stored as a tuple. Inactive
    products stay in storage, because past orders name their SKUs, but are not sold.
    """

    sku: str
    name: str
    aliases: tuple[str, ...] = ()
    category: str = ""
    price_tiyin: int
    currency: str = CURRENCY
    stock: int | None = None
    unit: str = ""
    active: bool = True

    def __post_init__(self) -> None:
        sku = _text("sku", self.sku, MAX_SKU_LENGTH, required=True)
        if clean_sku(sku) != sku:
            raise ValueError("sku must not contain repeated spaces")
        _text("name", self.name, MAX_NAME_LENGTH, required=True)
        if isinstance(self.aliases, str) or not isinstance(self.aliases, tuple | list):
            raise TypeError("aliases must be a tuple of strings")
        aliases = tuple(self.aliases)
        if len(aliases) > MAX_ALIASES:
            raise ValueError(f"a product can have at most {MAX_ALIASES} aliases")
        for alias in aliases:
            _text("alias", alias, MAX_ALIAS_LENGTH, required=True, shown=False)
        object.__setattr__(self, "aliases", aliases)
        _text("category", self.category, MAX_CATEGORY_LENGTH, required=False)
        _text("unit", self.unit, MAX_UNIT_LENGTH, required=False)
        if not _is_int(self.price_tiyin) or not 0 < self.price_tiyin <= MAX_PRICE_TIYIN:
            raise ValueError(f"price_tiyin must be an integer from 1 to {MAX_PRICE_TIYIN}")
        if self.currency != CURRENCY:
            raise ValueError(f"currency must be {CURRENCY}: other currencies are not supported yet")
        if self.stock is not None and (not _is_int(self.stock) or not 0 <= self.stock <= MAX_STOCK):
            raise ValueError(f"stock must be None or an integer from 0 to {MAX_STOCK}")
        if not isinstance(self.active, bool):
            raise TypeError("active must be a bool")

    @property
    def key(self) -> str:
        """This product's :func:`sku_key`."""
        return sku_key(self.sku)


__all__ = [
    "CURRENCY",
    "FIELD_SEPARATOR",
    "MAX_ALIASES",
    "MAX_ALIAS_LENGTH",
    "MAX_CATEGORY_LENGTH",
    "MAX_NAME_LENGTH",
    "MAX_PRICE_SOM",
    "MAX_PRICE_TIYIN",
    "MAX_SKU_LENGTH",
    "MAX_STOCK",
    "MAX_UNIT_LENGTH",
    "TIYIN_PER_SOM",
    "Product",
    "clean_sku",
    "format_som",
    "has_invisible_characters",
    "sku_key",
]
