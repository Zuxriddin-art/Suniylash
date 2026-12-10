"""The product type of a shop catalog, SKU keys and price formatting (stdlib only).

Prices are whole numbers in tiyin (1 so'm = 100 tiyin), like order amounts in storage,
so no float ever touches money. A :class:`Product` checks its own fields, so a product
that exists is always valid, whether it came from a CSV file or from the database.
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
# 10 billion so'm per item. 100 items of 20 products then stay within the orders table's
# MAX_TOTAL_AMOUNT (10**15 tiyin).
MAX_PRICE_SOM = 10**10
MAX_PRICE_TIYIN = MAX_PRICE_SOM * TIYIN_PER_SOM
MAX_STOCK = 10**9

_CURRENCY_RE = re.compile(r"[A-Z]{3}")
# Dash look-alikes that phones and office programs put into codes such as "TSHIRT-WHT-M".
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_SPACES_RE = re.compile(r"\s+")


def sku_key(sku: str) -> str:
    """The form SKUs are compared in: letter case, dash variants and repeated spaces do
    not matter, so "tshirt-wht-m" and "TSHIRT-WHT-M" typed with en dashes name the same product."""
    if not isinstance(sku, str):
        raise TypeError("sku must be a string")
    return _SPACES_RE.sub(" ", sku.translate(_DASHES)).strip().casefold()


def clean_sku(sku: str) -> str:
    """``sku`` with surrounding spaces removed and inner runs of spaces made single."""
    return _SPACES_RE.sub(" ", sku).strip()


def has_control_characters(text: str) -> bool:
    """True if ``text`` holds a line break, tab or other control character."""
    return any(unicodedata.category(char) == "Cc" for char in text)


def format_som(amount_tiyin: int) -> str:
    """An amount in tiyin as customers read it: ``8900000`` -> ``"89 000 so'm"``.

    Thousands are grouped with spaces; tiyin, if any, follow a comma ("1 500,50 so'm").
    """
    if not isinstance(amount_tiyin, int) or isinstance(amount_tiyin, bool):
        raise TypeError("amount_tiyin must be an int")
    if amount_tiyin < 0:
        raise ValueError("amount_tiyin must not be negative")
    som, tiyin = divmod(amount_tiyin, TIYIN_PER_SOM)
    text = f"{som:,}".replace(",", " ")
    if tiyin:
        text += f",{tiyin:02d}"
    return f"{text} so'm"


def _text(name: str, value: object, max_length: int, *, required: bool) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if value != value.strip():
        raise ValueError(f"{name} must not start or end with spaces")
    if required and not value:
        raise ValueError(f"{name} must not be empty")
    if len(value) > max_length:
        raise ValueError(f"{name} must be at most {max_length} characters")
    if has_control_characters(value):
        raise ValueError(f"{name} must not contain line breaks, tabs or control characters")
    return value


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, kw_only=True)
class Product:
    """One product of a tenant's catalog. Construct with keyword arguments.

    ``price_tiyin`` is the price of one ``unit`` (dona, juft, kg, ...) in tiyin.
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
            _text("alias", alias, MAX_ALIAS_LENGTH, required=True)
        object.__setattr__(self, "aliases", aliases)
        _text("category", self.category, MAX_CATEGORY_LENGTH, required=False)
        _text("unit", self.unit, MAX_UNIT_LENGTH, required=False)
        if not _is_int(self.price_tiyin) or not 0 < self.price_tiyin <= MAX_PRICE_TIYIN:
            raise ValueError(f"price_tiyin must be an integer from 1 to {MAX_PRICE_TIYIN}")
        if not isinstance(self.currency, str) or not _CURRENCY_RE.fullmatch(self.currency):
            raise ValueError("currency must be a 3-letter upper-case code such as UZS")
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
    "has_control_characters",
    "sku_key",
]
