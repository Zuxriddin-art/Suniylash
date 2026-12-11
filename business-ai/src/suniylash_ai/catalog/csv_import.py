"""Reading a shop catalog from CSV text, as a business exports it from a spreadsheet.

Columns (the header row names them; letter case and order do not matter):

==========  ========  ==================================================================
column      required  value
==========  ========  ==================================================================
sku         yes       the product code; unique in the file, ignoring letter case
name        yes       the name customers see, for example ``Oq futbolka (M)``
price_som   yes       whole so'm, digits only (``89000`` or ``89 000``); stored in tiyin
aliases     no        other names, separated by ``;``: ``белая футболка; white t-shirt``
category    no        for example ``Kiyim``
stock       no        how many are left (0 or more); empty when unknown
unit        no        ``dona``, ``juft``, ``kg``, ...
==========  ========  ==================================================================

The delimiter is taken from the header line: a comma, or a semicolon or tab, which
spreadsheets in Russian locales often use. A UTF-8 byte-order mark is ignored and blank
rows are skipped. Bad rows never stop the check: every problem is collected with its
line number and column, and one :class:`CatalogError` lists them all.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from suniylash_ai.catalog.products import (
    FIELD_SEPARATOR,
    MAX_ALIAS_LENGTH,
    MAX_ALIASES,
    MAX_CATEGORY_LENGTH,
    MAX_NAME_LENGTH,
    MAX_PRICE_SOM,
    MAX_SKU_LENGTH,
    MAX_STOCK,
    MAX_UNIT_LENGTH,
    TIYIN_PER_SOM,
    Product,
    clean_sku,
    has_invisible_characters,
    sku_key,
)

COLUMNS = ("sku", "name", "aliases", "category", "price_som", "stock", "unit")
REQUIRED_COLUMNS = ("sku", "name", "price_som")
ALIAS_SEPARATOR = ";"
# Limits on one import file. They bound memory and import time; how fast search is
# depends on the catalog's vocabulary as well (see matching.py).
MAX_CSV_CHARACTERS = 5_000_000
MAX_PRODUCTS = 10_000
_DELIMITERS = (",", ";", "\t")
# Thousands separators a spreadsheet may put into a price: space, no-break space,
# narrow no-break space and thin space.
_GROUP_SPACES_RE = re.compile(r"(?<=\d)[ \u00a0\u202f\u2009](?=\d{3}(?:\D|$))")
_DIGITS_RE = re.compile(r"[0-9]+")
_SHOWN_VALUE = 40
_INVISIBLE_MESSAGE = (
    "contains a line break, tab or invisible character (such as a zero-width space or a "
    "text-direction mark)"
)


@dataclass(frozen=True)
class CatalogIssue:
    """One problem in a catalog file. ``line`` is the line in the file (the header is
    line 1); ``line`` and ``column`` are None when the problem is about the whole file."""

    line: int | None
    column: str | None
    message: str

    def __str__(self) -> str:
        where = []
        if self.line is not None:
            where.append(f"line {self.line}")
        if self.column is not None:
            where.append(self.column)
        return f"{', '.join(where)}: {self.message}" if where else self.message


class CatalogError(ValueError):
    """The catalog file has problems; ``issues`` lists every one, in file order."""

    def __init__(self, issues: Sequence[CatalogIssue]) -> None:
        self.issues: tuple[CatalogIssue, ...] = tuple(issues)
        count = len(self.issues)
        listing = "\n".join(f"- {issue}" for issue in self.issues)
        super().__init__(f"the catalog has {count} problem{'' if count == 1 else 's'}:\n{listing}")


def _shown(value: str) -> str:
    """A cell value, shortened, for an error message."""
    if len(value) > _SHOWN_VALUE:
        value = value[: _SHOWN_VALUE - 3] + "..."
    return repr(value)


def _detect_delimiter(text: str) -> str:
    header = next((line for line in io.StringIO(text) if line.strip()), "")
    counts = {delimiter: header.count(delimiter) for delimiter in _DELIMITERS}
    best = max(_DELIMITERS, key=lambda delimiter: counts[delimiter])  # ties: the comma
    return best if counts[best] else ","


class _Row:
    """One data row being checked; problems go to the shared issue list."""

    def __init__(
        self,
        cells: list[str],
        line: int,
        header: Mapping[str, int],
        issues: list[CatalogIssue],
    ) -> None:
        self.cells = cells
        self.line = line
        self.header = header
        self.width = max(header.values()) + 1
        self.issues = issues
        self.ok = True

    def value(self, column: str) -> str:
        index = self.header.get(column)
        if index is None or index >= len(self.cells):
            return ""
        return self.cells[index].strip()

    def problem(self, column: str | None, message: str) -> None:
        self.issues.append(CatalogIssue(self.line, column, message))
        self.ok = False

    def text(self, column: str, max_length: int, *, required: bool) -> str:
        """A text cell; the columns of this kind all appear in search results."""
        value = self.value(column)
        if required and not value:
            self.problem(column, "is empty")
        elif len(value) > max_length:
            self.problem(column, f"is longer than {max_length} characters")
        elif has_invisible_characters(value):
            self.problem(column, _INVISIBLE_MESSAGE)
        elif FIELD_SEPARATOR in value:
            self.problem(
                column,
                f"contains {FIELD_SEPARATOR!r}, which separates fields in the assistant's "
                "search results; use '/' instead",
            )
        return value

    def whole_number(self, column: str, *, minimum: int, maximum: int, what: str) -> int | None:
        raw = self.value(column)
        digits = _GROUP_SPACES_RE.sub("", raw)
        if not _DIGITS_RE.fullmatch(digits):
            self.problem(column, f"{_shown(raw)} is not {what}")
            return None
        number = int(digits)
        if not minimum <= number <= maximum:
            self.problem(column, f"{_shown(raw)} must be from {minimum} to {maximum}")
            return None
        return number


def _parse_header(cells: list[str], line: int, issues: list[CatalogIssue]) -> dict[str, int]:
    header: dict[str, int] = {}
    for index, cell in enumerate(cells):
        name = cell.strip().lstrip("\ufeff").casefold()
        if not name:
            if any(c.strip() for c in cells[index + 1 :]):
                issues.append(CatalogIssue(line, None, f"column {index + 1} has no name"))
            continue
        if name not in COLUMNS:
            issues.append(
                CatalogIssue(
                    line,
                    None,
                    f"unknown column {_shown(cell.strip())}; the columns are {', '.join(COLUMNS)}",
                )
            )
        elif name in header:
            issues.append(CatalogIssue(line, None, f"column {name} appears twice"))
        else:
            header[name] = index
    for name in REQUIRED_COLUMNS:
        if name not in header:
            issues.append(CatalogIssue(line, None, f"the required column {name} is missing"))
    return header


def _aliases(row: _Row) -> tuple[str, ...]:
    raw = row.value("aliases")
    if has_invisible_characters(raw):
        row.problem("aliases", _INVISIBLE_MESSAGE)
        return ()
    aliases: list[str] = []
    seen: set[str] = set()
    for alias in (part.strip() for part in raw.split(ALIAS_SEPARATOR)):
        if not alias or alias.casefold() in seen:
            continue
        if len(alias) > MAX_ALIAS_LENGTH:
            row.problem("aliases", f"alias {_shown(alias)} is longer than {MAX_ALIAS_LENGTH}")
            return ()
        seen.add(alias.casefold())
        aliases.append(alias)
    if len(aliases) > MAX_ALIASES:
        row.problem("aliases", f"has {len(aliases)} aliases; at most {MAX_ALIASES} are allowed")
        return ()
    return tuple(aliases)


def _parse_row(row: _Row, seen_skus: dict[str, int]) -> Product | None:
    if any(cell.strip() for cell in row.cells[row.width :]):
        row.problem(
            None,
            f"has {len(row.cells)} values but the header has {row.width} columns; "
            "put a value that contains the delimiter in double quotes",
        )
        return None
    sku = clean_sku(row.text("sku", MAX_SKU_LENGTH, required=True))
    if sku:
        key = sku_key(sku)
        first_line = seen_skus.get(key)
        if first_line is not None:
            row.problem("sku", f"{_shown(sku)} is already used on line {first_line}")
        else:
            seen_skus[key] = row.line
    name = row.text("name", MAX_NAME_LENGTH, required=True)
    aliases = _aliases(row)
    category = row.text("category", MAX_CATEGORY_LENGTH, required=False)
    unit = row.text("unit", MAX_UNIT_LENGTH, required=False)
    price_som = None
    if not row.value("price_som"):
        row.problem("price_som", "is empty")
    else:
        price_som = row.whole_number(
            "price_som",
            minimum=1,
            maximum=MAX_PRICE_SOM,
            what="a whole number of so'm (digits only, like 89000)",
        )
    stock = None
    if row.value("stock"):
        stock = row.whole_number(
            "stock",
            minimum=0,
            maximum=MAX_STOCK,
            what="a whole number of 0 or more (leave it empty when unknown)",
        )
    if not row.ok or price_som is None:
        return None
    return Product(
        sku=sku,
        name=name,
        aliases=aliases,
        category=category,
        price_tiyin=price_som * TIYIN_PER_SOM,
        stock=stock,
        unit=unit,
    )


def parse_catalog_csv(text: str) -> list[Product]:
    """The products in a catalog CSV ``text``, in file order.

    Raises :class:`CatalogError` listing every problem (with line numbers and columns)
    if any row is invalid, the header lacks a required column, or there are no
    products. Never returns a partial catalog.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_CSV_CHARACTERS:
        raise CatalogError(
            [CatalogIssue(None, None, f"the file is larger than {MAX_CSV_CHARACTERS} characters")]
        )
    text = text.removeprefix("\ufeff")
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=_detect_delimiter(text), strict=True
    )
    issues: list[CatalogIssue] = []
    products: list[Product] = []
    seen_skus: dict[str, int] = {}
    header: dict[str, int] | None = None
    rows = 0
    last_line = 0
    try:
        for cells in reader:
            line, last_line = last_line + 1, reader.line_num
            if not any(cell.strip() for cell in cells):
                continue
            if header is None:
                header = _parse_header(cells, line, issues)
                if issues:
                    raise CatalogError(issues)
                continue
            rows += 1
            if rows > MAX_PRODUCTS:
                issues.append(
                    CatalogIssue(line, None, f"the file has more than {MAX_PRODUCTS} products")
                )
                break
            product = _parse_row(_Row(cells, line, header, issues), seen_skus)
            if product is not None:
                products.append(product)
    except csv.Error as exc:
        issues.append(CatalogIssue(reader.line_num, None, f"the CSV is broken here ({exc})"))
    if header is None and not issues:
        issues.append(CatalogIssue(None, None, "the file is empty; it needs a header row"))
    elif not products and not issues:
        issues.append(CatalogIssue(None, None, "the file has no product rows"))
    if issues:
        raise CatalogError(issues)
    return products


__all__ = [
    "ALIAS_SEPARATOR",
    "COLUMNS",
    "MAX_CSV_CHARACTERS",
    "MAX_PRODUCTS",
    "REQUIRED_COLUMNS",
    "CatalogError",
    "CatalogIssue",
    "parse_catalog_csv",
]
