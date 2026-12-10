"""A tenant's product catalog: the Product type, CSV import and product search.

- :class:`Product`: one product, with its price in tiyin.
- :func:`parse_catalog_csv`: read and check a catalog CSV; :class:`CatalogError` lists
  every problem with its line and column.
- :func:`search`: find the products a customer's words are about (Uzbek Latin and
  Cyrillic, Russian, English), or nothing when the catalog has nothing relevant.
- :func:`load_demo_catalog`: the made-up demo shop catalog shipped with the package.

Import a catalog into storage with ``python -m suniylash_ai.catalog import --tenant
<slug> <file.csv> [--dry-run]`` (see :mod:`suniylash_ai.catalog.cli`).
"""

from importlib.resources import files

from suniylash_ai.catalog.csv_import import (
    COLUMNS,
    REQUIRED_COLUMNS,
    CatalogError,
    CatalogIssue,
    parse_catalog_csv,
)
from suniylash_ai.catalog.matching import (
    DEFAULT_LIMIT,
    MAX_CATALOG_TERMS,
    CatalogTooLarge,
    check_catalog_size,
    search,
)
from suniylash_ai.catalog.products import (
    CURRENCY,
    TIYIN_PER_SOM,
    Product,
    format_som,
    sku_key,
)


def load_demo_catalog() -> list[Product]:
    """The 22 made-up products of the demo shop (``suniylash_ai/demo/catalog.csv``)."""
    text = files("suniylash_ai.demo").joinpath("catalog.csv").read_text("utf-8")
    return parse_catalog_csv(text)


__all__ = [
    "COLUMNS",
    "CURRENCY",
    "DEFAULT_LIMIT",
    "MAX_CATALOG_TERMS",
    "REQUIRED_COLUMNS",
    "TIYIN_PER_SOM",
    "CatalogError",
    "CatalogIssue",
    "CatalogTooLarge",
    "Product",
    "check_catalog_size",
    "format_som",
    "load_demo_catalog",
    "parse_catalog_csv",
    "search",
    "sku_key",
]
