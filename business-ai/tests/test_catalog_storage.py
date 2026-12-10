"""Tests for the products table and the repository's catalog methods. Made-up data only."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError

from suniylash_ai.catalog import Product, load_demo_catalog
from suniylash_ai.storage import ImportReport, NotFound, Repository, make_session_factory
from suniylash_ai.storage.models import ProductRow
from suniylash_ai.storage.repo import MAX_SKU_LOOKUP

DEMO = load_demo_catalog()


def item(
    sku: str, name: str = "Mahsulot", price_tiyin: int = 1_000_000, **extra: object
) -> Product:
    return Product(sku=sku, name=name, price_tiyin=price_tiyin, **extra)  # type: ignore[arg-type]


@pytest.fixture
def shop(repo: Repository) -> int:
    repo.create_tenant("decoy-shop", "Decoy Shop")  # so the real id is not 1
    return repo.create_tenant("demo-shop", "Demo Shop")


def count_rows(engine: Engine) -> int:
    with make_session_factory(engine)() as session:
        return session.scalar(select(func.count()).select_from(ProductRow))


def test_products_table_shape(engine: Engine) -> None:
    columns = {c["name"]: c for c in sa_inspect(engine).get_columns("products")}
    assert set(columns) == {
        "id",
        "tenant_id",
        "sku",
        "sku_key",
        "name",
        "aliases",
        "category",
        "price_tiyin",
        "currency",
        "stock",
        "unit",
        "active",
        "updated_at",
    }
    assert columns["stock"]["nullable"] is True
    assert columns["price_tiyin"]["nullable"] is False
    assert "BIGINT" in str(columns["price_tiyin"]["type"]).upper()
    foreign = sa_inspect(engine).get_foreign_keys("products")
    assert [(fk["referred_table"], fk["constrained_columns"]) for fk in foreign] == [
        ("tenants", ["tenant_id"])
    ]


def test_first_import_adds_everything_and_round_trips(repo: Repository, shop: int) -> None:
    report = repo.replace_catalog(shop, DEMO)
    assert report == ImportReport(added=22, updated=0, deactivated=0, unchanged=0)
    assert repo.list_products(shop) == DEMO  # same values, same order


def test_reimport_of_the_same_file_changes_nothing(repo: Repository, shop: int) -> None:
    repo.replace_catalog(shop, DEMO)
    assert repo.replace_catalog(shop, DEMO) == ImportReport(0, 0, 0, unchanged=22)


def test_upsert_by_sku_and_deactivate_missing(repo: Repository, engine: Engine, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1", "Olma"), item("B-1", "Nok"), item("C-1", "Behi")])
    changed = [
        item("a-1", "Olma", price_tiyin=1_200_000, stock=5),  # other letter case: same SKU
        item("C-1", "Behi"),  # unchanged
        item("D-1", "Anor", aliases=("гранат", "pomegranate")),  # new
    ]
    report = repo.replace_catalog(shop, changed)
    assert report == ImportReport(added=1, updated=1, deactivated=1, unchanged=1)
    active = repo.list_products(shop)
    assert [p.sku for p in active] == ["a-1", "C-1", "D-1"]  # stored SKU takes the new spelling
    assert active[0].price_tiyin == 1_200_000 and active[0].stock == 5
    assert active[2].aliases == ("гранат", "pomegranate")
    # B-1 is kept, inactive: past orders still name it. Nothing is ever deleted.
    every = {p.sku: p for p in repo.list_products(shop, active_only=False)}
    assert every["B-1"].active is False
    assert count_rows(engine) == 4


def test_a_returning_sku_is_reactivated(repo: Repository, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1"), item("B-1")])
    repo.replace_catalog(shop, [item("A-1")])
    assert repo.replace_catalog(shop, [item("A-1"), item("B-1")]) == ImportReport(0, 1, 0, 1)
    assert [p.sku for p in repo.list_products(shop)] == ["A-1", "B-1"]


def test_an_empty_catalog_deactivates_everything(repo: Repository, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1"), item("B-1")])
    assert repo.replace_catalog(shop, []) == ImportReport(0, 0, 2, 0)
    assert repo.list_products(shop) == []
    assert repo.replace_catalog(shop, []) == ImportReport(0, 0, 0, 0)  # already inactive


def test_dry_run_reports_and_saves_nothing(repo: Repository, engine: Engine, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1"), item("B-1")])
    before = repo.list_products(shop, active_only=False)
    report = repo.replace_catalog(shop, [item("A-1", price_tiyin=5), item("Z-9")], dry_run=True)
    assert report == ImportReport(added=1, updated=1, deactivated=1, unchanged=0)
    assert repo.list_products(shop, active_only=False) == before
    assert count_rows(engine) == 2


def test_duplicate_skus_in_one_import_are_refused(repo: Repository, shop: int) -> None:
    with pytest.raises(ValueError, match="more than once"):
        repo.replace_catalog(shop, [item("A-1"), item("a-1")])
    assert repo.list_products(shop) == []


@pytest.mark.parametrize("products", ["A-1", [{"sku": "A-1"}], {"A-1": 1}])
def test_replace_catalog_needs_products(repo: Repository, shop: int, products: object) -> None:
    with pytest.raises(TypeError):
        repo.replace_catalog(shop, products)  # type: ignore[arg-type]


def test_unknown_tenant(repo: Repository) -> None:
    with pytest.raises(NotFound):
        repo.replace_catalog(999, [item("A-1")])
    assert repo.list_products(999) == []
    assert repo.get_products(999, ["A-1"]) == {}


def test_database_refuses_two_rows_for_one_sku(engine: Engine, repo: Repository, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1")])
    with make_session_factory(engine)() as session, pytest.raises(IntegrityError):
        session.add(ProductRow(tenant_id=shop, sku="A-1", sku_key="a-1", name="x", price_tiyin=1))
        session.commit()


def test_get_products(repo: Repository, shop: int) -> None:
    repo.replace_catalog(shop, DEMO)
    repo.replace_catalog(shop, [p for p in DEMO if p.sku != "UMBRELLA"])
    found = repo.get_products(shop, ["tshirt-wht-m", "SNEAKER-WHT-42", "UMBRELLA", "NOPE-1"])
    assert set(found) == {"tshirt-wht-m", "SNEAKER-WHT-42", "UMBRELLA"}  # keys as passed
    assert found["tshirt-wht-m"].sku == "TSHIRT-WHT-M"
    assert found["tshirt-wht-m"].price_tiyin == 8_900_000
    assert found["UMBRELLA"].active is False  # inactive products are returned, marked
    assert repo.get_products(shop, []) == {}
    assert repo.get_products(shop, iter(["cap-blk"]))["cap-blk"].sku == "CAP-BLK"


@pytest.mark.parametrize("skus", ["TSHIRT-WHT-M", [1], [None]])
def test_get_products_argument_types(repo: Repository, shop: int, skus: object) -> None:
    with pytest.raises(TypeError):
        repo.get_products(shop, skus)  # type: ignore[arg-type]


def test_get_products_limit(repo: Repository, shop: int) -> None:
    with pytest.raises(ValueError):
        repo.get_products(shop, [f"S-{n}" for n in range(MAX_SKU_LOOKUP + 1)])


def test_tenants_are_isolated(repo: Repository, engine: Engine) -> None:
    mine = repo.create_tenant("shop-a", "Shop A")
    other = repo.create_tenant("shop-b", "Shop B")
    repo.replace_catalog(other, [item("A-1", "Boshqa", price_tiyin=7_700_000), item("B-1")])
    # The same SKU in another tenant is a different product.
    assert repo.replace_catalog(mine, [item("A-1", "Mening")]) == ImportReport(1, 0, 0, 0)
    assert [p.name for p in repo.list_products(mine)] == ["Mening"]
    assert repo.get_products(mine, ["A-1", "B-1"]) == {"A-1": item("A-1", "Mening")}
    # Replacing one tenant's catalog never deactivates another tenant's products.
    repo.replace_catalog(mine, [])
    assert [p.sku for p in repo.list_products(other)] == ["A-1", "B-1"]
    assert repo.list_products(other)[0].price_tiyin == 7_700_000
    assert count_rows(engine) == 3


@pytest.mark.parametrize("bad", [True, "1", 1.0])
@pytest.mark.parametrize(
    "call",
    [
        lambda repo, bad: repo.replace_catalog(bad, []),
        lambda repo, bad: repo.list_products(bad),
        lambda repo, bad: repo.get_products(bad, ["A-1"]),
    ],
)
def test_bad_tenant_ids(repo: Repository, call: Callable[..., object], bad: object) -> None:
    with pytest.raises(TypeError):
        call(repo, bad)


def test_catalog_methods_are_tenant_scoped() -> None:
    for name in ("replace_catalog", "list_products", "get_products"):
        parameters = list(inspect.signature(getattr(Repository, name)).parameters)
        assert parameters[:2] == ["self", "tenant_id"]


def test_updated_rows_keep_their_id_and_order(repo: Repository, engine: Engine, shop: int) -> None:
    repo.replace_catalog(shop, [item("A-1"), item("B-1")])
    with make_session_factory(engine)() as session:
        ids_before = session.scalars(select(ProductRow.id).order_by(ProductRow.id)).all()
    repo.replace_catalog(shop, [replace(item("B-1"), name="Yangi nom"), item("A-1")])
    with make_session_factory(engine)() as session:
        ids_after = session.scalars(select(ProductRow.id).order_by(ProductRow.id)).all()
    assert ids_after == ids_before
    assert [p.sku for p in repo.list_products(shop)] == ["A-1", "B-1"]
