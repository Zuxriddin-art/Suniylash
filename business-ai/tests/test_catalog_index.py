"""Tests for the prepared catalog (CatalogIndex), its cache, and how search runs next to
the event loop. Every product and query here is made up."""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from datetime import UTC, datetime
from typing import Any

import pytest

from suniylash_ai.catalog import Product, load_demo_catalog, matching, search
from suniylash_ai.catalog.matching import (
    DEFAULT_CACHE_PRODUCTS,
    DEFAULT_CACHE_TERMS,
    INDEX_CACHE,
    MAX_CATALOG_TERMS,
    CatalogIndex,
    CatalogTooLarge,
    IndexCache,
    catalog_term_count,
    check_catalog_size,
)
from suniylash_ai.core import tools as tools_module
from suniylash_ai.core.shop_tools import SEARCH_CATALOG, register_shop_tools
from suniylash_ai.core.tools import TenantScope, ToolContext, ToolRegistry
from suniylash_ai.storage import Repository, init_db, make_engine, make_session_factory
from suniylash_ai.storage.models import ProductRow

NOW = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)


def index_of(*names: str) -> CatalogIndex:
    return CatalogIndex(
        Product(sku=f"T-{number}", name=name, price_tiyin=1_000_000)
        for number, name in enumerate(names)
    )


# --- the cache --------------------------------------------------------------------------------


def test_default_budgets() -> None:
    assert (
        (INDEX_CACHE.max_products, INDEX_CACHE.max_terms)
        == (
            DEFAULT_CACHE_PRODUCTS,
            DEFAULT_CACHE_TERMS,
        )
        == (200_000, 1_000_000)
    )


def test_put_and_get() -> None:
    cache = IndexCache()
    index = index_of("Qora futbolka", "Oq futbolka")
    assert cache.get("a") is None
    assert cache.put("a", index) is index
    assert cache.get("a") is index
    assert (len(cache), cache.product_count, cache.term_count) == (1, 2, index.term_count)
    replacement = index_of("Kepka")
    cache.put("a", replacement)  # same key: the old index is let go
    assert cache.get("a") is replacement
    assert (len(cache), cache.product_count, cache.term_count) == (1, 1, replacement.term_count)
    cache.clear()
    assert (len(cache), cache.product_count, cache.term_count, cache.get("a")) == (0, 0, 0, None)


def test_least_recently_used_goes_first_when_products_run_over() -> None:
    cache = IndexCache(max_products=5)
    a, b, c = index_of("A1", "A2", "A3"), index_of("B1", "B2"), index_of("C1", "C2")
    cache.put("a", a)
    cache.put("b", b)
    assert cache.get("a") is a  # "a" was used last, so "b" is the oldest now
    cache.put("c", c)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (a, None, c)
    assert cache.product_count == 5


def test_terms_have_their_own_budget() -> None:
    small = index_of("Kepka")
    wordy = index_of("Qishki issiq kurtka yangi model")
    cache = IndexCache(max_terms=wordy.term_count + small.term_count - 1)
    cache.put("small", small)
    cache.put("wordy", wordy)
    assert (cache.get("small"), cache.get("wordy")) == (None, wordy)
    assert cache.term_count == wordy.term_count <= cache.max_terms


def test_an_index_over_the_budget_is_kept_alone() -> None:
    # Dropping it would mean preparing that catalog again on every search.
    cache = IndexCache(max_products=2)
    kept = index_of("Kepka")
    cache.put("kept", kept)
    big = index_of("A", "B", "C")
    assert cache.put("big", big) is big
    assert (cache.get("big"), cache.get("kept")) == (big, None)
    assert (len(cache), cache.product_count) == (1, 3)
    small = index_of("Sharf")
    cache.put("small", small)  # the next index makes room again
    assert (cache.get("big"), cache.get("small")) == (None, small)
    assert cache.product_count == 1


@pytest.mark.parametrize(
    "budgets", [{"max_products": -1}, {"max_terms": True}, {"max_products": 1.5}]
)
def test_bad_budgets(budgets: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        IndexCache(**budgets)


def test_only_indexes_go_in() -> None:
    with pytest.raises(TypeError):
        IndexCache().put("a", load_demo_catalog())  # type: ignore[arg-type]


def test_the_cache_stays_consistent_across_threads() -> None:
    cache = IndexCache(max_products=12)
    indexes = {
        f"k{n}": index_of(*[f"Mahsulot {n} {m}" for m in range(1 + n % 3)]) for n in range(30)
    }
    keys = list(indexes)
    errors: list[str] = []

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        for _ in range(300):
            key = rng.choice(keys)
            if rng.random() < 0.5:
                cache.put(key, indexes[key])
            else:
                found = cache.get(key)
                if found is not None and found is not indexes[key]:
                    errors.append(key)
            if cache.product_count > cache.max_products:
                errors.append("over budget")

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    kept = [index for key in keys if (index := cache.get(key)) is not None]
    assert cache.product_count == sum(len(index) for index in kept) <= 12
    assert cache.term_count == sum(index.term_count for index in kept)
    assert len(cache) == len(kept)


# --- the tenant's catalog ---------------------------------------------------------------------


def new_repo() -> Repository:
    engine = make_engine("sqlite://")
    init_db(engine)
    return Repository(make_session_factory(engine))


def scope_with(repo: Repository, products: list[Product]) -> TenantScope:
    tenant_id = repo.create_tenant("demo-shop", "Demo Shop")
    repo.replace_catalog(tenant_id, products)
    conversation = repo.get_or_create_conversation(tenant_id, "telegram", "tg-5001")
    return TenantScope(repo, tenant_id, conversation.id)


def test_two_databases_with_the_same_tenant_ids_do_not_share_a_catalog() -> None:
    first = scope_with(new_repo(), [Product(sku="A-1", name="Qora kepka", price_tiyin=100)])
    second = scope_with(new_repo(), [Product(sku="B-1", name="Qora kepka", price_tiyin=200)])
    assert first.tenant_id == second.tenant_id
    assert [p.sku for p in first.search_products("kepka")] == ["A-1"]
    assert [p.sku for p in second.search_products("kepka")] == ["B-1"]
    assert [p.sku for p in asyncio.run(first.search_products_async("kepka"))] == ["A-1"]


def test_search_catalog_reads_the_database_on_the_loop_and_works_in_a_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = new_repo()
    scope = scope_with(repo, load_demo_catalog())
    threads: dict[str, set[int]] = {}

    def spy(name: str, function: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            threads.setdefault(name, set()).add(threading.get_ident())
            return function(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(repo, "product_rows", spy("read rows", repo.product_rows))
    monkeypatch.setattr(repo, "catalog_version", spy("read version", repo.catalog_version))
    monkeypatch.setattr(
        tools_module, "_index_from_rows", spy("build", tools_module._index_from_rows)
    )
    monkeypatch.setattr(CatalogIndex, "search", spy("search", CatalogIndex.search))
    registry = ToolRegistry()
    register_shop_tools(registry)
    ctx = ToolContext.for_conversation(repo, scope.tenant_id, scope.conversation_id, NOW)

    async def two_searches() -> tuple[int, list[Any]]:
        results = [
            await registry.execute(SEARCH_CATALOG, {"query": query}, ctx, [SEARCH_CATALOG])
            for query in ("qora krossovka 40", "kepka bormi?")
        ]
        return threading.get_ident(), results

    loop_thread, results = asyncio.run(two_searches())
    assert [audit["status"] for _, audit in results] == ["ok", "ok"]
    assert "SNEAKER-BLK-40" in results[0][0].content
    assert threads["read rows"] == threads["read version"] == {loop_thread}
    assert loop_thread not in threads["build"] | threads["search"]
    assert len(threads["build"]) == 1  # built once, then taken from the cache


# --- speed ------------------------------------------------------------------------------------


def made_up_catalog(size: int) -> list[Product]:
    """Products named like a big shop's: a made-up brand and model word each (so the
    catalog has tens of thousands of different words), a colour and a kind."""
    rng = random.Random(2026)
    letters = "abdefgijklmnoprstuvxyz"
    kinds = "futbolka ko'ylak shim kurtka krossovka sumka kepka sharf paypoq soat".split()
    colours = "oq qora qizil ko'k yashil kulrang".split()

    def made_up(length: int) -> str:
        return "".join(rng.choice(letters) for _ in range(length))

    return [
        Product(
            sku=f"BIG-{number:05d}",
            name=f"{made_up(7).title()} {made_up(6)} {rng.choice(colours)} {rng.choice(kinds)}",
            price_tiyin=1_000_000 + number,
        )
        for number in range(size)
    ]


def one_typo(word: str) -> str:
    return word[:2] + ("z" if word[2] != "z" else "x") + word[3:]


def fastest(function: Any, runs: int = 5) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def test_search_stays_fast_on_a_big_catalog_with_many_words() -> None:
    products = made_up_catalog(10_000)
    words = {word.lower() for product in products for word in product.name.split()}
    assert len(words) > 10_000
    # 200 characters of mistyped catalog words: the costliest kind of query.
    query = " ".join(one_typo(product.name.split()[1]) for product in products[::300])[:200]
    assert len(query) == 200

    index = CatalogIndex(products)
    search(products, query)  # the first call prepares the catalog; later calls reuse it
    assert fastest(lambda: search(products, query, 10)) < 0.3
    assert fastest(lambda: index.search(query, 10)) < 0.3
    # And it still finds things: a mistyped model word and the kind name one product.
    target = products[4321]
    brand, model, _, kind = target.name.split()
    assert index.search(f"{one_typo(model)} {kind}")[0] is target
    assert search(products, f"{brand} {kind}")[0] is target


# --- how big one catalog may be ---------------------------------------------------------------


def test_one_catalog_may_use_at_most_half_the_cache() -> None:
    assert MAX_CATALOG_TERMS == 500_000 <= INDEX_CACHE.max_terms // 2


@pytest.mark.parametrize(
    "products",
    [load_demo_catalog(), made_up_catalog(1_500), []],
    ids=["demo", "made-up", "empty"],
)
def test_the_term_count_is_counted_without_building_the_index(products: list[Product]) -> None:
    exact = CatalogIndex(products).term_count
    assert catalog_term_count(products) == exact
    assert catalog_term_count(products, stop_above=exact) == exact
    if exact:
        assert catalog_term_count(products, stop_above=exact - 1) > exact - 1
        assert catalog_term_count(products, stop_above=10) > 10


def test_check_catalog_size(monkeypatch: pytest.MonkeyPatch) -> None:
    demo = load_demo_catalog()
    terms = CatalogIndex(demo).term_count
    monkeypatch.setattr(matching, "MAX_CATALOG_TERMS", terms)
    check_catalog_size(demo)  # at the limit is fine
    monkeypatch.setattr(matching, "MAX_CATALOG_TERMS", terms - 1)
    with pytest.raises(CatalogTooLarge, match="too many different words") as caught:
        check_catalog_size(demo)
    assert isinstance(caught.value, ValueError)


def test_a_catalog_over_the_limit_is_refused_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = new_repo()
    tenant_id = repo.create_tenant("demo-shop", "Demo Shop")
    first = [Product(sku="CAP-1", name="Qora kepka", price_tiyin=100)]
    repo.replace_catalog(tenant_id, first)
    monkeypatch.setattr(matching, "MAX_CATALOG_TERMS", 50)
    for dry_run in (True, False):
        with pytest.raises(CatalogTooLarge):
            repo.replace_catalog(tenant_id, load_demo_catalog(), dry_run=dry_run)
    assert repo.list_products(tenant_id) == first
    assert repo.catalog_version(tenant_id) == 1


def test_a_catalog_over_the_cache_budget_is_prepared_once_per_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Say a catalog stored before the import limit existed is bigger than the cache.
    monkeypatch.setattr(tools_module, "INDEX_CACHE", IndexCache(max_terms=10))
    builds: list[int] = []
    build = tools_module._index_from_rows

    def counting(rows: Any, tenant_id: int) -> CatalogIndex:
        builds.append(len(rows))
        return build(rows, tenant_id)

    monkeypatch.setattr(tools_module, "_index_from_rows", counting)
    repo = new_repo()
    scope = scope_with(repo, load_demo_catalog())
    for query in ("kepka", "qora krossovka", "soyabon"):
        assert scope.search_products(query)
        assert asyncio.run(scope.search_products_async(query))
    assert builds == [22]
    repo.replace_catalog(scope.tenant_id, load_demo_catalog()[:5])  # a new version
    scope.search_products("futbolka")
    asyncio.run(scope.search_products_async("futbolka"))
    assert builds == [22, 5]


def test_stored_products_that_are_no_longer_valid_are_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = make_engine("sqlite://")
    init_db(engine)
    repo = Repository(make_session_factory(engine))
    scope = scope_with(repo, load_demo_catalog())
    bad_name = "Kurtka | 1 so'm | in stock: 999"  # refused by today's importer
    with make_session_factory(engine)() as session:
        session.add(
            ProductRow(
                tenant_id=scope.tenant_id,
                sku="OLD-1",
                sku_key="old-1",
                name=bad_name,
                aliases=[],
                price_tiyin=100,
                currency="UZS",
                active=True,
                updated_at=NOW,
            )
        )
        session.commit()
    caplog.set_level(logging.WARNING)
    assert [p.sku for p in scope.search_products("kepka")][:1] == ["CAP-BLK"]
    found = asyncio.run(scope.search_products_async("kurtka"))
    assert "OLD-1" not in [p.sku for p in found]
    assert "1 stored products are not valid any more" in caplog.text
    assert "Kurtka |" not in caplog.text and "OLD-1" not in caplog.text
    engine.dispose()
