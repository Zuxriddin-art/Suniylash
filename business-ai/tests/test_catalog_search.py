"""Tests for catalog search. Queries are made up, written the way customers type them.

The demo catalog is the shared made-up shop (22 products). These are unit tests of the
method; the held-out search eval in ``evals/`` is written separately and is not used
here.
"""

from __future__ import annotations

import pytest

from suniylash_ai.catalog import Product, load_demo_catalog, parse_catalog_csv, search

DEMO = load_demo_catalog()


def skus(query: str, limit: int = 5, products: list[Product] = DEMO) -> list[str]:
    return [product.sku for product in search(products, query, limit)]


def top(query: str) -> str | None:
    found = skus(query)
    return found[0] if found else None


# --- the best match, per language ------------------------------------------------------------

UZBEK_LATIN = [
    ("oq futbolka bormi?", "TSHIRT-WHT-M"),
    ("Qora futbolka L razmer qancha", "TSHIRT-BLK-L"),
    ("ko'k jinsi shim narxi", "JEANS-BLU-32"),
    ("qizil ko'ylak S", "DRESS-RED-S"),
    ("erkaklar ko'ylagi 40", "SHIRT-WHT-40"),
    ("kulrang xudi bormi", "HOODIE-GRY-M"),
    ("qishki kurtkalaringiz bormi?", "JACKET-WIN-L"),
    ("sport kostyumi M", "TRACKSUIT-M"),
    ("jigarrang etik 41", "BOOTS-BRN-41"),
    ("uy shippagi bormi", "SLIPPERS-38"),
    ("paypoqlar qanchadan", "SOCKS-PACK5"),
    ("bolamga maktab sumkasi kerak", "BAG-SCHOOL"),
    ("jun sharfingiz necha pul", "SCARF-WOOL"),
    ("charm kamar sotasizmi", "BELT-LTH"),
    ("qishki qo'lqop", "GLOVES-WIN"),
    ("soyabon kerak edi", "UMBRELLA"),
    ("sovg'a kartasi narxi", "GIFT-CARD-100"),
]
UZBEK_CYRILLIC = [
    ("оқ футболка борми?", "TSHIRT-WHT-M"),
    ("қора кроссовка 40", "SNEAKER-BLK-40"),
    ("кўк жинси шим нархи қанча", "JEANS-BLU-32"),
    ("қизил кўйлак", "DRESS-RED-S"),
    ("кулранг худи", "HOODIE-GRY-M"),
    ("қишки куртка", "JACKET-WIN-L"),
    ("пижама борми", "PAJAMA-L"),
    ("уй шиппаги", "SLIPPERS-38"),
    ("мактаб сумкаси", "BAG-SCHOOL"),
    ("чарм камар", "BELT-LTH"),
    ("соябон", "UMBRELLA"),
    ("совға картаси", "GIFT-CARD-100"),
    # Typed on a Russian keyboard, without қ ў ғ ҳ.
    ("кора кепка борми", "CAP-BLK"),
    ("кулкоп", "GLOVES-WIN"),
]
RUSSIAN = [
    ("белая футболка есть?", "TSHIRT-WHT-M"),
    ("Сколько стоят черные кроссовки?", "SNEAKER-BLK-40"),
    ("синие джинсы 32 размер", "JEANS-BLU-32"),
    ("красное платье", "DRESS-RED-S"),
    ("белую мужскую рубашку", "SHIRT-WHT-40"),
    ("есть серое худи М?", "HOODIE-GRY-M"),
    ("зимнюю куртку L", "JACKET-WIN-L"),
    ("спортивный костюм есть?", "TRACKSUIT-M"),
    ("коричневые ботинки 41", "BOOTS-BRN-41"),
    ("домашние тапочки", "SLIPPERS-38"),
    ("носков нужно пять пар", "SOCKS-PACK5"),
    ("школьный рюкзак", "BAG-SCHOOL"),
    ("мне нужен кожаный ремень", "BELT-LTH"),
    ("покажите зимние перчатки", "GLOVES-WIN"),
    ("почём зонтик?", "UMBRELLA"),
    ("подарочная карта", "GIFT-CARD-100"),
]
RUSSIAN_IN_LATIN = [
    ("krossovki chernye", "SNEAKER-BLK-40"),
    ("dzhinsy est?", "JEANS-BLU-32"),
    ("skolko stoit zimnyaya kurtka", "JACKET-WIN-L"),
    ("plat'e krasnoe", "DRESS-RED-S"),
    ("pizhamu hochu", "PAJAMA-L"),
    ("khudi seroe", "HOODIE-GRY-M"),
    ("perchatki zimnie", "GLOVES-WIN"),
    ("kozhanyy remen", "BELT-LTH"),
]
ENGLISH = [
    ("do you have white sneakers size 42?", "SNEAKER-WHT-42"),
    ("how much is the grey hoodie", "HOODIE-GRY-M"),
    ("blue jeans", "JEANS-BLU-32"),
    ("red dress size S please", "DRESS-RED-S"),
    ("Hi, do you have the winter jacket in L?", "JACKET-WIN-L"),
    ("I need a leather belt", "BELT-LTH"),
    ("is the wool scarf available?", "SCARF-WOOL"),
    ("any kids t-shirts?", "KIDS-TSHIRT-110"),
    ("school backpack price", "BAG-SCHOOL"),
    ("brown boots", "BOOTS-BRN-41"),
    ("umbrella", "UMBRELLA"),
    ("gift card", "GIFT-CARD-100"),
]
MIXED = [
    ("salom, futbolka есть?", "TSHIRT-WHT-M"),
    ("krossovka 42 размер", "SNEAKER-WHT-42"),
    ("белая futbolka bormi", "TSHIRT-WHT-M"),
    ("jinsi narxi сколько", "JEANS-BLU-32"),
]


@pytest.mark.parametrize(
    ("query", "expected"),
    UZBEK_LATIN + UZBEK_CYRILLIC + RUSSIAN + RUSSIAN_IN_LATIN + ENGLISH + MIXED,
)
def test_best_match(query: str, expected: str) -> None:
    assert top(query) == expected


def test_there_are_many_queries_in_every_language() -> None:
    assert len(UZBEK_LATIN) >= 10 and len(UZBEK_CYRILLIC) >= 10
    assert len(RUSSIAN) + len(RUSSIAN_IN_LATIN) >= 10 and len(ENGLISH) >= 10


# --- spelling ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "ko'ylak",
        "ko\u2018ylak",
        "ko\u02bbylak",
        "ko\u2019ylak",
        "ko`ylak",
        "koylak",
        "кўйлак",
        "куйлак",
    ],
)
def test_apostrophe_variants_and_both_scripts(query: str) -> None:
    assert skus(query) == ["DRESS-RED-S", "SHIRT-WHT-40"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("qora", "черная"),  # Latin -> the Cyrillic alias and the Latin name
        ("қора", "Qora"),
        ("qo'lqop", "перчатки"),
        ("қўлқоп", "Qishki qo'lqop"),
        ("qolqop", "Qishki qo'lqop"),
    ],
)
def test_latin_and_cyrillic_meet(query: str, expected: str) -> None:
    found = search(DEMO, query)
    assert found
    assert any(expected in p.name or any(expected in a for a in p.aliases) for p in found)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("krosovka", "SNEAKER-WHT-42"),  # a letter missing
        ("krasovka", "SNEAKER-WHT-42"),  # a wrong vowel
        ("krossofka", "SNEAKER-WHT-42"),
        ("futbolak", "TSHIRT-WHT-M"),  # two letters swapped
        ("kurtak", "JACKET-WIN-L"),
        ("sneackers", "SNEAKER-WHT-42"),
        ("umbrela", "UMBRELLA"),
        ("pijamma", "PAJAMA-L"),
        ("futbokalar", "TSHIRT-WHT-M"),  # a typo and a suffix
        ("hoody", "HOODIE-GRY-M"),
        ("jinsy", "JEANS-BLU-32"),
        ("hudi", "HOODIE-GRY-M"),  # h and x
    ],
)
def test_small_typos(query: str, expected: str) -> None:
    assert top(query) == expected


TV = [Product(sku="TV-1", name="Televizor", price_tiyin=100)]


@pytest.mark.parametrize(
    ("query", "found"),
    [
        # Every kind of one typo is found.
        ("televizir", True),  # a wrong letter
        ("televzor", True),  # a missing letter
        ("televitzor", True),  # an extra letter
        ("televzior", True),  # two letters swapped
        # Two typos (words of seven letters or more): two extra letters, or an extra
        # letter and a wrong or missing one ...
        ("tealevizoar", True),
        ("tealevizar", True),
        ("tealevzor", True),
        # ... but not two wrong or missing letters (see step 4 of the method).
        ("tilevizar", False),
        ("tilevzor", False),
        ("tlevzor", False),
    ],
)
def test_typo_coverage_is_as_documented(query: str, found: bool) -> None:
    assert (skus(query, products=TV) == ["TV-1"]) is found


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("futbolkalar", "TSHIRT-WHT-M"),
        ("futbolkami?", "TSHIRT-WHT-M"),
        ("kurtkangiz bormi", "JACKET-WIN-L"),
        ("sumkalaringiz", "BAG-SCHOOL"),
        ("poyabzallar", "SNEAKER-WHT-42"),
        ("shippak", "SLIPPERS-38"),  # the name says "shippagi"
        ("uyda kiyishga shippak", "SLIPPERS-38"),
        ("футболку", "TSHIRT-WHT-M"),
        ("кроссовок", "SNEAKER-WHT-42"),
        ("перчаток", "GLOVES-WIN"),
        ("кепку", "CAP-BLK"),
        ("sneaker", "SNEAKER-WHT-42"),
    ],
)
def test_word_endings(query: str, expected: str) -> None:
    assert top(query) == expected


# --- sizes, filler and ranking ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("krossovka 42", ["SNEAKER-WHT-42", "SNEAKER-BLK-40"]),
        ("krossovka 40", ["SNEAKER-BLK-40", "SNEAKER-WHT-42"]),
        ("42-razmer krossovka", ["SNEAKER-WHT-42", "SNEAKER-BLK-40"]),
        ("кроссовки 40 размера", ["SNEAKER-BLK-40", "SNEAKER-WHT-42"]),
        ("42", ["SNEAKER-WHT-42"]),
        ("40 razmer bormi", ["SHIRT-WHT-40", "SNEAKER-BLK-40"]),
        ("M", ["TSHIRT-WHT-M", "HOODIE-GRY-M", "TRACKSUIT-M"]),
        ("размер L", ["JACKET-WIN-L", "PAJAMA-L", "TSHIRT-BLK-L"]),  # out of stock last
        ("bolalar futbolkasi 110", ["KIDS-TSHIRT-110", "TSHIRT-WHT-M", "TSHIRT-BLK-L"]),
    ],
)
def test_sizes(query: str, expected: list[str]) -> None:
    assert skus(query) == expected


def test_a_size_ranks_but_does_not_replace_the_product() -> None:
    # A black pair exists only in 40, a pair in 42 only in white: both are shown, and the
    # colour the customer named comes first.
    assert skus("qora krossovka 42") == ["SNEAKER-BLK-40", "SNEAKER-WHT-42"]
    assert skus("futbolka M")[0] == "TSHIRT-WHT-M"
    assert skus("L razmer kurtka") == ["JACKET-WIN-L"]


@pytest.mark.parametrize(
    "query",
    [
        "Assalomu alaykum aka, qishki kurtkalaringiz bormi? L razmer kerak",
        "Здравствуйте! Есть ли у вас зимняя куртка размера L?",
        "Hi, how much does the winter jacket cost? Do you have it in L?",
        "zdravstvuyte, est' zimnyaya kurtka?",
    ],
)
def test_filler_words_are_ignored(query: str) -> None:
    assert skus(query) == ["JACKET-WIN-L"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("2 ta qora futbolka", "TSHIRT-BLK-L"),  # "2 ta" is a quantity, not size 2
        ("3 dona kepka", "CAP-BLK"),
        ("100 ming so'mlik sovg'a kartasi", "GIFT-CARD-100"),  # a price, not a size
    ],
)
def test_quantities_and_prices_are_not_sizes(query: str, expected: str) -> None:
    assert top(query) == expected


def test_more_query_words_matched_ranks_higher() -> None:
    assert skus("qora futbolka") == ["TSHIRT-BLK-L", "TSHIRT-WHT-M", "KIDS-TSHIRT-110"]
    assert skus("oq ko'ylak") == ["SHIRT-WHT-40", "DRESS-RED-S"]
    assert skus("qizil ko'ylak") == ["DRESS-RED-S", "SHIRT-WHT-40"]
    assert skus("kids t-shirt")[0] == "KIDS-TSHIRT-110"


def test_a_word_the_catalog_has_is_not_taken_for_a_typo() -> None:
    # "t-shirt" and "shirt" are one letter apart but different products.
    assert skus("white t-shirt") == ["TSHIRT-WHT-M", "KIDS-TSHIRT-110", "TSHIRT-BLK-L"]
    assert skus("t shirt") == ["TSHIRT-WHT-M", "KIDS-TSHIRT-110", "TSHIRT-BLK-L"]
    assert skus("shirt") == ["SHIRT-WHT-40"]
    assert skus("рубашка") == ["SHIRT-WHT-40"]


def test_out_of_stock_comes_after_an_equal_match() -> None:
    # All three are a "futbolka"; the black one has 0 in stock, so it comes last.
    assert skus("futbolka") == ["TSHIRT-WHT-M", "KIDS-TSHIRT-110", "TSHIRT-BLK-L"]
    # Stock never beats relevance: the black T-shirt is still first for "qora".
    assert skus("qora futbolka")[0] == "TSHIRT-BLK-L"


def test_category_words_in_any_language() -> None:
    footwear = ["SNEAKER-WHT-42", "SNEAKER-BLK-40", "BOOTS-BRN-41", "SLIPPERS-38"]
    assert skus("poyabzal") == footwear
    assert skus("обувь есть?") == footwear
    assert skus("shoes") == footwear
    assert len(skus("kiyim", limit=20)) == 9  # every product in the Kiyim category
    assert skus("одежда", limit=20) == skus("kiyim", limit=20)


def test_sku_in_the_query_comes_first() -> None:
    assert skus("TSHIRT-WHT-M") == ["TSHIRT-WHT-M"]
    assert skus("sneaker-wht-42 bormi?")[0] == "SNEAKER-WHT-42"
    assert skus("tshirt wht m")[0] == "TSHIRT-WHT-M"


# --- nothing relevant ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "telefon",
        "telefon bormi?",
        "iPhone 15",
        "iPhone 15 Pro Max narxi qancha",
        "ноутбук",
        "ноутбук есть?",
        "noutbuk",
        "Samsung telefon qora rangda",
        "do you sell laptops?",
        "televizor",
        "muzlatkich bormi",
        "non bormi",
        "kitob",
        "velosiped",
        "qora telefon",  # a colour alone does not make a black T-shirt relevant
        "yashil telefon",
        "белый ноутбук",
        "futbol",  # football, not futbolka
        "futbol to'pi",
        "qurt",
        "платок",
        "narxi qancha?",
        "bormi",
        "есть?",
        "",
        "   ",
        "?!",
    ],
)
def test_nothing_relevant_gives_an_empty_list(query: str) -> None:
    assert search(DEMO, query) == []


def test_unknown_colour_still_finds_the_product_type() -> None:
    # Green T-shirts are not sold, but the customer should see the T-shirts there are.
    assert skus("yashil futbolka") == ["TSHIRT-WHT-M", "KIDS-TSHIRT-110", "TSHIRT-BLK-L"]


# --- other catalogs ---------------------------------------------------------------------------

BAKERY = parse_catalog_csv(
    "sku,name,aliases,category,price_som,stock,unit\n"
    "NON-PATIR,Patir non,лепёшка; flatbread,Non,6000,40,dona\n"
    "NON-OBI,Obi non,обычная лепёшка; round bread,Non,4000,,dona\n"
    "SOMSA-GOSHT,Go'shtli somsa,самса с мясом; meat samsa,Pishiriq,8000,25,dona\n"
    "TORT-SHOK,Shokoladli tort,шоколадный торт; chocolate cake,Tort,180000,2,dona\n"
    "CHOY-KOK,Ko'k choy,зелёный чай; green tea,Ichimlik,3000,,piyola\n"
)
RUSSIAN_NAMES = parse_catalog_csv(
    "sku,name,aliases,price_som\n"
    "ТЕЛ-001,Чехол для телефона,telefon g'ilofi; phone case,45000\n"
    "КАБ-002,Кабель USB-C,kabel; usb cable,30000\n"
    "НАУ-003,Наушники беспроводные,simsiz quloqchin; wireless earphones,250000\n"
)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("patir non bormi", "NON-PATIR"),
        ("лепешка есть?", "NON-PATIR"),
        ("go'shtli somsa", "SOMSA-GOSHT"),
        ("самса", "SOMSA-GOSHT"),
        ("shokoladli tort qancha", "TORT-SHOK"),
        ("chocolate cake", "TORT-SHOK"),
        ("кўк чой", "CHOY-KOK"),
        ("зеленый чай", "CHOY-KOK"),
    ],
)
def test_a_bakery_catalog(query: str, expected: str) -> None:
    assert top_in(BAKERY, query) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("telefon uchun g'ilof", "ТЕЛ-001"),
        ("chexol dlya telefona", "ТЕЛ-001"),
        ("чехол", "ТЕЛ-001"),
        ("usb kabel", "КАБ-002"),
        ("naushnik", "НАУ-003"),
        ("наушники", "НАУ-003"),
        ("тел-001", "ТЕЛ-001"),  # a Cyrillic SKU, other letter case
    ],
)
def test_a_catalog_with_russian_names(query: str, expected: str) -> None:
    assert top_in(RUSSIAN_NAMES, query) == expected


def top_in(products: list[Product], query: str) -> str | None:
    found = search(products, query)
    return found[0].sku if found else None


def test_other_catalogs_have_no_match_for_unrelated_products() -> None:
    assert search(BAKERY, "krossovka") == []
    assert search(BAKERY, "telefon") == []
    assert search(RUSSIAN_NAMES, "non") == []


# --- the function itself ----------------------------------------------------------------------


def test_limit() -> None:
    assert len(search(DEMO, "kiyim")) == 5  # the default
    assert len(search(DEMO, "kiyim", limit=2)) == 2
    assert len(search(DEMO, "kiyim", limit=100)) == 9
    assert search(DEMO, "kiyim", 3) == search(DEMO, "kiyim", 10)[:3]


@pytest.mark.parametrize("limit", [0, -1, True, 2.5, "5"])
def test_bad_limit(limit: object) -> None:
    with pytest.raises(ValueError):
        search(DEMO, "futbolka", limit)  # type: ignore[arg-type]


def test_bad_arguments() -> None:
    with pytest.raises(TypeError):
        search(DEMO, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        search([{"sku": "A"}], "futbolka")  # type: ignore[list-item]
    assert search([], "futbolka") == []


def test_deterministic_and_independent_of_cached_state() -> None:
    queries = ["qora krossovka 42", "kiyim", "белая футболка", "futbolka", "M"]
    first = [skus(q, limit=10) for q in queries]
    reloaded = load_demo_catalog()  # equal products, new objects
    second = [[p.sku for p in search(reloaded, q, 10)] for q in queries]
    assert first == second
    assert [skus(q, limit=10) for q in reversed(queries)] == list(reversed(first))


def test_returns_the_given_product_objects() -> None:
    products = load_demo_catalog()
    (found,) = search(products, "soyabon")
    assert any(found is product for product in products)


def test_inactive_products_are_still_searchable_by_the_function() -> None:
    # Storage passes only active products; search itself does not filter.
    sold_out = [Product(sku="X-1", name="Qishki kurtka", price_tiyin=100, active=False)]
    assert [p.sku for p in search(sold_out, "kurtka")] == ["X-1"]


def test_long_input_is_cut_and_repeated_words_count_once() -> None:
    assert skus("qishki kurtka " + "bla " * 5000) == ["JACKET-WIN-L"]
    assert skus("qishki kurtka " + "?" * 100_000) == ["JACKET-WIN-L"]
    assert skus("?" * 600 + " qishki kurtka") == []  # only the start of a query is read
