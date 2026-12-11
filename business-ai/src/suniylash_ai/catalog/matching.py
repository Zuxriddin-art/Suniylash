"""Product search for the shop assistant: pure Python, deterministic, no LLM call.

Customers in Uzbekistan ask about products in Uzbek (Latin or Cyrillic script), Russian
(often typed in Latin letters) and English, often mixed in one message, with typos and
filler words: "qora krossovka 42 bormi?", "сколько стоит зимняя куртка", "dzhinsy
est?", "do you have a grey hoodie?". :func:`search` returns the catalog products such a
message is about, best match first, and an empty list when nothing in the catalog is
relevant, so the assistant never presents an unrelated product as an answer.

Method
------
1. One spelling. Query and catalog text go through the same steps: apostrophe variants
   (‘ ’ ʻ ʼ `) become ', Unicode NFKC, lower case, stress marks removed. Cyrillic is
   transliterated to Latin with Uzbek rules (қ q, ў o', ғ g', ҳ h, ж j, х x, ц ts, ы i,
   е and ё ye and yo at the start of a word or after a vowel, and both e after a
   consonant, since Russian ё is mostly typed as е), which also cover Russian. Each word
   is then folded to a "skeleton" that merges spellings customers use interchangeably:
   o' and g' lose the apostrophe ("koylak" = "ko'ylak" = "кўйлак"), q -> k, h -> x
   (except in sh and ch), zh -> j, kh -> x, dzh -> j, doubled letters become single, and
   a final consonant + y becomes + i (Russian ы typed as y: "dzhinsy" = "джинсы").
2. Words. Each skeleton gets its stems: up to three Uzbek suffixes (-lar, -ni, -si,
   -ga, -mi, -ning, ...) or one Russian case ending ("футболку" -> "futbolk",
   "кроссовок" -> "krosovk") or an English plural is stripped, and a k/q that became g
   before a vowel is restored ("ko'ylagi" -> "koylak"). Stems shorter than four letters
   are kept only for Russian adjectives ("белую" and "белая" share "bel").
3. Query. Filler words of the four languages ("bormi", "narxi", "qancha", "есть",
   "сколько стоит", "how much", "do you have", ...) are dropped, on both sides. Numbers
   of up to three digits and letter sizes (S, M, L, XL, 2XL) are sizes; a number before
   a quantity word ("2 ta", "3 шт") or a price word ("100 ming", "89 000 so'm") is not.
   Two words that make one catalog word together are joined ("t shirt" -> "tshirt").
4. Word match. A query word matches a catalog word with a score: 1.0 same skeleton,
   0.9 a shared stem, 0.85 one typo (words of four letters or more; swapped neighbours
   count as one), 0.8 one typo between stems of five letters or more, 0.75 two typos
   (seven letters or more), or, when the query word is the start of a longer catalog
   word, the share of it covered less 0.05 (so "futbol", football, scores only 0.70 for
   "futbolka": too weak on its own). Typos are found through a symmetric-delete index
   (see :class:`CatalogIndex`): two words are one typo apart only if they share the
   word itself or the word with one letter taken out, so every one-typo pair is found
   with a few lookups. Two typos are looked up the same way, one letter out of the
   catalog word and up to two out of the query word. That finds a query word with two
   extra letters, or an extra letter and a wrong or missing one, but not one with two
   wrong or missing letters; this is accepted, as two typos score only 0.75 and
   finding them all would need an index about four times bigger. Typo and prefix
   matching run for the first eight words of a query only (``MAX_FUZZY_WORDS``), and at
   most 64 catalog words are compared with a cut-off word, so the work per query is
   bounded whatever the catalog and the query. If a query word matches some catalog word
   exactly or by stem, its typo and prefix matches are dropped: it was not mistyped
   ("t-shirt" is not a typo of "shirt"). Catalog words come from the name and aliases
   (score x1.0), the category (x0.9) and the letter runs of the SKU (x0.85). Common
   category words also match across languages ("обувь", "shoes" -> "poyabzal").
5. Product score. Each query word weighs 1.0, except colour, gender or age, season and
   material words ("qora", "белый", "kids", "qishki"), which weigh 0.5, and words that
   match nothing in the catalog well and are not filler, which weigh 0.75: they may name
   something the shop does not sell. A product's coverage is the weighted mean of its
   best match per query word; each size of the query that the product has adds up to
   0.1 in total.
6. Relevance. A product is returned only if its coverage is at least 0.5 and some query
   word matches it at 0.75 or better. So "telefon", "iPhone 15" or "ноутбук" give no
   result in a clothes shop, and neither does "qora telefon": a colour alone does not
   make a black T-shirt relevant. A query of sizes only ("42 razmer") returns the
   products in that size. A product whose SKU is in the query comes first.
7. Order. Higher score first, then more exact word matches, then products not known to
   be out of stock, then catalog order. The result depends only on the arguments.

Cost
----
Preparing a catalog (:class:`CatalogIndex`) is the costly part, and is done once per
catalog version: about 0.3 s for 10,000 products named with a shop's usual words, and
up to a few seconds when every product brings new words (codes, brands). The prepared
catalogs are kept in :data:`INDEX_CACHE`, least recently used out first, within a budget
of products and of catalog words. A search on a prepared catalog takes about a
millisecond. Async code (``TenantScope.search_products_async``) does both in a worker
thread, so other conversations are not held up.
"""

from __future__ import annotations

import bisect
import re
import threading
import unicodedata
import zlib
from array import array
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from suniylash_ai.catalog.products import Product

DEFAULT_LIMIT = 5
# Only this much of a query is read, and only its first MAX_QUERY_WORDS words count.
MAX_QUERY_CHARACTERS = 500
MAX_QUERY_WORDS = 24
# Typo and prefix matching, the costly part, runs for at most this many query words (the
# others still match exactly or by stem), so the work per query is bounded.
MAX_FUZZY_WORDS = 8
# What the process keeps prepared for search, over all catalogs (see IndexCache): at most
# this many products, and this many distinct catalog words and stems. Memory follows the
# words more than the products: a catalog whose every name is made of new words (codes,
# brands, part numbers) costs about 0.25 KB per word, so the word budget holds the
# cache to about 250 MB however its catalogs look.
DEFAULT_CACHE_PRODUCTS = 200_000
DEFAULT_CACHE_TERMS = 1_000_000
# The most words and stems one catalog may have (CatalogIndex.term_count): half the
# cache's word budget, so every catalog that can be imported is prepared once per version
# and kept next to others. Repository.replace_catalog refuses a bigger one.
MAX_CATALOG_TERMS = DEFAULT_CACHE_TERMS // 2

# Scores of one word match (step 4).
EXACT = 1.0
STEM = 0.9
ONE_TYPO = 0.85
STEM_TYPO = 0.8
TWO_TYPOS = 0.75
WEAKEST_MATCH = 0.5
# A cut-off word scores the share of the catalog word it covers, minus this: "kurtk"
# (5 of 6 letters) is a strong match, "futbol" (6 of 8, football) is not.
PREFIX_PENALTY = 0.05
# A product needs one query word matched at least this well (step 6)...
STRONG = 0.75
# ...and at least this much weighted coverage of the query.
MIN_COVERAGE = 0.5
SIZE_BONUS = 0.1
SKU_SCORE = 2.0
# Weights of query words (step 5).
WORD_WEIGHT = 1.0
ATTRIBUTE_WEIGHT = 0.5
UNKNOWN_WEIGHT = 0.75
# Where a catalog word comes from (step 4).
NAME_FACTOR = 1.0
CATEGORY_FACTOR = 0.9
SKU_PART_FACTOR = 0.85
# Compact SKUs shorter than this ("A1", "42") are too easy to hit by chance.
MIN_SKU_MATCH_LENGTH = 4

# --- step 1: one spelling ------------------------------------------------------------------

_APOSTROPHES = dict.fromkeys(map(ord, "\u2018\u2019\u02bb\u02bc\u02bd`\u00b4\u2032\u02b9"), "'")
_HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011"), "-")
_BEFORE_NFKC = {**_APOSTROPHES, **_HYPHENS}
_COMBINING_RE = re.compile("[\u0300-\u036f]")

_CYRILLIC_TO_LATIN = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "ж": "j",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "x",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ъ": "'",
    "ы": "i",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "ў": "o'",
    "қ": "q",
    "ғ": "g'",
    "ҳ": "h",
    # Letters of neighbouring languages that phone keyboards here also offer.
    "ә": "a",
    "ө": "o",
    "ү": "u",
    "ұ": "u",
    "ң": "ng",
    "һ": "h",
    "і": "i",
    "ї": "yi",
    "є": "ye",
    "ґ": "g",
    "ӯ": "u",
    "ӣ": "i",
    "ҷ": "j",
}
# е is "ye" after these (and at the start of a word), as in Uzbek Latin spelling.
_YE_AFTER = frozenset("аеёиоуыэюяўәөүұіъь")
_CYRILLIC_RE = re.compile("[\u0400-\u04ff]")
# One-letter Russian words (в, с, и, к, о, у, а, я) are prepositions or pronouns. They go
# before transliteration, so "с" (with) never turns into the size "s".
_CYRILLIC_LETTER_WORD_RE = re.compile(r"(?<![^\W\d_])[авикосуя](?![^\W\d_])")
_DOUBLE_RE = re.compile(r"([a-z])\1+")
_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxz")
_VOWELS = frozenset("aeiouy")


def _prepare(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.translate(_BEFORE_NFKC)).casefold()
    return _COMBINING_RE.sub("", text)


def _transliterate(text: str) -> str:
    if not _CYRILLIC_RE.search(text):
        return text
    text = _CYRILLIC_LETTER_WORD_RE.sub(" ", text)
    out: list[str] = []
    previous = " "
    for char in text:
        if char in "её":
            if not previous.isalpha() or previous in _YE_AFTER:
                out.append("ye" if char == "е" else "yo")  # word start or after a vowel
            else:
                # After a consonant: е is "e", and so is ё, which is Russian there and often
                # written as е ("лепешка" for "лепёшка"); Uzbek ё is "yo" ("ёз", "оёқ").
                out.append("e")
        else:
            out.append(_CYRILLIC_TO_LATIN.get(char, char))
        previous = char
    return "".join(out)


@lru_cache(maxsize=65536)
def _skeleton(word: str) -> str:
    """The folded form of one transliterated, lower-case word (see step 1)."""
    text = word.replace("o'", "o").replace("g'", "g").replace("'", "").replace("-", "")
    text = text.replace("shch", "sh").replace("zh", "j").replace("dj", "j").replace("kh", "x")
    text = text.replace("sh", "\x00").replace("ch", "\x01").replace("h", "x")
    text = text.replace("\x00", "sh").replace("\x01", "ch").replace("q", "k")
    text = _DOUBLE_RE.sub(r"\1", text)
    if len(text) > 2 and text[-1] == "y" and text[-2] in _CONSONANTS:
        text = text[:-1] + "i"
    return text


# --- step 2: stems -------------------------------------------------------------------------

# Endings in skeleton spelling. Uzbek ones can follow each other ("-lar-i-ni").
_UZBEK_SUFFIXES = (
    "lar ni ning ga ka da dan dagi gacha si i im imiz ing ingiz m miz ng ngiz mi chi cha "
    "li lik siz dir"
).split()
_RUSSIAN_ENDINGS = (
    "a ya u yu i e ye o om em ey oy ov ev am yam ami yami ax yax ix im imi aya yaya uyu "
    "yuyu oye oe eye ee iye ie iy ogo ego omu emu ok ek ik chik"
).split()
_ENGLISH_ENDINGS = ("s", "es")
_UZBEK_SUFFIX_SET = frozenset(_UZBEK_SUFFIXES)
_SUFFIXES = tuple(
    sorted(
        set(_UZBEK_SUFFIXES) | set(_RUSSIAN_ENDINGS) | set(_ENGLISH_ENDINGS),
        key=lambda s: (-len(s), s),
    )
)
# The suffixes by their last letter: only those can come off a word that ends in it.
_SUFFIXES_BY_LAST: dict[str, tuple[str, ...]] = {
    last: tuple(suffix for suffix in _SUFFIXES if suffix[-1] == last)
    for last in {suffix[-1] for suffix in _SUFFIXES}
}
# Russian adjective endings, after which a three-letter stem still counts ("bel-aya").
# "i" is "ый"/"ий" typed as "yy" and folded.
_ADJECTIVE_ENDINGS = frozenset(
    "aya yaya uyu yuyu oye oe eye ee iye ie ye iy oy ey ogo ego omu emu im ix imi i".split()
)
_MAX_STRIPS = 3
_MIN_STEM = 4
_LONG_STEM = 5
# Typos are allowed from four letters, two typos from seven letters.
_MIN_TYPO_LENGTH = 4
_TWO_TYPO_LENGTH = 7
# A cut-off word is compared with at most this many catalog words that start with it.
_MAX_PREFIX_WORDS = 64


@dataclass(frozen=True, slots=True)
class _Word:
    text: str  # the skeleton
    stems: frozenset[str]  # the skeleton and its stems of four letters or more
    short_stems: frozenset[str]  # three-letter stems before a Russian adjective ending
    long_stems: tuple[str, ...]  # stems of five letters or more, for typo + ending
    roots: frozenset[str]  # two- and three-letter stems left by Uzbek suffixes ("uy-da")


def _strip(word: str, suffix: str) -> list[str]:
    """Stems left by taking ``suffix`` off ``word`` (none if it does not apply)."""
    if not word.endswith(suffix) or len(word) <= len(suffix):
        return []
    stem = word[: -len(suffix)]
    if suffix in ("ok", "ek"):
        # Russian genitive plural with a fleeting vowel: krosovok -> krosovk(a).
        return [stem + "k"] if stem[-1] in _CONSONANTS else []
    if suffix == "ka" and not stem.endswith("k"):
        return []  # the Uzbek dative -ka follows only k/q (kurtka is not kurt + ka)
    if stem.endswith("g") and suffix[0] in _VOWELS:
        return [stem, stem[:-1] + "k"]  # ko'ylag-i -> ko'ylak, qishlog'-i -> qishloq
    if suffix[0] in _CONSONANTS and suffix in _UZBEK_SUFFIX_SET:
        # The doubled letter was folded into one: poyabzal-lar -> "poyabzalar".
        return [stem, stem + suffix[0]]
    return [stem]


@lru_cache(maxsize=4096)  # query words; an index build calls _analyse_word directly
def _word(text: str) -> _Word:
    """The stems of a skeleton (step 2). Uzbek suffixes are stripped one after another
    from the end; a Russian or English ending sits under them and is the last strip."""
    stems = {text}
    short: set[str] = set()
    roots: set[str] = set()
    frontier = [text]
    for depth in range(_MAX_STRIPS):
        found: list[str] = []
        for current in frontier:
            for suffix in _SUFFIXES_BY_LAST.get(current[-1:], ()):
                uzbek = suffix in _UZBEK_SUFFIX_SET
                for stem in _strip(current, suffix):
                    if len(stem) >= _MIN_STEM:
                        if stem not in stems:
                            stems.add(stem)
                            if uzbek:
                                found.append(stem)
                        continue
                    if depth == 0 and len(stem) == 3 and suffix in _ADJECTIVE_ENDINGS:
                        short.add(stem)
                    if uzbek and len(stem) >= 2 and stem not in roots:
                        roots.add(stem)
                        found.append(stem)  # "oki" (from "oqini") may still lose an "-i"
        frontier = found
    long_stems = tuple(sorted(stem for stem in stems if len(stem) >= _LONG_STEM))
    return _Word(text, frozenset(stems), frozenset(short), long_stems, frozenset(roots))


# --- step 3: tokens and filler -------------------------------------------------------------

_LETTER_SIZES = frozenset("xxs xs s m l xl xxl xxxl xxxxl 2xl 3xl 4xl 5xl".split())
_TOKEN_RE = re.compile(
    r"(?P<size>(?<![^\W_])\d?x{1,4}[sl](?![^\W_]))"
    r"|(?P<number>\d+(?:[.,]\d+)?)"
    r"|(?P<word>[^\W\d_]+(?:['-][^\W\d_]+)*'?)"
)
_LETTER_RUN_RE = re.compile(r"[^\W\d_]+")


def _skeletons(words: str) -> frozenset[str]:
    """Skeletons of whitespace-separated words, in any script."""
    return frozenset(_skeleton(_transliterate(_prepare(word))) for word in words.split())


_STOPWORDS = _skeletons(
    # Uzbek (the Cyrillic spellings fold to the same skeletons).
    """
    salom assalomu assalom alaykum aleykum salam va bilan uchun ham yoki lekin ammo endi
    hozir hozircha hozirda bugun ertaga kecha bor bormi bormidi bormikan bormikin borakan
    borligi borligini bo'lsa bo'ladi bo'ladimi bo'lsin bo'lmaydimi bo'lmasa yo'q yo'qmi
    yoq yoqmi sotuvda sotasiz sotib sotish olmoqchi olsam olsak olaman olamiz olishim
    olish olib oling olsa olay kerak edi edim ekan ekanmi emas qancha qanchadan qanchaga
    necha nechi nechpul nechchi nechta nechtadan nechtasi turadi turibdi turadimi pul so'm
    som sum ming million mln ta dona donasi donaga talik tasi juft razmer o'lcham iltimos
    rahmat raxmat aka opa uka singil brat do'stim xo'p xop mayli ha menga sizda sizlarda
    sizlarga sizga bizga biz siz sizlar men u bu shu ana mana shunaqa shunday qanaqa
    qanday qaysi qani nima nimalar qayerda qayerdan qayerga mumkin mumkinmi iloji
    yetkazib dostavka ber bering berasizmi bervoring ayting aytingchi aytib aytsangiz
    yuboring yuborasizmi qolganmi qoldimi qolgan qoldi keldimi keladimi keldi yaxshi
    zo'r rang rangi ranglari rangda rangli rangdagi turi turlari xil xillari model
    modeli modellari yangi haqida ma'lumot savol javob qilib qilish qila qilasizmi qilsa
    narsa narsalar biror birorta kim kimda lik li dagi
    """
    # Russian, in Cyrillic and as typed in Latin letters.
    """
    здравствуйте здраствуйте здрасте здрасьте привет приветствую добрый доброе доброго
    день вечер утро есть ли вас нас вы мы мне нам меня ваш ваши ваша ваше во со ко об на
    за по из от до для без под при про или но да нет не сколько скока стоит стоят цена
    цену цены ценой почем почём какая какой какие какое какую каких каким нужен нужна
    нужно нужны надо хочу хотел хотела хотим купить заказать взять беру возьму можно
    пожалуйста пожалуста пжл пж подскажите скажите покажите посмотреть показать
    имеется имеются продаете продаёте продается продаётся продаются бывает будет сум сума
    сумм тысяч тыс тысяча штук шт штуки штука пар пара пары это эта этот эти тот та те там
    тут здесь ещё еще тоже также только спасибо окей цвет цвета цвете цветов модель
    модели новый новая новое новые est yest estli skolko skoka stoit stoyat tsena cena
    tsenu cenu tseny ceny pochem nuzhen nuzhna nuzhno nuzhny hochu xochu kupit zakazat
    mozhno mojno pozhaluysta pojaluysta pozhalusta pojalusta podskazhite podskajite
    skazhite pokazhite privet zdravstvuyte zdrastvuyte zdraste dobryy dobriy spasibo
    kakaya kakoy kakie vas
    """
    # English.
    """
    hi hello hey good morning afternoon evening do does did dont you your have has had
    having got get how much many what which who where when why is are was were be been am
    the an any some there here it its this that these those in on at for of to with and
    or but from by about please pls plz thanks thank thx price prices cost costs pricing
    available availability stock instock size sizes sized color colour colors colours
    sell sells selling sold buy buying purchase order want wanted need needed looking
    look find im me my we us our can could would will like show tell know new pair pairs
    piece pieces pcs item items one ones still also just only more other another uzs
    """
)
# Words that are filler in every inflected form: a word starting with one of these
# skeletons is dropped ("narxlarini", "razmerdagi", "qanchaligini", "kerakmidi").
_FILLER_PREFIXES = tuple(
    sorted(
        _skeletons(
            "narx razmer o'lcham kerak qancha qanaqa qanday mavjud sotasiz sotil sotib "
            "olmoqchi ko'rsat yetkaz buyurtma chegirma tavsiya наличи стоимост доставк"
        )
    )
)
# Prices and quantities: a number right before one of these is not a size.
_PRICE_WORDS = _skeletons(
    "so'm som sum so'mlik somlik sumlik ming minglik mln million milyon uzs k "
    "тысяч тысячи тыс тысяча сум сумм tisyach tisyachi"
)
_QUANTITY_WORDS = _skeletons(
    "ta tasi talik dona donasi juft para par pari sht shtuk shtuki shtuka pc pcs piece "
    "pieces pair pairs шт штук штуки штука пар пара пары"
)
# Colours, gender and age, season and material (step 5).
_ATTRIBUTE_WORDS = (
    """
    oq qora qizil ko'k yashil sariq kulrang jigarrang pushti binafsha havorang zangori
    moviy to'q och erkak erkaklar ayol ayollar bola bolalar qiz qizlar o'g'il qishki
    yozgi bahorgi kuzgi charm teri jun paxta ipak
    """
    """
    белый белая белое белые черный чёрный черная красный синий голубой зеленый зелёный
    желтый жёлтый серый коричневый розовый фиолетовый бежевый оранжевый мужской мужская
    женский женская детский детская зимний зимняя зимние летний летняя кожаный кожаная
    шерстяной шерстяная хлопковый хлопок шелковый belyy belaya chernyy chernaya krasnyy
    siniy seryy
    """
    """
    white black red blue green yellow grey gray brown pink purple beige orange navy men
    mens man women womens woman kids kid children child boys boy girls girl unisex
    winter summer leather wool woolen cotton silk denim
    """
)


def _attribute_sets() -> tuple[frozenset[str], frozenset[str]]:
    stems: set[str] = set()
    short: set[str] = set()
    for skeleton in _skeletons(_ATTRIBUTE_WORDS):
        word = _word(skeleton)
        stems |= word.stems
        short |= word.short_stems
    return frozenset(stems), frozenset(short)


_ATTRIBUTE_STEMS, _ATTRIBUTE_SHORT_STEMS = _attribute_sets()

# Common retail category words in Uzbek, Russian and English. A business writes its
# categories in one language ("Poyabzal"); customers ask in any ("обувь", "shoes").
_SYNONYM_GROUPS = (
    "kiyim kiyimlar одежда odejda odezhda clothes clothing apparel",
    "poyabzal обувь obuv shoes footwear",
    "aksessuar aksessuarlar аксессуар аксессуары accessory accessories",
    "sumka сумка bag bags",
    "sovg'a подарок подарки podarok gift gifts",
    "bolalar bola дети детей детям детский детская детские deti kids kid children child",
    "ayollar ayol женщины женский женская women woman ladies",
    "erkaklar erkak мужчины мужской мужская men man",
    "ovqat еда food",
    "ichimlik ichimliklar напиток напитки drink drinks beverages",
    "elektronika электроника electronics",
    "kosmetika косметика cosmetics",
    "o'yinchoq o'yinchoqlar игрушка игрушки toy toys",
    "kitob kitoblar книга книги book books",
)


def _synonym_map() -> dict[str, frozenset[str]]:
    synonyms: dict[str, frozenset[str]] = {}
    for group in _SYNONYM_GROUPS:
        members = _skeletons(group)
        for member in members:
            for stem in _word(member).stems:
                synonyms[stem] = synonyms.get(stem, frozenset()) | members
    return synonyms


_SYNONYMS = _synonym_map()
# Uzbek verb forms ("olmoqchiman", "sotasizmi", "keladimi"). A word that matches nothing
# in the catalog and ends like this is chat, not a product the shop lacks.
_VERB_ENDINGS = tuple(
    _skeletons(
        "moqchiman moqchimiz moqchimisiz moqchi yapman yapmiz yapsiz yapti asizmi aysizmi "
        "ysizmi asizlarmi adimi aydimi ydimi iladimi ladimi dimi ganmi ganman ganmiz "
        "sangiz aman ayman amiz aymiz asiz aysiz adi aydi ydi ladi mikan dingiz voring "
        "ishga ishda ishni ishim ishingiz"
    )
)


def _is_filler(skeleton: str) -> bool:
    return skeleton in _STOPWORDS or skeleton.startswith(_FILLER_PREFIXES)


def _is_attribute(word: _Word) -> bool:
    return bool(word.stems & _ATTRIBUTE_STEMS or word.short_stems & _ATTRIBUTE_SHORT_STEMS)


def _looks_like_verb(skeleton: str) -> bool:
    return len(skeleton) >= 6 and any(
        skeleton.endswith(ending) and len(skeleton) - len(ending) >= 2 for ending in _VERB_ENDINGS
    )


def _number(text: str) -> str | None:
    """A size from a number token ("42", "42,5" -> "42.5"), or None for 0 and prices."""
    whole, _, fraction = text.replace(",", ".").partition(".")
    if len(fraction) == 3:
        return None  # "100.000" is a thousands separator, so a price
    whole = whole.lstrip("0")
    fraction = fraction.rstrip("0")
    if not whole or len(whole) > 3:
        return None
    return f"{whole}.{fraction}" if fraction else whole


def _tokens(text: str, *, both_forms: bool) -> list[tuple[str, str]]:
    """("size", "42") and ("word", skeleton) tokens of prepared ``text``, in order.

    A hyphenated word whose parts all have three letters or more is split into its
    parts ("sport-kostyum"); otherwise it is joined ("t-shirt" -> "tshirt").
    ``both_forms`` also keeps the joined form of a split word (for catalog text).
    """
    raw: list[tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(_transliterate(text)):
        kind, value = match.lastgroup or "word", match.group()
        if kind != "word":
            raw.append((kind, value))
        elif value in _LETTER_SIZES:
            raw.append(("size", value))
        else:
            parts = [part for part in value.split("-") if part]
            if len(parts) > 1 and all(len(part) >= 3 for part in parts):
                raw.extend(("word", _skeleton(part)) for part in parts)
                if both_forms:
                    raw.append(("word", _skeleton(value)))
            else:
                raw.append(("word", _skeleton(value)))
    tokens: list[tuple[str, str]] = []
    for index, (kind, value) in enumerate(raw):
        if kind == "number":
            following = raw[index + 1] if index + 1 < len(raw) else ("", "")
            if following[1] in _PRICE_WORDS or following[1] in _QUANTITY_WORDS:
                continue  # "2 ta", "100 ming", "45 000 so'm"
            if following[0] == "number" and following[1].strip("0") == "":
                continue  # "89 000"
            size = _number(value)
            if size is not None:
                tokens.append(("size", size))
        else:
            tokens.append((kind, value))
    return tokens


# --- the catalog index -----------------------------------------------------------------------


def _compact(text: str) -> str:
    return "".join(char for char in _prepare(text) if char.isalnum())


@dataclass(frozen=True, slots=True)
class _Entry:
    """One product, analysed once; owned by its :class:`CatalogIndex`."""

    words: Mapping[str, float]  # skeleton -> source factor
    sizes: frozenset[str]
    sku: str  # letters and digits of the SKU, lower case
    out_of_stock: bool


def _entry(product: Product) -> _Entry:
    words: dict[str, float] = {}
    sizes: set[str] = set()

    def add(skeleton: str, factor: float) -> None:
        if len(skeleton) >= 2 and not _is_filler(skeleton) and skeleton not in _PRICE_WORDS:
            words[skeleton] = max(words.get(skeleton, 0.0), factor)

    for text, factor in (
        *((text, NAME_FACTOR) for text in (product.name, *product.aliases)),
        (product.category, CATEGORY_FACTOR),
    ):
        for kind, value in _tokens(_prepare(text), both_forms=True):
            if kind == "size":
                sizes.add(value)
            else:
                add(value, factor)
    for run in _LETTER_RUN_RE.findall(_transliterate(_prepare(product.sku))):
        if len(run) >= 3:
            add(_skeleton(run), SKU_PART_FACTOR)
    return _Entry(words, frozenset(sizes), _compact(product.sku), product.stock == 0)


def _analyse_word(text: str) -> _Word:
    """:func:`_word` without its cache, for index builds: each catalog word is analysed
    once, and caching tens of thousands of them would only push query words out."""
    return _word.__wrapped__(text)  # type: ignore[attr-defined, no-any-return]


def _hash64(text: str) -> int:
    """A 64-bit hash of ``text`` that is the same in every process (``hash()`` is not)."""
    data = text.encode()
    return zlib.crc32(data) << 32 | zlib.adler32(data)


def _variant_arrays(keys: Sequence[str]) -> tuple[array[int], array[int]]:
    """The symmetric-delete index of ``keys``: the 64-bit hash of every variant (a key,
    and the key with one letter taken out) in ascending order, and the number of the key
    each variant comes from. Sorted in 256 parts by the top byte of the hash, so that
    no single step holds the interpreter for long: a search on another thread (or the
    event loop) keeps running while a large catalog is prepared."""
    parts: list[list[int]] = [[] for _ in range(256)]
    for number, key in enumerate(keys):
        for variant in {key} | _deletions(key):
            hashed = _hash64(variant)
            parts[hashed >> 56].append(hashed << 32 | number)
    hashes, numbers = array("Q"), array("I")
    for part in parts:
        part.sort()
        hashes.extend(value >> 32 for value in part)
        numbers.extend(value & 0xFFFFFFFF for value in part)
        part.clear()
    return hashes, numbers


def _group(pairs: Iterable[tuple[Hashable, Any]]) -> dict[Any, tuple[Any, ...]]:
    grouped: dict[Any, list[Any]] = {}
    for key, value in pairs:
        grouped.setdefault(key, []).append(value)
    return {key: tuple(values) for key, values in grouped.items()}


def _deletions(word: str) -> set[str]:
    """``word`` with one letter taken out, in every possible place."""
    return {word[:i] + word[i + 1 :] for i in range(len(word))}


def _one_edit(a: str, b: str) -> bool:
    """True if ``a`` and ``b`` differ by exactly one insertion, deletion, substitution or
    swap of two neighbouring letters."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    if len(a) > len(b):
        return a[i + 1 :] == b[i:]
    if len(a) < len(b):
        return a[i:] == b[i + 1 :]
    if a[i + 1 :] == b[i + 1 :]:
        return True
    return i + 1 < len(a) and a[i] == b[i + 1] and a[i + 1] == b[i] and a[i + 2 :] == b[i + 2 :]


def _distance(a: str, b: str, limit: int) -> int:
    """Edit distance with swaps of neighbours (optimal string alignment), or
    ``limit + 1`` once it is known to be larger than ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before: list[int] = []
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                value = min(value, before[j - 2] + 1)
            current[j] = value
        if min(current) > limit:
            return limit + 1
        before, previous = previous, current
    return min(previous[-1], limit + 1)


def _typo_between_stems(a: str, b: str) -> bool:
    """Whether a one-letter difference between ``a`` and ``b``, where one is a stem, can be
    a typo: not if they end differently (that is the ending) or one just continues the
    other ("futbol" is not a typo of "futbolk(a)")."""
    return a[-1] == b[-1] and not a.startswith(b) and not b.startswith(a)


def _typos_allowed(length: int) -> int:
    return 0 if length < _MIN_TYPO_LENGTH else 1 if length < _TWO_TYPO_LENGTH else 2


@dataclass(frozen=True, slots=True)
class _QueryWord:
    weight: float
    matches: Mapping[str, float]


def _check_arguments(query: object, limit: object) -> None:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer")


class CatalogIndex:
    """A catalog prepared for search. Build it once per catalog (version) and reuse it.

    Building is the costly part: every product is analysed and a symmetric-delete index
    of the catalog's words is made (each word of four letters or more, and each way of
    taking one letter out of it), so a typo is found with a few lookups instead of a
    scan of the vocabulary. That index is two sorted arrays (a 64-bit hash of each
    variant and the word it comes from), about 12 bytes a variant, searched by
    bisection; a hash that matches by chance only adds a candidate the exact edit check
    then drops. Searching never changes the index, so one index can serve several
    threads. :class:`IndexCache` keeps built indexes.
    """

    def __init__(self, products: Iterable[Product]) -> None:
        catalog = tuple(products)
        if not all(isinstance(product, Product) for product in catalog):
            raise TypeError("products must be Product objects")
        self.products: tuple[Product, ...] = catalog
        entries = tuple(_entry(product) for product in catalog)
        self._entries = entries
        self._postings = _group(
            (skeleton, position)
            for position, entry in enumerate(entries)
            for skeleton in entry.words
        )
        self._sorted_words = tuple(sorted(self._postings))
        stems: list[tuple[str, str]] = []
        short_stems: list[tuple[str, str]] = []
        # Words of four letters or more and stems of five or more, by every one-letter
        # deletion: the typo candidates (stem_postings maps a stem back to its words).
        keys: set[str] = set()
        for skeleton in self._sorted_words:
            word = _analyse_word(skeleton)
            stems.extend((stem, skeleton) for stem in word.stems)
            short_stems.extend((stem, skeleton) for stem in word.short_stems)
            if len(skeleton) >= _MIN_TYPO_LENGTH:
                keys.add(skeleton)
            keys.update(word.long_stems)
        self._stem_postings = _group(stems)
        self._short_postings = _group(short_stems)
        del stems, short_stems
        self._typo_keys = tuple(sorted(keys))
        self._variant_hashes, self._variant_keys = _variant_arrays(self._typo_keys)
        self._sizes = _group(
            (size, position) for position, entry in enumerate(entries) for size in entry.sizes
        )
        self._skus = _group(
            (entry.sku, position)
            for position, entry in enumerate(entries)
            if len(entry.sku) >= MIN_SKU_MATCH_LENGTH
        )

    def __len__(self) -> int:
        return len(self.products)

    @property
    def term_count(self) -> int:
        """Distinct catalog words and stems in the index: what its memory grows with."""
        return len(self._postings) + len(self._stem_postings) + len(self._short_postings)

    def search(self, query: str, limit: int = DEFAULT_LIMIT) -> list[Product]:
        """The products ``query`` is about, best match first (see :func:`search`)."""
        return [self.products[position] for position in self.positions(query, limit)]

    def positions(self, query: str, limit: int = DEFAULT_LIMIT) -> list[int]:
        """Like :meth:`search`, but the products' positions in :attr:`products`."""
        _check_arguments(query, limit)
        prepared = _prepare(query[:MAX_QUERY_CHARACTERS])
        if not self.products or not prepared.strip():
            return []
        words, sizes = self._query(prepared)
        return self._rank(words, sizes, self._sku_hits(prepared))[:limit]

    # --- step 4: word matches ----------------------------------------------------------------

    def _matches(self, word: _Word, *, fuzzy: bool) -> dict[str, float]:
        """Catalog skeletons that ``word`` matches, with their scores (step 4)."""
        found: dict[str, float] = {}

        def offer(skeleton: str, score: float) -> None:
            if score > found.get(skeleton, 0.0):
                found[skeleton] = score

        text = word.text
        if text in self._postings:
            offer(text, EXACT)
        for stem in word.stems:
            for skeleton in self._stem_postings.get(stem, ()):
                offer(skeleton, STEM)
            for synonym in _SYNONYMS.get(stem, ()):
                for skeleton in self._stem_postings.get(synonym, ()):
                    offer(skeleton, STEM)
        for stem in word.short_stems:
            for skeleton in self._short_postings.get(stem, ()):
                offer(skeleton, STEM)
        for root in word.roots:
            if root in self._postings:
                offer(root, STEM)
        # A word the catalog has (as such or by stem) was not mistyped: its near misses are
        # other words ("tshirt" is not a typo of "shirt" when the catalog has "tshirt").
        if max(found.values(), default=0.0) >= STEM:
            return {skeleton: score for skeleton, score in found.items() if score >= STEM}
        if fuzzy:
            self._typo_matches(word, offer)
            self._prefix_matches(text, offer)
        return {skeleton: score for skeleton, score in found.items() if score >= WEAKEST_MATCH}

    def _near(self, form: str, two_typos: bool) -> set[str]:
        """Catalog words that may be one typo (or, with ``two_typos``, two) from ``form``:
        those sharing ``form`` or one of its one- or two-letter deletions with the index."""
        probes = {form} | _deletions(form)
        if two_typos:
            probes |= {shorter for probe in _deletions(form) for shorter in _deletions(probe)}
        found: set[str] = set()
        for probe in probes:
            found.update(self._keys_with_variant(probe))
        return found

    def _keys_with_variant(self, variant: str) -> Iterator[str]:
        """Typo keys that are ``variant`` or become it with one letter taken out (and,
        rarely, keys whose variant only shares its hash)."""
        hashes, wanted = self._variant_hashes, _hash64(variant)
        position = bisect.bisect_left(hashes, wanted)
        while position < len(hashes) and hashes[position] == wanted:
            yield self._typo_keys[self._variant_keys[position]]
            position += 1

    def _typo_matches(self, word: _Word, offer: Callable[[str, float], None]) -> None:
        """One typo (0.85), two typos in long words (0.75), or a typo together with an
        ending on either side (0.8: "futbokalar" for "futbolka", "kuylak" for "ko'ylagi")."""
        text = word.text
        if len(text) >= _MIN_TYPO_LENGTH:
            for key in self._near(text, len(text) >= _TWO_TYPO_LENGTH):
                if _one_edit(text, key):
                    for skeleton in self._stem_postings.get(key, ()):
                        if skeleton == key:
                            offer(skeleton, ONE_TYPO)
                        elif _typo_between_stems(text, key):
                            offer(skeleton, STEM_TYPO)
                elif key in self._postings and _typos_allowed(min(len(text), len(key))) == 2:
                    if _distance(text, key, 2) == 2:
                        offer(key, TWO_TYPOS)
        for stem in word.long_stems:
            if stem == text:
                continue
            for key in self._near(stem, False):
                if _typo_between_stems(stem, key) and _one_edit(stem, key):
                    for skeleton in self._stem_postings.get(key, ()):
                        offer(skeleton, STEM_TYPO)

    def _prefix_matches(self, text: str, offer: Callable[[str, float], None]) -> None:
        """A cut-off word: "kurtk" for "kurtka"."""
        if len(text) < _MIN_STEM:
            return
        start = bisect.bisect_right(self._sorted_words, text)
        for skeleton in self._sorted_words[start : start + _MAX_PREFIX_WORDS]:
            if not skeleton.startswith(text):
                break
            offer(skeleton, len(text) / len(skeleton) - PREFIX_PENALTY)

    # --- steps 5 to 7: the query and the ranking ----------------------------------------------

    def _sku_hits(self, prepared: str) -> set[int]:
        hits: set[int] = set()
        for chunk in (prepared, *prepared.split()):
            hits.update(self._skus.get("".join(c for c in chunk if c.isalnum()), ()))
        return hits

    def _query(self, prepared: str) -> tuple[list[_QueryWord], list[str]]:
        tokens = _tokens(prepared, both_forms=False)
        skeletons: list[str] = []
        sizes: list[str] = []
        position = 0
        while position < len(tokens):
            kind, value = tokens[position]
            position += 1
            if kind == "size":
                sizes.append(value)
                continue
            if position < len(tokens) and tokens[position][0] == "word":
                joined = _skeleton(value + tokens[position][1])
                if joined in self._postings:  # "t shirt", "jigar rang"
                    skeletons.append(joined)
                    position += 1
                    continue
            if len(value) >= 2 and not _is_filler(value):
                skeletons.append(value)
        words: list[_QueryWord] = []
        for number, skeleton in enumerate(list(dict.fromkeys(skeletons))[:MAX_QUERY_WORDS]):
            word = _word(skeleton)
            matches = self._matches(word, fuzzy=number < MAX_FUZZY_WORDS)
            best = max(matches.values(), default=0.0)
            if _is_attribute(word):
                weight = ATTRIBUTE_WEIGHT
            elif best >= STRONG:
                weight = WORD_WEIGHT
            elif _looks_like_verb(skeleton):
                continue
            else:
                weight = UNKNOWN_WEIGHT
            words.append(_QueryWord(weight, matches))
        return words, list(dict.fromkeys(sizes))

    def _rank(self, words: list[_QueryWord], sizes: list[str], skus: set[int]) -> list[int]:
        best: dict[int, list[float]] = {}
        for number, word in enumerate(words):
            for skeleton, score in word.matches.items():
                for position in self._postings[skeleton]:
                    value = score * self._entries[position].words[skeleton]
                    row = best.setdefault(position, [0.0] * len(words))
                    row[number] = max(row[number], value)
        wanted_sizes = frozenset(sizes)
        candidates = set(best) | skus
        for size in wanted_sizes:
            candidates.update(self._sizes.get(size, ()))
        total = sum(word.weight for word in words)
        keys: list[tuple[float, float, bool, int]] = []
        for position in candidates:
            entry = self._entries[position]
            row = best.get(position, [0.0] * len(words))
            size_share = (
                len(entry.sizes & wanted_sizes) / len(wanted_sizes) if wanted_sizes else 0.0
            )
            if position in skus:
                score, exact = SKU_SCORE, 1.0
            elif total:
                coverage = sum(w.weight * v for w, v in zip(words, row, strict=True)) / total
                if coverage < MIN_COVERAGE or max(row) < STRONG:
                    continue
                score = coverage + SIZE_BONUS * size_share
                exact = sum(w.weight for w, v in zip(words, row, strict=True) if v >= EXACT)
                exact /= total
            elif size_share >= MIN_COVERAGE:
                score = exact = size_share
            else:
                continue
            keys.append((-round(score, 6), -round(exact, 6), entry.out_of_stock, position))
        keys.sort()
        return [position for *_, position in keys]


# --- the index cache ----------------------------------------------------------------------------


class IndexCache:
    """Built :class:`CatalogIndex` objects by key, least recently used out first, holding
    at most ``max_products`` products and ``max_terms`` catalog words and stems in total.
    The newest index is always kept, even one that alone is over the budget (it is then
    the only one), so no catalog is prepared again on every search. Safe to use from
    several threads."""

    def __init__(
        self, max_products: int = DEFAULT_CACHE_PRODUCTS, max_terms: int = DEFAULT_CACHE_TERMS
    ) -> None:
        for name, value in (("max_products", max_products), ("max_terms", max_terms)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.max_products = max_products
        self.max_terms = max_terms
        self._indexes: OrderedDict[Hashable, CatalogIndex] = OrderedDict()
        self._products = 0
        self._terms = 0
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> CatalogIndex | None:
        with self._lock:
            index = self._indexes.get(key)
            if index is not None:
                self._indexes.move_to_end(key)
            return index

    def put(self, key: Hashable, index: CatalogIndex) -> CatalogIndex:
        """Keep ``index`` under ``key`` and return it. While the cache is over its
        budget, the least recently used other indexes are dropped; never this one."""
        if not isinstance(index, CatalogIndex):
            raise TypeError("index must be a CatalogIndex")
        with self._lock:
            old = self._indexes.pop(key, None)
            if old is not None:
                self._products -= len(old)
                self._terms -= old.term_count
            self._indexes[key] = index
            self._products += len(index)
            self._terms += index.term_count
            while len(self._indexes) > 1 and (
                self._products > self.max_products or self._terms > self.max_terms
            ):
                _, evicted = self._indexes.popitem(last=False)  # the newest is last
                self._products -= len(evicted)
                self._terms -= evicted.term_count
            return index

    def clear(self) -> None:
        with self._lock:
            self._indexes.clear()
            self._products = 0
            self._terms = 0

    @property
    def product_count(self) -> int:
        """How many products the kept indexes hold in total."""
        with self._lock:
            return self._products

    @property
    def term_count(self) -> int:
        """How many catalog words and stems the kept indexes hold in total."""
        with self._lock:
            return self._terms

    def __len__(self) -> int:
        with self._lock:
            return len(self._indexes)


# One cache, and so one memory budget, for the whole process.
INDEX_CACHE = IndexCache()


class CatalogTooLarge(ValueError):
    """A catalog has more different words than search can keep prepared."""


def catalog_term_count(products: Iterable[Product], stop_above: int | None = None) -> int:
    """The :attr:`CatalogIndex.term_count` an index of ``products`` would have, counted
    without building the index. With ``stop_above``, counting stops as soon as the count
    is over it, and the result is then just some number above it."""
    skeletons: set[str] = set()
    for product in products:
        skeletons.update(_entry(product).words)
        if stop_above is not None and len(skeletons) > stop_above:
            return len(skeletons)
    stems: set[str] = set()
    short_stems: set[str] = set()
    for skeleton in skeletons:
        word = _analyse_word(skeleton)
        stems.update(word.stems)
        short_stems.update(word.short_stems)
        if stop_above is not None and len(skeletons) + len(stems) + len(short_stems) > stop_above:
            break
    return len(skeletons) + len(stems) + len(short_stems)


def check_catalog_size(products: Iterable[Product]) -> None:
    """Raise :class:`CatalogTooLarge` if ``products`` have more different words and word
    forms than :data:`MAX_CATALOG_TERMS`, so search could not keep the catalog prepared.
    Every import goes through it (``Repository.replace_catalog``)."""
    limit = MAX_CATALOG_TERMS
    if catalog_term_count(products, stop_above=limit) > limit:
        raise CatalogTooLarge(
            f"the catalog has too many different words for search (more than {limit:,} "
            "words and word forms). Keep names and aliases to the words customers use, "
            "or split the catalog."
        )


def search(products: Sequence[Product], query: str, limit: int = DEFAULT_LIMIT) -> list[Product]:
    """The products of ``products`` that ``query`` is about, best match first.

    Returns at most ``limit`` products, and an empty list when nothing in the catalog
    is relevant (see the module documentation for the method). Pure and deterministic:
    the same products and query always give the same list. The index built for
    ``products`` is kept in :data:`INDEX_CACHE`; code that knows a catalog's version
    (``TenantScope``) keys the cache by it instead of by the products themselves.
    """
    _check_arguments(query, limit)
    catalog = tuple(products)
    if not all(isinstance(product, Product) for product in catalog):
        raise TypeError("products must be Product objects")
    if not catalog:
        return []
    key = ("products", catalog)
    index = INDEX_CACHE.get(key) or INDEX_CACHE.put(key, CatalogIndex(catalog))
    # A cached index may hold equal copies: return the caller's own objects.
    return [catalog[position] for position in index.positions(query, limit)]


__all__ = [
    "DEFAULT_CACHE_PRODUCTS",
    "DEFAULT_CACHE_TERMS",
    "DEFAULT_LIMIT",
    "INDEX_CACHE",
    "MAX_CATALOG_TERMS",
    "MAX_FUZZY_WORDS",
    "MAX_QUERY_CHARACTERS",
    "CatalogIndex",
    "CatalogTooLarge",
    "IndexCache",
    "catalog_term_count",
    "check_catalog_size",
    "search",
]
