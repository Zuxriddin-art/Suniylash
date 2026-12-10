"""Rule-level tests for core/language.py: one positive and one negative case per rule.

Word-level cases use words that are in no word list (asserted), so each case keeps
testing its letter or suffix rule even as the lists grow. If a word here gets added to a
list, pick another unlisted word for the rule instead of deleting the case.
"""

from __future__ import annotations

import pytest

from suniylash_ai.core import Language, detect_language
from suniylash_ai.core import language as L

UZ_LATN, UZ_CYRL, RU, EN = Language.UZ_LATN, Language.UZ_CYRL, Language.RU, Language.EN


def _evidence(word: str) -> dict[Language, float]:
    """Evidence of an unlisted word, so the result comes from the rules under test."""
    assert word not in L._LEXICON and word not in L.NEUTRAL_WORDS, f"{word!r} is listed"
    return dict(L._word_evidence(word))


# (id, word, expected evidence). An empty dict means "no evidence at all".
WORD_RULES = [
    # --- Latin: Uzbek letters ---
    ("latn-o-g-apostrophe", "g'isht", {UZ_LATN: 1.0}),
    ("latn-o-apostrophe-s-inside-word", "o'smir", {UZ_LATN: 1.0}),
    ("latn-english-apostrophe-s", "dog's", {}),
    ("latn-q-not-before-u", "qovun", {UZ_LATN: 1.0}),
    ("latn-q-before-u", "quote", {}),
    ("latn-q-without-vowel", "sql", {}),
    # --- Latin: strong Uzbek suffixes ---
    ("latn-yapti", "sotyapti", {UZ_LATN: 1.0}),
    ("latn-yapman", "sotyapman", {UZ_LATN: 1.0}),
    ("latn-yapmiz", "sotyapmiz", {UZ_LATN: 1.0}),
    ("latn-ngiz", "kitobingiz", {UZ_LATN: 1.0}),
    ("latn-ng-without-iz", "ingliz", {}),
    ("latn-yap-alone", "yapon", {}),
    ("latn-siz", "sotasiz", {UZ_LATN: 1.0}),
    ("latn-sizmi", "sotasizmi", {UZ_LATN: 1.0}),
    ("latn-sizlar", "sotasizlar", {UZ_LATN: 1.0}),
    # --- Latin: weak Uzbek suffixes and their guards ---
    ("latn-mi-after-consonant", "kitobmi", {UZ_LATN: 0.5}),
    ("latn-mi-after-vowel", "knigami", {}),
    ("latn-lar", "kitoblar", {UZ_LATN: 0.5}),
    ("latn-lari", "kitoblari", {UZ_LATN: 0.5}),
    ("latn-larda", "kitoblarda", {UZ_LATN: 0.5}),
    ("latn-ular-english", "cellular", {}),
    ("latn-lar-short-stem", "molar", {}),
    ("latn-miz", "sotamiz", {UZ_LATN: 0.5}),
    ("latn-ni-after-consonant", "kitobni", {UZ_LATN: 0.5}),
    ("latn-ga-after-consonant", "kitobga", {UZ_LATN: 0.5}),
    ("latn-dan-after-consonant", "kitobdan", {UZ_LATN: 0.5}),
    ("latn-ga-after-vowel", "kniga", {}),
    ("latn-man-after-a", "sotaman", {UZ_LATN: 0.5}),
    ("latn-man-after-other", "german", {}),
    ("latn-adi", "sotadi", {UZ_LATN: 0.5}),
    ("latn-dim", "sotdim", {UZ_LATN: 0.5}),
    ("latn-gan", "sotgan", {UZ_LATN: 0.5}),
    ("latn-ib", "yuvib", {UZ_LATN: 0.5}),
    ("latn-sam", "sotsam", {UZ_LATN: 0.5}),
    ("latn-gan-after-vowel", "uragan", {}),
    ("latn-dim-after-vowel", "uvidim", {}),
    ("latn-aydi", "sotmaydi", {UZ_LATN: 0.5}),
    ("latn-aydi-short-stem", "naydi", {}),
    # --- Latin: Russian typed in Latin letters ---
    ("ru-latn-zh", "zhdu", {RU: 1.0}),
    ("ru-latn-shch", "shchetka", {RU: 1.0}),
    ("ru-latn-kh", "khleb", {RU: 0.5}),
    ("latn-j-not-zh", "jahon", {}),
    ("ru-latn-sya", "nravitsya", {RU: 0.5}),
    ("ru-latn-ogo", "drugogo", {RU: 0.5}),
    ("ru-latn-yte", "davayte", {RU: 0.5}),
    ("ru-latn-aet", "dumaet", {RU: 0.5}),
    ("ru-latn-ayet", "dumayet", {RU: 0.5}),
    ("ru-latn-yut", "dayut", {RU: 0.5}),
    ("ru-latn-nyy", "krasnyy", {RU: 0.5}),
    ("ru-latn-skiy", "russkiy", {RU: 0.5}),
    # --- Latin: English ---
    ("en-w", "wow", {EN: 0.5}),
    ("en-th", "something", {EN: 0.5}),
    ("en-tion", "station", {EN: 0.5}),
    ("en-sion", "version", {EN: 0.5}),
    ("en-ness", "kindness", {EN: 0.5}),
    ("en-ly", "quickly", {EN: 0.5}),
    ("en-ble", "portable", {EN: 0.5}),
    ("latn-li-not-ly", "chiroyli", {}),
    ("latn-siya-not-sion", "stansiya", {}),
    # --- Cyrillic: Uzbek letters ---
    ("cyrl-letter-u-breve", "ўрик", {UZ_CYRL: 1.0}),
    ("cyrl-letter-qa", "қовун", {UZ_CYRL: 1.0}),
    ("cyrl-letter-ghayn", "ғишт", {UZ_CYRL: 1.0}),
    ("cyrl-letter-ha", "ҳовли", {UZ_CYRL: 1.0}),
    # --- Cyrillic: strong Uzbek suffixes ---
    ("cyrl-yapti", "сотяпти", {UZ_CYRL: 1.0}),
    ("cyrl-yapman", "сотяпман", {UZ_CYRL: 1.0}),
    ("cyrl-yapmiz", "сотяпмиз", {UZ_CYRL: 1.0}),
    ("cyrl-mokchi", "сотмокчи", {UZ_CYRL: 1.0}),
    ("cyrl-ngiz", "китобингиз", {UZ_CYRL: 1.0}),
    ("cyrl-siz", "сотасиз", {UZ_CYRL: 1.0}),
    ("cyrl-sizmi", "сотасизми", {UZ_CYRL: 1.0}),
    ("cyrl-sizlar", "сотасизлар", {UZ_CYRL: 1.0}),
    # --- Cyrillic: weak Uzbek suffixes and their guards ---
    ("cyrl-mi-after-consonant", "китобми", {UZ_CYRL: 0.5}),
    ("cyrl-mi-after-vowel", "книгами", {}),
    ("cyrl-lar", "китоблар", {UZ_CYRL: 0.5}),
    ("cyrl-lari", "китоблари", {UZ_CYRL: 0.5}),
    ("cyrl-larda", "китобларда", {UZ_CYRL: 0.5}),
    ("cyrl-miz", "сотамиз", {UZ_CYRL: 0.5}),
    ("cyrl-ni-after-consonant", "китобни", {UZ_CYRL: 0.5}),
    ("cyrl-ga-after-consonant", "китобга", {UZ_CYRL: 0.5}),
    ("cyrl-dan-after-consonant", "китобдан", {UZ_CYRL: 0.5}),
    ("cyrl-ga-after-vowel", "книга", {}),
    ("cyrl-man-after-a", "сотаман", {UZ_CYRL: 0.5}),
    ("cyrl-man-after-other", "карман", {}),
    ("cyrl-adi", "сотади", {UZ_CYRL: 0.5}),
    ("cyrl-dim", "сотдим", {UZ_CYRL: 0.5}),
    ("cyrl-gan", "сотган", {UZ_CYRL: 0.5}),
    ("cyrl-ib", "кийиб", {UZ_CYRL: 0.5}),
    ("cyrl-sam", "сотсам", {UZ_CYRL: 0.5}),
    ("cyrl-gan-after-vowel", "ураган", {}),
    ("cyrl-dim-after-vowel", "сидим", {}),
    ("cyrl-aydi", "сотмайди", {UZ_CYRL: 0.5}),
    ("cyrl-aydi-short-stem", "найди", {}),
    ("cyrl-mok", "сотмок", {UZ_CYRL: 0.5}),
    # --- Cyrillic: Russian ---
    ("ru-yery", "рыба", {RU: 1.0}),
    ("ru-shcha", "щётка", {RU: 1.0}),
    ("ru-tsya-soft", "нравиться", {RU: 1.0}),
    ("ru-tsya", "нравится", {RU: 1.0}),
    ("ru-ite", "позовите", {RU: 1.0}),
    ("ru-yte", "давайте", {RU: 1.0}),
    ("ru-te-soft", "скиньте", {RU: 1.0}),
    ("ru-ogo", "нового", {RU: 0.5}),
    ("ru-ego", "синего", {RU: 0.5}),
    ("ru-aya", "новая", {RU: 0.5}),
    ("ru-oe", "новое", {RU: 0.5}),
    ("ru-ie", "синие", {RU: 0.5}),
    ("ru-ete", "знаете", {RU: 0.5}),
    ("ru-yut", "знают", {RU: 0.5}),
    ("ru-soft-sign", "мебель", {RU: 0.5}),
    ("cyrl-hard-sign-not-ru", "маъно", {}),
    ("cyrl-e-not-ru", "эшик", {}),
]


@pytest.mark.parametrize(
    ("word", "expected"),
    [case[1:] for case in WORD_RULES],
    ids=[case[0] for case in WORD_RULES],
)
def test_word_rule(word: str, expected: dict[Language, float]) -> None:
    assert _evidence(word) == expected


def test_word_rule_ids_and_words_are_unique() -> None:
    for column in (0, 1):
        values = [case[column] for case in WORD_RULES]
        assert len(values) == len(set(values))


# --- Word-level mechanisms ----------------------------------------------------------------


def test_listed_words_win_over_rules() -> None:
    # "similar" would match the Uzbek -lar rule; the English list is checked first.
    assert "similar" in L.EN_STRONG
    assert L._word_evidence("similar") == ((EN, 1.0),)


def test_neutral_words_give_no_evidence() -> None:
    for word in ("dollar", "доллар", "qr"):
        assert word in L.NEUTRAL_WORDS
        assert L._word_evidence(word) == ()


@pytest.mark.parametrize(
    ("word", "language"),
    [
        ("narxlarini", UZ_LATN),  # narx + lar + i + ni
        ("нархларини", UZ_CYRL),
        ("keladi", UZ_LATN),  # verb stem kel + adi
        ("келдим", UZ_CYRL),
        ("kerakka", UZ_LATN),  # dative -ka after a stem ending in k
        ("керакка", UZ_CYRL),
        ("соати", UZ_CYRL),  # one-letter suffix on a 5-letter word
    ],
)
def test_suffix_stripping_reaches_a_strong_word_or_stem(word: str, language: Language) -> None:
    assert _evidence(word) == {language: 1.0}


@pytest.mark.parametrize(
    "word",
    [
        "bulka",  # bul is a stem, but -ka only follows k
        "булка",
        "бери",  # бер + и, but a one-letter suffix is not stripped from a 4-letter word
    ],
)
def test_suffix_stripping_guards(word: str) -> None:
    assert _evidence(word) == {}


def test_verb_stems_are_weak_alone() -> None:
    assert "tur" in L.UZ_LATN_STEMS and "тур" in L.UZ_CYRL_STEMS
    assert L._word_evidence("tur") == ((UZ_LATN, 0.5),)
    assert L._word_evidence("тур") == ((UZ_CYRL, 0.5),)


def test_one_word_gives_at_most_one_point_per_language() -> None:
    # o', g', q and -yapti all fire on this word.
    assert _evidence("qo'ng'iroqlashyapti") == {UZ_LATN: 1.0}


def test_overlong_words_give_no_evidence() -> None:
    longest = "qa" * (L.MAX_WORD_LENGTH // 2)
    assert len(longest) == L.MAX_WORD_LENGTH
    assert L._word_evidence(longest) == ((UZ_LATN, 1.0),)
    assert L._word_evidence(longest + "q") == ()


# --- Normalization ------------------------------------------------------------------------


def test_compatibility_forms_are_normalized() -> None:
    assert detect_language("ｎａｒｘｉ ｑａｎｃｈａ") == detect_language("narxi qancha")


@pytest.mark.parametrize(
    ("noisy", "kept"),
    [
        ("Salom example.com/narxi", "Salom"),  # bare domain with a known TLD
        ("Salom https://localhost/narxi", "Salom"),  # scheme
        ("Salom www.narxi", "Salom"),  # www.
        ("Salom @narxi_qancha", "Salom"),  # @mention
        ("Salom narxi@example.com", "Salom"),  # e-mail
        ("Salom (example.com/narxi).", "Salom"),  # brackets and a full stop around a link
    ],
    ids=["domain", "scheme", "www", "mention", "email", "domain-in-brackets"],
)
def test_links_are_dropped(noisy: str, kept: str) -> None:
    assert detect_language(noisy) == detect_language(kept)


def test_unknown_suffix_after_a_dot_is_not_a_domain() -> None:
    assert L._normalize("salom.narxi") == ["salom", "narxi"]


def test_trailing_apostrophe_after_o_or_g_is_kept() -> None:
    assert L._normalize("bog' tog'") == ["bog'", "tog'"]


@pytest.mark.parametrize("mark", ["′", "ʹ"], ids=["prime", "modifier-prime"])
def test_remaining_apostrophe_variants(mark: str) -> None:
    template = "Yo{m}q, to{m}lov naqd bo{m}ladi"
    assert detect_language(template.format(m=mark)) == detect_language(template.format(m="'"))


# --- Decision boundaries ------------------------------------------------------------------


def test_mixed_needs_a_quarter_of_the_evidence() -> None:
    at_share = detect_language("Rahmat bugun ertaga dostavka")  # Russian 1 of 4
    assert at_share.scores["ru"] == L.MIXED_MIN_SHARE
    assert at_share.language == Language.MIXED
    below = detect_language("Rahmat bugun ertaga kerak dostavka")  # Russian 1 of 5
    assert below.scores["ru"] < L.MIXED_MIN_SHARE
    assert below.language == UZ_LATN


def test_mixed_needs_one_full_point_of_the_second_language() -> None:
    one_weak_clue = detect_language("spasibo kitoblar")  # Uzbek 0.5: a third of the evidence
    assert one_weak_clue.scores["uz_latn"] > L.MIXED_MIN_SHARE
    assert one_weak_clue.language == RU
    two_weak_clues = detect_language("spasibo kitoblar kitobmi")  # Uzbek 1.0
    assert two_weak_clues.language == Language.MIXED


def test_english_is_not_part_of_code_switching() -> None:
    assert detect_language("thanks rahmat").language != Language.MIXED
    assert detect_language("spasibo rahmat").language == Language.MIXED


def test_tie_goes_to_preference_before_letters() -> None:
    # рахмат (6 letters) vs delivery (8): letters favour English...
    assert detect_language("рахмат delivery", default=RU).language == EN
    assert detect_language("рахмат hello", default=RU).language == UZ_CYRL
    # ...but the default, when it is one of the tied languages, comes first.
    assert detect_language("рахмат delivery", default=UZ_CYRL).language == UZ_CYRL
    # And the previous reply comes before the default, even with fewer letters.
    tied = detect_language("рахмат delivery", default=UZ_CYRL, previous_reply=EN)
    assert tied.language == EN
    shorter = detect_language("rahmat spasibo", default=RU, previous_reply=UZ_LATN)
    assert shorter.language == Language.MIXED
    assert shorter.reply_language == UZ_LATN


def test_confidence_grows_with_evidence() -> None:
    assert detect_language("Спасибо").confidence == 0.5  # 1 / (1 + 1)
    assert detect_language("Спасибо, да").confidence == 0.6  # 1.5 / 2.5
    assert detect_language("Спасибо большое").confidence == pytest.approx(2 / 3, abs=1e-4)
    assert detect_language("Спасибо, rahmat").confidence == 0.6667  # mixed: both shares


def test_only_the_first_max_words_count() -> None:
    text = "spasibo " * L.MAX_WORDS + "rahmat " * (2 * L.MAX_WORDS)
    assert detect_language(text).language == RU


def test_only_the_first_max_chars_are_read() -> None:
    assert detect_language(" " * L.MAX_CHARS + "rahmat").language == Language.UNKNOWN
    assert detect_language(" " * (L.MAX_CHARS - 7) + "rahmat").language == UZ_LATN
