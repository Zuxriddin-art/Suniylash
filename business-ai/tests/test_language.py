"""Tests for rule-based language detection (no network, no LLM)."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from suniylash_ai.core import Detection, Language, detect_language
from suniylash_ai.core import language as language_module

SAMPLES_PATH = Path(__file__).parent / "data" / "language_samples.json"
SAMPLES = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
REPLY_LANGUAGES_ORDERED = [Language.UZ_LATN, Language.UZ_CYRL, Language.RU, Language.EN]
REPLY_LANGUAGES = set(REPLY_LANGUAGES_ORDERED)

# Short or ambiguous input: no language evidence at all.
AMBIGUOUS = {
    "ok": "ok",
    "thumbs-up": "👍",
    "number": "100",
    "question-mark": "?",
    "url": "https://example.com/item/42",
    "phone": "+998 90 000 00 00",
    "mention": "@example_shop",
    "dots": "...",
}
EMPTY = {
    "empty": "",
    "spaces": "   ",
    "newlines-tabs": "\n\t \n",
    "emoji-only": "😂😂😂",
    "emoji-mix": "🔥👍🙏❤️",
}


def _sample_id(sample: dict) -> str:
    return f"{sample['language']}-{sample['id']}"


# --- Sample phrases ---------------------------------------------------------------------


def test_sample_set_is_large_enough_and_ids_are_unique() -> None:
    counts = Counter(sample["language"] for sample in SAMPLES)
    for language in ("uz_latn", "uz_cyrl", "ru", "en"):
        assert counts[language] >= 12, language
    assert counts["mixed"] >= 8
    assert len(SAMPLES) >= 60
    ids = [_sample_id(sample) for sample in SAMPLES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("sample", SAMPLES, ids=_sample_id)
def test_sample_language(sample: dict) -> None:
    detection = detect_language(sample["text"])
    assert detection.language == sample["language"], detection.scores
    if "reply" in sample:
        assert detection.reply_language == sample["reply"], detection
    elif sample["language"] != "mixed":
        assert detection.reply_language == sample["language"], detection
    else:
        assert detection.reply_language in REPLY_LANGUAGES


@pytest.mark.parametrize("sample", SAMPLES, ids=_sample_id)
def test_sample_detection_is_well_formed(sample: dict) -> None:
    detection = detect_language(sample["text"])
    assert 0.0 <= detection.confidence <= 1.0
    assert set(detection.scores) == {"uz_latn", "uz_cyrl", "ru", "en"}
    assert all(0.0 <= share <= 1.0 for share in detection.scores.values())
    assert sum(detection.scores.values()) == pytest.approx(1.0, abs=1e-3)
    assert detection.reply_language in REPLY_LANGUAGES


def test_sample_set_accuracy_is_100_percent() -> None:
    wrong = [
        (_sample_id(sample), detect_language(sample["text"]).language)
        for sample in SAMPLES
        if detect_language(sample["text"]).language != sample["language"]
    ]
    assert wrong == []


# --- Reply language rules ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Assalomu alaykum, narxi qancha?", Language.UZ_LATN),
        ("Ассалому алайкум, нархи қанча?", Language.UZ_CYRL),
        ("Здравствуйте, сколько стоит доставка?", Language.RU),
        ("Hello, how much is delivery?", Language.EN),
    ],
    ids=["uz_latn", "uz_cyrl", "ru", "en"],
)
def test_confident_language_is_the_reply_language(text: str, expected: Language) -> None:
    others = [language for language in REPLY_LANGUAGES_ORDERED if language != expected]
    detection = detect_language(text, default=others[0], previous=others[1])
    assert detection.language == expected
    assert detection.reply_language == expected
    assert detection.confidence >= language_module.LOW_CONFIDENCE


def test_mixed_replies_in_the_dominant_language() -> None:
    uzbek_heavy = detect_language(
        "Salom, dostavka bormi? Ertaga kerak, pozhaluysta", previous=Language.RU
    )
    assert uzbek_heavy.language == Language.MIXED
    assert uzbek_heavy.reply_language == Language.UZ_LATN

    russian_heavy = detect_language(
        "Assalomu alaykum, skolko stoit dostavka segodnya?", previous=Language.UZ_LATN
    )
    assert russian_heavy.language == Language.MIXED
    assert russian_heavy.reply_language == Language.RU

    # English is not part of code-switching, but it can still be the strongest language.
    english_heavy = detect_language("Hello, how much? narxi qancha, skolko stoit?")
    assert english_heavy.language == Language.MIXED
    assert english_heavy.reply_language == Language.EN


def test_one_borrowed_word_in_a_longer_message_is_not_mixed() -> None:
    # "dostavka" is under a quarter of the evidence here, so this is plain Uzbek.
    detection = detect_language("Salom, dostavka bormi? Ertaga kerak edi")
    assert detection.language == Language.UZ_LATN
    assert detection.reply_language == Language.UZ_LATN


def test_mixed_tie_goes_to_previous_language_then_default() -> None:
    # One Uzbek and one Russian word in the same script: an even split.
    text = "rahmat spasibo"
    assert detect_language(text, previous=Language.RU).reply_language == Language.RU
    assert detect_language(text, previous=Language.UZ_LATN).reply_language == Language.UZ_LATN
    assert detect_language(text, default=Language.RU).reply_language == Language.RU
    assert detect_language(text).language == Language.MIXED


@pytest.mark.parametrize("text", AMBIGUOUS.values(), ids=AMBIGUOUS.keys())
def test_ambiguous_input_uses_previous_language(text: str) -> None:
    detection = detect_language(text, previous=Language.RU)
    assert detection.language == Language.UNKNOWN
    assert detection.reply_language == Language.RU


@pytest.mark.parametrize("text", AMBIGUOUS.values(), ids=AMBIGUOUS.keys())
def test_ambiguous_input_without_previous_uses_default(text: str) -> None:
    assert detect_language(text).reply_language == Language.UZ_LATN
    assert detect_language(text, default=Language.EN).reply_language == Language.EN


@pytest.mark.parametrize("text", ["da", "ha", "no", "a"], ids=["da", "ha", "no", "a"])
def test_one_short_word_is_low_confidence_and_keeps_previous(text: str) -> None:
    detection = detect_language(text, previous=Language.UZ_CYRL)
    assert detection.confidence < language_module.LOW_CONFIDENCE
    assert detection.reply_language == Language.UZ_CYRL


def test_previous_does_not_override_a_confident_detection() -> None:
    detection = detect_language("Сколько стоит доставка до центра?", previous=Language.EN)
    assert detection.reply_language == Language.RU


@pytest.mark.parametrize("text", EMPTY.values(), ids=EMPTY.keys())
def test_empty_whitespace_and_emoji_only_are_unknown(text: str) -> None:
    detection = detect_language(text)
    assert detection.language == Language.UNKNOWN
    assert detection.confidence == 0.0
    assert detection.scores == {"uz_latn": 0.0, "uz_cyrl": 0.0, "ru": 0.0, "en": 0.0}
    assert detection.reply_language == Language.UZ_LATN


# --- Normalization ----------------------------------------------------------------------

APOSTROPHE_VARIANTS = {
    "turned-comma": "\u02bb",
    "ascii": "'",
    "right-quote": "\u2019",
    "left-quote": "\u2018",
    "modifier": "\u02bc",
    "backtick": "`",
    "acute": "\u00b4",
}


@pytest.mark.parametrize("mark", APOSTROPHE_VARIANTS.values(), ids=APOSTROPHE_VARIANTS.keys())
def test_apostrophe_variants_give_the_same_result(mark: str) -> None:
    template = "Yo{m}q, to{m}lov naqd bo{m}ladi, o{m}zim olib ketaman"
    reference = detect_language(template.format(m="'"))
    detection = detect_language(template.format(m=mark))
    assert detection == reference
    assert detection.language == Language.UZ_LATN


def test_detection_does_not_depend_on_case_digits_or_emoji() -> None:
    plain = detect_language("narxi qancha")
    noisy = detect_language("NARXI QANCHA 150000 🔥🔥")
    assert noisy == plain


def test_links_mentions_and_emails_are_ignored() -> None:
    noisy = detect_language(
        "Hello https://shop.example.uz/item?id=7 www.example.com write@example.com @shop_admin"
    )
    assert noisy == detect_language("Hello")


def test_text_glued_after_a_period_is_not_taken_for_a_domain() -> None:
    assert detect_language("Salom.Narxi qancha?").language == Language.UZ_LATN


def test_common_english_words_do_not_trigger_uzbek_suffixes() -> None:
    text = "Is a similar regular size popular? I need a dollar price for the particular item"
    assert detect_language(text).language == Language.EN


# --- Validation and data types ----------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default": Language.MIXED},
        {"default": Language.UNKNOWN},
        {"default": "fr"},
        {"previous": Language.MIXED},
        {"previous": Language.UNKNOWN},
        {"previous": "uzbek"},
        {"previous": 3},
    ],
    ids=[
        "default-mixed",
        "default-unknown",
        "default-fr",
        "previous-mixed",
        "previous-unknown",
        "previous-uzbek",
        "previous-int",
    ],
)
def test_invalid_default_or_previous_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        detect_language("salom", **kwargs)


def test_string_values_are_accepted_for_default_and_previous() -> None:
    detection = detect_language("?", default="ru", previous="en")
    assert detection.reply_language == Language.EN


def test_non_string_text_raises_type_error() -> None:
    with pytest.raises(TypeError):
        detect_language(None)  # type: ignore[arg-type]


def test_detection_is_frozen_and_validates() -> None:
    detection = detect_language("salom")
    with pytest.raises(FrozenInstanceError):
        detection.language = Language.RU  # type: ignore[misc]
    with pytest.raises(ValueError):
        Detection(Language.MIXED, 0.5, {}, Language.MIXED)
    with pytest.raises(ValueError):
        Detection(Language.RU, 1.5, {}, Language.RU)


def test_language_values_fit_the_message_language_column() -> None:
    from suniylash_ai.core.message import MAX_LANGUAGE_LENGTH

    assert all(len(language.value) <= MAX_LANGUAGE_LENGTH for language in Language)


# --- Word lists -------------------------------------------------------------------------


def test_no_word_is_strong_in_two_languages() -> None:
    strong = {
        "uz_latn": language_module.UZ_LATN_STRONG,
        "uz_cyrl": language_module.UZ_CYRL_STRONG,
        "ru": language_module.RU_STRONG | language_module.RU_LATN_STRONG,
        "en": language_module.EN_STRONG,
    }
    names = list(strong)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            assert not strong[first] & strong[second], (first, second)


def test_word_lists_are_normalized_and_in_one_script() -> None:
    latin = (
        language_module.UZ_LATN_STRONG
        | language_module.UZ_LATN_WEAK
        | language_module.RU_LATN_STRONG
        | language_module.RU_LATN_WEAK
        | language_module.EN_STRONG
        | language_module.EN_WEAK
    )
    cyrillic = (
        language_module.UZ_CYRL_STRONG
        | language_module.UZ_CYRL_WEAK
        | language_module.RU_STRONG
        | language_module.RU_WEAK
    )
    for word in latin | cyrillic:
        assert word == word.lower()
        assert language_module._normalize(word) == [word], word
    assert all(not any("\u0400" <= c <= "\u04ff" for c in word) for word in latin)
    assert all(not any("a" <= c <= "z" for c in word) for word in cyrillic)


# --- Speed ------------------------------------------------------------------------------


def _timed(text: str) -> float:
    language_module._word_evidence.cache_clear()
    start = time.perf_counter()
    detect_language(text)
    return time.perf_counter() - start


def test_long_message_is_fast() -> None:
    phrase = "Assalomu alaykum, narxi qancha? Доставка есть? Thanks 👍 "
    text = (phrase * (10_000 // len(phrase) + 1))[:10_000]
    assert len(text) == 10_000
    assert _timed(text) < 0.1


def test_long_message_of_distinct_words_is_fast() -> None:
    rng = random.Random(7)
    syllables = ["ka", "lo", "mi", "zhe", "qo", "ты", "ба", "ўр", "th", "gan", "lar", "ни"]
    words = []
    while sum(len(w) + 1 for w in words) < 10_000:
        words.append("".join(rng.choice(syllables) for _ in range(rng.randint(1, 5))))
    text = " ".join(words)[:10_000]
    assert _timed(text) < 0.1


def test_one_huge_word_is_fast() -> None:
    assert _timed("a" * 10_000) < 0.1
    assert _timed("ў" * 5_000 + "x" * 5_000) < 0.1
