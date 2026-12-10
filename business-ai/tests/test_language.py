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
    detection = detect_language(text, default=others[0], previous_reply=others[1])
    assert detection.language == expected
    assert detection.reply_language == expected
    assert detection.confidence >= language_module.LOW_CONFIDENCE


def test_mixed_replies_in_the_dominant_language() -> None:
    uzbek_heavy = detect_language(
        "Salom, dostavka bormi? Ertaga kerak, pozhaluysta", previous_reply=Language.RU
    )
    assert uzbek_heavy.language == Language.MIXED
    assert uzbek_heavy.reply_language == Language.UZ_LATN

    russian_heavy = detect_language(
        "Assalomu alaykum, skolko stoit dostavka segodnya?", previous_reply=Language.UZ_LATN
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
    assert detect_language(text, previous_reply=Language.RU).reply_language == Language.RU
    assert detect_language(text, previous_reply=Language.UZ_LATN).reply_language == Language.UZ_LATN
    assert detect_language(text, default=Language.RU).reply_language == Language.RU
    assert detect_language(text).language == Language.MIXED


@pytest.mark.parametrize("text", AMBIGUOUS.values(), ids=AMBIGUOUS.keys())
def test_ambiguous_input_uses_previous_language(text: str) -> None:
    detection = detect_language(text, previous_reply=Language.RU)
    assert detection.language == Language.UNKNOWN
    assert detection.reply_language == Language.RU


@pytest.mark.parametrize("text", AMBIGUOUS.values(), ids=AMBIGUOUS.keys())
def test_ambiguous_input_without_previous_uses_default(text: str) -> None:
    assert detect_language(text).reply_language == Language.UZ_LATN
    assert detect_language(text, default=Language.EN).reply_language == Language.EN


@pytest.mark.parametrize("text", ["da", "ha", "no", "a"], ids=["da", "ha", "no", "a"])
def test_one_short_word_is_low_confidence_and_keeps_previous(text: str) -> None:
    detection = detect_language(text, previous_reply=Language.UZ_CYRL)
    assert detection.confidence < language_module.LOW_CONFIDENCE
    assert detection.reply_language == Language.UZ_CYRL


@pytest.mark.parametrize(
    ("text", "language", "previous_reply"),
    [
        ("Rahmat", Language.UZ_LATN, Language.RU),
        ("Спасибо", Language.RU, Language.UZ_LATN),
        ("thanks", Language.EN, Language.UZ_CYRL),
    ],
    ids=["rahmat-in-russian-chat", "spasibo-in-uzbek-chat", "thanks-in-uzbek-chat"],
)
def test_one_word_does_not_switch_away_from_previous_reply(
    text: str, language: Language, previous_reply: Language
) -> None:
    in_chat = detect_language(text, previous_reply=previous_reply)
    assert in_chat.language == language
    assert language_module.LOW_CONFIDENCE <= in_chat.confidence
    assert in_chat.confidence < language_module.SWITCH_CONFIDENCE
    assert in_chat.reply_language == previous_reply
    # The same word as a first message (no previous reply) is enough against the default.
    first = detect_language(text, default=previous_reply)
    assert first.reply_language == language


def test_switching_needs_switch_confidence() -> None:
    # One strong + one weak Russian word: exactly SWITCH_CONFIDENCE, so it switches.
    at_threshold = detect_language("Спасибо, да", previous_reply=Language.UZ_LATN)
    assert at_threshold.confidence == language_module.SWITCH_CONFIDENCE
    assert at_threshold.reply_language == Language.RU
    two_words = detect_language("Спасибо большое", previous_reply=Language.UZ_LATN)
    assert two_words.confidence > language_module.SWITCH_CONFIDENCE
    assert two_words.reply_language == Language.RU
    assert language_module.LOW_CONFIDENCE < language_module.SWITCH_CONFIDENCE


def test_low_confidence_against_default_is_the_lower_threshold() -> None:
    # One weak word (0.33) is below LOW_CONFIDENCE: the default wins.
    weak = detect_language("da", default=Language.EN)
    assert weak.confidence < language_module.LOW_CONFIDENCE
    assert weak.reply_language == Language.EN
    # One strong word (0.5) is above it: the detected language wins.
    strong = detect_language("Спасибо", default=Language.EN)
    assert strong.confidence >= language_module.LOW_CONFIDENCE
    assert strong.reply_language == Language.RU


def test_previous_does_not_override_a_confident_detection() -> None:
    detection = detect_language("Сколько стоит доставка до центра?", previous_reply=Language.EN)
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


@pytest.mark.parametrize(
    "mark",
    ["\u200b", "\u200d", "\u00ad", "\u2060", "\ufeff", "\u200f", "\u202e", "\u2066"],
    ids=["zwsp", "zwj", "soft-hyphen", "word-joiner", "bom", "rlm", "rlo", "isolate"],
)
def test_invisible_characters_inside_words_are_removed(mark: str) -> None:
    clean = "Сколько стоит доставка?"
    dirty = f"Сколь{mark}ко сто{mark}ит до{mark}ставка?"
    assert detect_language(dirty) == detect_language(clean)
    assert detect_language(dirty).language == Language.RU


def test_combining_marks_are_removed_but_composed_letters_stay() -> None:
    assert detect_language("İLTIMOS").language == Language.UZ_LATN
    stressed = detect_language("Сто́ит доста́вка?")
    assert stressed == detect_language("Стоит доставка?")
    assert stressed.language == Language.RU
    # й, ё and ў typed as a letter + combining mark are composed by NFKC, not stripped.
    decomposed = "и\u0306у\u0306к, е\u0308заман"
    assert language_module._normalize(decomposed) == ["йўк", "ёзаман"]


@pytest.mark.parametrize(
    ("typed", "clean", "language"),
    [
        # \u006f is a Latin "o", \u0063 a Latin "c", \u0061 a Latin "a", \u0430 a Cyrillic "а".
        ("Скольк\u006f стоит до\u0063тавка?", "Сколько стоит доставка?", Language.RU),
        ("Р\u0061хмат, кер\u0061к эмас", "Рахмат, керак эмас", Language.UZ_CYRL),
        ("s\u0430lom, n\u0430rxi qancha", "salom, narxi qancha", Language.UZ_LATN),
    ],
    ids=["russian-latin-o-and-c", "uzbek-cyrillic-latin-a", "uzbek-latin-cyrillic-a"],
)
def test_lookalike_letters_are_folded_into_the_word_script(
    typed: str, clean: str, language: Language
) -> None:
    assert typed != clean
    assert detect_language(typed) == detect_language(clean)
    assert detect_language(typed).language == language


def test_detection_does_not_depend_on_case_digits_or_emoji() -> None:
    plain = detect_language("narxi qancha")
    noisy = detect_language("NARXI QANCHA 150000 🔥🔥")
    assert noisy == plain


def test_links_mentions_and_emails_are_ignored() -> None:
    noisy = detect_language(
        "Hello https://example.com/item?id=7 www.example.com write@example.com @shop_admin"
    )
    assert noisy == detect_language("Hello")


def test_text_glued_after_a_period_is_not_taken_for_a_domain() -> None:
    assert detect_language("Salom.Narxi qancha?").language == Language.UZ_LATN


@pytest.mark.parametrize(
    "text",
    ["Cellular or modular?", "My molar hurts", "Is the circular one tubular?"],
    ids=["cellular-modular", "molar", "circular-tubular"],
)
def test_english_words_ending_in_lar_are_not_uzbek_plurals(text: str) -> None:
    assert detect_language(text).language == Language.EN


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Ular qachon keladi?", Language.UZ_LATN),
        ("Bular necha pul?", Language.UZ_LATN),
        ("Улар қачон келади?", Language.UZ_CYRL),
        ("Шулар қанча туради?", Language.UZ_CYRL),
    ],
    ids=["ular", "bular", "ular-cyrillic", "shular-cyrillic"],
)
def test_uzbek_plural_pronouns(text: str, language: Language) -> None:
    assert detect_language(text).language == language


@pytest.mark.parametrize(
    "text",
    [
        "Сколько стоит тур в Самарканд?",
        "U menya bol v zube",
        "Бери любой, все свежие",
        "Tur v Samarkand skolko stoit?",
    ],
    ids=["tur-cyrillic", "bol-latin", "beri", "tur-latin"],
)
def test_short_uzbek_verb_stems_do_not_make_russian_mixed(text: str) -> None:
    assert detect_language(text).language == Language.RU


def test_verb_stems_are_weak_alone_but_reachable_by_suffix_stripping() -> None:
    for stem in ("tur", "bol", "ber"):
        assert stem in language_module.UZ_LATN_STEMS
        assert language_module._word_evidence(stem) == ((Language.UZ_LATN, 0.5),)
    for word, language in (("keladi", Language.UZ_LATN), ("келдим", Language.UZ_CYRL)):
        assert word not in language_module._LEXICON
        assert language_module._word_evidence(word) == ((language, 1.0),)


def test_english_apostrophe_s_is_not_uzbek_o_or_g() -> None:
    nothing = detect_language("Nothing's arrived yet", previous_reply=Language.EN)
    assert nothing.language == Language.EN
    assert nothing.reply_language == Language.EN
    assert detect_language("Something's wrong").language == Language.EN
    assert detect_language("At 5 o'clock?").language == Language.EN
    # The Uzbek letters themselves still count, also right before a final "m" or "t".
    assert detect_language("150 ming so'm").language == Language.UZ_LATN
    assert detect_language("o't").language == Language.UZ_LATN


def test_q_in_an_acronym_is_not_uzbek() -> None:
    assert detect_language("Можно оплатить по QR?").language == Language.RU
    qr_code = detect_language("QR code?", previous_reply=Language.EN)
    assert qr_code.reply_language == Language.EN
    assert detect_language("SQL", previous_reply=Language.RU).language == Language.UNKNOWN


def test_common_english_words_do_not_trigger_uzbek_suffixes() -> None:
    text = "Is a similar regular size popular? I need a dollar price for the particular item"
    assert detect_language(text).language == Language.EN


# --- Validation and data types ----------------------------------------------------------


@pytest.mark.parametrize(
    "default",
    [Language.MIXED, Language.UNKNOWN, "fr", "", None, 3],
    ids=["mixed", "unknown", "fr", "empty", "none", "int"],
)
def test_invalid_default_raises(default: object) -> None:
    # The default is tenant config: a wrong value is a bug to surface, not to hide.
    with pytest.raises(ValueError):
        detect_language("salom", default=default)


@pytest.mark.parametrize(
    "previous_reply",
    [Language.MIXED, Language.UNKNOWN, "uzbek", "", None, 3, ["ru"]],
    ids=["mixed", "unknown", "junk-string", "empty", "none", "int", "list"],
)
def test_unusable_previous_reply_never_raises_and_falls_back_to_default(
    previous_reply: object,
) -> None:
    detection = detect_language("?", default=Language.RU, previous_reply=previous_reply)
    assert detection.reply_language == Language.RU


def test_previous_reply_from_a_mixed_turn_keeps_the_language() -> None:
    first = detect_language("Salom, dostavka bormi?")
    assert first.language == Language.MIXED
    assert first.reply_language == Language.UZ_LATN
    second = detect_language("ok", default=Language.RU, previous_reply=first.reply_language)
    assert second.language == Language.UNKNOWN
    assert second.reply_language == Language.UZ_LATN


def test_string_values_are_accepted_for_default_and_previous_reply() -> None:
    detection = detect_language("?", default="ru", previous_reply="en")
    assert detection.reply_language == Language.EN


@pytest.mark.parametrize("text", [None, ["salom"], b"salom"], ids=["none", "list", "bytes"])
def test_non_string_text_raises_type_error(text: object) -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        detect_language(text)


def test_detection_is_frozen_and_validates() -> None:
    detection = detect_language("salom")
    with pytest.raises(FrozenInstanceError):
        detection.language = Language.RU
    with pytest.raises(ValueError):
        Detection(Language.MIXED, 0.5, {}, Language.MIXED)
    with pytest.raises(ValueError):
        Detection(Language.RU, 1.5, {}, Language.RU)


def test_detection_scores_are_read_only_and_detection_is_hashable() -> None:
    detection = detect_language("Salom, dostavka bormi?")
    with pytest.raises(TypeError):
        detection.scores["ru"] = 1.0
    same = detect_language("Salom, dostavka bormi?")
    assert detection == same
    assert hash(detection) == hash(same)
    assert len({detection, same, detect_language("Spasibo")}) == 2

    scores = {"uz_latn": 0.0, "uz_cyrl": 0.0, "ru": 1.0, "en": 0.0}
    built = Detection(Language.RU, 0.5, scores, Language.RU)
    scores["ru"] = 0.0
    assert built.scores["ru"] == 1.0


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
    language_module._cached_word_evidence.cache_clear()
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


def test_five_megabyte_input_is_fast() -> None:
    text = "Salom, narxi qancha? " * (5_000_000 // 21 + 1)
    assert len(text) >= 5_000_000
    # Only MAX_CHARS are read, so this is fast; the bound is generous for slow CI.
    assert _timed(text) < 0.2


def test_huge_words_never_become_cache_keys() -> None:
    cache = language_module._cached_word_evidence
    cache.cache_clear()
    detect_language("x" * 100_000)
    detect_language("салом " + "я" * 100_000)
    assert cache.cache_info().currsize == 1  # only "салом"


def test_one_huge_word_is_fast() -> None:
    assert _timed("a" * 10_000) < 0.1
    assert _timed("ў" * 5_000 + "x" * 5_000) < 0.1
