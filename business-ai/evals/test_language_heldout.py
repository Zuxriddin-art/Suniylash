"""Held-out accuracy check for the language detector.

The messages in ``language_heldout.jsonl`` were written apart from the detector
and its unit tests. Never use them to tune the detector's rules (see README.md).
"""

import json
import os
from collections import Counter
from pathlib import Path

from suniylash_ai.core.language import Language, detect_language

DATA_FILE = Path(__file__).resolve().with_name("language_heldout.jsonl")
MIN_CASES = 30
MIN_ACCURACY = 0.85
REQUIRED_CLASSES = frozenset({"uz_latn", "uz_cyrl", "ru", "en", "mixed"})
# Missed texts are hidden by default so they never land in CI logs, where they could
# leak into rule tuning. Set EVALS_SHOW_MISSES=1 locally to list them.
SHOW_MISSES = os.environ.get("EVALS_SHOW_MISSES") == "1"


def load_cases() -> list[tuple[str, str]]:
    """Return the (text, expected) pairs, one per non-blank line of the data file."""
    cases: list[tuple[str, str]] = []
    with DATA_FILE.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            assert isinstance(row, dict) and set(row) == {"text", "expected"}, (
                f"line {number}: want exactly the keys 'text' and 'expected', got {row!r}"
            )
            text, expected = row["text"], row["expected"]
            assert isinstance(text, str) and text.strip(), f"line {number}: empty text"
            assert isinstance(expected, str), f"line {number}: 'expected' must be a string"
            cases.append((text, expected))
    return cases


def test_heldout_set_is_well_formed() -> None:
    cases = load_cases()
    labels = Counter(expected for _, expected in cases)
    valid = {language.value for language in Language} - {"unknown"}

    assert len(cases) >= MIN_CASES, f"need at least {MIN_CASES} cases, found {len(cases)}"
    invalid = sorted(set(labels) - valid)
    assert not invalid, f"labels that are 'unknown' or not a Language value: {invalid}"
    missing = sorted(REQUIRED_CLASSES - set(labels))
    assert not missing, f"classes with no cases: {missing}; label counts: {dict(labels)}"
    repeated = sorted(text for text, count in Counter(t for t, _ in cases).items() if count > 1)
    assert not repeated, f"texts listed more than once: {repeated}"


def test_detector_accuracy_on_heldout_set() -> None:
    cases = load_cases()
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    misses: list[tuple[str, str, str]] = []
    for text, expected in cases:
        got = detect_language(text).language
        totals[expected] += 1
        if got == Language(expected):
            correct[expected] += 1
        else:
            misses.append((expected, str(got), text))

    hits = sum(correct.values())
    overall = hits / len(cases)
    report = "\n".join(
        [
            f"overall accuracy {overall:.3f} ({hits}/{len(cases)}), required >= {MIN_ACCURACY}",
            "per-class accuracy:",
            *(
                f"  {label:<8} {correct[label] / totals[label]:.3f}"
                f" ({correct[label]}/{totals[label]})"
                for label in sorted(totals)
            ),
            f"misses: {len(misses)}",
            *(
                [f"  {miss!r}  # (expected, got, text)" for miss in misses]
                if SHOW_MISSES
                else ["  (texts hidden; set EVALS_SHOW_MISSES=1 to list them locally)"]
            ),
        ]
    )
    assert overall >= MIN_ACCURACY, report
    print(report)  # shown on a pass with `pytest evals -rP`
