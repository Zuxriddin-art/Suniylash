"""Held-out accuracy check for product search on the demo shop catalog.

The queries in ``catalog_search_heldout.jsonl`` were written apart from the search code
and its unit tests. Never use them to tune the search rules (see README.md).
"""

import csv
import io
import json
import os
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

from suniylash_ai.catalog import parse_catalog_csv, search

DATA_FILE = Path(__file__).resolve().with_name("catalog_search_heldout.jsonl")
MIN_CASES = 40
MIN_ACCURACY = 0.85
TOP_K = 3
# "none" queries ask for things the shop does not sell: the search must return [] for them.
NO_MATCH = "none"
MIN_NO_MATCH_CASES = 5
MIN_NO_MATCH_HITS = 5
GROUPS = ("uz_latn", "uz_cyrl", "ru", "ru_translit", "en", NO_MATCH)
# Missed queries are hidden by default so they never land in CI logs, where they could
# leak into rule tuning. Set EVALS_SHOW_MISSES=1 locally to list them.
SHOW_MISSES = os.environ.get("EVALS_SHOW_MISSES") == "1"


class Case(NamedTuple):
    line: int
    query: str
    expected: frozenset[str]  # SKUs that count as a right answer; empty for "none"
    group: str


def demo_catalog_text() -> str:
    return files("suniylash_ai.demo").joinpath("catalog.csv").read_text("utf-8")


def load_cases() -> list[Case]:
    """Return one case per non-blank line of the data file."""
    cases: list[Case] = []
    with DATA_FILE.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            assert isinstance(row, dict) and set(row) == {"query", "expected", "group"}, (
                f"line {number}: want exactly the keys 'query', 'expected' and 'group'"
            )
            query, expected, group = row["query"], row["expected"], row["group"]
            assert isinstance(query, str) and query.strip(), f"line {number}: empty query"
            assert isinstance(expected, list) and all(isinstance(s, str) for s in expected), (
                f"line {number}: 'expected' must be a list of SKU strings"
            )
            assert len(set(expected)) == len(expected), f"line {number}: a SKU is listed twice"
            assert group in GROUPS, f"line {number}: group {group!r} is not one of {GROUPS}"
            assert (group == NO_MATCH) == (not expected), (
                f"line {number}: an empty 'expected' goes with group {NO_MATCH!r}, and only it"
            )
            cases.append(Case(number, query, frozenset(expected), group))
    return cases


def test_heldout_set_is_well_formed() -> None:
    cases = load_cases()
    groups = Counter(case.group for case in cases)
    catalog_skus = {row["sku"] for row in csv.DictReader(io.StringIO(demo_catalog_text()))}

    assert len(cases) >= MIN_CASES, f"need at least {MIN_CASES} cases, found {len(cases)}"
    empty = [group for group in GROUPS if not groups[group]]
    assert not empty, f"groups with no cases: {empty}; group counts: {dict(groups)}"
    assert groups[NO_MATCH] >= MIN_NO_MATCH_CASES, (
        f"need at least {MIN_NO_MATCH_CASES} {NO_MATCH!r} cases, found {groups[NO_MATCH]}"
    )
    unknown = sorted({sku for case in cases for sku in case.expected} - catalog_skus)
    assert not unknown, f"expected SKUs that are not in the demo catalog: {unknown}"
    # Report repeats by line number so query texts stay out of CI logs.
    first_line: dict[str, int] = {}
    repeats: list[str] = []
    for case in cases:
        key = " ".join(case.query.casefold().split())
        if key in first_line:
            repeats.append(f"line {case.line} repeats line {first_line[key]}")
        else:
            first_line[key] = case.line
    assert not repeats, f"queries listed more than once: {repeats}"


def test_search_accuracy_on_heldout_set() -> None:
    products = parse_catalog_csv(demo_catalog_text())
    cases = load_cases()
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    misses: list[tuple[str, list[str], list[str], str]] = []
    for case in cases:
        got = [product.sku for product in search(products, case.query, limit=TOP_K)][:TOP_K]
        # A hit is any right SKU in the top 3, or no results at all for a "none" query.
        hit = bool(case.expected & set(got)) if case.expected else not got
        totals[case.group] += 1
        if hit:
            correct[case.group] += 1
        else:
            misses.append((case.group, sorted(case.expected), got, case.query))

    hits = sum(correct.values())
    overall = hits / len(cases)
    no_match_hits = correct[NO_MATCH]
    report = "\n".join(
        [
            f"overall accuracy {overall:.3f} ({hits}/{len(cases)}), required >= {MIN_ACCURACY}",
            f"{NO_MATCH!r} queries answered with []: {no_match_hits}/{totals[NO_MATCH]},"
            f" required >= {MIN_NO_MATCH_HITS}",
            f"per-group accuracy (hit: a right SKU in the top {TOP_K}; for {NO_MATCH!r}: []):",
            *(
                f"  {group:<11} {correct[group] / totals[group]:.3f}"
                f" ({correct[group]}/{totals[group]})"
                for group in GROUPS
                if totals[group]
            ),
            f"misses: {len(misses)}",
            *(
                [f"  {miss!r}  # (group, expected, got, query)" for miss in misses]
                if SHOW_MISSES
                else ["  (queries hidden; set EVALS_SHOW_MISSES=1 to list them locally)"]
            ),
        ]
    )
    assert overall >= MIN_ACCURACY, report
    assert no_match_hits >= MIN_NO_MATCH_HITS, report
    print(report)  # shown on a pass with `pytest evals -rP`
