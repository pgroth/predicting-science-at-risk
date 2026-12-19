"""Text normalisation and masking helpers shared by both studies.

* :func:`normalize_title` / :func:`topicalize_title` come from ``data_rescue_project/03_deduplication``
  (also copied into ``general/dataset_statistics.py``). ``topicalize_title`` gives the DRP "dataset
  series" key (years, fiscal years, quarters, versions, US states and months removed).
* The masking helpers come from ``general/revision/robustness_analyses.py`` ("mask" analysis): they
  remove institution / publisher / place names (and optionally grant-mechanism words) from the text
  before TF-IDF, to test whether the text models only recognise *who* rather than *what*.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

US_STATES = {
    'alabama', 'alaska', 'arizona', 'arkansas', 'california', 'colorado', 'connecticut', 'delaware', 'florida',
    'georgia', 'hawaii', 'idaho', 'illinois', 'indiana', 'iowa', 'kansas', 'kentucky', 'louisiana', 'maine',
    'maryland', 'massachusetts', 'michigan', 'minnesota', 'mississippi', 'missouri', 'montana', 'nebraska',
    'nevada', 'new hampshire', 'new jersey', 'new mexico', 'new york', 'north carolina', 'north dakota', 'ohio',
    'oklahoma', 'oregon', 'pennsylvania', 'rhode island', 'south carolina', 'south dakota', 'tennessee', 'texas',
    'utah', 'vermont', 'virginia', 'washington', 'west virginia', 'wisconsin', 'wyoming', 'al', 'ak', 'az', 'ar',
    'ca', 'co', 'ct', 'de', 'fl', 'ga', 'hi', 'id', 'il', 'in', 'ia', 'ks', 'ky', 'la', 'me', 'md', 'ma', 'mi',
    'mn', 'ms', 'mo', 'mt', 'ne', 'nv', 'nh', 'nj', 'nm', 'ny', 'nc', 'nd', 'oh', 'ok', 'or', 'pa', 'ri', 'sc',
    'sd', 'tn', 'tx', 'ut', 'vt', 'va', 'wa', 'wv', 'wi', 'wy', 'dc',
}
"""US state names and postal codes removed by :func:`topicalize_title` (single tokens only match)."""

MONTHS = {'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
          'november', 'december', 'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'}
"""Month names / abbreviations removed by :func:`topicalize_title`."""


def normalize_title(t) -> str:
    """Lower-case, map separators (``-/\\|_``) to spaces, drop other punctuation, squeeze whitespace."""
    if not t or not isinstance(t, str):
        return ''
    t = t.lower().strip()
    t = re.sub(r'[-/\\|_]+', ' ', t)
    t = re.sub(r'[^a-z0-9\s]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def topicalize_title(t) -> str:
    """Topic key of a title: drop years, FY/quarter/version markers, US states and months.

    Applied to the output of :func:`normalize_title` this is the DRP "dataset series" key.
    """
    if not t or not isinstance(t, str):
        return ''
    t = t.lower().strip()
    t = re.sub(r'\b(19|20)\d{2}\b', '', t)
    t = re.sub(r'\bfy\s?\d{2,4}\b', '', t)
    t = re.sub(r'\bq[1-4]\b', '', t)
    t = re.sub(r'\bv\d+(\.\d+)*\b', '', t)
    t = re.sub(r'\b(version|edition|release|update|rev)\s*\d*\b', '', t)
    tokens = [tok for tok in t.split() if tok not in US_STATES and tok not in MONTHS]
    t = re.sub(r'[^a-z0-9\s]', '', ' '.join(tokens))
    return re.sub(r'\s+', ' ', t).strip()


# ----------------------------------------------------------------------------- masking (robustness)
MASK_STATE_TOKENS = frozenset([
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida",
    "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska",
    "nevada", "hampshire", "jersey", "mexico", "york", "carolina", "dakota", "ohio", "oklahoma", "oregon",
    "pennsylvania", "rhode", "tennessee", "texas", "utah", "vermont", "virginia", "washington", "wisconsin",
    "wyoming", "puerto", "rico", "guam"])
"""Single-token state / territory names removed in the masked-text analysis."""

MASK_GENERIC_WORDS = frozenset([
    "university", "college", "institute", "institutes", "school", "center", "centre", "research", "health",
    "medical", "medicine", "science", "sciences", "foundation", "hospital", "national", "american",
    "society", "association", "community", "services", "council", "department", "state", "public",
    "children", "technology", "care", "group", "inc", "llc", "corporation", "corp", "regents", "trustees",
    "board", "program", "education", "studies", "system", "systems", "network", "clinic", "mental",
    "behavioral", "family", "development", "international", "global", "environmental", "water", "energy",
    "general", "memorial", "academy", "agency", "office", "county", "city", "tribe", "nation"])
"""Generic organisation words that are *kept* (not treated as identifying name tokens)."""

MASK_ADMIN_WORDS = frozenset([
    "supplement", "supplements", "supplemental", "administrative", "agreement", "agreements", "cooperative",
    "parent", "award", "awards", "grant", "grants", "grantee", "funding", "fund", "funded", "noso", "nofo",
    "r01", "r21", "u01", "u54", "p30", "p50", "k01", "k99", "f31", "t32", "diversity supplement"])
"""Grant-mechanism / administrative words removed in the strictest masking variant."""

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
"""Tokeniser used for masking (same pattern as scikit-learn's default ``token_pattern``)."""


def name_tokens(values: Iterable | pd.Series) -> set[str]:
    """Distinctive lower-cased tokens of organisation / place names.

    English stop words, :data:`MASK_GENERIC_WORDS` and pure digits are excluded.
    """
    s: set[str] = set()
    for v in pd.Series(list(values) if not isinstance(values, pd.Series) else values).dropna().unique():
        s.update(t for t in TOKEN_RE.findall(str(v).lower())
                 if t not in ENGLISH_STOP_WORDS and t not in MASK_GENERIC_WORDS and not t.isdigit())
    return s


def mask_tokens(text: str, drop: set[str] | frozenset[str]) -> str:
    """Lower-case and tokenise ``text`` and drop every token in ``drop``."""
    return " ".join(t for t in TOKEN_RE.findall(str(text).lower()) if t not in drop)


def make_masker(drop: set[str] | frozenset[str]) -> Callable[[str], str]:
    """Return ``text -> mask_tokens(text, drop)`` for use with ``Series.map``."""
    return lambda text: mask_tokens(text, drop)
