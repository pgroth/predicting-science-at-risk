"""Keyword-risk ("flagged term") features from the PEN America and NYT banned-word lists.

:func:`add_flagged_column_vectorized` is the function that used to live in
``general/util/banned_words.py`` (that module is now a backwards-compatible shim re-exporting it).
It is moved here **unchanged in behaviour**: same word lists (``general/data/banned_words_PEN_2604.txt``
and ``general/data/banned_words.txt``), same regular expressions, same output columns.

Frozen feature columns
----------------------
The executed analysis notebooks do **not** call this function. They use the keyword columns that are
committed in the data files (``grant_witness/00_data/02_*_nomic.parquet``,
``data_rescue_project/00_data/05_broad_nb.parquet`` / ``05_sa.parquet``), because those reproduce the
published numbers. Those committed columns were **not** produced by this exact code: the stored
``total_*`` counts (and therefore ``has_flagged_terms_total``, ``avg_repetition`` and ``flagged_ratio``)
come from an older, *case-sensitive* counter, while the ``unique_*`` counts are case-insensitive
(see the reproducibility critique, item A3). Example: EPA abstracts are all upper case, so in the
committed GW data EPA has ``has_flagged_terms_total`` = 0.007 but ``has_flagged_word_total`` = 0.948;
re-running this function gives 0.948 for both. Re-running the upstream data-preparation notebooks
with this function therefore changes the keyword features and the numbers that depend on them.

Known matching bugs (documented, deliberately NOT fixed, so the upstream notebooks stay reproducible)
----------------------------------------------------------------------------------------------------
1. **Single word before phrase in the alternation.** The pattern is ``single words | phrases``. Regex
   alternation takes the first alternative that matches at a position, so a phrase whose first word is
   also a single-word entry (e.g. ``gender identity`` vs ``gender``, ``climate change`` vs ``climate``)
   is never matched as a phrase: it is counted (and listed in ``flagged_words_*``) as the single word.
2. **Phrases have no word boundaries.** Single words are wrapped in ``\\b...\\b`` but multi-word
   phrases are not, so a phrase also matches inside longer tokens (e.g. ``...transgender identity`` or
   ``sex workers`` for a phrase ``sex work``).
3. **Literal ``+`` and ``/`` entries.** List entries such as ``breastfeed + people`` or ``they/them``
   are escaped literally, so they only match that literal text (with a ``+`` sign), never the intended
   word combination; ``\\b`` next to a non-word character also behaves unexpectedly.
4. **PEN/NYT double counting.** ``total_flagged_terms_*`` = PEN count + NYT count, so a term that is on
   both lists is counted twice, whereas ``unique_flagged_words_*`` uses the union of matched words
   (and ``unique_flagged_words_total`` = abstract-unique + title-unique, double counting words that
   occur in both fields).
5. **Colour usage of "black".** ``Black`` is matched case-insensitively, so ``black carbon``,
   ``black hole``, ``black-legged tick`` etc. are counted as flagged terms.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .paths import GENERAL_DATA

PEN_WORDS_FILE: Path = GENERAL_DATA / "banned_words_PEN_2604.txt"
"""PEN America list (April 2026 version) used for the ``*_pen_*`` columns."""
NYT_WORDS_FILE: Path = GENERAL_DATA / "banned_words.txt"
"""New York Times list (2025-03-07 article) used for the ``*_nyt_*`` columns."""

FLAG_COLUMNS = [
    "total_pen_terms_abstract", "total_nyt_terms_abstract", "total_pen_terms_title", "total_nyt_terms_title",
    "total_flagged_terms_abstract", "total_flagged_terms_title",
    "unique_flagged_words_abstract", "unique_flagged_words_title",
    "unique_pen_words_abstract", "unique_nyt_words_abstract", "unique_pen_words_title", "unique_nyt_words_title",
    "flagged_words_all_abstract", "flagged_words_all_title",
    "total_flagged_terms_total", "unique_flagged_words_total",
    "has_flagged_word_total", "has_flagged_terms_total", "avg_repetition",
]
"""Columns added by :func:`add_flagged_column_vectorized`."""


def load_words(path: str | Path) -> list[str]:
    """Read a word list: strip, casefold, skip blank lines and ``#`` comments, de-duplicate and sort."""
    with open(path, encoding='utf-8') as f:
        return sorted(set(
            line.strip().casefold()
            for line in f
            if line.strip() and not line.startswith('#')
        ))


def build_regex(words: list[str]) -> re.Pattern:
    """Case-insensitive alternation: ``\\bword\\b`` for single words, then ``a\\s+b`` for phrases.

    Reproduces the original construction including its bugs (see the module docstring).
    """
    single = [r'\b' + re.escape(w) + r'\b' for w in words if ' ' not in w]
    phrases = [r'\s+'.join(re.escape(p) for p in w.split()) for w in words if ' ' in w]
    return re.compile('|'.join(single + phrases), flags=re.IGNORECASE)


def add_flagged_column_vectorized(df: pd.DataFrame, abstract_col: str = 'abstract',
                                  title_col: str = 'project_title',
                                  pen_words_file: str | Path = PEN_WORDS_FILE,
                                  nyt_words_file: str | Path = NYT_WORDS_FILE) -> pd.DataFrame:
    """Return a copy of ``df`` with keyword-risk count / flag columns added (see :data:`FLAG_COLUMNS`).

    ``abstract_col`` and ``title_col`` are filled with ``''`` where missing and cast to ``str`` in the
    returned copy. Counts use the PEN and NYT lists separately; ``total_flagged_*`` is their sum.
    Behaviour is identical to the former ``general/util/banned_words.add_flagged_column_vectorized``
    (known bugs are listed in the module docstring).
    """
    pen_words = load_words(pen_words_file)
    nyt_words = load_words(nyt_words_file)

    pen_regex = build_regex(pen_words)
    nyt_regex = build_regex(nyt_words)

    df = df.copy()

    # clean text
    df[abstract_col] = df[abstract_col].fillna('').astype(str)
    df[title_col] = df[title_col].fillna('').astype(str)

    # total counts
    df['total_pen_terms_abstract'] = df[abstract_col].str.count(pen_regex)
    df['total_nyt_terms_abstract'] = df[abstract_col].str.count(nyt_regex)

    df['total_pen_terms_title'] = df[title_col].str.count(pen_regex)
    df['total_nyt_terms_title'] = df[title_col].str.count(nyt_regex)

    df['total_flagged_terms_abstract'] = df['total_pen_terms_abstract'] + df['total_nyt_terms_abstract']
    df['total_flagged_terms_title'] = df['total_pen_terms_title'] + df['total_nyt_terms_title']

    # extract unique words
    pen_set = frozenset(pen_words)
    nyt_set = frozenset(nyt_words)
    _ws = re.compile(r'\s+')

    def extract_unique_fast(text_series, regex, word_set):
        def find_matches(text):
            return {_ws.sub(' ', m.lower()) for m in regex.findall(text)} & word_set
        return text_series.apply(find_matches)

    pen_abs_sets = extract_unique_fast(df[abstract_col], pen_regex, pen_set)
    nyt_abs_sets = extract_unique_fast(df[abstract_col], nyt_regex, nyt_set)
    pen_title_sets = extract_unique_fast(df[title_col], pen_regex, pen_set)
    nyt_title_sets = extract_unique_fast(df[title_col], nyt_regex, nyt_set)

    # combine
    all_abs_sets = pen_abs_sets.combine(nyt_abs_sets, lambda x, y: x | y)
    all_title_sets = pen_title_sets.combine(nyt_title_sets, lambda x, y: x | y)

    # store unique
    df['unique_flagged_words_abstract'] = all_abs_sets.apply(len)
    df['unique_flagged_words_title'] = all_title_sets.apply(len)

    df['unique_pen_words_abstract'] = pen_abs_sets.apply(len)
    df['unique_nyt_words_abstract'] = nyt_abs_sets.apply(len)

    df['unique_pen_words_title'] = pen_title_sets.apply(len)
    df['unique_nyt_words_title'] = nyt_title_sets.apply(len)

    # strings
    df['flagged_words_all_abstract'] = all_abs_sets.apply(lambda x: '; '.join(sorted(x)))
    df['flagged_words_all_title'] = all_title_sets.apply(lambda x: '; '.join(sorted(x)))

    # total aggregates
    df['total_flagged_terms_total'] = df['total_flagged_terms_abstract'] + df['total_flagged_terms_title']
    df['unique_flagged_words_total'] = df['unique_flagged_words_abstract'] + df['unique_flagged_words_title']

    # flags
    df['has_flagged_word_total'] = (df['unique_flagged_words_total'] > 0).astype(int)
    df['has_flagged_terms_total'] = (df['total_flagged_terms_total'] > 0).astype(int)

    # repetition
    df['avg_repetition'] = (
        df['total_flagged_terms_total'] / df['unique_flagged_words_total']
    ).replace([float('inf')], 0).fillna(0)

    return df
