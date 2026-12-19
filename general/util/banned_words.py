"""Backwards-compatible shim: the keyword-risk feature function now lives in :mod:`psar.keywords`.

Old imports keep working::

    from general.util.banned_words import add_flagged_column_vectorized
    from util.banned_words import add_flagged_column_vectorized

``add_flagged_column`` (imported by the original ``data_rescue_project/01_data_prep_drp`` notebook,
which no longer existed here and raised ImportError) is provided as an alias of the same function.
Note that the alias produces the *current* column schema, not the older schema stored in
``drp_withdoi.csv``. Known matching bugs and the frozen-feature caveat are documented in
:mod:`psar.keywords`.
"""
from psar.keywords import add_flagged_column_vectorized, build_regex, load_words  # noqa: F401

add_flagged_column = add_flagged_column_vectorized

__all__ = ["add_flagged_column_vectorized", "add_flagged_column", "build_regex", "load_words"]
