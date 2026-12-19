"""Data Rescue Project (DRP): data loading, feature groups and preprocessing.

Two candidate pools, both committed and frozen (decision 3):

* ``"broad"``: ``data_rescue_project/00_data/05_broad_nb.parquet`` (2,626 records; negatives drawn from
  federal and non-federal data.gov records without banned words; built by 05_negativeclass, including
  its cell-24 non-federal-pool bug - the committed file stays canonical).
* ``"sa"``: ``05_sa.parquet`` (2,514 records; same-agency negatives).

Split (decision 7): ``train_test_split(np.arange(n), test_size=0.2, stratify=label, random_state=42)``,
asserted to be 2,100 / 526 (broad) and 2,011 / 503 (sa). Positional indices are returned because the
06 notebooks index with ``df.iloc``.

Feature groups are those of ``06_01_modeling_broad`` cell 26 and ``06_02_modeling_sa`` cell 25 (identical
in both notebooks; checked). Dropped by the authors there: ``has_spatial``, ``n_themes`` (engagement),
``has_issued`` (temporal), ``has_bureau_code``, ``has_program_code``, ``has_temporal_info`` (completeness).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models import SEED, column_transformer, lr, tfidf
from .paths import DRP_DATA
from .text import normalize_title, topicalize_title

POOL_FILES = {"broad": "05_broad_nb.parquet", "sa": "05_sa.parquet"}
"""Committed modelling pools."""
DRP_SPLIT_SIZES = {"broad": (2100, 526), "sa": (2011, 503)}
"""Asserted train(+validation) / test sizes."""
TRACKER_FILE = DRP_DATA / "datarescuetracker.csv"
"""DRP tracker snapshot (``last_modified`` dates used by the approximate temporal split)."""
TARGET = "label"

# ----------------------------------------------------------------------------- feature groups (06_01 c26 / 06_02 c25)
DRP_FLAGGED = ["total_flagged_terms_total", "unique_flagged_words_total", "total_pen_terms_abstract",
               "total_nyt_terms_abstract", "has_flagged_word_total", "avg_repetition", "flagged_ratio"]
"""``flagged_cols`` (keyword risk; frozen committed columns, see :mod:`psar.keywords`)."""
DRP_TEXT_PROPS = ["desc_length", "title_length", "desc_word_count"]
"""``text_prop_cols``."""
DRP_ENGAGEMENT = ["popularity", "n_keywords"]
"""``engagement_cols``."""
DRP_TEMPORAL: list[str] = []
"""``temporal_cols`` (empty: ``has_issued`` was dropped)."""
DRP_COMPLETENESS = ["has_license", "has_periodicity", "has_landing_page", "org_type_federal"]
"""``completeness_cols``."""
DRP_ORG_CAT = ["org_type"]
DRP_ACCESS_CAT = ["dcat_access_level"]
DRP_NUM = DRP_FLAGGED + DRP_TEXT_PROPS + DRP_ENGAGEMENT + DRP_TEMPORAL + DRP_COMPLETENESS
"""``all_meta_num`` (16 columns)."""
DRP_CAT = DRP_ORG_CAT + DRP_ACCESS_CAT
"""``all_meta_cat``."""
EMB_COLS = ["title_embeddings_nomic", "desc_embeddings_nomic"]
"""nomic-embed-text-v1.5 columns, stacked title then description (06_01 c22: ``X_b4_full``)."""

ABLATION_CONDITIONS = {
    "text only": ([], []),
    "text + flagged risk": (DRP_FLAGGED, []),
    "text + text properties": (DRP_TEXT_PROPS, []),
    "text + engagement": (DRP_ENGAGEMENT, []),
    "text + completeness": (DRP_COMPLETENESS, []),
    "text + access level": ([], DRP_ACCESS_CAT),
    "text + org type": ([], DRP_ORG_CAT),
    "text + all metadata": (DRP_NUM, DRP_CAT),
}
"""Text + metadata-group ablation ``{name: (num_cols, cat_cols)}`` (06_01 c26 ``ablation_conditions``)."""
META_ABLATION_CONDITIONS = {
    "flagged terms": (DRP_FLAGGED, []),
    "text properties": (DRP_TEXT_PROPS, []),
    "engagement": (DRP_ENGAGEMENT, []),
    "completeness": (DRP_COMPLETENESS, []),
    "org type": ([], DRP_ORG_CAT),
    "access level": ([], DRP_ACCESS_CAT),
    "all numerical": (DRP_NUM, []),
    "all categorical": ([], DRP_CAT),
    "all metadata": (DRP_NUM, DRP_CAT),
}
"""Metadata-only ablation (06_01 c26 ``meta_ablation_conditions``)."""
FEATURE_GROUPS = {"Flagged terms": DRP_FLAGGED, "Text properties": DRP_TEXT_PROPS, "Engagement": DRP_ENGAGEMENT,
                  "Completeness": DRP_COMPLETENESS, "Org type": DRP_ORG_CAT, "Access level": DRP_ACCESS_CAT}
"""Metadata groups for SHAP group shares (text features form the ``Text`` group)."""
TABLE3_CONDITIONS = ["Text TF-IDF", "Metadata", "Text+Meta TF-IDF", "Text Emb", "Text+Meta Emb"]
"""Model-comparison conditions (06_01 c53 / 06_02 c52); also the keys in ``config/drp_*_optuna_best_params.json``."""


# ----------------------------------------------------------------------------- loading
def series_key(titles: pd.Series) -> pd.Series:
    """DRP "dataset series": ``topicalize_title(normalize_title(title))``; empty topic -> normalised title."""
    norm = titles.apply(normalize_title)
    s = norm.apply(topicalize_title)
    return s.where(s != "", norm)


def load_drp(pool: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a DRP pool and its split.

    Returns ``(df, train_idx, test_idx)``: the committed frame (plus a ``series`` column, see
    :func:`series_key`) and *positional* train / test indices (use ``df.iloc``).
    """
    if pool not in POOL_FILES:
        raise ValueError("pool must be 'broad' or 'sa'")
    df = pd.read_parquet(DRP_DATA / POOL_FILES[pool])
    idx = np.arange(len(df))
    tv, ts = train_test_split(idx, test_size=0.2, stratify=df[TARGET].values, random_state=SEED)
    assert (len(tv), len(ts)) == DRP_SPLIT_SIZES[pool]
    df["series"] = series_key(df["title"])
    return df, tv, ts


def drp_cv_folds(y, n_splits: int = 5, seed: int = SEED) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Notebook ``stratified_cv_splits``: ``(folds, test_idx)`` with folds as positional indices into the
    full frame (5-fold stratified CV over the training part only), as used by the 06 baselines/ablations."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    tv, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tv[a], tv[b]) for a, b in kf.split(tv, y[tv])]
    return folds, test_idx


def drp_embeddings(d: pd.DataFrame) -> np.ndarray:
    """Stack title and description embeddings into an ``(n, 1536)`` float32 matrix."""
    return np.hstack([np.vstack(d[c].tolist()) for c in EMB_COLS]).astype(np.float32)


# ----------------------------------------------------------------------------- preprocessing
def drp_meta_pre(num=DRP_NUM, cat=DRP_CAT) -> list[tuple]:
    """ColumnTransformer parts: numeric median impute + standardise; categorical dense one-hot."""
    t = []
    if num:
        t.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), list(num)))
    if cat:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)))
    return t


def drp_pipe(meta: bool = False, text_col: str | None = "all_text", num=None, cat=None) -> Pipeline:
    """TF-IDF (on ``text_col``; ``None`` = no text) + metadata -> balanced logistic regression.

    ``meta=True`` adds all metadata (:data:`DRP_NUM` + :data:`DRP_CAT`), as ``drp_pipe(True)`` in the
    revision robustness analyses. Pass ``num`` / ``cat`` explicitly for a metadata subset (overrides ``meta``).
    """
    if num is None and cat is None:
        num, cat = (DRP_NUM, DRP_CAT) if meta else ([], [])
    num, cat = list(num or []), list(cat or [])
    t = [("tfidf", tfidf(), text_col)] if text_col else []
    t += drp_meta_pre(num, cat) if (num or cat) else []
    return Pipeline([("pre", column_transformer(t)), ("lr", lr())])


def feature_group(name: str) -> str:
    """Map a transformed feature name (``tfidf__x``, ``emb3``, ``num__popularity``, ``cat__org_type_x``)
    to its SHAP group (``Text`` or a key of :data:`FEATURE_GROUPS`; ``Other`` otherwise)."""
    b = name.split("__", 1)[-1]
    if name.startswith("tfidf__") or name.startswith("emb"):
        return "Text"
    for g, cols in FEATURE_GROUPS.items():
        if any(b == c or b.startswith(c + "_") for c in cols):
            return g
    return "Other"


def table3_matrices(df: pd.DataFrame, train_idx, test_idx) -> dict:
    """Dense matrices for the DRP model-family comparison (06_01 c42-53 / 06_02 c41-52).

    Metadata (:data:`DRP_NUM` + :data:`DRP_CAT`) preprocessor and TF-IDF are fit on the training rows.
    Dtypes follow the notebooks (TF-IDF / metadata float64, embeddings float32, ``Text+Meta Emb`` cast to
    float32 as ``X_b6_full``). Returns ``{condition: (X_train, X_test)}`` for :data:`TABLE3_CONDITIONS`.
    """
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    meta = column_transformer(drp_meta_pre())
    meta_tr = meta.fit_transform(tr[DRP_NUM + DRP_CAT])
    meta_te = meta.transform(te[DRP_NUM + DRP_CAT])
    tf = tfidf()
    tf_tr = tf.fit_transform(tr["all_text"]).toarray()
    tf_te = tf.transform(te["all_text"]).toarray()
    emb_tr, emb_te = drp_embeddings(tr), drp_embeddings(te)
    return {
        "Text TF-IDF": (tf_tr, tf_te),
        "Metadata": (meta_tr, meta_te),
        "Text+Meta TF-IDF": (np.hstack([tf_tr, meta_tr]), np.hstack([tf_te, meta_te])),
        "Text Emb": (emb_tr, emb_te),
        "Text+Meta Emb": (np.hstack([emb_tr, meta_tr]).astype(np.float32),
                          np.hstack([emb_te, meta_te]).astype(np.float32)),
    }
