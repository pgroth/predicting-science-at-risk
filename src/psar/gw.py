"""Grant Witness (GW): data loading, feature groups and preprocessing.

Canonical sample (``sample="full"``, decision 1 of the reproducibility plan): the four agencies with
abstracts (NIH, NSF, EPA, SAMHSA; CDC has no abstracts) from ``grant_witness/00_data/02_*_nomic.parquet``,
concatenated on their common columns, de-duplicated on ``abstract`` (10,700 grants), split 80/20
stratified on the target with seed 42 (8,560 / 2,140). Missing financial values are imputed with the
*training* medians, negative awards are clipped at 0 and missing ``org_state`` becomes ``"missing"``;
``start_year`` is not a feature (its missingness encodes the label for NIH).

``sample="paper"`` reproduces the original complete-case pipeline (buggy date parsing that turns every
EPA start date into NaT, ``start_year`` included, rows with any missing feature dropped). It is used only
by ``07_original_sample_check``.

Derived from ``general/revision/common.py`` (``load_gw``, ``gw_groups``, ``num_preprocessor``, ...),
``lr_analyses.py`` (conditions, SHAP groups) and ``gw_model_comparison.py`` (Table 3 feature matrices),
which mirror ``grant_witness/04_modeling.ipynb``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .models import SEED, column_transformer, lr, tfidf
from .paths import GW_DATA
from .text import normalize_title

AGENCIES = ["nih", "nsf", "epa", "samhsa"]
"""Agencies (file stems) included in the modelling sample; CDC is excluded (no abstracts)."""
TARGET = "target_adverse"
"""Binary target: status is ``Terminated`` or ``Frozen Funding``."""
ADVERSE_STATUSES = ["Terminated", "Frozen Funding"]
GW_SPLIT_SIZES = (8560, 2140)
"""Asserted train / test sizes of the 80/20 split (both samples split before any row filtering)."""

# ----------------------------------------------------------------------------- feature groups
FINANCIAL = ["award_amount", "award_outlaid", "award_remaining", "log_total_award"]
KEYWORD = ["total_flagged_terms_total", "total_flagged_terms_title", "has_flagged_terms_total",
           "total_nyt_terms_abstract", "total_nyt_terms_title", "total_pen_terms_abstract",
           "total_pen_terms_title", "avg_repetition", "flagged_ratio"]
TEXT_PROPS = ["text_len", "abstract_len", "title_len", "abstract_word_count"]
INST = ["org_state"]
TEMPORAL = ["start_year"]
"""Only used in the original ("paper") sample; ``load_gw`` returns it as ``temporal_cols``."""
ALL_NUM = FINANCIAL + KEYWORD + TEXT_PROPS
"""All numeric metadata of the corrected sample (``+ all metadata`` / ``Metadata only`` LR conditions)."""
OPT_NUM = FINANCIAL + KEYWORD
"""Numeric metadata used in the model-family comparison (04_modeling cell 86: ``opt_num``)."""
OPT_CAT = ["org_state", "agency"]
"""Categorical metadata used in the model-family comparison (04_modeling cell 88)."""
LOG_COLS = {"award_amount", "total_nyt_terms_title", "total_nyt_terms_abstract", "total_pen_terms_title",
            "total_pen_terms_abstract", "text_len", "abstract_len", "title_len", "abstract_word_count",
            "flagged_ratio", "total_flagged_terms_total", "total_flagged_terms_title", "has_flagged_terms_total"}
"""Columns that get median imputation -> log1p (clipped at 0) -> standardisation."""
STD_COLS = {"log_total_award", "start_year", "avg_repetition", "award_outlaid", "award_remaining"}
"""Columns that get median imputation -> standardisation."""
EMB_COLS = ["abstract_embeddings_nomic", "title_embeddings_nomic"]
"""nomic-embed-text-v1.5 embedding columns (768 each), stacked abstract then title."""

FEATURE_GROUPS = {"Keyword risk": KEYWORD, "Financial": FINANCIAL, "Temporal": TEMPORAL,
                  "Text properties": TEXT_PROPS, "Institutional": INST}
"""Metadata groups used for SHAP group shares (text features form the ``Text`` group)."""

TABLE3_CONDITIONS = {
    "Text TF-IDF": "text tf idf",
    "Metadata": "all metadata",
    "Text+Meta TF-IDF": "text tf idf + all meta",
    "Text Emb": "text emb",
    "Text+Meta Emb": "text emb + all meta",
}
"""Paper Table 3 condition -> condition key in ``config/gw_optuna_best_params.json`` (04_modeling cell 97)."""


# ----------------------------------------------------------------------------- dates
def parse_dates(s: pd.Series) -> pd.Series:
    """Parse mixed ``YYYY-MM-DD`` / ISO ``YYYY-MM-DDT00:00:00Z`` strings to tz-naive timestamps.

    This is the EPA date-parsing fix: plain ``pd.to_datetime(errors="coerce")`` on the mixed column
    returns NaT for every EPA date (and the original pipeline then dropped all EPA grants).
    """
    return pd.to_datetime(s, errors="coerce", format="ISO8601", utc=True).dt.tz_localize(None)


# ----------------------------------------------------------------------------- loading
def _load_dedup(sample: str) -> pd.DataFrame:
    """Concatenate the four agencies, add target / derived features, de-duplicate on abstract."""
    parts = {n: pd.read_parquet(GW_DATA / f"02_{n}_nomic.parquet") for n in AGENCIES}
    common = sorted(set.intersection(*(set(d.columns) for d in parts.values())))
    df = pd.concat([d[common] for d in parts.values()], ignore_index=True).drop(columns=["Unnamed: 0"], errors="ignore")
    df[TARGET] = df["status"].isin(ADVERSE_STATUSES).astype(int)
    df = df.drop_duplicates(subset="abstract")

    df["all_text"] = df["project_title"].fillna("") + " " + df["abstract"].fillna("")
    df["text_len"] = df["all_text"].str.split().str.len()
    df["abstract_len"] = df["abstract"].fillna("").str.len()
    df["title_len"] = df["project_title"].fillna("").str.len()
    df["abstract_word_count"] = df["abstract"].fillna("").str.split().str.len()
    df["avg_repetition"] = (df["total_flagged_terms_total"]
                            / df["unique_flagged_words_total"].replace(0, np.nan)).fillna(1.0)
    df["flagged_ratio"] = (df["total_flagged_terms_total"] / df["text_len"].replace(0, np.nan)).fillna(0)
    if sample == "paper":
        df["log_total_award"] = np.log1p(df["award_amount"])
        df["start_year"] = pd.to_datetime(df["start_date_original"], errors="coerce").dt.year  # original (buggy) parse
    else:
        df["log_total_award"] = np.log1p(df["award_amount"].clip(lower=0))
        df["start_year"] = parse_dates(df["start_date_original"]).dt.year
    df["start_date"] = parse_dates(df["start_date_original"])
    df["termination_dt"] = parse_dates(df["termination_date"])
    return df


def load_gw(sample: str = "full") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load the GW modelling sample and its train/test split.

    Parameters
    ----------
    sample : ``"full"`` (canonical corrected sample) or ``"paper"`` (original complete-case sample).

    Returns
    -------
    train, test : DataFrames (original row index kept), with ``all_text``, derived text properties,
        ``target_adverse``, parsed ``start_date`` / ``termination_dt`` and the committed keyword columns.
    temporal_cols : ``[]`` for ``"full"``, ``["start_year"]`` for ``"paper"``.

    The split is ``train_test_split(df.index, test_size=0.2, random_state=42, stratify=target)`` on the
    de-duplicated frame and is asserted to be 8,560 / 2,140. For ``"paper"`` rows with a missing required
    feature are dropped *after* splitting, as in the original notebook.
    """
    if sample not in ("full", "paper"):
        raise ValueError("sample must be 'full' or 'paper'")
    df = _load_dedup(sample)
    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    assert (len(tr_idx), len(te_idx)) == GW_SPLIT_SIZES
    tr, te = df.loc[tr_idx].copy(), df.loc[te_idx].copy()

    if sample == "paper":
        req = FINANCIAL + KEYWORD + TEMPORAL + TEXT_PROPS + INST + ["abstract", "all_text"]
        tr, te = tr.dropna(subset=req), te.dropna(subset=req)
        temporal = list(TEMPORAL)
    else:
        for c in ["award_amount", "award_outlaid", "award_remaining"]:
            med = tr[c].median()
            tr[c], te[c] = tr[c].fillna(med), te[c].fillna(med)
        for d in (tr, te):
            d["award_amount"] = d["award_amount"].clip(lower=0)
            d["log_total_award"] = np.log1p(d["award_amount"])
            d["org_state"] = d["org_state"].fillna("missing")
        temporal = []
    return tr, te, temporal


def load_gw_all(sample: str = "full") -> pd.DataFrame:
    """All 10,700 de-duplicated grants as one frame: ``concat([train, test])`` from :func:`load_gw`.

    Row order is train then test (the order used by the revision analyses; grouped / leave-one-agency-out
    CV results depend on it). A ``split`` column (``"train"`` / ``"test"``) is added. Financial values are
    imputed with the *training-split* medians (as in the revision robustness analyses) and dates are
    parsed with :func:`parse_dates` (``start_date``, ``termination_dt``).
    """
    tr, te, _ = load_gw(sample)
    return pd.concat([tr.assign(split="train"), te.assign(split="test")])


def gw_embeddings(d: pd.DataFrame) -> np.ndarray:
    """Stack abstract and title embeddings into an ``(n, 1536)`` float32 matrix."""
    return np.hstack([np.vstack(d[c].tolist()) for c in EMB_COLS]).astype(np.float32)


def gw_groups(d: pd.DataFrame) -> np.ndarray:
    """Near-duplicate clusters: connected components of grants sharing a normalised title or a grant id.

    Returns integer group labels numbered in order of first appearance (deterministic across runs;
    the revision script used Python ``hash()`` of tuples, which is salted per process, so its group
    labels - and hence ``StratifiedGroupKFold`` folds - could differ between runs).
    """
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    titles = d["project_title"].fillna("").map(normalize_title)
    for i, (t, g) in enumerate(zip(titles, d["grant_id"].astype(str))):
        a = find(("row", i))
        if t:
            parent[a] = find(("t", t))
            a = find(a)
        if g and g != "nan":
            parent[find(("g", g))] = a
    roots = [find(("row", i)) for i in range(len(d))]
    return pd.factorize(pd.Series([repr(r) for r in roots]))[0]


# ----------------------------------------------------------------------------- preprocessing
def _log1p_clip(x):
    return np.log1p(np.clip(x, 0, None))


def num_preprocessor(num_cols: list[str]) -> list[tuple]:
    """ColumnTransformer parts for numeric GW columns (04_modeling ``num_preprocessor``).

    :data:`LOG_COLS`: median impute -> ``log1p`` (clipped at 0 so negative awards do not become NaN) ->
    standardise. :data:`STD_COLS`: median impute -> standardise. Other columns are ignored.
    """
    lc = [c for c in num_cols if c in LOG_COLS]
    sc = [c for c in num_cols if c in STD_COLS]
    parts = []
    if lc:
        parts.append(("log_num", make_pipeline(SimpleImputer(strategy="median"),
                                               FunctionTransformer(_log1p_clip, feature_names_out="one-to-one"),
                                               StandardScaler()), lc))
    if sc:
        parts.append(("std_num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), sc))
    return parts


def cat_encoder(cols: list[str]) -> tuple:
    """ColumnTransformer part: constant ``"missing"`` imputation + dense one-hot (unknown ignored)."""
    return ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                 OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cols)


def meta_transformers(num: list[str] | tuple = (), cat: list[str] | tuple = ()) -> list[tuple]:
    """ColumnTransformer parts for a metadata block (numeric via :func:`num_preprocessor`, categorical one-hot)."""
    return (num_preprocessor(list(num)) if num else []) + ([cat_encoder(list(cat))] if cat else [])


def gw_pipe(num=(), cat=(), text_col: str | None = "all_text") -> Pipeline:
    """TF-IDF (on ``text_col``; ``None``/``False`` = no text, ``True`` = ``"all_text"``) + metadata ->
    balanced logistic regression. Covers both ``gw_pipe(num, cat, text)`` of lr_analyses.py and
    ``gw_pipe(num, cat, text_col=...)`` of robustness_analyses.py."""
    if text_col is True:
        text_col = "all_text"
    t = [("tfidf", tfidf(), text_col)] if text_col else []
    t += meta_transformers(num, cat)
    return Pipeline([("pre", column_transformer(t)), ("lr", lr())])


def gw_conditions(temporal: list[str] | None = None) -> list[tuple[str, list, list, bool]]:
    """LR refit / ablation conditions ``(name, num_cols, cat_cols, include_text)`` (paper Table 13).

    ``+ temporal`` only appears when ``temporal`` is non-empty (original sample).
    """
    temporal = list(temporal or [])
    allnum = FINANCIAL + KEYWORD + temporal + TEXT_PROPS
    c = [("Text only", [], [], True), ("+ financial", FINANCIAL, [], True), ("+ keyword risk", KEYWORD, [], True)]
    if temporal:
        c.append(("+ temporal", temporal, [], True))
    c += [("+ institutional", [], INST, True), ("+ text properties", TEXT_PROPS, [], True),
          ("+ all metadata", allnum, INST, True), ("Metadata only", allnum, INST, False)]
    return c


def feature_group(name: str) -> str:
    """Map a transformed feature name (``tfidf__x``, ``emb12``, ``log_num__award_amount``, ``cat__org_state_CA``)
    to its SHAP group (``Text``, ``Keyword risk``, ``Financial``, ``Temporal``, ``Text properties``,
    ``Institutional``; ``Other`` otherwise, e.g. ``agency`` one-hots)."""
    b = name.split("__", 1)[-1]
    if name.startswith("tfidf__") or name.startswith("emb"):
        return "Text"
    for g, cols in FEATURE_GROUPS.items():
        if any(b == c or b.startswith(c + "_") for c in cols):
            return g
    return "Other"


def table3_matrices(tr: pd.DataFrame, te: pd.DataFrame, temporal: list[str] | None = None) -> dict:
    """Dense feature matrices for the model-family comparison (paper Table 3 / Table 15).

    Mirrors 04_modeling cells 86-97: metadata = :data:`OPT_NUM` (+ temporal) via :func:`num_preprocessor`
    plus one-hot ``org_state`` and ``agency``; TF-IDF 10k (1-2 grams, sublinear, English stop words)
    fit on the training split; embeddings from :func:`gw_embeddings`. Dtypes follow
    ``general/revision/gw_model_comparison.py`` (TF-IDF and embeddings float32, metadata float64, so the
    combined matrices are float64); tree models bin features, so dtype changes can move results slightly.

    Returns ``{paper_condition: (X_train, X_test)}`` for the keys of :data:`TABLE3_CONDITIONS`.
    """
    num = OPT_NUM + list(temporal or [])
    meta = column_transformer(num_preprocessor(num) + [cat_encoder(OPT_CAT)])
    meta_tr = meta.fit_transform(tr[num + OPT_CAT])  # float64, as in gw_model_comparison.py
    meta_te = meta.transform(te[num + OPT_CAT])
    tf = tfidf()
    tf_tr = tf.fit_transform(tr["all_text"]).toarray().astype(np.float32)
    tf_te = tf.transform(te["all_text"]).toarray().astype(np.float32)
    emb_tr, emb_te = gw_embeddings(tr), gw_embeddings(te)
    return {
        "Text TF-IDF": (tf_tr, tf_te),
        "Metadata": (meta_tr, meta_te),
        "Text+Meta TF-IDF": (np.hstack([tf_tr, meta_tr]), np.hstack([tf_te, meta_te])),
        "Text Emb": (emb_tr, emb_te),
        "Text+Meta Emb": (np.hstack([emb_tr, meta_tr]), np.hstack([emb_te, meta_te])),
    }
