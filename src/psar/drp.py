"""Data Rescue Project (DRP): data loading, feature groups and preprocessing.

Data snapshots (:data:`psar.paths.SNAPSHOTS`): every loader takes ``snapshot=None`` = the active snapshot
(environment variable ``PSAR_DRP_SNAPSHOT``, default ``"2026-12"``).

* ``"2026-02"`` (paper): the two committed, frozen pools described below, read exactly as before.
* ``"2026-12"`` (re-crawl, corrected construction): ``snapshots/2026-12/05_broad.parquet`` and
  ``05_sa.parquet``, same schema as ``05_broad_nb`` (plus extra columns). The split uses the same
  ``train_test_split(0.2, stratify, seed 42)``; its sizes are computed (:func:`split_sizes`), not asserted.

Paper-snapshot pools (2026-02), both committed and frozen (decision 3):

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
from .paths import DRP_DATA, PAPER_SNAPSHOT, resolve_snapshot, snapshot_dir
from .text import normalize_title, topicalize_title

POOL_FILES = {"broad": "05_broad_nb.parquet", "sa": "05_sa.parquet"}
"""Committed modelling pools of the paper snapshot ``2026-02`` (in ``data_rescue_project/00_data/``)."""
SNAPSHOT_POOL_FILES = {"broad": "05_broad.parquet", "sa": "05_sa.parquet"}
"""Modelling pools of the other snapshots (in ``snapshot_dir(snapshot)``)."""
DRP_SPLIT_SIZES = {"broad": (2100, 526), "sa": (2011, 503)}
"""Asserted train(+validation) / test sizes of the paper snapshot ``2026-02``."""
_SPLIT_SIZES: dict[tuple[str, str], tuple[int, int]] = {(PAPER_SNAPSHOT, k): v for k, v in DRP_SPLIT_SIZES.items()}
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
HARVEST_ARTEFACT_COLS = ["has_spatial", "last_harvested_date"]
"""Columns that describe the harvest / catalogue record rather than the dataset (plan C6). They are present in
the pools but are not model inputs (asserted below)."""
POPULARITY_COLS = ["popularity"]
"""data.gov page views (an engagement signal); drop it with ``drop=POPULARITY_COLS`` in :func:`meta_columns`,
:func:`drop_features` or :func:`table3_matrices` for the engagement ablation."""
assert not set(HARVEST_ARTEFACT_COLS) & set(DRP_NUM + DRP_CAT), "harvest artefacts must not be features"

TABLE3_CONDITIONS = ["Text TF-IDF", "Metadata", "Text+Meta TF-IDF", "Text Emb", "Text+Meta Emb"]
"""Model-comparison conditions (06_01 c53 / 06_02 c52); also the keys in ``config/drp_*_optuna_best_params.json``."""

# ----------------------------------------------------------------------------- publisher / agency identity
CDC = "Centers for Disease Control and Prevention"
"""Agency key (and, in the paper snapshot 2026-02, the single publisher string) of the CDC."""
CDC_BUREAU = "009:20"
"""OMB bureau code of the CDC."""
CDC_PUBLISHER_RE = (r"\bcdc\b|@cdc\.gov|centers for disease control|national center for health statistics|\bnchs\b|"
                    r"\bncird\b|nccdphp|ncipc|corvd|dhdsp|\bnwss\b")
"""Publisher strings of CDC records in the re-harvested catalogue (2026-12): the agency, its centres (NCHS, NCIRD,
NCCDPHP, NCIPC, ...), programmes and the data.cdc.gov (Socrata) account e-mails ``xxxx@cdc.gov``."""
CDC_URL_RE = r"(?:^|[/.@])cdc\.gov\b"
"""``identifier`` or ``dcat_landing_page`` on a cdc.gov host (data.cdc.gov, www.cdc.gov)."""
AGENCY_BUREAUS = {
    "024:070": "Federal Emergency Management Agency",
    "485:00": "AmeriCorps",
    "026:00": "National Aeronautics and Space Administration",
}
"""Bureau codes whose records are merged into one agency key, whatever their publisher string. Chosen from the 2026-12
pools, where these agencies are split over many publisher strings (FEMA directorates, AmeriCorps / CNCS offices and
staff names, NASA data centres). Bureau codes are NOT used in general: they are inconsistent within some publishers
(the VA uses 029:00 / 029:15 / 029:25 / 029:40, BTS 021:00 / 021:04 / 010:25) and some codes group grant recipients
(019:20 contains universities and companies)."""
AGENCY_PUBLISHER_RE = {
    "Federal Emergency Management Agency": r"^fema\b",
    "AmeriCorps": r"americorps|\bcncs\b|corporation for national and community service",
}
"""Publisher-string patterns of the merged agencies (records without the bureau code)."""
_HHS_RE = r"health (?:&|and) human services"
UMBRELLA_ORGS = frozenset({
    "Department of the Interior", "U.S. Department of Health & Human Services", "Department of Commerce",
    "National Oceanic and Atmospheric Administration, Department of Commerce", "Department of Energy",
    "Department of Agriculture", "Department of Education", "Department of Transportation", "Department of Justice",
    "Department of Labor", "Department of Homeland Security", "Department of the Treasury", "Department of State",
    "Department of Defense", "Department of Housing and Urban Development", "Federal Geographic Data Committee",
})
"""Federal data.gov organisations (``org_name``) whose records are NOT merged into one agency key (rule 3 of
:func:`agency_key`): cabinet departments with several distinct bureaus / administrations (Interior = USGS, NPS, FWS,
BLM, ...; HHS = CDC, CMS, SAMHSA, ...; Transportation = BTS, FHWA, FRA, ...; Energy = EIA, national laboratories and
universities; HUD is kept conservatively) and harvest aggregators whose records name other publishers (FGDC; NOAA,
whose organisation carries IOOS partners such as TAMU or Axiom Data Science). Their records keep the publisher-string
key. The Department of Veterans Affairs is deliberately NOT listed: its sub-units (National Center for Veterans
Analysis and Statistics = "State Summaries Review Team", National Center for PTSD) are offices of one agency."""
ORG_AGENCY_ALIASES = {
    "U.S. Department of Labor Bureau of Labor Statistics": "Bureau of Labor Statistics",
    "U.S. Census Bureau, Department of Commerce": "U.S. Census Bureau",
}
"""Agency-key names of organisations whose data.gov ``org_name`` differs from the publisher string used for the same
agency under an umbrella organisation (so both map to one key)."""
GENERIC_PUBLISHER_RE = (r"^(?:office of the (?:secretary|director|administrator|chief [a-z ]*officer)|unspecified|"
                        r"not applicable|n/?a|none|unknown|)$")
"""Publisher strings that do not name an agency (they occur under several organisations): qualified with the
organisation, e.g. "Office of the Secretary (Department of Education)"."""


def _bureau_codes(df: pd.DataFrame) -> pd.Series:
    if "dcat_bureau_code" not in df:
        return pd.Series([[] for _ in range(len(df))], index=df.index)
    return df["dcat_bureau_code"].map(lambda x: [] if x is None or isinstance(x, float) else [str(c) for c in x])


def is_cdc(df: pd.DataFrame) -> pd.Series:
    """CDC records, one definition for every DRP analysis (07, 09, 05b sampling).

    A record is CDC if its bureau code is ``009:20`` (:data:`CDC_BUREAU`), or if it is an HHS record (``org_name``
    = U.S. Department of Health & Human Services, or a ``009:`` bureau code) whose publisher matches
    :data:`CDC_PUBLISHER_RE` or whose ``identifier`` / ``dcat_landing_page`` is on a cdc.gov host
    (:data:`CDC_URL_RE`). In the paper snapshot (2026-02) this equals ``publisher == CDC`` on the modelling pools;
    the paper analyses keep the publisher-string definition.
    """
    codes = _bureau_codes(df)
    col = lambda c: df[c].fillna("").astype(str) if c in df else pd.Series("", index=df.index)
    hhs = col("org_name").str.contains(_HHS_RE, case=False, regex=True) | codes.map(
        lambda cs: any(c.startswith("009:") for c in cs))
    by_pub = col("publisher").str.contains(CDC_PUBLISHER_RE, case=False, regex=True)
    by_url = (col("identifier").str.lower().str.contains(CDC_URL_RE, regex=True)
              | col("dcat_landing_page").str.lower().str.contains(CDC_URL_RE, regex=True))
    return codes.map(lambda cs: CDC_BUREAU in cs) | (hhs & (by_pub | by_url))


def normalize_publisher(s: pd.Series) -> pd.Series:
    """Light publisher-string normalisation: a trailing acronym in brackets is dropped ("Bureau of Transportation
    Statistics (BTS)" -> "Bureau of Transportation Statistics"), "/" separators and runs of white space become one
    space ("HHS/ASPA" -> "HHS ASPA")."""
    s = s.fillna("").astype(str)
    s = s.str.replace(r"\s*\([A-Z][A-Za-z&.\- ]{0,15}\)\s*$", "", regex=True)
    s = s.str.replace(r"\s*/\s*", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def agency_key(df: pd.DataFrame) -> pd.Series:
    """Agency identity of each record: the PRIMARY publisher key of the DRP publisher analyses (identity baselines,
    publisher-grouped CV, leave-one-publisher-out, per-publisher errors) and the outer stratum of the same-agency
    negative sampling (05b) on re-crawled snapshots.

    The data.gov publisher string is fragmented in the 2026-12 re-harvest: CDC records name a centre, a programme,
    a Socrata account e-mail or a person (81 strings for the CDC records of the pool-schema-2 SA pool, 53 in the
    schema-3 pool, whose negatives are matched per string (05b dry run); 2 in 2026-02),
    FEMA records a directorate, NASA records a data centre, VA records an office. Rules, in order of precedence:

    1. :func:`is_cdc` -> :data:`CDC`;
    2. bureau code in :data:`AGENCY_BUREAUS`, or publisher matching :data:`AGENCY_PUBLISHER_RE` -> that agency;
    3. a federal record (``org_type`` "Federal Government") whose ``org_name`` is a single agency, i.e. not in
       :data:`UMBRELLA_ORGS` -> the ``org_name`` (via :data:`ORG_AGENCY_ALIASES`): VA offices -> Department of
       Veterans Affairs, EPA offices and regions -> EPA, NCSES -> NSF, GSA services -> GSA, USITC offices -> USITC;
    4. a publisher string that names no agency (:data:`GENERIC_PUBLISHER_RE`, e.g. "Office of the Secretary") ->
       "<publisher> (<org_name>)";
    5. otherwise the publisher string, normalised by :func:`normalize_publisher`.

    The raw publisher string stays available as ``publisher`` (secondary baseline, labelled "raw publisher string");
    :func:`publisher_stratum` is the within-agency stratum of the 05b same-agency sampler. The paper snapshot
    (2026-02) analyses use the raw string, as published.
    """
    blank = pd.Series("", index=df.index)
    pub = df["publisher"].fillna("").astype(str) if "publisher" in df else blank
    org = df["org_name"].fillna("").astype(str) if "org_name" in df else blank
    otype = df["org_type"].fillna("").astype(str) if "org_type" in df else blank
    key = normalize_publisher(pub)
    generic = key.str.fullmatch(GENERIC_PUBLISHER_RE, case=False)
    key = key.mask(generic & (org != ""), key + " (" + org + ")")
    single_org = otype.str.lower().eq("federal government") & (org != "") & ~org.isin(UMBRELLA_ORGS)
    key = key.mask(single_org, org.map(lambda o: ORG_AGENCY_ALIASES.get(o, o)))
    codes = _bureau_codes(df)
    for name, pat in AGENCY_PUBLISHER_RE.items():
        key = key.mask(pub.str.contains(pat, case=False, regex=True), name)
    for code, name in AGENCY_BUREAUS.items():
        key = key.mask(codes.map(lambda cs, c=code: c in cs), name)
    return key.mask(is_cdc(df), CDC).rename("agency")


def publisher_stratum(df: pd.DataFrame) -> pd.Series:
    """Within-agency stratum of the same-agency sampler (05b, pool schema 3): the publisher string, normalised by
    :func:`normalize_publisher` and case-folded ("HHS/ASPA" = "HHS ASPA", "National Center for Health Statistics
    (NCHS)" = "national center for health statistics"); empty -> "(none)".

    This is the finest unit that is defined for every record. A CDC *centre* cannot be derived reliably: the
    largest positive strings are data.cdc.gov account e-mails and the generic agency name, whose records carry the
    agency-wide programme code 009:020, a mixed bureau code (009:00 / 009:20) and a data.cdc.gov landing page; the two
    largest accounts (aso7@, wja0@) are both NNDSS weekly tables. Matching on a coarser derived unit would leave the
    raw string, which a model can read off the text and metadata, unbalanced inside it."""
    s = normalize_publisher(df["publisher"]) if "publisher" in df else pd.Series("", index=df.index)
    return s.str.casefold().replace("", "(none)").rename("stratum")


# ----------------------------------------------------------------------------- loading
def series_key(titles: pd.Series) -> pd.Series:
    """DRP "dataset series": ``topicalize_title(normalize_title(title))``; empty topic -> normalised title."""
    norm = titles.apply(normalize_title)
    s = norm.apply(topicalize_title)
    return s.where(s != "", norm)


def pool_path(pool: str, snapshot: str | None = None):
    """Parquet file of a modelling pool: ``00_data/05_broad_nb.parquet`` / ``05_sa.parquet`` for ``2026-02``,
    ``snapshots/<id>/05_broad.parquet`` / ``05_sa.parquet`` otherwise."""
    if pool not in POOL_FILES:
        raise ValueError("pool must be 'broad' or 'sa'")
    s = resolve_snapshot(snapshot)
    files = POOL_FILES if s == PAPER_SNAPSHOT else SNAPSHOT_POOL_FILES
    return snapshot_dir(s) / files[pool]


def load_drp(pool: str, snapshot: str | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a DRP pool of a data snapshot and its split.

    Returns ``(df, train_idx, test_idx)``: the pool frame (plus a ``series`` column, see :func:`series_key`)
    and *positional* train / test indices (use ``df.iloc``) from ``train_test_split(np.arange(n),
    test_size=0.2, stratify=label, random_state=42)``. ``snapshot=None`` = the active snapshot.
    For ``2026-02`` the sizes are asserted (:data:`DRP_SPLIT_SIZES`); for other snapshots they are recorded
    (:func:`split_sizes`). ``df.attrs`` carries ``snapshot``, ``pool`` and ``split_sizes``.
    """
    s = resolve_snapshot(snapshot)
    path = pool_path(pool, s)
    if not path.is_file():
        raise FileNotFoundError(f"DRP pool {pool!r} of snapshot {s} not found: {path.relative_to(DRP_DATA.parents[1])}"
                                " (build it with `make drp-snapshot`, or set PSAR_DRP_SNAPSHOT=2026-02)")
    df = pd.read_parquet(path)
    idx = np.arange(len(df))
    tv, ts = train_test_split(idx, test_size=0.2, stratify=df[TARGET].values, random_state=SEED)
    sizes = (len(tv), len(ts))
    if s == PAPER_SNAPSHOT:
        assert sizes == DRP_SPLIT_SIZES[pool]
    _SPLIT_SIZES[(s, pool)] = sizes
    df["series"] = series_key(df["title"])
    df.attrs.update(snapshot=s, pool=pool, split_sizes=sizes)
    return df, tv, ts


def split_sizes(pool: str, snapshot: str | None = None) -> tuple[int, int]:
    """Train(+validation) / test sizes of a pool's canonical split (computed from the labels if the pool has not
    been loaded in this process)."""
    s = resolve_snapshot(snapshot)
    if (s, pool) not in _SPLIT_SIZES:
        y = pd.read_parquet(pool_path(pool, s), columns=[TARGET])[TARGET].values
        tv, ts = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        _SPLIT_SIZES[(s, pool)] = (len(tv), len(ts))
    return _SPLIT_SIZES[(s, pool)]


def meta_columns(drop=()) -> tuple[list[str], list[str]]:
    """``(num, cat)`` metadata feature lists (:data:`DRP_NUM`, :data:`DRP_CAT`) without the columns in ``drop``
    (e.g. ``drop=POPULARITY_COLS`` for the engagement ablation)."""
    drop = set(drop)
    return [c for c in DRP_NUM if c not in drop], [c for c in DRP_CAT if c not in drop]


def drop_features(conditions: dict, drop=()) -> dict:
    """Copy of an ablation dict ``{name: (num, cat)}`` (e.g. :data:`ABLATION_CONDITIONS`) without ``drop``;
    conditions that become empty are removed unless they were empty to begin with (``"text only"``)."""
    drop, out = set(drop), {}
    for k, (num, cat) in conditions.items():
        n2, c2 = [c for c in num if c not in drop], [c for c in cat if c not in drop]
        if n2 or c2 or not (num or cat):
            out[k] = (n2, c2)
    return out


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


def table3_matrices(df: pd.DataFrame, train_idx, test_idx, drop=()) -> dict:
    """Dense matrices for the DRP model-family comparison (06_01 c42-53 / 06_02 c41-52).

    Metadata (:data:`DRP_NUM` + :data:`DRP_CAT`) preprocessor and TF-IDF are fit on the training rows.
    Dtypes follow the notebooks (TF-IDF / metadata float64, embeddings float32, ``Text+Meta Emb`` cast to
    float32 as ``X_b6_full``). Returns ``{condition: (X_train, X_test)}`` for :data:`TABLE3_CONDITIONS`.
    ``drop``: metadata columns to leave out (e.g. :data:`POPULARITY_COLS`); default none (paper setting).
    """
    tr, te = df.iloc[train_idx], df.iloc[test_idx]
    num, cat = meta_columns(drop)
    meta = column_transformer(drp_meta_pre(num, cat))
    meta_tr = meta.fit_transform(tr[num + cat])
    meta_te = meta.transform(te[num + cat])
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
