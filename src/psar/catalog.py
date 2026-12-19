"""data.gov catalogue snapshots: crawl database access, positive relocation, near-deduplication, pool building.

Used by the snapshot notebooks ``data_rescue_project/05a_catalog_snapshot.ipynb`` (describe the crawl, relocate the
frozen DRP positives, evaluate the corrections) and ``05b_snapshot_pools.ipynb`` (build the modelling pools of a
snapshot). The paper snapshot ``2026-02`` was built by the upstream notebooks 02-05 and is not touched by this module.

Crawl database (``data_rescue_project/00_data/datagov_catalog.duckdb``, written by ``scripts/fetch_datagov_catalog.py``):
tables ``crawl_runs``, ``crawl_pages``, ``raw_records`` and the views ``latest_records``, ``datasets`` (one row per
slug, flattened with the column names of the old ``02_dgf.parquet``) and ``crawl_summary``. It is always opened
read-only here.

Code copied from the upstream notebooks (same logic and parameters, so the new snapshot is built the way the paper
snapshot was):

* :func:`normalize_desc`, :func:`dedup_group`, :func:`topical_dedup`: ``03_deduplication`` (topic grouping by
  ``topicalize_title(normalize_title(title))``, exact normalised-description duplicates, then greedy TF-IDF cosine
  clustering with threshold 0.7; the member closest to the cluster's median description length is kept).
  :func:`topical_dedup` runs the independent topic groups in parallel and returns the rows sorted by ``slug``.
* :func:`build_model_frame`: ``05_negativeclass`` (same feature definitions). Keyword features are computed with the
  current, case-insensitive :func:`psar.keywords.add_flagged_column_vectorized` (correction C4).
* :func:`sample_sa`: the same-agency sampling of ``05_negativeclass`` (distribution-matched part + proportional
  top-up), unchanged.
* Embedding settings of ``04_embeddings`` (:data:`EMBED_SETTINGS`).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from .keywords import add_flagged_column_vectorized
from .paths import DRP_DATA, ROOT
from .text import MONTHS, US_STATES, normalize_title, topicalize_title

CRAWL_DB: Path = DRP_DATA / "datagov_catalog.duckdb"
"""Crawl database (gitignored; ``make crawl``)."""
POSITIVES_FILE: Path = DRP_DATA / "02_03_drp_in_dgf_formodeling.parquet"
"""Frozen DRP positives (1,313 checked matches in the Feb 2026 snapshot)."""
SEED = 42

LIST_COLS = ["dcat_bureau_code", "dcat_program_code", "dcat_language"]
"""Columns that the ``datasets`` view returns as JSON text; :func:`load_catalogue` parses them into lists
(as in the old ``02_dgf.parquet``)."""
POOL_TEXT_COLS = ["identifier", "slug", "title", "description", "org_name", "org_type", "publisher", "title_norm"]
"""Columns of the unlabeled (PU) pool file."""

EMBED_SETTINGS = {
    "model": "nomic-ai/nomic-embed-text-v1.5",
    "revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
    "code_model": "nomic-ai/nomic-bert-2048",
    "code_revision": "7710840340a098cfb869c4f65e87cf2b1b70caca",
    "prefix": "classification: ",
    "max_seq_length": 1024,
    "normalize_embeddings": True,
    "batch_size": 128,
    "dtype": "float32",
    "columns": {"title": "title_embeddings_nomic", "description": "desc_embeddings_nomic"},
}
"""Embedding settings (same model / prefix / truncation / normalisation as ``04_embeddings``; revisions pinned).
``code_revision`` is the commit of the remote modelling code that the pinned model revision loads."""


# ----------------------------------------------------------------------------- crawl database
def connect(db: str | Path = CRAWL_DB):
    """Open the crawl database read-only."""
    import duckdb

    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError(f"crawl database not found: {db.name} (run `make crawl`)")
    con = duckdb.connect(str(db), read_only=True)
    con.execute("SET enable_progress_bar = false")
    return con


def file_sha256(path: str | Path, chunk: int = 1 << 24) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def crawl_runs(con) -> pd.DataFrame:
    """One row per complete crawl pass, with the catalogue's own record count (``/api/v1/stats``) before / after."""
    df = con.execute("SELECT run_id, pass_no, started_utc, finished_utc, n_pages, n_records, complete, "
                     "stats_before, stats_after, params FROM crawl_runs ORDER BY pass_no").df()

    def stat(s, key):
        try:
            d = json.loads(s) if isinstance(s, str) else (s or {})
        except (TypeError, ValueError):
            return None
        return (d.get("results") or {}).get(key) if isinstance(d, dict) else None

    for when in ("before", "after"):
        df[f"stats_{when}_datasets"] = df[f"stats_{when}"].map(lambda s: stat(s, "datasets"))
        df[f"stats_{when}_with_is_part_of"] = df[f"stats_{when}"].map(lambda s: stat(s, "datasetsWithIsPartOf"))
    df["minutes"] = (pd.to_datetime(df["finished_utc"]) - pd.to_datetime(df["started_utc"])).dt.total_seconds() / 60
    return df


def crawl_drift(con) -> dict:
    """Crawl-consistency figures: unique slugs, slugs by number of passes seen, duplicate rows within a pass."""
    by_pass = con.execute("SELECT n_passes_seen, count(*) n FROM crawl_summary GROUP BY 1 ORDER BY 1").df()
    dup = con.execute("SELECT count(*) - count(DISTINCT (run_id, slug)) FROM raw_records r JOIN crawl_runs c "
                      "USING (run_id) WHERE c.complete").fetchone()[0]
    n_pass = con.execute("SELECT count(*) FROM crawl_runs WHERE complete").fetchone()[0]
    unique = int(by_pass["n"].sum())
    seen_all = int(by_pass.loc[by_pass["n_passes_seen"] == n_pass, "n"].sum())
    return {"complete_passes": int(n_pass), "unique_slugs": unique,
            "slugs_by_passes_seen": {int(k): int(v) for k, v in zip(by_pass["n_passes_seen"], by_pass["n"])},
            "slugs_not_in_every_pass": unique - seen_all, "dup_rows_within_pass": int(dup)}


def _parse_list(s) -> list:
    if isinstance(s, (list, np.ndarray)):
        return list(s)
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        v = json.loads(s)
    except ValueError:
        return [s]
    return v if isinstance(v, list) else [v]


def load_catalogue(con) -> pd.DataFrame:
    """The ``datasets`` view as a DataFrame (one row per slug, sorted by slug).

    JSON list columns (:data:`LIST_COLS`) are parsed into lists, ``is_part_of`` / ``type`` / ``access_level``
    missing values become ``''``, and ``title_norm`` (:func:`psar.text.normalize_title`), ``title_topic``
    (:func:`psar.text.topicalize_title` of ``title_norm``) and ``series`` (``title_topic``, or ``title_norm`` when
    the topic is empty; = :func:`psar.drp.series_key`) are added.
    """
    df = con.execute("SELECT * EXCLUDE (run_id, fetched_utc) FROM datasets ORDER BY slug").df()
    for c in LIST_COLS:
        df[c] = df[c].map(_parse_list)
    for c in ("is_part_of", "type", "access_level"):
        df[c] = df[c].fillna("")
    df["title_norm"] = df["title"].map(normalize_title)
    df["title_topic"] = df["title_norm"].map(topicalize_title)
    df["series"] = df["title_topic"].where(df["title_topic"] != "", df["title_norm"])
    return df


def series_of(titles: pd.Series) -> pd.Series:
    """Series key of raw titles (same as :func:`psar.drp.series_key`)."""
    norm = titles.fillna("").map(normalize_title)
    s = norm.map(topicalize_title)
    return s.where(s != "", norm)


def is_federal(org_type: pd.Series) -> pd.Series:
    """``org_type`` contains "federal" (the 05 definition)."""
    return org_type.fillna("").str.lower().str.contains("federal")


# ----------------------------------------------------------------------------- positive relocation
def _last_token(identifier: str) -> str:
    toks = [t for t in re.split(r"[/=?&#:]", str(identifier)) if t]
    return toks[-1] if toks else ""


def relocate_positives(pos: pd.DataFrame, cat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find each frozen positive in a new catalogue crawl (correction C7).

    Keys, in order (first hit wins; a catalogue record is assigned to at most one positive):

    1. ``identifier`` with the same ``org_name`` (identifiers are not unique across organisations: e.g. "500"
       belongs to the CPSC in Feb 2026 and to the DOJ in the new crawl);
    2. ``slug``;
    3. ``title_norm``: if several unassigned records carry the title, prefer the same ``org_name``, then a record
       whose identifier contains the last token of the old identifier; still ambiguous -> not relocated.

    Returns ``(relocated, report)``. ``relocated`` holds the catalogue rows (NEW metadata) of the relocated
    positives plus ``old_identifier``, ``old_slug``, ``old_title``, ``old_publisher``, ``match_key``.
    ``report`` has one row per frozen positive (``match_key`` in identifier / slug / title_norm / ambiguous_title /
    not_found, the new slug and identifier, and whether the title or publisher changed).
    """
    pos = pos.reset_index(drop=True)
    cat_idx = cat.reset_index(drop=True)
    by_id = cat_idx.groupby("identifier").indices
    by_slug = cat_idx.groupby("slug").indices
    by_title = cat_idx.groupby("title_norm").indices
    used: set[int] = set()
    rows = []
    for i, p in pos.iterrows():
        hit, key, n_cand = None, "not_found", 0
        cands = [j for j in by_id.get(p["identifier"], []) if j not in used
                 and cat_idx.at[j, "org_name"] == p["org_name"]]
        if len(cands) == 1:
            hit, key = cands[0], "identifier"
        if hit is None:
            cands = [j for j in by_slug.get(p["slug"], []) if j not in used]
            if len(cands) == 1:
                hit, key = cands[0], "slug"
        if hit is None and p["title_norm"]:
            cands = [j for j in by_title.get(p["title_norm"], []) if j not in used]
            n_cand = len(cands)
            if len(cands) > 1:
                same_org = [j for j in cands if cat_idx.at[j, "org_name"] == p["org_name"]]
                cands = same_org or cands
            if len(cands) > 1:
                tok = _last_token(p["identifier"])
                with_tok = [j for j in cands if tok and tok in str(cat_idx.at[j, "identifier"])]
                cands = with_tok or cands
            if len(cands) == 1:
                hit, key = cands[0], "title_norm"
            elif len(cands) > 1:
                key = "ambiguous_title"
        if hit is not None:
            used.add(hit)
        rows.append({"pos_row": i, "old_identifier": p["identifier"], "old_slug": p["slug"],
                     "old_title": p["title"], "old_publisher": p["publisher"], "old_org_name": p["org_name"],
                     "match_key": key, "n_title_candidates": n_cand, "cat_row": hit})
    rep = pd.DataFrame(rows)
    found = rep["cat_row"].notna()
    new = cat_idx.loc[rep.loc[found, "cat_row"].astype(int)].reset_index(drop=True)
    for c in ("old_identifier", "old_slug", "old_title", "old_publisher", "match_key"):
        new[c] = rep.loc[found, c].to_numpy()
    rep["new_slug"] = rep["cat_row"].map(lambda j: cat_idx.at[int(j), "slug"] if pd.notna(j) else None)
    rep["new_identifier"] = rep["cat_row"].map(lambda j: cat_idx.at[int(j), "identifier"] if pd.notna(j) else None)
    rep["new_publisher"] = rep["cat_row"].map(lambda j: cat_idx.at[int(j), "publisher"] if pd.notna(j) else None)
    rep["title_changed"] = found & (rep["cat_row"].map(
        lambda j: cat_idx.at[int(j), "title_norm"] if pd.notna(j) else None) != pos["title_norm"])
    rep["publisher_changed"] = found & (rep["new_publisher"] != rep["old_publisher"])
    return new, rep.drop(columns=["cat_row"])


def positive_match_mask(df: pd.DataFrame, pos: pd.DataFrame, old: pd.DataFrame | None = None) -> pd.Series:
    """Rows of ``df`` that ARE a positive or share its identifier, slug or normalised title (05's ``id_drp``, with
    ``title_norm`` instead of the raw title). ``pos`` = relocated positives (new keys); ``old`` = the frozen
    positives (their Feb 2026 keys are excluded too)."""
    ids, slugs, titles = set(pos["identifier"]), set(pos["slug"]), set(pos["title_norm"])
    if old is not None:
        ids |= set(old["identifier"]); slugs |= set(old["slug"]); titles |= set(old["title_norm"])
    titles.discard("")
    ids.discard("")
    return df["identifier"].isin(ids) | df["slug"].isin(slugs) | df["title_norm"].isin(titles)


# ----------------------------------------------------------------------------- near-deduplication (03)
def normalize_desc(t) -> str:
    """03_deduplication ``normalize_desc``: strip HTML, years, FY / quarter / version markers, states, months."""
    if not t or not isinstance(t, str):
        return ''
    t = t.lower()
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\b(19|20)\d{2}\b', '', t)
    t = re.sub(r'\bfy\s?\d{2,4}\b', '', t)
    t = re.sub(r'\bq[1-4]\b', '', t)
    t = re.sub(r'\bv\d+(\.\d+)*\b', '', t)
    t = re.sub(r'\b(version|edition|release|update|rev)\s*\d*\b', '', t)
    tokens = [tok for tok in t.split() if tok not in US_STATES and tok not in MONTHS]
    t = re.sub(r'[^a-z0-9\s]', '', ' '.join(tokens))
    return re.sub(r'\s+', ' ', t).strip()


def dedup_group(group: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """03_deduplication ``dedup_group`` (unchanged)."""
    if len(group) == 1:
        return group
    group = (group.sort_values('desc_len').drop_duplicates('desc_norm', keep='first').reset_index(drop=True))
    if len(group) == 1:
        return group
    descs = group['desc_norm'].tolist()
    if all(d.strip() == '' for d in descs):
        return group.iloc[[0]]
    tfidf = TfidfVectorizer(min_df=2, stop_words='english')
    try:
        X = tfidf.fit_transform(descs)
    except ValueError:
        return group.iloc[[0]]
    sims = cosine_similarity(X)
    kept, absorbed = [], set()
    for i in range(len(group)):
        if i in absorbed:
            continue
        kept.append(i)
        for j in range(i + 1, len(group)):
            if sims[i, j] >= threshold:
                absorbed.add(j)
    cluster_map = {i: [i] for i in kept}
    for j in absorbed:
        for i in kept:
            if sims[i, j] >= threshold:
                cluster_map[i].append(j)
                break
    result_idxs = []
    for i, members in cluster_map.items():
        sub = group.iloc[members]
        med = sub['desc_len'].median()
        result_idxs.append((sub['desc_len'] - med).abs().idxmin())
    return group.loc[result_idxs]


def _dedup_chunk(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = [dedup_group(g, threshold=threshold).assign(title_topic=t) for t, g in df.groupby('title_topic', sort=True)]
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def topical_dedup(df: pd.DataFrame, threshold: float = 0.7, n_jobs: int = -1, n_chunks: int = 64) -> pd.DataFrame:
    """03_deduplication ``topical_dedup``: per ``title_topic`` group, drop exact normalised-description duplicates
    and greedy TF-IDF-cosine (>= ``threshold``) near duplicates; rows with an empty topic are kept as they are.

    Groups are independent, so they are processed in parallel (joblib, chunks of whole groups); the result is the
    same as the sequential 03 code up to row order, and is returned sorted by ``slug``. Adds ``desc_len`` and
    ``desc_norm`` (as 03).
    """
    from joblib import Parallel, delayed

    df = df.copy()
    df['desc_len'] = df['description'].fillna('').str.len()
    df['desc_norm'] = df['description'].fillna('').apply(normalize_desc)
    has_topic = df['title_topic'].str.strip() != ''
    with_topic, without_topic = df[has_topic], df[~has_topic]
    # whole topic groups per chunk; group sizes are very skewed, so assign groups round-robin by size
    sizes = with_topic.groupby('title_topic').size().sort_values(ascending=False)
    chunk_of = pd.Series(np.arange(len(sizes)) % n_chunks, index=sizes.index)
    parts = [g for _, g in with_topic.groupby(with_topic['title_topic'].map(chunk_of))]
    res = Parallel(n_jobs=n_jobs)(delayed(_dedup_chunk)(p, threshold) for p in parts)
    out = pd.concat(res + [without_topic], ignore_index=True)
    return out.sort_values('slug', kind='stable').reset_index(drop=True)


# ----------------------------------------------------------------------------- keyword flags (parallel)
def flag_keywords(df: pd.DataFrame, n_jobs: int = -1, chunk: int = 5000) -> pd.DataFrame:
    """:func:`psar.keywords.add_flagged_column_vectorized` on ``description`` / ``title``, in parallel chunks
    (identical output; the regex is slow on long descriptions)."""
    from joblib import Parallel, delayed

    if len(df) <= chunk:
        return add_flagged_column_vectorized(df, abstract_col='description', title_col='title')
    parts = [df.iloc[i:i + chunk] for i in range(0, len(df), chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(add_flagged_column_vectorized)(p, abstract_col='description',
                                                                          title_col='title') for p in parts)
    return pd.concat(res)


# ----------------------------------------------------------------------------- features (05 build_model_frame)
def has_content(x) -> int:
    return int(hasattr(x, '__len__') and not isinstance(x, str) and len(x) > 0)


def n_items(x) -> int:
    return len(x) if hasattr(x, '__len__') and not isinstance(x, str) else 0


def build_model_frame(class1: pd.DataFrame, class0: pd.DataFrame, shuffle_seed: int = SEED) -> pd.DataFrame:
    """05_negativeclass ``build_model_frame``: concatenate, shuffle (seed 42) and add the engineered features.

    Same definitions as 05 (text properties, engagement, temporal, completeness, organisation, keyword risk and
    ``flagged_ratio``); keyword columns come from the current case-insensitive counter (C4).
    ``dcat_access_level`` is taken as it is in the frames (the snapshot notebooks set it from the catalogue's
    normalised ``access_level``, see 05a).
    """
    df = pd.concat([class1, class0], ignore_index=True).sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)

    def col(c, fill=''):
        return df[c].fillna(fill) if c in df.columns else pd.Series(fill, index=df.index)

    def list_col(c):
        return df[c] if c in df.columns else pd.Series([[] for _ in range(len(df))], index=df.index)

    df['desc_length'] = col('description').str.len()
    df['title_length'] = col('title').str.len()
    df['desc_word_count'] = col('description').str.split().str.len()
    df['all_text'] = col('title') + ' ' + col('description')
    df['has_spatial'] = df['has_spatial'].fillna(False).astype(int) if 'has_spatial' in df.columns else 0
    df['popularity'] = pd.to_numeric(col('popularity', 0), errors='coerce').fillna(0)
    df['n_keywords'] = list_col('keyword').apply(n_items)
    df['n_themes'] = list_col('theme').apply(n_items)
    df['has_issued'] = (col('dcat_issued').str.strip() != '').astype(int)
    df['has_modified'] = (col('dcat_modified').str.strip() != '').astype(int)
    df['has_license'] = (col('dcat_license').str.strip() != '').astype(int)
    df['has_bureau_code'] = list_col('dcat_bureau_code').apply(has_content)
    df['has_program_code'] = list_col('dcat_program_code').apply(has_content)
    df['has_temporal_info'] = (col('dcat_temporal').str.strip() != '').astype(int)
    df['has_periodicity'] = (col('dcat_periodicity').str.strip() != '').astype(int)
    df['has_landing_page'] = (col('dcat_landing_page').str.strip() != '').astype(int)
    df['org_type_federal'] = col('org_type').str.lower().str.contains('federal', na=False).astype(int)
    df['dcat_access_level'] = col('dcat_access_level', 'unknown')
    df = add_flagged_column_vectorized(df, abstract_col='description', title_col='title')
    df['flagged_ratio'] = (df['total_flagged_terms_total'] / df['desc_word_count'].replace(0, np.nan)).fillna(0)
    return df


def model_access_level(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` whose model column ``dcat_access_level`` holds the catalogue's normalised ``access_level``
    (``''`` -> ``'unknown'``); the raw DCAT field is kept as ``dcat_access_level_raw``.

    The raw DCAT ``accessLevel`` is empty for ~105k records harvested from non-DCAT sources (mostly Census
    TIGER/Line ISO metadata) whose catalogue ``access_level`` is ``public``; where both are present they agree.
    Using the raw field would turn the harvest format into a feature (see 05a, C1/C6).
    """
    df = df.copy()
    df["dcat_access_level_raw"] = df["dcat_access_level"]
    df["dcat_access_level"] = df["access_level"].replace("", "unknown")
    return df


def extra_audit_features(df: pd.DataFrame, ref_date: str | None = None) -> pd.DataFrame:
    """Candidate metadata features that are NOT model inputs, for the C6 audit: collection child, DCAT-format
    record, number of distributions, has_download, days since last harvest, year last modified."""
    out = pd.DataFrame(index=df.index)
    out["is_child"] = (df["is_part_of"].fillna("") != "").astype(int)
    raw = df["dcat_access_level_raw"] if "dcat_access_level_raw" in df else df["dcat_access_level"]
    out["dcat_record"] = (raw.fillna("") != "").astype(int)
    out["n_distributions"] = pd.to_numeric(df["n_distributions"], errors="coerce")
    out["has_download"] = df["has_download"].fillna(False).astype(int)
    lh = pd.to_datetime(df["last_harvested_date"].replace("", None), errors="coerce", utc=True, format="mixed")
    ref = pd.Timestamp(ref_date, tz="UTC") if ref_date else lh.max()
    out["days_since_harvest"] = (ref - lh).dt.total_seconds() / 86400
    mod = pd.to_datetime(df["dcat_modified"].replace("", None), errors="coerce", utc=True, format="mixed")
    out["modified_year"] = mod.dt.year
    return out


# ----------------------------------------------------------------------------- sampling (05)
def sample_broad(cands: pd.DataFrame, positives: pd.DataFrame, n: int | None = None,
                 seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Broad negatives: federal / non-federal in the positives' proportion (C5), drawn with ``seed`` from
    ``cands`` (already restricted to records without flagged words). Returns ``(sample, allocation)``."""
    n = len(positives) if n is None else n
    share_nonfed = 1 - is_federal(positives["org_type"]).mean()
    n_nonfed = int(round(n * share_nonfed))
    n_fed = n - n_nonfed
    fed, nonfed = cands[is_federal(cands["org_type"])], cands[~is_federal(cands["org_type"])]
    s_fed = fed.sample(n=min(n_fed, len(fed)), random_state=seed)
    s_nonfed = nonfed.sample(n=min(n_nonfed, len(nonfed)), random_state=seed)
    alloc = {"n_target": n, "positive_nonfederal_share": float(share_nonfed), "n_federal": len(s_fed),
             "n_nonfederal": len(s_nonfed), "federal_candidates": len(fed), "nonfederal_candidates": len(nonfed)}
    return pd.concat([s_fed, s_nonfed], ignore_index=True), alloc


def sample_sa(non_drp: pd.DataFrame, positives: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Same-agency negatives (05 sections 5): part 1 matches each positive publisher's count (capped by what the
    publisher has), part 2 tops up publishers with surplus records proportionally to their positive frequency."""
    pub_counts = positives['publisher'].value_counts()
    n_pos = len(positives)
    phase1_parts, surplus = [], {}
    for pub, count in pub_counts.items():
        pool = non_drp[non_drp['publisher'] == pub]
        if len(pool) == 0:
            continue
        take = min(count, len(pool))
        sampled = pool.sample(n=take, random_state=seed)
        phase1_parts.append(sampled)
        remaining = pool.drop(sampled.index)
        if len(remaining) > 0:
            surplus[pub] = remaining
    phase1 = pd.concat(phase1_parts, ignore_index=True)
    n_needed = n_pos - len(phase1)
    phase2 = pd.DataFrame()
    if n_needed > 0 and surplus:
        eligible = pub_counts[list(surplus.keys())]
        weights = eligible / eligible.sum()
        raw_alloc = (weights * n_needed).round().astype(int)
        capped = {pub: min(raw_alloc[pub], len(surplus[pub])) for pub in surplus}
        parts = [surplus[pub].sample(n=k, random_state=seed) for pub, k in capped.items() if k > 0]
        phase2 = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    info = {"publishers_with_positives": int(len(pub_counts)),
            "publishers_with_candidates": int(sum(1 for p in pub_counts.index if (non_drp['publisher'] == p).any())),
            "phase1_distribution_matched": len(phase1), "phase2_topup": len(phase2)}
    return pd.concat([phase1, phase2], ignore_index=True), info


# ----------------------------------------------------------------------------- feature audit (C6)
def univariate_auc(df: pd.DataFrame, cols, label: str = "label") -> pd.DataFrame:
    """ROC-AUC of each column on its own (numeric as is, booleans as 0/1, categoricals by positive rate per level,
    i.e. the best one-feature ranking); ``auc_max`` = max(AUC, 1-AUC)."""
    y = df[label].to_numpy()
    rows = []
    for c in cols:
        x = df[c]
        if x.dtype == object or str(x.dtype) in ("str", "string", "category"):
            rate = df.groupby(x.astype(str))[label].mean()
            s = x.astype(str).map(rate).to_numpy(float)
            kind = "categorical (level positive rate)"
        else:
            s = pd.to_numeric(x, errors="coerce").astype(float).to_numpy()
            if np.isnan(s).all():
                s = np.zeros(len(s))
            s = np.where(np.isnan(s), np.nanmedian(s), s)
            kind = "numeric"
        auc = roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5
        rows.append({"feature": c, "kind": kind, "auc": auc, "auc_max": max(auc, 1 - auc),
                     "mean_pos": float(np.mean(s[y == 1])), "mean_neg": float(np.mean(s[y == 0]))})
    return pd.DataFrame(rows).sort_values("auc_max", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- embeddings (04 settings)
def load_embedder(device: str | None = None):
    """Load nomic-embed-text-v1.5 at the pinned revision (:data:`EMBED_SETTINGS`) with ``max_seq_length`` 1024.

    The model's remote code (nomic-bert-2048) calls ``get_extended_attention_mask``, which transformers 5 removed;
    the transformers-4 implementation for an encoder (broadcast the padding mask, large negative bias) is attached
    to the model class. Checked in 05b against the committed Feb 2026 vectors (cosine >= 0.999).
    """
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import logging as hf_logging

    hf_logging.set_verbosity_error()
    try:
        from huggingface_hub.utils import logging as hub_logging
        hub_logging.set_verbosity_error()
    except ImportError:
        pass
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(EMBED_SETTINGS["model"], revision=EMBED_SETTINGS["revision"], trust_remote_code=True,
                            device=device, model_kwargs={"code_revision": EMBED_SETTINGS["code_revision"]})
    cls = type(m[0].auto_model)
    if not hasattr(cls, "get_extended_attention_mask"):
        def get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            dtype = dtype or self.dtype
            ext = attention_mask[:, None, None, :] if attention_mask.dim() == 2 else attention_mask[:, None, :, :]
            ext = ext.to(dtype=dtype)
            return (1.0 - ext) * torch.finfo(dtype).min
        cls.get_extended_attention_mask = get_extended_attention_mask
    m.max_seq_length = EMBED_SETTINGS["max_seq_length"]
    return m, device


def embed_texts(model, texts, batch_size: int | None = None) -> np.ndarray:
    """Encode ``PREFIX + text`` (missing -> ``''``), L2-normalised, as in 04."""
    texts = [EMBED_SETTINGS["prefix"] + ("" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t))
             for t in texts]
    return model.encode(texts, batch_size=batch_size or EMBED_SETTINGS["batch_size"], show_progress_bar=False,
                        normalize_embeddings=EMBED_SETTINGS["normalize_embeddings"], convert_to_numpy=True)


# ----------------------------------------------------------------------------- provenance
def package_versions(names=("pandas", "numpy", "scikit-learn", "duckdb", "torch", "sentence-transformers",
                            "transformers", "joblib", "pyarrow")) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def git_commit() -> dict:
    """HEAD commit and whether the working tree has changes (no paths)."""
    import subprocess

    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
