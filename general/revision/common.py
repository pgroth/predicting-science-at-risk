"""
Shared data loading for the revision analyses. Mirrors the corrected pipeline in
grant_witness/04_modeling.ipynb and data_rescue_project/06_0x_modeling_*.ipynb.

GW sample options
  "full"  : corrected pipeline (all 10,700 grants; start_year excluded; train-median imputation)
  "paper" : original pipeline (complete cases, buggy date parsing, start_year included) - for reproduction checks
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
GW_DIR = ROOT / "grant_witness" / "00_data"
DRP_DIR = ROOT / "data_rescue_project" / "00_data"
OUT = ROOT / "general" / "revision" / "results"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "general"))
from dataset_statistics import normalize_title, topicalize_title  # noqa: E402

SEED = 42

# ----------------------------------------------------------------------------- Grant Witness
FINANCIAL = ["award_amount", "award_outlaid", "award_remaining", "log_total_award"]
KEYWORD = ["total_flagged_terms_total", "total_flagged_terms_title", "has_flagged_terms_total",
           "total_nyt_terms_abstract", "total_nyt_terms_title", "total_pen_terms_abstract",
           "total_pen_terms_title", "avg_repetition", "flagged_ratio"]
TEXT_PROPS = ["text_len", "abstract_len", "title_len", "abstract_word_count"]
INST = ["org_state"]
LOG_COLS = {"award_amount", "total_nyt_terms_title", "total_nyt_terms_abstract", "total_pen_terms_title",
            "total_pen_terms_abstract", "text_len", "abstract_len", "title_len", "abstract_word_count",
            "flagged_ratio", "total_flagged_terms_total", "total_flagged_terms_title", "has_flagged_terms_total"}
STD_COLS = {"log_total_award", "start_year", "avg_repetition", "award_outlaid", "award_remaining"}
EMB_GW = ["abstract_embeddings_nomic", "title_embeddings_nomic"]


def _log1p_clip(x):
    return np.log1p(np.clip(x, 0, None))


def num_preprocessor(num_cols):
    """04_modeling num_preprocessor (log1p clipped at 0 so negative awards do not become NaN)."""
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


def cat_encoder(cols):
    return ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                 OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cols)


def load_gw(sample="full"):
    parts = {n: pd.read_parquet(GW_DIR / f"02_{n}_nomic.parquet") for n in ["nih", "nsf", "epa", "samhsa"]}
    common = sorted(set.intersection(*(set(d.columns) for d in parts.values())))
    df = pd.concat([d[common] for d in parts.values()], ignore_index=True).drop(columns=["Unnamed: 0"], errors="ignore")
    df["target_adverse"] = df["status"].isin(["Terminated", "Frozen Funding"]).astype(int)
    df = df.drop_duplicates(subset="abstract")

    df["all_text"] = df["project_title"].fillna("") + " " + df["abstract"].fillna("")
    df["text_len"] = df["all_text"].str.split().str.len()
    df["abstract_len"] = df["abstract"].fillna("").str.len()
    df["title_len"] = df["project_title"].fillna("").str.len()
    df["abstract_word_count"] = df["abstract"].fillna("").str.split().str.len()
    df["avg_repetition"] = (df["total_flagged_terms_total"] / df["unique_flagged_words_total"].replace(0, np.nan)).fillna(1.0)
    df["flagged_ratio"] = (df["total_flagged_terms_total"] / df["text_len"].replace(0, np.nan)).fillna(0)
    if sample == "paper":
        df["log_total_award"] = np.log1p(df["award_amount"])
        df["start_year"] = pd.to_datetime(df["start_date_original"], errors="coerce").dt.year
    else:
        df["log_total_award"] = np.log1p(df["award_amount"].clip(lower=0))
        df["start_year"] = pd.to_datetime(df["start_date_original"], errors="coerce", format="ISO8601", utc=True).dt.year

    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df["target_adverse"])
    assert (len(tr_idx), len(te_idx)) == (8560, 2140)
    tr, te = df.loc[tr_idx].copy(), df.loc[te_idx].copy()

    if sample == "paper":
        req = FINANCIAL + KEYWORD + ["start_year"] + TEXT_PROPS + INST + ["abstract", "all_text"]
        tr, te = tr.dropna(subset=req), te.dropna(subset=req)
        temporal = ["start_year"]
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


def gw_embeddings(d):
    return np.hstack([np.vstack(d[c].tolist()) for c in EMB_GW]).astype(np.float32)


def gw_groups(d):
    """Connected components of grants sharing a normalised title or a grant id (near-duplicate clusters)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    titles = d["project_title"].fillna("").map(normalize_title)
    for i, (t, g) in enumerate(zip(titles, d["grant_id"].astype(str))):
        a = find(("row", i))
        if t:
            parent[a] = find(("t", t)); a = find(a)
        if g and g != "nan":
            parent[find(("g", g))] = a
    return np.array([hash(find(("row", i))) for i in range(len(d))])


# ----------------------------------------------------------------------------- DRP
DRP_FLAGGED = ["total_flagged_terms_total", "unique_flagged_words_total", "total_pen_terms_abstract",
               "total_nyt_terms_abstract", "has_flagged_word_total", "avg_repetition", "flagged_ratio"]
DRP_TEXT_PROPS = ["desc_length", "title_length", "desc_word_count"]
DRP_ENGAGEMENT = ["popularity", "n_keywords"]
DRP_COMPLETENESS = ["has_license", "has_periodicity", "has_landing_page", "org_type_federal"]
DRP_NUM = DRP_FLAGGED + DRP_TEXT_PROPS + DRP_ENGAGEMENT + DRP_COMPLETENESS
DRP_CAT = ["org_type", "dcat_access_level"]
EMB_DRP = ["title_embeddings_nomic", "desc_embeddings_nomic"]


def drp_meta_pre(num=DRP_NUM, cat=DRP_CAT):
    t = []
    if num:
        t.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
    if cat:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return t


def load_drp(pool):
    f = {"broad": "05_broad_nb.parquet", "sa": "05_sa.parquet"}[pool]
    df = pd.read_parquet(DRP_DIR / f)
    idx = np.arange(len(df))
    tv, ts = train_test_split(idx, test_size=0.2, stratify=df["label"].values, random_state=SEED)
    assert (len(tv), len(ts)) == {"broad": (2100, 526), "sa": (2011, 503)}[pool]
    df["series"] = df["title"].apply(normalize_title).apply(topicalize_title)
    df["series"] = df["series"].where(df["series"] != "", df["title"].apply(normalize_title))
    return df, tv, ts


def drp_embeddings(d):
    return np.hstack([np.vstack(d[c].tolist()) for c in EMB_DRP]).astype(np.float32)


def ColumnT(transformers):
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
