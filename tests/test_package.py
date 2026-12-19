"""Unit tests of the shared ``psar`` package: imports, paths, data loaders and small helpers."""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

import psar
from psar import drp, evaluation, gw, keywords, paths, text

MODULES = ["paths", "text", "keywords", "gw", "drp", "models", "evaluation", "io", "plotting"]


# ----------------------------------------------------------------------------- imports and paths
@pytest.mark.parametrize("name", MODULES)
def test_submodule_imports(name):
    importlib.import_module(f"psar.{name}")


def test_version():
    assert isinstance(psar.__version__, str) and psar.__version__


def test_paths_exist():
    for p in [paths.ROOT, paths.GW_DATA, paths.DRP_DATA, paths.GENERAL_DATA, paths.CONFIG, paths.RESULTS]:
        assert p.is_dir(), p
    assert (paths.ROOT / "grant_witness").is_dir() and (paths.ROOT / "data_rescue_project").is_dir()


def test_input_files_exist():
    for n in gw.AGENCIES:
        assert (paths.GW_DATA / f"02_{n}_nomic.parquet").is_file()
    for f in drp.POOL_FILES.values():
        assert (paths.DRP_DATA / f).is_file()
    for f in ["gw_optuna_best_params.json", "drp_broad_optuna_best_params.json", "drp_sa_optuna_best_params.json"]:
        assert (paths.CONFIG / f).is_file()
    assert keywords.PEN_WORDS_FILE.is_file() and keywords.NYT_WORDS_FILE.is_file()


# ----------------------------------------------------------------------------- Grant Witness loading
def test_load_gw_full_split(gw_full):
    tr, te, temporal = gw_full
    assert (len(tr), len(te)) == (8560, 2140)
    assert temporal == []
    assert set(tr.index).isdisjoint(te.index)


def test_load_gw_full_prevalence(gw_full_all):
    assert gw_full_all[gw.TARGET].mean() == pytest.approx(0.2687, abs=1e-4)
    assert len(gw_full_all) == 10700


def test_load_gw_full_agency_counts(gw_full_all):
    counts = gw_full_all["agency"].value_counts().to_dict()
    assert counts == {"EPA": 616, "NIH": 5796, "NSF": 1688, "SAMHSA": 2600}


def test_load_gw_full_imputation(gw_full):
    tr, te, _ = gw_full
    for d in (tr, te):
        assert d[["award_amount", "award_outlaid", "award_remaining", "log_total_award"]].notna().all().all()
        assert d["org_state"].notna().all()
        assert (d["award_amount"] >= 0).all()


def test_load_gw_paper_split(gw_paper):
    tr, te, temporal = gw_paper
    assert (len(tr), len(te)) == (5761, 1431)
    assert temporal == ["start_year"]
    assert (tr["agency"] == "EPA").sum() == 0 and (te["agency"] == "EPA").sum() == 0


def test_load_gw_bad_sample():
    with pytest.raises(ValueError):
        gw.load_gw("nope")


def test_parse_dates_handles_epa_iso_strings():
    s = pd.Series(["2021-07-01T00:00:00Z", "2025-04-08", None, "not a date"])
    out = gw.parse_dates(s)
    assert out.iloc[0] == pd.Timestamp("2021-07-01")
    assert out.iloc[1] == pd.Timestamp("2025-04-08")
    assert pd.isna(out.iloc[2]) and pd.isna(out.iloc[3])
    assert out.dt.tz is None


def test_parse_dates_recovers_all_epa_start_dates(gw_full_all):
    epa = gw_full_all[gw_full_all["agency"] == "EPA"]
    assert epa["start_date"].notna().all()
    assert epa["start_year"].notna().all()


def test_gw_groups_deterministic(gw_full_all):
    a = gw.gw_groups(gw_full_all)
    b = gw.gw_groups(gw_full_all)
    assert len(a) == len(gw_full_all)
    np.testing.assert_array_equal(a, b)
    assert a[0] == 0  # numbered in order of first appearance


def test_gw_groups_links_titles_and_ids():
    d = pd.DataFrame({"project_title": ["Study of X", "study of x!", "Other", "Third"],
                      "grant_id": ["A1", "B2", "B2", "C3"]})
    g = gw.gw_groups(d)
    # rows 0/1 share a normalised title, rows 1/2 share a grant id, row 3 is alone
    assert g[0] == g[1] == g[2] != g[3]


# ----------------------------------------------------------------------------- DRP loading
@pytest.mark.parametrize("pool,sizes", [("broad", (2100, 526)), ("sa", (2011, 503))])
def test_load_drp_split(pool, sizes, drp_broad, drp_sa):
    df, tv, ts = {"broad": drp_broad, "sa": drp_sa}[pool]
    assert (len(tv), len(ts)) == sizes
    assert len(df) == sum(sizes)
    assert len(np.intersect1d(tv, ts)) == 0
    assert "series" in df.columns


def test_load_drp_bad_pool():
    with pytest.raises(ValueError):
        drp.load_drp("nope")


# ----------------------------------------------------------------------------- keywords
def test_keyword_regex_toy(tmp_path):
    f = tmp_path / "words.txt"
    f.write_text("# comment\nClimate\ngender\nclimate change\n\nsex work\n", encoding="utf-8")
    words = keywords.load_words(f)
    assert words == ["climate", "climate change", "gender", "sex work"]
    rx = keywords.build_regex(words)
    txt = "CLIMATE change affects Gender studies; sex workers and climatology are different."
    found = [m.group(0).lower() for m in rx.finditer(txt)]
    # documented bug 1: the single word wins over the phrase "climate change"
    # documented bug 2: the phrase "sex work" has no word boundary and matches inside "sex workers"
    assert found == ["climate", "gender", "sex work"]
    assert "climatology" not in found


def test_add_flagged_column_toy(tmp_path):
    pen = tmp_path / "pen.txt"
    nyt = tmp_path / "nyt.txt"
    pen.write_text("climate\nequity\n", encoding="utf-8")
    nyt.write_text("equity\ndiversity\n", encoding="utf-8")
    df = pd.DataFrame({"abstract": ["Climate and equity research.", None], "project_title": ["Diversity", "Plain"]})
    out = keywords.add_flagged_column_vectorized(df, pen_words_file=pen, nyt_words_file=nyt)
    assert set(keywords.FLAG_COLUMNS) <= set(out.columns)
    assert out.loc[0, "total_pen_terms_abstract"] == 2
    assert out.loc[0, "total_nyt_terms_abstract"] == 1
    assert out.loc[0, "total_flagged_terms_title"] == 1  # "Diversity" (NYT)
    assert out.loc[1, "total_flagged_terms_total"] == 0
    assert df["abstract"].isna().iloc[1]  # input frame untouched


# ----------------------------------------------------------------------------- text
@pytest.mark.parametrize("raw,expected", [
    ("Hello-World / Test_Data!", "hello world test data"),
    ("  COVID-19   Cases (2021)  ", "covid 19 cases 2021"),
    (None, ""),
    (3.5, ""),
])
def test_normalize_title(raw, expected):
    assert text.normalize_title(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("covid 19 cases 2021", "covid 19 cases"),
    ("crime data fy2020 q3 california", "crime data"),
    ("hospital beds january 2022 ny version 2", "hospital beds"),
    ("population estimates v2.1", "population estimates"),
    ("", ""),
])
def test_topicalize_title(raw, expected):
    assert text.topicalize_title(raw) == expected


def test_series_key_falls_back_to_normalised_title():
    s = drp.series_key(pd.Series(["2020", "Crime Data FY2020"]))
    assert s.tolist() == ["2020", "crime data"]


def test_mask_tokens():
    assert text.mask_tokens("Duke University in North Carolina", {"duke", "carolina"}) == "university in north"


# ----------------------------------------------------------------------------- evaluation
def test_aucpr_nan_on_single_class():
    assert np.isnan(evaluation.aucpr([1, 1, 1], [0.2, 0.5, 0.9]))
    assert np.isnan(evaluation.auc([0, 0], [0.2, 0.5]))
    assert evaluation.aucpr([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == pytest.approx(1.0)


def test_bootstrap_ci_shape():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s1 = y + rng.normal(0, 1.0, 200)
    s2 = y + rng.normal(0, 0.5, 200)
    out = evaluation.bootstrap_ci(y, {"base": s1, "better": s2}, n=50, rng=1)
    assert out.shape == (2, 7)
    assert list(out.columns) == ["model", "aucpr", "ci_low", "ci_high", "diff_vs_base", "diff_ci_low", "diff_ci_high"]
    assert out["model"].tolist() == ["base", "better"]
    assert pd.isna(out.loc[0, "diff_vs_base"])
    assert (out["ci_low"] <= out["aucpr"]).all() and (out["aucpr"] <= out["ci_high"]).all()


def test_bootstrap_ci_shared_generator_is_reproducible():
    y = np.array([0, 1] * 30)
    s = np.linspace(0, 1, 60)
    a = evaluation.bootstrap_ci(y, {"m": s}, n=20, rng=np.random.default_rng(42))
    b = evaluation.bootstrap_ci(y, {"m": s}, n=20, rng=42)
    pd.testing.assert_frame_equal(a, b)


def test_linear_shap_shares_sum_to_100():
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(size=(50, 4)), rng.normal(size=(20, 4))
    coef = np.array([1.0, -2.0, 0.5, 0.0])
    names = ["tfidf__a", "num__popularity", "num__desc_length", "cat__org_type_Federal"]
    shares = evaluation.linear_shap_group_shares(coef, Xtr, Xte, names, drp.feature_group)
    assert shares.sum() == pytest.approx(100.0)
    assert set(shares.index) == {"Text", "Engagement", "Text properties", "Org type"}
    assert shares["Org type"] == 0
    phi = evaluation.linear_shap_values(coef, Xtr, Xte)
    assert phi.shape == Xte.shape


def test_prior_scores_unseen_gets_overall_rate():
    tr = pd.DataFrame({"k": ["a", "a", "b", "b"], "y": [1, 1, 0, 1]})
    te = pd.DataFrame({"k": ["a", "b", "c"]})
    np.testing.assert_allclose(evaluation.prior_scores(tr, te, "k", "y"), [1.0, 0.5, 0.75])


@pytest.mark.parametrize("name,group", [("tfidf__climate", "Text"), ("emb12", "Text"),
                                        ("log_num__award_amount", "Financial"),
                                        ("cat__org_state_CA", "Institutional"),
                                        ("log_num__flagged_ratio", "Keyword risk"),
                                        ("cat__agency_NIH", "Other")])
def test_gw_feature_group(name, group):
    assert gw.feature_group(name) == group
