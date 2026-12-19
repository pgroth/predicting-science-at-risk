"""Consistency of the committed result tables.

1. Every paper item has its results CSV (and figure) with the expected columns (``MANIFEST``).
2. The DRP robustness tables written by ``data_rescue_project/09_robustness`` on the paper snapshot (2026-02,
   ``results/data_rescue_project_2026-02/``) equal the frozen revision reference rows in
   ``general/revision/results`` exactly.
3. The GW tables written by ``grant_witness/04-06`` match the revision reference within a small tolerance.
   XGBoost cells are compared with ``XGB_TOL`` = 1e-6: they reproduce the revision CSV only with the pinned
   xgboost 3.2.0 (3.4.1 shifts them by up to 0.007). LinearSVC cells use ``SVC_TOL``, other cells ``GW_TOL``.
4. A few internal cross-checks between tables (Table A1 = family means, test_predictions = refit, ...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from psar import paths
from psar.evaluation import aucpr

GW = paths.RESULTS / "grant_witness"
PAPER = paths.PAPER_SNAPSHOT
DRP = paths.drp_results_dir(PAPER, create=False)
"""DRP results of the paper snapshot (``results/data_rescue_project_2026-02/``)."""
DRP_FIGURES = paths.FIGURES / PAPER
"""DRP figures of the paper snapshot (``results/figures/2026-02/``)."""
REV = paths.ROOT / "general" / "revision" / "results"

GW_TOL = 1e-5
"""Tolerance for deterministic GW cells (LR / LinearSVC / sklearn trees under BLAS / threading noise)."""
XGB_TOL = 1e-6
"""Tolerance for XGBoost cells (exact with xgboost 3.2.0)."""
SVC_TOL = 5e-4
"""Tolerance for LinearSVC cells: liblinear (max_iter=5000) inside CalibratedClassifierCV is not bit-stable;
the Text+Meta TF-IDF cell differed from the revision by up to 1.0e-4 (NIH AUC-PR) in one run."""

# ----------------------------------------------------------------------------- 1. manifest
MANIFEST: dict[str, list[str]] = {
    # Grant Witness
    "grant_witness/gw_table1_raw_by_agency.csv": ["agency", "observations", "features"],            # Table 1
    "grant_witness/gw_dataset_composition.csv": ["panel", "label", "N", "Pos", "Neg", "Prev_pct"],  # dataset statistics
    "grant_witness/gw_sample_summary.csv": ["split", "agency", "n", "positives", "prevalence"],
    "grant_witness/gw_missingness_by_feature.csv": ["feature", "All", "Pos", "Neg"],
    "grant_witness/gw_model_comparison.csv": ["model", "condition", "test_aucpr", "test_auc", "aucpr_EPA",
                                              "aucpr_NIH", "aucpr_NSF", "aucpr_SAMHSA"],          # Table 3 / 15
    "grant_witness/gw_model_comparison_aucpr.csv": ["model", "Text TF-IDF", "Text Emb", "Metadata",
                                                    "Text+Meta TF-IDF", "Text+Meta Emb"],
    "grant_witness/gw_text_baselines.csv": ["baseline", "cv_aucpr", "test_aucpr", "cv_auc", "test_auc"],  # Table 4 / App. H
    "grant_witness/gw_top_terms.csv": ["rank", "adverse_term", "adverse_coef", "non_adverse_term"],  # GW top terms
    "grant_witness/gw_lr_refit.csv": ["repr", "condition", "cv_aucpr", "test_aucpr", "cv_auc", "test_auc"],  # Table 5/13
    "grant_witness/gw_shap_groups.csv": ["group", "TF-IDF + meta LR", "Embeddings + meta LR"],      # Figure 3
    "grant_witness/gw_within_agency_aucpr.csv": ["feature_set", "EPA", "NIH", "NSF"],               # Table A1
    "grant_witness/gw_per_agency_errors.csv": ["agency", "variant", "n", "pos", "aucpr", "TP", "FN", "FP", "TN"],  # A3
    "grant_witness/test_predictions.csv": ["row_id", "grant_id", "agency", "y", "text_only", "no_state", "full",
                                           "emb", "lgbm_text_meta"],
    "grant_witness/gw_identity_baselines.csv": ["dataset", "baseline", "test_aucpr", "test_auc"],
    "grant_witness/gw_grouped_split.csv": ["dataset", "model", "random_aucpr_mean", "grouped_aucpr_mean", "drop"],
    "grant_witness/gw_bootstrap_ci.csv": ["model", "aucpr", "ci_low", "ci_high", "dataset"],
    "grant_witness/gw_leave_agency_out.csv": ["dataset", "held_out", "model", "aucpr", "auc"],
    "grant_witness/gw_without_duke.csv": ["sample", "model", "aucpr", "auc", "nih_aucpr"],
    "grant_witness/gw_masked_text.csv": ["dataset", "variant", "model", "n_masked_tokens", "aucpr", "auc"],
    "grant_witness/gw_temporal_split.csv": ["split", "model", "n_train", "n_test", "aucpr", "auc"],
    "grant_witness/original_sample_lr_refit_comparison.csv": ["condition", "repr", "paper_aucpr",
                                                              "original_sample_aucpr", "full_sample_aucpr"],
    "grant_witness/original_sample_table3_comparison.csv": ["model", "condition", "paper", "original_sample",
                                                            "full_sample"],
    # Data Rescue Project
    "data_rescue_project/broad_text_baselines.csv": ["input", "variant", "cv_aucpr", "test_aucpr", "paper_test_aucpr"],
    "data_rescue_project/sa_text_baselines.csv": ["input", "variant", "cv_aucpr", "test_aucpr", "paper_test_aucpr"],
    "data_rescue_project/broad_lr_variants.csv": ["input", "variant", "original_label", "test_aucpr", "best_C"],
    "data_rescue_project/sa_lr_variants.csv": ["input", "variant", "original_label", "test_aucpr", "best_C"],
    "data_rescue_project/broad_refit.csv": ["feature_set", "tfidf_test_aucpr", "emb_test_aucpr",
                                            "max_abs_diff_vs_paper"],                              # Table 5/14
    "data_rescue_project/sa_refit.csv": ["feature_set", "tfidf_test_aucpr", "emb_test_aucpr", "max_abs_diff_vs_paper"],
    "data_rescue_project/broad_metadata_ablation.csv": ["metadata group", "test_aucpr"],
    "data_rescue_project/sa_metadata_ablation.csv": ["metadata group", "test_aucpr"],
    "data_rescue_project/broad_model_comparison.csv": ["model", "condition", "test_aucpr", "paper_test_aucpr"],  # T3/18
    "data_rescue_project/sa_model_comparison.csv": ["model", "condition", "test_aucpr", "paper_test_aucpr"],     # T3/20
    "data_rescue_project/broad_best_params.csv": ["model", "condition", "params"],                 # Table 19
    "data_rescue_project/sa_best_params.csv": ["model", "condition", "params"],                    # Table 21
    "data_rescue_project/broad_shap_group_shares.csv": ["group", "tfidf_meta_pct", "emb_meta_pct"],  # Figure 4
    "data_rescue_project/sa_shap_group_shares.csv": ["group", "tfidf_meta_pct", "emb_meta_pct"],
    "data_rescue_project/broad_top20_tfidf_terms.csv": ["class", "rank", "term", "coef"],          # Table 6
    "data_rescue_project/sa_top20_tfidf_terms.csv": ["class", "rank", "term", "coef"],
    "data_rescue_project/sa_error_baselines.csv": ["model", "aucpr", "auc", "TP", "FN", "FP", "TN"],
    "data_rescue_project/sa_error_by_publisher.csv": ["publisher", "variant", "n", "fnr", "fpr"],
    "data_rescue_project/identity_baselines.csv": ["dataset", "baseline", "test_aucpr", "test_auc"],
    "data_rescue_project/grouped_split.csv": ["dataset", "model", "random_aucpr_mean", "grouped_aucpr_mean", "drop"],
    "data_rescue_project/bootstrap_ci.csv": ["model", "aucpr", "ci_low", "ci_high", "dataset"],
    "data_rescue_project/publisher_grouped_cv.csv": ["dataset", "model", "aucpr_unseen", "aucpr_seen"],
    "data_rescue_project/leave_one_publisher_out.csv": ["analysis", "pool", "model", "aucpr", "auc"],
    "data_rescue_project/cdc_removed.csv": ["analysis", "pool", "model", "aucpr", "auc"],
    "data_rescue_project/masked_text.csv": ["dataset", "variant", "model", "n_masked_tokens", "aucpr", "auc"],
    "data_rescue_project/temporal_split.csv": ["analysis", "pool", "model", "aucpr", "auc"],
    "data_rescue_project/corrected_pool_refit.csv": ["feature_set", "tfidf_test_aucpr", "emb_test_aucpr", "pool"],
    "data_rescue_project/corrected_pool_summary.csv": ["pool", "text_only_test_aucpr", "text_meta_test_aucpr"],
}
"""Results CSV (relative to ``results/``; ``data_rescue_project/`` = the paper snapshot folder ``DRP``) -> columns."""

FIGURES = ["gw_shap_groups", "gw_bootstrap_ci", "drp_broad_shap_groups", "drp_sa_shap_groups", "drp_bootstrap_ci",
           "drp_sa_error_by_publisher"]
"""Figures used by the paper or the revision (GW: ``results/figures/<name>.png``; DRP: ``results/figures/2026-02/``)."""


def _read(path) -> pd.DataFrame:
    if not path.is_file():
        pytest.fail(f"missing results file: {path.relative_to(paths.ROOT)}")
    return pd.read_csv(path)


def _manifest_path(rel: str):
    study, name = rel.split("/", 1)
    return DRP / name if study == "data_rescue_project" else paths.RESULTS / rel


@pytest.mark.parametrize("rel,cols", list(MANIFEST.items()), ids=list(MANIFEST))
def test_manifest_file_and_columns(rel, cols):
    df = _read(_manifest_path(rel))
    assert len(df) > 0, rel
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"{rel} lacks columns {missing}"


@pytest.mark.parametrize("name", FIGURES)
def test_figure_exists(name):
    p = (DRP_FIGURES if name.startswith("drp_") else paths.FIGURES) / f"{name}.png"
    assert p.is_file() and p.stat().st_size > 1000, p


def test_no_smoke_outputs_under_canonical_names():
    # PU learning runs in SMOKE mode without the uncommitted 05_nondrp input; its outputs must carry the suffix
    for p in DRP.glob("pu_*.csv"):
        assert p.stem.endswith("_SMOKE") or "mode" not in pd.read_csv(p).columns or \
            (pd.read_csv(p)["mode"] != "SMOKE").all(), p


# ----------------------------------------------------------------------------- helpers
def _compare(new: pd.DataFrame, ref: pd.DataFrame, keys: list[str], cols: list[str], tol=0.0,
             strings: list[str] = ()):
    """Join ``new`` and ``ref`` on ``keys``; every reference row must be present and numerically within ``tol``.

    ``tol`` is a number or a function of the merged frame returning one tolerance per row;
    ``tol=0`` demands exact equality (NaN in both tables counts as equal).
    """
    assert not ref.duplicated(keys).any() and not new.duplicated(keys).any()
    m = ref.merge(new, on=keys, how="left", suffixes=("_ref", "_new"), indicator=True)
    assert (m["_merge"] == "both").all(), f"rows missing in new table:\n{m.loc[m._merge != 'both', keys]}"
    for c in cols:
        a, b = m[c + "_ref"].astype(float).to_numpy(), m[c + "_new"].astype(float).to_numpy()
        t = np.asarray(tol(m) if callable(tol) else tol, dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.where(both_nan, 0.0, np.abs(a - b))
        bad = ~(diff <= t)
        assert not bad.any(), f"column {c}: max|diff| {np.nanmax(diff):.3g}\n{m.loc[bad, keys]}"
    for c in strings:
        a, b = m[c + "_ref"].fillna(""), m[c + "_new"].fillna("")
        assert (a == b).all(), f"column {c} differs:\n{m.loc[a != b, keys]}"


def _drp(ref: pd.DataFrame) -> pd.DataFrame:
    return ref[ref["dataset"].str.startswith("DRP")]


def _gw(ref: pd.DataFrame) -> pd.DataFrame:
    return ref[ref["dataset"] == "GW"]


# ----------------------------------------------------------------------------- 2. DRP robustness: exact
def test_drp_identity_baselines_exact():
    _compare(_read(DRP / "identity_baselines.csv"), _drp(_read(REV / "identity_baselines.csv")),
             ["dataset", "baseline"], ["test_aucpr", "test_auc"])


def test_drp_grouped_split_exact():
    _compare(_read(DRP / "grouped_split.csv"), _drp(_read(REV / "grouped_split.csv")), ["dataset", "model"],
             ["random_aucpr_mean", "grouped_aucpr_mean", "drop"],
             strings=["random_aucpr", "random_auc", "grouped_aucpr", "grouped_auc"])


def test_drp_bootstrap_ci_exact():
    _compare(_read(DRP / "bootstrap_ci.csv"), _drp(_read(REV / "bootstrap_ci.csv")), ["dataset", "model"],
             ["aucpr", "ci_low", "ci_high", "diff_vs_TF-IDF LR text only", "diff_ci_low", "diff_ci_high"])


def test_drp_publisher_grouped_cv_exact():
    new = _read(DRP / "publisher_grouped_cv.csv").rename(columns={
        "aucpr_unseen": "aucpr", "auc_unseen": "auc", "aucpr_seen": "within_agency_random_split_aucpr",
        "within_publisher_aucpr_seen": "within_publisher_aucpr_random"})
    _compare(new, _drp(_read(REV / "leave_agency_out.csv")), ["dataset", "model"],
             ["aucpr", "auc", "within_agency_random_split_aucpr", "within_publisher_aucpr_unseen",
              "within_publisher_aucpr_random", "within_publisher_chance", "n_publishers_mixed"])


def test_drp_masked_text_exact():
    _compare(_read(DRP / "masked_text.csv"), _drp(_read(REV / "masked_text.csv")), ["dataset", "variant", "model"],
             ["aucpr", "auc", "n_masked_tokens"])


def test_drp_cdc_lopo_temporal_exact():
    ref = _read(REV / "drp_robustness_cdc_lopo_temporal.csv")
    new = pd.concat([_read(DRP / f) for f in ["cdc_removed.csv", "leave_one_publisher_out.csv", "temporal_split.csv"]])
    assert len(new) == len(ref)
    _compare(new, ref, ["analysis", "pool", "model"],
             ["aucpr", "auc", "n_train", "n_test", "test_positives", "test_prevalence", "seen_aucpr_text",
              "cdc_share_train_pos", "cdc_share_test_pos"])


def test_drp_canonical_pool_refit_equals_06_01():
    canon = _read(DRP / "corrected_pool_refit.csv").query("pool == 'canonical'")
    _compare(canon, _read(DRP / "broad_refit.csv"), ["feature_set"],
             ["tfidf_test_aucpr", "emb_test_aucpr", "tfidf_test_auc", "emb_test_auc"], tol=1e-12)


def test_drp_sa_identity_baselines_match_revision_columns():
    d = _read(DRP / "sa_identity_baselines.csv").dropna(subset=["revision_test_aucpr"])
    assert len(d) >= 2
    np.testing.assert_array_equal(d["test_aucpr"], d["revision_test_aucpr"])


# ----------------------------------------------------------------------------- DRP tables vs paper
@pytest.mark.parametrize("pool,tol", [("broad", 0.001), ("sa", 0.0001)])
def test_drp_refit_close_to_paper(pool, tol):
    # decisions: broad Table 5/14 within 0.0006 of the paper, SA within 4.8e-5
    d = _read(DRP / f"{pool}_refit.csv")
    assert d["max_abs_diff_vs_paper"].max() < tol


@pytest.mark.parametrize("pool", ["broad", "sa"])
def test_drp_text_baselines_match_paper_3dp(pool):
    d = _read(DRP / f"{pool}_text_baselines.csv").dropna(subset=["paper_test_aucpr"])
    assert len(d) >= 4
    # Table 4 / App. H are printed to 3 decimals; the SA embeddings cell sits 0.0006 from the rounded value
    assert (d["test_aucpr"] - d["paper_test_aucpr"]).abs().max() <= 0.0011


# ----------------------------------------------------------------------------- 3. GW vs revision (tolerance)
TABLE3 = ["Text TF-IDF", "Metadata", "Text+Meta TF-IDF", "Text Emb", "Text+Meta Emb"]


def test_gw_model_comparison_vs_revision():
    new = _read(GW / "gw_model_comparison.csv")
    ref = _read(REV / "gw_model_comparison_full.csv")
    assert set(TABLE3) <= set(new["condition"])
    tol = lambda m: np.select([m["model"] == "XGBoost", m["model"] == "LinearSVC"], [XGB_TOL, SVC_TOL],  # noqa: E731
                              GW_TOL)
    _compare(new, ref, ["model", "condition"],
             ["test_aucpr", "test_auc", "aucpr_EPA", "aucpr_NIH", "aucpr_NSF", "aucpr_SAMHSA"], tol=tol)


def test_gw_model_comparison_xgboost_exact():
    """XGBoost cells reproduce the revision CSV only with xgboost==3.2.0."""
    new = _read(GW / "gw_model_comparison.csv").query("model == 'XGBoost'")
    ref = _read(REV / "gw_model_comparison_full.csv").query("model == 'XGBoost'")
    _compare(new, ref, ["model", "condition"], ["test_aucpr", "test_auc", "aucpr_NIH"], tol=XGB_TOL)


def test_gw_model_comparison_wide_table_consistent():
    long = _read(GW / "gw_model_comparison.csv").pivot(index="model", columns="condition", values="test_aucpr")
    wide = _read(GW / "gw_model_comparison_aucpr.csv").set_index("model")
    for c in long.columns:
        np.testing.assert_allclose(wide.loc[long.index, c], long[c], atol=1e-12)


def test_gw_within_agency_is_family_mean():
    """Table A1 = mean over model families of the per-agency AUC-PR in the model comparison."""
    mc = _read(GW / "gw_model_comparison.csv")
    a1 = _read(GW / "gw_within_agency_aucpr.csv").set_index("feature_set")
    means = mc[mc["condition"].isin(TABLE3)].groupby("condition")[["aucpr_EPA", "aucpr_NIH", "aucpr_NSF"]].mean()
    for cond in TABLE3:
        np.testing.assert_allclose(a1.loc[cond, ["EPA", "NIH", "NSF"]].astype(float),
                                   means.loc[cond].to_numpy(), atol=1e-9)


def test_gw_lr_refit_vs_revision():
    ref = _read(REV / "gw_refit.csv").query("sample == 'full'")
    _compare(_read(GW / "gw_lr_refit.csv"), ref, ["repr", "condition"], ["test_aucpr", "test_auc"], tol=GW_TOL,
             strings=["cv_aucpr", "cv_auc"])


def test_gw_identity_baselines_vs_revision():
    _compare(_read(GW / "gw_identity_baselines.csv"), _gw(_read(REV / "identity_baselines.csv")),
             ["dataset", "baseline"], ["test_aucpr", "test_auc"], tol=GW_TOL)


def test_gw_shap_groups_vs_revision():
    ref = _read(REV / "gw_shap_groups.csv").rename(columns={"Unnamed: 0": "group"}).query("sample == 'full'")
    # the revision CSV is rounded to 1 decimal
    _compare(_read(GW / "gw_shap_groups.csv"), ref, ["group"], ["TF-IDF + meta LR", "Embeddings + meta LR"],
             tol=0.05 + 1e-9)


def test_gw_per_agency_errors_vs_revision():
    ref = _read(REV / "gw_per_agency.csv").query("sample == 'full'")
    _compare(_read(GW / "gw_per_agency_errors.csv"), ref, ["agency", "variant"],
             ["n", "pos", "aucpr", "TP", "FN", "FP", "TN"], tol=GW_TOL)


def test_gw_masked_text_vs_revision():
    _compare(_read(GW / "gw_masked_text.csv"), _gw(_read(REV / "masked_text.csv")), ["dataset", "variant", "model"],
             ["n_masked_tokens", "aucpr", "auc", "aucpr_EPA", "aucpr_NIH", "aucpr_NSF"], tol=GW_TOL,
             strings=["top_adverse_terms"])


def test_gw_leave_agency_out_vs_revision():
    _compare(_read(GW / "gw_leave_agency_out.csv"), _gw(_read(REV / "leave_agency_out.csv")),
             ["dataset", "held_out", "model"],
             ["n", "positives", "prevalence", "aucpr", "auc", "within_agency_random_split_aucpr"], tol=GW_TOL)


def test_gw_without_duke_vs_revision():
    _compare(_read(GW / "gw_without_duke.csv"), _read(REV / "without_duke.csv"), ["sample", "model"],
             ["n_test", "aucpr", "auc", "nih_aucpr", "nih_prevalence"], tol=GW_TOL, strings=["terms"])


def test_gw_temporal_split_vs_revision():
    ref = _read(REV / "temporal_split.csv")
    _compare(_read(GW / "gw_temporal_split.csv"), ref, ["split", "model"],
             [c for c in ref.columns if c not in ("split", "model")], tol=GW_TOL)


def test_gw_grouped_split_vs_revision():
    """Random-CV columns match the revision; grouped folds use the deterministic psar.gw.gw_groups
    (revision used salted hash() labels), so only a loose check is made for them."""
    new, ref = _read(GW / "gw_grouped_split.csv"), _gw(_read(REV / "grouped_split.csv"))
    _compare(new, ref, ["dataset", "model"], ["random_aucpr_mean"], tol=GW_TOL, strings=["random_aucpr", "random_auc"])
    _compare(new, ref, ["dataset", "model"], ["grouped_aucpr_mean"], tol=0.005)
    g = new.set_index("model")["grouped_aucpr_mean"]
    assert g["TF-IDF LR (text)"] == pytest.approx(0.8143, abs=1e-4)


def test_gw_bootstrap_ci_vs_revision():
    """All rows except LightGBM equal the revision; the LightGBM row now uses float64 metadata (0.9426 = Table 3)."""
    lgbm = "LightGBM text+meta (Table 3 best)"
    new = _read(GW / "gw_bootstrap_ci.csv")
    ref = _gw(_read(REV / "bootstrap_ci.csv"))
    _compare(new, ref[ref["model"] != lgbm], ["dataset", "model"],
             ["aucpr", "ci_low", "ci_high", "diff_vs_TF-IDF LR text only", "diff_ci_low", "diff_ci_high"], tol=GW_TOL)
    assert new.set_index("model").loc[lgbm, "aucpr"] == pytest.approx(0.9426, abs=1e-4)


# ----------------------------------------------------------------------------- 4. internal GW cross-checks
def test_gw_test_predictions_reproduce_tables():
    p = _read(GW / "test_predictions.csv")
    assert len(p) == 2140 and p["row_id"].is_unique
    assert p["y"].mean() == pytest.approx(0.2687, abs=1e-4)
    refit = _read(GW / "gw_lr_refit.csv").set_index(["repr", "condition"])["test_aucpr"]
    assert aucpr(p["y"], p["text_only"]) == pytest.approx(refit[("TF-IDF", "Text only")], abs=1e-9)
    assert aucpr(p["y"], p["full"]) == pytest.approx(refit[("TF-IDF", "+ all metadata")], abs=1e-9)
    mc = _read(GW / "gw_model_comparison.csv").set_index(["model", "condition"])["test_aucpr"]
    assert aucpr(p["y"], p["lgbm_text_meta"]) == pytest.approx(mc[("LightGBM", "Text+Meta TF-IDF")], abs=1e-9)


def test_gw_headline_numbers_in_tables():
    refit = _read(GW / "gw_lr_refit.csv").set_index(["repr", "condition"])["test_aucpr"]
    assert refit[("TF-IDF", "Text only")] == pytest.approx(0.8329, abs=1e-4)
    assert refit[("TF-IDF", "+ all metadata")] == pytest.approx(0.9073, abs=1e-4)
    ib = _read(GW / "gw_identity_baselines.csv").set_index("baseline")["test_aucpr"]
    assert ib["Agency only"] == pytest.approx(0.6023, abs=1e-4)
    assert ib["Institution only"] == pytest.approx(0.7714, abs=1e-4)
