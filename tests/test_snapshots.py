"""DRP data snapshots: path routing (``psar.paths`` / ``psar.io`` / ``psar.plotting``), ``load_drp(snapshot=...)``,
feature-group guarantees and the Optuna helpers (stored-parameter names, pruning, parallel trials)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from psar import drp, io, models, paths, plotting

PAPER, NEW = "2026-02", "2026-12"


@pytest.fixture
def active_snapshot():
    """Restore the active snapshot (and the environment variable) after a test that changes it."""
    old, env = paths.DRP_SNAPSHOT, os.environ.get("PSAR_DRP_SNAPSHOT")
    yield
    paths.DRP_SNAPSHOT = old
    if env is None:
        os.environ.pop("PSAR_DRP_SNAPSHOT", None)
    else:
        os.environ["PSAR_DRP_SNAPSHOT"] = env


# ----------------------------------------------------------------------------- paths
def test_snapshot_constants():
    assert paths.SNAPSHOTS == (PAPER, NEW)
    assert paths.PAPER_SNAPSHOT == PAPER and paths.DEFAULT_SNAPSHOT == NEW
    assert paths.DRP_SNAPSHOT in paths.SNAPSHOTS


def test_default_snapshot_from_env():
    """Without PSAR_DRP_SNAPSHOT the default is 2026-12; the variable is honoured at import."""
    code = "from psar import paths; print(paths.DRP_SNAPSHOT)"
    env = {k: v for k, v in os.environ.items() if k != "PSAR_DRP_SNAPSHOT"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == NEW
    out = subprocess.run([sys.executable, "-c", code], env={**env, "PSAR_DRP_SNAPSHOT": PAPER},
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == PAPER
    bad = subprocess.run([sys.executable, "-c", code], env={**env, "PSAR_DRP_SNAPSHOT": "1999-01"},
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "unknown DRP snapshot" in bad.stderr


def test_snapshot_dir():
    assert paths.snapshot_dir(PAPER) == paths.DRP_DATA == paths.ROOT / "data_rescue_project" / "00_data"
    assert paths.snapshot_dir(NEW) == paths.DRP_DATA / "snapshots" / NEW
    with pytest.raises(ValueError):
        paths.snapshot_dir("2025-01")


def test_drp_results_dir():
    assert paths.drp_results_dir(NEW) == paths.RESULTS / "data_rescue_project"
    assert paths.drp_results_dir(PAPER) == paths.RESULTS / "data_rescue_project_2026-02"
    for s in (PAPER, NEW):
        assert paths.results_dir("drp", s) == paths.results_dir("data_rescue_project", s) == paths.drp_results_dir(s)
    # Grant Witness ignores the snapshot
    assert paths.results_dir("gw", PAPER) == paths.results_dir("grant_witness") == paths.RESULTS / "grant_witness"


def test_figures_dir():
    assert paths.figures_dir() == paths.FIGURES
    assert paths.figures_dir("gw", PAPER) == paths.FIGURES
    assert paths.figures_dir("drp", NEW) == paths.FIGURES
    assert paths.figures_dir("drp", PAPER) == paths.FIGURES / PAPER


def test_active_snapshot_routes_io(active_snapshot):
    paths.set_drp_snapshot(PAPER)
    assert os.environ["PSAR_DRP_SNAPSHOT"] == PAPER
    assert io.table_path("drp", "x") == paths.RESULTS / "data_rescue_project_2026-02" / "x.csv"
    assert io.table_path("drp", "x.csv", snapshot=NEW) == paths.RESULTS / "data_rescue_project" / "x.csv"
    paths.set_drp_snapshot(NEW)
    assert io.table_path("data_rescue_project", "x") == paths.RESULTS / "data_rescue_project" / "x.csv"
    assert io.table_path("gw", "x") == paths.RESULTS / "grant_witness" / "x.csv"
    with pytest.raises(ValueError):
        paths.set_drp_snapshot("nope")


def test_save_load_table_and_savefig_route_by_snapshot(tmp_path, monkeypatch, active_snapshot):
    """Redirect RESULTS to a temporary folder and check where tables and figures land."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    monkeypatch.setattr(paths, "FIGURES", tmp_path / "figures")
    df = pd.DataFrame({"a": [1, 2]})
    assert io.save_table(df, "drp", "t", snapshot=PAPER) == tmp_path / "data_rescue_project_2026-02" / "t.csv"
    paths.set_drp_snapshot(NEW)
    assert io.save_table(df, "drp", "t") == tmp_path / "data_rescue_project" / "t.csv"
    assert io.load_table("drp", "t", snapshot=PAPER).equals(df)
    fig, ax = plt.subplots()
    assert plotting.savefig(fig, "drp_x", close=True) == tmp_path / "figures" / "drp_x.png"
    fig, ax = plt.subplots()
    assert plotting.savefig(fig, "drp_x", snapshot=PAPER, close=True) == tmp_path / "figures" / PAPER / "drp_x.png"
    fig, ax = plt.subplots()
    assert plotting.savefig(fig, "gw_x", snapshot=PAPER, close=True) == tmp_path / "figures" / "gw_x.png"


def test_paper_results_moved_intact():
    """The paper-snapshot results live in results/data_rescue_project_2026-02/ (moved, not regenerated)."""
    d = paths.drp_results_dir(PAPER, create=False)
    assert (d / "broad_refit.csv").is_file() and (d / "identity_baselines.csv").is_file()
    assert (paths.FIGURES / PAPER / "drp_bootstrap_ci.png").is_file()


# ----------------------------------------------------------------------------- load_drp
def test_pool_paths():
    assert drp.pool_path("broad", PAPER) == paths.DRP_DATA / "05_broad_nb.parquet"
    assert drp.pool_path("sa", PAPER) == paths.DRP_DATA / "05_sa.parquet"
    assert drp.pool_path("broad", NEW) == paths.DRP_DATA / "snapshots" / NEW / "05_broad.parquet"
    assert drp.pool_path("sa", NEW) == paths.DRP_DATA / "snapshots" / NEW / "05_sa.parquet"
    with pytest.raises(ValueError):
        drp.pool_path("nope", PAPER)


def test_load_drp_paper_snapshot_is_the_committed_file(drp_broad):
    """load_drp(snapshot='2026-02') returns the committed file unchanged (plus `series`) and the paper split."""
    df, tv, ts = drp_broad
    raw = pd.read_parquet(paths.DRP_DATA / "05_broad_nb.parquet")
    pd.testing.assert_frame_equal(df.drop(columns="series"), raw)
    assert df.attrs["snapshot"] == PAPER and df.attrs["split_sizes"] == (2100, 526)
    assert drp.split_sizes("broad", PAPER) == (2100, 526) and drp.split_sizes("sa", PAPER) == (2011, 503)


def test_load_drp_follows_active_snapshot(active_snapshot):
    paths.set_drp_snapshot(PAPER)
    df, tv, ts = drp.load_drp("sa")
    assert df.attrs["snapshot"] == PAPER and (len(tv), len(ts)) == (2011, 503)


@pytest.mark.skipif(not drp.pool_path("broad", NEW).is_file(), reason="2026-12 pools not built yet")
@pytest.mark.parametrize("pool", ["broad", "sa"])
def test_load_drp_new_snapshot(pool):
    df, tv, ts = drp.load_drp(pool, snapshot=NEW)
    n = len(df)
    assert len(tv) + len(ts) == n and len(np.intersect1d(tv, ts)) == 0
    assert df.attrs["split_sizes"] == (len(tv), len(ts)) == drp.split_sizes(pool, NEW)
    assert abs(len(ts) - 0.2 * n) <= 1
    # same schema as the paper pools: every modelling column is present
    need = set(drp.DRP_NUM + drp.DRP_CAT + drp.EMB_COLS) | {"label", "all_text", "title", "publisher", "identifier"}
    assert not need - set(df.columns), sorted(need - set(df.columns))
    assert set(df[drp.TARGET].unique()) == {0, 1}


# ----------------------------------------------------------------------------- feature groups (C6)
def test_harvest_artefacts_are_not_features():
    feats = set(drp.DRP_NUM + drp.DRP_CAT)
    assert not feats & set(drp.HARVEST_ARTEFACT_COLS)
    for num, cat in [*drp.ABLATION_CONDITIONS.values(), *drp.META_ABLATION_CONDITIONS.values()]:
        assert not set(num + cat) & set(drp.HARVEST_ARTEFACT_COLS)
    assert "popularity" in drp.DRP_NUM  # kept as engagement in the default (paper) setting


def test_drop_popularity():
    num, cat = drp.meta_columns(drop=drp.POPULARITY_COLS)
    assert "popularity" not in num and len(num) == len(drp.DRP_NUM) - 1 and cat == drp.DRP_CAT
    assert drp.meta_columns() == (drp.DRP_NUM, drp.DRP_CAT)
    abl = drp.drop_features(drp.ABLATION_CONDITIONS, drp.POPULARITY_COLS)
    assert list(abl) == list(drp.ABLATION_CONDITIONS)
    assert abl["text + engagement"] == (["n_keywords"], [])
    assert abl["text only"] == ([], [])
    assert "engagement" not in drp.drop_features(drp.META_ABLATION_CONDITIONS, drp.DRP_ENGAGEMENT)


def test_table3_matrices_drop_popularity(drp_sa):
    df, tv, ts = drp_sa
    sub = np.r_[tv[:200], ts[:50]]
    d = df.iloc[sub].reset_index(drop=True)
    tr, te = np.arange(200), np.arange(200, 250)
    full = drp.table3_matrices(d, tr, te)
    nopop = drp.table3_matrices(d, tr, te, drop=drp.POPULARITY_COLS)
    assert full["Metadata"][0].shape[1] == nopop["Metadata"][0].shape[1] + 1
    np.testing.assert_array_equal(full["Text TF-IDF"][0], nopop["Text TF-IDF"][0])


# ----------------------------------------------------------------------------- stored parameters
def test_best_params_paths():
    c = paths.CONFIG
    assert models.best_params_path("drp_broad") == c / "drp_broad_optuna_best_params.json"
    assert models.best_params_path("drp_broad_2026-12") == c / "drp_broad_optuna_best_params_2026-12.json"
    assert models.best_params_path("drp_sa_2026-02") == c / "drp_sa_optuna_best_params.json"
    assert models.drp_params_name("broad", PAPER) == "drp_broad"
    assert models.drp_params_name("sa", NEW) == "drp_sa_2026-12"
    assert models.load_best_params("drp_sa_2026-02") == models.load_best_params("drp_sa")


def test_save_best_params_roundtrip(tmp_path):
    """save_best_params writes the stored-JSON layout byte for byte."""
    ref_path = paths.CONFIG / "drp_sa_optuna_best_params.json"
    ref = models.load_best_params("drp_sa")
    out = models.save_best_params(ref, tmp_path / "x.json")
    assert out.read_text() == ref_path.read_text()
    assert json.loads(out.read_text()) == ref


# ----------------------------------------------------------------------------- Optuna speed-ups
optuna = pytest.importorskip("optuna")


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=300) > 0.6).astype(int)
    return X, y


def test_run_optuna_prune_matches_cross_val_score(toy):
    """Unpruned trials with prune=True score exactly what the original cross_val_score objective scores."""
    X, y = toy
    a = models.run_optuna("LinearSVC", X, y, n_trials=4)
    b = models.run_optuna("LinearSVC", X, y, n_trials=4, prune=True)
    assert isinstance(b.pruner, optuna.pruners.MedianPruner)
    va = [t.value for t in a.trials]
    vb = [t.value for t in b.trials]  # < 5 trials: MedianPruner(n_startup_trials=5) never prunes
    np.testing.assert_allclose(va, vb, rtol=0, atol=1e-12)
    assert a.best_params == b.best_params
    # intermediate values: running mean after each of the 5 folds, the last one equal to the objective
    t = b.trials[0]
    assert sorted(t.intermediate_values) == [0, 1, 2, 3, 4]
    assert t.intermediate_values[4] == pytest.approx(t.value, abs=1e-12)


def test_run_optuna_default_is_reproducible(toy):
    X, y = toy
    a = models.run_optuna("HistGradBoost", X, y, n_trials=3)
    b = models.run_optuna("HistGradBoost", X, y, n_trials=3)
    assert [t.params for t in a.trials] == [t.params for t in b.trials]
    assert [t.value for t in a.trials] == [t.value for t in b.trials]


def test_run_optuna_parallel_and_pruning(toy):
    X, y = toy
    st = models.run_optuna("LinearSVC", X, y, n_trials=12, trial_n_jobs=3, prune=True)
    states = {t.state for t in st.trials}
    assert len(st.trials) == 12
    assert states <= {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    assert 0 < st.best_value <= 1


def test_tune_trials_default_and_env(monkeypatch):
    monkeypatch.delenv(models.TUNE_TRIALS_ENV, raising=False)
    assert models.DEFAULT_TUNE_TRIALS == 15 and models.tune_trials() == 15
    monkeypatch.setenv(models.TUNE_TRIALS_ENV, "30")
    assert models.tune_trials() == 30
    monkeypatch.setenv(models.TUNE_TRIALS_ENV, "0")
    with pytest.raises(ValueError):
        models.tune_trials()
    # the paper-snapshot trial counts are unchanged
    assert models.N_TRIALS["drp_sa"]["XGBoost"] == 80 and models.N_TRIALS["drp_broad"]["LightGBM"] == 20
