"""Quick recomputation of a few headline numbers with ``psar`` (each well under 20 s on a laptop CPU).

Expected values are the published / revision numbers (general/revision/results: gw_refit.csv,
identity_baselines.csv, masked_text.csv), which the executed notebooks reproduce:

* GW TF-IDF LR text only 0.8329 and text + all metadata 0.9073 (grant_witness/04_modeling, Table 5/13);
* GW agency-only / institution-only identity baselines 0.6023 / 0.7714 (grant_witness/06_robustness);
* DRP broad TF-IDF LR text only 0.9747 (06_01, Table 5/14), DRP same-agency text only 0.9146 and
  publisher-only baseline 0.7182 (06_02 / 09_robustness).
"""
from __future__ import annotations

import pytest

from psar import drp, gw
from psar.evaluation import aucpr, prior_scores

TOL = 1e-3


def _fit_score(pipe, tr, te, y):
    return aucpr(te[y], pipe.fit(tr, tr[y]).predict_proba(te)[:, 1])


def test_gw_tfidf_text_only(gw_full):
    tr, te, _ = gw_full
    assert _fit_score(gw.gw_pipe(), tr, te, gw.TARGET) == pytest.approx(0.8329, abs=TOL)


def test_gw_tfidf_text_all_metadata(gw_full):
    tr, te, _ = gw_full
    pipe = gw.gw_pipe(gw.ALL_NUM, gw.INST)
    assert _fit_score(pipe, tr, te, gw.TARGET) == pytest.approx(0.9073, abs=TOL)


def test_gw_all_metadata_condition_matches_pipe():
    # "+ all metadata" in gw_conditions() is the same feature set used above
    cond = {name: (num, cat, txt) for name, num, cat, txt in gw.gw_conditions()}
    assert cond["+ all metadata"] == (gw.ALL_NUM, gw.INST, True)


@pytest.mark.parametrize("key,expected", [("agency", 0.6023), ("org_name", 0.7714)])
def test_gw_identity_baselines(gw_full, key, expected):
    tr, te, _ = gw_full
    s = prior_scores(tr, te, key, gw.TARGET)
    assert aucpr(te[gw.TARGET], s) == pytest.approx(expected, abs=TOL)


def test_drp_broad_tfidf_text_only(drp_broad):
    df, tv, ts = drp_broad
    tr, te = df.iloc[tv], df.iloc[ts]
    assert _fit_score(drp.drp_pipe(), tr, te, drp.TARGET) == pytest.approx(0.9747, abs=TOL)


def test_drp_sa_tfidf_text_only(drp_sa):
    df, tv, ts = drp_sa
    tr, te = df.iloc[tv], df.iloc[ts]
    assert _fit_score(drp.drp_pipe(), tr, te, drp.TARGET) == pytest.approx(0.9146, abs=TOL)


def test_drp_sa_publisher_prior(drp_sa):
    df, tv, ts = drp_sa
    tr, te = df.iloc[tv], df.iloc[ts]
    s = prior_scores(tr, te, "publisher", drp.TARGET)
    assert aucpr(te[drp.TARGET], s) == pytest.approx(0.7182, abs=TOL)
