"""Evaluation helpers: metrics, identity baselines, bootstrap CIs, linear SHAP group shares, per-group
error analysis and random-vs-grouped cross-validation.

Consolidated from ``general/revision/lr_analyses.py`` and ``robustness_analyses.py``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from .models import SEED


# ----------------------------------------------------------------------------- metrics
def _both_classes(y) -> bool:
    m = float(np.mean(np.asarray(y)))
    return 0 < m < 1


def aucpr(y, s) -> float:
    """Average precision (AUC-PR); NaN if ``y`` has a single class."""
    return average_precision_score(y, s) if _both_classes(y) else np.nan


def auc(y, s) -> float:
    """ROC AUC; NaN if ``y`` has a single class."""
    return roc_auc_score(y, s) if _both_classes(y) else np.nan


def scores(y, s) -> dict:
    """``{"aucpr": ..., "auc": ..., "n": ..., "positives": ..., "prevalence": ...}``."""
    y = np.asarray(y)
    return {"aucpr": aucpr(y, s), "auc": auc(y, s), "n": len(y), "positives": int(y.sum()),
            "prevalence": float(y.mean()) if len(y) else np.nan}


def fmt_cv(values) -> str:
    """``"mean ± std"`` with 4 decimals (CV columns in the paper tables)."""
    v = np.asarray(values)
    return f"{v.mean():.4f} ± {v.std():.4f}"


def cv_mean(value) -> float:
    """Mean of a :func:`fmt_cv` string (``"0.9123 ± 0.0101"`` -> 0.9123); numbers are returned as floats."""
    if isinstance(value, str):
        return float(value.split("±")[0])
    return float(value)


def best_family(comparison: pd.DataFrame, condition: str | None = None, cv_col: str = "cv_aucpr") -> pd.Series:
    """Row of a model-family comparison table (``model``, ``condition``, ``cv_aucpr``, ``test_aucpr``, ...) with the
    highest mean CV AUC-PR (training-split cross-validation), optionally within one ``condition``.

    Model selection must not look at the test set: the "best family" is the CV winner, and its test score is then
    reported as is. Ties are broken by the order of the rows."""
    d = comparison if condition is None else comparison[comparison["condition"] == condition]
    cv = d[cv_col].map(cv_mean).to_numpy()
    return d.iloc[int(np.nanargmax(cv))]


# ----------------------------------------------------------------------------- baselines
def prior_scores(train: pd.DataFrame, test: pd.DataFrame, key: str, y: str) -> np.ndarray:
    """Identity baseline: score = training positive rate of the test row's ``key`` value
    (agency, institution, publisher, ...); unseen values get the overall training rate."""
    rates = train.groupby(key)[y].mean()
    return test[key].map(rates).fillna(train[y].mean()).values


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_ci(y, score_dict: dict[str, np.ndarray], n: int = 2000, rng=SEED,
                 metric: Callable = average_precision_score, level: float = 95.0) -> pd.DataFrame:
    """Percentile bootstrap CIs over test rows, plus *paired* differences vs the first model.

    Parameters
    ----------
    y : test labels; score_dict : ``{model: test scores}`` (first entry is the reference).
    n : bootstrap replicates (resamples with a single class are discarded).
    rng : seed or ``np.random.Generator``. The revision script used one module-level
        ``default_rng(42)`` shared by GW then DRP broad then DRP SA; pass the same Generator to
        successive calls to reproduce that exactly.

    Returns one row per model: ``model, aucpr, ci_low, ci_high`` and for non-reference models
    ``diff_vs_<ref>, diff_ci_low, diff_ci_high``.
    """
    y = np.asarray(y)
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    idx = [i for i in idx if 0 < y[i].mean() < 1]
    names = list(score_dict)
    sc = {k: np.asarray(v) for k, v in score_dict.items()}
    bs = {k: np.array([metric(y[i], sc[k][i]) for i in idx]) for k in names}
    lo_q, hi_q = (100 - level) / 2, 100 - (100 - level) / 2
    rows = []
    for k in names:
        lo, hi = np.percentile(bs[k], [lo_q, hi_q])
        r = {"model": k, "aucpr": metric(y, sc[k]), "ci_low": lo, "ci_high": hi}
        if k != names[0]:
            dlo, dhi = np.percentile(bs[k] - bs[names[0]], [lo_q, hi_q])
            r.update({"diff_vs_" + names[0]: metric(y, sc[k]) - metric(y, sc[names[0]]),
                      "diff_ci_low": dlo, "diff_ci_high": dhi})
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- linear SHAP
def linear_shap_values(coef, X_train, X_test) -> np.ndarray:
    """Exact interventional SHAP values of a linear model with independent features:
    ``phi = coef * (x - mean_train)`` (log-odds scale), shape ``(n_test, n_features)``."""
    return np.asarray(coef).ravel() * (np.asarray(X_test) - np.asarray(X_train).mean(axis=0))


def linear_shap_group_shares(coef, X_train, X_test, names, group_of: Callable[[str], str]) -> pd.Series:
    """Percentage share of mean |SHAP| per feature group (sums to 100).

    ``group_of`` maps a transformed feature name to a group (e.g. :func:`psar.gw.feature_group`).
    """
    phi = np.abs(linear_shap_values(coef, X_train, X_test)).mean(axis=0)
    s = pd.Series(phi, index=[group_of(n) for n in names]).groupby(level=0).sum()
    return 100 * s / s.sum()


# ----------------------------------------------------------------------------- per-group errors
def confusion_at(y, s, threshold: float = 0.5) -> dict:
    """``{"TP", "FN", "FP", "TN"}`` counts at ``score >= threshold``."""
    y = np.asarray(y)
    yp = (np.asarray(s) >= threshold).astype(int)
    return {"TP": int(((yp == 1) & (y == 1)).sum()), "FN": int(((yp == 0) & (y == 1)).sum()),
            "FP": int(((yp == 1) & (y == 0)).sum()), "TN": int(((yp == 0) & (y == 0)).sum())}


def per_group_metrics(y, score_dict: dict[str, np.ndarray], groups, threshold: float = 0.5,
                      group_name: str = "group") -> pd.DataFrame:
    """Per group (e.g. agency) and per model: n, positives, AUC-PR (NaN if one class) and the confusion
    counts at ``threshold`` (paper per-agency error analysis, 05_evaluation / Table A3)."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    rows = []
    for g in sorted(pd.unique(groups)):
        m = groups == g
        for name, s in score_dict.items():
            s = np.asarray(s)
            rows.append({group_name: g, "variant": name, "n": int(m.sum()), "pos": int(y[m].sum()),
                         "aucpr": aucpr(y[m], s[m]), **confusion_at(y[m], s[m], threshold)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- CV
def cv_random_vs_grouped(est, X, y, groups, n_splits: int = 5, seed: int = SEED, label: str = "",
                         dataset: str = "") -> dict:
    """Compare stratified random K-fold CV with ``StratifiedGroupKFold`` (near-duplicate clusters / series
    never split across folds). Returns mean ± std strings, ``*_aucpr_mean`` and ``drop`` (random - grouped)."""
    out = {"dataset": dataset, "model": label}
    for name, cv in [("random", StratifiedKFold(n_splits, shuffle=True, random_state=seed)),
                     ("grouped", StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed))]:
        r = cross_validate(est, X, y, groups=groups if name == "grouped" else None, cv=cv,
                           scoring=["average_precision", "roc_auc"])
        out[f"{name}_aucpr"] = fmt_cv(r["test_average_precision"])
        out[f"{name}_auc"] = fmt_cv(r["test_roc_auc"])
        out[f"{name}_aucpr_mean"] = r["test_average_precision"].mean()
    out["drop"] = out["random_aucpr_mean"] - out["grouped_aucpr_mean"]
    return out


def cv_scores(est, X, y, cv=None) -> dict:
    """5-fold stratified CV (seed 42) AUC-PR / ROC AUC as ``"mean ± std"`` strings plus raw means."""
    cv = cv if cv is not None else StratifiedKFold(5, shuffle=True, random_state=SEED)
    r = cross_validate(est, X, y, cv=cv, scoring=["average_precision", "roc_auc"])
    return {"cv_aucpr": fmt_cv(r["test_average_precision"]), "cv_auc": fmt_cv(r["test_roc_auc"]),
            "cv_aucpr_mean": r["test_average_precision"].mean(), "cv_auc_mean": r["test_roc_auc"].mean()}
