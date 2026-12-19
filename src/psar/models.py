"""Model factories, stored Optuna hyperparameters and (CPU) Optuna objectives.

* :func:`tfidf` / :func:`lr`: the text representation and linear model used throughout the LR analyses
  (decision 6: TF-IDF 10k, 1-2 grams, sublinear tf, English stop words; ``LogisticRegression(
  class_weight="balanced", max_iter=5000)``, default ``C``).
* :func:`make_model`: one estimator per model family from a parameter dict as stored in
  ``config/*_optuna_best_params.json``. All CPU (no ``device="cuda"/"gpu"``, no CatBoost GPU).
* :func:`make_objective` / :func:`run_optuna`: the Optuna search used in ``grant_witness/04_modeling``
  (cell 102) and ``data_rescue_project/06_01_modeling_broad`` (cell 52) / ``06_02_modeling_sa`` (cell 51).
  The three notebooks use *identical* search spaces (see :data:`SEARCH_SPACES`); only the number of
  trials differs (:data:`N_TRIALS`). TPE sampler with seed 42, objective = mean 5-fold CV AUC-PR on the
  training split.

Stored best parameters (:func:`load_best_params`)
-------------------------------------------------
``gw``: copied from ``general/revision/gw_optuna_best_params.json`` (parsed from the 04_modeling Optuna
printouts; conditions named as in 04_modeling cell 97, e.g. ``"text tf idf + all meta"``; tuned on the
original complete-case sample).
``drp_broad`` / ``drp_sa``: extracted from the ``-> best: {...}`` printouts of 06_01 (cells 55-67) and
06_02 (cells 54-66); conditions named as in those notebooks (``"Text TF-IDF"``, ``"Metadata"``,
``"Text+Meta TF-IDF"``, ``"Text Emb"``, ``"Text+Meta Emb"``). CatBoost has no stored parameters for DRP
(both searches were interrupted). They agree with paper Tables 19/21 except Table 21 MLP / TF-IDF /
text-only, where the paper prints ``(512, 256)`` but the notebook selected ``arch_idx=5`` = ``(512, 128)``.
MLP parameters store ``arch_idx`` (index into :data:`MLP_ARCHITECTURES`), not the layer sizes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from .paths import CONFIG

SEED = 42
"""Global random seed (decision 7)."""

MODEL_FAMILIES = ["LinearSVC", "RandomForest", "LightGBM", "XGBoost", "HistGradBoost", "MLP", "CatBoost"]
"""Model families of the comparison tables (CatBoost needs the optional ``catboost`` package)."""

MLP_ARCHITECTURES = [(128,), (256,), (512,), (256, 128), (512, 256), (512, 128), (256, 128, 64), (512, 256, 128)]
"""Hidden-layer architectures searched by Optuna (``arch_idx`` indexes this list)."""

N_TRIALS = {
    "gw": {"XGBoost": 50, "LightGBM": 50, "LinearSVC": 50, "RandomForest": 50, "HistGradBoost": 50, "MLP": 50,
           "CatBoost": 100},
    "drp_broad": {"XGBoost": 80, "LightGBM": 20, "LinearSVC": 20, "RandomForest": 20, "HistGradBoost": 20,
                  "MLP": 20, "CatBoost": 20},
    "drp_sa": {"XGBoost": 80, "LightGBM": 80, "LinearSVC": 80, "RandomForest": 80, "HistGradBoost": 80, "MLP": 80,
               "CatBoost": 100},
}
"""Optuna trials per family as run in 04_modeling (cells 104-120), 06_01 (cells 55-67), 06_02 (cells 54-66).
CatBoost was only searched on the ``Metadata`` and ``Text+Meta Emb`` conditions and was interrupted in both
DRP notebooks."""

SEARCH_SPACES = {
    "XGBoost": {"max_depth": ("int", 3, 10), "learning_rate": ("float_log", 0.01, 0.3),
                "n_estimators": ("int", 100, 2000), "min_child_weight": ("int", 1, 10),
                "subsample": ("float", 0.5, 1.0), "colsample_bytree": ("float", 0.5, 1.0),
                "reg_alpha": ("float_log", 1e-4, 10.0), "reg_lambda": ("float_log", 1e-4, 10.0),
                "gamma": ("float", 0.0, 1.0)},
    "LightGBM": {"num_leaves": ("int", 20, 300), "max_depth": ("int", 3, 10),
                 "learning_rate": ("float_log", 0.01, 0.3), "n_estimators": ("int", 100, 1500),
                 "min_child_samples": ("int", 5, 100), "subsample": ("float", 0.5, 1.0),
                 "colsample_bytree": ("float", 0.5, 1.0), "reg_alpha": ("float_log", 1e-4, 10.0),
                 "reg_lambda": ("float_log", 1e-4, 10.0)},
    "LinearSVC": {"C": ("float_log", 1e-3, 1e2)},
    "RandomForest": {"n_estimators": ("int", 100, 500), "max_depth": ("int", 3, 15),
                     "min_samples_leaf": ("int", 1, 10), "max_features": ("cat", ["sqrt", "log2"])},
    "HistGradBoost": {"max_iter": ("int", 100, 500), "learning_rate": ("float_log", 0.01, 0.3),
                      "max_depth": ("int", 2, 6), "min_samples_leaf": ("int", 1, 20),
                      "l2_regularization": ("float_log", 1e-4, 1.0)},
    "CatBoost": {"depth": ("int", 4, 10), "learning_rate": ("float_log", 0.01, 0.3),
                 "iterations": ("int", 200, 2000), "l2_leaf_reg": ("float", 1.0, 10.0),
                 "bagging_temperature": ("float", 0.0, 1.0), "random_strength": ("float", 0.0, 2.0)},
    "MLP": {"arch_idx": ("int", 0, len(MLP_ARCHITECTURES) - 1), "alpha": ("float_log", 1e-5, 1e-1),
            "learning_rate_init": ("float_log", 1e-4, 1e-2), "batch_size": ("cat", [64, 128, 256])},
}
"""Optuna search spaces, in suggestion order (identical in 04_modeling, 06_01 and 06_02).
``("int", lo, hi)`` -> ``suggest_int``; ``("float", lo, hi)`` / ``("float_log", lo, hi)`` -> ``suggest_float``
(log scale); ``("cat", choices)`` -> ``suggest_categorical``."""


# ----------------------------------------------------------------------------- basic factories
def tfidf(**overrides) -> TfidfVectorizer:
    """TF-IDF vectoriser: 10,000 features, 1-2 grams, sublinear tf, English stop words."""
    kw = dict(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    kw.update(overrides)
    return TfidfVectorizer(**kw)


def lr(**overrides) -> LogisticRegression:
    """``LogisticRegression(solver="lbfgs", max_iter=5000, class_weight="balanced")`` (default C=1)."""
    kw = dict(solver="lbfgs", max_iter=5000, class_weight="balanced")
    kw.update(overrides)
    return LogisticRegression(**kw)


def column_transformer(transformers: list[tuple]) -> ColumnTransformer:
    """Dense ``ColumnTransformer`` that drops unlisted columns (``remainder="drop", sparse_threshold=0``)."""
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def _pick(p: dict, keys: list[str]) -> dict:
    return {k: p[k] for k in keys}


def make_model(family: str, params: dict, class_ratio: float | None = None, n_jobs: int = 8,
               random_state: int = SEED):
    """Build an (unfitted) CPU estimator of ``family`` from an Optuna parameter dict.

    Parameters
    ----------
    family : one of :data:`MODEL_FAMILIES`.
    params : best parameters as stored in ``config/*_optuna_best_params.json``.
    class_ratio : negatives / positives in the training split; used as XGBoost ``scale_pos_weight``
        (required for XGBoost). Other families use ``class_weight="balanced"`` (RandomForest:
        ``"balanced_subsample"``; CatBoost: ``auto_class_weights="Balanced"``; MLP: unweighted).
    n_jobs : threads for XGBoost / LightGBM (RandomForest always uses all cores, as in the notebooks).

    Fixed settings mirror the notebooks' ``make_*_model`` factories, minus the GPU flags.
    """
    if family == "XGBoost":
        from xgboost import XGBClassifier
        if class_ratio is None:
            raise ValueError("XGBoost needs class_ratio (neg/pos in the training split)")
        return XGBClassifier(**_pick(params, list(SEARCH_SPACES["XGBoost"])), scale_pos_weight=class_ratio,
                             objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                             random_state=random_state, n_jobs=n_jobs, verbosity=0)
    if family == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**_pick(params, list(SEARCH_SPACES["LightGBM"])), class_weight="balanced",
                                  random_state=random_state, n_jobs=n_jobs, verbose=-1)
    if family == "LinearSVC":
        return CalibratedClassifierCV(LinearSVC(C=params["C"], class_weight="balanced", max_iter=5000))
    if family == "RandomForest":
        return RandomForestClassifier(**_pick(params, list(SEARCH_SPACES["RandomForest"])),
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=random_state)
    if family == "HistGradBoost":
        return HistGradientBoostingClassifier(**_pick(params, list(SEARCH_SPACES["HistGradBoost"])),
                                              class_weight="balanced", random_state=random_state)
    if family == "MLP":
        return MLPClassifier(hidden_layer_sizes=MLP_ARCHITECTURES[params["arch_idx"]], activation="relu",
                             alpha=params["alpha"], learning_rate_init=params["learning_rate_init"],
                             batch_size=params["batch_size"], max_iter=300, early_stopping=True,
                             random_state=random_state)
    if family == "CatBoost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as e:  # optional dependency
            raise ImportError("CatBoost is optional: pip install catboost") from e
        return CatBoostClassifier(**_pick(params, list(SEARCH_SPACES["CatBoost"])), auto_class_weights="Balanced",
                                  eval_metric="AUC", task_type="CPU", random_seed=random_state,
                                  thread_count=n_jobs, verbose=0)
    raise ValueError(f"unknown model family {family!r}; expected one of {MODEL_FAMILIES}")


def catboost_available() -> bool:
    """True if the optional ``catboost`` package is importable."""
    try:
        import catboost  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------------------- stored params
def best_params_path(name: str) -> Path:
    """``config/<name>_optuna_best_params.json`` for ``name`` in ``gw``, ``drp_broad``, ``drp_sa``."""
    return CONFIG / f"{name}_optuna_best_params.json"


def load_best_params(name: str) -> dict:
    """Load stored Optuna best parameters ``{family: {condition: params}}``.

    ``name`` is ``"gw"``, ``"drp_broad"`` or ``"drp_sa"`` (or a path to a JSON file).
    """
    p = Path(name) if str(name).endswith(".json") else best_params_path(name)
    with open(p) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- Optuna (CPU)
def suggest_params(trial, family: str) -> dict:
    """Draw one parameter set for ``family`` from :data:`SEARCH_SPACES` (same order as the notebooks)."""
    out = {}
    for k, spec in SEARCH_SPACES[family].items():
        kind = spec[0]
        if kind == "int":
            out[k] = trial.suggest_int(k, spec[1], spec[2])
        elif kind == "float":
            out[k] = trial.suggest_float(k, spec[1], spec[2])
        elif kind == "float_log":
            out[k] = trial.suggest_float(k, spec[1], spec[2], log=True)
        else:
            out[k] = trial.suggest_categorical(k, spec[1])
    return out


def cv_splitter(n_splits: int = 5, seed: int = SEED) -> StratifiedKFold:
    """``StratifiedKFold(5, shuffle=True, random_state=42)`` used for tuning and CV scores."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def make_objective(family: str, skf=None, class_ratio: float | None = None, n_jobs: int = 1,
                   cv_n_jobs: int | None = None) -> Callable:
    """Optuna objective ``objective(trial, X_tr, y_tr) -> mean CV AUC-PR`` for ``family`` (CPU).

    Mirrors 04_modeling cell 102 / 06_01 cell 52 / 06_02 cell 51 with GPU flags removed. ``cv_n_jobs``
    defaults to the notebooks' choice (``-1`` for LinearSVC / RandomForest / HistGradBoost, else ``1``).
    """
    skf = skf if skf is not None else cv_splitter()
    if cv_n_jobs is None:
        cv_n_jobs = -1 if family in ("LinearSVC", "RandomForest", "HistGradBoost") else 1

    def objective(trial, X_tr, y_tr):
        model = make_model(family, suggest_params(trial, family), class_ratio=class_ratio, n_jobs=n_jobs)
        return cross_val_score(model, X_tr, y_tr, cv=skf, scoring="average_precision", n_jobs=cv_n_jobs).mean()

    return objective


def run_optuna(family: str, X_tr, y_tr, n_trials: int, skf=None, class_ratio: float | None = None,
               seed: int = SEED, n_jobs: int = 1, show_progress_bar: bool = False):
    """Run the TPE search (sampler seed 42, maximise CV AUC-PR) and return the ``optuna.Study``.

    ``study.best_params`` has the same shape as the stored JSON entries. Requires ``optuna``.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    obj = make_objective(family, skf=skf, class_ratio=class_ratio, n_jobs=n_jobs)
    study.optimize(lambda t: obj(t, X_tr, y_tr), n_trials=n_trials, show_progress_bar=show_progress_bar)
    return study


def class_ratio_of(y) -> float:
    """Negatives / positives in ``y`` (XGBoost ``scale_pos_weight``)."""
    y = np.asarray(y)
    return float((y == 0).sum()) / float((y == 1).sum())
