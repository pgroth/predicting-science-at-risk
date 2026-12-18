"""
Substitute for the Optuna run in grant_witness/04_modeling.ipynb (no GPU / no search needed).

Refits the six model families with the best hyperparameters that Optuna found
(general/revision/gw_optuna_best_params.json, parsed from the notebook outputs; tuned with
5-fold CV on training data only) and evaluates them on the held-out test set.

  python general/revision/gw_model_comparison.py full     # corrected sample (paper Table 3, GW columns)
  python general/revision/gw_model_comparison.py paper    # original complete-case sample (reproduction check)

Differences from the notebook: CPU instead of GPU for XGBoost/LightGBM (numbers can differ in the 3rd decimal).
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from common import FINANCIAL, KEYWORD, OUT, ColumnT, cat_encoder, gw_embeddings, load_gw, num_preprocessor

sample = sys.argv[1] if len(sys.argv) > 1 else "full"
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
BEST = json.load(open(OUT.parent / "gw_optuna_best_params.json"))
ARCH = [(128,), (256,), (512,), (256, 128), (512, 256), (512, 128), (256, 128, 64), (512, 256, 128)]

tr, te, temporal = load_gw(sample)
y_tr, y_te = tr["target_adverse"].values, te["target_adverse"].values
ratio = (y_tr == 0).sum() / (y_tr == 1).sum()

# features exactly as in 04_modeling cells 86-97 (opt_num + one-hot org_state and agency)
opt_num = FINANCIAL + KEYWORD + temporal
meta_pre = ColumnT(num_preprocessor(opt_num) + [cat_encoder(["org_state", "agency"])])
meta_tr = meta_pre.fit_transform(tr[opt_num + ["org_state", "agency"]])
meta_te = meta_pre.transform(te[opt_num + ["org_state", "agency"]])
tfidf = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
tf_tr = tfidf.fit_transform(tr["all_text"]).toarray().astype(np.float32)
tf_te = tfidf.transform(te["all_text"]).toarray().astype(np.float32)
emb_tr, emb_te = gw_embeddings(tr), gw_embeddings(te)

CONDS = {  # paper Table 3 conditions -> notebook condition names
    "Text TF-IDF": ("text tf idf", tf_tr, tf_te),
    "Metadata": ("all metadata", meta_tr, meta_te),
    "Text+Meta TF-IDF": ("text tf idf + all meta", np.hstack([tf_tr, meta_tr]), np.hstack([tf_te, meta_te])),
    "Text Emb": ("text emb", emb_tr, emb_te),
    "Text+Meta Emb": ("text emb + all meta", np.hstack([emb_tr, meta_tr]), np.hstack([emb_te, meta_te])),
}


def make(model, p):
    if model == "XGBoost":
        return XGBClassifier(**{k: p[k] for k in ["max_depth", "learning_rate", "n_estimators", "min_child_weight",
                                                    "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "gamma"]},
                             scale_pos_weight=ratio, objective="binary:logistic", eval_metric="aucpr",
                             tree_method="hist", random_state=42, n_jobs=8, verbosity=0)
    if model == "LightGBM":
        return lgb.LGBMClassifier(**{k: p[k] for k in ["num_leaves", "max_depth", "learning_rate", "n_estimators",
                                                         "min_child_samples", "subsample", "colsample_bytree",
                                                         "reg_alpha", "reg_lambda"]},
                                  class_weight="balanced", random_state=42, n_jobs=8, verbose=-1)
    if model == "LinearSVC":
        return CalibratedClassifierCV(LinearSVC(C=p["C"], class_weight="balanced", max_iter=5000))
    if model == "RandomForest":
        return RandomForestClassifier(**{k: p[k] for k in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]},
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    if model == "HistGradBoost":
        return HistGradientBoostingClassifier(**{k: p[k] for k in ["max_iter", "learning_rate", "max_depth",
                                                                     "min_samples_leaf", "l2_regularization"]},
                                              class_weight="balanced", random_state=42)
    if model == "MLP":
        return MLPClassifier(hidden_layer_sizes=ARCH[p["arch_idx"]], activation="relu", alpha=p["alpha"],
                             learning_rate_init=p["learning_rate_init"], batch_size=p["batch_size"],
                             max_iter=300, early_stopping=True, random_state=42)


out_csv = OUT / f"gw_model_comparison_{sample}.csv"
done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["model", "condition"])
rows = done.to_dict("records")
print(f"sample={sample}: train {len(tr):,} test {len(te):,} test prevalence {y_te.mean():.3f}", flush=True)
for model in ["LinearSVC", "RandomForest", "LightGBM", "XGBoost", "HistGradBoost", "MLP"]:
    if only and model not in only:
        continue
    for cond, (nb_name, Xtr, Xte) in CONDS.items():
        if ((done["model"] == model) & (done["condition"] == cond)).any():
            continue
        t0 = time.time()
        clf = make(model, BEST[model][nb_name]).fit(Xtr, y_tr)
        pr = clf.predict_proba(Xte)[:, 1]
        r = {"model": model, "condition": cond, "test_aucpr": average_precision_score(y_te, pr),
             "test_auc": roc_auc_score(y_te, pr)}
        for ag in sorted(te["agency"].unique()):
            m = (te["agency"] == ag).values
            r[f"aucpr_{ag}"] = average_precision_score(y_te[m], pr[m]) if 0 < y_te[m].mean() < 1 else np.nan
        rows.append(r)
        pd.DataFrame(rows).to_csv(out_csv, index=False)  # checkpoint after every fit
        print(f"{model:<14} {cond:<18} AUC-PR {r['test_aucpr']:.4f}  ROC {r['test_auc']:.4f}  ({time.time()-t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
print(res.pivot_table(index="model", columns="condition", values="test_aucpr").round(3).to_string())
