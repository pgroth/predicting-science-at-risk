"""
Revision analyses that only need logistic regression (run locally, a few minutes):

  1. GW refitting table, SHAP group shares and per-agency error analysis on the corrected full sample
     (plus the original complete-case sample as a reproduction check)
  2. Agency / institution / publisher-only baselines (GW and DRP)
  3. Grouped-split sensitivity: random vs near-duplicate-grouped 5-fold CV (GW and both DRP pools)

  python general/revision/lr_analyses.py
Writes CSVs to general/revision/results/.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
import os

from common import (DRP_CAT, DRP_NUM, FINANCIAL, INST, KEYWORD, OUT, TEXT_PROPS, ColumnT, cat_encoder,
                    drp_embeddings, drp_meta_pre, gw_embeddings, gw_groups, load_drp, load_gw, num_preprocessor)

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
LR = lambda: LogisticRegression(solver="lbfgs", max_iter=5000, class_weight="balanced")
TFIDF = lambda: TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")


def gw_pipe(num, cat, text=True):
    t = [("tfidf", TFIDF(), "all_text")] if text else []
    t += num_preprocessor(num) if num else []
    t += [cat_encoder(cat)] if cat else []
    return Pipeline([("pre", ColumnT(t)), ("lr", LR())])


def gw_conditions(temporal):
    allnum = FINANCIAL + KEYWORD + temporal + TEXT_PROPS
    c = [("Text only", [], [], True), ("+ financial", FINANCIAL, [], True), ("+ keyword risk", KEYWORD, [], True)]
    if temporal:
        c.append(("+ temporal", temporal, [], True))
    c += [("+ institutional", [], INST, True), ("+ text properties", TEXT_PROPS, [], True),
          ("+ all metadata", allnum, INST, True), ("Metadata only", allnum, INST, False)]
    return c


def group_of(name):
    b = name.split("__", 1)[-1]
    if name.startswith("tfidf__") or name.startswith("emb"):
        return "Text"
    for g, cols in [("Keyword risk", KEYWORD), ("Financial", FINANCIAL), ("Temporal", ["start_year"]),
                    ("Text properties", TEXT_PROPS), ("Institutional", INST)]:
        if any(b == c or b.startswith(c + "_") for c in cols):
            return g
    return "Other"


def linear_shap_shares(coef, Xtr, Xte, names):
    """Exact SHAP for a linear model with independent features: phi = w * (x - E[x])."""
    phi = np.abs(coef * (Xte - Xtr.mean(axis=0))).mean(axis=0)
    s = pd.Series(phi, index=[group_of(n) for n in names]).groupby(level=0).sum()
    return 100 * s / s.sum()


def fmt(cv, key):
    v = cv[f"test_{key}"]
    return f"{v.mean():.4f} ± {v.std():.4f}"


# ============================================================================ 1. GW refit / SHAP / per-agency
def gw_section(sample):
    tr, te, temporal = load_gw(sample)
    ytr, yte = tr["target_adverse"].values, te["target_adverse"].values
    emb_tr, emb_te = gw_embeddings(tr), gw_embeddings(te)
    rows, preds = [], {}
    for name, num, cat, text in gw_conditions(temporal):
        p = gw_pipe(num, cat, text)
        cv = cross_validate(p, tr, ytr, cv=SKF, scoring=["average_precision", "roc_auc"])
        pr = clone(p).fit(tr, ytr).predict_proba(te)[:, 1]
        r = {"sample": sample, "repr": "TF-IDF", "condition": name, "cv_aucpr": fmt(cv, "average_precision"),
             "test_aucpr": ap(yte, pr), "cv_auc": fmt(cv, "roc_auc"), "test_auc": auc(yte, pr)}
        # embedding variant: embeddings (+ metadata block) -> LR, as in 04_modeling cell 72
        if name == "Metadata only":
            re_ = dict(r, repr="Emb")
        else:
            if num or cat:
                mp = ColumnT((num_preprocessor(num) if num else []) + ([cat_encoder(cat)] if cat else []))
                Xtr = np.hstack([emb_tr, mp.fit_transform(tr)]); Xte = np.hstack([emb_te, mp.transform(te)])
            else:
                Xtr, Xte = emb_tr, emb_te
            emb_lr = make_pipeline(StandardScaler(), LR())  # as in 04_modeling cell 73
            cv = cross_validate(emb_lr, Xtr, ytr, cv=SKF, scoring=["average_precision", "roc_auc"])
            pe = clone(emb_lr).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            re_ = {"sample": sample, "repr": "Emb", "condition": name, "cv_aucpr": fmt(cv, "average_precision"),
                   "test_aucpr": ap(yte, pe), "cv_auc": fmt(cv, "roc_auc"), "test_auc": auc(yte, pe)}
            if name == "Text only":
                preds["emb"] = pe
        rows += [r, re_]
        if name == "Text only":
            preds["text_only"] = pr
        if name == "+ all metadata":
            preds["full"] = pr
        print(f"[{sample}] {name:<18} TF-IDF {r['test_aucpr']:.4f}  Emb {re_['test_aucpr']:.4f}", flush=True)
    allnum = FINANCIAL + KEYWORD + temporal + TEXT_PROPS
    preds["no_state"] = gw_pipe(allnum, [], True).fit(tr, ytr).predict_proba(te)[:, 1]

    # SHAP group shares (TF-IDF + all metadata LR; embeddings + all metadata LR)
    p = gw_pipe(allnum, INST, True).fit(tr, ytr)
    pre = p.named_steps["pre"]
    sh_tf = linear_shap_shares(p.named_steps["lr"].coef_[0], pre.transform(tr), pre.transform(te), pre.get_feature_names_out())
    mp = ColumnT(num_preprocessor(allnum) + [cat_encoder(INST)])
    Mtr, Mte = mp.fit_transform(tr), mp.transform(te)
    Xtr, Xte = np.hstack([emb_tr, Mtr]), np.hstack([emb_te, Mte])
    lr = LR().fit(Xtr, ytr)
    names = [f"emb{i}" for i in range(emb_tr.shape[1])] + list(mp.get_feature_names_out())
    sh_emb = linear_shap_shares(lr.coef_[0], Xtr, Xte, names)
    shap = pd.DataFrame({"TF-IDF + meta LR": sh_tf, "Embeddings + meta LR": sh_emb}).round(1)
    shap["sample"] = sample

    # per-agency error analysis (mirrors 05_evaluation; threshold 0.5)
    ag_rows = []
    for ag, m in te.groupby("agency").groups.items():
        mask = te.index.isin(m)
        for v, pr in preds.items():
            yp = (pr[mask] >= 0.5).astype(int); yt = yte[mask]
            ag_rows.append({"sample": sample, "agency": ag, "variant": v, "n": int(mask.sum()), "pos": int(yt.sum()),
                            "aucpr": ap(yt, pr[mask]) if 0 < yt.mean() < 1 else np.nan,
                            "TP": int(((yp == 1) & (yt == 1)).sum()), "FN": int(((yp == 0) & (yt == 1)).sum()),
                            "FP": int(((yp == 1) & (yt == 0)).sum()), "TN": int(((yp == 0) & (yt == 0)).sum())})
    return pd.DataFrame(rows), shap, pd.DataFrame(ag_rows), (tr, te)


refit, shap, per_ag = [], [], []
for sample in ["paper", "full"]:
    r, s, a, data = gw_section(sample)
    refit.append(r); shap.append(s); per_ag.append(a)
    if sample == "full":
        gw_tr, gw_te = data
pd.concat(refit).to_csv(OUT / "gw_refit.csv", index=False)
pd.concat(shap).to_csv(OUT / "gw_shap_groups.csv")
pd.concat(per_ag).to_csv(OUT / "gw_per_agency.csv", index=False)
if os.environ.get("ONLY_GW"):
    raise SystemExit


# ============================================================================ 2. identity-only baselines
def prior(tr, te, key, y):
    rates = tr.groupby(key)[y].mean()
    return te[key].map(rates).fillna(tr[y].mean()).values


base = []
yte = gw_te["target_adverse"].values
for key, label in [("agency", "Agency only"), ("org_state", "State only"), ("org_name", "Institution only")]:
    s = prior(gw_tr, gw_te, key, "target_adverse")
    base.append({"dataset": "GW", "baseline": label, "test_aucpr": ap(yte, s), "test_auc": auc(yte, s)})
base.append({"dataset": "GW", "baseline": "Prevalence (chance)", "test_aucpr": yte.mean(), "test_auc": 0.5})
drp = {}
for pool in ["broad", "sa"]:
    df, tv, ts = load_drp(pool)
    drp[pool] = (df, tv, ts)
    tr, te = df.iloc[tv], df.iloc[ts]
    for key, label in [("publisher", "Publisher (agency) only"), ("org_name", "Parent organisation only")]:
        s = prior(tr, te, key, "label")
        base.append({"dataset": f"DRP {pool}", "baseline": label, "test_aucpr": ap(te.label, s), "test_auc": auc(te.label, s)})
    base.append({"dataset": f"DRP {pool}", "baseline": "Prevalence (chance)", "test_aucpr": te.label.mean(), "test_auc": 0.5})
pd.DataFrame(base).to_csv(OUT / "identity_baselines.csv", index=False)
print(pd.DataFrame(base).round(3).to_string(), flush=True)


# ============================================================================ 3. random vs grouped CV
def cv_both(est, X, y, groups, label, dataset):
    out = {"dataset": dataset, "model": label}
    for name, cv in [("random", StratifiedKFold(5, shuffle=True, random_state=42)),
                     ("grouped", StratifiedGroupKFold(5, shuffle=True, random_state=42))]:
        r = cross_validate(est, X, y, groups=groups if name == "grouped" else None, cv=cv,
                           scoring=["average_precision", "roc_auc"])
        out[f"{name}_aucpr"] = f"{r['test_average_precision'].mean():.4f} ± {r['test_average_precision'].std():.4f}"
        out[f"{name}_auc"] = f"{r['test_roc_auc'].mean():.4f} ± {r['test_roc_auc'].std():.4f}"
        out[f"{name}_aucpr_mean"] = r["test_average_precision"].mean()
    out["drop"] = out["random_aucpr_mean"] - out["grouped_aucpr_mean"]
    print(f"{dataset:<10} {label:<22} random {out['random_aucpr']}  grouped {out['grouped_aucpr']}", flush=True)
    return out


grp = []
gw = pd.concat([gw_tr, gw_te])
y = gw["target_adverse"].values
g = gw_groups(gw)
_, sizes = np.unique(g, return_counts=True)
print(f"GW: {len(sizes):,} groups; {100 * (sizes[sizes > 1].sum()) / len(g):.1f}% of grants in multi-grant groups")
allnum = FINANCIAL + KEYWORD + TEXT_PROPS
grp.append(cv_both(gw_pipe([], [], True), gw, y, g, "TF-IDF LR (text)", "GW"))
grp.append(cv_both(gw_pipe(allnum, INST, True), gw, y, g, "TF-IDF LR (text+meta)", "GW"))
grp.append(cv_both(LR(), gw_embeddings(gw), y, g, "Emb LR (text)", "GW"))
for pool, (df, _, _) in drp.items():
    y = df["label"].values
    g = df["series"].values
    _, sizes = np.unique(g, return_counts=True)
    print(f"DRP {pool}: {len(sizes):,} series; {100 * sizes[sizes > 1].sum() / len(g):.1f}% of records in multi-record series")
    text = Pipeline([("pre", ColumnT([("tfidf", TFIDF(), "all_text")])), ("lr", LR())])
    tm = Pipeline([("pre", ColumnT([("tfidf", TFIDF(), "all_text")] + drp_meta_pre())), ("lr", LR())])
    grp.append(cv_both(text, df, y, g, "TF-IDF LR (text)", f"DRP {pool}"))
    grp.append(cv_both(tm, df, y, g, "TF-IDF LR (text+meta)", f"DRP {pool}"))
    grp.append(cv_both(LR(), drp_embeddings(df), y, g, "Emb LR (text)", f"DRP {pool}"))
pd.DataFrame(grp).to_csv(OUT / "grouped_split.csv", index=False)
print("done")
