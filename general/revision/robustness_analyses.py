"""
Robustness analyses requested in revision (all on the corrected GW sample):

  ci        bootstrap 95% CIs (and paired differences) for key test-set results, GW and DRP
  loo       leave-one-agency-out (GW) and leave-publisher-out (DRP)
  duke      GW results with Duke University grants removed
  mask      text with institution/place names (and admin mechanism words) removed
  temporal  GW train on terminations before May 2025, test on May 2025 onward

  python general/revision/robustness_analyses.py [ci loo duke mask temporal]
Writes CSVs to general/revision/results/.
"""
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from common import (FINANCIAL, INST, KEYWORD, OUT, TEXT_PROPS, ColumnT, cat_encoder, drp_meta_pre, load_drp, load_gw,
                    num_preprocessor)

RUN = sys.argv[1:] if __name__ == "__main__" else []
RUN = RUN or (["ci", "loo", "duke", "mask", "temporal"] if __name__ == "__main__" else [])
RNG = np.random.default_rng(42)
LR = lambda: LogisticRegression(solver="lbfgs", max_iter=5000, class_weight="balanced")
TFIDF = lambda: TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
ALLNUM = FINANCIAL + KEYWORD + TEXT_PROPS


def gw_pipe(num=(), cat=(), text_col="all_text"):
    t = [("tfidf", TFIDF(), text_col)] if text_col else []
    t += num_preprocessor(list(num)) if num else []
    t += [cat_encoder(list(cat))] if cat else []
    return Pipeline([("pre", ColumnT(t)), ("lr", LR())])


def drp_pipe(meta=False, text_col="all_text"):
    t = [("tfidf", TFIDF(), text_col)] + (drp_meta_pre() if meta else [])
    return Pipeline([("pre", ColumnT(t)), ("lr", LR())])


def prior(tr, te, key, y):
    return te[key].map(tr.groupby(key)[y].mean()).fillna(tr[y].mean()).values


def safe_ap(y, s):
    return ap(y, s) if 0 < np.mean(y) < 1 else np.nan


gw_tr, gw_te, _ = load_gw("full")
GW = pd.concat([gw_tr, gw_te])
Y = "target_adverse"

# ============================================================================ 1. bootstrap CIs
if "ci" in RUN:
    def boot(y, scores, n=2000):
        """scores: dict name -> test scores. Returns per-model CI and paired differences vs the first model."""
        idx = [RNG.integers(0, len(y), len(y)) for _ in range(n)]
        idx = [i for i in idx if 0 < y[i].mean() < 1]
        names = list(scores)
        bs = {k: np.array([ap(y[i], scores[k][i]) for i in idx]) for k in names}
        rows = []
        for k in names:
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            r = {"model": k, "aucpr": ap(y, scores[k]), "ci_low": lo, "ci_high": hi}
            if k != names[0]:
                dlo, dhi = np.percentile(bs[k] - bs[names[0]], [2.5, 97.5])
                r.update({"diff_vs_" + names[0]: ap(y, scores[k]) - ap(y, scores[names[0]]), "diff_ci_low": dlo, "diff_ci_high": dhi})
            rows.append(r)
        return pd.DataFrame(rows)

    out = []
    y = gw_te[Y].values
    fit = lambda p: p.fit(gw_tr, gw_tr[Y]).predict_proba(gw_te)[:, 1]
    sc = {"TF-IDF LR text only": fit(gw_pipe()),
          "+ financial": fit(gw_pipe(FINANCIAL)),
          "+ keyword risk": fit(gw_pipe(KEYWORD)),
          "+ institutional": fit(gw_pipe((), INST)),
          "+ all metadata": fit(gw_pipe(ALLNUM, INST)),
          "Agency only": prior(gw_tr, gw_te, "agency", Y),
          "Institution only": prior(gw_tr, gw_te, "org_name", Y)}
    # best Table 3 model (LightGBM, text TF-IDF + all meta incl. agency) with the Optuna params
    import json
    from gw_model_comparison_lib import lgb_text_meta_scores
    sc["LightGBM text+meta (Table 3 best)"] = lgb_text_meta_scores(gw_tr, gw_te, json.load(open(OUT.parent / "gw_optuna_best_params.json")))
    out.append(boot(y, sc).assign(dataset="GW"))
    for pool in ["broad", "sa"]:
        df, tv, ts = load_drp(pool)
        tr, te = df.iloc[tv], df.iloc[ts]
        f = lambda p: p.fit(tr, tr.label).predict_proba(te)[:, 1]
        sc = {"TF-IDF LR text only": f(drp_pipe()), "TF-IDF LR text + all metadata": f(drp_pipe(True)),
              "Publisher only": prior(tr, te, "publisher", "label")}
        out.append(boot(te.label.values, sc).assign(dataset=f"DRP {pool}"))
    res = pd.concat(out)
    res.to_csv(OUT / "bootstrap_ci.csv", index=False)
    print(res.round(3).to_string(), flush=True)

# ============================================================================ 2. leave-one-agency-out
if "loo" in RUN:
    rows = []
    for ag in sorted(GW.agency.unique()):
        tr, te = GW[GW.agency != ag], GW[GW.agency == ag]
        for name, p in [("TF-IDF LR text only", gw_pipe()), ("TF-IDF LR text + metadata", gw_pipe(ALLNUM, INST))]:
            s = p.fit(tr, tr[Y]).predict_proba(te)[:, 1]
            rows.append({"dataset": "GW", "held_out": ag, "model": name, "n": len(te), "positives": int(te[Y].sum()),
                         "prevalence": te[Y].mean(), "aucpr": safe_ap(te[Y], s),
                         "auc": auc(te[Y], s) if 0 < te[Y].mean() < 1 else np.nan,
                         "within_agency_random_split_aucpr": np.nan})
        # reference: same agency, random split (from the main model's test predictions)
        m = gw_te.agency == ag
        if 0 < gw_te[m][Y].mean() < 1:
            s = gw_pipe().fit(gw_tr, gw_tr[Y]).predict_proba(gw_te[m])[:, 1]
            rows[-2]["within_agency_random_split_aucpr"] = ap(gw_te[m][Y], s)
        print(pd.DataFrame(rows[-2:]).round(3).to_string(header=False), flush=True)
    # DRP: 5-fold CV with folds grouped by publisher (every test publisher unseen in training)
    for pool in ["broad", "sa"]:
        df, _, _ = load_drp(pool)
        for name, p in [("TF-IDF LR text only", drp_pipe()), ("TF-IDF LR text + metadata", drp_pipe(True))]:
            s_grp = cross_val_predict(p, df, df.label, groups=df.publisher, cv=GroupKFold(5), method="predict_proba")[:, 1]
            s_rnd = cross_val_predict(p, df, df.label, cv=5, method="predict_proba")[:, 1]
            # within-publisher ranking: mean AP over publishers with both classes
            pubs = [g for g, d in df.groupby("publisher") if 0 < d.label.mean() < 1 and len(d) >= 20]
            within = lambda s: np.mean([ap(df.label[df.publisher == g], s[(df.publisher == g).values]) for g in pubs]) if pubs else np.nan
            rows.append({"dataset": f"DRP {pool}", "held_out": "publisher-grouped 5-fold", "model": name, "n": len(df),
                         "positives": int(df.label.sum()), "prevalence": df.label.mean(),
                         "aucpr": ap(df.label, s_grp), "auc": auc(df.label, s_grp),
                         "within_agency_random_split_aucpr": ap(df.label, s_rnd),
                         "within_publisher_aucpr_unseen": within(s_grp),
                         "within_publisher_aucpr_random": within(s_rnd),
                         "within_publisher_chance": np.mean([df.label[df.publisher == g].mean() for g in pubs]) if pubs else np.nan,
                         "n_publishers_mixed": len(pubs)})
            print(pd.DataFrame(rows[-1:]).round(3).to_string(header=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "leave_agency_out.csv", index=False)

# ============================================================================ 3. without Duke
if "duke" in RUN:
    duke = lambda d: d.org_name.fillna("").str.contains("DUKE UNIVERSITY")
    rows = []
    for label, tr, te in [("all grants", gw_tr, gw_te), ("Duke removed", gw_tr[~duke(gw_tr)], gw_te[~duke(gw_te)])]:
        for name, p in [("Text only", gw_pipe()), ("+ institutional", gw_pipe((), INST)),
                        ("+ all metadata", gw_pipe(ALLNUM, INST))]:
            s = p.fit(tr, tr[Y]).predict_proba(te)[:, 1]
            nih = (te.agency == "NIH").values
            rows.append({"sample": label, "model": name, "n_test": len(te), "aucpr": ap(te[Y], s), "auc": auc(te[Y], s),
                         "nih_aucpr": ap(te[Y][nih], s[nih]), "nih_prevalence": te[Y][nih].mean()})
        for key in ["org_state", "org_name"]:
            s = prior(tr, te, key, Y)
            rows.append({"sample": label, "model": f"{key} prior only", "n_test": len(te), "aucpr": ap(te[Y], s),
                         "auc": auc(te[Y], s)})
        # top adverse terms
        p = gw_pipe().fit(tr, tr[Y])
        names = p.named_steps["pre"].get_feature_names_out()
        top = names[np.argsort(-p.named_steps["lr"].coef_[0])[:15]]
        rows.append({"sample": label, "model": "top adverse terms", "terms": ", ".join(t.split("__")[1] for t in top)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "without_duke.csv", index=False)
    print(res.round(3).to_string(), flush=True)

# ============================================================================ 4. masked text
if "mask" in RUN:
    STATES = ["alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware", "florida",
              "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
              "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska",
              "nevada", "hampshire", "jersey", "mexico", "york", "carolina", "dakota", "ohio", "oklahoma", "oregon",
              "pennsylvania", "rhode", "tennessee", "texas", "utah", "vermont", "virginia", "washington", "wisconsin",
              "wyoming", "puerto", "rico", "guam"]
    GENERIC = {"university", "college", "institute", "institutes", "school", "center", "centre", "research", "health",
               "medical", "medicine", "science", "sciences", "foundation", "hospital", "national", "american",
               "society", "association", "community", "services", "council", "department", "state", "public",
               "children", "technology", "care", "group", "inc", "llc", "corporation", "corp", "regents", "trustees",
               "board", "program", "education", "studies", "system", "systems", "network", "clinic", "mental",
               "behavioral", "family", "development", "international", "global", "environmental", "water", "energy",
               "general", "memorial", "academy", "agency", "office", "county", "city", "tribe", "nation"}
    ADMIN = {"supplement", "supplements", "supplemental", "administrative", "agreement", "agreements", "cooperative",
             "parent", "award", "awards", "grant", "grants", "grantee", "funding", "fund", "funded", "noso", "nofo",
             "r01", "r21", "u01", "u54", "p30", "p50", "k01", "k99", "f31", "t32", "diversity supplement"}
    tok = re.compile(r"(?u)\b\w\w+\b")

    def name_tokens(series):
        s = set()
        for v in series.dropna().unique():
            s.update(t for t in tok.findall(str(v).lower()) if t not in ENGLISH_STOP_WORDS and t not in GENERIC and not t.isdigit())
        return s

    def masker(drop):
        return lambda text: " ".join(t for t in tok.findall(text.lower()) if t not in drop)

    gw_names = name_tokens(pd.concat([GW.org_name, GW.org_city])) | set(STATES)
    variants = {"original text": set(), "institution & place names removed": gw_names,
                "names + grant-mechanism words removed": gw_names | ADMIN}
    rows = []
    for v, drop in variants.items():
        m = masker(drop)
        tr, te = gw_tr.assign(masked=gw_tr.all_text.map(m)), gw_te.assign(masked=gw_te.all_text.map(m))
        for name, p in [("TF-IDF LR text only", gw_pipe(text_col="masked")),
                        ("TF-IDF LR text + metadata", gw_pipe(ALLNUM, INST, text_col="masked"))]:
            p.fit(tr, tr[Y]); s = p.predict_proba(te)[:, 1]
            r = {"dataset": "GW", "variant": v, "model": name, "n_masked_tokens": len(drop), "aucpr": ap(te[Y], s), "auc": auc(te[Y], s)}
            for ag in ["EPA", "NIH", "NSF"]:
                k = (te.agency == ag).values
                r[f"aucpr_{ag}"] = ap(te[Y][k], s[k])
            if name.endswith("text only"):
                names = p.named_steps["pre"].get_feature_names_out()
                r["top_adverse_terms"] = ", ".join(t.split("__")[1] for t in names[np.argsort(-p.named_steps["lr"].coef_[0])[:12]])
            rows.append(r)
            print(f"GW  {v:<40} {name:<26} {r['aucpr']:.3f}", flush=True)
    for pool in ["broad", "sa"]:
        df, tv, ts = load_drp(pool)
        drp_names = name_tokens(pd.concat([df.publisher, df.org_name])) | set(STATES)
        for v, drop in {"original text": set(), "publisher & place names removed": drp_names}.items():
            d = df.assign(masked=df.all_text.map(masker(drop)))
            tr, te = d.iloc[tv], d.iloc[ts]
            s = drp_pipe(text_col="masked").fit(tr, tr.label).predict_proba(te)[:, 1]
            rows.append({"dataset": f"DRP {pool}", "variant": v, "model": "TF-IDF LR text only", "n_masked_tokens": len(drop),
                         "aucpr": ap(te.label, s), "auc": auc(te.label, s)})
            print(f"DRP {pool:<5} {v:<36} {rows[-1]['aucpr']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "masked_text.csv", index=False)

# ============================================================================ 7. temporal split
if "temporal" in RUN:
    d = GW[GW.agency != "SAMHSA"].copy()  # SAMHSA: 6 positives, negatives all dated Jan 2026
    d["td"] = pd.to_datetime(d.termination_date, errors="coerce", format="ISO8601", utc=True).dt.tz_localize(None)
    d = d[d.td.notna()]
    cut = pd.Timestamp("2025-05-01")
    tr, te = d[d.td < cut].copy(), d[d.td >= cut].copy()
    # same imputation rule as the main pipeline (training medians)
    for c in ["award_amount", "award_outlaid", "award_remaining"]:
        med = tr[c].median(); tr[c] = tr[c].fillna(med); te[c] = te[c].fillna(med)
    rows = []
    for split, a, b in [("temporal (train < May 2025, test >= May 2025)", tr, te)]:
        for name, p in [("Agency only", None), ("Institution only", None), ("TF-IDF LR text only", gw_pipe()),
                        ("TF-IDF LR text + metadata", gw_pipe(ALLNUM, INST))]:
            if p is None:
                s = prior(a, b, "agency" if name.startswith("Agency") else "org_name", Y)
            else:
                s = p.fit(a, a[Y]).predict_proba(b)[:, 1]
            r = {"split": split, "model": name, "n_train": len(a), "n_test": len(b), "test_prevalence": b[Y].mean(),
                 "aucpr": ap(b[Y], s), "auc": auc(b[Y], s)}
            for ag in ["EPA", "NIH", "NSF"]:
                k = (b.agency == ag).values
                r[f"n_{ag}"] = int(k.sum()); r[f"prev_{ag}"] = b[Y][k].mean(); r[f"aucpr_{ag}"] = safe_ap(b[Y][k], s[k])
            rows.append(r)
            print(f"{name:<28} {r['aucpr']:.3f}  NIH {r['aucpr_NIH']:.3f} NSF {r['aucpr_NSF']:.3f} EPA {r['aucpr_EPA']:.3f}", flush=True)
    # reference: random split restricted to the same dated records (same size test set)
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(d, test_size=len(te) / len(d), random_state=42, stratify=d[Y])
    for c in ["award_amount", "award_outlaid", "award_remaining"]:
        med = a[c].median(); a[c] = a[c].fillna(med); b[c] = b[c].fillna(med)
    for name, p in [("TF-IDF LR text only", gw_pipe()), ("TF-IDF LR text + metadata", gw_pipe(ALLNUM, INST))]:
        s = p.fit(a, a[Y]).predict_proba(b)[:, 1]
        rows.append({"split": "random (same records, same test size)", "model": name, "n_train": len(a), "n_test": len(b),
                     "test_prevalence": b[Y].mean(), "aucpr": ap(b[Y], s), "auc": auc(b[Y], s)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "temporal_split.csv", index=False)
    print(res[["split", "model", "n_train", "n_test", "test_prevalence", "aucpr", "auc"]].round(3).to_string(), flush=True)
    print(pd.crosstab([d.td < cut, d.agency], d[Y]).to_string())
