"""
Data-vulnerability (DRP) counterparts of the GW robustness checks.

  cdc       CDC (51% of positives) removed from both classes
  lopo      leave-one-publisher-out for every publisher with >= 30 records of each class (same-agency pool)
  temporal  approximate temporal split: positives dated by the DRP tracker's last_modified field
            (train: rescued before June 2025; test: June-December 2025; Jan 2026 bulk edit excluded),
            negatives split at random in the same proportion

  python general/revision/drp_robustness.py [cdc lopo temporal]
"""
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import train_test_split

from common import DRP_DIR, OUT, load_drp
from robustness_analyses import drp_pipe, prior

RUN = sys.argv[1:] or ["cdc", "lopo", "temporal"]
CDC = "Centers for Disease Control and Prevention"
rows = []


def evaluate(label, pool, tr, te, extra=None):
    out = []
    for name, s in [("Publisher only", prior(tr, te, "publisher", "label")),
                    ("TF-IDF LR text only", drp_pipe().fit(tr, tr.label).predict_proba(te)[:, 1]),
                    ("TF-IDF LR text + metadata", drp_pipe(True).fit(tr, tr.label).predict_proba(te)[:, 1])]:
        ok = 0 < te.label.mean() < 1
        r = {"analysis": label, "pool": pool, "model": name, "n_train": len(tr), "n_test": len(te),
             "test_positives": int(te.label.sum()), "test_prevalence": te.label.mean(),
             "aucpr": ap(te.label, s) if ok else np.nan, "auc": auc(te.label, s) if ok else np.nan}
        r.update(extra or {})
        out.append(r)
        print(f"{label:<45} {pool:<5} {name:<26} AUC-PR {r['aucpr']:.3f} (prev {r['test_prevalence']:.3f})", flush=True)
    return out


if "cdc" in RUN:
    for pool in ["broad", "sa"]:
        df, tv, ts = load_drp(pool)
        tr, te = df.iloc[tv], df.iloc[ts]
        rows += evaluate("all publishers (reference)", pool, tr, te)
        rows += evaluate("CDC removed", pool, tr[tr.publisher != CDC], te[te.publisher != CDC])
        if pool == "sa":
            rows += evaluate("train without CDC, test on CDC", pool, df[df.publisher != CDC], df[df.publisher == CDC])

if "lopo" in RUN:
    df, tv, ts = load_drp("sa")
    counts = df.groupby("publisher").label.agg(["sum", "count"])
    big = counts[(counts["sum"] >= 30) & (counts["count"] - counts["sum"] >= 30)].index
    for pub in big:
        unseen = evaluate(f"held out: {pub}", "sa", df[df.publisher != pub], df[df.publisher == pub], {"setting": "unseen"})
        # seen reference: same publisher's records in the random test set, model trained on the random training set
        tr, te = df.iloc[tv], df.iloc[ts]
        te_p = te[te.publisher == pub]
        s = drp_pipe().fit(tr, tr.label).predict_proba(te_p)[:, 1]
        unseen[1]["seen_aucpr_text"] = ap(te_p.label, s) if 0 < te_p.label.mean() < 1 else np.nan
        unseen[1]["seen_n_test"] = len(te_p)
        rows += unseen

if "temporal" in RUN:
    t = pd.read_csv(DRP_DIR / "datarescuetracker.csv")
    norm = lambda x: re.sub(r"\W+", " ", str(x).lower()).strip()
    t["key"], t["date"] = t.title.map(norm), pd.to_datetime(t.last_modified, errors="coerce", utc=True).dt.tz_localize(None)
    first = t.groupby("key").date.min()
    for pool in ["broad", "sa"]:
        df, _, _ = load_drp(pool)
        df["date"] = df.title.map(norm).map(first)
        pos = df[(df.label == 1) & (df.date < "2026-01-01")]
        early, late = pos[pos.date < "2025-06-01"], pos[pos.date >= "2025-06-01"]
        neg = df[df.label == 0]
        neg_tr, neg_te = train_test_split(neg, test_size=len(late) / len(pos), random_state=42)
        tr, te = pd.concat([early, neg_tr]), pd.concat([late, neg_te])
        rows += evaluate("temporal (rescued < Jun 2025 -> Jun-Dec 2025)", pool, tr, te,
                         {"cdc_share_train_pos": (early.publisher == CDC).mean(), "cdc_share_test_pos": (late.publisher == CDC).mean()})
        d = pd.concat([pos, neg])
        a, b = train_test_split(d, test_size=len(te) / len(d), random_state=42, stratify=d.label)
        rows += evaluate("random split of the same records", pool, a, b)

res = pd.DataFrame(rows)
res.to_csv(OUT / f"drp_robustness_{'_'.join(RUN)}.csv", index=False)
