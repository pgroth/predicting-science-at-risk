"""Side-by-side key metrics of the two DRP data snapshots: 2026-02 (paper data) vs 2026-12 (Dec 2026 re-crawl).

Inputs : results/data_rescue_project_2026-02/*.csv (paper snapshot) and results/data_rescue_project/*.csv
         (snapshot 2026-12), written by the executed DRP notebooks 06_01, 06_02, 07, 08 and 09;
         the modelling pools of both snapshots (via ``psar.drp.load_drp``, for the pool composition rows);
         data_rescue_project/00_data/snapshots/2026-12/MANIFEST.json (crawl and funnel numbers).
         Nothing is refit. The 2026-02 PU numbers are constants: the full 2026-02 PU run cannot be repeated offline
         (its pool file is not committed), so they are the original saved run's values (docs/RESULTS.md, appendix B).
Output : results/data_rescue_project/snapshot_comparison.csv with columns
         section, metric, pool, 2026-02, 2026-12, change (2026-12 minus 2026-02), source, note.

Usage (from the repository root; also run by ``make tables`` and ``make snapshot-comparison``)::

    .venv/bin/python scripts/make_snapshot_comparison.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from psar import paths
from psar.drp import agency_key, is_cdc, load_drp
from psar.evaluation import best_family
from psar.io import save_table

OLD, NEW = paths.PAPER_SNAPSHOT, "2026-12"
DIRS = {OLD: paths.drp_results_dir(OLD, create=False), NEW: paths.drp_results_dir(NEW, create=False)}
MANIFEST = paths.snapshot_dir(NEW) / "MANIFEST.json"

# 2026-02 PU learning: the original saved run (cuML GPU, 115 bags, 268,100-record pool); not recomputable offline.
PU_2026_02 = {
    "positives": 1313, "unlabeled pool": 268100, "bags": 115, "holdout n": 263,
    "holdout mean score": 0.931, "holdout median score": 0.991, "holdout share > 0.60": 0.935,
    "High tier (> 0.60)": 8594, "Medium tier (0.35-0.60)": 7702, "Low tier (< 0.35)": 251804,
    "High tier share of pool": 8594 / 268100, "PU score >= 0.70": 6419, "PU score >= 0.80": 4410,
}
PU_NOTES = {
    "holdout share > 0.60": "2026-12: holdout split by dataset series (no holdout positive shares a series with a "
                            "training positive); 2026-02: random split, as published",
}
PU_EXTRA = {  # 2026-12 only (no 2026-02 counterpart in the original run)
    "holdout share > 0.60, random split (comparison)": "holdout_random_share_gt_0.60",
    "holdout mean score, random split (comparison)": "holdout_random_mean",
}
PU_NEW_KEYS = {
    "positives": "n_positives", "unlabeled pool": "pool_n", "bags": "n_bags", "holdout n": "holdout_n",
    "holdout mean score": "holdout_mean", "holdout median score": "holdout_median",
    "holdout share > 0.60": "holdout_share_gt_0.60", "High tier (> 0.60)": "tier_High",
    "Medium tier (0.35-0.60)": "tier_Medium", "Low tier (< 0.35)": "tier_Low",
    "High tier share of pool": "high_tier_share", "PU score >= 0.70": "n_pu_ge_0.70",
    "PU score >= 0.80": "n_pu_ge_0.80",
}

SA_DEFINITION = ("2026-12 same-agency pool: same-agency design without CDC records (psar.catalog.SA_EXCLUDE_CDC, "
                 "pool schema 4); 2026-02: CDC included, as published")

rows: list[dict] = []


def add(section, metric, pool, old, new, source, note=""):
    old = np.nan if old is None else float(old)
    new = np.nan if new is None else float(new)
    rows.append({"section": section, "metric": metric, "pool": pool, OLD: old, NEW: new,
                 "change": new - old if np.isfinite(old) and np.isfinite(new) else np.nan,
                 "source": source, "note": note})


def read(snap, name):
    path = DIRS[snap] / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def pick(snap, name, col, /, **where):
    """Value of ``col`` in the single row of results CSV ``name`` that matches ``where`` (NaN if absent)."""
    df = read(snap, name)
    if df is None or col not in df.columns:
        return np.nan
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        return np.nan
    return df.loc[m, col].iloc[0]


def both(section, metric, pool_, name, col, note="", **where):
    add(section, metric, pool_, pick(OLD, name, col, **where), pick(NEW, name, col, **where),
        f"{name}.csv", note)


def optuna_trials(pool):
    """Optuna trials per study of the stored 2026-12 parameters (``<pool>_optuna_summary.csv``)."""
    df = read(NEW, f"{pool}_optuna_summary")
    if df is None or "n_trials" not in df.columns:
        return "?"
    n = sorted(set(int(v) for v in df["n_trials"].dropna()))
    return "/".join(map(str, n)) if n else "?"


def ds(pool):
    return f"DRP {pool}"


def pools():
    for pool in ("broad", "sa"):
        stats = {}
        for snap in (OLD, NEW):
            df, tr, te = load_drp(pool, snapshot=snap)
            y = df["label"].to_numpy()
            neg = df[y == 0]
            stats[snap] = {
                "records": len(df), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
                "train records": len(tr), "test records": len(te), "test prevalence": y[te].mean(),
                "negatives not public (share)": float((neg["dcat_access_level"] != "public").mean()),
                "positives not public (share)": float((df.loc[y == 1, "dcat_access_level"] != "public").mean()),
                "negatives non-federal (share)": float((neg["org_type"] != "Federal Government").mean()),
                "publishers (agency key)": agency_key(df).nunique(),
                "publisher strings (raw)": df["publisher"].nunique(),
                "CDC records": int(is_cdc(df).sum()),
            }
        for k in stats[OLD]:
            note = ""
            if pool == "sa":
                note = SA_DEFINITION + "; "
            if k == "publishers (agency key)":
                note += "psar.drp.agency_key (CDC centres / accounts / staff, FEMA, AmeriCorps, NASA merged)"
            elif k == "publisher strings (raw)":
                note += "raw data.gov publisher strings; the 2026-12 re-harvest splits CDC over many strings"
            elif k == "CDC records":
                note += "psar.drp.is_cdc"
            add("pool", k, pool, stats[OLD][k], stats[NEW][k], "psar.drp.load_drp", note.rstrip("; "))


def crawl():
    man = json.loads(MANIFEST.read_text())
    funnel = {r["step"]: r["records"] for r in man["funnel"]}
    add("data", "data.gov catalogue records", "-", man["crawl"]["feb_2026_records"], man["crawl"]["catalogue_records"],
        "MANIFEST.json", "2026-02: catalog-beta.data.gov crawl, 22-23 Feb 2026; 2026-12: two passes, 19 Dec 2026")
    add("data", "frozen DRP positives relocated in the catalogue", "-", man["positives"]["frozen_positives"],
        man["positives"]["relocated"], "MANIFEST.json", "by identifier (same organisation), slug, normalised title")
    add("data", "modelling positives", "-", man["positives"]["frozen_positives"],
        man["positives"]["modelling_positives"], "MANIFEST.json", "2026-12: relocated, public (C1), type dataset (C2)")
    add("data", "de-duplicated candidate pool (PU unlabeled pool)", "-", 268100,
        funnel["C3 negatives: not same series / collection as a positive"], "MANIFEST.json",
        "2026-02: all access levels; 2026-12: public datasets only, positives' series / collections removed")


def modelling():
    S = "Table 4 baselines (test AUC-PR)"
    for pool in ("broad", "sa"):
        for inp in ("Majority", "Keywords (flagged ratio)", "TF-IDF", "Embeddings"):
            both(S, inp, pool, f"{pool}_text_baselines", "test_aucpr", input=inp)

    S = "LR refit, C=1 (test AUC-PR)"
    for pool in ("broad", "sa"):
        for fs in ("text only", "text + all metadata", "metadata only"):
            both(S, f"TF-IDF: {fs}", pool, f"{pool}_refit", "tfidf_test_aucpr", feature_set=fs)
        for fs in ("text only", "text + all metadata"):
            both(S, f"Embeddings: {fs}", pool, f"{pool}_refit", "emb_test_aucpr", feature_set=fs)

    S = "popularity ablation (test AUC-PR)"
    for pool in ("broad", "sa"):
        both(S, "LR TF-IDF text + all metadata without popularity", pool, f"{pool}_popularity_ablation",
             "test_aucpr_without", "2026-02: not computed for broad" if pool == "broad" else "",
             model="LR (C=1)", representation="TF-IDF", condition="text + all metadata")

    S = "identity baselines (test AUC-PR)"
    for pool in ("broad", "sa"):
        both(S, "Publisher (agency) only", pool, "identity_baselines", "test_aucpr",
             "PRIMARY. 2026-12: psar.drp.agency_key (CDC, FEMA, AmeriCorps, NASA fragments merged); "
             "2026-02: the raw publisher string, as published",
             dataset=ds(pool), baseline="Publisher (agency) only")
        add(S, "Publisher (normalised string) only", pool,
            pick(OLD, "identity_baselines", "test_aucpr", dataset=ds(pool), baseline="Publisher (agency) only"),
            pick(NEW, "identity_baselines", "test_aucpr", dataset=ds(pool), baseline="Publisher (normalised string) only"),
            "identity_baselines.csv", "PRIMARY publisher baseline: psar.drp.publisher_stratum (normalised, case-folded "
            "publisher string; 2026-02 column = the agency row)")
        add(S, "Publisher string (raw) only", pool,
            pick(OLD, "identity_baselines", "test_aucpr", dataset=ds(pool), baseline="Publisher (agency) only"),
            pick(NEW, "identity_baselines", "test_aucpr", dataset=ds(pool), baseline="Publisher string (raw) only"),
            "identity_baselines.csv", "SECONDARY: raw data.gov publisher string (2026-02 column = the agency row)")
        both(S, "Parent organisation only", pool, "identity_baselines", "test_aucpr",
             dataset=ds(pool), baseline="Parent organisation only")

    S = "tuned model family selected by CV AUC-PR (test AUC-PR of the selected family)"
    for pool in ("broad", "sa"):
        mc = {s: read(s, f"{pool}_model_comparison") for s in (OLD, NEW)}
        for cond in ("Text TF-IDF", "Metadata", "Text+Meta TF-IDF", "Text Emb", "Text+Meta Emb"):
            best = {s: best_family(df, cond) for s, df in mc.items()}
            add(S, cond, pool, best[OLD]["test_aucpr"], best[NEW]["test_aucpr"], f"{pool}_model_comparison.csv",
                f"family with the highest 5-fold CV AUC-PR on the training split (not chosen on the test set): "
                f"2026-02 {best[OLD]['model']}; 2026-12 {best[NEW]['model']} "
                f"(2026-02: stored GPU-searched parameters; 2026-12: re-tuned, {optuna_trials(pool)} Optuna trials)")

    S = "SHAP group share (%)"
    for pool in ("broad", "sa"):
        for grp in ("Text", "Flagged terms", "Access level"):
            label = "text / embeddings" if grp == "Text" else grp.lower()
            both(S, f"TF-IDF + metadata: {label}", pool, f"{pool}_shap_group_shares", "tfidf_meta_pct", group=grp)
            both(S, f"Embeddings + metadata: {label}", pool, f"{pool}_shap_group_shares", "emb_meta_pct", group=grp)


def robustness():
    S = "bootstrap 95% CI (test AUC-PR)"
    for pool in ("broad", "sa"):
        for col, lab in (("aucpr", "estimate"), ("ci_low", "CI low"), ("ci_high", "CI high")):
            both(S, f"TF-IDF LR text only: {lab}", pool, "bootstrap_ci", col,
                 dataset=ds(pool), model="TF-IDF LR text only")
        for col, lab in (("diff_vs_TF-IDF LR text only", "estimate"), ("diff_ci_low", "CI low"),
                         ("diff_ci_high", "CI high")):
            both(S, f"text + all metadata minus text only: {lab}", pool, "bootstrap_ci", col,
                 dataset=ds(pool), model="TF-IDF LR text + all metadata")

    S = "series-grouped CV (CV AUC-PR)"
    for pool in ("broad", "sa"):
        for model in ("TF-IDF LR (text)", "TF-IDF LR (text+meta)"):
            both(S, f"{model}: random 5-fold", pool, "grouped_split", "random_aucpr_mean", dataset=ds(pool), model=model)
            both(S, f"{model}: series-grouped 5-fold", pool, "grouped_split", "grouped_aucpr_mean",
                 dataset=ds(pool), model=model)

    S = "publisher-grouped CV (AUC-PR)"
    for pool in ("broad", "sa"):
        for col in ("aucpr_unseen", "aucpr_seen", "within_publisher_aucpr_unseen", "within_publisher_chance"):
            both(S, f"TF-IDF LR text only: {col}", pool, "publisher_grouped_cv", col,
                 dataset=ds(pool), model="TF-IDF LR text only")

    S = "CDC (test AUC-PR)"
    note = "CDC = psar.drp.is_cdc; CDC records removed from the training and test splits of the canonical split"
    for model in ("TF-IDF LR text only", "Publisher only"):
        both(S, f"CDC removed: {model}", "broad", "cdc_removed", "aucpr", note,
             analysis="CDC removed", pool="broad", model=model)
    both(S, "CDC removed: chance", "broad", "cdc_removed", "test_prevalence",
         analysis="CDC removed", pool="broad", model="TF-IDF LR text only")
    # The 2026-12 SA pool is defined without CDC, so its canonical result is the like-for-like counterpart of the
    # 2026-02 "CDC removed" row (different negatives: 2026-12 SA negatives are matched without CDC).
    note = ("2026-02: SA pool with CDC records removed from train and test (cdc_removed.csv); "
            "2026-12: the SA pool, which is defined without CDC (canonical split; cdc_removed.csv reference row)")
    for model in ("TF-IDF LR text only", "Publisher only"):
        add(S, f"SA without CDC: {model}", "sa",
            pick(OLD, "cdc_removed", "aucpr", analysis="CDC removed", pool="sa", model=model),
            pick(NEW, "cdc_removed", "aucpr", analysis="all publishers (reference)", pool="sa", model=model),
            "cdc_removed.csv", note + ("; Publisher only = agency prior" if model == "Publisher only" else ""))
    add(S, "SA without CDC: chance", "sa",
        pick(OLD, "cdc_removed", "test_prevalence", analysis="CDC removed", pool="sa", model="TF-IDF LR text only"),
        pick(NEW, "cdc_removed", "test_prevalence", analysis="all publishers (reference)", pool="sa",
             model="TF-IDF LR text only"), "cdc_removed.csv", note)
    both(S, "train without CDC, test on CDC: TF-IDF LR text only", "sa", "cdc_removed", "aucpr",
         "2026-12: not applicable (the SA pool has no CDC records)",
         analysis="train without CDC, test on CDC", pool="sa", model="TF-IDF LR text only")

    S = "masked text (test AUC-PR)"
    for pool in ("broad", "sa"):
        both(S, "publisher & place names removed", pool, "masked_text", "aucpr",
             dataset=ds(pool), variant="publisher & place names removed")

    S = "temporal split (test AUC-PR)"
    temporal = "temporal (rescued < Jun 2025 -> Jun-Dec 2025)"
    for pool in ("broad", "sa"):
        both(S, "temporal: TF-IDF LR text only", pool, "temporal_split", "aucpr",
             analysis=temporal, pool=pool, model="TF-IDF LR text only")
        both(S, "temporal: chance", pool, "temporal_split", "test_prevalence",
             analysis=temporal, pool=pool, model="TF-IDF LR text only")
        both(S, "random split of the same records: TF-IDF LR text only", pool, "temporal_split", "aucpr",
             analysis="random split of the same records", pool=pool, model="TF-IDF LR text only")

    S = "temporal split (test AUC-PR)"
    both(S, "temporal without CDC: TF-IDF LR text only", "broad", "temporal_split", "aucpr",
         "2026-02: not computed", analysis="temporal without CDC (rescued < Jun 2025 -> Jun-Dec 2025)", pool="broad",
         model="TF-IDF LR text only")

    S = "series, twin and publisher-string checks (09 sections 3 and 10b)"
    for pool in ("broad", "sa"):
        for subset in ("all records", "publisher-string-balanced subset"):
            for col, lab in (("random_aucpr_mean", "random 5-fold"), ("grouped_aucpr_mean", "string-grouped 5-fold")):
                both(S, f"TF-IDF LR (text), {subset}: {lab}", pool, "publisher_string_grouped_cv", col,
                     "CV grouped by raw publisher string; 2026-02: not computed",
                     dataset=ds(pool), model="TF-IDF LR (text)", subset=subset)
        for subset in ("all test records", "twin-free test records"):
            both(S, f"TF-IDF LR (text), {subset}", pool, "twin_free_test", "aucpr",
                 "twin = training record with TF-IDF cosine >= 0.9; canonical training split; 2026-02: not computed",
                 dataset=ds(pool), training="canonical training split", model="TF-IDF LR (text)", subset=subset)
        both(S, "twin-free test records: chance", pool, "twin_free_test", "prevalence",
             dataset=ds(pool), training="canonical training split", model="TF-IDF LR (text)",
             subset="twin-free test records")
        both(S, "TF-IDF LR text only, test records of series unseen in training", pool, "series_unseen_test", "aucpr",
             "canonical training split", dataset=ds(pool), training="canonical training split",
             model="TF-IDF LR text only", subset="series unseen in training")

    S = "SA error analysis (07, TF-IDF + metadata LR, threshold 0.5)"
    for col in ("FN", "FP"):
        both(S, col, "sa", "sa_error_baselines", col, model="TF-IDF + Meta")


def pu():
    df = read(NEW, "pu_summary")
    new = dict(zip(df["metric"], df["value"])) if df is not None else {}
    for metric, old in PU_2026_02.items():
        v = new.get(PU_NEW_KEYS[metric])
        add("PU learning (08)", metric, "unlabeled", old, pd.to_numeric(v, errors="coerce") if v is not None else None,
            "pu_summary.csv (2026-12); original saved run (2026-02)",
            "2026-02: cuML GPU run, Nomic convergence diagnostic, not recomputable offline; "
            "2026-12: CPU sklearn, TF-IDF convergence diagnostic" + ("; " + PU_NOTES[metric] if metric in PU_NOTES else ""))
    for metric, key in PU_EXTRA.items():
        v = new.get(key)
        old = PU_2026_02["holdout share > 0.60"] if metric.startswith("holdout share") else PU_2026_02["holdout mean score"]
        add("PU learning (08)", metric, "unlabeled", old, pd.to_numeric(v, errors="coerce") if v is not None else None,
            "pu_summary.csv (2026-12); original saved run (2026-02)",
            "random 80/20 split of the positives (series siblings of training positives in the holdout); "
            "2026-12: scored by a second set of bags trained on the random-split positives, see 08 section 5")


def pu_by_cdc():
    """2026-12 PU holdout split into CDC / non-CDC positives (psar.drp.is_cdc on positives_relocated.parquet).

    CDC is about two thirds of the series-grouped holdout, and its positives all score above 0.60, so the headline
    share depends on the CDC mix; the non-CDC rows show coverage outside CDC. No 2026-02 counterpart."""
    hold = read(NEW, "pu_holdout_scores")
    pos_path = paths.snapshot_dir(NEW) / "positives_relocated.parquet"
    if hold is None or not pos_path.exists():
        return
    pos = pd.read_parquet(pos_path, columns=None)
    cdc = pos.assign(cdc=is_cdc(pos))[["identifier", "cdc"]].drop_duplicates("identifier")
    m = hold.merge(cdc, on="identifier", how="left", validate="many_to_one")
    if m["cdc"].isna().any():
        print(f"pu_by_cdc: {int(m['cdc'].isna().sum())} holdout positives not found", file=sys.stderr)
    src = "pu_holdout_scores.csv + positives_relocated.parquet (2026-12)"
    note = "series-grouped holdout; CDC = psar.drp.is_cdc; 2026-02: not computed"
    for flag, lab in ((True, "CDC"), (False, "non-CDC")):
        s = m.loc[m["cdc"] == flag, "holdout_pu_score"]
        add("PU learning (08)", f"holdout n, {lab} positives", "unlabeled", None, len(s), src, note)
        add("PU learning (08)", f"holdout mean score, {lab} positives", "unlabeled", None, s.mean(), src, note)
        add("PU learning (08)", f"holdout share > 0.60, {lab} positives", "unlabeled", None, (s > 0.60).mean(),
            src, note)


def main() -> int:
    crawl()
    pools()
    modelling()
    robustness()
    pu()
    pu_by_cdc()
    out = pd.DataFrame(rows)
    missing = out[out[[OLD, NEW]].isna().all(axis=1)]
    if len(missing):
        print("rows with no value in either snapshot:\n" + missing[["section", "metric", "pool"]].to_string(),
              file=sys.stderr)
    path = save_table(out, "drp", "snapshot_comparison", snapshot=NEW, float_format="%.6g")
    print(f"wrote {len(out)} rows to {path.relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
