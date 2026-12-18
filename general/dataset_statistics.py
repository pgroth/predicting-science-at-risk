"""
Dataset descriptive statistics for the paper (one consolidated table per study).

Reproduces the exact modelling samples and train/test splits used in
  - grant_witness/04_modeling.ipynb            (Grant Witness, GW)
  - data_rescue_project/06_01_modeling_broad.ipynb  (DRP, broad negative pool)
  - data_rescue_project/06_02_modeling_sa.ipynb     (DRP, same-agency negative pool)

and writes LaTeX / Markdown / CSV tables to general/tables/.

Run from the repo root:  python general/dataset_statistics.py
Requires: pandas, pyarrow, scikit-learn
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
GW_DIR = ROOT / "grant_witness" / "00_data"
DRP_DIR = ROOT / "data_rescue_project" / "00_data"
OUT = ROOT / "general" / "tables"
OUT.mkdir(exist_ok=True)

SEED, TEST_SIZE = 42, 0.2


# --------------------------------------------------------------------------- helpers
def blank(s: pd.Series) -> pd.Series:
    """True where a raw field is missing (NaN/None or empty/whitespace string)."""
    return s.isna() | (s.astype(str).str.strip() == "")


def empty_list(s: pd.Series) -> pd.Series:
    return s.apply(lambda x: x is None or isinstance(x, str) or len(x) == 0)


def comp(y: pd.Series) -> dict:
    n, p = len(y), int(y.sum())
    return {"N": n, "Pos": p, "Neg": n - p, "Prev": 100 * p / n if n else np.nan}


def miss(mask: pd.Series, y: pd.Series) -> dict:
    return {"All": 100 * mask.mean(), "Pos": 100 * mask[y == 1].mean(), "Neg": 100 * mask[y == 0].mean()}


fmt_n = lambda v: f"{int(v):,}"
fmt_p = lambda v: f"{v:.1f}"


# =========================================================================== GRANT WITNESS
def grant_witness():
    # 03_eda.ipynb: concat common columns of the four agencies with abstracts (CDC excluded)
    parts = {n: pd.read_parquet(GW_DIR / f"02_{n}_nomic.parquet") for n in ["nih", "nsf", "epa", "samhsa"]}
    common = sorted(set.intersection(*(set(d.columns) for d in parts.values())))
    df = pd.concat([d[common] for d in parts.values()], ignore_index=True).drop(columns=["Unnamed: 0"], errors="ignore")
    df["target_adverse"] = df["status"].isin(["Terminated", "Frozen Funding"]).astype(int)
    n_raw = len(df)

    # 04_modeling.ipynb
    df = df.drop_duplicates(subset="abstract")
    df["start_year"] = pd.to_datetime(df["start_date_original"], errors="coerce", format="ISO8601", utc=True).dt.year
    y = df["target_adverse"]

    tr_idx, te_idx = train_test_split(df.index, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    assert (len(tr_idx), len(te_idx)) == (8560, 2140), "GW split does not match notebook"

    # corrected pipeline: start year excluded; missing financial/state values imputed (train medians / "missing")
    imputed = df[["award_amount", "award_outlaid", "award_remaining", "org_state"]].isna().any(axis=1)

    rows = []
    rows.append(("A. Class composition", "All grants", comp(y)))
    for ag in sorted(df["agency"].unique()):
        rows.append(("A. Class composition", f"\\quad {ag}", comp(y[df["agency"] == ag])))
    rows.append(("B. Splits", "Train (5-fold CV pool)", comp(y.loc[tr_idx])))
    rows.append(("B. Splits", "Held-out test", comp(y.loc[te_idx])))

    coverage = [
        ("Records before abstract de-duplication", fmt_n(n_raw)),
        ("Funding agencies", fmt_n(df["agency"].nunique())),
        ("Unique recipient institutions", fmt_n(df["org_name"].nunique())),
        ("Unique recipient states/territories", fmt_n(df["org_state"].nunique())),
        ("Unique dataset series", "n/a"),
    ]

    groups = [
        ("Text (title, abstract)", "title, abstract", blank(df["project_title"]) | blank(df["abstract"])),
        ("Sentence embeddings", "title/abstract emb.", df["abstract_embeddings_nomic"].isna() | df["title_embeddings_nomic"].isna()),
        ("Keyword risk", "derived from text", pd.Series(False, index=df.index)),
        ("Text properties", "derived from text", pd.Series(False, index=df.index)),
        ("Financial", "award amount/outlaid/remaining", df[["award_amount", "award_outlaid", "award_remaining"]].isna().any(axis=1)),
        ("Institutional", "recipient state", blank(df["org_state"])),
        ("Any imputed metadata field", "", imputed),
        ("Start date (not used in models)", "start date", df["start_date_original"].isna()),
    ]
    missing = [(g, f, miss(m, y)) for g, f, m in groups]

    # feature-level detail
    detail = {c: miss(df[c].isna(), y) for c in ["award_amount", "award_outlaid", "award_remaining", "start_year", "org_state", "org_name", "abstract", "project_title"]}
    pd.DataFrame(detail).T.round(2).to_csv(OUT / "gw_missingness_by_feature.csv")
    return rows, coverage, missing


# =========================================================================== DATA RESCUE PROJECT
US_STATES = {
    'alabama','alaska','arizona','arkansas','california','colorado','connecticut','delaware','florida','georgia',
    'hawaii','idaho','illinois','indiana','iowa','kansas','kentucky','louisiana','maine','maryland','massachusetts',
    'michigan','minnesota','mississippi','missouri','montana','nebraska','nevada','new hampshire','new jersey',
    'new mexico','new york','north carolina','north dakota','ohio','oklahoma','oregon','pennsylvania','rhode island',
    'south carolina','south dakota','tennessee','texas','utah','vermont','virginia','washington','west virginia',
    'wisconsin','wyoming','al','ak','az','ar','ca','co','ct','de','fl','ga','hi','id','il','in','ia','ks','ky','la',
    'me','md','ma','mi','mn','ms','mo','mt','ne','nv','nh','nj','nm','ny','nc','nd','oh','ok','or','pa','ri','sc',
    'sd','tn','tx','ut','vt','va','wa','wv','wi','wy','dc',
}
MONTHS = {'january','february','march','april','may','june','july','august','september','october','november',
          'december','jan','feb','mar','apr','jun','jul','aug','sep','oct','nov','dec'}


def normalize_title(t):  # 03_deduplication.ipynb
    if not t or not isinstance(t, str):
        return ''
    t = t.lower().strip()
    t = re.sub(r'[-/\\|_]+', ' ', t)
    t = re.sub(r'[^a-z0-9\s]', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def topicalize_title(t):  # 03_deduplication.ipynb -> "dataset series" key
    if not t or not isinstance(t, str):
        return ''
    t = t.lower().strip()
    t = re.sub(r'\b(19|20)\d{2}\b', '', t)
    t = re.sub(r'\bfy\s?\d{2,4}\b', '', t)
    t = re.sub(r'\bq[1-4]\b', '', t)
    t = re.sub(r'\bv\d+(\.\d+)*\b', '', t)
    t = re.sub(r'\b(version|edition|release|update|rev)\s*\d*\b', '', t)
    tokens = [tok for tok in t.split() if tok not in US_STATES and tok not in MONTHS]
    t = re.sub(r'[^a-z0-9\s]', '', ' '.join(tokens))
    return re.sub(r'\s+', ' ', t).strip()


def drp_pool(fname, expected_split, top_k=8):
    df = pd.read_parquet(DRP_DIR / fname)
    y = df["label"]
    idx = np.arange(len(df))
    tv, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y.values, random_state=SEED)
    assert (len(tv), len(te)) == expected_split, f"DRP split mismatch for {fname}"

    series = df["title"].apply(normalize_title).apply(topicalize_title)
    series = series.where(series != "", df["title"].apply(normalize_title))  # empty topic -> own series

    res = {
        "all": comp(y), "train": comp(y.iloc[tv]), "test": comp(y.iloc[te]),
        "n_publishers": df["publisher"].nunique(),
        "n_publishers_pos": df.loc[y == 1, "publisher"].nunique(),
        "n_orgs": df["org_name"].nunique(),
        "n_series": series.nunique(),
        "n_series_pos": series[y == 1].nunique(),
        "n_series_neg": series[y == 0].nunique(),
        "series_shared": len(set(series[y == 1]) & set(series[y == 0])),
    }
    # per-agency (publisher): top-k by number of positives, rest pooled
    pub = df.groupby("publisher")["label"].agg(N="size", Pos="sum")
    res["pub"] = pub
    res["df"], res["y"] = df, y

    groups = [
        ("Text (title, description)", "title, description", blank(df["title"]) | blank(df["description"])),
        ("Sentence embeddings", "title/desc. emb.", df["title_embeddings_nomic"].isna() | df["desc_embeddings_nomic"].isna()),
        ("Flagged risk terms", "derived from text", pd.Series(False, index=df.index)),
        ("Text properties", "derived from text", pd.Series(False, index=df.index)),
        ("Engagement", "popularity, keywords", df["popularity"].isna() | empty_list(df["keyword"])),
        ("Completeness: license", "dcat:license", blank(df["dcat_license"])),
        ("Completeness: periodicity", "dcat:accrualPeriodicity", blank(df["dcat_periodicity"])),
        ("Completeness: landing page", "dcat:landingPage", blank(df["dcat_landing_page"])),
        ("Org type", "organisation type", blank(df["org_type"])),
        ("Access level", "dcat:accessLevel", blank(df["dcat_access_level"])),
    ]
    res["missing"] = [(g, f, miss(m, y)) for g, f, m in groups]
    return res


def drp_per_agency(b, s, top_k=8):
    top = b["pub"].sort_values(["Pos", "N"], ascending=False).head(top_k).index.tolist()
    rows = []
    for p in top:
        rows.append((p, [comp(r["y"][r["df"]["publisher"] == p]) for r in (b, s)]))
    other = [comp(r["y"][~r["df"]["publisher"].isin(top)]) for r in (b, s)]
    n_other = [r["df"].loc[~r["df"]["publisher"].isin(top), "publisher"].nunique() for r in (b, s)]
    rows.append((f"Other publishers ({n_other[0]} / {n_other[1]})", other))
    return rows


# =========================================================================== rendering
def latex_gw(rows, coverage, missing):
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Grant Witness: descriptive statistics of the modelling sample. Positive = grant status \emph{Terminated} or \emph{Frozen Funding}. Splits are stratified 80/20 (seed 42); 5-fold stratified CV is run within the training set. Missing financial values are imputed with training-set medians and missing states coded as a separate category; start date is not used as a feature because its missingness is strongly associated with the outcome.}",
         r"\label{tab:gw-descriptives}",
         r"\begin{tabular}{lrrrr}", r"\toprule"]
    cur = None
    for panel, label, c in rows:
        if panel != cur:
            if cur is not None:
                L.append(r"\midrule")
            L.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{panel}}}}} \\")
            L.append(r" & $N$ & Positive & Negative & Prevalence (\%) \\")
            L.append(r"\cmidrule(lr){2-5}")
            cur = panel
        L.append(f"{label} & {fmt_n(c['N'])} & {fmt_n(c['Pos'])} & {fmt_n(c['Neg'])} & {fmt_p(c['Prev'])} \\\\")
    L += [r"\midrule", r"\multicolumn{5}{l}{\textit{C. Coverage}} \\"]
    for k, v in coverage:
        L.append(rf"{k} & {v} & & & \\")
    L += [r"\midrule", r"\multicolumn{5}{l}{\textit{D. Missingness by feature group (\% of records)}} \\",
          r"Feature group & All & Positive & Negative & Source fields \\", r"\cmidrule(lr){2-5}"]
    for g, f, m in missing:
        L.append(f"{g} & {fmt_p(m['All'])} & {fmt_p(m['Pos'])} & {fmt_p(m['Neg'])} & \\footnotesize {f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def latex_drp(b, s, per_agency):
    def cells(c):
        return f"{fmt_n(c['N'])} & {fmt_n(c['Pos'])} & {fmt_n(c['Neg'])} & {fmt_p(c['Prev'])}"
    hdr = r" & $N$ & Pos. & Neg. & Prev.\,(\%) & $N$ & Pos. & Neg. & Prev.\,(\%) \\"
    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\caption{Data Rescue Project: descriptive statistics of the two modelling samples. Positives are data.gov datasets archived by the Data Rescue Project; negatives are drawn from the de-duplicated data.gov catalogue either broadly (federal/non-federal mix matched to positives, no flagged terms) or from the same publishing agencies (\emph{same-agency} pool). Splits are stratified 80/20 (seed 42) with 5-fold stratified CV inside the training set. Dataset series are records sharing a normalised title after removing years, versions, months and US states.}",
         r"\label{tab:drp-descriptives}",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Broad pool} & \multicolumn{4}{c}{Same-agency pool} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"\multicolumn{9}{l}{\textit{A. Class composition and splits}} \\", hdr, r"\cmidrule(lr){2-9}",
         f"All records & {cells(b['all'])} & {cells(s['all'])} \\\\",
         f"Train (5-fold CV pool) & {cells(b['train'])} & {cells(s['train'])} \\\\",
         f"Held-out test & {cells(b['test'])} & {cells(s['test'])} \\\\",
         r"\midrule", r"\multicolumn{9}{l}{\textit{B. Per publishing agency (top 8 by positives)}} \\", hdr, r"\cmidrule(lr){2-9}"]
    for p, (cb, cs) in per_agency:
        name = p.replace("&", r"\&")
        name = name if len(name) <= 48 else name[:45] + "..."
        L.append(f"{name} & {cells(cb)} & {cells(cs)} \\\\")
    L += [r"\midrule", r"\multicolumn{9}{l}{\textit{C. Coverage}} \\"]
    cov = [
        ("Unique publishing agencies (all / positives)", f"{b['n_publishers']} / {b['n_publishers_pos']}", f"{s['n_publishers']} / {s['n_publishers_pos']}"),
        ("Unique parent organisations", fmt_n(b["n_orgs"]), fmt_n(s["n_orgs"])),
        ("Unique dataset series (all)", fmt_n(b["n_series"]), fmt_n(s["n_series"])),
        ("\\quad positives / negatives", f"{b['n_series_pos']:,} / {b['n_series_neg']:,}", f"{s['n_series_pos']:,} / {s['n_series_neg']:,}"),
        ("\\quad series in both classes", fmt_n(b["series_shared"]), fmt_n(s["series_shared"])),
    ]
    for k, vb, vs in cov:
        L.append(rf"{k} & \multicolumn{{4}}{{c}}{{{vb}}} & \multicolumn{{4}}{{c}}{{{vs}}} \\")
    L += [r"\midrule", r"\multicolumn{9}{l}{\textit{D. Missingness by feature group (\% of records with source field empty)}} \\",
          r" & All & Pos. & Neg. & & All & Pos. & Neg. & \\", r"\cmidrule(lr){2-9}"]
    for (g, _, mb), (_, _, ms) in zip(b["missing"], s["missing"]):
        L.append(f"{g} & {fmt_p(mb['All'])} & {fmt_p(mb['Pos'])} & {fmt_p(mb['Neg'])} & & {fmt_p(ms['All'])} & {fmt_p(ms['Pos'])} & {fmt_p(ms['Neg'])} & \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def md_gw(rows, coverage, missing):
    L = ["## Grant Witness", "", "| | N | Positive | Negative | Prevalence (%) |", "|---|---:|---:|---:|---:|"]
    for panel, label, c in rows:
        L.append(f"| {label.replace(chr(92)+'quad ', '&nbsp;&nbsp;')} | {fmt_n(c['N'])} | {fmt_n(c['Pos'])} | {fmt_n(c['Neg'])} | {fmt_p(c['Prev'])} |")
    L += ["", "| Coverage | |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in coverage]
    L += ["", "| Missingness (% records) | All | Pos | Neg | Fields |", "|---|---:|---:|---:|---|"]
    L += [f"| {g} | {fmt_p(m['All'])} | {fmt_p(m['Pos'])} | {fmt_p(m['Neg'])} | {f} |" for g, f, m in missing]
    return "\n".join(L)


def md_drp(b, s, per_agency):
    c = lambda x: f"{fmt_n(x['N'])} | {fmt_n(x['Pos'])} | {fmt_n(x['Neg'])} | {fmt_p(x['Prev'])}"
    L = ["## Data Rescue Project", "", "| | Broad N | Pos | Neg | Prev % | SA N | Pos | Neg | Prev % |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
         f"| All | {c(b['all'])} | {c(s['all'])} |", f"| Train | {c(b['train'])} | {c(s['train'])} |", f"| Test | {c(b['test'])} | {c(s['test'])} |"]
    L += [f"| {p} | {c(cb)} | {c(cs)} |" for p, (cb, cs) in per_agency]
    L += ["", "| Coverage | Broad | Same-agency |", "|---|---:|---:|",
          f"| Publishing agencies (all / positives) | {b['n_publishers']} / {b['n_publishers_pos']} | {s['n_publishers']} / {s['n_publishers_pos']} |",
          f"| Parent organisations | {b['n_orgs']} | {s['n_orgs']} |",
          f"| Dataset series (all) | {b['n_series']:,} | {s['n_series']:,} |",
          f"| Dataset series (pos / neg) | {b['n_series_pos']:,} / {b['n_series_neg']:,} | {s['n_series_pos']:,} / {s['n_series_neg']:,} |",
          f"| Series in both classes | {b['series_shared']} | {s['series_shared']} |"]
    L += ["", "| Missingness (% records) | Broad All | Pos | Neg | SA All | Pos | Neg |", "|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {g} | {fmt_p(mb['All'])} | {fmt_p(mb['Pos'])} | {fmt_p(mb['Neg'])} | {fmt_p(ms['All'])} | {fmt_p(ms['Pos'])} | {fmt_p(ms['Neg'])} |"
          for (g, _, mb), (_, _, ms) in zip(b["missing"], s["missing"])]
    return "\n".join(L)


if __name__ == "__main__":
    gw = grant_witness()
    b = drp_pool("05_broad_nb.parquet", (2100, 526))
    s = drp_pool("05_sa.parquet", (2011, 503))
    pa = drp_per_agency(b, s)

    (OUT / "dataset_statistics_gw.tex").write_text(latex_gw(*gw))
    (OUT / "dataset_statistics_drp.tex").write_text(latex_drp(b, s, pa))
    # machine-readable dump (used by make_dataset_statistics_docx.py)
    import json
    clean = lambda r: {k: v for k, v in r.items() if k not in ("df", "y", "pub", "missing")}
    payload = {
        "gw": {"rows": [{"panel": p, "label": l.replace("\\quad ", ""), "indent": l.startswith("\\quad"), **c} for p, l, c in gw[0]],
               "coverage": gw[1], "missing": [{"group": g, "fields": f, **m} for g, f, m in gw[2]]},
        "drp": {"broad": clean(b), "sa": clean(s),
                "per_agency": [{"publisher": p, "broad": cb, "sa": cs} for p, (cb, cs) in pa],
                "missing": [{"group": g, "fields": f, "broad": mb, "sa": ms}
                            for (g, f, mb), (_, _, ms) in zip(b["missing"], s["missing"])]},
    }
    (OUT / "dataset_statistics.json").write_text(json.dumps(payload, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    md = md_gw(*gw) + "\n\n" + md_drp(b, s, pa) + "\n"
    (OUT / "dataset_statistics.md").write_text(md)
    print(md)
