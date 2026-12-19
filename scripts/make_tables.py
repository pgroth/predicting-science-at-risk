"""Build the paper's tables (Word + Markdown) from the committed result CSVs.

Inputs : results/grant_witness/*.csv and results/data_rescue_project_2026-02/*.csv, written by the executed notebooks
         (grant_witness/03-07, data_rescue_project/06_01, 06_02, 07, 09). Nothing is refit here.
         These are the paper's tables, so the DRP numbers always come from the paper data snapshot 2026-02
         (``psar.paths.PAPER_SNAPSHOT``), whatever ``PSAR_DRP_SNAPSHOT`` says. The side-by-side comparison with the
         December 2026 snapshot is ``results/data_rescue_project/snapshot_comparison.csv``
         (``scripts/make_snapshot_comparison.py``).
         One exception: the DRP dataset-statistics table is computed directly from the committed pool files
         (data_rescue_project/00_data/05_broad_nb.parquet, 05_sa.parquet), because no notebook writes it as a CSV.
         It only counts records (no model is fit) and takes a few seconds; ``--no-data`` skips it.
Outputs: results/tables/tables.docx and results/tables/tables.md (results/tables/ is gitignored).

Every table is built independently. If one of its CSVs is missing, unreadable or lacks an expected column, that
table is skipped with a warning and the others are still written.

Usage (from the repository root)::

    .venv/bin/python scripts/make_tables.py            # = make tables
    .venv/bin/python scripts/make_tables.py --no-data  # results CSVs only (skip the DRP dataset statistics)

Ported from general/revision/make_revision_tables.py and general/make_dataset_statistics_docx.py (+ the DRP part
of general/dataset_statistics.py); the Word styling (Arial 9.5 pt, grey borders, shaded header) is the same.
Table numbers follow the paper (Table 3, 4, 5/13/14, Figure 3/4 data) and the revision appendix (A1-A9).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, Twips

from psar.paths import PAPER_SNAPSHOT, RESULTS, drp_results_dir

GW = RESULTS / "grant_witness"
DRP = drp_results_dir(PAPER_SNAPSHOT, create=False)  # paper tables: always the paper data snapshot
OUT = RESULTS / "tables"

MODELS = ["LinearSVC", "RandomForest", "LightGBM", "XGBoost", "HistGradBoost", "MLP"]
SHORT = {"RandomForest": "RF", "HistGradBoost": "HistGB"}
DS_LABEL = {"GW": "Grant termination (GW)", "DRP broad": "Data vulnerability, broad pool",
            "DRP sa": "Data vulnerability, same-agency pool"}


class SkipTable(Exception):
    """Raised inside a table builder to skip that table with a message."""


def f3(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{float(v):.3f}"


def f1(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{float(v):.1f}"


def n_(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{int(v):,}"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(RESULTS.parent))
    except ValueError:
        return str(path)


def read(path: Path, retries: int = 2) -> pd.DataFrame:
    """Read a results CSV; raise SkipTable if it is missing or unreadable (one retry for files being rewritten)."""
    if not path.exists():
        raise SkipTable(f"missing {_rel(path)}")
    last = None
    for _ in range(retries):
        try:
            df = pd.read_csv(path)
            if df.empty:
                raise ValueError("empty file")
            return df
        except Exception as e:  # noqa: BLE001 - a file may be mid-write while a notebook runs
            last = e
            import time
            time.sleep(1)
    raise SkipTable(f"cannot read {_rel(path)}: {last}")


# ============================================================================ Word styling (from the paper's docx)
FONT, CELL_PT, CAP_PT, NOTE_PT = "Arial", 9.5, 10, 8.5
HEAD_FILL, PANEL_FILL, BORDER = "E7ECF2", "F4F6F9", "808080"
TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize",
               "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar",
               "tblLook", "tblCaption", "tblDescription"]


def _fill(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _borders(table):
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", BORDER)):
            el.set(qn(f"w:{k}"), v)
        borders.append(el)
    table._tbl.tblPr.append(borders)


def _margins(table, left=85, right=85, top=15, bottom=15):
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    table._tbl.tblPr.append(mar)


def _widths(table, widths):
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(sum(widths)))
    tblW.set(qn("w:type"), "dxa")
    for gc, w in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = Twips(w)


def _order_tblpr(table):
    tblPr = table._tbl.tblPr
    kids = list(tblPr)
    rank = lambda el: TBLPR_ORDER.index(el.tag.split("}")[1]) if el.tag.split("}")[1] in TBLPR_ORDER else 99
    for el in kids:
        tblPr.remove(el)
    for el in sorted(kids, key=rank):
        tblPr.append(el)


def _header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)


def _write(cell, text, bold=False, italic=False, align="left"):
    cell.text = ""
    par = cell.paragraphs[0]
    pf = par.paragraph_format
    pf.space_after = pf.space_before = Pt(0)
    pf.line_spacing = 1.15
    par.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT,
                     "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    run = par.add_run(str(text))
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(CELL_PT)
    run.bold, run.italic = bold, italic


def _caption(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_before = Pt(10)
    par.paragraph_format.space_after = Pt(6)
    r = par.add_run(text)
    r.font.name, r.font.size, r.bold = FONT, Pt(CAP_PT), True


def _note(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(4)
    par.paragraph_format.space_after = Pt(12)
    r = par.add_run(text)
    r.font.name, r.font.size = FONT, Pt(NOTE_PT)


class Tables:
    """Collects tables into one Word document and one Markdown file."""

    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Twips(12240), Twips(15840)  # US Letter, as in the paper
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1))
        st = self.doc.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(CELL_PT)
        st.paragraph_format.space_after = Pt(0)
        self.md: list[str] = []
        self.written: list[str] = []

    def add(self, caption, header, rows, notes="", widths=None, sources=()):
        """``rows``: list of lists (one value per column) or str (a panel row spanning all columns)."""
        k = len(header)
        widths = widths or [9360 // k] * k
        if sum(widths) != 9360:  # 6.5 in text width
            widths = [round(w * 9360 / sum(widths)) for w in widths]
        _caption(self.doc, caption)
        t = self.doc.add_table(rows=0, cols=k)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        r = t.add_row()
        for i, (c, v) in enumerate(zip(r.cells, header)):
            _write(c, v, bold=True, align="left" if i == 0 else "right")
            _fill(c, HEAD_FILL)
        _header(r)
        for row in rows:
            r = t.add_row()
            if isinstance(row, str):
                m = r.cells[0].merge(r.cells[-1])
                _write(m, row, bold=True, italic=True)
                _fill(m, PANEL_FILL)
            else:
                assert len(row) == k, (caption, row)
                for i, (c, v) in enumerate(zip(r.cells, row)):
                    _write(c, v, align="left" if i == 0 else "right")
        _borders(t)
        _margins(t)
        _widths(t, widths)
        _order_tblpr(t)
        src = ("Source: " + ", ".join(sources) + ".") if sources else ""
        _note(self.doc, " ".join(x for x in (notes, src) if x))
        # markdown
        self.md.append(f"### {caption}\n")
        self.md.append("| " + " | ".join(header) + " |")
        self.md.append("|" + "---|" * k)
        for row in rows:
            if isinstance(row, str):
                self.md.append(f"| **{row.replace('|', '/')}** |" + " |" * (k - 1))
            else:
                self.md.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
        if notes:
            self.md.append(f"\n_{notes}_")
        if src:
            self.md.append(f"\n{src}")
        self.md.append("")
        self.written.append(caption.split(":")[0])

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        z = self.doc.settings.element.find(qn("w:zoom"))
        if z is not None and z.get(qn("w:percent")) is None:
            z.set(qn("w:percent"), "100")
        self.doc.save(out / "tables.docx")
        head = ("# Tables\n\nGenerated by `scripts/make_tables.py` from `results/grant_witness/*.csv` and "
                "`results/data_rescue_project_2026-02/*.csv` (paper data snapshot). Do not edit by hand.\n\n")
        (out / "tables.md").write_text(head + "\n".join(self.md) + "\n")


# ============================================================================ table builders
def src(*names):
    return [f"results/{n.replace('data_rescue_project/', DRP.name + '/', 1)}" for n in names]


def t_gw_dataset(T):
    comp = read(GW / "gw_dataset_composition.csv")
    cov = read(GW / "gw_dataset_coverage.csv")
    miss = read(GW / "gw_missingness_by_group.csv")
    rows, cur = [], None
    for _, r in comp.iterrows():
        if r.panel != cur:
            rows.append(r.panel)
            cur = r.panel
        rows.append([r.label, n_(r.N), n_(r.Pos), n_(r.Neg), f1(r.Prev_pct)])
    rows.append("D. Coverage")
    for _, r in cov.iterrows():
        v = r["value"]
        v = n_(v) if str(v).isdigit() else str(v)
        rows.append([r["item"], v, "", "", ""])
    rows.append("E. Missingness by feature group (% of records)")
    for _, r in miss.iterrows():
        lab = r.group if (pd.isna(r.fields) or "(" in str(r.group)) else f"{r.group} ({r.fields})"
        rows.append([lab, f1(r.All), f1(r.Pos), f1(r.Neg), ""])
    T.add("Dataset statistics, grant termination (Grant Witness): class composition, splits, coverage and "
          "missingness of the modelling sample",
          ["", "N", "Positive", "Negative", "Prevalence (%)"], rows,
          "Positive class = grant status Terminated or Frozen Funding (CDC excluded: no abstracts). Splits are "
          "stratified 80/20 (seed 42) after abstract de-duplication. In panel E the columns are % missing among all, "
          "positive and negative records. Missing financial values are imputed with training-set medians and missing "
          "states are coded as a separate category. Start date is not a model feature.",
          [3600, 1440, 1440, 1440, 1440],
          src("grant_witness/gw_dataset_composition.csv", "grant_witness/gw_dataset_coverage.csv",
              "grant_witness/gw_missingness_by_group.csv"))


def _drp_pool_stats(pool):
    import numpy as np  # noqa: F401
    from psar.drp import load_drp

    df, tv, ts = load_drp(pool, snapshot=PAPER_SNAPSHOT)
    y = df["label"]

    def comp(mask):
        yy = y[mask] if mask is not None else y
        n, p = len(yy), int(yy.sum())
        return [n_(n), n_(p), n_(n - p), f1(100 * p / n) if n else "–"]

    def blank(s):
        return s.isna() | (s.astype(str).str.strip() == "")

    def empty_list(s):
        return s.apply(lambda x: x is None or isinstance(x, str) or len(x) == 0)

    pos = np.zeros(len(df), bool)
    tr = pos.copy(); tr[tv] = True
    te = pos.copy(); te[ts] = True
    s = df["series"]
    out = {
        "all": comp(None), "train": comp(tr), "test": comp(te), "df": df, "y": y, "comp": comp,
        "cov": {
            "Publishing agencies (all / with positives)":
                f"{df['publisher'].nunique()} / {df.loc[y == 1, 'publisher'].nunique()}",
            "Parent organisations": n_(df["org_name"].nunique()),
            "Unique dataset series": n_(s.nunique()),
            "Dataset series: positives / negatives": f"{s[y == 1].nunique():,} / {s[y == 0].nunique():,}",
            "Dataset series in both classes": n_(len(set(s[y == 1]) & set(s[y == 0]))),
        },
    }
    groups = [
        ("Text (title, description)", blank(df["title"]) | blank(df["description"])),
        ("Sentence embeddings", df["title_embeddings_nomic"].isna() | df["desc_embeddings_nomic"].isna()),
        ("Engagement (popularity, keywords)", df["popularity"].isna() | empty_list(df["keyword"])),
        ("Completeness: license", blank(df["dcat_license"])),
        ("Completeness: periodicity", blank(df["dcat_periodicity"])),
        ("Completeness: landing page", blank(df["dcat_landing_page"])),
        ("Org type", blank(df["org_type"])),
        ("Access level", blank(df["dcat_access_level"])),
    ]
    out["missing"] = {g: [f1(100 * m.mean()), f1(100 * m[y == 1].mean()), f1(100 * m[y == 0].mean())]
                      for g, m in groups}
    return out


def t_drp_dataset(T):
    b, s = _drp_pool_stats("broad"), _drp_pool_stats("sa")
    rows = ["A. Class composition and splits (stratified 80/20, seed 42)"]
    for key, lab in (("all", "All records"), ("train", "Train (5-fold CV pool)"), ("test", "Held-out test")):
        rows.append([lab] + b[key] + s[key])
    rows.append("B. Per publishing agency (top 8 by positives in the broad pool)")
    pub = b["df"].groupby("publisher")["label"].agg(N="size", Pos="sum").sort_values(["Pos", "N"], ascending=False)
    top = pub.head(8).index.tolist()
    for p in top:
        rows.append([p] + b["comp"](b["df"]["publisher"].eq(p).values) + s["comp"](s["df"]["publisher"].eq(p).values))
    nb_other = b["df"].loc[~b["df"]["publisher"].isin(top), "publisher"].nunique()
    ns_other = s["df"].loc[~s["df"]["publisher"].isin(top), "publisher"].nunique()
    rows.append([f"Other publishers ({nb_other} / {ns_other})"]
                + b["comp"](~b["df"]["publisher"].isin(top).values) + s["comp"](~s["df"]["publisher"].isin(top).values))
    rows.append("C. Coverage (broad pool in the first value column, same-agency pool in the fifth)")
    for k in b["cov"]:
        rows.append([k, b["cov"][k], "", "", "", s["cov"][k], "", "", ""])
    rows.append("D. Missingness by feature group (% of records with the source field empty: all, pos., neg.)")
    for g in b["missing"]:
        rows.append([g] + b["missing"][g] + [""] + s["missing"][g] + [""])
    T.add("Dataset statistics, data vulnerability (Data Rescue Project): broad and same-agency negative pools",
          ["", "Broad N", "Pos.", "Neg.", "Prev. (%)", "Same-agency N", "Pos.", "Neg.", "Prev. (%)"], rows,
          "Positives are data.gov records matched to datasets archived by the Data Rescue Project; negatives are "
          "sampled from the de-duplicated data.gov catalogue, either broadly (federal records without banned terms) "
          "or from the same publishing agencies as the positives. Agency = data.gov publisher. A dataset series is "
          "the set of records sharing a normalised title after removing years, fiscal quarters, versions, months "
          "and US state names. Keyword-risk and text-property features are derived from text and have no missing "
          "values. Computed from the committed pool files (no CSV in results/).",
          [2520] + [855] * 8,
          ["data_rescue_project/00_data/05_broad_nb.parquet", "data_rescue_project/00_data/05_sa.parquet"])


TABLE3_ROWS = [("Text", "Text TF-IDF", "Text Emb"), ("Meta", "Metadata", "Metadata"),
               ("Comb.", "Text+Meta TF-IDF", "Text+Meta Emb")]


def _aucpr_lookup(df):
    for c in ("model", "condition", "test_aucpr"):
        if c not in df.columns:
            raise SkipTable(f"column '{c}' missing")
    return df.set_index(["model", "condition"])["test_aucpr"]


def t_table3(T):
    gw = _aucpr_lookup(read(GW / "gw_model_comparison.csv"))
    sa = _aucpr_lookup(read(DRP / "sa_model_comparison.csv"))
    br = _aucpr_lookup(read(DRP / "broad_model_comparison.csv"))
    get = lambda s, m, c: f3(s.get((m, c)))
    rows = []
    for m in MODELS:
        for i, (feat, ct, ce) in enumerate(TABLE3_ROWS):
            rows.append([SHORT.get(m, m) if i == 0 else "", feat,
                         get(gw, m, ct), get(gw, m, ce), get(sa, m, ct), get(sa, m, ce), get(br, m, ct), get(br, m, ce)])
    rows.append("Mean over the six model families")
    for feat, ct, ce in TABLE3_ROWS:
        mean = lambda s, c: f3(pd.Series([s.get((m, c)) for m in MODELS], dtype=float).mean())
        rows.append(["Mean", feat, mean(gw, ct), mean(gw, ce), mean(sa, ct), mean(sa, ce), mean(br, ct), mean(br, ce)])
    T.add("Table 3: Test-set AUC-PR by model family, feature set and text representation, grant termination (GW) "
          "and data vulnerability (DRP)",
          ["Model", "Feat.", "GW TF-IDF", "GW Emb.", "DRP SA TF-IDF", "DRP SA Emb.", "DRP Broad TF-IDF",
           "DRP Broad Emb."], rows,
          "GW: corrected full sample (test n = 2,140, prevalence 0.269). DRP SA = same-agency pool (test n = 503), "
          "Broad = broad pool (test n = 526). Models are refit on CPU with the stored Optuna best hyperparameters "
          "(config/*.json). Metadata has no text representation, so the Meta row repeats the same value in both "
          "columns.",
          [1300, 800, 1210, 1210, 1210, 1210, 1210, 1210],
          src("grant_witness/gw_model_comparison.csv", "data_rescue_project/sa_model_comparison.csv",
              "data_rescue_project/broad_model_comparison.csv"))


def t_gw_nostate(T):
    gw = _aucpr_lookup(read(GW / "gw_model_comparison.csv"))
    conds = ["Metadata", "Metadata (no state)", "Text+Meta TF-IDF", "Text+Meta TF-IDF (no state)",
             "Text+Meta Emb", "Text+Meta Emb (no state)"]
    rows = [[SHORT.get(m, m)] + [f3(gw.get((m, c))) for c in conds] for m in MODELS]
    rows.append(["Mean"] + [f3(pd.Series([gw.get((m, c)) for m in MODELS], dtype=float).mean()) for c in conds])
    T.add("Table 3 supplement: Grant termination, test AUC-PR with and without recipient state",
          ["Model", "Meta", "Meta (no state)", "Comb. TF-IDF", "Comb. TF-IDF (no state)", "Comb. Emb.",
           "Comb. Emb. (no state)"], rows,
          "'No state' conditions use the numeric metadata only (financial, keyword risk, text properties), without "
          "recipient state and without agency.", [1560, 1300, 1300, 1300, 1300, 1300, 1300],
          src("grant_witness/gw_model_comparison.csv"))


def t_table4(T):
    gw = read(GW / "gw_text_baselines.csv").set_index("baseline")
    br = read(DRP / "broad_text_baselines.csv")
    sa = read(DRP / "sa_text_baselines.csv")
    key = lambda d: d.assign(k=d["input"].str.split(" ").str[0]).set_index("k")
    br, sa = key(br), key(sa)
    rows = []
    for b in ["Majority", "Keywords", "TF-IDF", "Embeddings"]:
        g, x, y = gw.loc[b], br.loc[b], sa.loc[b]
        rows.append([b, f3(g.test_aucpr), f3(g.test_auc), f3(x.test_aucpr), f3(x.test_auc), f3(y.test_aucpr),
                     f3(y.test_auc)])
    rows.append("5-fold CV AUC-PR on the training set (mean ± SD)")
    for b in ["Majority", "Keywords", "TF-IDF", "Embeddings"]:
        rows.append([b, gw.loc[b].cv_aucpr, "", br.loc[b].cv_aucpr, "", sa.loc[b].cv_aucpr, ""])
    T.add("Table 4: Text-only baselines, test AUC-PR (PR) and ROC-AUC (ROC)",
          ["Baseline", "GW PR", "GW ROC", "DRP Broad PR", "DRP Broad ROC", "DRP SA PR", "DRP SA ROC"], rows,
          "Keywords = logistic regression on the keyword-risk ratio. TF-IDF and Embeddings = logistic regression "
          "with C chosen by 5-fold CV. The GW embeddings model and the DRP broad TF-IDF model are L2 "
          "(liblinear); they are labelled 'L1' in the original notebooks and in Appendix H.",
          [1960, 1200, 1200, 1250, 1250, 1250, 1250],
          src("grant_witness/gw_text_baselines.csv", "data_rescue_project/broad_text_baselines.csv",
              "data_rescue_project/sa_text_baselines.csv"))


def t_gw_refit(T):
    rf = read(GW / "gw_lr_refit.csv")
    order = ["Text only", "+ financial", "+ keyword risk", "+ text properties", "+ institutional", "+ all metadata",
             "Metadata only"]
    rows = []
    for c in order:
        t = rf[(rf.condition == c) & (rf["repr"] == "TF-IDF")]
        e = rf[(rf.condition == c) & (rf["repr"] == "Emb")]
        if t.empty or e.empty:
            raise SkipTable(f"condition '{c}' missing")
        t, e = t.iloc[0], e.iloc[0]
        rows.append([c, t.cv_aucpr, f3(t.test_aucpr), f3(t.test_auc), e.cv_aucpr, f3(e.test_aucpr), f3(e.test_auc)])
    T.add("Table 5 / 13: Grant termination, logistic-regression refit per feature set (corrected full sample)",
          ["Feature set", "TF-IDF CV AUC-PR", "Test AUC-PR", "Test ROC", "Emb. CV AUC-PR", "Test AUC-PR",
           "Test ROC"], rows,
          "Each '+' row adds one metadata group to text only. Institutional = one-hot recipient state (agency not "
          "included). The temporal group (start year) is not used: start date is missing for most terminated NIH "
          "grants, so its missingness encodes the outcome. CV = 5-fold stratified on the training set (mean ± SD). "
          "The Metadata-only row has no text, so both representations show the same model.",
          [2160, 1620, 1080, 1080, 1620, 1080, 720], src("grant_witness/gw_lr_refit.csv"))


def t_drp_refit(T):
    br = read(DRP / "broad_refit.csv").set_index("feature_set")
    sa = read(DRP / "sa_refit.csv").set_index("feature_set")
    rows = []
    for fs in br.index:
        if fs not in sa.index:
            raise SkipTable(f"feature set '{fs}' missing from sa_refit.csv")
        b, s = br.loc[fs], sa.loc[fs]
        rows.append([fs, f3(b.tfidf_test_aucpr), f3(b.emb_test_aucpr), f3(s.tfidf_test_aucpr), f3(s.emb_test_aucpr)])
    rows.append("5-fold CV AUC-PR on the training set (mean ± SD)")
    for fs in br.index:
        rows.append([fs, br.loc[fs].tfidf_cv_aucpr, br.loc[fs].emb_cv_aucpr, sa.loc[fs].tfidf_cv_aucpr,
                     sa.loc[fs].emb_cv_aucpr])
    T.add("Table 5 / 14: Data vulnerability, logistic-regression refit per feature set, broad and same-agency pools",
          ["Feature set", "Broad TF-IDF", "Broad Emb.", "Same-agency TF-IDF", "Same-agency Emb."], rows,
          "Test AUC-PR (upper panel) and 5-fold CV AUC-PR on the training set (lower panel; the column headers name "
          "pool and representation). Each 'text +' row adds one metadata group to text only.",
          [3360, 1500, 1500, 1500, 1500],
          src("data_rescue_project/broad_refit.csv", "data_rescue_project/sa_refit.csv"))


def _text_ref():
    """Text-only TF-IDF LR test AUC-PR per dataset (the refit 'text only' row), for reference lines."""
    ref = {}
    try:
        rf = read(GW / "gw_lr_refit.csv")
        ref["GW"] = rf[(rf.condition == "Text only") & (rf["repr"] == "TF-IDF")].test_aucpr.iloc[0]
    except (SkipTable, IndexError, AttributeError):
        pass
    for ds, f in (("DRP broad", "broad_refit.csv"), ("DRP sa", "sa_refit.csv")):
        try:
            ref[ds] = read(DRP / f).set_index("feature_set").loc["text only", "tfidf_test_aucpr"]
        except (SkipTable, KeyError):
            pass
    return ref


def t_identity(T):
    ib = pd.concat([read(GW / "gw_identity_baselines.csv"), read(DRP / "identity_baselines.csv")], ignore_index=True)
    ref = _text_ref()
    rows = []
    for ds in ["GW", "DRP broad", "DRP sa"]:
        rows.append(DS_LABEL[ds])
        for _, r in ib[ib.dataset == ds].iterrows():
            rows.append([r.baseline, f3(r.test_aucpr), f3(r.test_auc)])
        if ds in ref:
            rows.append(["Reference: TF-IDF LR, text only (Table 5 refit)", f3(ref[ds]), ""])
    T.add("Table 4b: Identity-only baselines, test set; each test record is scored with the training-set positive rate of its "
          "agency, state, institution or publisher",
          ["Baseline", "Test AUC-PR", "Test ROC-AUC"], rows,
          "Unseen categories receive the overall training prevalence. GW agency = funding agency; institution = "
          "recipient organisation. DRP agency = data.gov publisher; parent organisation = department-level "
          "organisation.", [5760, 1800, 1800],
          src("grant_witness/gw_identity_baselines.csv", "data_rescue_project/identity_baselines.csv"))


def t_grouped(T):
    gs = pd.concat([read(GW / "gw_grouped_split.csv"), read(DRP / "grouped_split.csv")], ignore_index=True)
    lab = {"GW": "Grant termination (groups: shared title or grant ID)",
           "DRP broad": "Data vulnerability, broad pool (groups: dataset series)",
           "DRP sa": "Data vulnerability, same-agency pool (groups: dataset series)"}
    rows = []
    for ds in ["GW", "DRP broad", "DRP sa"]:
        rows.append(lab[ds])
        for _, r in gs[gs.dataset == ds].iterrows():
            rows.append([r.model, r.random_aucpr, r.grouped_aucpr, f"{r['drop']:+.3f}"])
    T.add("Table A2: Sensitivity to near-duplicates, 5-fold CV AUC-PR with random vs grouped folds",
          ["Model", "Random folds", "Grouped folds", "Difference"], rows,
          "Grouped folds (StratifiedGroupKFold) keep all records of a group in the same fold. Difference = random "
          "minus grouped mean (positive = random split optimistic).", [4320, 1800, 1800, 1440],
          src("grant_witness/gw_grouped_split.csv", "data_rescue_project/grouped_split.csv"))


def t_bootstrap(T):
    bc = pd.concat([read(GW / "gw_bootstrap_ci.csv"), read(DRP / "bootstrap_ci.csv")], ignore_index=True)
    dcol = "diff_vs_TF-IDF LR text only"
    rows = []
    for ds in ["GW", "DRP broad", "DRP sa"]:
        rows.append(DS_LABEL[ds])
        for _, r in bc[bc.dataset == ds].iterrows():
            diff = "" if pd.isna(r[dcol]) else f"{r[dcol]:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}]"
            rows.append([r.model, f"{r.aucpr:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", diff])
    T.add("Table A4: Test AUC-PR with 95% bootstrap confidence intervals, and paired differences from the TF-IDF "
          "text-only model",
          ["Model", "AUC-PR [95% CI]", "Difference vs text only [95% CI]"], rows,
          "2,000 bootstrap resamples of the test set; differences are computed on the same resamples (paired). A "
          "difference whose interval includes zero is not distinguishable from the text-only model.",
          [3960, 2520, 2880], src("grant_witness/gw_bootstrap_ci.csv", "data_rescue_project/bootstrap_ci.csv"))


def t_leave_out(T):
    lo = read(GW / "gw_leave_agency_out.csv")
    pg = read(DRP / "publisher_grouped_cv.csv")
    short = lambda m: m.replace("TF-IDF LR ", "")
    rows = ["Grant termination: train on three agencies, test on the fourth"]
    for _, r in lo.iterrows():
        rows.append([f"{r.held_out}: {short(r.model)}", f"{int(r.positives):,}/{int(r.n):,}", f3(r.prevalence),
                     f3(r.aucpr), f3(r.auc), f3(r.within_agency_random_split_aucpr)])
    for ds in ["DRP broad", "DRP sa"]:
        sub = pg[pg.dataset == ds]
        if sub.empty:
            continue
        rows.append(f"{DS_LABEL[ds]}: 5-fold CV, folds grouped by publisher")
        for _, r in sub.iterrows():
            rows.append([short(r.model), f"{int(r.positives):,}/{int(r.n):,}", f3(r.prevalence), f3(r.aucpr_unseen),
                         f3(r.auc_unseen), f3(r.aucpr_seen)])
        r = sub.iloc[0]
        rows.append([f"  within-publisher AUC-PR, text only ({int(r.n_publishers_mixed)} publishers with both classes)",
                     "", f3(r.within_publisher_chance), f3(r.within_publisher_aucpr_unseen), "",
                     f3(r.within_publisher_aucpr_seen)])
    T.add("Table A5: Generalisation to unseen agencies (GW) and publishers (DRP), TF-IDF logistic regression",
          ["Test set / model", "Pos./N", "Chance", "AUC-PR unseen", "ROC unseen", "AUC-PR seen"], rows,
          "'Unseen': the agency (GW) or publisher (DRP) of a test record never occurs in training. 'Seen': GW = the "
          "same agency's records in the main random-split test set (text only); DRP = 5-fold CV with random folds. "
          "Chance = prevalence. Within-publisher AUC-PR is averaged over publishers with at least 20 records of "
          "both classes.", [3600, 1260, 900, 1260, 1080, 1260],
          src("grant_witness/gw_leave_agency_out.csv", "data_rescue_project/publisher_grouped_cv.csv"))


def t_drp_publisher(T):
    cdc = read(DRP / "cdc_removed.csv")
    lp = read(DRP / "leave_one_publisher_out.csv")
    short = lambda m: m.replace("TF-IDF LR ", "")
    pool = lambda p: "broad" if p == "broad" else "same-agency"
    rows = []
    for an in cdc.analysis.unique():
        rows.append(an[0].upper() + an[1:])
        for _, r in cdc[cdc.analysis == an].iterrows():
            rows.append([f"{pool(r.pool)}: {short(r.model)}", f"{int(r.test_positives):,}/{int(r.n_test):,}",
                         f3(r.test_prevalence), f3(r.aucpr), f3(r.auc), ""])
    rows.append("Same-agency pool: one publisher held out entirely")
    for _, r in lp.iterrows():
        rows.append([f"{r.analysis.replace('held out: ', '')}: {short(r.model)}",
                     f"{int(r.test_positives):,}/{int(r.n_test):,}", f3(r.test_prevalence), f3(r.aucpr), f3(r.auc),
                     f3(r.seen_aucpr_text)])
    T.add("Table A9a: Data vulnerability, robustness to the dominant publisher (CDC) and to unseen publishers",
          ["Analysis / model", "Pos./N test", "Chance", "AUC-PR", "ROC", "AUC-PR seen"], rows,
          "'Held out': all records of the publisher are excluded from training. 'Seen' = the same publisher's "
          "records in the main random test set (text-only model).", [3960, 1200, 900, 1100, 1000, 1200],
          src("data_rescue_project/cdc_removed.csv", "data_rescue_project/leave_one_publisher_out.csv"))


def t_duke(T):
    dk = read(GW / "gw_without_duke.csv")
    rows = []
    name = {"org_state prior only": "State only", "org_name prior only": "Institution only"}
    for m in ["Text only", "+ institutional", "+ all metadata", "org_state prior only", "org_name prior only"]:
        a = dk[(dk["sample"] == "all grants") & (dk.model == m)]
        b = dk[(dk["sample"] == "Duke removed") & (dk.model == m)]
        if a.empty or b.empty:
            raise SkipTable(f"model '{m}' missing")
        a, b = a.iloc[0], b.iloc[0]
        rows.append([name.get(m, m), f3(a.aucpr), f3(b.aucpr), f3(a.nih_aucpr), f3(b.nih_aucpr)])
    terms = dk[(dk["sample"] == "Duke removed") & (dk.model == "top adverse terms")].terms
    T.add("Table A6: Grant termination without Duke University grants (TF-IDF logistic regression, test set)",
          ["Model", "AUC-PR all", "AUC-PR no Duke", "NIH AUC-PR all", "NIH AUC-PR no Duke"], rows,
          ("Top adverse terms without Duke: " + terms.iloc[0] + ".") if len(terms) else "",
          [3240, 1530, 1530, 1530, 1530], src("grant_witness/gw_without_duke.csv"))


def t_masked(T):
    mk = pd.concat([read(GW / "gw_masked_text.csv"), read(DRP / "masked_text.csv")], ignore_index=True)
    rows = []
    for ds in ["GW", "DRP broad", "DRP sa"]:
        sub = mk[mk.dataset == ds]
        rows.append(DS_LABEL[ds])
        for _, r in sub.iterrows():
            rows.append([f"{r.variant}, {r.model.replace('TF-IDF LR ', '')}", n_(r.n_masked_tokens), f3(r.aucpr),
                         f3(r.get("aucpr_NIH")), f3(r.get("aucpr_NSF"))])
    gw_terms = mk[(mk.dataset == "GW")].get("top_adverse_terms", pd.Series(dtype=object)).dropna()
    T.add("Table A7: Text with institution, publisher and place names removed (TF-IDF logistic regression, test set)",
          ["Text variant / model", "Words removed", "AUC-PR", "NIH", "NSF"], rows,
          "Names = every word in recipient organisation names and cities (GW) or publisher and parent-organisation "
          "names (DRP), excluding generic words, plus US state names. Grant-mechanism words: supplement, agreement, "
          "cooperative, administrative, parent, award, grant, funding and activity codes. NIH / NSF = within-agency "
          "AUC-PR (GW only)." + (f" GW top adverse terms after removal: {gw_terms.iloc[-1]}." if len(gw_terms) else ""),
          [4500, 1260, 1200, 1200, 1200],
          src("grant_witness/gw_masked_text.csv", "data_rescue_project/masked_text.csv"))


def t_temporal(T):
    tp = read(GW / "gw_temporal_split.csv")
    rows = ["Grant termination: train on termination actions before 1 May 2025, test from 1 May 2025"]
    for _, r in tp.iterrows():
        rows.append([("Temporal: " if r.split.startswith("temporal") else "Random: ") + r.model.replace("TF-IDF LR ", "TF-IDF "),
                     f"{int(r.n_train):,}/{int(r.n_test):,}", f3(r.test_prevalence), f3(r.aucpr), f3(r.auc),
                     f3(r.get("aucpr_NIH")), f3(r.get("aucpr_NSF")), f3(r.get("aucpr_EPA"))])
    srcs = ["grant_witness/gw_temporal_split.csv"]
    try:
        dt = read(DRP / "temporal_split.csv")
        rows.append("Data vulnerability: rescued before June 2025 -> June-December 2025 (approximate)")
        for _, r in dt.iterrows():
            kind = "Temporal" if r.analysis.startswith("temporal") else "Random"
            pool = "broad" if r.pool == "broad" else "same-agency"
            rows.append([f"{kind}, {pool}: {r.model.replace('TF-IDF LR ', 'TF-IDF ')}",
                         f"{int(r.n_train):,}/{int(r.n_test):,}", f3(r.test_prevalence), f3(r.aucpr), f3(r.auc),
                         "", "", ""])
        srcs.append("data_rescue_project/temporal_split.csv")
    except SkipTable as e:
        warnings.warn(f"temporal table: DRP part skipped ({e})")
    T.add("Table A8: Temporal validation", ["Split / model", "Train/test", "Prev.", "AUC-PR", "ROC", "NIH", "NSF", "EPA"],
          rows,
          "GW: EPA, NIH and NSF grants with a recorded termination date (SAMHSA excluded); 'Random' rows use the same "
          "records with a random split of the same size; NIH / NSF / EPA = within-agency AUC-PR of the temporal split. "
          "DRP: positives dated by the tracker's last-modified field, negatives split at random in the same "
          "proportion; no CDC positives in training. The DRP temporal result is indicative only.",
          [3060, 1260, 720, 900, 720, 900, 900, 900], src(*srcs))


def t_shap(T):
    gw = read(GW / "gw_shap_groups.csv").set_index("group")
    br = read(DRP / "broad_shap_group_shares.csv").set_index("group")
    sa = read(DRP / "sa_shap_group_shares.csv").set_index("group")
    rows = ["Grant termination (Figure 3): logistic regression with all metadata, exact linear SHAP"]
    for g in gw.index:
        rows.append([g, f1(gw.loc[g, "TF-IDF + meta LR"]), f1(gw.loc[g, "Embeddings + meta LR"]), "", ""])
    rows.append("Data vulnerability (Figure 4): broad pool")
    for g in br.index:
        rows.append([g, f1(br.loc[g, "tfidf_meta_pct"]), f1(br.loc[g, "emb_meta_pct"]),
                     f1(br.loc[g].get("paper_tfidf_meta_pct")), f1(br.loc[g].get("paper_emb_meta_pct"))])
    rows.append("Data vulnerability (Figure 4): same-agency pool")
    for g in sa.index:
        rows.append([g, f1(sa.loc[g, "tfidf_meta_pct"]), f1(sa.loc[g, "emb_meta_pct"]),
                     f1(sa.loc[g].get("paper_tfidf_meta_pct")), f1(sa.loc[g].get("paper_emb_meta_pct"))])
    T.add("Figure 3 / 4 data: Share of mean |SHAP| by feature group (%)",
          ["Group", "TF-IDF + meta", "Emb. + meta", "Paper TF-IDF", "Paper Emb."], rows,
          "GW: exact linear SHAP (coefficient x (x - training mean)) on the corrected full sample; there is no "
          "temporal group. DRP: shap.LinearExplainer with the original background draws. The DRP embedding columns "
          "are corrected: the published broad embedding panel (95.8% text) reused the TF-IDF SHAP values, and the "
          "published same-agency embedding panel (94.6%) used a reduced metadata set. Paper columns are the "
          "published values.", [3360, 1500, 1500, 1500, 1500],
          src("grant_witness/gw_shap_groups.csv", "data_rescue_project/broad_shap_group_shares.csv",
              "data_rescue_project/sa_shap_group_shares.csv"))


def t_a1(T):
    wa = read(GW / "gw_within_agency_aucpr.csv").set_index("feature_set")
    head = ["Feature set"]
    try:
        ss = read(GW / "gw_sample_summary.csv")
        te = ss[ss.split == "test"].set_index("agency")
        head += [f"{a} (n={int(te.loc[a, 'n']):,})" for a in ["EPA", "NIH", "NSF"]]
    except (SkipTable, KeyError):
        head += ["EPA", "NIH", "NSF"]
    rows = [[fs] + [f3(wa.loc[fs, a]) for a in ["EPA", "NIH", "NSF"]] for fs in wa.index]
    T.add("Table A1: Grant termination, within-agency test AUC-PR (mean over the six model families)", head, rows,
          "SAMHSA is omitted: its test set contains a single positive. Within-agency AUC-PR shows how well models "
          "rank grants inside one agency, i.e. beyond agency membership. The last row is the chance level.",
          [3960, 1800, 1800, 1800], src("grant_witness/gw_within_agency_aucpr.csv", "grant_witness/gw_sample_summary.csv"))


def t_a3(T):
    pa = read(GW / "gw_per_agency_errors.csv")
    rows = []
    for ag in ["EPA", "NIH", "NSF"]:
        s = pa[pa.agency == ag]
        if s.empty:
            continue
        rows.append(f"{ag} (n = {int(s.n.iloc[0]):,}; {int(s.pos.iloc[0])} positives)")
        for _, r in s.iterrows():
            rows.append([r.model, f3(r.aucpr), str(int(r.TP)), str(int(r.FN)), str(int(r.FP)), str(int(r.TN))])
    T.add("Table A3: Grant termination, per-agency error analysis on the test set (threshold 0.5)",
          ["Model", "AUC-PR", "TP", "FN", "FP", "TN"], rows,
          "Logistic-regression models of Table 5 on the corrected full sample. SAMHSA (525 test grants, 1 positive) "
          "is omitted.", [4320, 1008, 1008, 1008, 1008, 1008], src("grant_witness/gw_per_agency_errors.csv"))


BUILDERS = [
    ("GW dataset statistics", t_gw_dataset, False),
    ("DRP dataset statistics", t_drp_dataset, True),
    ("Table 3", t_table3, False),
    ("Table 3 supplement (GW no state)", t_gw_nostate, False),
    ("Table 4", t_table4, False),
    ("Table 5/13 GW refit", t_gw_refit, False),
    ("Table 5/14 DRP refit", t_drp_refit, False),
    ("Figure 3/4 SHAP group shares", t_shap, False),
    ("Table A1 within-agency", t_a1, False),
    ("Identity baselines", t_identity, False),
    ("Table A2 grouped CV", t_grouped, False),
    ("Table A3 per-agency errors", t_a3, False),
    ("Table A4 bootstrap CIs", t_bootstrap, False),
    ("Table A5 leave-agency/publisher-out", t_leave_out, False),
    ("Table A6 without Duke", t_duke, False),
    ("Table A7 masked text", t_masked, False),
    ("Table A8 temporal split", t_temporal, False),
    ("Table A9a CDC / leave-one-publisher-out", t_drp_publisher, False),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build Word/Markdown tables from the results CSVs.")
    ap.add_argument("--no-data", action="store_true",
                    help="skip tables computed from data files (DRP dataset statistics); use results CSVs only")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default results/tables)")
    args = ap.parse_args(argv)

    warnings.simplefilter("always")
    T = Tables()
    skipped = []
    for label, fn, needs_data in BUILDERS:
        if needs_data and args.no_data:
            skipped.append((label, "--no-data"))
            continue
        try:
            fn(T)
            print(f"ok       {label}")
        except SkipTable as e:
            skipped.append((label, str(e)))
            print(f"SKIPPED  {label}: {e}")
        except (KeyError, AttributeError, IndexError, ValueError, TypeError) as e:
            skipped.append((label, f"{type(e).__name__}: {e}"))
            print(f"SKIPPED  {label}: unexpected CSV content ({type(e).__name__}: {e})")
    if not T.written:
        print("no table could be built", file=sys.stderr)
        return 1
    T.save(args.out)
    rel = _rel(args.out)
    print(f"\nwrote {len(T.written)} tables to {rel}/tables.docx and {rel}/tables.md"
          + (f"; skipped {len(skipped)}" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
