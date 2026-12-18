"""
Revision tables (Word + Markdown) from general/revision/results/*.csv.
  python general/revision/make_revision_tables.py
"""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, Twips

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_dataset_statistics_docx import (CELL_PT, FONT, HEAD_FILL, Builder, caption, fix_settings_zoom, mark_header,  # noqa
                                          note, set_cell_fill, write)

R = HERE / "results"
f3 = lambda v: "–" if pd.isna(v) else f"{v:.3f}"
MODELS = ["LinearSVC", "RandomForest", "LightGBM", "XGBoost", "HistGradBoost", "MLP"]
SHORT = {"RandomForest": "RF", "HistGradBoost": "HistGB"}
md = []


def table(doc, cap, header, rows, widths, notes, bold_rows=()):
    caption(doc, cap)
    b = Builder(doc, widths)
    b.row(header, header=True, fill=HEAD_FILL)
    for i, r in enumerate(rows):
        if isinstance(r, str):
            b.panel(r)
        else:
            b.row(r, bold=i in bold_rows)
    b.finish()
    note(doc, notes)
    md.append(f"### {cap}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        md.append(f"| **{r}** |" + " |" * (len(header) - 1) if isinstance(r, str) else "| " + " | ".join(r) + " |")
    md.append(f"\n_{notes}_\n")


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Twips(12240), Twips(15840)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))
doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = FONT, Pt(CELL_PT)
doc.styles["Normal"].paragraph_format.space_after = Pt(0)

# ---------------------------------------------------------------- 1. GW model comparison (Table 3, GW columns)
mc = pd.read_csv(R / "gw_model_comparison_full.csv")
old = pd.read_csv(R / "gw_model_comparison_paper.csv") if (R / "gw_model_comparison_paper.csv").exists() else None
conds = ["Text TF-IDF", "Text Emb", "Metadata", "Text+Meta TF-IDF", "Text+Meta Emb"]
rows = []
for m in MODELS:
    s = mc[mc.model == m].set_index("condition")
    rows.append([SHORT.get(m, m)] + [f3(s.loc[c, "test_aucpr"]) for c in conds])
rows.append(["Mean"] + [f3(mc[mc.condition == c].test_aucpr.mean()) for c in conds])
table(doc, "Table 3 (revised, GW columns): Grant termination, test AUC-PR by model and feature set on the full sample "
           "(n test = 2,140; prevalence 0.269).",
      ["Model", "Text TF-IDF", "Text Emb.", "Metadata", "Text+Meta TF-IDF", "Text+Meta Emb."], rows,
      [2160, 1440, 1440, 1440, 1440, 1440],
      "Hyperparameters are those selected by Optuna (5-fold CV on training data) in the original analysis; models are "
      "refit on the corrected training set (8,560 grants, all four agencies) and evaluated once on the held-out test set. "
      "Metadata = financial and keyword-risk features plus one-hot recipient state and funding agency. "
      "DRP columns of Table 3 are unchanged.", bold_rows=(len(rows) - 1,))

# per-agency breakdown of the same models
rows = []
for c in conds:
    s = mc[mc.condition == c]
    rows.append([c] + [f3(s[f"aucpr_{a}"].mean()) for a in ["EPA", "NIH", "NSF"]])
te_prev = pd.read_csv(R / "gw_per_agency.csv").query("sample=='full' and variant=='full'").set_index("agency")
prev = [f"{te_prev.loc[a, 'pos'] / te_prev.loc[a, 'n']:.3f}" for a in ["EPA", "NIH", "NSF"]]
rows.append(["Within-agency prevalence (chance)"] + prev)
table(doc, "Table A1 (new): Grant termination, within-agency test AUC-PR (mean over the six model families).",
      ["Feature set", "EPA (n=134)", "NIH (n=1,137)", "NSF (n=344)"], rows, [3960, 1800, 1800, 1800],
      "SAMHSA is omitted: its test set contains a single positive. Within-agency AUC-PR shows how well models rank grants "
      "inside one agency, i.e. beyond agency membership.", bold_rows=(len(rows) - 1,))

# ---------------------------------------------------------------- 2. GW refit
rf = pd.read_csv(R / "gw_refit.csv").query("sample=='full'")
order = ["Metadata only", "Text only", "+ financial", "+ keyword risk", "+ text properties", "+ institutional", "+ all metadata"]
rows = []
for c in order:
    t = rf[(rf.condition == c) & (rf.repr == "TF-IDF")].iloc[0]
    e = rf[(rf.condition == c) & (rf.repr == "Emb")].iloc[0]
    rows.append([c, t.cv_aucpr, f3(t.test_aucpr), f3(t.test_auc), e.cv_aucpr, f3(e.test_aucpr), f3(e.test_auc)])
table(doc, "Table 5/13 (revised): Grant termination, logistic-regression refitting per feature set on the full sample.",
      ["Feature set", "TF-IDF CV AUC-PR", "Test AUC-PR", "Test ROC", "Emb. CV AUC-PR", "Test AUC-PR", "Test ROC"], rows,
      [2160, 1620, 1080, 1080, 1620, 1080, 720],
      "Each '+' row adds one metadata group to text only. Institutional = one-hot recipient state (agency not included). "
      "The temporal group (start year) is no longer used: start date is missing for 98% of terminated NIH grants (39% of other NIH grants), so its "
      "missingness encodes the outcome. CV = 5-fold stratified on the training set (mean ± SD).")

# ---------------------------------------------------------------- 3. identity baselines
ib = pd.read_csv(R / "identity_baselines.csv")
ref = {"GW": ("TF-IDF + LR (text)", "0.837"), "DRP broad": ("TF-IDF + LR (text)", "0.982"),
       "DRP sa": ("TF-IDF + LR (text)", "0.933")}
rows = []
for ds, lab in [("GW", "Grant termination (GW)"), ("DRP broad", "Data vulnerability, broad pool"),
                ("DRP sa", "Data vulnerability, same-agency pool")]:
    rows.append(lab)
    for _, r in ib[ib.dataset == ds].iterrows():
        rows.append([r.baseline, f3(r.test_aucpr), f3(r.test_auc)])
    rows.append([f"Reference: {ref[ds][0]} (Table 4)", ref[ds][1], ""])
table(doc, "Table 4b (new): Identity-only baselines, test set. Each record is scored with the positive rate of its "
           "agency, state, institution or publisher in the training set.",
      ["Baseline", "Test AUC-PR", "Test ROC-AUC"], rows, [5760, 1800, 1800],
      "Unseen categories receive the overall training prevalence. GW agency = funding agency; institution = recipient "
      "organisation. DRP agency = data.gov publisher; parent organisation = department-level organisation.")

# ---------------------------------------------------------------- 4. grouped split
gs = pd.read_csv(R / "grouped_split.csv")
rows = []
lab = {"GW": "Grant termination (groups: shared title or grant ID)", "DRP broad": "Data vulnerability, broad pool (groups: dataset series)",
       "DRP sa": "Data vulnerability, same-agency pool (groups: dataset series)"}
for ds in ["GW", "DRP broad", "DRP sa"]:
    rows.append(lab[ds])
    for _, r in gs[gs.dataset == ds].iterrows():
        rows.append([r.model, r.random_aucpr, r.grouped_aucpr, f"{r['drop']:+.3f}".replace("+-", "−")])
table(doc, "Table A2 (new): Sensitivity to near-duplicates: 5-fold CV AUC-PR with random vs grouped folds "
           "(whole dataset).",
      ["Model", "Random folds", "Grouped folds", "Difference"], rows, [4320, 1800, 1800, 1440],
      "Grouped folds (StratifiedGroupKFold) keep all records of a group in the same fold. 25.6% of grants share a title "
      "or grant ID with another grant; 17.1% of DRP records belong to a multi-record dataset series. Difference = random "
      "minus grouped (positive = random split optimistic).")

# ---------------------------------------------------------------- 5. SHAP + error analysis
sh = pd.read_csv(R / "gw_shap_groups.csv", index_col=0)
rows = []
for g in ["Text", "Institutional", "Keyword risk", "Text properties", "Financial", "Temporal"]:
    p = sh[sh["sample"] == "paper"]; f = sh[sh["sample"] == "full"]
    get = lambda d, c: f"{d.loc[g, c]:.1f}" if g in d.index else "–"
    rows.append([g, get(p, "TF-IDF + meta LR"), get(f, "TF-IDF + meta LR"), get(p, "Embeddings + meta LR"), get(f, "Embeddings + meta LR")])
table(doc, "Figure 3 data (revised): Grant termination, share of mean |SHAP| by feature group (%).",
      ["Group", "TF-IDF: paper", "TF-IDF: full", "Emb.: paper", "Emb.: full"], rows, [2880, 1620, 1620, 1620, 1620],
      "Logistic regression with all metadata; exact linear SHAP values (feature contribution relative to the training mean). "
      "'paper' = original complete-case sample (reproduces Figure 3 within 0.5 points); 'full' = corrected sample.")

pa = pd.read_csv(R / "gw_per_agency.csv").query("sample=='full'")
rows = []
vn = {"text_only": "TF-IDF text only", "no_state": "TF-IDF + metadata without state", "full": "TF-IDF + all metadata", "emb": "Embeddings text only"}
for ag in ["EPA", "NIH", "NSF"]:
    s = pa[pa.agency == ag].set_index("variant")
    rows.append(f"{ag} (n = {s.n.iloc[0]:,}; {s.pos.iloc[0]} positives)")
    for v in ["text_only", "no_state", "full", "emb"]:
        r = s.loc[v]
        rows.append([vn[v], f3(r.aucpr), str(r.TP), str(r.FN), str(r.FP)])
table(doc, "Table A3 (new): Grant termination, per-agency error analysis on the test set (threshold 0.5).",
      ["Model", "AUC-PR", "TP", "FN", "FP"], rows, [4320, 1260, 1260, 1260, 1260],
      "Replaces the complete-case error analysis (Section 4.1). SAMHSA (525 grants, 1 positive) is omitted.")


# ---------------------------------------------------------------- 6. robustness (bootstrap, leave-out, Duke, masking, temporal)
bc = pd.read_csv(R / "bootstrap_ci.csv")
rows = []
for ds, lab in [("GW", "Grant termination"), ("DRP broad", "Data vulnerability, broad pool"), ("DRP sa", "Data vulnerability, same-agency pool")]:
    rows.append(lab)
    for _, r in bc[bc.dataset == ds].iterrows():
        diff = "" if pd.isna(r.get("diff_vs_TF-IDF LR text only")) else \
            f"{r['diff_vs_TF-IDF LR text only']:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}]"
        rows.append([r.model, f"{r.aucpr:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", diff])
table(doc, "Table A4 (new): Test AUC-PR with 95% bootstrap confidence intervals, and paired differences from the "
           "TF-IDF text-only model.",
      ["Model", "AUC-PR [95% CI]", "Difference vs text only [95% CI]"], rows, [3960, 2520, 2880],
      "2,000 bootstrap resamples of the test set; differences are computed on the same resamples (paired). A difference "
      "whose interval includes zero is not distinguishable from the text-only model.")

lo = pd.read_csv(R / "leave_agency_out.csv")
rows = ["Grant termination: train on three agencies, test on the fourth"]
for _, r in lo[lo.dataset == "GW"].iterrows():
    rows.append([f"{r.held_out}: {r.model.replace('TF-IDF LR ', '')}", f"{int(r.positives):,}/{int(r.n):,}", f3(r.prevalence),
                 f3(r.aucpr), f3(r.auc), f3(r.within_agency_random_split_aucpr)])
for ds, lab in [("DRP broad", "Data vulnerability, broad pool: 5-fold CV, folds grouped by publisher"),
                ("DRP sa", "Data vulnerability, same-agency pool: 5-fold CV, folds grouped by publisher")]:
    rows.append(lab)
    for _, r in lo[lo.dataset == ds].iterrows():
        rows.append([r.model.replace("TF-IDF LR ", ""), f"{int(r.positives):,}/{int(r.n):,}", f3(r.prevalence),
                     f3(r.aucpr), f3(r.auc), f3(r.within_agency_random_split_aucpr)])
    r = lo[lo.dataset == ds].iloc[0]
    rows.append([f"  within-publisher AUC-PR ({int(r.n_publishers_mixed)} publishers with both classes)", "",
                 f3(r.within_publisher_chance), f3(r.within_publisher_aucpr_unseen), "", f3(r.within_publisher_aucpr_random)])
table(doc, "Table A5 (new): Generalisation to unseen agencies and publishers (TF-IDF logistic regression).",
      ["Test set / model", "Pos./N", "Chance", "AUC-PR unseen", "ROC unseen", "AUC-PR seen"], rows,
      [3600, 1260, 900, 1260, 1080, 1260],
      "'Unseen': the agency (GW) or publisher (DRP) of a test record never occurs in training. 'Seen': GW = same agency's "
      "records in the main random-split test set (text only); DRP = 5-fold CV with random folds. Chance = prevalence. "
      "Within-publisher AUC-PR is averaged over publishers with at least 20 records of both classes.")

dk = pd.read_csv(R / "without_duke.csv")
mk = pd.read_csv(R / "masked_text.csv")
rows = ["Duke University grants removed (n = 186; 176 positives)"]
for m in ["Text only", "+ institutional", "+ all metadata", "org_state prior only", "org_name prior only"]:
    a = dk[(dk["sample"] == "all grants") & (dk.model == m)].iloc[0]
    b = dk[(dk["sample"] == "Duke removed") & (dk.model == m)].iloc[0]
    rows.append([m.replace("org_state prior only", "State only").replace("org_name prior only", "Institution only"),
                 f3(a.aucpr), f3(b.aucpr), f3(a.nih_aucpr), f3(b.nih_aucpr)])
table(doc, "Table A6 (new): Grant termination without Duke University grants (TF-IDF logistic regression, test set).",
      ["Model", "AUC-PR all", "AUC-PR no Duke", "NIH AUC-PR all", "NIH AUC-PR no Duke"], rows,
      [3240, 1530, 1530, 1530, 1530],
      "Top adverse terms without Duke: " + dk[(dk["sample"] == "Duke removed") & (dk.model == "top adverse terms")].terms.iloc[0] + ".")

rows = []
for ds in ["GW", "DRP broad", "DRP sa"]:
    sub = mk[mk.dataset == ds]
    rows.append({"GW": "Grant termination", "DRP broad": "Data vulnerability, broad pool", "DRP sa": "Data vulnerability, same-agency pool"}[ds])
    for _, r in sub.iterrows():
        rows.append([f"{r.variant}, {r.model.replace('TF-IDF LR ', '')}", f"{int(r.n_masked_tokens):,}", f3(r.aucpr),
                     f3(r.get("aucpr_NIH")), f3(r.get("aucpr_NSF"))])
table(doc, "Table A7 (new): Text with institution and place names removed (TF-IDF logistic regression, test set).",
      ["Text variant / model", "Words removed", "AUC-PR", "NIH", "NSF"], rows, [4500, 1260, 1200, 1200, 1200],
      "Names = every word in recipient organisation names and cities (GW) or publisher and parent-organisation names (DRP), "
      "excluding generic words (university, institute, health …), plus US state names. Grant-mechanism words: supplement, "
      "agreement, cooperative, administrative, parent, award, grant, funding and activity codes (R01, U54, …). "
      "Top adverse terms after removal: " + mk[(mk.dataset == "GW") & mk.top_adverse_terms.notna()].top_adverse_terms.iloc[-1] + ".")

tp = pd.read_csv(R / "temporal_split.csv")
rows = []
for _, r in tp.iterrows():
    rows.append([("Temporal: " if r.split.startswith("temporal") else "Random: ") + r.model.replace("TF-IDF LR ", "TF-IDF "),
                 f"{int(r.n_train):,}/{int(r.n_test):,}", f3(r.test_prevalence), f3(r.aucpr), f3(r.auc),
                 f3(r.get("aucpr_NIH")), f3(r.get("aucpr_NSF")), f3(r.get("aucpr_EPA"))])
table(doc, "Table A8 (new): Grant termination, temporal validation: train on grants with termination actions before "
           "1 May 2025, test on those from 1 May 2025 onward.",
      ["Split / model", "Train/test", "Prev.", "AUC-PR", "ROC", "NIH", "NSF", "EPA"], rows,
      [3060, 1260, 720, 900, 720, 900, 900, 900],
      "EPA, NIH and NSF grants with a recorded termination date (both classes; SAMHSA excluded: 6 positives). Training: "
      "457 EPA, 1,337 NIH, 212 NSF grants; test: 156 EPA, 1,893 NIH, 1,476 NSF. 'Random' rows use the same records "
      "with a random split of the same size. Per-agency columns give within-agency AUC-PR for the temporal split.")


dr = pd.read_csv(R / "drp_robustness_cdc_lopo_temporal.csv")
rows = []
for an, lab in [("all publishers (reference)", "All publishers (reference)"), ("CDC removed", "CDC removed from both classes")]:
    rows.append(lab)
    for _, r in dr[dr.analysis == an].iterrows():
        rows.append([f"{'broad' if r.pool == 'broad' else 'same-agency'}: {r.model.replace('TF-IDF LR ', '')}",
                     f"{int(r.test_positives):,}/{int(r.n_test):,}", f3(r.test_prevalence), f3(r.aucpr), ""])
rows.append("Same-agency pool: publisher held out entirely (text only)")
for _, r in dr[dr.seen_aucpr_text.notna()].iterrows():
    rows.append([r.analysis.replace("held out: ", ""), f"{int(r.test_positives):,}/{int(r.n_test):,}", f3(r.test_prevalence),
                 f3(r.aucpr), f3(r.seen_aucpr_text)])
rows.append("Approximate temporal split: rescued before June 2025 → June–December 2025")
for an in ["temporal (rescued < Jun 2025 -> Jun-Dec 2025)", "random split of the same records"]:
    for _, r in dr[(dr.analysis == an) & (dr.model != "TF-IDF LR text + metadata")].iterrows():
        rows.append([f"{'Temporal' if an.startswith('temporal') else 'Random'}, {'broad' if r.pool == 'broad' else 'same-agency'}: "
                     f"{r.model.replace('TF-IDF LR ', '')}", f"{int(r.test_positives):,}/{int(r.n_test):,}",
                     f3(r.test_prevalence), f3(r.aucpr), ""])
table(doc, "Table A9 (new): Data vulnerability, robustness to the dominant publisher (CDC), to unseen publishers, and to "
           "rescue timing (TF-IDF logistic regression).",
      ["Analysis / model", "Pos./N test", "Chance", "AUC-PR", "AUC-PR seen"], rows, [4500, 1260, 1080, 1260, 1260],
      "CDC accounts for 51% of positives. 'Held out': all records of the publisher are excluded from training; 'seen' = the "
      "same publisher's records in the main random test set. Temporal split: positives dated by the DRP tracker's "
      "last-modified field; entries dated January 2026 (a bulk edit, 1,237 tracker entries) and unmatched titles are "
      "excluded, leaving 355 positives (197 train, 158 test; no CDC records in training); negatives are split at random "
      "in the same proportion. The temporal result is indicative only.")

fix_settings_zoom(doc)
doc.save(HERE / "revision_tables.docx")
(HERE / "revision_tables.md").write_text("# Revision tables\n\n" + "\n".join(md) + "\n")
print("wrote revision_tables.docx and revision_tables.md")
