# Where each paper result comes from

This file maps every numbered item in the submitted manuscript ("Predicting Science at Risk") to the notebook
section that produces it, the committed CSV and figure, and how closely the rebuilt code reproduces the published value.
It also lists the analyses added for the revision.

Background on the judgement calls behind these statuses is in [DECISIONS.md](DECISIONS.md). The paper statements that
the code does not support are in [KNOWN_ISSUES.md](KNOWN_ISSUES.md). Notebook inputs, outputs and run order are in
[PIPELINE.md](PIPELINE.md), and the data files in [DATA.md](DATA.md).

## How to read this file

**Paths.** All CSV paths are relative to the repository root:

- `results/grant_witness/` holds the Grant Witness (GW) outputs. In the tables below this is written `gw/`.
- `results/data_rescue_project/` holds the Data Rescue Project (DRP) outputs. In the tables below this is written `drp/`.
- Figures are in `results/figures/`.

**Notebooks.** Notebook names are relative to `grant_witness/` (GW) or `data_rescue_project/` (DRP). A section number
such as "04 §3" means section 3 of `grant_witness/04_modeling.ipynb`.

**Status labels**

| Label | Meaning |
|---|---|
| exact | Reproduced to every printed digit, or within 0.0005. |
| within X | The largest absolute difference from the published value is X. |
| changed | The code gives a different value. The reason is given; most often it is the corrected GW sample or a fixed bug. |
| no producer | No code in the original repository produced this item. It has been regenerated from a defined model, and the result differs. |
| upstream | Produced by an upstream notebook that needs network, GPU, manual downloads or LLM output. The stored outputs are kept in the notebook, but the notebook is not executed by default. |
| not reproducible offline | Needs an input that is not in the repository. |

**Two GW samples.** Every GW number in the submitted paper comes from the original *complete-case* sample: 5,761 train
and 1,431 test rows, with no EPA grants. That sample loses all EPA grants because of a date-parsing bug, and it uses
`start_year`. The canonical sample is now the *corrected full sample* (10,700 grants, 8,560 train and 2,140 test, EPA
included, no `start_year`). Both samples are reported:

- `grant_witness/04`–`06` use the corrected full sample.
- `grant_witness/07_original_sample_check` reruns the paper's sample, to show that the published numbers can still be
  reproduced.

**XGBoost.** GW cells that depend on XGBoost are only final under **xgboost 3.2.0**. These are Table 3 GW columns,
Table 15, Table A1, and the XGBoost rows of the original-sample check. xgboost 3.4.1 shifts XGBoost cells by up to
0.007. Under the pinned 3.2.0, GW 04 reproduces the frozen reference CSVs in `general/revision/results/` exactly, and
the XGBoost-dependent values quoted below are taken from those reference CSVs. `tests/test_results_consistency.py`
checks that the committed `gw_model_comparison.csv` equals them.

---

## 1. Section 3 (Methodology): in-text numbers, Tables 1–2, Figures 1–2

| Paper item | Published value | Produced by | Output | Status |
|---|---|---|---|---|
| Table 1: observations and features per agency | CDC 542/30, EPA 671/30, NIH 5,836/56, NSF 1,996/40, SAMHSA 2,931/32 | GW 03 §1 (raw `*_terminations.csv`, latin1 read). Also GW 01. | `gw/gw_table1_raw_by_agency.csv` | exact. "Features" means raw column counts. |
| §3.1.1 "final dataset is 11,434 rows (missing abstracts removed)" | 11,434 | GW 03 §1 | `gw/gw_sample_flow.csv` | changed (wording). The 11,434 rows still include 290 rows with no abstract. After `drop_duplicates('abstract')` (734 rows removed) the models use 10,700 rows: 8,560 train and 2,140 test. See KNOWN_ISSUES a3. |
| §3.1.1 "abstracts averaging 400 words" | 400 | GW 03 §5 | `gw/gw_text_length_by_agency.csv` | exact: 398.9 words on the 10,700 rows. |
| §3.1.1 six status flags; terminated and frozen = positive class | n/a | GW 03 §2, GW 06 §1 | `gw/gw_status_by_agency.csv`, `gw/gw_status_counts.csv`, figure `gw_status_by_agency.png` | exact. Terminated 2,718, Frozen 157, Possibly Reinstated 5,715, Unfrozen 1,104, Possibly Unfrozen 951, Reinstated 55. |
| §3.1.2 "2,972 datasets" | 2,972 | DRP 01 (upstream) | none (notebook output) | upstream / changed. The committed portal snapshot has 2,958 projects and 3,023 resource rows. The live portal has changed since the original run, and the portal commit was not recorded. |
| §3.1.2 "71.8% missing an abstract", "99% missing DOI" | 71.8%, 99% | DRP 01 | notebook output | upstream. 71.85% of notes fields are missing in the offline smoke run. The denominators are resource rows, not projects. |
| §3.1.2 "recovered 2,713 DOI links" | 2,713 | DRP 01 (DOI recovery) | notebook output | upstream, exact in the smoke run: 2,713 rows with a DOI (2,396 unique DOIs). |
| Table 2: DOI recovery patterns (datalumos, Harvard Dataverse, Zenodo) | examples | DRP 01 (DOI-recovery cells) | notebook output | upstream. Appendix B, which this table refers to, is empty in the manuscript. |
| §3.1.2 "2,539 entries" after dropping empty title/abstract | 2,539 | DRP 01 | `data_rescue_project/00_data/drp_withdoi.csv` (2,539 rows) | upstream, exact. |
| §3.1.2 "1,545 entries", "574 non-exact", final "1,313" positives | 1,545 / 574 / 1,313 | DRP 02 §2 and §6 (new crosstab cell) | `00_data/02_01_all_matches_checked.xlsx` → `00_data/02_03_drp_in_dgf_formodeling.parquet` | upstream, exact. 971 exact matches (all coded 1) + 574 non-exact (426 coded 1, 46 coded 2, 102 coded 0) = 1,545. The positive set has 1,313 rows (1,182 unique data.gov titles). The LLM check is frozen in the xlsx (see KNOWN_ISSUES c). |
| Figure 1: construction of the DRP positive set | diagram | hand-drawn | `data_rescue_project/00_figures/drp_preprocessing_01.png`, `drp_preprocessing_02_01.png` | not code-generated. |
| §3.1.2 "1,313 records … matched by normalised title were excluded" from the negative pools | 1,313 | DRP 03 / 05 | none | changed (description). The code excludes candidates whose title, identifier **or** slug matches a positive. This removes 983 data.gov rows (514,352 → near-dedup 269,083 in DRP 03 → 268,100 non-DRP). See KNOWN_ISSUES a12. |
| §3.1.2 broad pool "99% federal, 1% non-federal" | 99/1 | DRP 05 (upstream). Corrected pool in DRP 09 §10. | `drp/corrected_pool_composition.csv`, `drp/corrected_pool_refit.csv`, `drp/corrected_pool_summary.csv` | changed. The committed `05_broad_nb.parquet` has 100% federal negatives: 1,313 negative rows, but only 1,299 unique identifiers, because of the cell-24 bug. Rebuilding the pool with the intended 14 non-federal negatives changes the 18 refit cells by at most 0.0056. Canonical numbers stay on the committed pool. |
| §3.1.2 same-agency pool | 2,514 rows | DRP 05 (upstream) | `00_data/05_sa.parquet` | upstream. Split 2,011 / 503 (`psar.drp.load_drp('sa')`). |
| §3.2 TF-IDF: 1–2 grams, sublinear tf, English stop words, vocabulary chosen by CV | n/a | `psar.models.tfidf` (10,000 features). The DRP baselines use 5,000 features. | none | partly reproducible. The vocabulary-size sweeps were exploratory: the DRP sweep was interrupted in the original run. They are dropped, and the chosen sizes are fixed in code. |
| §3.2 nomic-embed-text-v1.5, "maximum sequence length of 8192 tokens" | 8,192 | GW 02, DRP 04 (upstream, GPU) | committed `02_*_nomic.parquet`, `04_drp_in_dgf_nomic.parquet` | changed (description). Both embedding notebooks truncate at `max_seq_length=1024`. The committed vectors are canonical. |
| §3.2 GW metadata includes "temporal features (start year)" | n/a | `psar.gw` | none | changed. `start_year` is dropped from the corrected sample, because whether it is missing encodes the outcome (DECISIONS 2). It is kept only in GW 07. |
| §3.3.1 20% held-out test set, 5 CV folds, fixed seeds | n/a | `psar.gw.load_gw`, `psar.drp.load_drp`, `psar.drp.drp_cv_folds` | `gw/gw_sample_summary.csv`, `gw/gw_dataset_composition.csv` | exact. GW 8,560/2,140, DRP broad 2,100/526, DRP SA 2,011/503. The sizes are asserted in code. |
| §3.3.3 115 PU iterations (convergence diagnostic) | 115 | DRP 08 §3 | `drp/pu_convergence[_SMOKE].csv`, figure `drp_pu_convergence[_SMOKE].png` | not reproducible offline (needs `05_nondrp.parquet`). SMOKE mode runs a 20-bag diagnostic on a stand-in pool. |
| §3.3.3 ranking "by a composite of PU score and embedding centroid similarity"; same-agency PU pool | n/a | DRP 08 §6 (`RANK_BY`, `POOL_SCOPE`) | `drp/pu_top_candidates[_SMOKE].csv` | changed. Neither existed in the original code. Both are now options; see KNOWN_ISSUES a14 and a15. |
| Figure 2: PU pipeline diagram | diagram | none | none | no file in the repository. |

## 2. Section 4 (Results): tables, figures and in-text numbers

### 2.1 Overview (Tables 3 and 4)

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| **Table 3, GW columns** (6 families × Text/Meta/Comb × TF-IDF/Emb) | Original sample: GW 07 §4. Corrected sample: GW 04 §4. | `gw/original_sample_model_comparison.csv`, `gw/original_sample_table3_comparison.csv` (paper vs original vs full); `gw/gw_model_comparison.csv`, `gw/gw_model_comparison_aucpr.csv` | Original sample: 35 of 36 cells within 0.01. The largest gap is HistGB TF-IDF Text, 0.901 vs 0.882, from CPU vs GPU and library versions. Corrected sample: changed, and depends on xgboost 3.2.0. Values are lower, e.g. family means Text TF-IDF 0.826, Metadata 0.908, Text+Meta TF-IDF 0.916 (`general/revision/results/gw_model_comparison_full.csv`). |
| **Table 3, DRP SA columns** | DRP 06_02 §5 | `drp/sa_model_comparison.csv` | within 0.007 (3 decimals). LinearSVC and MLP Meta are exact. |
| **Table 3, DRP broad columns** | DRP 06_01 §5 | `drp/broad_model_comparison.csv` | within 0.005. The largest change is LightGBM Comb. TF-IDF, 0.983 → 0.988. |
| **Table 4 (text-only baselines), GW** | GW 04 §2 | `gw/gw_text_baselines.csv` | exact. Majority 0.269/0.500, Keywords 0.341/0.523, Embeddings 0.8122/0.9005 (the paper prints 0.901 in Table 4 and 0.900 in App. H). TF-IDF is 0.8367/0.9117 vs 0.837/0.912, within 0.0005. These baselines use text only, so they are the same on both GW samples. |
| **Table 4, DRP broad** | DRP 06_01 §2.1 | `drp/broad_text_baselines.csv`, all variants in `drp/broad_lr_variants.csv` | exact at 3 decimals (0.500, 0.677, 0.982/0.992, 0.989/0.991). |
| **Table 4, DRP SA** | DRP 06_02 §2.1 | `drp/sa_text_baselines.csv`, `drp/sa_lr_variants.csv` | exact. The only gap is the embeddings CV, which differs from the original notebook by < 0.0005. |
| §4 "best … > 0.98 AUC-PR" for both tasks | GW 07 / 04, DRP 06_01 | as above | holds on the original GW sample (0.988). It does **not** hold on the corrected GW sample: the best is LightGBM Text+Meta TF-IDF at 0.943 (xgboost 3.2.0 reference CSV). |
| §4 "CV consistent (< 0.02 deviation) except Keywords" | as Table 4 | `*_text_baselines.csv` | exact. The largest non-keyword SD is 0.016 (SA embeddings). |

### 2.2 Grant termination (Section 4.1)

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| **Figure 3** (GW SHAP group shares): text 46.5% / 58.7%, institutional 19.9% / 16.5% | Original: GW 07 §5. Corrected: GW 04 §5. | `gw/original_sample_shap_groups.csv`; `gw/gw_shap_groups.csv`, figure `gw_shap_groups.png` | Original sample within 0.5 pp (46.0 / 58.7; 19.8 / 17.0), with exact linear SHAP (DECISIONS 11). Corrected sample: changed to text 54.0 / 67.3 and institutional 20.8 / 16.9. Keyword risk (12.7 / 8.6), not text properties, becomes the third group. |
| **"Table 3" in §4.1** (GW LR refit, duplicate number; same data as Table 13) | Original: GW 07 §3. Corrected: GW 04 §3. | `gw/original_sample_lr_refit.csv`, `gw/original_sample_lr_refit_comparison.csv`; `gw/gw_lr_refit.csv` | Original sample: within 0.0044. The largest gap is Emb Text only, 0.8555 vs 0.8599, and TF-IDF Text only is 0.8947 vs 0.8955. The paper's Emb "Metadata" value 0.6975 is reproduced only by a no-state metadata model (extra row in GW 07). Corrected: changed, e.g. TF-IDF text 0.8329, + institutional 0.9022, + all 0.9073, metadata 0.7130. There is no "+ temporal" row. |
| §4.1 gain from institutional "+0.078 and +0.102" | GW 07 §3 / GW 04 §3 | as above | Original: +0.078 / +0.106. The paper's +0.102 used its 0.8599 Emb text value. Corrected: +0.069 (TF-IDF) and +0.094 (Emb). |
| **"Table 4" in §4.1** (GW top-20 TF-IDF terms; duke 5.026) | GW 04 §6 | `gw/gw_top_terms.csv` | no producer. Regenerated with default C (DECISIONS 14). 17 of the 20 published adverse terms are in the new top 20; political, predict and texas are missing. Coefficients are smaller (duke 3.55). |
| §4.1 supplement 90% NIH, agreement 86% EPA; termination rate among matches NIH 65%, EPA 95% | GW 03 §7, GW 04 §6 | `gw/gw_agency_specific_terms.csv`, `gw/gw_term_agency_profile.csv` | supplement 88.9% NIH, agreement 85.7% EPA, EPA rate 94.7%: match. **NIH rate 58.1%, not 65%: changed.** |
| §4.1 non-adverse terms "harvard, ucla, california" | GW 04 §6 | `gw/gw_top_terms.csv` | reproduced: california, ucla, harvard and columbia are among the top non-adverse terms. |
| §4.1 "false positives frequently contain agency-specific boilerplate" | GW 05 §5 | `gw/gw_boilerplate_in_errors.csv`, `gw/gw_error_examples.csv` | weak on the corrected sample. 'agreement' is in 22% of EPA false positives vs 80% of true positives; 'supplement' is in 3.8% of NIH false positives. See KNOWN_ISSUES a7. |
| §4.1 removing org_state "increases NIH false negatives from 1 to 24" | Original: GW 07 §5. Corrected: GW 05 §3. | `gw/original_sample_per_agency.csv`; `gw/gw_per_agency_errors.csv` | Original sample: 2 → 24. The paper's 1 came from a stale run. Corrected sample: 66 → 119 (text only: 130). |
| §4.1 "all models except RandomForest > 0.97 once institutional metadata included" | GW 07 §4 / GW 04 §4 | `gw/original_sample_model_comparison.csv` / `gw/gw_model_comparison.csv` | holds on the original sample only. Corrected sample (xgboost 3.2.0): Text+Meta TF-IDF ranges from 0.865 (RF) to 0.943 (LightGBM). |

### 2.3 Data vulnerability (Section 4.2)

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| **Figure 4, broad, TF-IDF panel** (text 26.2, flagged 29.8, access 14.6, text props 12.0, engagement 10.1, completeness 7.4) | DRP 06_01 §6 | `drp/broad_shap_group_shares.csv`, figure `drp_broad_shap_groups.png` | within 0.3 pp (25.9 / 30.0 / 14.5 / 12.0 / 10.1 / 7.4). |
| **Figure 4, broad, embeddings panel** ("95.8%" embeddings) | DRP 06_01 §6 | same CSV (`emb_meta_pct`; the original bug is re-created in `emb_meta_pct_original_bug` = 95.79) | **changed (bug fix).** Embeddings 49.4%, flagged 20.5, access 10.3, engagement 8.0, text props 6.7, completeness 5.2. See KNOWN_ISSUES a1. |
| **Figure 4, SA, TF-IDF panel** (48.1 / 19.8 / 23.9 / 1.5 / 4.9 / 0.1 / 1.7) | DRP 06_02 §6 | `drp/sa_shap_group_shares.csv`, figure `drp_sa_shap_groups.png` | within the spread of the random SHAP background: 48.5 / 20.4 / 22.7 / 1.6 / 5.4 / 0.2 / 1.3. Over 10 background draws, text ranges from 47.5 to 50.5. |
| **Figure 4, SA, embeddings panel** (94.6% embeddings) | DRP 06_02 §6 | same CSV (`emb_meta_pct_original` = 94.6; canonical `emb_meta_pct`) | Reproduced exactly (94.6) in the original configuration, which gives the embeddings model less metadata than the TF-IDF model. **Canonical (same metadata for both models): 69.2%.** See KNOWN_ISSUES a2. |
| §4.2 SA "text-only TF-IDF 0.915 > embeddings 0.890 > TF-IDF+metadata 0.885" | DRP 06_02 §4 | `drp/sa_refit.csv` | exact (0.9146 / 0.8900 / 0.8847). |
| **Table 5** (DRP LR refit, broad and SA) | DRP 06_01 §4, DRP 06_02 §4 | `drp/broad_refit.csv`, `drp/sa_refit.csv` (with paper values and `max_abs_diff_vs_paper`) | Broad: within 0.0006 (text + completeness 0.9807 vs 0.9801). SA: exact. Table 5 shows broad "+ flagged risk" as "-", but Table 14 reports it (0.9938; code 0.9939). |
| §4.2 "0.975 to 0.915" (broad → SA, TF-IDF text only) | as Table 5 | as Table 5 | exact. |
| §4.2 "only completeness and access level improve over text-only in SA" | DRP 06_02 §4 | `drp/sa_refit.csv` | exact (0.9182 and 0.9171 vs 0.9146). |
| **Table 6** (DRP top-20 at-risk terms; climate 9.562, veterans 7.321, …) | DRP 06_01 §7, DRP 06_02 §7 | `drp/broad_top20_tfidf_terms.csv`, `drp/sa_top20_tfidf_terms.csv`, `drp/sa_table6_terms_check.csv` | **no producer / not reproducible.** Regenerated with default C. Broad: 9 of 20 published terms (top coefficient 2.11). SA: 8 of 20. In the SA model **veterans and housing have negative coefficients** (veterans is the top not-at-risk term). See KNOWN_ISSUES a4. |
| §4.2 false negatives "predominantly deleted records with no risk vocabulary … HIFLD"; false positives "CDC-associated surveillance vocabulary" | DRP 07 §3.1 | `drp/sa_error_outcome_profile.csv`, `drp/sa_error_records.csv`, figure `drp_sa_error_profile.png` | supported with qualification. 'No risk vocabulary' covers 78% of false negatives but also 71% of true negatives. Surveillance vocabulary appears in 40% of false positives vs 4% of true negatives. 11 of 14 such false positives are CDC (7 NNDSS). |
| §4.2 "flagged-term ratio … AUC-PR 0.563" | DRP 07 §2.1 (also 06_02 §2) | `drp/sa_error_baselines.csv`, `drp/sa_error_keyword_cv.csv` | exact (CV 0.5587 ± 0.0291). |
| §4.2 "full model comparison shows the same pattern (Table 5)" | means Tables 18 and 20 | see Appendix L below | label error in the paper (should be Tables 18 and 20). |

### 2.4 Positive-unlabeled learning (Section 4.3)

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| §4.3 holdout n = 263, mean 0.937, median 0.993 ("Figure 3") | DRP 08 §5 | `drp/pu_holdout_scores.csv`, `drp/pu_summary.csv` (FULL mode only) | **not reproducible offline.** The original stored output gives 0.931 / 0.991, not 0.937 / 0.993. The figure reference should be Figure 5. |
| §4.3 "6 in the lowest tier, 11 in the medium tier" | DRP 08 §5 | as above | not reproducible offline. The original output matches (6 / 11). |
| **Figure 5** (PU score distribution on the holdout) | DRP 08 §5 | figure `drp_pu_holdout_hist.png` (FULL) / `drp_pu_holdout_hist_SMOKE.png` | not reproducible offline. SMOKE output is not a paper result. |
| §4.3 8,594 of 268,100 (3.2%) at ≥ 0.60; 6,419 at ≥ 0.70; 4,410 at ≥ 0.80 | DRP 08 §6 | `drp/pu_tier_counts.csv`, `drp/pu_summary.csv` (FULL) | not reproducible offline. In the original output the counts are valid, but every per-record result (top candidates, agency breakdown) was misaligned (KNOWN_ISSUES b13). A CPU rerun is seeded but will not equal the original cuML GPU run exactly. |

## 3. Section 5 (Discussion): in-text numbers

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| §5.1 EPA has a higher termination rate | GW 03 §2–3 | `gw/gw_dataset_composition.csv` | exact. EPA prevalence is 89.6%, vs NIH 21.0%, NSF 65.1% and SAMHSA 0.2%. |
| §5.2 org_state accounts for nearly all metadata gain | GW 04 §3 / 07 §3 | `gw/gw_lr_refit.csv` | holds on both samples (corrected: + institutional 0.9022 vs + all 0.9073). |
| §5.2 "Datasets with more [catalogue] keywords were consistently assigned higher vulnerability scores" | DRP 06_01 §1.2 and §3, DRP 06_02 §1.2 and §3 | `drp/broad_univariate_auc.csv`, `drp/broad_metadata_coefficients.csv`, `drp/sa_*` equivalents | **not supported** by the committed outputs. Rescued records have *fewer* keywords than broad-pool negatives (mean 7.37 vs 19.70; LR coefficient −1.60). In the SA pool the difference is negligible (7.37 vs 7.66; coefficient +0.04). See KNOWN_ISSUES a8. |
| §5.2 PU "recovered 93.5% of held out positives" | DRP 08 §5 | `drp/pu_summary.csv` (FULL) | not reproducible offline. It matches the original stored output. |

## 4. Appendices

| Paper item | Produced by | Output | Status |
|---|---|---|---|
| App. A (GW preprocessing) | GW 01 (upstream, smoke-tested) | `grant_witness/00_data/01_*.csv` | The heading is empty in the manuscript. The GW 01 smoke run reproduces shapes and columns. `total_*` keyword counts differ if they are recomputed (DECISIONS 5). |
| App. B (DOI recovery table) | DRP 01 | notebook output | The table body is empty in the manuscript. See Table 2. |
| **Table 7** + Listings 1–3 (TSA FOIA example) | DRP 02 §7 | notebook output | upstream. It needs the data.gov and Harvard mirror dumps, which are not committed. |
| App. D (LLM prompt) | external (Claude Opus 4.6 + 20% manual check) | `00_data/02_01_all_matches_checked.xlsx` | not reproducible. The prompt's sheet and column names do not match the committed xlsx. |
| App. F (hyperparameter search configuration) | `psar.models` (search spaces), `config/*.json` | none | partly reproducible. The search spaces are the same in all three studies. The "MLP (PyTorch)" row is wrong: all models are sklearn `MLPClassifier`. "LinearSVC Optuna 80 trials" is true only for DRP SA (GW 50, broad 20). |
| **App. H, baselines table** (CV ± SD and test) | GW 04 §2, DRP 06_01 §2, DRP 06_02 §2 | `gw/gw_text_baselines.csv`, `drp/broad_text_baselines.csv`, `drp/sa_text_baselines.csv` | exact (see Table 4). The GW TF-IDF CV is 0.8078 ± 0.0113 vs 0.808 ± 0.012. |
| **App. H, best C / penalty table** | same | `best_C` and `penalty_actual` columns of the same CSVs | C values exact. **Penalty labels:** GW Embeddings "L1" and DRP Broad TF-IDF "L1" were in fact L2 (liblinear). See KNOWN_ISSUES a10. |
| **Table 13** (GW LR refit, CV and test) | GW 07 §3 (original), GW 04 §3 (corrected) | `gw/original_sample_lr_refit*.csv`, `gw/gw_lr_refit.csv` | as "Table 3" in §4.1: original within 0.0044; corrected changed. The Emb "Metadata only" row in the paper is a no-state model (KNOWN_ISSUES a11). |
| **Table 14** (DRP LR refit, CV and test) | DRP 06_01 §4, DRP 06_02 §4 | `drp/broad_refit.csv`, `drp/sa_refit.csv` | SA: all 36 test cells and CV strings exact (max diff 4.8e-5). Broad: test within 0.0006; CV matches the revision CSVs. |
| **Table 15** (GW full model comparison, CV and test, 6 families × 5 conditions incl. "no state") | GW 07 §4 (original sample, test columns), GW 04 §4 (corrected sample) | `gw/original_sample_model_comparison.csv`; `gw/gw_model_comparison.csv` | Test columns: see Table 3 (xgboost 3.2.0). **CV columns are not computed by default** (`RUN_MODEL_CV = False` in GW 04, about 5 times the runtime). |
| **Tables 16, 17** (GW best hyperparameters) | stored Optuna results | `config/gw_optuna_best_params.json`; `params` column of `gw/gw_model_comparison.csv` | Copied from the original 04 Optuna printouts. They are refit, not re-searched (the search was a GPU run). |
| **Table 18** (DRP broad full comparison) | DRP 06_01 §5 | `drp/broad_model_comparison.csv` | Test AUC-PR: 26 of 30 cells within 0.003; max 0.0051 (LightGBM Text+Meta TF-IDF 0.9885 vs 0.9834; original was GPU LightGBM). Causes: CPU vs GPU and sklearn version. |
| **Table 19** (DRP broad best hyperparameters) | stored Optuna results | `config/drp_broad_optuna_best_params.json`, `drp/broad_best_params.csv` | exact (copied from the original notebook outputs). No CatBoost (its search was interrupted). |
| **Table 20** (DRP SA full comparison) | DRP 06_02 §5 | `drp/sa_model_comparison.csv` | Test AUC-PR: 27 of 30 cells within 0.005; max 0.0068 (HistGB Text Emb). LinearSVC exact. |
| **Table 21** (DRP SA best hyperparameters) | stored Optuna results | `config/drp_sa_optuna_best_params.json`, `drp/sa_best_params.csv` | Of the 384 hyperparameter values checked in Tables 19 and 21, 383 match. **MLP TF-IDF Text only: the paper prints (512, 256); the run used (512, 128).** |

Manuscript numbering note: there are no Tables 8–12 and no Appendices E, G or I. "Table 3" and "Table 4" are each used
twice (model comparison / GW refit; baselines / GW top terms). §4.2 cites "Table 5" for the model comparison.

---

## 5. Revision analyses (new tables)

These come from the revision scripts in `general/revision/*.py`. Their frozen outputs are in
`general/revision/results/`. Both are kept unchanged but are superseded by the notebooks below. The numbering follows
the revision's draft tables. "Exact" means the notebook equals the frozen revision CSV.

| Revision item | Produced by | Output | Status vs frozen revision CSV |
|---|---|---|---|
| **Table 3 (updated GW columns)**, corrected full sample | GW 04 §4 | `gw/gw_model_comparison.csv`, `gw/gw_model_comparison_aucpr.csv` | Exact under xgboost 3.2.0 (`general/revision/results/gw_model_comparison_full.csv`). Under 3.4.1, XGBoost cells move by up to 0.0071 (Text Emb 0.8409 vs 0.8338). New: three "no state" conditions. |
| **Table 5/13 (updated)**, GW LR refit, corrected sample | GW 04 §3 | `gw/gw_lr_refit.csv` | exact (all 14 rows). |
| **Figure 3 data (updated)** | GW 04 §5; original sample GW 07 §5 | `gw/gw_shap_groups.csv`, `gw/original_sample_shap_groups.csv` | exact (54.0 / 20.8 / 12.7 / 10.0 / 2.5; 67.3 / 16.9 / 8.6 / 5.4 / 1.8). |
| **Table A1**, GW within-agency AUC-PR (mean of six families) | GW 04 §4 (computed), GW 06 §3 (displayed) | `gw/gw_within_agency_aucpr.csv` | Exact under xgboost 3.2.0. Under 3.4.1, means differ by ≤ 0.004. Includes within-agency prevalence: EPA 0.888, NIH 0.206, NSF 0.642. |
| **Table 4b**, identity-only baselines | GW 06 §2; DRP 06_02 §2.2 and DRP 09 §2 | `gw/gw_identity_baselines.csv`; `drp/identity_baselines.csv`, `drp/sa_identity_baselines.csv` | exact. GW agency 0.602, state 0.496, institution 0.771. DRP broad publisher 0.963, parent org 0.924. SA 0.718 / 0.686. |
| **Table A2**, random vs grouped CV (near-duplicates) | GW 06 §4; DRP 09 §3 | `gw/gw_grouped_split.csv`; `drp/grouped_split.csv` | DRP exact. GW changed slightly by design, because group labels are now deterministic (DECISIONS 20). TF-IDF text grouped 0.8143 ± 0.0024 (revision 0.8153 ± 0.0078); text+meta 0.9035 (0.9037); emb 0.7912 (0.7903). |
| **Table A3**, GW per-agency error analysis | GW 05 §3 | `gw/gw_per_agency_errors.csv` | exact. NIH full FN 66, no-state FN 119. |
| **Table A4**, bootstrap 95% CIs and paired differences | GW 06 §5; DRP 09 §4 | `gw/gw_bootstrap_ci.csv`, figure `gw_bootstrap_ci.png`; `drp/bootstrap_ci.csv`, figure `drp_bootstrap_ci.png` | DRP exact (bit-for-bit, by replaying the shared RNG). GW exact except the LightGBM row: it now uses float64 metadata, so it equals the Table 3 value 0.9426 (CI 0.927–0.956; revision 0.9416, CI 0.925–0.956). |
| **Table A5**, unseen agencies / publishers | GW 06 §6; DRP 09 §5 | `gw/gw_leave_agency_out.csv`; `drp/publisher_grouped_cv.csv` | exact. DRP column names were renamed (`aucpr_unseen`, `aucpr_seen`, …). |
| **Table A6**, GW without Duke | GW 06 §7 (Duke cluster also in GW 03 §7) | `gw/gw_without_duke.csv`, `gw/gw_duke_cluster.csv` | exact (text only 0.833 → 0.842; 186 Duke grants, 176 positives). |
| **Table A7**, institution / place names masked | GW 06 §8; DRP 09 §8 | `gw/gw_masked_text.csv`; `drp/masked_text.csv` | exact (GW 2,987 / 3,011 tokens masked; text only 0.819 / 0.815). |
| **Table A8**, GW temporal validation (train < 1 May 2025) | GW 06 §9 | `gw/gw_temporal_split.csv`, `gw/gw_temporal_split_counts.csv` | exact (temporal text only 0.707, text + metadata 0.752; random 0.853 / 0.919). |
| **Table A9**, DRP: CDC removed, leave-one-publisher-out, approximate temporal split | DRP 09 §6, §7, §9 | `drp/cdc_removed.csv`, `drp/leave_one_publisher_out.csv`, `drp/temporal_split.csv` | exact. The single revision CSV `drp_robustness_cdc_lopo_temporal.csv` is split into three files. `cdc_removed.csv` adds a "train without CDC, test on CDC" row. |
| **Corrected broad pool** (1% non-federal negatives) | DRP 09 §10 (new) | `drp/corrected_pool_composition.csv`, `drp/corrected_pool_refit.csv`, `drp/corrected_pool_summary.csv` | New analysis. Max change over 18 refit cells is 0.0056. Text only 0.9747 → 0.9746, text + all metadata 0.9895 → 0.9890, publisher-only 0.963 unchanged. |
| Dataset statistics (composition, missingness, coverage) | GW 03 §3–4 (replaces the GW part of `general/dataset_statistics.py`) | `gw/gw_dataset_composition.csv`, `gw/gw_dataset_coverage.csv`, `gw/gw_missingness_by_group.csv`, `gw/gw_missingness_by_feature.csv`, `gw/gw_start_date_missing_by_agency.csv` | identical to the earlier script output. |
| Original-sample check (paper sample vs corrected sample) | GW 07 | `gw/original_sample_*.csv` | Shows the submitted GW numbers can be regenerated. See the Table 3, Table 13 and Figure 3 rows above. |

## 6. Other committed outputs (supporting, not in the paper)

- **GW 03:** `gw_keyword_features_by_agency.csv` and `gw_keyword_features_by_class.csv` (EPA case-sensitivity: 0.006 vs 0.943), `gw_embedding_pca_variance.csv`, figures `gw_text_length.png`, `gw_keyword_features.png`, `gw_embeddings_pca.png`, `gw_embeddings_tsne.png`.
- **GW 05:** `gw_confusion_overall.csv`, `gw_state_effect.csv`, `gw_error_examples.csv`.
- **GW 04 §7:** `test_predictions.csv` (the input to 05 and 06).
- **DRP 06_01 / 06_02:** `*_flag_rates.csv`, `*_univariate_auc.csv`, `*_metadata_coefficients.csv`, `*_metadata_ablation.csv`, `sa_landing_page_by_publisher.csv`.
- **DRP 07:** `sa_error_by_publisher.csv` (figure `drp_sa_error_by_publisher.png`), `sa_error_consistent.csv`, `sa_error_top_terms.csv`, `sa_error_class_terms.csv`.
- **DRP 08 SMOKE files** (`*_SMOKE.csv`, `*_SMOKE.png`) are gitignored. They are produced on a 14,016-record stand-in pool and are not paper results.
