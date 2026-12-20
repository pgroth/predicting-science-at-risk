# Results

This file lists the results of the analysis, the notebook section that produces each one, and the committed CSV or
figure that holds it. Every number below is read from those files. Appendix A points to the side-by-side comparison
with the February 2026 analysis, and appendix B maps the items of the first manuscript to the code that reproduces
them on the February data.

How the data were made is in [DATA_CREATION.md](DATA_CREATION.md), the notebooks in [PIPELINE.md](PIPELINE.md), the
judgement calls in [DECISIONS.md](DECISIONS.md) and the limitations in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## How to read this file

- **Paths.** `gw/` = `results/grant_witness/`, `drp/` = `results/data_rescue_project/`; figures are in
  `results/figures/`. Notebook names are relative to `grant_witness/` (GW) or `data_rescue_project/` (DRP); "09 §5"
  means section 5 of `data_rescue_project/09_robustness.ipynb`.
- **Metric.** Test AUC-PR unless stated; the chance level of AUC-PR is the test prevalence, given in brackets.
  "CV" is 5-fold stratified cross-validation on the training split (mean ± SD).
- **Splits.** GW: 10,700 grants, 8,560 / 2,140, prevalence 0.269. DRP broad pool: 2,192 records, 1,753 / 439,
  prevalence 0.499. DRP same-agency (SA) pool: 856 records, 684 / 172, prevalence 0.500. All 80/20 stratified,
  seed 42.
- **Noise.** Every DRP test number comes from one split; the SA test set has 172 records (bootstrap CI of the SA
  text-only LR 0.752-0.900). Do not read differences of a few hundredths in a single cell (KNOWN_ISSUES L7).
- **XGBoost.** GW cells that use XGBoost are final under `xgboost==3.2.0` (pinned).

---

## 1. Grant Witness: which terminations and freezes persisted

### 1.1 Data (GW 03)

| Result | Value | Output |
|---|---|---|
| Raw exports per agency (rows / columns) | CDC 542 / 30, EPA 671 / 30, NIH 5,836 / 56, NSF 1,996 / 40, SAMHSA 2,931 / 32 | `gw/gw_table1_raw_by_agency.csv` |
| Sample flow | 11,434 rows of the 4 agencies with abstracts (290 without an abstract) → 734 removed by `drop_duplicates('abstract')` → 10,700 grants (8,560 / 2,140) | `gw/gw_sample_flow.csv` |
| Status flags (positive = terminated or frozen) | Terminated 2,718, Frozen 157; Possibly Reinstated 5,715, Unfrozen 1,104, Possibly Unfrozen 951, Reinstated 55 | `gw/gw_status_counts.csv`, figure `gw_status_by_agency.png` |
| Prevalence by agency | EPA 0.896, NIH 0.210, NSF 0.651, SAMHSA 0.002 (6 positives) | `gw/gw_sample_summary.csv` |
| Abstract length | 398.9 words on average | `gw/gw_text_length_by_agency.csv` |
| Start date missing (NIH) | 85.8% of positives, 39.3% of negatives (why `start_year` is not a feature) | `gw/gw_start_date_missing_by_agency.csv` |
| Agency-specific terms | 'supplement' 88.9% NIH (58.1% of those NIH grants positive); 'agreement' 85.7% EPA (94.7% positive) | `gw/gw_agency_specific_terms.csv`, `gw/gw_term_agency_profile.csv` |

Other outputs: `gw_dataset_composition`, `gw_dataset_coverage`, `gw_missingness_by_group`,
`gw_missingness_by_feature`, `gw_keyword_features_by_agency`, `gw_keyword_features_by_class`, `gw_duke_cluster`,
`gw_embedding_pca_variance`; figures `gw_text_length`, `gw_keyword_features`, `gw_embeddings_pca`,
`gw_embeddings_tsne`.

### 1.2 Models (GW 04)

| Result | Value | Output |
|---|---|---|
| Text-only baselines (CV; test) | Majority 0.269; keyword-risk ratio 0.332 ± 0.011, 0.341; TF-IDF LR 0.808 ± 0.011, 0.837; embeddings LR 0.786 ± 0.013, 0.812 | `gw/gw_text_baselines.csv` (§2) |
| LR refit, TF-IDF / embeddings | text only 0.833 / 0.747; + financial 0.839; + keyword risk 0.833; + institutional (recipient state) 0.902 / 0.842; + text properties 0.833; + all metadata 0.907 / 0.843; metadata only 0.713 | `gw/gw_lr_refit.csv` (§3) |
| Model families, Text+Meta TF-IDF | LightGBM 0.943, XGBoost 0.941, HistGradBoost 0.934, MLP 0.912, LinearSVC 0.899, RandomForest 0.865 | `gw/gw_model_comparison.csv`, `gw_model_comparison_aucpr.csv` (§4) |
| Model families without recipient state, Text+Meta TF-IDF | 0.820 (LinearSVC) to 0.890 (XGBoost) | same |
| Within-agency AUC-PR, mean of six families: Text TF-IDF / Text+Meta TF-IDF (chance) | EPA 0.991 / 0.987 (0.888); NIH 0.446 / 0.748 (0.206); NSF 0.941 / 0.974 (0.642) | `gw/gw_within_agency_aucpr.csv` |
| SHAP group shares, TF-IDF + meta / Emb + meta (%) | text 54.0 / 67.3, institutional 20.8 / 16.9, keyword risk 12.7 / 8.6, text properties 10.0 / 5.4, financial 2.5 / 1.8 | `gw/gw_shap_groups.csv`, figure `gw_shap_groups.png` (§5) |
| Top TF-IDF terms (C=1) | adverse: duke 3.55, supplement 2.65, agreement 2.22, environmental, equity, gender, ...; not adverse: california, services, recovery, mental health, ... | `gw/gw_top_terms.csv` (§6) |

### 1.3 Error analysis (GW 05)

| Result | Value | Output |
|---|---|---|
| Confusion at 0.5, TF-IDF + all metadata | TP 494, FN 81, FP 120, TN 1,445 | `gw/gw_confusion_overall.csv` |
| NIH false negatives: text only / + metadata without state / + all metadata | 130 / 119 / 66 | `gw/gw_per_agency_errors.csv` |
| Agency boilerplate in errors | 'agreement' in 22% of EPA false positives vs 80% of true positives; 'supplement' in 3.8% of NIH false positives | `gw/gw_boilerplate_in_errors.csv` |

Other outputs: `gw_state_effect`, `gw_error_examples`.

### 1.4 Robustness (GW 06)

| Result | Value | Output |
|---|---|---|
| Identity baselines | agency 0.602, recipient state 0.496, institution 0.771 (chance 0.269) | `gw/gw_identity_baselines.csv` |
| Bootstrap 95% CIs | TF-IDF text 0.833 [0.804, 0.860]; + institutional +0.069 [+0.047, +0.092]; + all metadata 0.907 [0.887, 0.926]; LightGBM text + meta 0.943 [0.927, 0.956] | `gw/gw_bootstrap_ci.csv`, figure `gw_bootstrap_ci.png` |
| Random vs grouped CV (shared title or grant id) | TF-IDF text 0.814 → 0.814; text + meta 0.905 → 0.904; embeddings 0.792 → 0.791 | `gw/gw_grouped_split.csv` |
| Leave one agency out, TF-IDF text (prevalence) | NIH 0.312 (0.210); NSF 0.857 (0.651); EPA 0.935 (0.896) | `gw/gw_leave_agency_out.csv` |
| Without the Duke freeze cluster | text only 0.833 → 0.842 (186 Duke grants) | `gw/gw_without_duke.csv`, `gw/gw_duke_cluster.csv` |
| Institution and place names masked (2,987 tokens) | text only 0.819, text + metadata 0.904 | `gw/gw_masked_text.csv` |
| Temporal split (train before 1 May 2025) vs random split of the same records | text 0.707 vs 0.853; text + metadata 0.752 vs 0.919; NIH text 0.278 (NIH prevalence 0.264) | `gw/gw_temporal_split.csv`, `gw_temporal_split_counts.csv` |

---

## 2. DRP data: crawl, positives and pools (05a, 05b)

| Result | Value | Output |
|---|---|---|
| Crawl of 19 Dec 2026 | 2 passes × 524,887 records, drift 0 | `drp/snapshot_crawl_runs.csv`, `MANIFEST.json` |
| Positives relocated in the crawl | 1,130 of 1,313 (identifier 1,083, slug 32, title 15); not relocated 183 (HIFLD 145) | `drp/snapshot_relocation_summary.csv`, `snapshot_relocation_not_found_publishers.csv` |
| Modelling positives | 1,096 (after public-only and dataset-only filters) | `MANIFEST.json` `positives` |
| Funnel | 524,887 → 524,303 datasets → 292,461 public → 291,110 not a positive → 168,071 after near-dedup → 167,978 negative candidates / PU pool | `drp/snapshot_funnel.csv` |
| Broad pool | 1,096 positives + 1,096 negatives (no flagged word, 98.72% federal in both classes) | `drp/snapshot_pool_composition.csv` |
| SA pool (same agency, CDC excluded) | 428 + 428 in 37 agencies; 374 negatives matched per agency and publisher string, 54 topped up; every agency balanced | `MANIFEST.json` `sampling.same_agency`, `drp/snapshot_sa_strata.csv` |
| Feature audit, highest model input (univariate AUC) | broad 0.72 (keyword features), SA 0.59 (`title_length`) | `drp/snapshot_univariate_auc_pools.csv` |
| Embedding check | cosine ≥ 0.9995 against the GPU vectors of the frozen positives | `drp/snapshot_embedding_check.csv` |

Other outputs: `snapshot_catalogue_profile`, `snapshot_feb_overlap`, `snapshot_corrections_evidence`,
`snapshot_univariate_auc_provisional`.

---

## 3. DRP broad pool (06_01; robustness in 09)

| Result | Value | Output |
|---|---|---|
| Text-only baselines (CV; test) | majority 0.499; keyword ratio 0.715 ± 0.015, 0.741; TF-IDF LR-CV 0.991 ± 0.002, 0.990; embeddings LR-CV 0.985 ± 0.005, 0.984 | `drp/broad_text_baselines.csv`, `broad_lr_variants.csv` (§2) |
| LR refit (C=1), TF-IDF / embeddings | text only 0.988 / 0.984; + flagged risk 0.992 / 0.989; + completeness 0.970 / 0.978; + all metadata 0.983 / 0.988; metadata only 0.943 | `drp/broad_refit.csv` (§4) |
| Metadata-only groups | completeness 0.756, flagged terms 0.741, text properties 0.728, engagement 0.660, access level and org type at chance | `drp/broad_metadata_ablation.csv` (§4.1) |
| Tuned family selected by CV (test) | Text TF-IDF MLP 0.989; Metadata RandomForest 0.982; Text+Meta TF-IDF MLP 0.993; Text Emb XGBoost 0.983; Text+Meta Emb MLP 0.991 | `drp/broad_model_comparison.csv`, `broad_best_params.csv`, `broad_optuna_summary.csv` (§5) |
| Without `popularity` | every model within ±0.005 | `drp/broad_popularity_ablation.csv` (§5.1) |
| SHAP group shares, TF-IDF + meta / Emb + meta (%) | text 24.3 / 51.3, flagged terms 28.6 / 22.5, completeness 19.4 / 11.1, text properties 18.5 / 10.8, engagement 9.2 / 4.2, access level 0 / 0 | `drp/broad_shap_group_shares.csv`, figure `drp_broad_shap_groups.png` (§6) |
| Top at-risk terms (C=1) | state, climate, cdc, ... | `drp/broad_top20_tfidf_terms.csv` (§7) |
| Identity baselines | normalised publisher string 0.933, agency key 0.921, raw string 0.936, parent organisation 0.874 (chance 0.499) | `drp/identity_baselines.csv` (09 §2) |
| Bootstrap 95% CI | TF-IDF text 0.988 [0.980, 0.994]; + all metadata −0.004 [−0.012, +0.003]; agency only 0.921 | `drp/bootstrap_ci.csv` (09 §4) |
| Random vs series-grouped CV, TF-IDF text | 0.989 → 0.988 | `drp/grouped_split.csv` (09 §3) |
| Agency-grouped CV, text: unseen / seen | 0.929 / 0.988 | `drp/publisher_grouped_cv.csv` (09 §5) |
| Raw-string-grouped CV, text: all records / string-balanced subset (316 records) | 0.989 → 0.960 / 0.944 → 0.633 | `drp/publisher_string_grouped_cv.csv` (09 §10b) |
| CDC removed from train and test | agency 0.751, text 0.943, text + metadata 0.935 (chance 0.289) | `drp/cdc_removed.csv` (09 §7) |
| Masked publisher and place names (452 tokens) | text 0.985 | `drp/masked_text.csv` (09 §8) |
| Temporal split (rescued before Jun 2025 → Jun-Dec 2025) | text 0.832 (chance 0.230), agency 0.516; without CDC 0.822 (0.201); random split of the same records 0.955 | `drp/temporal_split.csv` (09 §9) |
| Twin-free test records (290), text | 0.969 (chance 0.455) | `drp/twin_free_test.csv` (09 §10b) |

Other outputs: `broad_univariate_auc`, `broad_flag_rates`, `broad_metadata_coefficients`, `corrected_pool_refit`,
`corrected_pool_summary` (09 §10: the canonical refit and identity baselines), `series_unseen_test`.

---

## 4. DRP same-agency pool (06_02)

The SA pool has no CDC record (DECISIONS 3.2).

| Result | Value | Output |
|---|---|---|
| Text-only baselines (CV; test) | majority 0.500; keyword ratio 0.487 ± 0.007, 0.515; TF-IDF LR-CV (C=5) 0.868 ± 0.052, 0.857; embeddings LR-CV (C=10) 0.853 ± 0.011, 0.878 | `drp/sa_text_baselines.csv`, `sa_lr_variants.csv` (§2) |
| Identity baselines | normalised publisher string 0.473, agency key 0.422, raw string 0.482, parent organisation 0.443 (chance 0.500) | `drp/sa_identity_baselines.csv` (§2.2), `identity_baselines.csv` |
| Feature screening | highest univariate AUC `title_length` 0.586, `popularity` 0.582; all others ≤ 0.521 | `drp/sa_univariate_auc.csv`, `sa_flag_rates.csv` (§1.2) |
| Metadata coefficients (C=0.5) | largest: popularity +0.63, total flagged terms +0.54, has flagged word +0.39, flagged ratio −0.58, NYT terms −0.46 | `drp/sa_metadata_coefficients.csv` (§3) |
| LR refit (C=1), TF-IDF / embeddings | text only 0.830 / 0.849 (CV 0.863 ± 0.039 / 0.836 ± 0.020); + flagged risk 0.822 / 0.848; + text properties 0.817 / 0.839; + engagement 0.787 / 0.800; + completeness 0.839 / 0.831; + all metadata 0.769 / 0.770; metadata only 0.572 | `drp/sa_refit.csv` (§4) |
| Metadata-only groups | flagged terms 0.587, all metadata 0.572, text properties 0.524, engagement 0.517, completeness 0.484 | `drp/sa_metadata_ablation.csv` (§4.1) |
| LR without `popularity` | TF-IDF text + all metadata 0.769 → 0.822; + engagement 0.787 → 0.832; embeddings + all metadata 0.770 → 0.793 | `drp/sa_popularity_ablation.csv` (§4.3) |
| Tuned families, test AUC-PR (CV) | see table below | `drp/sa_model_comparison.csv`, `sa_best_params.csv`, `sa_optuna_summary.csv` (§5) |
| Tuned families without `popularity` | change −0.024 (XGBoost metadata only) to +0.023 (MLP Text+Meta Emb) | `drp/sa_popularity_ablation.csv` (§5.3) |
| SHAP group shares, TF-IDF + meta / Emb + meta (%) | text 45.1 / 64.1, flagged terms 35.2 / 18.9, text properties 10.0 / 8.7, completeness 5.2 / 6.1, engagement 4.5 / 2.2, org type 0.2 / 0.1; training-mean background: text 43.3 / 64.2 | `drp/sa_shap_group_shares.csv`, figure `drp_sa_shap_groups.png` (§6) |
| Top at-risk terms (C=1) | ncvas state, ncvas, state summary, influenza, avian, state, fy2023 | `drp/sa_top20_tfidf_terms.csv`, `sa_table6_terms_check.csv` (§7) |

**Tuned model families** (15 Optuna trials per family and condition; test AUC-PR / CV AUC-PR;
`sa_model_comparison.csv`):

| Family | Text TF-IDF | Metadata | Text+Meta TF-IDF | Text Emb | Text+Meta Emb |
|---|---|---|---|---|---|
| LightGBM | 0.802 / 0.891 | 0.794 / 0.792 | 0.811 / 0.908 | 0.899 / 0.871 | 0.895 / 0.877 |
| LinearSVC | 0.816 / 0.886 | 0.573 / 0.602 | 0.812 / 0.886 | 0.873 / 0.857 | 0.863 / 0.843 |
| XGBoost | 0.808 / 0.875 | 0.823 / 0.809 | 0.816 / 0.898 | 0.890 / 0.870 | 0.895 / 0.871 |
| HistGradBoost | 0.809 / 0.889 | 0.795 / 0.799 | 0.812 / 0.910 | 0.886 / 0.867 | 0.905 / 0.874 |
| MLP | 0.847 / 0.869 | 0.643 / 0.722 | 0.852 / 0.865 | 0.875 / 0.860 | 0.870 / 0.865 |
| RandomForest | 0.814 / 0.882 | 0.825 / 0.826 | 0.815 / 0.889 | 0.860 / 0.857 | 0.874 / 0.858 |

Selected by CV: Text TF-IDF LightGBM 0.802; Metadata RandomForest 0.825; Text+Meta TF-IDF HistGradBoost 0.812; Text Emb
LightGBM 0.899; Text+Meta Emb LightGBM 0.895. Tree models get signal from metadata alone (RandomForest 0.825) that
logistic regression does not (0.572).

### 4.1 Error analysis (07)

| Result | Value | Output |
|---|---|---|
| Models at threshold 0.5: AUC-PR, TP / FN / FP / TN | TF-IDF 0.830, 56 / 30 / 13 / 73; embeddings 0.849, 64 / 22 / 16 / 70; TF-IDF + meta 0.769, 64 / 22 / 19 / 67 | `drp/sa_error_baselines.csv` (§2) |
| Priors | agency 0.422; normalised publisher string 0.473; raw string 0.482; flagged ratio 0.515 | same |
| Outcome profile, TF-IDF + meta | 82% of false negatives have no risk vocabulary (56% of true positives); median description 56 words; 21% of false positives carry surveillance vocabulary (1% of true negatives) | `drp/sa_error_outcome_profile.csv`, figure `drp_sa_error_profile.png` (§3) |
| Error rate by publisher, TF-IDF + meta | VA 12.7%, USGS 9.8%, CMS OEDA 36.8%, AmeriCorps 30.8%, other 43.2% | `drp/sa_error_by_publisher.csv`, figure `drp_sa_error_by_publisher.png` (§4) |
| Errors shared by all three text models | 10 false negatives (CMS OEDA dated lists, SEDAC, a census shape file, ...), 8 false positives (3 NCVAS State Summaries FY2021, 2 NFIP layers, 2 AmeriCorps CEV releases, the American Time Use Survey) | `drp/sa_error_consistent.csv` (§5) |

Other outputs: `sa_error_keyword_cv`, `sa_error_records`, `sa_error_top_terms`, `sa_error_class_terms`.

### 4.2 Robustness (09)

| Result | Value | Output |
|---|---|---|
| Bootstrap 95% CI | TF-IDF text 0.830 [0.752, 0.900]; + all metadata −0.061 [−0.125, +0.019]; agency only 0.422, difference −0.408 [−0.477, −0.331] | `drp/bootstrap_ci.csv`, figure `drp_bootstrap_ci.png` (§4) |
| Random vs series-grouped CV | TF-IDF text 0.871 → 0.822; text + meta 0.830 → 0.782; embeddings 0.842 → 0.771 | `drp/grouped_split.csv` (§3) |
| Test records of series unseen in training (156), text | 0.730; training purged of test series 0.775 | `drp/series_unseen_test.csv` (§3) |
| Agency-grouped CV, text: unseen / seen; within publisher | 0.507 / 0.860; within publisher 0.582 / 0.844 (chance 0.500) | `drp/publisher_grouped_cv.csv` (§5) |
| Leave one agency out, text: unseen / seen | AmeriCorps 0.693 / 0.738; VA 0.438 / 0.919; CMS OEDA 0.598 / 0.868; USGS 0.537 / 0.987 (agency prior 0.500) | `drp/leave_one_publisher_out.csv` (§6) |
| Masked publisher and place names (171 tokens), text | 0.847 | `drp/masked_text.csv` (§8) |
| Temporal split (429 / 302 records, chance 0.414) vs random split of the same records | text 0.753 vs 0.817; text + meta 0.571 vs 0.780; agency 0.363 vs 0.439 | `drp/temporal_split.csv` (§9) |
| Raw-string-grouped CV (62 strings), text / text + meta | 0.871 → 0.694 / 0.830 → 0.616 | `drp/publisher_string_grouped_cv.csv` (§10b) |
| String-balanced subset (738 records, 49 strings), text / text + meta | 0.859 → 0.573 / 0.813 → 0.547 (chance 0.5) | same |
| Twin-free test records (141 of 172), text | 0.788 (chance 0.504); test records with a training twin 0.946; training purged of twins 0.796 | `drp/twin_free_test.csv` (§10b) |

---

## 5. DRP PU learning (08)

| Result | Value | Output |
|---|---|---|
| Pool, positives, bags | 167,978 unlabeled records; 1,096 positives (887 training / 209 held out by dataset series); 155 bags (first stable checkpoint of the TF-IDF diagnostic) | `drp/pu_summary.csv`, `pu_convergence.csv`, figure `drp_pu_convergence.png` |
| Held-out positives | mean 0.906, median 0.992; 91.9% above 0.60; 11 below 0.35 | `drp/pu_summary.csv`, `pu_holdout_scores.csv`, figure `drp_pu_holdout_hist.png` |
| By group | CDC 143 positives, 100% above 0.60 (mean 0.987); non-CDC 66, 74.2% (mean 0.732) | `drp/pu_summary.csv` |
| Random 80/20 split (comparison) | 88.6% above 0.60 (220 held out); 82.9% for the 146 without a series sibling in training | `drp/pu_summary.csv`, `pu_holdout_split_comparison.csv` |
| Tiers | High (> 0.60) 6,337 (3.8%), Medium 6,218, Low 155,423; 4,688 ≥ 0.70, 3,147 ≥ 0.80 | `drp/pu_tier_counts.csv`, figure `drp_pu_tiers.png` |
| Candidates | top 100: 85 federal, 11 state, 4 city; High tier 78.4% federal, 82 agencies | `drp/pu_top_candidates.csv`, `pu_high_tier_agencies.csv` |
| Records related to a positive (93) | mean 0.786; 79.6% above 0.60 | `drp/pu_related_scores.csv` |

---

## Appendix A. Comparison with the February 2026 analysis

`results/data_rescue_project/snapshot_comparison.csv` (`make snapshot-comparison`, `scripts/make_snapshot_comparison.py`)
puts the data, pool, baseline, refit, tuned-family, SHAP, robustness, error-analysis and PU metrics of the February
2026 analysis (`results/data_rescue_project_2026-02/`) and of this analysis side by side, with the source CSV of each
row. The 2026-02 PU values are constants from the original saved run, which cannot be repeated offline. The
per-notebook comparisons are `broad_snapshot_comparison.csv` (06_01), `sa_snapshot_comparison.csv` (06_02) and
`robustness_snapshot_comparison.csv` (09).

The two SA pools are different designs (February: CDC included, 1,313 / 1,201, negatives drawn from the positives'
publishers; this analysis: CDC excluded, matched per agency and publisher string, 428 / 428), so their SA rows are
not like for like. The closest SA comparison is the February SA pool with CDC removed (`cdc_removed.csv`), given as
the "SA without CDC" rows.

Selected rows (test AUC-PR):

| Metric | Pool | February 2026 | This analysis |
|---|---|---|---|
| Positives / negatives | broad | 1,313 / 1,313 | 1,096 / 1,096 |
| Positives / negatives | SA | 1,313 / 1,201 | 428 / 428 |
| Negatives not public | broad | 59.3% | 0% |
| LR TF-IDF text only [95% CI] | broad | 0.975 [0.940, 0.997] | 0.988 [0.980, 0.994] |
| LR TF-IDF text only [95% CI] | SA | 0.915 [0.884, 0.942] | 0.830 [0.752, 0.900] |
| LR TF-IDF text only, SA without CDC (chance) | SA | 0.805 (0.354) | 0.830 (0.500) |
| LR metadata only | broad / SA | 0.967 / 0.718 | 0.943 / 0.572 |
| Publisher prior: February raw string / normalised string | broad / SA | 0.963 / 0.718 | 0.933 / 0.473 |
| SHAP share of embeddings (Emb + meta) | broad / SA | 49.4% / 69.2% | 51.3% / 64.1% |
| SHAP share of access level (TF-IDF + meta) | broad | 14.5% | 0% |
| Agency-grouped CV, text, unseen agencies | SA | 0.630 | 0.507 |
| PU holdout share > 0.60 | - | 93.5% (random split) | 91.9% (series-grouped) |
| PU High tier | - | 8,594 of 268,100 (3.2%) | 6,337 of 167,978 (3.8%) |

---

## Appendix B. The February 2026 analysis

The February 2026 analysis is the first manuscript and its repository. Its DRP results are re-run with
`PSAR_DRP_SNAPSHOT=2026-02` (`make drp SNAPSHOT=2026-02`, scratch copies of the notebooks in
`build/notebooks/2026-02/`) into `results/data_rescue_project_2026-02/` (written `drp26/` below) and
`results/figures/2026-02/`; they are committed and byte-identical to what the code produces. Its GW results come from
the complete-case sample, rebuilt by `grant_witness/07_original_sample_check` (`gw/original_sample_*.csv`).
`drp26/sa_popularity_ablation.csv` and `drp26/series_unseen_test.csv` are supplementary outputs, not manuscript items.
The PU section of the manuscript (holdout mean 0.931 / median 0.991 in the original output; 8,594 High of 268,100;
93.5%) cannot be re-run offline (KNOWN_ISSUES F3.6); in that mode 08 writes `*_SMOKE` files only.

**Status labels:** *exact* (to every printed digit, or within 0.0005); *within X* (largest absolute difference X);
*changed* (the code gives a different value; reason in KNOWN_ISSUES part 2); *no producer* (no original code; regenerated
from a defined model); *upstream* (produced by an upstream notebook, not executed by default); *not offline*.

| Manuscript item | Produced by | Output | Status |
|---|---|---|---|
| Table 1 (GW observations per agency) | GW 03 §1 | `gw/gw_table1_raw_by_agency.csv` | exact |
| §3.1.2 DRP counts: 2,713 DOIs, 2,539 entries, 1,545 matches (971 exact + 574 non-exact), 1,313 positives | DRP 01, DRP 02 (upstream) | `00_data/drp_withdoi.csv`, `02_01_all_matches_checked.xlsx`, `02_03_drp_in_dgf_formodeling.parquet` | upstream, exact; "2,972 datasets" changed (2,958 projects in the committed scrape) |
| Figure 1 (DRP positive set), Figure 2 (PU pipeline) | hand-drawn | `data_rescue_project/00_figures/drp_preprocessing_*.png` (Figure 2 has no file) | not code-generated |
| Broad pool "99% federal" | DRP 05; 09 §10 | `drp26/corrected_pool_*.csv` | changed: 100% federal (F1.13); ≤ 0.0056 effect |
| Table 3, GW columns | GW 07 §4 | `gw/original_sample_model_comparison.csv`, `original_sample_table3_comparison.csv` | 35 of 36 cells within 0.01 (HistGB TF-IDF text 0.019) |
| Table 3, DRP columns; Tables 18, 20 | 06_01 §5, 06_02 §5 | `drp26/broad_model_comparison.csv`, `sa_model_comparison.csv` | within 0.0051 (broad), 0.0068 (SA) |
| Table 4 / App. H (text-only baselines) | GW 04 §2; 06_01 §2; 06_02 §2 | `gw/gw_text_baselines.csv`; `drp26/*_text_baselines.csv` | exact (penalty labels: F1.10) |
| Figure 3 (GW SHAP) | GW 07 §5 | `gw/original_sample_shap_groups.csv` | within 0.5 pp (46.0 vs 46.5) |
| GW LR refit (§4.1 "Table 3", Table 13) | GW 07 §3 | `gw/original_sample_lr_refit*.csv` | within 0.0044; Emb "Metadata" row is a no-state model (F1.11) |
| GW top terms ("Table 4" in §4.1) | GW 04 §6 | `gw/gw_top_terms.csv` | no producer; 17 of 20 terms (F1.20) |
| §4.1 NIH false negatives 1 → 24 | GW 07 §5 | `gw/original_sample_per_agency.csv` | changed: 2 → 24 (F1.6) |
| Figure 4, broad TF-IDF panel | 06_01 §6 | `drp26/broad_shap_group_shares.csv` | within 0.3 pp |
| Figure 4, broad embeddings panel (95.8%) | 06_01 §6 | same | changed: 49.4% (bug, F1.1) |
| Figure 4, SA panels | 06_02 §6 | `drp26/sa_shap_group_shares.csv` | TF-IDF within the background spread (text 48.5 vs 48.1); embeddings 94.6 reproduced, 69.2 with the same metadata (F1.2) |
| Table 5, Table 14 (DRP LR refit) | 06_01 §4, 06_02 §4 | `drp26/broad_refit.csv`, `sa_refit.csv` | broad within 0.0006; SA exact |
| Table 6 (DRP top terms) | 06_01 §7, 06_02 §7 | `drp26/*_top20_tfidf_terms.csv`, `sa_table6_terms_check.csv` | no producer (F1.4) |
| §4.2 error profile; flagged ratio 0.563 | DRP 07 | `drp26/sa_error_*.csv` | flagged ratio exact; profile supported with qualification |
| §4.3 PU; Figure 5 | DRP 08 | `drp26/pu_*_SMOKE.csv` | not offline (F3.6); mean / median 0.937 / 0.993 not in any output (F1.15) |
| §5.2 "more keywords → higher scores" | 06_01 §1.2, §3 | `drp26/broad_univariate_auc.csv`, `broad_metadata_coefficients.csv` | not supported (F1.8) |
| Tables 16, 17, 19, 21 (best hyperparameters) | stored searches | `config/gw_optuna_best_params.json`, `config/drp_{broad,sa}_optuna_best_params.json`, `drp26/*_best_params.csv` | copied from the original outputs; 383 of 384 values match (F1.18) |
| Revision tables (identity baselines, grouped CV, bootstrap, unseen publishers, without Duke, masked names, temporal, CDC / leave-one-out) | GW 06, DRP 09 | `gw/gw_*.csv` (corrected sample); `drp26/identity_baselines.csv`, `grouped_split.csv`, `bootstrap_ci.csv`, `publisher_grouped_cv.csv`, `masked_text.csv`, `cdc_removed.csv`, `leave_one_publisher_out.csv`, `temporal_split.csv` | DRP exact against `general/revision/results/` (the bootstrap replays the revision's shared RNG stream); GW grouped CV within 0.001 (deterministic groups) |
