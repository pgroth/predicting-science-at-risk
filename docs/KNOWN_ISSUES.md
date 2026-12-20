# Known issues

This file has two parts:

- **Part 1: limitations of this analysis**, the Grant Witness (GW) corrected-sample analysis and the Data Rescue
  Project (DRP) analysis on the December 2026 crawl. These should be stated wherever the results are reported.
- **Part 2: problems found in the February 2026 analysis** (the first manuscript and its code and data): statements
  that the code does not support, bugs that were fixed, and problems of the February data.

A table at the end maps the item ids used in earlier versions of this file (a1-a25, b1-b19, c1-c10, d1-d22) to the
items below. Paths to CSVs are relative to `results/`; `drp/` is `results/data_rescue_project/` and `gw/` is
`results/grant_witness/`. "GW nn" means `grant_witness/nn_*.ipynb` and "DRP nn" `data_rescue_project/nn_*.ipynb`.
The reasoning behind each choice is in [DECISIONS.md](DECISIONS.md) and the results in [RESULTS.md](RESULTS.md).

## Part 1: Limitations of this analysis

**Summary of what to state with the DRP results.**
- The same-agency (SA) pool excludes CDC (L1).
- The positives are the rescued datasets still listed on data.gov in December 2026 (L2), with December text (L3).
- SA text ranks records well within a publisher it has seen and close to chance on one it has not (L5).
- Every test number comes from one split; SA has 172 test records (L7).
- The tuned models' CV scores are slightly optimistic (L8).
- The PU learner's recall is measured, its precision is not (L6).

### DRP

**L1. The same-agency pool excludes CDC.** The SA pool is defined without CDC records (DECISIONS 3.2): 428 positives
and 428 negatives in 37 agencies (`MANIFEST.json` `sampling.same_agency`). 668 of the 1,096 rescued datasets in the
analysis are CDC records, so the SA results describe rescue within the other agencies (VA 127 positives, USGS 97,
CMS OEDA 44, AmeriCorps 39, FEMA 25, ...; `snapshot_sa_strata.csv`). CDC is analysed only in the broad pool (where
removing CDC from training and test gives text-only LR 0.943 against a prevalence of 0.289; `cdc_removed.csv`) and
in the PU learning (L6). The SA pool is small: 684 training and 172 test records.

**L2. Survivor bias.** Of the 1,313 frozen positives, 183 are not relocated in the December 2026 crawl, 173 of them
because no record with their identifier, slug or title is left (`positives_relocation.csv`): HIFLD (DHS) 145, CDC 10,
VA 6, FHFA 6, BTS 3, HUD 3, others ≤ 2 (`snapshot_relocation_not_found_publishers.csv`). The whole HIFLD collection
has left data.gov. The results therefore describe rescued datasets that survived on data.gov. One "not found" HUD
LIHTC positive exists under an ArcGIS-URL identifier that none of the keys matches.

**L3. Post-event edits in the positive text.** Positive text and metadata come from the December record (C7), so
edits made after the rescue are in it. The known label-specific edit, the Executive Order 14168 notice, is stripped
from every record (22 positives, 2 PU records; `MANIFEST.json` `text_cleaning`). Other edits (for example scrubbed
wording such as "age/gender" → "age/sex") cannot be undone. `positives_relocated.parquet` keeps the unstripped text;
any new code that reads it must strip the notice (`psar.catalog.strip_agency_boilerplate`), as 05b and 08 do.
`dcat_modified` reflects post-event edits and is not a model input.

**L4. The broad pool is close to separable by construction.** Broad negatives contain no flagged word, so the keyword
features reach a univariate AUC of 0.72 (`snapshot_univariate_auc_pools.csv`), and identity is a strong prior: the
normalised publisher string alone gives test AUC-PR 0.933, the agency key 0.921 (`identity_baselines.csv`). Read
broad-pool scores (text-only TF-IDF LR 0.988) as an upper bound, not as rescue prediction.

**L5. SA text generalises within a publisher, not across.** On the SA pool:
- CV grouped by raw publisher string: text-only TF-IDF LR 0.871 (random folds) → 0.694 (grouped); on a subset with
  as many rescued as non-rescued records per string (738 records, 49 strings) 0.859 → 0.573, against a chance level
  of 0.5 (`publisher_string_grouped_cv.csv`).
- CV grouped by agency: 0.507 on unseen agencies against 0.860 on seen ones (`publisher_grouped_cv.csv`).
- Leave one agency out: VA 0.438 unseen against 0.919 seen, USGS 0.537 against 0.987, CMS OEDA 0.598 against 0.868,
  AmeriCorps 0.693 against 0.738; chance 0.5 (`leave_one_publisher_out.csv`).
- The VA "NCVAS State Summary" series is in both classes (stratum 29 positives / 10 negatives;
  `snapshot_sa_strata.csv`); "ncvas state", "ncvas" and "state summary" are the top at-risk TF-IDF terms
  (`sa_top20_tfidf_terms.csv`), and three NCVAS State Summaries are among the false positives shared by all three
  text models (`sa_error_consistent.csv`).

A model applied to a publisher it has not seen should be expected to rank close to chance.

**L6. PU learning: recall is measured, precision is not.** The holdout measures how many held-out rescued datasets
reach the High tier, not how many High-tier records are really at risk; the PU pool has no labelled negatives, so the
precision of the 6,337 High-tier records is unknown. The holdout is dominated by CDC: 143 of the 209 held-out
positives are CDC, and all of them score above 0.60; the 66 non-CDC positives reach 74.2% (`pu_summary.csv`). Quote
the non-CDC share next to the headline 91.9%. The top 100 candidates are 85% federal and the High tier 78.4% federal.

**L7. One test split; small SA test set.** Every test number comes from one stratified 80/20 split (seed 42): 439
test records in the broad pool, 172 in the SA pool. The 95% bootstrap interval of the SA text-only LR is 0.752-0.900
(`bootstrap_ci.csv`). On this split the tuned SA TF-IDF families score 0.07-0.10 below their CV means (the MLP
0.01-0.02) and the embedding families 0.00-0.03 above them (`sa_model_comparison.csv`). Report CV means or bootstrap intervals with
any comparison, and do not interpret differences of a few hundredths in single cells.

**L8. The tuned CV scores are slightly optimistic.** `psar.drp.table3_matrices` fits the TF-IDF vocabulary and IDF
weights (and the metadata scaler) on the whole training split; the Optuna objective and the `cv_aucpr` of the model
comparison then cross-validate on these fixed matrices, so each validation fold contributed to the vocabulary it is
scored with. The fit is unsupervised, the test split is never involved and the test numbers are unaffected; only the
CV numbers, the tuning and the CV-based family selection are affected. The LR baselines and refits of 06 / 09 use
`drp_pipe`, which fits TF-IDF inside each fold. Fixing it needs the search to take raw text and a re-tune of both
pools.

**L9. Near-duplicates across the split.** The frozen positive list is not de-duplicated, but the negatives come
from the de-duplicated pool, so a near twin in training can itself be a label signal. A test record has a training
*text twin* if its TF-IDF cosine to some training record is at least 0.9 (09 §10b, `twin_free_test.csv`):

| Pool | Test records with a twin | Text LR: all / twin-free (chance) / with a twin | Training purged of twins: all / twin-free |
|---|---|---|---|
| Broad | 149 of 439 | 0.988 / 0.969 (0.455) / 1.000 | 0.985 / 0.969 |
| SA | 31 of 172 | 0.830 / 0.788 (0.504) / 0.946 | 0.776 / 0.796 |

Series-grouped CV costs 0.049 in SA and 0.001 in broad (`grouped_split.csv`); SA test records of series unseen in
training score 0.730 (156 records; 0.775 with training purged of every test series; `series_unseen_test.csv`). Both
checks vary with the seed and the TF-IDF settings; quote them as approximate. Template duplicates survive the
near-dedup because their titles differ (identical TAMU ADCP descriptions and TIGER/Line groups among the broad
negatives; identical VA State Summary descriptions among the positives).

**L10. Residual records in the broad negatives and the PU pool.**
- 10 broad negatives are NCHS ftp.cdc.gov single-file catalogue entries (titles such as "Table112", "Nat1969",
  "mort2016us"; `05_broad.parquet`), a record type no positive has. The SA pool has none.
- One broad training negative, "SARS-CoV-2 wastewater dataset/API" (identifier
  `https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-SARS-CoV-2/j9g8-acpt`), is the same
  Socrata dataset as the positive "CDC Wastewater Data for SARS-CoV-2" (`https://data.cdc.gov/api/views/j9g8-acpt`).
  The URL forms and titles differ, so the identifier, slug, title and series checks miss it. The PU pool holds 5 such
  records, one for each CDC wastewater positive (SARS-CoV-2, influenza A, H5, Mpox, RSV), not flagged as related.
  A fix is a 05b rule that excludes records sharing a Socrata 4×4 id with a positive in any URL form.
- The `same_collection_as_positive` flag misses 2 parent records of positive children (NCSES-NTEWS, NCSES-GSS;
  neither is in a pool).
- The series key (`psar.drp.series_key`) removes the year of an ISO date but keeps month and day, so CMS dated
  releases ("Pending Initial Logging and Tracking Physicians : 2026-09-25") of one dataset get different series keys.
  Older releases of 44 rescued CMS datasets are therefore not excluded as same-series records. The SA pool has
  8 such mixed groups (25 records, 8 rescued), the broad pool 3 (15 records, 3 rescued), and the PU pool 965 records
  (19 flagged as related). In the SA pool these near-identical cross-label records can only lower the scores.
- The PU pool holds 1,028 NCHS ftp.cdc.gov single-file entries. In an approximate re-scoring (12 bags, critic
  check, not a pipeline output) about 18% of them scored above 0.60. Together with the CMS releases above, they
  make up roughly 7% of the High tier.

**L11. Columns that separate the classes but are not model inputs.** Harvest artefacts and other non-inputs:
broad `n_themes` 0.75, `has_spatial` 0.75, `has_issued` 0.71, `has_temporal_info` 0.70; SA `modified_year` 0.61,
`has_download` 0.60 (univariate AUC, `snapshot_univariate_auc_pools.csv`). They are excluded from the models
(`HARVEST_ARTEFACT_COLS` is asserted); an analysis that uses "all columns" would pick them up.

**L12. The temporal split is approximate.** It uses the DRP tracker's last-modified date as the rescue date,
excludes a January 2026 bulk edit (1,237 tracker entries; 09 §9 output) and tracker titles without a match, and keeps
the positives it can date: SA 429 training / 302 test records (`temporal_split.csv`). In the broad pool it is also
confounded with CDC: no training-period positive is CDC against 16.7% of the test positives; without CDC the broad
text score is 0.822 (temporal) against 0.832 with CDC.

**L13. Determinism and library versions.**
- Re-tuned parameters are reproducible for a given machine and library set, not across machines. The SA search ran
  4 trials at a time in threads (`trial_n_jobs=4`), so the search itself is not bit-reproducible; refitting the stored
  parameters is.
- The liblinear L1 variants in `sa_lr_variants.csv` have no `random_state` and move by up to about 1e-3 between runs
  (none is in the Table 4 selection).
- The build is deterministic on one machine (two 05b runs gave byte-identical files, embeddings included); MPS / CUDA
  embeddings can differ in the last float32 digits elsewhere.
- `xgboost==3.2.0` and scikit-learn < 1.11 are required (DECISIONS 8.2).

**L14. Outputs to read with care.**
- The popularity ablation reuses parameters tuned with popularity. `sa_popularity_ablation.csv` lists the
  metadata-only LR row twice (TF-IDF and embeddings).
- `broad_shap_group_shares.csv` keeps an `emb_meta_pct_original_bug` column for schema compatibility; it re-creates a
  bug of the February code and has no meaning for this analysis.
- `sa_table6_terms_check.csv` has `paper_*` columns: it checks the term list of the first manuscript on this pool.

**L15. Cost of tuning.** With 15 trials per family and condition the SA search took 152.4 min of wall time on a
loaded 10-core laptop (06_02 about 3.2 h in total, notebook output); the two HistGradBoost embedding studies took
120 and 126 min (`sa_optuna_summary.csv`, Python GIL contention between trial threads). The broad search (30 trials)
took 1,167 study-minutes (`broad_optuna_summary.csv`). Later runs refit the stored parameters (about 1 h per
notebook).

**L16. The snapshot folder must be shipped with the repository.** The analysis notebooks need
`data_rescue_project/00_data/snapshots/2026-12/` (86 MB). It must be committed (or distributed with a release)
for the DRP analysis to run offline; check `git status` before publishing. The crawl database (859 MB) is not
committed; its sha256 is in `MANIFEST.json`.

### Grant Witness

**L17. Within-agency performance is much lower than pooled performance.** Pooled test AUC-PR mixes agencies with very
different prevalences (EPA 0.888, NIH 0.206, NSF 0.642 in the test set). Within NIH, text-only TF-IDF gives 0.446
(`gw/gw_within_agency_aucpr.csv`); trained on the other agencies and tested on NIH it gives 0.312
(`gw/gw_leave_agency_out.csv`).

**L18. Labels.** Every grant in Grant Witness was subject to an intervention. The negatives are grants whose
termination or freeze was reversed; the models predict which interventions persisted, not which grants were
targeted.

**L19. Small and fragile subsets.** SAMHSA has one positive in the test set, so per-agency results omit it. In the
temporal split (train before 1 May 2025) the NIH test prevalence is 0.264, and NIH text-only reaches 0.278
(`gw/gw_temporal_split.csv`).

**L20. Frozen inputs.** The keyword-risk columns come from an older case-sensitive counter (DECISIONS 7.4); the raw
CSVs are read as latin1 and the embeddings were computed on that text (7.3); embeddings line up with the 01 CSVs by
row order only (`grant_id` has 26 duplicates).

### Both studies: what cannot be reproduced offline

**L21. Upstream data collection.**
- GW raw CSVs: manual downloads from grant-witness.us, no recorded date or checksum. The committed copies are the
  snapshot.
- DRP portal scrape: the original was unpinned (DRP 01 now records the commit); DataCite responses were not cached.
- The LLM-assisted match check (Claude Opus 4.6) and the 20% manual check are frozen in
  `02_01_all_matches_checked.xlsx`, with no log of prompts or outputs.
- Embeddings of the frozen positives and of GW were computed on GPUs (fp16) without a pinned model revision; a re-run
  gives slightly different vectors. The committed parquets are canonical.
- A new data.gov crawl is a new snapshot (DATA_CREATION.md section 6).

---

## Part 2: Problems found in the February 2026 analysis

The February 2026 analysis is the first manuscript with its repository: DRP results on the February 2026 catalogue
dump (`PSAR_DRP_SNAPSHOT=2026-02`, results in `data_rescue_project_2026-02/`) and GW results on a complete-case sample
(reproduced by GW 07). This analysis adopts its approach with the changes listed in
[DECISIONS.md section 10](DECISIONS.md#10-relation-to-the-february-2026-analysis). The problems below were found
while rebuilding it; DRP CSVs cited here are in `data_rescue_project_2026-02/`.

### F1. Statements in the first manuscript that are not supported or that change

**Substantive.**

- **F1.1 Figure 4, broad pool, embeddings: "95.8%".** A bug: original cell 127 of 06_01 reused the TF-IDF model's
  SHAP values and a stale preprocessor. Corrected on the February data: embeddings 49.4%, flagged terms 20.5%,
  access level 10.3%, engagement 8.0%, text properties 6.7%, completeness 5.2%
  (`broad_shap_group_shares.csv`; the bug is re-created in `emb_meta_pct_original_bug` = 95.79).
- **F1.2 Figure 4, same-agency pool, embeddings: 94.6%.** Reproduced exactly, but the embedding model had a reduced
  metadata set (no flagged-term or text-property features) while the TF-IDF panel used all metadata. With the same
  metadata for both: 69.2% (`sa_shap_group_shares.csv`).
- **F1.3 GW sample: "the final dataset is 11,434 rows (missing abstracts removed)".** 11,434 is the count before
  de-duplication and still includes 290 rows with no abstract; the models of the February analysis used a
  complete-case sample of 5,761 / 1,431 rows with **no EPA grant**: a date-parsing bug dropped all 616 EPA grants,
  plus 2,852 NIH, 39 SAMHSA and 1 NSF row (`gw/original_sample_dropped_rows.csv`). Start date is missing for 85.8% of
  NIH positives and 39.3% of NIH negatives, so the sample was selected on the outcome.
- **F1.4 Table 6 (DRP top-20 terms, climate 9.562, veterans 7.321, ...).** No code produced it. Regenerated with
  C=1 on the February data: 9 of the 20 terms in the broad pool (top coefficient 2.11), 8 of 20 in the SA pool, where
  "veterans" and "housing" have negative coefficients.
- **F1.5 GW claims that hold only on the complete-case sample.** "Best ... > 0.98 AUC-PR" (corrected sample: 0.943,
  LightGBM Text+Meta TF-IDF) and "all models except RandomForest > 0.97 once institutional metadata is included"
  (corrected: 0.865 to 0.943). The LR refit falls from 0.8955 to 0.8329 (TF-IDF text) and from 0.9734 to 0.9073 (+ all
  metadata) (`gw/original_sample_lr_refit_comparison.csv`, `gw/gw_lr_refit.csv`).
- **F1.6 "Removing org_state increases NIH false negatives from 1 to 24".** The complete-case sample gives 2 → 24
  (`gw/original_sample_per_agency.csv`); the "1" came from a stale run. Corrected sample: 66 → 119
  (`gw/gw_per_agency_errors.csv`).
- **F1.7 "False positives frequently contain agency-specific boilerplate".** Weak on the corrected sample: 'agreement'
  is in 22% of EPA false positives against 80% of true positives; 'supplement' in 3.8% of NIH false positives
  (`gw/gw_boilerplate_in_errors.csv`).
- **F1.8 "Datasets with more keywords were consistently assigned higher vulnerability scores".** Not supported:
  rescued records have fewer catalogue keywords than broad negatives (mean 7.37 vs 19.70; LR coefficient −1.60), and
  the SA difference is negligible (`broad_univariate_auc.csv`, `broad_metadata_coefficients.csv`).
- **F1.9 Term statistics.** "Supplement ... NIH 65%" is 58.1% (`gw/gw_agency_specific_terms.csv`); the third SHAP
  group of the corrected sample is keyword risk, not text properties.

**Labels, descriptions and methods text.**

- **F1.10 "L1" penalty labels (App. H).** "GW Embeddings C=2 L1" and "DRP Broad TF-IDF C=50 L1" were L2 models: the
  original passed `l1_ratio=1.0` with the default `penalty='l2'`, which the scikit-learn of the time ignored.
- **F1.11 Table 13, Emb "Metadata" row (0.6975).** A metadata model without org_state (the original redefined
  `ablation_runs`); GW 07 reproduces it as an extra row.
- **F1.12 Exclusion of positives from the negatives "by normalised title".** The code excludes a record if its title,
  identifier or slug matches a positive (983 records); the near-dedup step (514,352 → 269,083) is not described.
- **F1.13 Broad pool "99% federal, 1% non-federal".** The committed pool is 100% federal (cell 24 of DRP 05 read the
  federal file twice; 14 duplicated identifiers). Rebuilt with the intended 1%, the refit cells move by at most
  0.0056 (`corrected_pool_refit.csv`).
- **F1.14 "Ranked by a composite of PU score and embedding centroid similarity"; "a same-agency PU pool".** The
  original code ranked by PU score only and had no same-agency PU run; both are now options in 08.
- **F1.15 PU summary.** The mean / median 0.937 / 0.993 appear in no output (the run printed 0.931 / 0.991); the other
  counts (n = 263, 8,594 of 268,100, 6,419, 4,410, 93.5%) match; the histogram is Figure 5, not Figure 3.
- **F1.16 "Maximum sequence length of 8192 tokens".** Both embedding notebooks truncate at 1,024.
- **F1.17 App. F "MLP (PyTorch)".** All notebooks use scikit-learn's `MLPClassifier`; "LinearSVC Optuna TPE, 80" holds
  only for DRP SA (GW 50, broad 20).
- **F1.18 Table 21, MLP TF-IDF text only.** Printed (512, 256); the run used (512, 128) (the only mismatch among 384
  checked values).
- **F1.19 Table 15 CV columns** are not regenerated by default (`RUN_MODEL_CV = False`).
- **F1.20 GW Table 4 (top terms, duke 5.026).** No producing code; regenerated with C=1: 17 of 20 terms, duke 3.55.
- **F1.21 GW "temporal features (start year)".** Dropped: its missingness encodes the outcome.
- **F1.22 SA "0.915" (Table 5) vs "0.933" (Table 4).** Two TF-IDF configurations (10,000 features with C=1 vs 5,000
  with grid-searched C=5); the text does not say so.
- **F1.23 Numbering.** "Table 3" and "Table 4" are each used twice; §4.2 cites "Table 5" for the model comparison
  (should be Tables 18 and 20); there are no Tables 8-12 or Appendices E, G, I; Appendices A and B are empty; the
  Appendix D prompt names sheets and columns not in the committed xlsx; §3.1.2 counts (2,972 datasets, 71.8%, 99%) mix
  projects and resource rows (the committed snapshot has 2,958 projects and 3,023 resource rows).
- **F1.24 Draft revision text.** "98% of terminated NIH grants" lack a start date: the EDA table gives 85.8% for all NIH
  positives; the NIH temporal prevalence is 0.264, not 0.21.

### F2. Bugs in the original code that are fixed

| # | Bug | Where | Fix | Effect |
|---|---|---|---|---|
| F2.1 | EPA start dates unparseable, so every EPA grant was dropped as incomplete | GW 04 | ISO 8601 parsing in `psar.gw` (`load_gw("full")`); kept on purpose in `load_gw("paper")` | the corrected sample includes EPA |
| F2.2 | `dfs` list/dict rebinding; CDC KeyError in the keyword step | GW 01 | dict of frames; CDC popped first | none |
| F2.3 | Broken GW chain (Drive path; a predictions file never written; orphan `03_full.csv`) | GW 03-05 | `psar.gw.load_gw*`; 04 writes `test_predictions.csv` | 05 consistent with 04 |
| F2.4 | Stale `df` in cell 12 | GW 03 | removed | none |
| F2.5 | `ablation_runs` redefined (Emb "Metadata only" without state) | GW 04 | `psar.gw.gw_conditions` | F1.11 |
| F2.6 | Cells with undefined names (spaCy cells, `cv`, stale `pipe`) | GW 04 | dropped; masking in GW 06 | none |
| F2.7 | Grouped-CV labels from salted `hash()` | `general/revision` | `psar.gw.gw_groups` | GW grouped CV within 0.001 |
| F2.8 | `add_flagged_column` ImportError | DRP 01 | `psar.keywords` | none |
| F2.9 | Reload dropped `title_norm` (KeyError); output to the working directory | DRP 02 | fixed | none |
| F2.10 | Non-existent `03_03_...parquet`; `title_topic` NaN under pandas ≥ 3 | DRP 03 | fixed | none on models |
| F2.11 | Embeddings SHAP panel reused the TF-IDF `sv` and a stale preprocessor | DRP 06_01 cell 127 | 06_01 §6 | F1.1 |
| F2.12 | Non-federal pool read the federal file again | DRP 05 cell 24 | DRP 05; offline rebuild in 09 §10 | F1.13 |
| F2.13 | PU scores attached by position to an unshuffled frame; neighbour similarities on a re-sorted index | DRP 08 | scores carried with ids on the shuffled frame | the original top candidates and High-tier agency breakdown were wrong; tier counts and holdout unaffected |
| F2.14 | SVC unseeded; cupy imported at module level | DRP 08 | `random_state=bag_seed`; cuML optional | deterministic CPU runs |
| F2.15 | Output names did not match the next step's inputs | DRP 04 | `04_*_nomic.parquet` | none |
| F2.16 | Class-mean TF-IDF fitted on all records, test included | DRP 07 | training split only | descriptive tables only |
| F2.17 | `l1_ratio` ignored ("L1" models were L2); scikit-learn 1.9 would fit true L1 | GW 04, DRP 06_01 | explicit L2 / liblinear, honest label | F1.10 |
| F2.18 | LightGBM bootstrap on float32 metadata (0.9416 instead of 0.9426) | `general/revision` | GW 06 reads 04's predictions | GW bootstrap LightGBM row |
| F2.19 | Colab / Drive paths, `sys.path` hacks, a personal e-mail in DataCite requests, unpinned portal scrape | all; DRP 01 | `psar.paths`, `DATACITE_MAILTO`, `PORTAL_REF` | none |

**Documented but not fixed** (fixing them would change frozen data): the case-sensitive `total_*` keyword counts of
the committed GW and February DRP files; the NaN quirk of `get_best_abstract` and the drop of mirror-sourced rows in
DRP 02; the double DataCite merge in DRP 01 (`_x/_y` columns); five matching quirks of the word-list regex
(DATA.md).

### F3. Problems of the February 2026 data

- **F3.1 Provenance reconstructed, not recorded.** The February dump was a cursor crawl of catalog-beta.data.gov
  between 22 Feb 17:18 and 23 Feb 03:21 UTC (DATA_CREATION.md section 7); paging details and drift are unknown, and the
  dump and the Harvard LIL mirror snapshot were not kept.
- **F3.2 Access-level shortcut.** No access-level filter: 59% of the broad negatives were non-public metadata stubs
  against 2% of the positives (`drp/snapshot_comparison.csv`); the access-level SHAP group took 14.5% (TF-IDF + metadata)
  and 10.3% (embeddings + metadata) of the broad-pool attribution.
- **F3.3 All-federal broad negatives** (F1.13) and **case-sensitive keyword counts** (102 broad and 179 SA rows
  where `total_*` and `unique_*` disagree).
- **F3.4 Same-agency pool with publisher imbalance and CDC.** Negatives were drawn from the positives' publishers in
  proportion to their frequency (1,313 positives / 1,201 negatives); a raw-publisher prior gave test AUC-PR 0.718
  (`identity_baselines.csv`).
- **F3.5 Label-only columns.** `desc_len` and `desc_norm` are filled for one class only in the February pools (not
  model inputs).
- **F3.6 The full PU run cannot be repeated offline.** It needs `05_nondrp.parquet` (268,100 records), which is not
  committed; without it 08 runs in SMOKE mode on a 14,016-record stand-in pool (outputs `*_SMOKE`, not results). The
  original was an unseeded cuML GPU run whose bag count came from a diagnostic on Nomic embeddings.
- **F3.7 XGBoost version of the committed SA cells.** The committed February SA XGBoost cells were produced with
  xgboost 3.4.1; under the pinned 3.2.0 they differ by up to 0.0036.

---

## Cross-reference: item ids of earlier versions

| Old | New | Old | New | Old | New |
|---|---|---|---|---|---|
| a1 | F1.1 | b1-b19 | F2.1-F2.19 | d6 | DECISIONS 3.4 |
| a2 | F1.2 | c1 | F3.6, L6 | d7 | L3 |
| a3 | F1.3 | c2 | L21, F3.1 | d8 | L11 |
| a4 | F1.4 | c3 | L21, L20 | d9 | DECISIONS 3.9, F3.5 |
| a5 | F1.5 | c4 | DECISIONS 4.1, 8.1 | d10 | L9 |
| a6 | F1.6 | c5 | L13 | d11 | L2, DECISIONS 2.2 |
| a7 | F1.7 | c6 | L20 | d12 | L6 |
| a8 | F1.8 | c7 | RESULTS appendix B | d13 | L13, F3.7 |
| a9 | F1.9 | c8 | L12, L19 | d14 | L14 |
| a10 | F1.10 | c9 | L4 | d15 | DECISIONS 9.3 |
| a11 | F1.11 | c10 | DECISIONS 8.3, L15 | d16 | L15 |
| a12 | F1.12 | d1 | F3.1 | d17 | L8 |
| a13 | F1.13 | d2 | F3.2 | d18 | L1, L5 |
| a14 | F1.14 | d3 | L2 | d19 | DECISIONS 3.4 |
| a15 | F1.14 | d4 | F3.3 | d20 | L10 |
| a16-a25 | F1.15-F1.24 | d5 | L4 | d21 | L7 |
| | | | | d22 | L1 (resolved by excluding CDC from the SA pool), L10 |
