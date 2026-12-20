# Design decisions

This document lists the judgement calls of the analysis, grouped by pipeline stage. Each entry gives the decision,
why it was made, the alternative that was considered and its effect on the numbers. The data steps are described in
[DATA_CREATION.md](DATA_CREATION.md), the notebooks in [PIPELINE.md](PIPELINE.md), the results in
[RESULTS.md](RESULTS.md) and the limitations in [KNOWN_ISSUES.md](KNOWN_ISSUES.md). Section 10 relates the analysis
to the February 2026 analysis (the first manuscript), and section 11 maps the decision numbers D1-D67 used in earlier
versions of these documents (and in a few code comments) to the sections below.

Numbers come from the committed CSVs in `results/` (`drp/` = `results/data_rescue_project/`, `gw/` =
`results/grant_witness/`) or from `data_rescue_project/00_data/snapshots/2026-12/MANIFEST.json`.

## Decisions the authors may want to revisit

1. **The same-agency (SA) pool excludes CDC** (3.2). It has 856 records (428 / 428) in 37 agencies. CDC stays in the
   broad pool and the PU analysis, and the CDC-specific robustness checks run on the broad pool.
2. **The SA negatives are matched per agency and, inside each agency, per publisher string** (3.3), keeping every
   non-CDC positive. 3 strings stay short of negatives (VA "State Summaries Review Team" 29 / 10).
3. **The primary publisher baseline is the normalised publisher string** (5.2); the agency key and the raw string are
   reported next to it.
4. **The frozen positive list is relocated in the December 2026 crawl** (2.2); 183 rescued datasets that are no
   longer listed (145 of them HIFLD) are not modelled.
5. **Hyperparameters are tuned with 15 Optuna trials per family and condition** (4.1). The stored broad parameters
   come from a 30-trial search; both are refit, not searched, on later runs.
6. **The PU holdout is whole dataset series** (6.2). Its headline share depends on CDC; quote the non-CDC share next
   to it.
7. **PU ranking uses the PU score only** (6.1). A "composite" ranking with centroid similarity is an option whose
   formula had to be chosen.
8. **Grant Witness uses the corrected full sample** (7.1) and **drops `start_year`** (7.2).
9. **The committed GW keyword-risk columns are used as they are** (7.4), including counts from an older
   case-sensitive counter.
10. **Top-term tables are regenerated with C=1** (4.6); no code for the manuscript's term tables existed.

---

## 1. Scope and organisation

### 1.1 Two studies, one package

- **Decision.** Both studies run as executed notebooks that import one package, `src/psar` (paths, text, keywords,
  `gw`, `drp`, `catalog`, `models`, `evaluation`, `io`, `plotting`). Results are committed CSVs and PNGs.
- **Why.** One definition of every sample, feature set, split and metric, and numbers that can be checked without
  running anything.
- **Effect.** `make all` re-runs every analysis offline; `make test` checks the package, the notebooks and key
  numbers.

### 1.2 Named DRP data snapshots

- **Decision.** DRP inputs and outputs are organised by snapshot. `2026-12` (the December 2026 crawl,
  `data_rescue_project/00_data/snapshots/2026-12/`, results in `results/data_rescue_project/`) is the default and the
  analysis described in these documents. `PSAR_DRP_SNAPSHOT` or `make ... SNAPSHOT=<id>` selects a snapshot;
  `psar.paths` resolves every input and output folder from it.
- **Why.** data.gov changes daily, so a result is only meaningful together with the copy of the catalogue it used.
- **Effect.** Grant Witness does not depend on it.

---

## 2. DRP: catalogue crawl and positives

### 2.1 A recorded two-pass crawl of the whole catalogue

- **Decision.** `scripts/fetch_datagov_catalog.py` crawls `catalog.data.gov/api/v1/search` with the `after` cursor,
  two complete passes, union on `slug`, the catalogue's own count before and after each pass, every page and record
  stored verbatim in DuckDB.
- **Why.** The API has no point-in-time snapshot; two passes measure drift, and the raw store makes every later step
  re-derivable.
- **Alternative considered.** Sort by harvest date for an incremental crawl (unsafe: re-harvested records jump behind
  the cursor).
- **Effect.** 524,887 records in each pass, drift 0 (`snapshot_crawl_runs.csv`).

### 2.2 Keep the frozen positive list and relocate it (C7)

- **Decision.** The 1,313 checked positives are looked up in the crawl by identifier (within the same organisation),
  then slug, then normalised title (within the same organisation); each key is applied to all unmatched positives
  before the next. Metadata and text come from the December record. Positives that cannot be found are reported and
  dropped.
- **Why.** No new LLM coding. Positives and negatives must come from the same catalogue copy, otherwise every field
  that changed between copies separates the classes. The organisation constraint is needed because identifiers are
  reused across organisations; the key order makes the result independent of the list order.
- **Alternatives considered.** Keep the frozen metadata for positives (mixes two catalogue copies); keep not-found
  positives with their old text (they have no December counterpart to the negatives); accept title matches across
  organisations (4 HIFLD layers would be matched to other organisations' records).
- **Effect.** 1,130 relocated, 183 not (173 no record, 5 duplicates, 5 only under another organisation); 1,096
  modelling positives after C1 and C2 (`snapshot_relocation_summary.csv`, `MANIFEST.json` `positives`). No HIFLD
  positive is left.

---

## 3. DRP: pools

### 3.1 Public datasets only (C1, C2)

- **Decision.** Positives, negatives and the PU pool keep only records with normalised `access_level == "public"` and
  `type == "dataset"`.
- **Why.** Non-public records are mostly metadata stubs; in a provisional pool without the filter access level alone
  gives a univariate AUC of 0.74 (`snapshot_corrections_evidence.csv`), so the feature would measure "is a real public
  dataset", not rescue. Series and services are aggregations or APIs, not datasets. The raw DCAT field is empty for
  104,716 public records, so the normalised field is used.
- **Alternative considered.** Keep all records and drop the access-level feature (the stubs would still differ in
  description length, landing page and licence).
- **Effect.** 30 + 4 positives dropped; the access-level feature group is constant (SHAP share 0).

### 3.2 The same-agency pool excludes CDC

- **Decision.** The SA pool is the same-agency design without CDC records: CDC positives and CDC negative candidates
  (`psar.drp.is_cdc`) are removed before sampling (`psar.catalog.SA_EXCLUDE_CDC = True`, `sa_excluded`). The broad
  pool and the PU analysis keep CDC.
- **Why.** The rescue took CDC's data.cdc.gov accounts and centres almost whole, so few non-rescued CDC records of the
  same publisher are left: in a same-agency build with CDC (commit 2f409e3, `snapshot_sa_strata.csv`) the account
  `aso7@cdc.gov` had 101 positives against 18 possible negatives and `wja0@cdc.gov` 100 against 2. Filling CDC's
  shortfall inside the agency put 318 top-up negatives into the NCHS string (147 positives / 465 negatives), and 438
  of those NCHS negatives were ftp.cdc.gov single-file catalogue stubs, a record type no positive has. A prior on the
  raw publisher string then reached test AUC-PR 0.732 (`identity_baselines.csv` at 2f409e3). CDC cannot be matched
  within agency and publisher, so it cannot be part of a pool whose point is that agency and publisher do not
  separate the classes.
- **Alternatives considered.**
  - Keep CDC and cap each string's positives at its matched negatives: removes the 406 of the 1,096 positives that
    had no matched negative in that build (`snapshot_sa_strata.csv` at 2f409e3: 690 matched), most of them CDC.
  - Keep CDC and exclude file-level stubs from the candidates: the CDC accounts would remain unbalanced.
- **Effect** (`MANIFEST.json` `sampling.same_agency.cdc_exclusion`, `identity_baselines.csv`): 668 CDC positives and
  1,901 CDC candidates are excluded; the pool has 428 positives and 428 negatives in 37 agencies, and no
  ftp.cdc.gov record. The identity baselines are at or below chance (agency 0.422, normalised publisher string 0.473,
  raw string 0.482; chance 0.500). The SA results describe rescue risk within the non-CDC agencies; CDC is analysed
  in the broad pool (CDC removed, 09 §7) and the PU learning.

### 3.3 Same-agency negatives matched per agency and publisher string

- **Decision.** `psar.catalog.sample_sa_stratified` draws the SA negatives in strata of agency
  (`psar.drp.agency_key`) × publisher string (`psar.drp.publisher_stratum`).
  - *Matched:* each stratum gets as many negatives as it has positives, capped by its candidates.
  - *Top-up:* the agency's shortfall goes to its strata with positives and spare candidates, always to the one with
    the lowest negatives-per-positive ratio; anything still missing comes from the agency's strata without positives.
  - Seeded (42) and deterministic; the allocation is saved as `snapshot_sa_strata.csv`.
- **Why.** "Same agency" should hold at the finest unit defined for every record. Matching on the agency alone leaves
  the publisher string, which the text model can read, unbalanced inside the agency.
- **Alternative considered.** Cap each string's positives at its matched negatives (drops positives and changes the
  population of rescued datasets).
- **Effect.** 374 matched, 28 topped up into strata with positives, 26 from other strata (all AmeriCorps), 0 unfilled;
  all 37 agencies exactly balanced; 40 of 58 strata (244 positives) exactly balanced; Σ|negatives − positives| over
  strata 108 (`MANIFEST.json` `sampling.same_agency`).

### 3.4 One agency key

- **Decision.** `psar.drp.agency_key` defines publisher identity at agency level: CDC by `is_cdc` (bureau code 009:20,
  or an HHS record whose publisher matches `CDC_PUBLISHER_RE` or whose identifier / landing page is on cdc.gov); FEMA
  024:070, AmeriCorps 485:00 and NASA 026:00 merged by bureau code or publisher pattern; a federal record of a
  single-agency organisation (not in `UMBRELLA_ORGS`) takes the organisation name through `ORG_AGENCY_ALIASES`;
  publisher strings that name no agency ("Office of the Secretary") are qualified with the organisation; otherwise the
  normalised publisher string. It is used by the SA sampler, the agency baselines, publisher-grouped CV and
  leave-one-publisher-out.
- **Why.** The catalogue spreads one agency over many publisher strings (centres, Socrata account e-mails, staff
  names, office names). Bureau codes are not used in general because they are inconsistent within publishers (VA
  029:00/15/25/40; BTS 021:00/021:04/010:25).
- **Effect.** 101 agencies in the broad pool (245 raw strings) and 37 in the SA pool (62 raw strings)
  (`snapshot_comparison.csv`).

### 3.5 Broad negatives: no flagged word, the positives' federal mix (C5)

- **Decision.** 1,096 broad negatives from the candidates with no flagged word in title or description, 1,082 federal
  + 14 non-federal (the positives' 1.28% non-federal share).
- **Why.** The broad pool is the "any data.gov record" contrast. Excluding flagged words keeps rescued vocabulary out
  of the negatives; matching the federal mix keeps org type from separating the classes.
- **Effect.** Both classes are 98.72% federal (`snapshot_pool_composition.csv`). The keyword features reach a
  univariate AUC of 0.72 by construction (see KNOWN_ISSUES L4).

### 3.6 Series, collections and near-duplicates (C3)

- **Decision.** The DRP 03 near-dedup is applied to the candidates; negatives additionally exclude every record that
  shares a key with a positive or is in a positive's dataset series or collection; the PU pool keeps those records
  but flags them. Collection children are kept.
- **Why.** A record of the same series as a rescued dataset is a near-copy; labelling it "not rescued" is label noise.
  Children are common among positives (53 of 1,096), so excluding them would remove real positives.
- **Effect.** 93 records removed from the negative candidates and scored separately in 08. The positives themselves
  are not de-duplicated (frozen list), so series-grouped CV is the first robustness check (5.1).

### 3.7 Keyword features computed with the current counter (C4)

- **Decision.** Every keyword feature of the DRP pools is computed with the case-insensitive
  `psar.keywords.add_flagged_column_vectorized`.
- **Effect.** `has_flagged_terms_total == has_flagged_word_total` on every row. The five documented matching quirks of
  the word-list regex (DATA.md) are kept.

### 3.8 Executive Order 14168 notice stripped from all text (T1)

- **Decision.** `psar.catalog.strip_agency_boilerplate` removes "Updated on <date> to comply with the President's
  Executive Order 14168" (and any other sentence citing EO 14168) from every catalogue record before the funnel; 08
  strips it from the positives it reads.
- **Why.** It is a post-event edit that appears only in rescued records, i.e. label-specific text.
- **Effect.** 24 records changed (22 positives, 2 PU records; `MANIFEST.json` `text_cleaning`); "14168" occurs in no
  pool.

### 3.9 No label-only columns; feature audit (C6)

- **Decision.** Bookkeeping columns (`psar.catalog.POOL_BOOKKEEPING_COLS`) are dropped from the pools and 05b asserts
  that no column is filled for one class only. Harvest artefacts (`has_spatial`, `last_harvested_date`) are listed in
  `psar.drp.HARVEST_ARTEFACT_COLS` and asserted not to be model inputs. Every column's univariate AUC is audited.
- **Why.** A feature that encodes how a record was harvested or bookkept, rather than what the dataset is, is a
  shortcut.
- **Effect.** No model input exceeds AUC 0.72 (broad) or 0.59 (SA) (`MANIFEST.json` `feature_audit_max_auc`).

### 3.10 Embeddings of pool records only, at a pinned model revision (C11)

- **Decision.** Embed the distinct pool records with `nomic-ai/nomic-embed-text-v1.5` at revision `e9b6763…` (remote
  code at `7710840…`), MPS fp32, `max_seq_length` 1024, `"classification: "` prefix; a shim restores
  `get_extended_attention_mask` for transformers 5. The PU pool is not embedded.
- **Why.** The models need embeddings only for the pools; pinning the revision makes them reproducible.
- **Effect.** Re-embedded positives agree with the GPU fp16 vectors of the frozen list to cosine ≥ 0.9995
  (`snapshot_embedding_check.csv`).

---

## 4. DRP and GW: models

### 4.1 Hyperparameter tuning on the analysis pools, 15 trials by default (C8)

- **Decision.** 06_01 and 06_02 tune six families (LightGBM, LinearSVC, XGBoost, HistGradBoost, MLP, RandomForest)
  per condition on the training split: Optuna TPE (seed 42), stratified 5-fold CV, `MedianPruner(n_startup_trials=5,
  n_warmup_steps=1)` on the running fold mean, the search spaces in `psar.models`. Trials per family and condition:
  `psar.models.DEFAULT_TUNE_TRIALS = 15` (`PSAR_TUNE_TRIALS`, `make ... TUNE_TRIALS=30`). The search runs only while
  `config/drp_*_optuna_best_params_2026-12.json` is missing (`PSAR_RUN_OPTUNA=0|1`, `FORCE_RETUNE` override); later
  runs refit the stored parameters.
- **Why.** Tuned parameters must come from the data they are used on. 15 trials keep a search within a few hours on
  a laptop CPU; CV scores are tightly bunched, so more trials buy little.
- **Alternative considered.** 30 trials (the broad parameters were searched with 30; `broad_optuna_summary.csv`).
- **Effect.** SA: 15 trials × 30 studies, 135 of 450 trials pruned, 152.4 min wall (notebook output; 303 min summed
  over studies in `sa_optuna_summary.csv`). Broad: 30 trials, 186 of 900 pruned (`broad_optuna_summary.csv`).
- **Execution.** Studies run in parallel processes (broad 5; SA 2, each with 4 concurrent trial threads,
  `run_optuna(trial_n_jobs=4)`). Thread timing makes a threaded search not bit-reproducible; refitting the stored
  parameters is. Threads speed up XGBoost but slow HistGradBoost and the MLP (Python GIL): the two HistGradBoost
  embedding studies took about 2 h each.

### 4.2 Tuning on CPU

- **Decision.** All tuning and refits run on CPU. CatBoost is not installed and not part of any comparison.
- **Why.** The data are small (684-1,753 training rows for DRP); XGBoost and CatBoost GPU paths need CUDA and the
  machine has Apple MPS.

### 4.3 "Best tuned family" chosen by CV

- **Decision.** `psar.evaluation.best_family` picks the family with the highest 5-fold CV AUC-PR on the training split
  and reports its test AUC-PR (06_01, 06_02, `scripts/make_snapshot_comparison.py`).
- **Why.** Picking the family with the highest test score is model selection on the test set.
- **Effect.** SA Text+Meta TF-IDF: HistGradBoost (CV 0.910, test 0.812); the family with the best test score in that
  condition is MLP (0.852) (`sa_model_comparison.csv`).

### 4.4 Text-only baseline variants (Table 4)

- **Decision.** Four logistic-regression variants are fitted per input (L2 lbfgs, L2 liblinear, L1, grid over C) and
  saved in `*_lr_variants.csv`; `TABLE4_CHOICE` in 06_01 / 06_02 picks the LR-CV-L2 variant shown in Table 4. The
  GW keyword, TF-IDF and embedding baselines use the variant fixed in GW 04.
- **Why.** One defined variant per cell instead of a hand pick from printouts.
- **Labels.** Variants that the original code labelled "L1" but that were L2 (the scikit-learn of the time ignored
  `l1_ratio`) are written as explicit L2 / liblinear and labelled honestly; the label used before is in
  `original_label`. The SA notebook's L1 variants are true L1.

### 4.5 Sorted training indices; deterministic groups

- **Decision.** DRP training indices are `np.setdiff1d(all, test_idx)` (sorted); GW CV groups (shared title or grant
  id) are integer labels from `factorize` in order of first appearance (`psar.gw.gw_groups`).
- **Why.** The inner `GridSearchCV(cv=5)` is unshuffled, so row order fixes the best C. Python `hash()` of tuples is
  salted per process, so hash-based groups change from run to run.

### 4.6 Top-term tables regenerated with C=1

- **Decision.** The top-20 TF-IDF term tables (GW and DRP) come from one fixed model: TF-IDF (10k features, 1-2 grams,
  sublinear tf, English stop words) and `LogisticRegression(class_weight='balanced', max_iter=5000)` with C=1, fitted
  on the training split.
- **Why.** No code produced the manuscript's term tables; a defined model is better than a guess.
- **Effect.** SA top at-risk terms: "ncvas state", "ncvas", "state summary", "influenza", "avian"
  (`sa_top20_tfidf_terms.csv`); 06_02 also writes the SA coefficient of every term of the manuscript's list
  (`sa_table6_terms_check.csv`).

### 4.7 SHAP group shares: the same metadata for both representations

- **Decision.** The DRP SHAP panels give the TF-IDF and the embedding model the same full metadata set and use
  `shap.LinearExplainer` with a seeded sample of training rows as background (300 rows in 06_02); a training-mean
  background is reported as a sensitivity column. The reduced-metadata embedding configuration is kept as an `*_original` column. GW uses exact
  linear SHAP (mean |coef × (x − training mean)| per feature, summed per group).
- **Why.** With different feature sets the two panels are not comparable. For a linear model the exact form needs no
  background draw.
- **Effect.** SA text share 45.1% (TF-IDF + metadata) and 64.1% (embeddings + metadata); 43.3% with the
  training-mean background (`sa_shap_group_shares.csv`).

### 4.8 Popularity stays an input, with an ablation

- **Decision.** `popularity` (page views) is part of the engagement group; 06_01 and 06_02 refit every model without
  it (`*_popularity_ablation.csv`), reusing the parameters tuned with it.
- **Why.** Page views are recorded after publication and could reflect rescue attention; the ablation shows how much
  the models lean on them.
- **Effect.** SA LR TF-IDF text + all metadata 0.769 → 0.822 without popularity; tuned families change by −0.024 to
  +0.023; broad within ±0.005.

---

## 5. DRP: evaluation and robustness

### 5.1 One primary split; series-grouped CV first

- **Decision.** The 80/20 stratified seed-42 split is primary. 09 reports series-grouped CV as the first robustness
  check, plus `series_unseen_test` (test records whose dataset series is or is not in training; training purged of
  every test series), bootstrap CIs (`default_rng(42)`, 2,000 resamples), publisher-grouped CV,
  leave-one-publisher-out, CDC removed (broad), masked names and an approximate temporal split.
- **Why.** The frozen positive list is not de-duplicated, so near-copies can straddle a random split.
- **Effect.** Series-grouped CV costs 0.049 (SA TF-IDF text) and 0.001 (broad) (`grouped_split.csv`).

### 5.2 Publisher baselines: normalised string primary

- **Decision.** The primary publisher baseline is the normalised publisher string (`psar.drp.publisher_stratum`;
  "Centers for Disease Control and Prevention" and "... (CDC)" are one publisher). The agency key and the raw string
  are reported next to it (`identity_baselines.csv`, `sa_identity_baselines.csv`, `sa_error_baselines.csv`).
  Publisher-string-grouped CV (09 §10b) groups by the raw string, the finer of the two.
- **Why.** The normalised string is the unit the SA sampler balances; the raw string is what the text can carry.
- **Effect.** SA 0.473 (normalised), 0.422 (agency), 0.482 (raw); broad 0.933, 0.921, 0.936. The SA pool has 62 raw
  strings; an independent check that grouped the CV by the normalised string instead gave nearly the same text score
  (not committed).

### 5.3 Sub-agency and twin checks

- **Decision.** 09 §10b writes `publisher_string_grouped_cv.csv` (random vs `StratifiedGroupKFold` by raw publisher
  string, on all records and on a subset with equal rescued and non-rescued records per string) and
  `twin_free_test.csv` (test records with and without a training text twin at TF-IDF cosine ≥ 0.9; training purged of
  twins). 09 §9 saves the CDC share on each side of the temporal split and, for the broad pool, a variant without CDC.
- **Why.** The agency key hides sub-agency identity, near-identical template records inflate a random split, and the
  temporal split can be confounded with CDC.
- **Effect.** SA text-only CV: random 0.871 → string-grouped 0.694; on the string-balanced subset 0.859 → 0.573. SA
  twin-free test records 0.788 (chance 0.504). Both depend on the seed and the TF-IDF settings; quote them as
  approximate.

### 5.4 CDC-specific steps run on the broad pool

- **Decision.** 07 and 09 skip their CDC-specific steps for the SA pool, with a printed note (the CDC-vs-rest error
  rates in 07; CDC removed, train-without-CDC, the CDC-free temporal variant and the CDC subset of §10b in 09), and
  keep them for the broad pool. The SA "CDC removed" table keeps only its reference rows.
- **Why.** The SA pool has no CDC record (3.2).

### 5.5 SA error analysis (07)

- **Decision.** 07 compares the TF-IDF text, embedding text and TF-IDF + metadata LR on the SA test set at threshold
  0.5; the class-mean TF-IDF vectoriser is fit on the training split only; it adds a flagged-ratio CV, a quantified
  outcome profile, per-publisher error rates (agency key) and three publisher priors.
- **Effect.** TF-IDF + metadata: 22 false negatives, 19 false positives (`sa_error_baselines.csv`).

---

## 6. DRP: PU learning (08)

### 6.1 Bagged PU learner on TF-IDF, scores carried with record ids

- **Decision.** A linear SVM per bag (`SVC(probability=True, random_state=bag_seed)`, CPU, joblib) on TF-IDF
  features, positives against an equal-sized draw from the unlabeled pool, out-of-bag averaging; review tiers High
  > 0.60, Medium 0.35-0.60, Low < 0.35. Scores are computed on the shuffled pool and carry `identifier` and
  `pool_row`. `RANK_BY = "pu"` (default) or `"composite"` (mean percentile rank of the PU score and the TF-IDF
  centroid similarity); `POOL_SCOPE = "broad"` (default) or `"same_agency"`. The bag count is the first stable
  checkpoint of a convergence diagnostic in the same TF-IDF space.
- **Why.** Attaching scores by position to a re-ordered frame misaligns every per-record result. The composite and
  same-agency options had no defined formula, so they are options, not defaults.
- **Effect.** 155 bags; 6,337 records (3.8%) in the High tier (`pu_summary.csv`).

### 6.2 Holdout by dataset series

- **Decision.** 20% of the positives' dataset series are held out (`GroupShuffleSplit` on `psar.drp.series_key`,
  seed 42); a random 80/20 split is scored by a second set of bags as a comparison row.
- **Why.** In a random split a third of the held-out positives have a series sibling in training, and those all score
  above 0.60.
- **Effect.** 887 / 209 positives; 91.9% of the held-out positives score above 0.60; random split 88.6% (82.9% for
  the 146 without a sibling). The grouped holdout is 68% CDC (143 of 209), whose positives all score above 0.60; the
  66 non-CDC positives reach 74.2% (`pu_summary.csv`).

### 6.3 Public-only PU pool without embeddings

- **Decision.** The PU pool is the public, de-duplicated candidate pool (167,978 records); the 93 related records are
  scored separately; the pool is not embedded.
- **Why.** Embedding the whole catalogue costs hours of GPU time and the PU learner uses TF-IDF.

---

## 7. Grant Witness: sample and features

### 7.1 The corrected full sample

- **Decision.** All GW analysis notebooks use `psar.gw.load_gw("full")`: the four agencies with abstracts (NIH, NSF,
  EPA, SAMHSA; 11,434 rows), `drop_duplicates('abstract')` → 10,700 grants, an 80/20 split stratified on the label
  with seed 42 (8,560 / 2,140), financial values imputed with training medians, a missing `org_state` coded
  "missing". CDC is excluded because it has no abstracts.
- **Why.** Every grant with an abstract is kept; start dates are parsed as ISO 8601, which works for every agency.
- **Alternative considered.** A complete-case sample (drop rows with any missing value after the split). It loses
  every EPA grant and selects NIH grants on the outcome (start date is missing for 85.8% of NIH positives against
  39.3% of NIH negatives; `gw/gw_start_date_missing_by_agency.csv`).
- **Effect.** Prevalence 0.269; test set 2,140 grants (`gw/gw_sample_summary.csv`).

### 7.2 `start_year` is not a feature

- **Decision.** No temporal feature group.
- **Why.** Whether the start date is missing encodes the outcome at NIH (7.1); median imputation would turn that
  missingness into leakage.
- **Alternative considered.** Keep it with a missing indicator (explicit leakage).

### 7.3 Text encoding frozen

- **Decision.** GW raw CSVs are read with `encoding='latin1'`; the mojibake in the committed `01_*.csv` and
  `02_*_nomic.parquet` files is left as it is.
- **Why.** The committed embeddings were computed on that text; fixing it means recomputing them on a GPU.

### 7.4 Committed keyword-risk columns are used as they are

- **Decision.** The GW notebooks use the keyword columns exactly as stored in `02_*_nomic.parquet`. The stored
  `total_*` counts come from an older, case-sensitive counter; the `unique_*` counts are case-insensitive.
- **Why.** Recomputing them means re-running GW 01 and re-deriving the committed inputs.
- **Alternative considered.** Recompute with the current function (scientifically cleaner; EPA abstracts are all
  upper case, so EPA's `has_flagged_terms_total` would go from 0.007 to 0.948).
- **Effect.** The GW keyword group and keyword baseline (0.341) use the stored values (DATA.md, "Frozen keyword
  features").

### 7.5 Upstream steps are not executed; committed intermediates are canonical

- **Decision.** GW 01-02 and DRP 01-05 are cleaned, fixed and documented but not executed by `make`
  (`RUN_EMBEDDINGS = False`, `REFRESH_SCRAPE = False`, `RUN_THRESHOLD_SENSITIVITY = False`). DRP 05 writes to
  `00_data/rebuild/` (gitignored). The committed embedding parquets are canonical.
- **Why.** These steps need network access, manual downloads, a GPU or an LLM.
- **Effect.** Smoke runs reproduced GW 01 shapes and columns, the 2,713 DOIs of DRP 01, the 1,313 positives of DRP 02
  and the engineered columns of DRP 05.

---

## 8. Grant Witness: models and evaluation

### 8.1 Stored GW hyperparameters, refit on CPU

- **Decision.** GW 04 refits `config/gw_optuna_best_params.json` (from the original GPU Optuna search) on CPU;
  `RUN_OPTUNA = False` by default. `RUN_MODEL_CV = False` skips the 5-fold CV columns of the family comparison (about
  5× the runtime).
- **Why.** The search took hours on a GPU; its best parameters were recorded.

### 8.2 Library pins

- **Decision.** `xgboost==3.2.0`, scikit-learn below 1.11 (run with 1.9.1), Python 3.12.
- **Why.** xgboost 3.4.1 is deterministic but shifts the GW XGBoost cells by up to 0.007; scikit-learn 1.11 removes
  `SVC(probability=True)`, which the PU learner uses.

### 8.3 GW 05 and 06 read GW 04's predictions

- **Decision.** 05 (error analysis) and 06 (robustness) read `gw/test_predictions.csv`, `gw_model_comparison.csv` and
  `gw_within_agency_aucpr.csv` from 04 and assert that they exist; the within-agency reference of the
  leave-one-agency-out check reuses the single text-only fit.
- **Why.** No duplicate refit and no second copy of a table that could diverge. **04 must run before 05 and 06.**

### 8.4 GW bootstrap

- **Decision.** One `default_rng(42)` stream, 2,000 resamples; the LightGBM row uses 04's float64 predictions, so it
  equals the family-comparison value (0.943, CI 0.927-0.956; `gw/gw_bootstrap_ci.csv`).

### 8.5 GW "Metadata only" row

- **Decision.** In `gw_lr_refit.csv` the embeddings "Metadata only" row equals the TF-IDF row (metadata-only has no
  text).

---

## 9. Repository and outputs

### 9.1 Results are committed

- **Decision.** `results/**/*.csv` and `results/figures/*.png` are committed. Not committed: SMOKE outputs
  (`*_SMOKE.*`), generated Word tables (`results/tables/`), rebuilt pools (`00_data/rebuild/`), the crawl database
  and large optional inputs.

### 9.2 Cross-snapshot comparison table

- **Decision.** `scripts/make_snapshot_comparison.py` (`make snapshot-comparison`, also run by `make tables`) writes
  `results/data_rescue_project/snapshot_comparison.csv` from the two results folders, the pools and the manifest.
- **Why.** One reproducible place for the comparison with the February 2026 analysis, instead of numbers copied into
  the docs.

### 9.3 Builds only from committed code

- **Decision.** 05b refuses to build if `src/` or the cell sources of 05a / 05b differ from the git HEAD commit
  (`psar.catalog.require_clean_code`); `MANIFEST.json` records the commit, the code state, Python, platform and
  package versions.

### 9.4 Other snapshots run on scratch copies

- **Decision.** For any `SNAPSHOT` other than 2026-12, the DRP `make` targets execute the notebooks into
  `build/notebooks/<SNAPSHOT>/` (gitignored); the result tables still go to `results/data_rescue_project_<SNAPSHOT>/`.
  `INPLACE=1` forces in-place execution.
- **Why.** The committed notebooks show the 2026-12 outputs.

### 9.5 Upstream notebook fixes (behaviour-preserving)

- DRP 03: `title_topic` restored under pandas 3 (`.assign(title_topic=g.name)`).
- DRP 02: the reload in cell 70 and the output path of cell 65 fixed; the 971 / 574 crosstab added. The NaN quirk in
  `get_best_abstract` and the drop of mirror-sourced rows are documented but not fixed (fixing them would change the
  frozen positive list).
- DRP 01: the `add_flagged_column` ImportError fixed; the portal fetched at a resolved commit (`PORTAL_REF`, recorded);
  DataCite responses cached; the personal e-mail replaced by `DATACITE_MAILTO`.
- GW 01: the `dfs` list/dict mix-up and the CDC KeyError fixed.
- GW 02, DRP 04: device chosen automatically (cuda > mps > cpu), fp16 only on cuda, `max_seq_length = 1024`; DRP 04
  output names match what 05 and 08 read.

### 9.6 Exploratory and dead cells dropped; warnings

- Cells that produce no result and were dead ends (vocabulary sweeps, broken spaCy cells, duplicate SHAP cells,
  Colab code) were removed; each notebook header lists them. Three warnings are silenced (LR-grid convergence,
  joblib "worker stopped", the scikit-learn 1.9 `SVC(probability=True)` FutureWarning); errors are never hidden.
- `general/revision/` (older revision scripts and their CSVs) is kept unchanged as the reference the notebooks were
  checked against. Output names: GW outputs are prefixed `gw_`; `psar.io` accepts `"drp"` as an alias.

---

## 10. Relation to the February 2026 analysis

This analysis adopts the approach of the February 2026 analysis (the first manuscript and its repository: the same
research questions, the same frozen positive list, the same TF-IDF and embedding representations, feature groups,
model families, search spaces and robustness checks), with these changes:

- **DRP data.** A recorded December 2026 crawl replaces the unrecorded February dump; positives are relocated in it;
  corrections C1-C11 and T1 are applied (DATA_CREATION.md section 4). The February results remain reproducible with
  `PSAR_DRP_SNAPSHOT=2026-02` and are committed in `results/data_rescue_project_2026-02/`.
- **SA pool.** Matched per agency and publisher string, without CDC (3.2, 3.3); the February SA pool drew negatives
  from the positives' publishers in proportion to their frequency and included CDC.
- **Tuning.** Re-tuned on the December pools on CPU (4.1); the February analysis used GPU searches (XGBoost 80 trials,
  other broad families 20, SA 80, GW 50) whose best parameters are stored in `config/drp_{broad,sa}_optuna_best_params.json`
  and `config/gw_optuna_best_params.json`.
- **Model selection by CV** (4.3) instead of test-score comparisons.
- **SHAP.** The February broad embeddings panel reused the TF-IDF model's SHAP values (a bug; 95.8% "embeddings"),
  and its SA panel gave the embedding model less metadata than the TF-IDF model (94.6%). Both are fixed (4.7).
- **PU.** Seeded CPU run on a committed public-only pool with a series-grouped holdout (6.2); the February run was an
  unseeded cuML GPU run on 268,100 records with a random holdout, and it attached scores to the wrong records by
  position.
- **Grant Witness.** The February analysis used a complete-case sample (5,761 / 1,431 grants) in which a date-parsing
  bug had dropped every EPA grant, and it used `start_year`. `grant_witness/07_original_sample_check` rebuilds that
  sample (`psar.gw.load_gw("paper")`, deliberately keeping the bugs) and reproduces its numbers.
- **On the February data only.** DRP 09 §10 rebuilds the February broad pool with the 1% non-federal negatives its
  code intended (the committed pool is 100% federal because DRP 05 cell 24 read the federal file twice); it moves
  the refit cells by at most 0.0056 (`results/data_rescue_project_2026-02/corrected_pool_refit.csv`). The February
  analysis keeps the committed keyword columns and the raw publisher string as publisher identity.

How each manuscript item was reproduced on the February data is in [RESULTS.md](RESULTS.md#appendix-b-the-february-2026-analysis);
the problems found in it are in [KNOWN_ISSUES.md](KNOWN_ISSUES.md#part-2-problems-found-in-the-february-2026-analysis).

**Earlier builds of the December 2026 snapshot.** The pools were built four times (`MANIFEST.json`
`pool_schema_version`): schema 1 matched SA negatives on raw publisher strings and relocated positives greedily;
schema 2 (commit 979250d) introduced the agency key, order-independent relocation, the EO 14168 stripping, the
series-grouped PU holdout and CV-based family selection; schema 3 (commit c18bb48) matched SA negatives per publisher
string inside each agency, with CDC; schema 4 (commit 5cdaaef, the current build) excludes CDC from the SA pool. The
broad pool, the PU pool and the relocated positives are the same in schemas 3 and 4 (non-embedding columns identical;
embeddings within 1.4e-7). The results of each build are in the git history of `results/data_rescue_project/`.

---

## 11. Cross-reference: decision numbers D1-D67

| Old | Section | Old | Section | Old | Section |
|---|---|---|---|---|---|
| D1 | 7.1 | D24 | 10 | D47 | 3.9, 4.8 |
| D2 | 7.2 | D25 | 6.1 | D48 | 5.1 |
| D3 | 7.1 | D26 | 5.5 | D49 | 6.3 |
| D4 | 7.3 | D27 | 8.3 | D50 | 3.10 |
| D5 | 7.4 | D28 | 10 | D51 | 4.1 |
| D6 | 7.5 | D29 | 9.5 | D52 | 4.2 |
| D7 | 8.1, 4.1 | D30 | 9.5 | D53 | 3.4 (superseded) |
| D8 | 8.2 | D31 | 9.5 | D54 | 9.2 |
| D9 | 4.2 | D32 | 9.5 | D55 | 3.4, 10 |
| D10 | 8.1 | D33 | 9.5 | D56 | 3.3, 3.4 |
| D11 | 4.7 | D34 | 9.1 | D57 | 3.8 |
| D12 | 4.7, 10 | D35 | 9.6 | D58 | 2.2, 3.6, 3.9 |
| D13 | 4.7, 10 | D36 | 9.6 | D59 | 6.2 |
| D14 | 4.6 | D37 | 9.1 | D60 | 4.3 |
| D15 | 4.4 | D38 | 9.6 | D61 | 9.4 |
| D16 | 4.4 | D39 | 9.6 | D62 | 10 (schema 2) |
| D17 | 4.5 | D40 | 1.2 | D63 | 3.3 |
| D18 | 8.5 | D41 | 2.2 | D64 | 3.4 |
| D19 | 8.3 | D42 | 3.1 | D65 | 5.3 |
| D20 | 4.5 | D43 | 3.1 | D66 | 4.1, 10 (schema 3) |
| D21 | 8.4, 5.1 | D44 | 3.6 | D67 | 1.2, 10 |
| D22 | 8.3 | D45 | 3.7 | new | 3.2 (SA without CDC), 5.2, 5.4 |
| D23 | 10 | D46 | 3.5 | | |
