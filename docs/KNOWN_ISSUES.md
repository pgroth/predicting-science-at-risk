# Known issues

This file has four parts:

- **(a)** statements in the submitted manuscript that the code does not support, or that change in the rebuilt repository
- **(b)** bugs in the original code that have been fixed, and where
- **(c)** limitations that remain, and the parts that cannot be reproduced offline
- **(d)** issues of the two DRP data snapshots: problems of the paper data that the December 2026 snapshot corrects,
  and caveats of the new snapshot (see [DATA_CREATION.md](DATA_CREATION.md))

Paths to CSVs are relative to `results/`. Parts (a)-(c) are about the paper, so their DRP CSVs are those of the
paper data snapshot, `data_rescue_project_2026-02/`; the default results folder `data_rescue_project/` now holds the
December 2026 snapshot, which the revised paper reports (DECISIONS D67). "GW nn" means `grant_witness/nn_*.ipynb` and "DRP nn" means
`data_rescue_project/nn_*.ipynb`. Item-by-item status is in [RESULTS.md](RESULTS.md) and the reasoning behind each
choice is in [DECISIONS.md](DECISIONS.md). Data files and how to obtain the missing ones are in [DATA.md](DATA.md).

## (a) Paper statements that are not supported or have changed

### Substantive (they change an interpretation)

**a1. Figure 4, broad pool, embeddings: "the dense representation accounts for most of the predictive performance (95.8%)".**

- **What is wrong.** This comes from a bug. Original cell 127 of 06_01 reused the TF-IDF model's SHAP values and a stale
  preprocessor (fixed, see b11).
- **Corrected values** (DRP 06_01 §6, `data_rescue_project_2026-02/broad_shap_group_shares.csv`, figure `drp_broad_shap_groups.png`):
  embeddings 49.4%, flagged terms 20.5%, access level 10.3%, engagement 8.0%, text properties 6.7%, completeness 5.2%.
  With a training-mean background the embeddings share is 49.1%. The original notebook's own correct printout (cell 114)
  was 50.3%.
- **What should change.** Embeddings carry about half of the attribution. Metadata carries the other half, led by
  flagged terms.

**a2. Figure 4, same-agency pool, embeddings: 94.6% embeddings.**

- **Why it is misleading.** The value is reproduced exactly (`emb_meta_pct_original` in
  `data_rescue_project_2026-02/sa_shap_group_shares.csv`). But the embeddings model was given a reduced metadata set with no
  flagged-term or text-property features, while the TF-IDF panel used all metadata.
- **Symmetric values.** With the same metadata for both models: embeddings 69.2%, flagged 12.4%, text properties
  13.8% (DRP 06_02 §6). The two panels in the published figure are not comparable.

**a3. GW sample: "the final dataset is 11,434 rows (missing abstracts removed)".**

- **What the data show.**
  - 11,434 is the count *before* de-duplication, and it still includes 290 rows with no abstract.
  - The models use 10,700 rows after `drop_duplicates('abstract')`, which also collapses the 290 nulls into 1 row
    (`grant_witness/gw_sample_flow.csv`).
- **Sample used for the submitted numbers.** All GW model numbers in the submitted paper come from a complete-case
  sample of 5,761 / 1,431 rows, which has **no EPA grants**. A date-parsing bug dropped all 616 EPA grants, plus 2,852
  NIH, 39 SAMHSA and 1 NSF row (`grant_witness/original_sample_dropped_rows.csv`).
- **Selection on the outcome.** Start date is missing for 85.8% of NIH positives vs 39.3% of NIH negatives, so the
  dropped NIH rows are mostly positives. The sample was selected on the outcome (`gw_start_date_missing_by_agency.csv`).
- **Corrected sample.** On the corrected 10,700-grant sample (GW 04), every model number is lower. See a5.

**a4. Table 6 (DRP top-20 terms, climate 9.562, veterans 7.321, …) cannot be reproduced.**

- **No producing code.** No code in the repository produced it.
- **Regenerated with a defined model** (DRP 06_01 §7, 06_02 §7; DECISIONS D14):
  - Broad pool: 9 of the 20 published terms appear, and the top coefficient is 2.11.
  - Same-agency pool: 8 of 20 appear.
  - **veterans (−1.20) and housing (−0.10) have negative SA coefficients**, and veterans is the strongest not-at-risk term
    (`data_rescue_project/sa_table6_terms_check.csv`).
- **Conclusion.** The published table is not from the SA pool. It may come from the broad pool with a larger C, but this
  could not be confirmed.

**a5. GW performance claims that hold only on the original (no-EPA) sample.**

- §4: "the best performing model feature combination reach a greater than 0.98 AUC-PR" for both tasks. On the
  corrected GW sample the best is 0.943 (LightGBM, Text+Meta TF-IDF).
- §4.1: "all models except RandomForest achieved test AUC-PR values above 0.97" once institutional metadata is
  included. On the corrected sample the Text+Meta TF-IDF values range from 0.865 (RF) to 0.943 (LightGBM).
- These values are xgboost 3.2.0 values (`general/revision/results/gw_model_comparison_full.csv`), which GW 04
  reproduces under xgboost 3.2.0.
- The LR refit falls as well: TF-IDF text only 0.8955 → 0.8329, + all metadata 0.9734 → 0.9073
  (`grant_witness/gw_lr_refit.csv`).

**a6. §4.1: "removing institutional features (org_state) increases NIH false negatives from 1 to 24".**

- **Original sample.** The original sample gives 2 → 24 (GW 07 §5, `grant_witness/original_sample_per_agency.csv`). The "1"
  came from a stale evaluation run on a 1,422-row test set that no longer exists.
- **Corrected sample.** On the corrected sample the change is 66 → 119; text only gives 130 (GW 05 §3,
  `grant_witness/gw_per_agency_errors.csv`, Table A3).

**a7. §4.1: "False positives frequently contain agency-specific boilerplate (EPA cooperative agreement, NIH supplement-mechanism vocabulary)".**

This claim is weak on the corrected sample (GW 05 §5, `grant_witness/gw_boilerplate_in_errors.csv`):

- 'agreement' appears in 22% of EPA false positives, compared with 80% of EPA true positives.
- 'supplement' appears in 3.8% of NIH false positives, compared with 1.3% of true negatives.

NIH false positives are mostly diversity and training programmes (R25, T32) and Duke or North Carolina grants. EPA false
positives are mostly PFAS research. The original test set used for this claim had no EPA rows.

**a8. §5.2: "Datasets with more keywords were consistently assigned higher vulnerability scores."**

The committed outputs do not support this:

- **Broad pool.** Rescued records have *fewer* catalogue keywords than negatives: mean 7.37 vs 19.70. The LR-CV
  metadata coefficient for `n_keywords` is −1.60 (`data_rescue_project_2026-02/broad_univariate_auc.csv`,
  `broad_metadata_coefficients.csv`).
- **Same-agency pool.** The difference is negligible: 7.37 vs 7.66, coefficient +0.04 (`sa_*` equivalents).

Please check which model this sentence was based on.

**a9. §4.1 term statistics.**

- "supplement … 90% NIH" is 88.9%, "agreement … 86% EPA" is 85.7%, and EPA's 95% is 94.7%. These match.
- **"NIH 65%" is 58.1%.** That is the share of NIH grants containing 'supplement' that were terminated or frozen
  (`grant_witness/gw_agency_specific_terms.csv`, `gw_term_agency_profile.csv`).
- On the corrected sample, the third-largest SHAP group is keyword risk (12.7% / 8.6%), not text properties (10.0% /
  5.4%) (`grant_witness/gw_shap_groups.csv`).

### Labels, descriptions and methods text

**a10. "L1" penalty labels (App. H).**

"GW Embeddings C=2 L1" and "DRP Broad TF-IDF C=50 L1" were actually **L2** models. The original code passed
`l1_ratio=1.0` with the default `penalty='l2'`, and the scikit-learn of that run ignored it. The same-agency "L1"
variants in DRP 06_02 *were* true L1, but none of them appears in the paper. App. F's "L1 (liblinear) & L2 (lbfgs)"
should be "L2 (liblinear and lbfgs)" for the reported baselines.

**a11. Table 13 / §4.1 "Table 3", Emb "Metadata" row (0.6975 / 0.8768).**

The original notebook redefined `ablation_runs`, so this row is a metadata model **without org_state**. The TF-IDF
column's 0.7446 includes org_state. GW 07 reproduces both values. The canonical full-sample rows are equal by
construction.

**a12. §3.1.2: negatives exclude the 1,313 positives "for which normalised titles matched".**

The code (DRP 03 / 05) excludes a data.gov record if its raw title, identifier **or** slug matches a positive. This
removes 983 rows.

The near-duplicate step (514,352 → 269,083 data.gov records, DRP 03) is not described in the paper at all.

**a13. §3.1.2: broad pool "99% federal, 1% non-federal".**

The committed `05_broad_nb.parquet` is **100% federal**: 1,313 negative rows but only 1,299 unique identifiers. Cell 24
of DRP 05 read the federal pool twice (b12). The corrected pool changes no conclusion: the largest change over 18 refit
cells is 0.0056 (DRP 09 §10, `data_rescue_project/corrected_pool_*.csv`).

**a14. §3.3.3: "Candidates were ranked by a composite of PU score and embedding centroid similarity".**

The original code ranked by PU score only, and the paper gives no formula. DRP 08 now offers `RANK_BY = "composite"`
(the mean of percentile ranks), but the default stays `"pu"`.

**a15. §3.3.3: "We trained classifiers on … a more difficult same-agency pool".**

No such PU run existed in the original code. DRP 08 now has `POOL_SCOPE = "same_agency"`, but it has never been run on
the real pool.

**a16. §4.3 PU summary.**

- **Mean and median.** "mean score was 0.937 with a median of 0.993" does not appear in any output. The original run
  printed 0.931 / 0.991.
- **Other numbers.** The 6 low / 11 medium tier counts, n = 263, 8,594 / 268,100 (3.2%), 6,419, 4,410 and 93.5% match the
  original outputs.
- **Figure reference.** The text cites "Figure 3" for the histogram; it is Figure 5.

**a17. §3.2: nomic-embed-text-v1.5 "maximum sequence length of 8192 tokens".**

Both embedding notebooks (GW 02, DRP 04) truncate at `max_seq_length = 1024`. In the DRP token diagnostic, 0.1% of
texts exceed 2,048 tokens and the 99th percentile is 965.

**a18. App. F: "MLP (PyTorch)" with dropout, BatchNorm, cosine annealing and `pos_weight`.**

No PyTorch MLP exists. All three modelling notebooks use sklearn `MLPClassifier`.

"LinearSVC Optuna TPE, 80" holds only for DRP SA. GW used 50 trials and the DRP broad pool used 20 (80 for XGBoost).

**a19. Table 21: MLP, TF-IDF, Text only.**

The paper prints `hidden_layer_sizes=(512, 256)`. The run used (512, 128) (`config/drp_sa_optuna_best_params.json`).
This is the only mismatch among 384 checked hyperparameter values.

**a20. Table 15 CV columns.**

The CV columns are not regenerated by default (`RUN_MODEL_CV = False` in GW 04). On the corrected sample, they need
the flag set to True, which takes about 5 times the runtime.

**a21. GW Table 4 ("Top 20 TF-IDF terms", duke 5.026).**

No code produced this table. The regenerated table (`grant_witness/gw_top_terms.csv`, default C) recovers 17 of the 20
terms; political, predict and texas are missing. Its coefficients are smaller (duke 3.55).

**a22. §3.2 GW metadata "temporal features (start year)".**

Start year is dropped from the corrected sample because its missingness encodes the outcome (DECISIONS D2). The
"+ temporal" row of Table 13 and the temporal SHAP share have no corrected-sample equivalent.

**a23. §4.2 SA text-only TF-IDF "0.915" vs Table 4 SA TF-IDF "0.933".**

These are two different TF-IDF configurations:

- Table 4: 5,000 features with grid-searched C=5.
- Table 5: 10,000 features with C=1.

Both are reproduced, but the paper does not say they differ.

**a24. Numbering and references.**

- "Table 3" and "Table 4" are each used twice.
- §4.2 cites "Table 5" for the model-family comparison; it should cite Tables 18 and 20.
- Tables 8–12 and Appendices E, G and I do not exist.
- The Appendix A and Appendix B bodies are empty.
- The Appendix D prompt refers to sheet and column names that are not in the committed
  `02_01_all_matches_checked.xlsx`.
- §3.1.2 counts (2,972 datasets; 71.8%; 99%) use mixed denominators: projects vs resource rows. The committed snapshot
  has 2,958 projects and 3,023 resource rows.

**a25. Draft revision text (local only, not in the repository).**

- **Start-date statistic.** It says start date is missing for "98% of terminated NIH grants but 39%" of others. The
  committed EDA table reports 85.8% for all NIH *positives* (terminated + frozen). Please make sure the sentence says
  "terminated", not "positive".
- **NIH temporal prevalence.** The NIH temporal sentence "0.28 against 0.21 within-agency prevalence" uses the
  random-split NIH prevalence (0.206). The NIH prevalence in the temporal test set is **0.264**
  (`grant_witness/gw_temporal_split.csv`), so the temporal text model (0.278) is barely above it.

## (b) Bugs in the original code that are fixed

| # | Bug | Where it was | Fix (where) | Effect |
|---|---|---|---|---|
| b1 | EPA start dates unparseable, so every EPA grant was dropped as incomplete | GW 04 date handling | ISO8601 parsing in `psar.gw.parse_dates` / `load_gw("full")`. Reproduced on purpose only in `load_gw("paper")`. | Corrected sample includes EPA (DECISIONS D1) |
| b2 | `dfs` list/dict rebinding, `dfs.remove('cdc')` AttributeError, CDC KeyError in the keyword step | GW 01 | GW 01 (dict of frames; CDC popped before keyword features) | none (outputs identical in shape) |
| b3 | Broken GW chain: 04 read a Google Drive path, 05 read a predictions file that was never written, and `03_full.csv` was an orphan with different columns (05 cell 33 KeyError) | GW 03/04/05 | `psar.gw.load_gw*` everywhere; 04 writes `grant_witness/test_predictions.csv`, which 05 and 06 read | 05 is now consistent with 04 |
| b4 | Cell 12 used a stale `df` | GW 03 | removed | none |
| b5 | `ablation_runs` redefined, so the Emb "Metadata only" model had no state | GW 04 cells 68/73 | `psar.gw.gw_conditions`; the no-state variant is kept as an explicit extra row in GW 07 | see a11 |
| b6 | Cells with undefined names (spaCy "proper noun strip" cells 150–162; evaluation cells with undefined `cv`; confusion cell 75 with a stale `pipe`) | GW 04 | dropped (masking is done in GW 06 §8) | none on paper |
| b7 | Grouped-CV labels came from Python `hash()`, which is salted per process, so the folds were not reproducible | `general/revision` | `psar.gw.gw_groups` (deterministic) | GW Table A2 grouped values shift by ≤ 0.001 in the mean |
| b8 | `from banned_words import add_flagged_column`: ImportError | DRP 01 | `psar.keywords.add_flagged_column_vectorized` (and an alias in the `banned_words.py` shim) | none downstream |
| b9 | The cell 70 reload of `02_dgf.parquet` dropped `title_norm`, giving a KeyError in cell 94; cell 65 wrote to the working directory | DRP 02 | DRP 02 | none |
| b10 | Read a non-existent `03_03_…parquet` (FileNotFoundError); `title_topic` NaN for all rows under pandas ≥ 3 | DRP 03 | DRP 03 (`.assign(title_topic=g.name)`) | none on models |
| b11 | Embeddings SHAP panel reused the TF-IDF `sv` and a stale `meta_pre` | DRP 06_01 cell 127 | DRP 06_01 §6 | Figure 4 embeddings 95.8% → 49.4% (a1) |
| b12 | The non-federal pool read the federal file again (100% federal broad pool, 14 duplicated identifiers) | DRP 05 cell 24 | DRP 05 (upstream); offline rebuild in DRP 09 §10 | ≤ 0.0056 (a13) |
| b13 | PU scores attached by position to an unshuffled frame, and nearest-neighbour similarities indexed by a re-sorted index | DRP 08 cells 23/37/45 | DRP 08 (score and carry IDs on `pu_sample`) | Original top candidates, the high-tier agency breakdown (NOAA 2,517, Census 2,086, …) and the nearest-neighbour check were wrong. Tier counts and holdout figures were unaffected. |
| b14 | SVC unseeded; cupy imported at module level | DRP 08 | `SVC(random_state=bag_seed)`; cuML optional | deterministic CPU runs |
| b15 | Output names did not match the inputs of the next step (files renamed by hand) | DRP 04 | DRP 04 writes `04_*_nomic.parquet` | none |
| b16 | The class-mean TF-IDF vectoriser was fit on all records, including the test set | DRP 07 | fit on the training split only | descriptive tables only |
| b17 | `l1_ratio` ignored (the "L1" models were L2). Under scikit-learn 1.9 the same code would silently fit true L1. | GW 04, DRP 06_01 | explicit L2/liblinear with an honest label | none (a10) |
| b18 | LightGBM bootstrap used float32 metadata (0.9416) instead of the Table 3 matrices (0.9426) | `general/revision/robustness_analyses.py` | GW 06 reads 04's float64 predictions | GW Table A4 LightGBM row |
| b19 | Colab / Google Drive paths, `sys.path` hacks, a personal e-mail in DataCite requests, unpinned portal scrape, uncached API responses | all notebooks; DRP 01 | `psar.paths`; `DATACITE_MAILTO`; `PORTAL_REF` with the commit SHA recorded; DataCite cache | none |

**Known bugs documented but deliberately not fixed** (fixing them would change the frozen data):

- **Case-sensitive `total_*` keyword counts in the committed files.** For EPA, `has_flagged_terms_total` is 0.0075
  stored vs 0.948 recomputed. See `psar.keywords` and DECISIONS D5.
- **DRP 02 `get_best_abstract`.** NaN handling quirk and the drop of dgm-sourced rows.
- **DRP 01 double merge.** The DataCite merge ran twice in the original, producing `_x/_y` columns.
- **Exclusion rule.** Records are excluded by title OR identifier OR slug (a12).

## (c) Remaining limitations and parts that cannot be reproduced offline

**c1. PU learning (paper §4.3, Figure 5, §5 "93.5%").**

The full run needs `data_rescue_project/00_data/05_nondrp.parquet` (268,100 rows with embeddings, several GB). It is
not committed, and nothing in the repository can rebuild it without the data.gov dump and a GPU. A text-only
`05_nondrp_text.parquet` would be enough for the paper's TF-IDF PU run. The fixed DRP 05 writes it, but it has not been
generated yet.

Without either file, DRP 08 runs in SMOKE mode on a 14,016-record stand-in pool. Its outputs are not paper results.
Even with the file, a CPU sklearn run will not equal the original cuML GPU run bit for bit. Estimated runtime is 0.5–1 h
for 115 bags on 10 cores, plus 30+ min for the 200-bag diagnostic; this has not been measured.

The convergence diagnostic (115 bags) was run on Nomic embeddings and then applied to the TF-IDF run.

On the December 2026 snapshot the PU pool *is* committed (`snapshots/2026-12/05_unlabeled_text.parquet`), and DRP 08
runs in FULL mode offline (about 28 min on a CPU), with the diagnostic in the TF-IDF space (DECISIONS D49). Those
numbers are not the paper's and are not comparable bit for bit (d12).

**c2. Upstream data collection.**

- GW raw CSVs: manual download from grant-witness.us, with no recorded date or hash. The committed copy is the snapshot.
- DRP portal scrape: the original was unpinned, and the live portal has changed (2,972 then vs 2,958 now).
- DataCite responses: the originals were not cached.
- data.gov full dump (`datagov_full.jsonl`): not committed and not recorded at the time. Its provenance has since
  been reconstructed from evidence (a cursor crawl of catalog-beta.data.gov on 22-23 Feb 2026;
  [DATA_CREATION.md §1](DATA_CREATION.md#1-snapshot-2026-02-the-paper-data-reconstructed-provenance)), but the dump
  itself cannot be recovered: the catalogue API has no point-in-time access. The December 2026 crawl is fully
  recorded (`scripts/fetch_datagov_catalog.py`, `snapshots/2026-12/MANIFEST.json`).
- Harvard LIL mirror (`metadata.jsonl`): not committed, no recorded date or checksum.
- LLM-assisted match check (Claude Opus 4.6) and the 20% manual check: frozen in `02_01_all_matches_checked.xlsx`,
  with no log of prompts or outputs.

**c3. Embeddings.**

GW 02 and DRP 04 need a GPU (or hours on CPU) and network access. The Hugging Face model revision was never pinned, and
the committed vectors are GPU fp16, so recomputed embeddings will differ slightly. The committed parquets are canonical.

The GW parquets carry embeddings keyed only by row order, and `grant_id` has 26 duplicates. Any rebuild must join by
position.

**c4. Optuna searches.**

The original searches ran on GPUs (XGBoost cuda, LightGBM gpu, CatBoost GPU). Only their best parameters are used
(`config/*.json`). `RUN_OPTUNA = True` re-searches on CPU and will select different parameters. The DRP CatBoost
searches were interrupted and have no stored parameters.

**c5. Library-version sensitivity.**

- xgboost must be 3.2.0 to match the GW XGBoost cells and the revision CSVs. 3.4.1 shifts them by up to 0.0071.
- scikit-learn must be < 1.11; it was run with 1.9.1. `SVC(probability=True)` is removed in 1.11.
- CPU vs GPU and scikit-learn version differences explain the remaining model-family gaps vs the paper: ≤ 0.0051 for
  DRP broad, ≤ 0.0068 for DRP SA, and up to 0.019 for one GW original-sample cell.

**c6. Keyword features.**

The committed keyword columns come from an older counter version that is not in git history. Re-running GW 01 or DRP 05
produces different `total_*` features (DECISIONS D5).

**c7. Hand-made figures.**

Figures 1 and 2 are diagrams. Figure 1 is in `data_rescue_project/00_figures/drp_preprocessing_*.png`. Figure 2 has no
file in the repository.

**c8. Small or fragile evaluation subsets.**

- **SAMHSA.** One positive in the GW test set, so per-agency results omit it.
- **DRP temporal split (Table A9).** Approximate. It uses the tracker's last-modified date, excludes a January 2026 bulk
  edit (1,237 tracker entries) and unmatched titles, and keeps only 355 positives. On 2026-12 it is also confounded
  with CDC: no positive of the training period is CDC, against 16.7% of the test positives (`temporal_split.csv`
  `cdc_share_*`); report the "temporal without CDC" row (SA 0.696, chance 0.391) next to it.
- **SHAP background.** DRP SHAP shares depend on the random background draw: SA TF-IDF text ranges from 47.5 to 50.5
  over 10 draws.

**c9. Broad-pool label leakage.**

This is a design limitation, not a bug. Broad-pool negatives were chosen to contain no banned words, so text features
partly reconstruct the sampling rule. The paper discusses this in §5.1. The identity baselines show how much a
publisher prior alone achieves: 0.963 on the broad pool vs 0.718 on the same-agency pool
(`data_rescue_project_2026-02/identity_baselines.csv`). On the December 2026 snapshot the broad
negatives still contain no flagged word by construction, so the keyword features still reach AUC 0.72 there (d5).

**c10. Run order and runtimes.**

- GW 06 reads GW 04's outputs, so 04 must run first.
- GW 07 reads 04's CSVs and falls back to `general/revision/results/`.
- DRP 06_01 and 06_02 take about 1 h each on a loaded laptop, mostly the six-family refit; expect 15–20 min on an idle
  machine for 06_02.

## (d) The DRP data snapshots

The DRP study now has two data snapshots: `2026-02` (the paper data) and `2026-12` (a re-crawl of 19 Dec 2026 with
corrections C1-C11, the default). How each was made is in [DATA_CREATION.md](DATA_CREATION.md), the decisions in
[DECISIONS.md](DECISIONS.md) D40-D67, the numbers side by side in
`results/data_rescue_project/snapshot_comparison.csv` and [RESULTS.md §7](RESULTS.md#7-results-on-the-2026-12-snapshot).
Items d2-d5 are problems of the **paper data** that the new snapshot corrects or measures; the rest are caveats of
the **new snapshot**, mostly found by the independent verification of the build and of the analyses.

### Problems of the paper data (2026-02)

**d1. Provenance reconstructed, not recorded.** The February dump was a cursor crawl of catalog-beta.data.gov between
22 Feb 17:18 and 23 Feb 03:21 UTC (evidence: record schema, the site's own count of 514,352 in exactly that window).
Paging details and drift during the crawl are unknown.

**d2. Access-level shortcut.** The paper's pools did not filter on access level. In the broad pool 770 of 1,313
negatives (59%) are non-public metadata stubs against 23 of 1,313 positives (2%); in the SA pool 96 of 1,201
negatives (8%). The access-level SHAP group takes 14.5% (TF-IDF + metadata) and 10.3% (embeddings + metadata) of
the broad-pool attribution, and access level alone gives AUC 0.74 in an unfiltered December pool. Part of the
paper's broad "metadata" signal is therefore "is this a public dataset with real content", not rescue risk. The new
snapshot keeps public records only (C1): broad metadata-only LR 0.967 → 0.943, access-level share 0.

**d3. Survivor bias.** Of the 1,313 frozen positives, 183 are not re-located in December 2026 (173 have no matching
record left; d11): HIFLD (DHS) 145, CDC 10, VA 6, FHFA 6, BTS 3, HUD 3, others ≤ 2
(`snapshot_relocation_not_found_publishers.csv`). The 2026-12 results
therefore describe rescued datasets that *survived* on data.gov, and the HIFLD cluster that dominated the paper's
false negatives (30% of them, DRP 07) is gone. The disappearance is itself a finding, but it makes the snapshots
differ in their positives, not only in their corrections. Negatives also turned over: 16% (broad) and 23% (SA) of
the February negatives are no longer listed (`snapshot_feb_overlap.csv`).

**d4. Case-sensitive keyword counts** (c6, DECISIONS D5) are kept in the paper data; the new snapshot recomputes all
keyword features case-insensitively (C4).

**d5. The broad negatives encode their sampling rule** in both snapshots (no flagged word by construction): the
keyword features reach AUC 0.72 in the 2026-12 broad pool. This is the paper's §5.1 limitation and is unchanged.

### Caveats of the new snapshot (2026-12)

The committed 2026-12 build is **pool schema 3** (DECISIONS D55-D66; built at commit c18bb48, `MANIFEST.json`
`pool_schema_version` 3), and every 2026-12 result comes from it. The revised paper reports these results (D67).
Items marked **Fixed** give the numbers of that build; items marked **Open** are not fixed.

**Open items to state in the paper** (details below):
- *Survivor bias* (d3): the 2026-12 positives are the rescued datasets still listed in December; 183 are gone,
  including the whole HIFLD collection.
- *Post-event edits* (d7): positive text is December text; known notices are stripped, other edits cannot be undone.
- *Sub-agency identity in SA* (d18): reduced but not removed; the raw publisher string still gives 0.732, and text
  CV grouped by publisher string gives 0.620.
- *PU precision unknown* (d12): the holdout measures how many rescued datasets are found, not how many High-tier
  records are really at risk; coverage outside CDC is 74.2%.
- *Optimistic tuned CV* (d17): TF-IDF is fitted outside the CV folds of the family search.
- *Single-split noise* (d21): one 439-record test split; differences of a few hundredths between snapshots or builds
  are within the noise.
- *NCHS file stubs among the SA negatives* (d22): 438 of the 1,096 SA negatives are ftp.cdc.gov file entries, a
  record type no positive has; the effective chance level of the rest of the SA test set is 0.62, not 0.50.

**d6. Fragmented publisher strings (CDC). Fixed (one agency key); the sub-agency effect is reduced but open
(d18).** The re-harvest replaced many publisher strings: 601 relocated positives have a different publisher string,
and CDC records now carry centre names (NCHS, NCIPC, ...), Socrata account e-mails (e.g. `aso7@cdc.gov`) or
people's names. The 1,336 CDC records of the SA pool carry 53 raw publisher strings (2 in 2026-02;
`publisher_string_grouped_cv.csv`). The schema-1 build sampled the SA
negatives per raw string, so CDC sub-accounts were matched separately, and 06_02 / 07 and 09 used two different
publisher keys and two CDC definitions (D53).
- *Fix.* One definition now lives in `psar.drp` (D56).
  - `is_cdc`: bureau code 009:20, or an HHS record whose publisher matches `CDC_PUBLISHER_RE` or whose identifier /
    landing page is on cdc.gov.
  - `agency_key`: CDC as one key; FEMA 024:070, AmeriCorps 485:00 and NASA 026:00 merged by bureau code or
    publisher pattern; since schema 3 a federal record of a single-agency organisation takes the organisation name
    (VA offices, EPA offices and regions, NCSES into NSF, ...; D64), and generic strings ("Office of the Secretary")
    are qualified with the organisation; otherwise the publisher string with a trailing "(ACRONYM)" and "/"
    separators normalised.
    Bureau codes are not used in general, because they are inconsistent within publishers (VA 029:00/15/25/40, BTS
    021:00/021:04/010:25).
  - Records of HHS offices hosted on data.cdc.gov (e.g. HHS ASPA) count as CDC, as their February publisher string did.
- *Where it is used.* The agency key is the PRIMARY publisher identity everywhere on 2026-12:
  - 05b samples the SA negatives per agency (and, since schema 3, per publisher string inside it; D63);
  - 06_02, 07 and 09 use it for the publisher prior, the per-publisher error table, the publisher-grouped CV and
    leave-one-publisher-out;
  - the raw string is a secondary row ("Publisher string (raw) only", "Publisher prior (raw string)").
  - 2026-02 keeps the raw publisher string, as published.
- *Result.*
  - Keys: 38 agencies in the SA pool (115 raw strings) and 101 in broad (245) (`snapshot_comparison.csv`).
  - Balance: every SA agency is exactly balanced (|negatives − positives| summed over agencies: 0; 37 in schema 2,
    638 in schema 1; `snapshot_sa_strata.csv`).
  - Identity baselines (test AUC-PR, `identity_baselines.csv`): SA agency key 0.450 (below chance by design, because
    each agency's negatives match its positives), raw string 0.732; broad 0.921 / 0.936.

**d7. Post-event text edits in the positives. Fixed.** Positive text comes from the December crawl (C7), so agency
edits made after the rescue leak in. The schema-1 pools had "Updated on <date> to comply with the President's
Executive Order 14168" in 22 positives (CDC NCIPC, v-safe, NCHS) and in no negative.
- *Fix.* 05b strips the notice from every catalogue record before the funnel (`psar.catalog.strip_agency_boilerplate`;
  any other sentence citing EO 14168 is stripped too), so positives, negative candidates and the PU pool are treated
  the same; 08 applies it to the positives it reads (D57).
- *Counts* (`MANIFEST.json` `text_cleaning`): 24 catalogue records, 22 positives, 0 negatives, 2 PU records. "14168"
  now occurs 0 times in the broad, SA and PU pools.
- *Effect.* In the schema-1 critic check, removing the sentence changed text-only test AUC-PR by less than 0.0003.
- *Remaining.* Some scrubbed wording ("age/gender" → "age/sex") cannot be undone. `positives_relocated.parquet` keeps
  the unstripped text: any new consumer of that file must strip it, as 05b and 08 do.

**d8. Harvest artefacts and other non-input columns. Open (by design).** These columns separate the classes but are
**not** model inputs (asserted for `HARVEST_ARTEFACT_COLS`); any "use all columns" analysis would pick them up.
- Broad (`snapshot_univariate_auc_pools.csv`): `has_spatial` 0.75, `n_themes` 0.75, `has_issued` 0.71,
  `has_temporal_info` 0.70, `days_since_harvest` 0.67, `modified_year` 0.66.
- SA: `n_distributions` 0.71, `modified_year` 0.69.
- `dcat_modified` reflects edits made after the event and must stay out of the models.

**d9. Bookkeeping columns in the pool files. Fixed.** The schema-1 pools carried `old_identifier`, `old_slug`,
`old_title`, `old_publisher` and `match_key`, set only for positives.
- *Fix.* 05b drops these and every other bookkeeping column (`psar.catalog.POOL_BOOKKEEPING_COLS`, listed in
  `MANIFEST.json` `pool_columns_dropped`). Each pool now has 77 columns, and 05b asserts that no column is filled for
  one class only (`label_only_columns` is empty for both pools).
- The dropped columns stay in `positives_relocated.parquet`; 09 reads `old_title` / `old_publisher` from there by
  slug.
- Note: the paper pools (2026-02, frozen) have two such columns, `desc_len` and `desc_norm`, set for one class only
  by the upstream 03/05 notebooks. They are not model inputs either.

**d10. Collection children and near-duplicates. Dedup order fixed; near-duplicates across the split measured.**
- *Collection children* are kept (C3): 53 of 1,096 positives (4.8%), 195 broad negatives (17.8%) but only 4 SA
  negatives (`snapshot_pool_composition.csv`), and 19,629 records of the PU pool (`MANIFEST.json`). `is_child` is
  not a model input (univariate AUC 0.56 broad).
- *Near-duplicates across the split.* The frozen positive list is not de-duplicated, but the negatives come from the
  de-duplicated pool, so in SA a near twin in training is itself a label signal. A test record has a training
  *text twin* if its TF-IDF cosine to some training record is at least 0.9 (09 §10b, `twin_free_test.csv`):

  | Pool | Test records with a twin | of the positives | of the negatives | Text LR: all / twin-free (chance) / twins |
  |---|---|---|---|---|
  | Broad | 149 of 439 (33.9%) | 87 of 219 (39.7%) | 62 of 220 (28.2%) | 0.988 / 0.969 (0.455) / 1.000 |
  | SA | 123 of 439 (28.0%) | 89 of 219 (40.6%) | 34 of 220 (15.5%) | 0.895 / 0.865 (0.411) / 0.921 |

  Purging the twins from training (1,270 broad and 1,400 SA training records left) gives 0.985 and 0.882 on all
  test records and the same twin-free scores (0.969 and 0.866): the twins add about 0.02-0.03 to the headline, and
  the models do not depend on them. The series checks agree: series-grouped CV costs at most 0.019 in SA and 0.002 in
  broad (`grouped_split.csv`); purging every test series from training changes text-only test AUC-PR by at most
  0.001, while the SA test records of unseen series score 0.803 against 0.895 for all (`series_unseen_test.csv`).
  The twin-free SA value depends on the TF-IDF settings used to define a twin (for example with English stop words
  it is a few hundredths lower), so quote it as approximate.
- *Template duplicates* survive the near-dedup because their titles differ: identical TAMU ADCP descriptions and
  TIGER/Line groups among the broad negatives, and 43 identical VA State Summary descriptions among the positives.
- *Representative choice. Fixed.* `dedup_group` now sorts stably by description length with `slug` as tie-break
  (D58). The verify stage re-ran the near-dedup on sorted, shuffled and reversed input: each gives the same 168,071
  slugs as the saved PU pool. 84 of the 168,071 differ from the schema-1 build.

**d11. Relocation counts. Fixed.** The schema-1 relocation was greedy over the positive list. As a result 3 positives
with an exact identifier match were reported as not found, and 4 HIFLD positives were kept through a title match to
another organisation's record.
- *Fix.* `relocate_positives` applies each key to all still unmatched positives before the next key (order-independent,
  tested), and a title match counts only within the same organisation (D58).
- *Result* (`snapshot_relocation_summary.csv`, `MANIFEST.json` `positives`): identifier 1,083, slug 32, title (same
  organisation) 15, so 1,130 relocated.
- *Not relocated: 183*, each with a `not_found_reason` in `positives_relocation.csv`:
  - 173 have no matching record;
  - 5 are duplicate entries of the frozen list whose record went to their twin;
  - 5 titles exist only under another organisation (`title_other_org`: 4 HIFLD layers now listed by the DOT / FGDC,
    1 NOAA "Wrecks and Obstructions").
- *Modelling positives.* C1 drops 30 and C2 drops 4, leaving **1,096** (1,100 in schema 1).
- *Unchanged.* One "not found" HUD LIHTC positive exists under an ArcGIS-URL identifier.

**d12. PU learning is not comparable across snapshots. The holdout is fixed; CDC dominance and precision are
open.**
- *Not comparable.* The 2026-02 numbers come from an unseeded cuML GPU run on a 268,100-record pool of all access
  levels with 1,313 positives and a Nomic-space diagnostic (115 bags). 2026-12 is a seeded CPU run on 167,978 public
  records with 1,096 positives and a TF-IDF diagnostic (155 bags). The paper's composite ranking with an embedding
  centroid is not available (the PU pool has no embeddings, by design); the TF-IDF centroid is used.
- *Holdout fixed (D59).* The random holdout was optimistic: 74 of its 220 positives share a dataset series with a
  training positive, and all 74 score above 0.60. On 2026-12, 08 now holds out 20% of the positives' series
  (`GroupShuffleSplit` on `series_key`, seed 42): 887 training / 209 held-out positives (`pu_summary.csv`), with no
  series shared.
  - Headline: 91.9% of the held-out positives score above 0.60 (mean 0.906).
  - Random split, kept as a comparison (`holdout_random_*`, `pu_holdout_split_comparison.csv`): 88.6% (mean 0.888);
    100% for the 74 with a series sibling in training, 82.9% for the other 146.
- *Open: CDC dominance.* The grouped holdout is 68% CDC (143 of 209), and those positives all score above 0.60 (mean
  0.987). The 66 non-CDC held-out positives reach only **74.2%** above 0.60 (mean 0.732). This is why the grouped
  figure is higher than the random one. `pu_summary.csv` (`holdout_cdc_*`, `holdout_noncdc_*`) and
  `snapshot_comparison.csv` carry the CDC / non-CDC rows. Quote the non-CDC share next to the headline.
- *Open: precision.* The holdout measures recall (how many rescued datasets reach the High tier), not precision.
  The PU pool has no labelled negatives, so how many of the 6,337 High-tier records are really at risk is unknown.
  The top 100 candidates are 85% federal (85 federal, 11 state, 4 city) and the High tier 78.4% federal
  (`pu_summary.csv`).
- *Minor.* The `same_collection_as_positive` flag misses 2 parent records of positive children (NCSES-NTEWS,
  NCSES-GSS; neither is in a pool).

**d13. Library versions and determinism. Open.**
- The 06_02 stage found that the committed 2026-02 SA XGBoost cells (`sa_model_comparison.csv`) were produced with
  xgboost 3.4.1, not the pinned 3.2.0: under 3.2.0 they differ by up to 0.0036 (LinearSVC by about 2e-5). The
  committed files were left as they are. The same probably applies to the 2026-02 broad XGBoost cells.
- The liblinear L1 variants in 06_02 (`sa_lr_variants.csv`) have no `random_state` and jitter by about 1e-4 between
  runs (none is a paper number). The committed 2026-12 `sa_lr_variants.csv` comes from a separate refit run and
  differs from the 06_02 notebook output by that much.
- Re-tuned parameters (D51, D66) are reproducible for a given machine and library set, not across machines. The
  schema-3 SA search ran 3 trials at a time in threads (`trial_n_jobs=3`), so the search itself is not
  bit-reproducible; refitting the stored parameters is (the verify stage matched the CSVs exactly). The
  `*_model_comparison.csv` refits depend on the sorted training indices (D17), as for 2026-02.
- The build is deterministic on this machine: re-running 05b on the same commit gave byte-identical pools, including
  the MPS embeddings. Changing the SA pool changes the embedding batches, so the broad pool's embeddings moved in the
  last float32 digits between schema 2 and 3 although its rows did not change.

**d14. Notebook outputs to tidy. Mostly fixed.**
- *Fixed.* 06_01 writes the `paper_*` comparison columns and the "max |test AUC-PR − paper|" line only on 2026-02
  (`if PAPER`, as 06_02). It was re-run, so the 2026-12 CSVs no longer carry them. The only `paper_*` columns left
  on 2026-12 are in `sa_table6_terms_check.csv`, which is 06_02's deliberate check of the published term list.
- *Fixed (D60).* "Best tuned family" summaries (06_01 / 06_02 key results, snapshot comparison) now pick the family
  with the highest 5-fold **CV** AUC-PR on the training split (`psar.evaluation.best_family`) and report its test
  AUC-PR, instead of picking on the test set. The rows are labelled "selected by CV AUC-PR".
- *Open.* `broad_shap_group_shares.csv` keeps the `emb_meta_pct_original_bug` column for schema compatibility; it is
  meaningless on 2026-12.
- *Open.* The popularity ablation reuses parameters tuned *with* popularity. `sa_popularity_ablation.csv` lists the
  metadata-only LR row twice (TF-IDF and embeddings) and lacks `cv_aucpr_with`, which the broad file has. On the
  schema-3 pools every SA change is between −0.008 and +0.004, except the metadata-only MLP, which gains 0.030
  without popularity (`sa_popularity_ablation.csv`).
- *Kept.* Two 2026-02 outputs exist that are not paper results: `data_rescue_project_2026-02/sa_popularity_ablation.csv`
  (its XGBoost "with" values are xgboost 3.2.0 refits and differ slightly from the committed comparison) and
  `series_unseen_test.csv`. They are committed as supplementary robustness outputs on the paper data, and
  `snapshot_comparison.csv` reads the first. Neither is quoted as a paper number.

**d15. Records of the build. Fixed.** The schema-1 `MANIFEST.json` lacked the Python version and platform, and
recorded a build from uncommitted code.
- *Fix (D55).* The manifest now records:
  - `runtime`: Python 3.12.9, macOS arm64;
  - `package_versions`: e.g. scikit-learn 1.9.1, xgboost 3.2.0, lightgbm 4.7.0, optuna 5.1.0, duckdb 2.0.1,
    torch 2.16.0, sentence-transformers 6.3.0, transformers 5.27.1;
  - the git commit (c18bb48 for the schema-3 build; 979250d for schema 2), `code_dirty` false, `code_dirty_files` empty, and the code state at the start of the
    build.
- The top-level `dirty` flag is true only because generated results and notebook outputs were modified.
- 05b refuses to build from uncommitted code (`src/` or the cell sources of 05a / 05b); `PSAR_ALLOW_DIRTY_BUILD=1`
  overrides it with a warning.
- `duckdb==2.0.1` is pinned in `requirements.txt`.

**d16. Cost of re-tuning. Open.** The schema-3 searches took 275.3 min (broad) and 587.2 min (SA) of wall time
(19.4 and 19.2 h summed over studies; notebook outputs and `*_optuna_summary.csv`) on a heavily loaded 10-core
machine, so the notebooks ran about 5.5 h and 11.1 h. That is well over the planned 3 h per pool; pruning cut only
186 of 900 broad and 139 of 900 SA trials. XGBoost on dense TF-IDF dominates the sequential search; with trials in
threads (SA) HistGradBoost and the MLP became the slowest (Python GIL). Later runs refit the stored parameters.

**d17. TF-IDF is fitted outside the CV folds of the family search and the refit CV.** `psar.drp.table3_matrices`
fits the TF-IDF vocabulary and IDF weights (and the metadata scaler) on the whole training split; the Optuna
objective (`psar.models.run_optuna`) and the reported `cv_aucpr` of the model-family comparison then cross-validate
on these fixed matrices, so each validation fold has contributed to the vocabulary / IDF it is scored with. The
fit is unsupervised (no labels), the test split is never involved, and the test numbers are unaffected; only the CV
numbers (and therefore the tuning and the CV-based family selection) are slightly optimistic. Moving the TF-IDF into
a per-fold pipeline would need the search code to take raw text instead of matrices and a re-tune of both pools
(4-6 h each), so it was not changed. The LR baselines and refits of 06 / 09 use `drp_pipe`, which fits TF-IDF inside
each fold.

**d18. SA pool: sub-agency identity is a partial shortcut. Reduced (pool schema 3); open.** Matching negatives per
agency (d6) removed the agency signal but not the sub-agency one: in schema 2 a prior on the raw publisher string
reached test AUC-PR 0.814 (`identity_baselines.csv` at af34c9d). Schema 3 matches the SA negatives per publisher
string inside each agency where candidates exist (DECISIONS D63).
- *What remains.* The rescue took almost whole data.cdc.gov accounts and centres, and what is left of them is
  mostly excluded as the same series, so their strings cannot be balanced while keeping every positive
  (`snapshot_sa_strata.csv`, positives / negatives): `aso7@cdc.gov` 101 / 18, `wja0@cdc.gov` 100 / 2, the NCIPC
  unintentional-injury string 46 / 2, Environmental Public Health Tracking 12 / 0, and NCHS the other way, 147 / 465
  (318 of the 406 top-up negatives; 438 of the 465 are ftp.cdc.gov file stubs, d22). The generic stratum "centers for disease control and prevention" (156 / 105)
  merges two raw strings, because `normalize_publisher` drops a trailing "(CDC)"; the raw strings inside it are not
  balanced. 46 of 108 strata (256 positives) are exactly balanced; Σ|negatives − positives| over strata is 812.
- *Evidence* (2026-12, schema 3):
  - The raw-string prior gives **0.732** on the SA test set (agency key 0.450; `identity_baselines.csv`).
  - CV grouped by raw publisher string: SA text-only 0.925 → **0.620** (fold SD 0.25); CDC records only 0.957 →
    0.682; on a subset with equal rescued and non-rescued records per string (1,214 records, 71 strings) 0.876 →
    **0.527** (chance 0.5) (`publisher_string_grouped_cv.csv`). Text ranks records well within a publisher string it
    has seen and close to chance on an unseen one.
  - The text model (TF-IDF + metadata) scores 0.933 on the 265 CDC test records and 0.688 on the 34 "Other" test
    records (`sa_error_by_publisher.csv`). The most confident false positives are 5 NNDSS tables of `aso7@cdc.gov`
    (`sa_error_records.csv`).
  - The top not-rescued TF-IDF terms are NCHS boilerplate ("center health", "health statistics", "national center";
    `sa_error_class_terms.csv`). They come from the NCHS ftp.cdc.gov file stubs among the negatives (d22).
- *Consequences.* SA scores fell from schema 2 (af34c9d) to schema 3: text-only LR 0.952 → 0.895, best
  CV-selected tuned family 0.966 → 0.929, and the test AUC-PR of all 30 tuned cells fell by 0.020-0.063 while their
  CV moved by −0.033 to +0.006 (`sa_model_comparison.csv` at both commits). Single cells are within the noise of one
  split (d21), but the consistent fall fits part of the schema-2 score being string vocabulary. Outside CDC, text-only gives 0.846
  (chance 0.506); trained without CDC and tested on CDC it gives 0.541 (chance 0.500) (`cdc_removed.csv`). The
  agency-grouped CV gives 0.551 for unseen agencies (`publisher_grouped_cv.csv`).
- *Not done.* Capping the positives of each string at its matched negatives would remove the string signal by
  construction but drop 406 of the 1,096 positives. Keeping the bracketed acronym in `publisher_stratum` would split
  the generic CDC stratum; it would need a rebuild and re-runs of 06_02-09.

**d19. "State Summaries Review Team" is its own agency. Fixed (pool schema 3).** `agency_key` kept this VA publisher
(NCVAS; `org_name` Department of Veterans Affairs, no bureau code) and "National Center for PTSD" apart from VA, so
the schema-2 SA pool had 29 positives against 10 negatives for it. Since schema 3 a federal record of a single-agency
organisation takes the organisation name (DECISIONS D64): VA is one agency with 127 positives and 127 negatives,
and "State Summaries Review Team" is a stratum inside it (29 / 10, the 10 candidates it has; `snapshot_sa_strata.csv`).
Three of its records are still among the 31 SA false positives of TF-IDF + metadata in 07 (`sa_error_records.csv`).

**d20. One broad negative is the same Socrata dataset as a positive. Open (minor).** The broad training negative
"SARS-CoV-2 wastewater dataset/API" has the identifier
`https://data.cdc.gov/Public-Health-Surveillance/CDC-Wastewater-Data-for-SARS-CoV-2/j9g8-acpt`; the positive "CDC
Wastewater Data for SARS-CoV-2" has `https://data.cdc.gov/api/views/j9g8-acpt`. Same Socrata id, different URL form
and title, so the identifier, slug, title and series checks of 05b miss it (`05_broad.parquet`). It is one
mislabelled training record of 2,192; the SA pool has none. The PU pool contains 5 such records, one for each CDC
wastewater positive (SARS-CoV-2, influenza A, H5, Mpox, RSV), not flagged as related records, so they are scored
as ordinary candidates. *Fix (not done):* a 05b rule that excludes
negatives sharing a Socrata 4x4 id with a positive in any URL form, then a rebuild.

**d21. Differences on one test split are noisy. Open (by design).** Every 2026-12 test number comes from one
stratified 80/20 split (seed 42) with 439 test records. The 95% bootstrap interval of the SA text-only LR is
0.849-0.935 (`bootstrap_ci.csv`), and on this split every tuned SA model with text scores 0.007-0.032 below its own
5-fold CV mean (`sa_model_comparison.csv`). The changes between 2026-02 and 2026-12, and between the schema-2 and
schema-3 builds, mix real changes of the data with the noise of one split: the SA text-only LR moved 0.915 → 0.952 →
0.895 over 2026-02, schema 2 and schema 3, with overlapping intervals. Report CV means or bootstrap intervals with
any comparison, and do not interpret a difference of a few hundredths in a single cell.

**d22. SA pool: 40% of the negatives are NCHS ftp.cdc.gov file stubs. Open.** 438 of the 1,096 SA negatives
(40.0%) have an `ftp.cdc.gov` identifier, all with the publisher "National Center for Health Statistics (NCHS)".
They are catalogue entries for single files (titles such as "Nat2022us", "Fetal2012PS", "Table121", short
generated descriptions). No positive is of this kind: the 147 NCHS positives are data.cdc.gov tables
(`05_sa.parquet`). The paper pools (2026-02) contain no ftp.cdc.gov record.
- *Cause.* The schema-2 and schema-3 samplers fill each agency's shortfall inside the agency. The CDC strings the
  rescue took almost whole have few candidates (d18), so 318 top-up negatives go to NCHS, whose 1,101 candidates
  are mostly these stubs.
- *Effect.* "Same agency" does not mean "same kind of record" for CDC. The stubs are trivially separable: on the
  canonical split all 86 test stubs score below every positive with text-only LR. AUC-PR is therefore unchanged
  without them (0.895), but the other 353 test records have a prevalence of 0.62, so that is the effective chance
  level against which the SA text score should be read. The NCHS term list in `sa_error_class_terms.csv` and part of
  the within-CDC score reflect this record type, not rescue risk.
- *Fix (not done).* Exclude file-level stubs (ftp.cdc.gov identifiers, or more generally records whose title is a
  file name) from the negative candidates in 05b, then rebuild and re-run 06_02-09 (about 12 h with the search).
  Until then, quote the SA text score with this caveat, or report it on the test records without stubs.
