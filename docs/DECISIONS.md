# Decisions made during the reproducibility overhaul

This document is for the paper authors. It lists every judgement call made while rebuilding the repository into
executed notebooks plus a shared package (`src/psar`). Each entry gives:

- the decision
- why it was made
- the alternative that was considered
- the effect on the numbers

The entries are numbered and ordered roughly by how much they matter for the paper. Where each number now comes from is
in [RESULTS.md](RESULTS.md). The paper statements that changed are in [KNOWN_ISSUES.md](KNOWN_ISSUES.md). Notebook
and data details are in [PIPELINE.md](PIPELINE.md) and [DATA.md](DATA.md).

## Decisions you may want to revisit

These change what the paper should say, or they encode a choice that the authors may prefer to make differently.

1. **Canonical GW sample = corrected full sample (10,700 grants, EPA included)**, not the original complete-case sample
   (D1). Every GW model number changes. The paper's numbers are still reproducible in `grant_witness/07_original_sample_check`.
2. **`start_year` dropped from GW features** (D2). The "+ temporal" refit row and the temporal SHAP group disappear.
3. **Committed keyword-risk columns kept as they are**, including the old case-sensitive `total_*` counts (D5). The
   alternative is to recompute them with the current function. That would change EPA keyword features a great deal.
4. **Figure 4 is now the corrected and symmetric version** (D12, D13). Broad embeddings: 49.4%, not 95.8%. SA
   embeddings with the same metadata as TF-IDF: 69.2%, not 94.6%. The published values are reproduced in side columns.
5. **GW Table 4 and DRP Table 6 regenerated with default C=1** (D14). The published coefficients cannot be reproduced
   by any code. If you remember the model that produced them, it can be swapped in.
6. **The committed (buggy, 100% federal) broad pool stays canonical.** The corrected 99/1 pool is only a sensitivity
   analysis in DRP 09 (D23).
7. **PU ranking defaults to PU score only and the broad pool** (D25). The paper's "composite" ranking and its
   "same-agency" PU pool are options (`RANK_BY`, `POOL_SCOPE`) whose definitions we had to invent.
8. **GW SHAP uses exact linear SHAP**, not `shap.LinearExplainer` with a 100-row background (D11).
9. **CatBoost is not part of any model comparison** (D9). The paper does not report it, but App. F could be read as
   implying it.
10. **Table 15 CV columns are off by default** (`RUN_MODEL_CV = False`, D10).
11. **The DRP default is now the December 2026 snapshot** (D40), with corrections C1-C11 (D41-D50), and **the
    revised paper reports it** (D67). The paper data (2026-02) is unchanged and still reproduced exactly; every DRP
    headline is given for both.
12. **Publisher identity on 2026-12 is one agency key** (D55, D56, D64), and the SA negatives are matched per agency
    and, inside each agency, per publisher string where candidates exist (D63, pool schema 3). The agency-only
    baseline is uninformative in SA (0.450); the raw publisher string still gives 0.732, because the rescue took
    almost whole data.cdc.gov accounts (KNOWN_ISSUES d18). Matching every string exactly would drop 406 of the 1,096
    positives; we kept all positives and report the string-grouped CV instead (SA text 0.925 → 0.620; D65).
13. **Popularity explained the SA "metadata hurts" result** (D47) on 2026-02 and the schema-1 build. With matched
    negatives the effect is gone on 2026-12 (all metadata +0.011, CI −0.004 to +0.026).
14. **The 2026-12 PU headline uses a series-grouped holdout** (D59). Its 91.9% depends on CDC; quote the non-CDC
    74.2% with it (both in `pu_summary.csv`).
15. **The temporal split is confounded with CDC** (D65): no training-period positive is CDC, against 16.7% of the
    test positives. Report the "temporal without CDC" row next to it.

---

## A. Samples, data and features

### D1. GW canonical sample: corrected full sample

- **Decision.** All GW notebooks 03–06 use `psar.gw.load_gw("full")`:
  - concatenate the four agencies with abstracts (11,434 rows)
  - `drop_duplicates('abstract')` → 10,700 rows
  - `train_test_split(df.index, test_size=0.2, random_state=42, stratify=target)` → 8,560 / 2,140
  - impute financial values with the training-set median; code a missing `org_state` as "missing"

  The original complete-case sample (`load_gw("paper")`) is used only in `07_original_sample_check`.
- **Why.** The original notebook parsed start dates in a way that failed for every EPA record. All 616 EPA grants and
  2,844 NIH grants without a start date were then dropped as incomplete, *after* the split, leaving 5,761 / 1,431 and
  no EPA. Most dropped NIH rows are positives: start date is missing for 85.8% of NIH positives but 39.3% of NIH
  negatives (`gw_start_date_missing_by_agency.csv`). The sample was therefore selected on the outcome.
- **Alternative considered.** Keep the paper sample as canonical so that the published numbers stand. Rejected,
  because the sample is a bug artefact. It is kept, fully reproducible, as a check.
- **Effect.** All GW model numbers change. Prevalence goes from 0.173 to 0.269. Examples:
  - TF-IDF text-only LR: 0.8955 → 0.8329
  - TF-IDF + all metadata: 0.9734 → 0.9073
  - SHAP text share: 46.5% → 54.0%
  - NIH false negatives: 1→24 becomes 66→119

  Text-only baselines (Table 4) are the same on both samples.

### D2. `start_year` is not a GW feature

- **Decision.** No temporal feature group in the corrected sample. The "+ temporal" refit row is dropped.
- **Why.** Whether the start date is missing encodes the outcome at NIH: 85.8% of NIH positives vs 39.3% of
  negatives. The draft revision text says 98% of *terminated* NIH grants, a subset of the positive class.
  Median imputation would turn that missingness into leakage.
- **Alternative considered.** Keep it with a missing indicator. That would be explicit leakage.
- **Effect.** The temporal row of Table 13 and the 2.0% / 1.8% temporal SHAP share no longer exist. The original sample
  in GW 07 keeps `start_year`.

### D3. GW imputation and the "missing" state category

- **Decision.** Financial NaNs (1.6% of grants) are imputed with training-set medians. A missing `org_state` becomes
  its own category.
- **Why.** The corrected sample keeps incomplete rows instead of dropping them.
- **Alternative considered.** Complete-case analysis, which is the original behaviour and the source of the D1 problem.
- **Effect.** Part of the D1 change.

### D4. Text encoding: latin1 reads and mojibake frozen

- **Decision.** GW raw CSVs are still read with `encoding='latin1'`. The resulting mojibake in the committed
  `01_*.csv` and `02_*_nomic.parquet` files is left as it is.
- **Why.** The embeddings were computed on the mojibake text. Fixing the encoding would mean recomputing embeddings on
  a GPU, and every GW number would move a little.
- **Alternative considered.** Re-read as UTF-8 and recompute. Not done.
- **Effect.** None. The committed data stay canonical.

### D5. Committed keyword-risk columns are canonical

- **Decision.** The executed notebooks use the keyword columns exactly as stored in the committed data files. They are
  not recomputed. The bug is documented in `psar.keywords` and `general/util/banned_words.py`, but not fixed.
  `banned_words.py` is now a shim that re-exports `psar.keywords`, and the function body is unchanged.
- **Why.** The stored `total_*` counts were produced by an older, case-sensitive version of the counter, while the
  `unique_*` counts are case-insensitive. EPA abstracts are entirely upper-case, so the effect is large there:
  `has_flagged_terms_total` is 0.0075 stored vs 0.948 recomputed. The current function is case-insensitive for both.
  Recomputing would change the GW keyword group, the keyword baselines (GW 0.341, DRP 0.677 / 0.563) and the DRP flagged
  features.
- **Alternative considered.** Recompute everything with the current function and report the shifts. That is the more
  correct choice scientifically, but the published numbers would no longer be reproduced.
- **Effect.** Published keyword numbers are reproduced exactly. Re-running the upstream GW 01 or DRP 05 produces
  different `total_*`, `has_flagged_terms_total`, `avg_repetition` and `flagged_ratio` columns. Smoke-run shifts:
  mean `total_flagged_terms_total` goes from 0.010 to 17.71 for EPA and from 8.21 to 9.76 for NIH.

### D6. Upstream steps are not executed; committed intermediates are canonical

- **Decision.** GW 01–02 and DRP 01–05 are cleaned, fixed and documented, but not executed by default. Guards:
  `RUN_EMBEDDINGS = False`, `REFRESH_SCRAPE = False`, `RUN_THRESHOLD_SENSITIVITY = False`. DRP 05 writes its pools to
  `00_data/rebuild/` (gitignored) so that a rerun never overwrites the committed files. The committed embedding parquets
  (nomic, GPU fp16) are canonical. Unchanged cells keep their stored outputs; edited cells were cleared.
- **Why.** These steps need network access, manual downloads of several GB, a GPU, or an LLM.
- **Alternative considered.** Re-execute everything. Not possible offline.
- **Effect.** None on the published numbers. Smoke runs reproduced:
  - GW 01: shapes and columns
  - DRP 01: 2,713 DOIs
  - DRP 02: the 1,313 positive set
  - DRP 05: all engineered columns

### D7. Optuna: refit stored best parameters on CPU

- **Decision.** The executed notebooks load `config/{gw,drp_broad,drp_sa}_optuna_best_params.json` and refit each
  model family on CPU. All GPU flags are removed. The search itself is still there behind `RUN_OPTUNA = False`
  (`psar.models.run_optuna`). It is CPU-capable, but takes hours.
- **Why.** The original searches ran on GPUs. The DRP best parameters existed only in notebook outputs and in paper
  Tables 19 and 21. They were transcribed to JSON and checked: 384 values, with one mismatch in the paper (Table 21).
- **Alternative considered.** Re-run the searches on CPU. The results would be different parameters and different numbers.
- **Effect.** Small CPU vs GPU and library-version differences:
  - DRP broad Table 18: max 0.0051
  - DRP SA Table 20: max 0.0068
  - GW original sample: 35 of 36 Table 3 cells within 0.01; the outlier is HistGB TF-IDF Text at 0.019

### D8. Library pins: xgboost 3.2.0, scikit-learn < 1.11 (run with 1.9.1), Python 3.12

- **Decision.** Pin xgboost to exactly 3.2.0. Use scikit-learn below 1.11; the run used 1.9.1.
- **Why.**
  - xgboost 3.2.0 reproduces the revision CSVs exactly. 3.4.1 is deterministic but different: GW Text Emb 0.8409 vs
    0.8338, and Metadata 0.9330 vs 0.9300.
  - scikit-learn 1.11 removes `SVC(probability=True)`, which the PU learner relies on.
- **Alternative considered.** Accept the latest xgboost and update the numbers. Rejected: the revision tables were
  produced with 3.2.0.
- **Effect.** Under any other xgboost, the GW XGBoost cells (Table 3, Table 15, Table A1) move by up to about 0.007.

### D9. CatBoost not refit

- **Decision.** CatBoost is not in any model comparison. Its search code runs only if CatBoost is installed and
  `RUN_OPTUNA = True`.
- **Why.** Both DRP CatBoost searches were interrupted, so no parameters were stored. The paper does not report CatBoost.
- **Alternative considered.** Run a new CPU search. That would be a new result, not a reproduction.
- **Effect.** None on the paper.

### D10. `RUN_MODEL_CV = False` in GW 04

- **Decision.** By default the GW model-family comparison reports test AUC-PR and ROC-AUC only.
- **Why.** The Table 15 CV columns cost about 5 times as much (6 families × 8 conditions × 5 folds). They are not
  needed for Table 3 or the revision tables.
- **Alternative considered.** Compute them always.
- **Effect.** The Table 15 CV columns are not in `gw_model_comparison.csv` unless you set the flag to True.

## B. Feature attribution and term tables

### D11. GW SHAP: exact linear SHAP instead of `shap.LinearExplainer`

- **Decision.** Figure 3 shares are computed as mean |coef × (x − training mean)| per feature, summed per group
  (`psar.evaluation`).
- **Why.** For a linear model this is the exact SHAP value. `LinearExplainer` with a random 100-row background only
  approximates it and depends on the draw. The revision used the exact form.
- **Alternative considered.** Reproduce the original LinearExplainer calls.
- **Effect.** On the original sample, the published Figure 3 is reproduced within 0.5 pp (46.0 vs 46.5).

### D12. DRP broad SHAP: bug fixed, original background reproduced

- **Decision.** Fix original cell 127, which reused the TF-IDF model's SHAP values (`sv`) and a stale preprocessor for
  the embeddings panel. Otherwise keep `shap.LinearExplainer` and the original background sampling sequence:
  `RandomState(42)`, three draws in the original order. Two extra columns are added:
  - `emb_meta_pct_original_bug` re-creates the bug and gives 95.79
  - a training-mean background column checks sensitivity to the background
- **Why.** The published 95.8% is an artefact of the bug.
- **Alternative considered.** Switch to exact linear SHAP as in D11. Not done, so that the TF-IDF panel stays
  comparable with the paper.
- **Effect.** Broad embeddings panel: embeddings 49.4%, flagged 20.5%, access 10.3% (paper: 95.8 / 0.2 / 0.2). The
  TF-IDF panel is within 0.3 pp of the paper.

### D13. DRP SA SHAP: the same metadata for both representations

- **Decision.** The canonical SA panel gives the TF-IDF model and the embeddings model the same full metadata set. The
  original asymmetric set-up is reproduced in `*_original` columns: the embeddings model had a reduced metadata set
  without flagged-term and text-property features.
- **Why.** With different feature sets, the two panels are not comparable. The 94.6% embeddings share was mostly caused
  by removing the competing groups.
- **Alternative considered.** Keep the original as canonical.
- **Effect.** SA embeddings share 69.2%, not 94.6% (flagged 12.4%, text properties 13.8%). The original configuration
  reproduces 94.6.

### D14. GW Table 4 and DRP Table 6 regenerated with default C

- **Decision.** No code in the original repository produced either table: the grep for 5.026, 3.401 or 9.562 finds
  nothing. Both are regenerated from one fixed model:
  - TF-IDF: 10k features, 1–2 grams, sublinear, English stop words
  - `LogisticRegression(class_weight='balanced', max_iter=5000)` with default C=1
  - fit on the training split
- **Why.** A defined, reproducible model is better than guessing.
- **Alternatives considered.** Use the Table 4 baseline's grid-searched C. Search for a C that matches the published
  coefficients. Neither can be justified from the code.
- **Effect.**
  - GW: 17 of 20 published adverse terms recovered; duke 3.55 vs 5.03.
  - DRP broad: 9 of 20 terms; top coefficient 2.11 vs 9.56.
  - DRP SA: 8 of 20 terms; veterans and housing are negative.

  `sa_table6_terms_check.csv` lists each published term's SA coefficient.

### D15. "L1" logistic-regression variants

- **Decision.** Each notebook reproduces its own original run.
  - GW 04 and DRP 06_01: the original `LogisticRegression(l1_ratio=1.0, solver='liblinear')` with the default
    `penalty='l2'` ran under a scikit-learn that ignored `l1_ratio`, so the model was L2. It is now written as an
    explicit L2/liblinear model and labelled "LR-CV-L2 (liblinear)". The old label is kept in `original_label`.
  - DRP 06_02: the stored outputs prove the original SA run used true L1. It ran in a newer environment. It is kept as
    true L1.
- **Why.** Under scikit-learn 1.9.1 the same code fits true L1, which would silently change the GW and broad numbers.
- **Alternative considered.** Use the same penalty everywhere. That would change published numbers.
- **Effect.** All published baseline numbers are reproduced. The App. H labels "GW Embeddings L1" and "DRP Broad
  TF-IDF L1" are actually L2.

### D16. Which baseline variant feeds Table 4

- **Decision.** The originals printed four LR variants per input and the paper picked one by hand. The variant that
  matches the published CV, test and C values is chosen explicitly (the `TABLE4_CHOICE` dict in DRP 06_01 and 06_02;
  GW 04 fits only the chosen variants):
  - Keywords: LR-CV-L2 lbfgs, C=0.001
  - GW TF-IDF: L2 lbfgs, C=2
  - GW Embeddings: L2 liblinear, C=2
  - DRP broad TF-IDF: L2 liblinear, C=50
  - DRP Embeddings: L2 lbfgs, C=5
  - DRP SA TF-IDF: L2 lbfgs, C=5

  All variants are saved in `*_lr_variants.csv`.
- **Effect.** Table 4 and App. H are reproduced exactly.

## C. Splits, seeds and determinism

### D17. Sorted training indices in DRP

- **Decision.** `train_idx = np.setdiff1d(all, test_idx)`, which is sorted, as in the original notebooks.
- **Why.** The inner `GridSearchCV(cv=5)` is unshuffled, and the shuffled CV folds also depend on row order. Sorted
  order is needed to reproduce the best C values and the Table 18 CV values.
- **Effect.** Exact reproduction of Table 4 / App. H for DRP.

### D18. GW "Metadata only" row, embeddings columns

- **Decision.** In `gw_lr_refit.csv` the embeddings "Metadata only" row copies the TF-IDF row. Metadata-only has no
  text, so the two should be equal; the revision did the same. GW 07 adds an extra row, "Metadata only (no
  org_state)", which reproduces the paper's 0.6975 / 0.8768.
- **Why.** The paper's value came from a reused variable: original cell 68 redefined `ablation_runs`, so its
  "metadata" model had no state.
- **Effect.** The paper's Emb metadata value is explained and reproduced. The canonical value is the full-metadata model.

### D19. GW 06 reads Table A1 and the LightGBM predictions from GW 04

- **Decision.** GW 06 does not refit the six model families. It reads `gw_model_comparison.csv`,
  `gw_within_agency_aucpr.csv` and `test_predictions.csv` from 04, and asserts that they exist.
- **Why.** This avoids a duplicate 20–40 minute refit and two copies of Table A1 that could diverge. An earlier version
  that refit them agreed to 1e-5.
- **Effect.** **06 must run after 04.**

### D20. Deterministic GW groups for grouped CV

- **Decision.** `psar.gw.gw_groups` labels groups (shared title or grant ID) with integers via
  `factorize`, in order of first appearance.
- **Why.** The revision used Python `hash()` of tuples. That hash is salted per process, so the grouped folds changed
  from run to run.
- **Effect.** GW Table A2 grouped values change slightly. TF-IDF text 0.8143 ± 0.0024 (revision 0.8153 ± 0.0078),
  text+meta 0.9035 (0.9037), embeddings 0.7912 (0.7903). Random CV and all DRP values are unchanged.

### D21. Bootstrap RNG replay and LightGBM dtype

- **Decision.** The revision used one module-level `default_rng(42)` for GW, then broad, then SA. DRP 09 replays the
  2,000 GW draws before the DRP calls, so the DRP CIs match bit for bit. The GW LightGBM bootstrap row uses 04's
  float64 predictions.
- **Why.** Exact agreement with the revision. Also, the LightGBM row should match the Table 3 value (0.9426); the
  revision cast metadata to float32 and got 0.9416.
- **Effect.** The GW LightGBM row is 0.9426, CI 0.927–0.956 (revision 0.9416, 0.925–0.956). Everything else is exact.

### D22. Leave-one-agency-out: one within-agency reference fit

- **Decision.** The within-agency random-split reference reuses the single text-only fit instead of refitting per agency.
- **Effect.** Identical numbers, less runtime.

### D23. Corrected broad pool in DRP 09; committed pool stays canonical

- **Decision.** Cell 24 of DRP 05 read the federal pool twice, so the "non-federal" draw was 14 more federal rows that
  duplicated identifiers. This is fixed in the upstream notebook. The committed `05_broad_nb.parquet` (100% federal)
  stays canonical for 06_01 and 09 (07 uses the same-agency pool, which the bug does not affect).
  DRP 09 §10 rebuilds the intended pool offline:
  - start from the committed `05_c0_nonfed_nb.parquet`
  - replace the 14 buggy rows with `nonfed.sample(14, random_state=42)` (7 City, 4 State, 3 County)
  - re-apply the seed-42 shuffle
  - check that every engineered column matches `05_broad_nb`
- **Why.** Changing the canonical pool would break exact reproduction of Tables 3–5, 14, 18 and Figure 4 for a change
  that turns out to be immaterial.
- **Alternative considered.** Switch all broad analyses to the corrected pool.
- **Effect.** Largest change over 18 refit cells: 0.0056 (text + completeness 0.9807 → 0.9751). Text only
  0.9747 → 0.9746; publisher baseline 0.963 unchanged.

### D24. The original GW sample is reproduced with its bugs intact

- **Decision.** `psar.gw.load_gw("paper")` deliberately repeats the original behaviour:
  - the date parse that fails for EPA
  - `start_year` as a feature
  - dropping incomplete rows after the split (5,761 / 1,431)

  The corrected parse (ISO8601) is used only by `load_gw("full")`.
- **Why.** GW 07 has to show that the submitted numbers come from this sample.
- **Effect.** GW 07 reproduces the paper's refit within 0.0044 and Figure 3 within 0.5 pp. Its drop table
  (`original_sample_dropped_rows.csv`) shows what was lost: 616 EPA, 2,852 NIH, 1 NSF and 39 SAMHSA rows.

## D. PU learning (DRP 08)

### D25. PU notebook: alignment fix, SMOKE mode, CPU, new options

- **Decision.**
  - (a) Score `pu_sample` (the pool shuffled with seed 0) and carry `identifier` / `pool_row` on that frame. There is
    no positional re-attachment. This fixes both original misalignments.
  - (b) Inputs are tried in this order: `05_nondrp.parquet`, then `05_nondrp_text.parquet` (text only; written by the
    fixed DRP 05), then **SMOKE mode**. SMOKE uses the committed 14,016-row non-federal pool, 5 bags and a 20-bag
    diagnostic. It prints a banner, adds a `mode` column, and appends `_SMOKE` to every output name (gitignored).
  - (c) Sklearn `SVC(probability=True, random_state=bag_seed)` runs on CPU via joblib. cuML is used only if it is
    installed.
  - (d) `RANK_BY = "pu"` (default, as in the original) or `"composite"`: the mean of the percentile ranks of the PU
    score and the embedding-centroid cosine similarity (TF-IDF centroid if no embeddings are available).
  - (e) `POOL_SCOPE = "broad"` (default) or `"same_agency"` (the pool restricted to DRP org_names).
  - (f) `RUN_EMBEDDING_PU = False`: that run is not in the paper.
- **Why.**
  - The original attached scores to the wrong records, so every per-record result was wrong.
  - `05_nondrp.parquet` (268,100 rows) is not committed.
  - The paper describes a composite ranking and a same-agency PU pool that the code never implemented, and the paper
    does not define the composite.
- **Alternatives considered.** Fail when the input is missing. Pick a different composite formula (e.g. a weighted
  sum). The formula used is one reasonable reading of the paper; please confirm or replace it.
- **Effect.** No paper PU number can be regenerated without `05_nondrp*.parquet`. Even with it, a CPU run will not
  reproduce the cuML run's 0.931 / 0.991 exactly. Tier counts and the holdout evaluation in the original outputs were
  unaffected by the misalignment; the top candidates and the per-agency high-tier breakdown were wrong.

## E. Evaluation notebooks

### D26. DRP 07 (SA error analysis)

- **Decision.**
  - The embeddings model is the raw-embedding LR from Table 5 (0.8900). The original used a StandardScaler + LR model
    (0.8563) that matches no paper number.
  - The class-mean TF-IDF vectoriser is fit on the training split only. The original fit it on all records, including
    the test set.
  - The top coefficients come from the text-only TF-IDF LR.
  - Added: a publisher-prior baseline, a flagged-ratio CV, a quantified outcome profile and per-publisher error rates.
- **Effect.** Errors shared by all three models change from 17 FP / 18 FN to 21 FP / 41 FN. All paper numbers are
  reproduced exactly.

### D27. GW 05 rebuilt from `test_predictions.csv`

- **Decision.** The original 05 read a predictions file that no longer exists and an orphan `03_full.csv`. 05 is now
  driven by 04's `test_predictions.csv`, joined on `row_id` with an assert on the label. Kept: confusion counts, Table
  A3, the state effect, a boilerplate check and error examples. Dropped: the per-agency ablation in cell 35 (a
  different within-agency set-up on stale data), per-agency SHAP, and the TF-IDF vs embedding scatter.
- **Effect.** Table A3 is exact. The boilerplate claim is tested quantitatively for the first time.

### D28. GW 07 original-sample check

- **Decision.** This is a separate notebook. It contains the paper sample, the LR refit, the six-family refit
  (`RUN_MODEL_COMPARISON = True`, about 20 min) and SHAP / per-agency errors, shown side by side with the paper and the
  full sample. It reads the full-sample results from 04's CSVs, falling back to `general/revision/results/`.
- **Effect.** Shows that the submitted numbers can be regenerated.

## F. Upstream notebook fixes (behaviour-preserving)

### D29. DRP 03: `title_topic` restored

- **Decision.** Under pandas 3, `groupby.apply` drops the grouping column. Fixed with `.assign(title_topic=g.name)`.
- **Why.** The committed `05_broad_nb` has `title_topic` 100% NaN.
- **Effect.** No modelling effect; DRP 05 does not use the column.

### D30. DRP 02

- **Decision.** Fixed the reload in cell 70 that caused a KeyError later in a clean run. Section 6 reads
  `02_01_all_matches.parquet` instead of the in-memory `matches`. The cell 65 output now goes to `00_data`. Added the
  971 / 574 crosstab. The quirk in `get_best_abstract` with NaN values, and the drop of dgm-sourced rows, are documented
  but **not fixed**, because fixing them would change the frozen positive set.

### D31. DRP 01

- **Decision.**
  - Fixed the `add_flagged_column` ImportError.
  - The portal is fetched at a resolved commit SHA (`PORTAL_REF`), and the SHA is recorded.
  - DataCite responses are cached.
  - The personal e-mail address was removed; the `DATACITE_MAILTO` environment variable replaces it.
  - `REFRESH_SCRAPE = False` uses the committed snapshot.

  The double `_x/_y` merge is kept and explained.

### D32. GW 01

- **Decision.** Fixed the `dfs` list/dict mix-up and the CDC KeyError. CDC is popped before the keyword features are
  computed and written without flag columns, exactly as in the committed file.

### D33. Embedding notebooks (GW 02, DRP 04)

- **Decision.** `RUN_EMBEDDINGS = False`. Device chosen automatically (cuda > mps > cpu); fp16 only on cuda.
  `max_seq_length = 1024` kept (the paper says 8,192). `MODEL_REVISION` is left unpinned, as in the original; set it
  to a Hugging Face commit to pin it. DRP 04 output names now match what 05 and 08 read.

## G. Repository and outputs

### D34. Results are committed

- **Decision.** `results/**/*.csv` and `results/figures/*.png` are committed, so readers can check numbers without
  running anything.
- **Not committed:**
  - SMOKE outputs (`*_SMOKE.*`)
  - generated Word tables (`results/tables/`)
  - rebuilt pools (`00_data/rebuild/`)
  - large optional inputs (`05_nondrp*.parquet`, `datagov_full.jsonl`, `metadata.jsonl`)

### D35. `general/revision/` kept unchanged

- **Decision.** The revision scripts and their frozen CSVs stay as they are. They are the reference the notebooks
  were checked against, and the notebooks supersede them.
- **Alternative considered.** Delete them. Rejected, because they document how the revision tables were made.

### D36. Exploratory and dead cells dropped

- **Decision.** Cells that produce no paper item and were dead ends were removed. The full lists are in each
  notebook's header. The main ones:
  - **GW 04.** Removed:
    - the exploratory cells 123–149, some of which had undefined variables
    - the broken spaCy name-stripping cells 150–162 (replaced by token masking in 06)
    - duplicate SHAP cells
    - the vocabulary sweep
    - plain LR-L1 / LR-L2 variants
  - **GW 03.** Removed the PCA-by-status plot, t-SNE coloured by keyword counts, and the write of `03_full.parquet`
    (nothing reads it). t-SNE now runs on a 2,000-grant sample.
  - **DRP 06_01 / 06_02.** Removed:
    - the interrupted vocabulary sweeps
    - unused-feature exploration
    - top-token SHAP bar plots (the RNG draws are kept so that the sequence is preserved)
    - duplicate printouts
    - commented-out CatBoost code
  - **DRP 08.** Removed Colab, the `.npy` cache, the unused 25k random baseline and duplicated GPU/CPU functions.
- **Effect.** None on paper numbers.

### D37. Repository clean-up

- **Removed:** Office lock files (`~$*.xlsx`), a stray screenshot, and `general/EDA IS Template`.
- **Kept local only (gitignored):** the manuscript `.docx`, `general/tables/`, and the draft revision text and tables
  (`general/revision/proposed_text.md`, `revision_tables.{md,docx}`).

### D38. Output names and study aliases

- **Decision.**
  - GW outputs are prefixed `gw_`.
  - The revision's combined DRP robustness CSV is split into `cdc_removed`, `leave_one_publisher_out` and
    `temporal_split`.
  - `publisher_grouped_cv` renames GW-oriented columns: `aucpr` → `aucpr_unseen`, and the
    within-agency-random-split column → `aucpr_seen`.
  - `psar.io` accepts `"drp"` as an alias of `"data_rescue_project"`.

### D39. Warning handling

- **Decision.** Three warnings are silenced:
  - convergence warnings in LR grids
  - joblib/loky "worker stopped" warnings, which come from machine load
  - the sklearn 1.9 `SVC(probability=True)` FutureWarning, including in the joblib workers

  Errors are never hidden. shap's "subsampling to 100" message is left visible.

## H. The December 2026 data snapshot (DRP)

These decisions were made when the data.gov catalogue was re-crawled and the DRP analyses were re-run on it. The
procedure, the funnel and the evidence for each correction are in [DATA_CREATION.md](DATA_CREATION.md); the results
are in [RESULTS.md §7](RESULTS.md#7-results-on-the-2026-12-snapshot). C1-C11 are the corrections named there.

### D40. Two named data snapshots; the new one is the default

- **Decision.** DRP data and results are organised by snapshot: `2026-02` (the paper data, the committed files in
  `data_rescue_project/00_data/`, unchanged) and `2026-12` (the 19 Dec 2026 crawl,
  `data_rescue_project/00_data/snapshots/2026-12/`). `PSAR_DRP_SNAPSHOT` (default `2026-12`) or
  `make ... SNAPSHOT=<id>` selects one. Results: `results/data_rescue_project/` = 2026-12,
  `results/data_rescue_project_2026-02/` = paper (moved with `git mv`); figures: `results/figures/drp_*.png` =
  2026-12, `results/figures/2026-02/` = paper. `scripts/make_tables.py` always builds the paper tables from 2026-02.
- **Why.** The user asked for correct analysis on fresh data rather than a strict re-run, but the paper's numbers
  must stay reproducible and checkable (`tests/test_results_consistency.py` now reads the 2026-02 folder).
- **Alternative considered.** Overwrite the paper data, or keep the new data in a separate branch. Rejected: either
  loses the side-by-side comparison.
- **Effect.** None on 2026-02 (re-runs of 07 and 09 with `PSAR_DRP_SNAPSHOT=2026-02` give a zero git diff; 06_01 and
  06_02 reproduce their CSVs except for the xgboost-version issue in KNOWN_ISSUES d13). Every DRP number in README is
  now given for both snapshots.

### D41. Keep the frozen positive list and relocate it (C7)

- **Decision.** The 1,313 checked positives of February are looked up in the December crawl by identifier (within
  the same organisation), then slug, then unique normalised title; their metadata and text come from the December
  record. Positives that cannot be found are dropped and reported (183 in the schema-2 build, D58).
- **Why.** No new LLM coding (user decision). Positives and negatives must come from the same catalogue copy,
  otherwise every field the re-harvest changed separates the classes. The organisation constraint is needed because
  identifiers are reused ("500"/"700": CPSC in February, DOJ in December).
- **Alternative considered.** Keep February metadata for positives (mixes two catalogue copies); include not-found
  positives with February text (they have no December record to be a counterpart of the negatives).
- **Effect.** Schemas 2 and 3 (D58): 1,130 relocated (86.1%), 1,096 after C1/C2 (schema 1: 1,134 and 1,100). No HIFLD
  positive is left (145 not relocated; KNOWN_ISSUES d3).

### D42. Public records only (C1)

- **Decision.** Positives, negatives and the PU pool keep only records with normalised `access_level == "public"`.
- **Why.** In 2026-02 the broad negatives were 59% non-public against 2% of positives; access level alone separated
  the classes (provisional December pool: AUC 0.74; 2026-02 SHAP share 14.5% / 10.3% in the broad pool). Non-public
  records are mostly metadata stubs, so the feature measured "is a real public dataset", not rescue risk. The raw
  DCAT field is empty for 104,716 public records (mostly Census TIGER), so the normalised field is used.
- **Alternative considered.** Keep all records and drop the access-level feature (the stub records would still
  differ in description length, landing page, licence).
- **Effect.** 30 relocated positives dropped; the access-level group is constant; broad metadata-only LR 0.967 →
  0.943 (schemas 2 and 3; `broad_refit.csv`).

### D43. Datasets only (C2)

- **Decision.** Keep `type == "dataset"`; drop `data_series` (505) and `data_service` (79).
- **Why.** Series and services are aggregations or APIs, not datasets a rescuer would archive as such.
- **Effect.** 4 positives dropped.

### D44. Series, collections and children (C3)

- **Decision.** The DRP 03 near-dedup is re-applied unchanged. Negatives additionally exclude every record that
  shares an identifier, slug or normalised title with a positive, or is in a positive's dataset series or collection;
  the PU pool keeps those records but flags them, and 08 scores them separately. Collection children are **kept**.
- **Why.** A record of the same series as a rescued dataset is a near-copy; labelling it "not rescued" is label
  noise. Children were to be excluded only if positives were rarely children; they are not (4.8% of positives vs
  8.2% of public datasets, mostly CMS OEDA dated versions).
- **Alternative considered.** Exclude children wholesale (would drop 53 positives and many legitimate negatives).
- **Effect.** 93 records removed from the negative candidates. Positives are still not de-duplicated among
  themselves (frozen list), so series-grouped CV matters (D48).

### D45. Keyword features recomputed for 2026-12 (C4)

- **Decision.** For 2026-12 every keyword feature is computed with the current case-insensitive `psar.keywords`.
  For 2026-02 the committed columns stay as they are (D5).
- **Why.** The committed columns came from an older case-sensitive counter (`total_*` vs `unique_*` disagree on 102
  broad and 179 SA rows). A new snapshot has no reason to inherit that bug.
- **Effect.** `has_flagged_terms_total == has_flagged_word_total` on every 2026-12 row. Keyword baselines (schema 3):
  broad 0.677 → 0.741, SA 0.563 → 0.544 (`*_text_baselines.csv`).

### D46. Pool composition (C5)

- **Decision.** Broad negatives match the positives' federal / non-federal mix (1,082 + 14). SA negatives used the 05
  procedure (distribution-matched draw plus proportional top-up), grouped by the raw December publisher string in
  schema 1 and by agency in schema 2 (D56); since schema 3 they are matched per publisher string inside each agency
  (D63).
- **Why.** The 2026-02 broad pool was 100% federal because of the cell-24 bug (D23); matching the positives' mix is
  what the original code intended. Keeping the SA procedure unchanged keeps the pools comparable.
- **Effect.** Both broad classes are 98.72% federal. The schema-1 SA match on raw publisher strings unbalanced the
  agencies (D53, KNOWN_ISSUES d6); schema 2 matched agencies (D56) but not CDC centres; schema 3 also matches
  publisher strings where candidates exist (D63, KNOWN_ISSUES d18).

### D47. Feature audit; harvest artefacts; popularity ablation (C6)

- **Decision.** Harvest/source artefacts (`has_spatial`, `last_harvested_date`) are listed in
  `psar.drp.HARVEST_ARTEFACT_COLS` and asserted not to be model inputs. Every column's univariate AUC is audited in
  both pools (flag > 0.9). `popularity` (page views) stays an engagement input, with an ablation without it.
- **Why.** A feature that encodes how a record was harvested rather than what the dataset is would be a shortcut.
- **Effect.** Schema 3: no input exceeds 0.72 (broad, keyword features, by design) or 0.69 (SA, `desc_length`;
  `MANIFEST.json` `feature_audit_max_auc`). The feature set of `psar.drp` is unchanged. Popularity ablation on
  schema 3: broad within ±0.005 everywhere; SA −0.008 to +0.004, except the metadata-only MLP, which gains 0.030
  without popularity (`*_popularity_ablation.csv`). In schema 1 removing it raised the SA LR by 0.024 to 0.038 (very
  skewed page views hurt the linear models after standardisation); with matched negatives that effect is gone, and
  SA "all metadata" no longer lowers the LR (0.895 → 0.906). On 2026-02 it remains: 0.885 → 0.901 without
  popularity.

### D48. Evaluation: same split, series-grouped CV first (C9)

- **Decision.** Keep the 80/20 stratified seed-42 split as the primary result; report series-grouped CV as the first
  robustness check in 09, plus `series_unseen_test` (test records whose series is or is not in training; training
  purged of every test series). Bootstrap with a fresh `default_rng(42)` on 2026-12; the GW RNG replay is kept only
  for 2026-02.
- **Why.** Comparability with the paper, while measuring the near-duplicate risk of the frozen, non-deduplicated
  positive list (35.6% of rescued records sit in multi-record series).
- **Effect.** Schema 3: series-grouped CV costs at most 0.002 (broad) and 0.019 (SA; TF-IDF text 0.018, text +
  metadata 0.019, embeddings 0.016; `grouped_split.csv`).

### D49. PU learning on the public-only pool (C10)

- **Decision.** FULL mode on `05_unlabeled_text.parquet` (167,978 records after removing the 93 flagged records,
  which are scored separately), TF-IDF SVM bags as before, the bag count from a convergence diagnostic run in the
  same TF-IDF space (155 bags), centroid similarity in TF-IDF space, `RANK_BY = "pu"`, fixed seeds, CPU sklearn.
- **Why.** The user decided not to embed the whole catalogue; the original diagnostic used Nomic embeddings, a
  different space from the TF-IDF run it set the bag count for.
- **Effect.** Schemas 2 and 3 (identical PU inputs) with the series-grouped holdout (D59): holdout mean / median 0.906 / 0.992, 91.9% > 0.60
  (non-CDC positives 74.2%); High tier 6,337 (3.8% of the pool) (`pu_summary.csv`).

### D50. Embeddings of pool records only, pinned model revision (C11)

- **Decision.** Embed only the distinct pool records (3,283 in schema 3) with `nomic-ai/nomic-embed-text-v1.5` at revision
  `e9b6763…` (remote code `nomic-bert-2048` at `7710840…`), MPS fp32, `max_seq_length` 1024, `"classification: "`
  prefix, as DRP 04. A small shim restores `get_extended_attention_mask`, which transformers 5 removed.
- **Why.** The analyses need embeddings only for the modelling pools; pinning the revision fixes the 2026-02 gap
  (revision never recorded).
- **Effect.** Re-embedded February positives agree with the committed vectors to cosine ≥ 0.9995 (minimum 0.99959).

### D51. Re-tuning on the new pools (C8)

- **Decision.** 06_01 and 06_02 re-run the Optuna search on 2026-12: TPE seed 42, 30 trials per family × condition
  (6 × 5 studies per pool), stratified 5-fold CV on the training split, the paper's search spaces,
  `run_optuna(prune=True)` with `MedianPruner(n_startup_trials=5, n_warmup_steps=1)` on the running fold mean. The 30
  studies run in 5 loky worker processes (longest first), with trials sequential inside a study, so a study does not
  depend on thread timing (`run_optuna(trial_n_jobs>1)` exists but is not bit-reproducible and was not used).
  CatBoost is not installed and was skipped. `RUN_OPTUNA` turns itself on only while the snapshot's parameter file
  is missing (`PSAR_RUN_OPTUNA=0|1` overrides); the stored parameters are then refit.
- **Why.** The stored February parameters were tuned on other data (and on GPUs).
- **Alternative considered.** Reuse the February parameters (not tuned for these pools), or reduce trials to fit the
  planned ~3 h per pool.
- **Effect.** Schema 1: the searches took 4.1 h (broad) and 5.6 h (SA) wall on a heavily shared 10-core machine
  (about 20 and 24 worker-hours; XGBoost on dense TF-IDF dominated); pruning cut only 66 of 900 broad trials, because
  CV scores are tightly bunched. The schema-2 re-tune is D62 and the schema-3 re-tune D66 (the SA search there used
  `trial_n_jobs=3`, so the SA search is not bit-reproducible; the stored parameters are). The stored parameters
  reproduce each study's best CV value on refit. Future searches should cut XGBoost/HGB TF-IDF trials.

### D52. No GPU for tuning

- **Decision.** Tuning runs on CPU.
- **Why.** The machine's GPU is Apple MPS. XGBoost and CatBoost GPU paths need CUDA, LightGBM's GPU path (OpenCL) is
  deprecated on macOS, and scikit-learn models do not use GPUs. The data are small (about 1,750 training rows).
- **Effect.** Parallel studies and pruning (D51) instead.

### D53. Publisher identity on 2026-12: two keys

- **Decision.** In 09 every publisher-based analysis on 2026-12 uses an **agency key** that merges all CDC records
  (identifier, landing page or publisher matching `cdc\.gov|centers for disease control|\bcdc\b|\bnchs\b|national
  center for health statistics`) into "Centers for Disease Control and Prevention"; the raw string is reported as an
  extra row. 06_02 (`sa_identity_baselines`) and 07 ("Publisher prior") use the **raw publisher string**. On 2026-02
  both are the same.
- **Why.** The re-harvest spread CDC over many publisher strings (centres, Socrata account e-mails, people's names):
  in the SA pool the CDC records carry 2 strings in 2026-02 and 52 in 2026-12. The merged key is the like-for-like
  comparison with 2026-02; the raw string is what the model actually sees.
- **Alternative considered.** One key everywhere (recommended for a future pass: merged key primary, raw string
  secondary, moved into `psar.drp`). **Superseded by D55.**
- **Effect (schema-1 build).** SA publisher-only baseline 0.642 (agency key) vs 0.711 (raw string); broad 0.949 vs 0.954. 07 also
  uses its own CDC regex plus bureau code 009:20 (1,037 SA records) instead of 09's pattern (1,060). README and
  RESULTS use the agency key as primary and give the raw value alongside.

### D54. Cross-snapshot comparison table

- **Decision.** `scripts/make_snapshot_comparison.py` (run by `make tables` and `make snapshot-comparison`) writes
  `results/data_rescue_project/snapshot_comparison.csv`: data, pool, baseline, refit, tuned-family, SHAP,
  robustness, error-analysis and PU metrics for 2026-02 and 2026-12 side by side, read from the two results folders,
  the pools and the manifest. The 2026-02 PU values are constants from the original saved run (not recomputable
  offline).
- **Why.** One reproducible place for "what changed", instead of numbers copied into the docs. The per-notebook
  comparisons (`broad_snapshot_comparison`, `sa_snapshot_comparison`, `robustness_snapshot_comparison`) remain.

### D55. One agency key; pool schema 2 (fixes after the verification of the 2026-12 build)

- **Decision.** (1) One publisher identity in `psar.drp`: `is_cdc` and `agency_key` (CDC fragments merged by bureau
  code 009:20, publisher pattern or a cdc.gov identifier / landing page on HHS records; FEMA 024:070, AmeriCorps
  485:00 and NASA 026:00 merged; other publishers by their normalised string). It is the primary publisher key in
  05b (same-agency sampling), 06_02, 07 and 09 on 2026-12; the raw string is a secondary, labelled row. 2026-02 keeps
  the raw string, as published. (2) Pool schema 2 in 05b: EO 14168 notices stripped from all text before the funnel;
  SA negatives drawn per agency; order-independent relocation without cross-organisation title matches; stable
  near-dedup sort; bookkeeping columns dropped from the pools; MANIFEST with python / platform / package versions and
  the code state, and no build from uncommitted code. (3) 08 holds out whole dataset series of the positives
  (headline), the random split is a comparison row. (4) "Best family" = highest CV AUC-PR, not highest test AUC-PR.
  (5) For SNAPSHOT != 2026-12 the Makefile runs scratch copies of the DRP notebooks.
- **Why.** Raised by the independent verification (KNOWN_ISSUES d6, d7, d9-d12, d14, d15): two publisher definitions
  under one label; SA negatives matched on fragments of an agency; a label-pure post-event sentence in positive text;
  label-only columns in the pools; an order-dependent relocation that counted namesake records of other
  organisations; an optimistic PU holdout; model selection on the test set; a manifest that could not pin the code.
- **Effect.** The 2026-12 snapshot was rebuilt with schema 2 at commit 979250d (05a 1.7 min, 05b 6.1 min) and every
  2026-12 analysis was re-run (06_01 and 06_02 with a fresh search, D62). Positives 1,100 → 1,096; pools broad 2,192
  (1,096 / 1,096), SA 2,191 (1,096 / 1,095). The 2026-02 results are byte-identical. The details and numbers of each
  fix are D56-D62. Not changed: TF-IDF fitted outside the CV folds of the family search (KNOWN_ISSUES d17), the CDC
  centre shortcut in SA (d18) and the "State Summaries Review Team" agency key (d19); the last two were addressed
  in pool schema 3 (D63, D64).

### D56. Same-agency negatives matched per agency, with one agency key

- **Decision.** `psar.drp.agency_key` (CDC by `is_cdc`; FEMA, AmeriCorps and NASA merged by bureau code or publisher
  pattern; other publishers by their normalised string) is the grouping of the SA negative sampling in 05b
  (`sample_sa(..., key="agency")`) and the primary publisher key of every 2026-12 analysis. The raw string stays as a
  secondary baseline. CDC centres are not split, and other bureau codes are not merged (VA and BTS use several codes;
  019:20 includes universities).
- **Why.** Schema 1 matched negatives per raw publisher string. The re-harvest had split CDC into dozens of strings,
  so the agency mix of the SA classes drifted apart: CDC 393 negatives against 668 positives, USGS 188 against 97.
  Summed over agencies, |negatives − positives| was 638.
- **Alternative considered.** Match per raw string within CDC as well. Done in schema 3 (D63).
- **Effect** (schema 2, commit af34c9d; superseded by D63 and D64).
  - Sampling: 41 agencies, all with candidates; 1,077 matched + 18 top-up = 1,095 negatives (`MANIFEST.json`
    `sampling`). |negatives − positives| summed over agencies is 37, almost all from "State Summaries Review Team"
    (19, KNOWN_ISSUES d19) and CDC (12).
  - Identity baselines (`identity_baselines.csv`): SA agency key 0.457 (below chance by design), raw string 0.814;
    broad 0.921 / 0.936.
  - SA scores rose (schema 1 → 2): TF-IDF text-only LR 0.926 → 0.952, best CV-selected tuned family 0.947 → 0.966. Adding all
    metadata no longer lowers the LR (0.952 → 0.951; CI of the difference −0.010 to +0.009, `bootstrap_ci.csv`).
    Part of the rise is the CDC-centre shortcut (d18).

### D57. Executive Order 14168 notice stripped from all text before the funnel

- **Decision.** `psar.catalog.strip_agency_boilerplate` removes "Updated on <date> to comply with the President's
  Executive Order 14168" (and any other sentence citing EO 14168) from every catalogue record in 05b before the
  funnel, and 08 removes it from the positives it reads.
- **Why.** It is a post-event edit that appears only in rescued records (KNOWN_ISSUES d7), i.e. label-specific text.
  Removing it from every record treats positives, negatives and the PU pool the same.
- **Effect.** 24 catalogue records changed (22 positives, 2 PU records; `MANIFEST.json` `text_cleaning`); "14168"
  no longer occurs in any pool. The 6 records that mention the star HD214168 are left alone.

### D58. Order-independent relocation, stable near-dedup, no bookkeeping columns

- **Decision.**
  - `relocate_positives` applies each key (identifier within the organisation, slug, normalised title within the
    organisation) to all unmatched positives before the next. A title that exists only under another organisation is
    `title_other_org` and is not relocated.
  - `dedup_group` sorts stably by description length with `slug` as tie-break.
  - 05b drops `POOL_BOOKKEEPING_COLS` from the pools and asserts that no column is filled for one class only.
- **Why.** In schema 1 the greedy relocation depended on list order and kept 4 HIFLD positives through a namesake
  record of another organisation. The dedup representative depended on input order. Label-only columns are a
  standing leakage risk (KNOWN_ISSUES d9-d11).
- **Effect.**
  - Relocation: identifier 1,083, slug 32, title 15; 183 not relocated (173 no record, 5 duplicates, 5 other
    organisation); 1,096 modelling positives (`snapshot_relocation_summary.csv`).
  - Dedup: the same 168,071 slugs whatever the input order.
  - Pools: 77 columns (82 in schema 1).

### D59. PU holdout split by dataset series

- **Decision.** On 2026-12, 08 holds out 20% of the positives' dataset series (`GroupShuffleSplit` on
  `psar.drp.series_key`, seed 42) as the headline. The random 80/20 split is scored by a second set of bags as a
  comparison row. 2026-02 keeps the published random split.
- **Why.** In the random split a third of the held-out positives had a series sibling in training, and those all
  score above 0.60 (KNOWN_ISSUES d12).
- **Effect** (`pu_summary.csv`, `pu_holdout_split_comparison.csv`):
  - The split is 887 training / 209 held-out positives.
  - Grouped holdout: 91.9% above 0.60.
  - Random split: 88.6% (82.9% for the 146 without a series sibling).
  - The grouped figure is higher than the random one because the grouped holdout is 68% CDC. The non-CDC held-out
    positives reach 74.2% (`snapshot_comparison.csv`). Report both.

### D60. "Best tuned family" chosen by CV, not by test score

- **Decision.** `psar.evaluation.best_family` picks the family with the highest 5-fold CV AUC-PR on the training
  split and reports its test AUC-PR. It is used in 06_01, 06_02 and `scripts/make_snapshot_comparison.py`.
- **Why.** Picking the family with the highest test score is model selection on the test set.
- **Effect.** Some picks change (`snapshot_comparison.csv`, `*_model_comparison.csv`):
  - 2026-02 SA Text+Meta TF-IDF: MLP 0.922 (by test it was XGBoost 0.946).
  - 2026-12 Text+Meta TF-IDF: broad MLP 0.993, SA LightGBM 0.966.
  - By test score a different family would win in 5 of the 10 pool × condition cells of 2026-12, always by less
    than 0.006.

### D61. Paper-snapshot runs on scratch copies

- **Decision.** For any `SNAPSHOT` other than 2026-12, the DRP `make` targets execute the notebooks into
  `build/notebooks/<SNAPSHOT>/` (gitignored). The result tables still go to `results/data_rescue_project_<SNAPSHOT>/`.
  `INPLACE=1` forces in-place execution.
- **Why.** The committed notebooks show the 2026-12 outputs; an in-place 2026-02 run overwrote them.
- **Effect.** `make drp SNAPSHOT=2026-02` reproduces the committed 2026-02 tables without touching the notebooks.

### D62. Re-tuning on the schema-2 pools (superseded by D66)

- **Decision.** Both pools were re-tuned on the schema-2 training splits with the D51 settings (30 trials × 30
  studies, TPE seed 42, median pruning, 5 worker processes) and the new parameters stored in
  `config/drp_{broad,sa}_optuna_best_params_2026-12.json`.
- **Why.** The schema-1 parameters were tuned on other pools (in SA, other negatives).
- **Effect.**
  - Search wall time: 279.5 min (broad) and 296.5 min (SA); notebooks 5.5 h and 6.2 h. Pruned trials: 186 / 900
    and 130 / 900 (`*_optuna_summary.csv`).
  - Broad: test AUC-PR fell by 0.002-0.008 in most cells against schema 1 while CV moved by at most 0.003, i.e. a
    different test split, not weaker models. Best CV-selected family: MLP Text+Meta TF-IDF, test 0.993.
  - SA: test AUC-PR rose in 29 of 30 cells. Best CV-selected family: LightGBM Text+Meta TF-IDF, CV 0.959, test 0.966.
  - The verify stage refit 10 cells from the stored parameters and matched the CSVs exactly.

### D63. Same-agency negatives matched per publisher string inside each agency (pool schema 3)

- **Decision.** `psar.catalog.sample_sa_stratified` draws the SA negatives in strata of agency
  (`psar.drp.agency_key`) × publisher string (`psar.drp.publisher_stratum`: `normalize_publisher`, case-folded).
  - *Matched:* each stratum gets as many negatives as it has positives, capped by its candidates.
  - *Top-up:* the agency's shortfall goes to its strata with positives and spare candidates, always to the one with
    the lowest negatives-per-positive ratio; anything still missing comes from the agency's strata without
    positives.
  - Seeded (42) and deterministic. The allocation is saved as `snapshot_sa_strata.csv`, the counts in `MANIFEST.json`
    `sampling`.
- **Why.** Schema 2 matched agencies only. Inside CDC the publisher string (centre, data.cdc.gov account) was very
  unbalanced, and a prior on the raw string reached test AUC-PR 0.814 (`identity_baselines.csv` at af34c9d). The
  publisher string is the finest unit defined for every record. A CDC *centre* cannot be derived reliably: the
  largest positive strings are account e-mails (`aso7@`, `wja0@`, both NNDSS weekly tables) and the generic agency
  name, which carry the agency-wide programme code and a mixed bureau code.
- **Alternatives considered.**
  - Cap the positives of each string at its matched negatives (690 / 690): it removes the string signal by
    construction but drops 406 positives (most of them CDC). Rejected: it changes the population of rescued
    datasets.
  - Match on a coarser derived unit (CDC centre): leaves the raw string, which the model can read, unbalanced.
- **Effect** (`MANIFEST.json`, `snapshot_sa_strata.csv`, `identity_baselines.csv`, `snapshot_comparison.csv`):
  - 1,096 negatives (was 1,095): 690 matched in 108 strata, 380 topped up into strata with positives (318 into NCHS),
    26 from other strata, 0 unfilled. All 38 agencies exactly balanced; 46 strata (256 positives) exactly balanced;
    Σ|negatives − positives| over strata 812.
  - Raw-string identity baseline 0.814 → 0.732; agency key 0.457 → 0.450.
  - SA TF-IDF text-only LR 0.952 → 0.895 (CI 0.849-0.935); best CV-selected tuned family test AUC-PR 0.966 →
    0.929 (HistGradBoost Text+Meta Emb, CV 0.954).
  - The string signal is reduced, not removed: the accounts the rescue took almost whole have few non-rescued
    records left (`aso7@cdc.gov` 101 / 18, `wja0@cdc.gov` 100 / 2; KNOWN_ISSUES d18).
  - The broad pool's rows and values are unchanged; only the last float32 digits of its embeddings moved, because
    the embedding batches changed with the SA pool. The PU pool and the relocated positives are byte-identical.

### D64. Agency key: single-agency organisations and generic strings

- **Decision.** `psar.drp.agency_key` gains two rules after the CDC, bureau-code and publisher-pattern rules: (3) a
  federal record whose `org_name` is a single agency (not in `UMBRELLA_ORGS`: the multi-bureau departments, HUD, and
  the aggregators FGDC and NOAA/IOOS) takes the organisation name, through `ORG_AGENCY_ALIASES`; (4) a publisher
  string that names no agency ("Office of the Secretary", "Unspecified", ...) is qualified with the organisation.
- **Why.** "State Summaries Review Team" (the VA's NCVAS) and "National Center for PTSD" were their own agencies, so
  the first had 29 positives against 10 negatives (KNOWN_ISSUES d19). Generic strings such as "Office of the
  Secretary" merged records of different organisations into one key.
- **Effect.** VA offices, the "Department of Veteran Affairs" typo, EPA offices and regions, NCSES (into NSF), GSA
  services, USITC offices, FHFA, SEC and Census are each one key. Agencies in the SA pool 41 → 38; in the broad pool
  112 → 101 (`snapshot_comparison.csv`). VA is 127 / 127 in the SA pool. The broad agency-key baseline changes from
  0.9208 to 0.9215 (`identity_baselines.csv`). Applied to the paper pools for comparison, the key gives 48 SA and
  109 broad agencies (51 and 120 before; `snapshot_comparison.csv`); the 2026-02 analyses still use the raw string.

### D65. New robustness outputs: sub-agency checks, temporal confound, PU coverage by group

- **Decision.**
  - 09 §10b writes `publisher_string_grouped_cv.csv` (random vs `StratifiedGroupKFold` by raw publisher string, on
    all records, CDC records only, and a subset with equal rescued and non-rescued records per string) and
    `twin_free_test.csv` (test records with and without a training text twin at TF-IDF cosine ≥ 0.9; training
    purged of twins).
  - 09 §9 saves the CDC share of the positives and negatives on each side of every temporal-split row and adds a
    "temporal without CDC" variant.
  - 08 writes the holdout coverage of CDC and non-CDC positives and the org-type mix of the top 100 and the High
    tier into `pu_summary.csv`.
- **Why.** The agency key hides sub-agency identity; near-identical template records inflate a random split; the
  temporal split had no CDC positive in training; the PU headline rests on CDC. Each was a number in the docs that
  no CSV produced.
- **Effect** (2026-12):
  - SA text-only, random → string-grouped CV: 0.925 → 0.620 (fold SD 0.25); CDC only 0.957 → 0.682; equal-per-string
    subset (1,214 records, 71 strings) 0.876 → 0.527. Broad: 0.989 → 0.960.
  - Twin-free test, text: broad 0.969 (chance 0.455, 290 records), SA 0.865 (chance 0.411, 316 records).
  - Temporal, text: SA 0.622 → 0.696 without CDC; broad 0.832 → 0.822. CDC share of positives: 0% in training,
    16.7% in test.
  - PU holdout above 0.60: CDC 100% (143), non-CDC 74.2% (66); top 100 85% federal, High tier 78.4% federal.
  - The string-grouped and twin-free numbers move with the seed and the TF-IDF settings: quote them as approximate.

### D66. Re-tuning on the schema-3 pools

- **Decision.** Both pools were re-tuned on the schema-3 training splits (30 trials × 30 studies, TPE seed 42, median
  pruning). Broad used the D51 setup (5 study processes, trials sequential). SA used 2 study processes with 3
  concurrent trials each (`run_optuna(trial_n_jobs=3)`), because other notebooks were running at the same time. New
  parameters are in `config/drp_{broad,sa}_optuna_best_params_2026-12.json`.
- **Why.** The SA negatives changed (D63). The broad pool's embeddings moved in the last float32 digits, so its
  parameters were refreshed for consistency.
- **Effect.**
  - Search wall time 275.3 min (broad) and 587.2 min (SA; 19.2 h summed over studies); notebooks about 5.5 h and
    11.1 h on a heavily loaded machine. Pruned trials 186 / 900 and 139 / 900 (`*_optuna_summary.csv`; notebook
    outputs). Trial threads helped XGBoost and slowed HistGradBoost and the MLP (Python GIL).
  - Broad: the 20 TF-IDF and metadata studies gave the same parameters as in schema 2; the embedding studies moved
    by at most 0.001 in test AUC-PR. The CV-selected Text Emb family changed from LightGBM to XGBoost on a CV margin
    of 0.0002 (`broad_model_comparison.csv`).
  - SA: the test AUC-PR of all 30 cells is 0.020-0.063 lower than in schema 2 (CV −0.033 to +0.006).
    CV-selected families (test AUC-PR): Text TF-IDF LinearSVC 0.929, Metadata RandomForest 0.910, Text+Meta TF-IDF
    MLP 0.940, Text Emb LightGBM 0.928, Text+Meta Emb HistGradBoost 0.929 (`sa_model_comparison.csv`). On this split every model with text scores below its own CV mean.
  - The SA search is not bit-reproducible (thread timing); refitting the stored parameters is (KNOWN_ISSUES d13).

### D67. The revised paper reports the 2026-12 snapshot

- **Decision.** The DRP results of the revised paper are those of the December 2026 snapshot (pool schema 3,
  `results/data_rescue_project/`). The 2026-02 results stay committed, byte-identical, and reproducible
  (`make drp SNAPSHOT=2026-02`), as the record of what the submitted paper computed.
- **Why.** The authors' decision: a correct analysis on recorded, corrected data matters more than matching the
  submitted numbers. The 2026-12 snapshot is fully recorded (crawl, checksums, code commit) and fixes the
  access-level shortcut, the non-federal sampling bug, the series leakage in negatives and the publisher imbalance of
  the SA pool.
- **Effect.** README, RESULTS §7 and KNOWN_ISSUES (d) give 2026-12 as primary. The paper text must change where
  2026-12 differs (RESULTS §7.3), and the differences between snapshots on one split should be presented as noisy
  (KNOWN_ISSUES d21).
