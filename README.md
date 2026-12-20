# Predicting Science at Risk

Code and data for the paper *Predicting Science at Risk*. The paper asks whether political interventions
against US science in 2025-2026 could have been predicted from text and metadata. It has two studies:

| Study | Question | Unit | Label |
|---|---|---|---|
| **Grant Witness (GW)**, `grant_witness/` | Which grant terminations or freezes of 2025 **persisted**? | 10,700 NIH, NSF, EPA and SAMHSA grants | 1 = still terminated or frozen; 0 = termination or freeze later reversed |
| **Data Rescue Project (DRP)**, `data_rescue_project/` | Which federal datasets on data.gov were **rescued** by volunteers? | 1,313 rescued data.gov records (1,096 still listed and public in December 2026) plus sampled non-rescued records | 1 = rescued by the DRP; 0 = not rescued |

Both studies use TF-IDF and sentence-embedding (`nomic-embed-text-v1.5`) representations of the text, together with
metadata (institution, agency or publisher, financial, keyword-risk, completeness, engagement), and compare logistic
regression with six other model families. The DRP study adds positive-unlabeled (PU) learning over the full
data.gov catalogue.

## What the labels mean (read this first)

- **GW negatives are not untouched grants.** Every grant in Grant Witness was subject to an intervention. The
  negatives are grants whose termination or freeze was reversed, and 69% of them carry a termination date. The
  models predict *which interventions persisted*, not which grants were targeted.
- **DRP positives are "rescued", not "deleted".** A positive means volunteers chose to archive the dataset. That
  mixes real risk with the rescuers' own priorities.
- **DRP results depend on the catalogue copy.** data.gov changes daily. The submitted paper used a February 2026
  copy. The revised paper reports a fully recorded December 2026 re-crawl with corrections, which is the
  repository's default. Both are kept and both are reproducible (`PSAR_DRP_SNAPSHOT=2026-02` for the paper data).

## Headline findings (stated cautiously)

All numbers are test-set AUC-PR from the committed CSVs in `results/`. The test prevalence (the chance level) is
given in brackets.

**Grant Witness** (corrected full sample, test set of 2,140 grants, prevalence 0.269)
- Text alone is informative. A TF-IDF logistic regression gives 0.837, embeddings give 0.812, and the
  keyword-risk ratio gives only 0.341 (`gw_text_baselines.csv`).
- Most of the gain from metadata comes from **who** holds the grant. Adding institutional features (recipient
  state) raises the TF-IDF LR from 0.833 to 0.902 (`gw_lr_refit.csv`). An **institution-only baseline reaches
  0.771** and an agency-only baseline 0.602 (`gw_identity_baselines.csv`). The best model (LightGBM, text plus
  metadata) reaches 0.943, 95% CI 0.927-0.956 (`gw_bootstrap_ci.csv`).
- Performance within an agency is much lower than the pooled figure suggests. For NIH, text-only TF-IDF gives
  0.446 against a prevalence of 0.206 (`gw_within_agency_aucpr.csv`).
- **Transfer is weak.** A model trained on the other three agencies and tested on NIH gives 0.312 (prevalence 0.210).
  Trained before 1 May 2025 and tested on later terminations, text-only TF-IDF gives 0.707, against 0.853 for a random
  split of the same records (`gw_leave_agency_out.csv`, `gw_temporal_split.csv`).

**Data Rescue Project.** The revised paper reports the **December 2026 re-crawl of data.gov** (`2026-12`, the
default; pool schema 3; [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md)). It corrects the paper data: public
records only, positives re-located in the new crawl, and same-agency negatives matched per agency and, within each
agency, per publisher string. It has 1,096 positives. The **submitted paper's data** (`2026-02`, 1,313 positives) is
kept and still reproduces exactly; its values are given in brackets. CSVs are in `results/data_rescue_project/`
(2026-12) and `results/data_rescue_project_2026-02/` (paper). `results/data_rescue_project/snapshot_comparison.csv`
lists them side by side. Every 2026-12 number comes from one 439-record test split, so a difference between the
snapshots of a few hundredths is within the noise (bootstrap CIs below; KNOWN_ISSUES d21).
- The broad pool (negatives drawn from all of data.gov) is close to trivially separable. Text-only TF-IDF gives
  **0.988, 95% CI 0.980-0.994** (paper 0.975). A publisher-only baseline gives 0.921 with one key per agency and 0.936
  with raw publisher strings (0.963). Prevalence is 0.499 (0.5) (`broad_refit.csv`, `bootstrap_ci.csv`,
  `identity_baselines.csv`). Without non-public records (C1), metadata alone falls from 0.967 to 0.943: part of the
  paper's broad metadata signal was an access-level shortcut.
- The same-agency (SA) pool has negatives from the same agencies and is the harder setting. TF-IDF text gives
  **0.895, CI 0.849-0.935** (0.915), and the keyword-risk ratio gives 0.544 (0.563). Prevalence is 0.499 (0.523).
  Adding all metadata gives 0.906, a difference of +0.011 with CI -0.004 to +0.026 (0.885, -0.030; `bootstrap_ci.csv`).
  The tuned model families chosen by CV reach 0.910 (metadata only) to 0.940 on test (`sa_model_comparison.csv`).
  - **Publisher identity.** Each agency's negatives match its positives, so an agency-only baseline carries no
    signal by design (0.450, below chance; paper 0.718 with raw strings). Inside an agency the negatives are matched
    per publisher string where candidates exist (690 of 1,096; `MANIFEST.json`). The **raw publisher string still
    gives 0.732** (`identity_baselines.csv`). The rescue took almost whole data.cdc.gov accounts, so for those strings
    few non-rescued records are left: for example 101 positives against 18 possible negatives for `aso7@cdc.gov`
    (`snapshot_sa_strata.csv`; KNOWN_ISSUES d18). CDC is 60.9% of the SA pool.
  - **Within a publisher, not across.** With CV folds grouped by raw publisher string, SA text-only TF-IDF falls
    from 0.925 to **0.620** (fold SD 0.25). On a subset with as many rescued as non-rescued records per publisher
    string (1,214 records, 71 strings) it falls from 0.876 to **0.527**, against a chance level of 0.5
    (`publisher_string_grouped_cv.csv`). The text ranks records well within a publisher it has seen, but is close to
    chance on one it has not.
- **Transfer to unseen publishers and to later rescues is weak.**
  - *Unseen agencies.* With agency-grouped CV on the SA pool, text-only TF-IDF falls from 0.925 (seen) to 0.551
    (unseen) (0.914 / 0.630; `publisher_grouped_cv.csv`).
  - *CDC.* Trained without CDC and tested on CDC it gives 0.541 against a prevalence of 0.500 (0.875 / 0.843;
    `cdc_removed.csv`).
  - *Later rescues.* The approximate temporal split on the SA pool gives 0.622 against 0.850 for a random split
    (0.634 / 0.838; `temporal_split.csv`). This is confounded with CDC: no training-period positive is CDC, against
    16.7% of the test positives. Without CDC it gives 0.696 (chance 0.391).
  - *Series and near-twins.* Series-grouped CV costs at most 0.019 (SA; broad 0.002; `grouped_split.csv`). 123 of
    the 439 SA test records have a near-identical training record (TF-IDF cosine at least 0.9). On the other 316 the
    text model gives 0.865, against a prevalence of 0.411 (`twin_free_test.csv`).
- Corrected SHAP attribution (Figure 4). With embeddings, the text carries about **51%** of the attribution in the
  broad pool (paper data: 49%), not the 95.8% in the submitted paper, which came from a code bug. In the SA pool the
  text carries **79%** (69%) when the metadata set matches the TF-IDF model, against 97.1% (94.6%) in the asymmetric
  original (`broad_shap_group_shares.csv`, `sa_shap_group_shares.csv`).
- PU learning over the public, de-duplicated catalogue (167,978 records, 2026-12 only; committed and run offline).
  Held-out rescued records are whole dataset series that no training positive belongs to.
  - **91.9%** of them score above 0.60, but this rests on CDC: 100% of the 143 CDC positives and **74.2% of the 66
    others** score above 0.60.
  - A random 80/20 split gives 88.6%.
  - 6,337 records (3.8%) fall in the High tier. 85 of the top 100 candidates are federal (`pu_summary.csv`). How
    many High-tier records are really at risk is unknown, because unlabeled records have no ground truth.
  - The paper's run (93.5%, random split; 8,594 of 268,100) cannot be repeated offline.

In short, both outcomes are partly predictable from text. Institutional and publisher identity are strong baselines
on their own, and predictive performance drops sharply across agencies, publishers and time.
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) lists the submitted paper's statements that changed, and
[`docs/RESULTS.md`](docs/RESULTS.md) maps every paper table and figure to the notebook and CSV that produce it.

## Repository layout

```
README.md                     this file
Makefile                      env / gw / drp / robustness / tables / test / upstream-check / clean-results / all
pyproject.toml                the `psar` package and its dependency groups
config/                       stored Optuna best hyperparameters (gw_, drp_broad_, drp_sa_optuna_best_params.json;
                              drp_*_2026-12.json re-tuned on the December 2026 snapshot)
src/psar/                     shared package: paths, text, keywords, gw, drp, models, evaluation, io, plotting, catalog
grant_witness/
  00_data/                    raw Grant Witness exports, 01_*.csv, 02_*_nomic.parquet (see docs/DATA.md)
  01_data_prep, 02_embeddings                       upstream (not executed by default)
  03_eda, 04_modeling, 05_evaluation,
  06_robustness, 07_original_sample_check           analysis (executed)
data_rescue_project/
  00_data/                    DRP tracker snapshot, matched positives, modelling pools of the paper data (see docs/DATA.md)
  00_data/snapshots/2026-12/  pools, PU pool, relocated positives and MANIFEST of the December 2026 snapshot
  00_data/datagov_catalog.duckdb   crawl database (make crawl; not committed)
  00_figures/                 hand-made pipeline diagrams and the original SHAP PNGs (legacy)
  01_data_prep_drp, 02_eda_dgm_dgf, 03_deduplication,
  04_embeddings, 05_negativeclass                   upstream (not executed by default)
  05a_catalog_snapshot, 05b_snapshot_pools          build the December 2026 snapshot from the crawl (make drp-snapshot)
  06_01_modeling_broad, 06_02_modeling_sa,
  07_evaluation, 08_pulearning, 09_robustness       analysis (executed on the 2026-12 snapshot; PSAR_DRP_SNAPSHOT=2026-02
                                                    for the paper data, where 08 runs in SMOKE mode)
general/
  data/                       keyword lists (PEN America, NYT) used for the keyword-risk features
  util/banned_words.py        backwards-compatible shim; re-exports psar.keywords
  revision/                   older revision scripts and their reference CSVs (superseded by the notebooks; kept as-is)
  dataset_statistics.py, make_dataset_statistics_docx.py   older dataset-statistics scripts (superseded by GW 03_eda and scripts/make_tables.py)
results/
  grant_witness/*.csv         every GW table the notebooks write (committed)
  data_rescue_project/*.csv   every DRP table on the 2026-12 snapshot, incl. snapshot_comparison.csv (committed)
  data_rescue_project_2026-02/*.csv   every DRP table on the paper data (committed; *_SMOKE files are not)
  figures/*.png               every figure (committed; DRP figures of the paper data in figures/2026-02/)
  tables/                     Word/Markdown tables from make tables (not committed)
docs/
  PIPELINE.md                 notebook-by-notebook inputs, outputs, flags, runtimes, dependency order
  DATA.md                     data lineage, every data file, missing inputs and how to get them
  DATA_CREATION.md            how both DRP data snapshots were created: provenance, crawl, funnel, corrections C1-C11
  RESULTS.md                  every paper table, figure and in-text number -> notebook section, CSV, reproduction status
  DECISIONS.md                the judgement calls made in the rebuild, with their effect on the numbers
  KNOWN_ISSUES.md             paper statements that changed, original bugs that were fixed, remaining limitations
scripts/
  make_tables.py              formats the results CSVs as Word/Markdown tables (make tables)
  make_snapshot_comparison.py DRP 2026-02 vs 2026-12 key metrics (make tables / make snapshot-comparison)
  fetch_datagov_catalog.py    crawls data.gov into a DuckDB database (make crawl)
  check_upstream.py           static check of the upstream notebooks (make upstream-check)
tests/                        pytest suite: package, notebooks, results consistency, key numbers (make test)
```

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). The analysis runs offline on a laptop CPU. The
committed input data take about 640 MB (`grant_witness/00_data` 291 MB, `data_rescue_project/00_data` 334 MB including
the 98 MB December 2026 snapshot, `general/data` 14 MB).

```bash
make env          # create .venv with uv, install pinned dependencies + psar (editable), register the Jupyter kernel "psar"
make test         # run the pytest suite (tests/)
make all          # re-execute every analysis notebook of both studies (about 4-5 hours on a laptop CPU)
```

Other targets: `make gw` (GW analysis notebooks), `make drp` (DRP analysis notebooks on the 2026-12 snapshot;
`make drp SNAPSHOT=2026-02` for the paper data: this runs scratch copies in `build/notebooks/2026-02/` and writes
the tables to `results/data_rescue_project_2026-02/`; do **not** execute a DRP notebook in place with
`PSAR_DRP_SNAPSHOT=2026-02`, which overwrites the committed 2026-12 outputs), `make robustness`
(GW 06 and DRP 09 only), `make tables` (format the paper tables into `results/tables/`, which is not committed),
`make upstream-check` (a static parse-and-compile check of the upstream notebooks; nothing is executed),
`make crawl` and `make drp-snapshot` (re-crawl data.gov and rebuild the December 2026 snapshot; network, torch and
duckdb needed, see [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md#7-how-to-re-crawl-and-rebuild)) and
`make clean-results` (delete `results/tables/` and SMOKE outputs; the committed CSVs and figures are kept). There is
also one target per analysis notebook, for example `make gw-modeling` or `make drp-robustness` (`make help` lists
them). The `Makefile` lists exactly which notebooks each target runs.

**Version pins that matter.** `xgboost==3.2.0` reproduces the committed GW CSVs exactly (the committed 2026-02 DRP
SA XGBoost cells appear to come from 3.4.1 and differ by up to 0.004 under 3.2.0; KNOWN_ISSUES d13). Version 3.4.1 shifts XGBoost
cells by up to 0.007. `scikit-learn` must be `<1.11`, because 08 uses `SVC(probability=True)`, which 1.11 removes.
The committed results were produced with scikit-learn 1.9.1 and pandas 3.1.2 on Python 3.12, on macOS (Apple
silicon, CPU only). On other platforms or BLAS builds, some tree-model and MLP cells may differ in the last decimals;
`requirements.txt` holds the full set of exact pins.

**Opening the notebooks.** Run `.venv/bin/jupyter lab` from the repository root and choose the kernel **`psar`**.
The notebooks find the data through `psar.paths`, so the working directory does not matter. Set `PSAR_ROOT` if the
package is not installed in editable mode. To execute one notebook headless:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=psar --ExecutePreprocessor.timeout=-1 grant_witness/04_modeling.ipynb
```

Each notebook opens with a header that states its purpose, inputs, outputs, runtime and the paper items it produces.
It ends with a "Key results" cell.

## Pipeline at a glance

| Study | Notebook | Kind | Laptop runtime | Needs |
|---|---|---|---|---|
| GW | `01_data_prep` | upstream | ~5 min | offline; overwrites committed `01_*.csv` unless `PSAR_GW01_OUTPUT_DIR` is set |
| GW | `02_embeddings` | upstream | minutes (GPU) / hours (CPU) | Hugging Face download, `torch`, `sentence-transformers` |
| GW | `03_eda` | analysis | ~1 min | committed data |
| GW | `04_modeling` | analysis | 45-60 min | committed data, `config/gw_optuna_best_params.json` |
| GW | `05_evaluation` | analysis | <1 min | 04 outputs |
| GW | `06_robustness` | analysis | ~7-10 min | committed data, 04 outputs |
| GW | `07_original_sample_check` | analysis | 20-25 min | committed data, 04 outputs (optional) |
| DRP | `01_data_prep_drp` | upstream | tens of minutes | network (GitHub portal, DataCite API) |
| DRP | `02_eda_dgm_dgf` | upstream | long, several GB of RAM | manual data.gov and Harvard LIL dumps; LLM/manual match check (frozen) |
| DRP | `03_deduplication` | upstream | ~18 min | `02_dgf.parquet` (not committed) |
| DRP | `04_embeddings` | upstream | hours without a GPU | GPU, Hugging Face download |
| DRP | `05_negativeclass` | upstream | tens of minutes, ~10 GB of RAM | `04_dgf_dedup_nomic.parquet` (not committed) |
| DRP | `05a_catalog_snapshot` | snapshot build | ~2-3 min | crawl database (`make crawl`, network, ~35 min) |
| DRP | `05b_snapshot_pools` | snapshot build | ~6 min | crawl database, 05a, torch + sentence-transformers, model download |
| DRP | `06_01_modeling_broad` | analysis | ~1 h (2026-12, stored parameters; 5.5 h with the search); ~55 min (2026-02) | committed data, `config/drp_broad_optuna_best_params[_2026-12].json` |
| DRP | `06_02_modeling_sa` | analysis | ~1 h (2026-12, stored parameters, estimate; 11.1 h with the search on a loaded machine); 15-70 min (2026-02) | committed data, `config/drp_sa_optuna_best_params[_2026-12].json` |
| DRP | `07_evaluation` | analysis | <1 min | committed data |
| DRP | `08_pulearning` | analysis | 28-52 min FULL (2026-12); ~3 min SMOKE (2026-02) | committed data; a FULL 2026-02 run needs `05_nondrp*.parquet` (not committed) |
| DRP | `09_robustness` | analysis | ~5 min (2026-12); ~4-6 min (2026-02) | committed data |

The runtimes were measured on a shared, heavily loaded machine, so expect less on an idle laptop.

**Dependency order.** In GW, `04_modeling` must run before `05_evaluation` and `06_robustness`, and should run before
`07_original_sample_check`. The DRP analysis notebooks are independent of each other. The upstream notebooks are not
needed for any analysis notebook, because their outputs are committed. Details and diagrams are in
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## What cannot be reproduced offline

- **PU learning on the paper data** (DRP 08, paper section 4.3 and Figure 5). It needs `05_nondrp.parquet` (268,100
  data.gov records), which is not committed. Without it, 08 runs in SMOKE mode on a 14,016-record stand-in pool. SMOKE
  outputs carry a `_SMOKE` suffix, are not paper results and are not committed. On the December 2026 snapshot the PU
  pool is committed and 08 runs in FULL mode offline.
- **Upstream data collection.** The Grant Witness downloads are manual and undated. The DRP portal scrape and
  DataCite enrichment need the network. The February 2026 data.gov dump was not kept and cannot be downloaded again
  (its provenance is reconstructed in `docs/DATA_CREATION.md`); `make crawl` makes a new, recorded snapshot. The
  Harvard LIL mirror is a manual download. The
  LLM-assisted match check (Claude Opus 4.6, plus a 20% manual check) is frozen in
  `02_01_all_matches_checked.xlsx`.
- **GPU embeddings.** The committed `*_nomic.parquet` files are canonical, and a re-run gives slightly different
  vectors.
- **The original Optuna searches** ran on a GPU. The notebooks refit the stored best parameters from `config/` on a
  CPU. On the December 2026 snapshot the DRP parameters were re-tuned on a CPU (5-11 h per pool on a loaded
  machine); they are stored and refit. `PSAR_RUN_OPTUNA=1` (DRP) or `RUN_OPTUNA = True` searches again.

[`docs/DATA.md`](docs/DATA.md) says how to obtain each missing input.

## Known caveats

- **Frozen keyword features.** The committed keyword-risk columns of GW and of the DRP paper data come from an older,
  case-sensitive counter (see the `psar.keywords` docstring and [`docs/DATA.md`](docs/DATA.md)). Re-running the
  upstream notebooks changes them. The DRP December 2026 snapshot recomputes them with the current counter.
- **DRP snapshot caveats.** 183 rescued datasets (145 of them HIFLD) could not be re-located in the December crawl
  (173 have no matching record left), so the 2026-12 results describe rescued datasets that survived (KNOWN_ISSUES
  d3, d11). In the SA pool the publisher string inside an agency is still a partial shortcut: the raw-string baseline
  is 0.732, and text CV grouped by publisher string falls to 0.620 (d18). 438 of the 1,096 SA negatives are NCHS
  ftp.cdc.gov file stubs that no positive resembles, so the effective chance level of the rest of the SA test set
  is 0.62 (d22). The PU High tier has no measured precision
  (d12), the tuned CV scores are slightly optimistic (d17), and differences between snapshots on one test split are
  noisy (d21). See [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) (d).
- **Regenerated tables.** Paper Table 4 (GW top terms) and Table 6 (DRP top terms) had no producing code. They are
  regenerated from one defined model and do not match the published coefficients.
- **"L1" labels.** Appendix H's "DRP Broad TF-IDF C=50 L1" and the GW embeddings "L1" were in fact L2 models,
  because the scikit-learn of the time ignored `l1_ratio`. The SA notebook's L1 variants are true L1.
- **Corrected GW sample.** The submitted paper's GW tables used a complete-case sample from which a date-parsing bug
  had dropped every EPA grant (5,761 / 1,431 grants). The canonical sample is now 10,700 grants (8,560 / 2,140).
  `07_original_sample_check` reproduces the original numbers.

## Documentation

- [`docs/PIPELINE.md`](docs/PIPELINE.md): every notebook with its purpose, exact inputs and outputs, flags, runtime,
  dependency order and flowcharts.
- [`docs/DATA.md`](docs/DATA.md): data lineage, every committed data file (canonical, legacy or orphan), files that
  are missing and how to obtain them, and the frozen-feature caveat.
- [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md): how the two DRP data snapshots were created (the reconstructed
  February 2026 provenance, the December 2026 crawl, positive relocation, the funnel, corrections C1-C11) and how to
  re-crawl and rebuild.
- [`docs/RESULTS.md`](docs/RESULTS.md): every numbered paper item and every revision table, mapped to the notebook
  section, CSV and figure that produce it, with its reproduction status.
- [`docs/DECISIONS.md`](docs/DECISIONS.md): the judgement calls made in the rebuild (D1-D67), why, the alternative,
  and the effect on the numbers. It starts with the decisions the authors may want to revisit.
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md): paper statements that are not supported or have changed, the
  original-code bugs that were fixed, the remaining limitations, and the issues of the two DRP data snapshots.
- `src/psar/__init__.py` and the module docstrings describe the shared package.
