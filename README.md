# Predicting Science at Risk

Code and data for the paper *Predicting Science at Risk*. The paper asks whether political interventions against US
science in 2025-2026 could have been predicted from text and metadata. It has two studies:

| Study | Question | Unit | Label |
|---|---|---|---|
| **Grant Witness (GW)**, `grant_witness/` | Which grant terminations or freezes of 2025 **persisted**? | 10,700 NIH, NSF, EPA and SAMHSA grants | 1 = still terminated or frozen; 0 = termination or freeze later reversed |
| **Data Rescue Project (DRP)**, `data_rescue_project/` | Which federal datasets on data.gov were **rescued** by volunteers? | 1,096 rescued datasets still listed on data.gov in December 2026, plus sampled non-rescued records | 1 = rescued by the DRP; 0 = not rescued |

Both studies use TF-IDF and sentence-embedding (`nomic-embed-text-v1.5`) representations of the text, together with
metadata (institution, agency or publisher, financial, keyword-risk, completeness, engagement), and compare logistic
regression with six other model families. The DRP study adds positive-unlabeled (PU) learning over the public
data.gov catalogue.

## What the data are (read this first)

- **GW negatives are not untouched grants.** Every grant in Grant Witness was subject to an intervention. The
  negatives are grants whose termination or freeze was reversed. The models predict *which interventions persisted*,
  not which grants were targeted.
- **DRP positives are "rescued", not "deleted".** A positive means volunteers chose to archive the dataset. That
  mixes real risk with the rescuers' own priorities.
- **The DRP data are one recorded copy of data.gov.** The catalogue was crawled on 19 December 2026 (two complete
  passes of 524,887 records); the checked list of rescued datasets was located in that crawl, and every pool was
  built from it ([`docs/DATA_CREATION.md`](docs/DATA_CREATION.md)).
- **Two DRP contrasts.** The **broad pool** compares the rescued datasets with any public data.gov dataset (2,192
  records). The **same-agency (SA) pool** compares them with datasets of the same agency and publisher (856 records,
  428 / 428). The SA pool **excludes CDC**: the rescue took CDC's data.cdc.gov accounts almost whole, so CDC records
  cannot be matched within agency and publisher ([`docs/DECISIONS.md`](docs/DECISIONS.md#32-the-same-agency-pool-excludes-cdc)).
  CDC stays in the broad pool and the PU learning.

## Headline findings (stated cautiously)

All numbers are test AUC-PR from the committed CSVs in `results/` (`gw/` = `results/grant_witness/`, `drp/` =
`results/data_rescue_project/`). The test prevalence (the chance level) is given in brackets.

**Grant Witness** (test set of 2,140 grants, prevalence 0.269)
- Text alone is informative. A TF-IDF logistic regression gives 0.837, embeddings 0.812, and the keyword-risk ratio
  only 0.341 (`gw/gw_text_baselines.csv`).
- Most of the gain from metadata comes from **who** holds the grant. Adding institutional features (recipient
  state) raises the TF-IDF LR from 0.833 to 0.902 (`gw/gw_lr_refit.csv`). An **institution-only baseline reaches
  0.771** and an agency-only baseline 0.602 (`gw/gw_identity_baselines.csv`). The best model (LightGBM, text plus
  metadata) reaches 0.943, 95% CI 0.927-0.956 (`gw/gw_bootstrap_ci.csv`).
- Performance within an agency is much lower than the pooled figure suggests. For NIH, text-only TF-IDF gives 0.446
  against a prevalence of 0.206 (`gw/gw_within_agency_aucpr.csv`).
- **Transfer is weak.** Trained on the other three agencies and tested on NIH, text-only TF-IDF gives 0.312 (0.210).
  Trained before 1 May 2025 and tested on later terminations it gives 0.707, against 0.853 for a random split of the
  same records (`gw/gw_leave_agency_out.csv`, `gw/gw_temporal_split.csv`).

**Data Rescue Project** (broad test set 439 records, SA test set 172)
- **The broad pool is close to separable.** Text-only TF-IDF LR gives **0.988, 95% CI 0.980-0.994** (0.499). A
  publisher-only baseline gives 0.933 with the normalised publisher string and 0.921 with one key per agency
  (`drp/bootstrap_ci.csv`, `drp/identity_baselines.csv`). Broad negatives contain no flagged word by construction, so
  read these numbers as an upper bound.
- **Same agency, without CDC.** Identity carries no signal by design: normalised publisher string 0.473, agency 0.422,
  raw publisher string 0.482 (0.500; `drp/identity_baselines.csv`). Text-only TF-IDF LR gives **0.830, CI
  0.752-0.900**; the CV-tuned TF-IDF LR 0.857 and the embedding LR 0.878 (`drp/sa_text_baselines.csv`). The keyword-risk
  ratio gives 0.515.
  - Adding all metadata to the LR lowers it to 0.769 (difference −0.061, CI −0.125 to +0.019); most of the loss comes
    from `popularity` (0.822 without it; `drp/sa_refit.csv`, `drp/sa_popularity_ablation.csv`).
  - The tuned model families chosen by CV reach 0.802-0.899 on test; the embedding families do best (LightGBM text
    embeddings 0.899), and on this small test set the TF-IDF families other than the MLP score 0.07-0.10 below their
    CV means (`drp/sa_model_comparison.csv`).
- **Within a publisher, not across.** With SA CV folds grouped by raw publisher string, text-only TF-IDF falls from
  0.871 to **0.694**; on a subset with as many rescued as non-rescued records per string (738 records) from 0.859 to
  **0.573**, against a chance level of 0.5 (`drp/publisher_string_grouped_cv.csv`). On agencies unseen in training it
  gives 0.507 against 0.860 on seen ones (`drp/publisher_grouped_cv.csv`); held-out VA gives 0.438.
- **Later rescues.** Trained on datasets rescued before June 2025 and tested on later ones, SA text-only gives 0.753
  (0.414) against 0.817 for a random split of the same records (`drp/temporal_split.csv`).
- **Near-duplicates.** Series-grouped CV costs 0.049 in SA (0.871 → 0.822) and 0.001 in broad (`drp/grouped_split.csv`).
  The 141 SA test records without a near-identical training text score 0.788 (0.504; `drp/twin_free_test.csv`).
- **SHAP attribution.** With the same metadata for both representations, the text carries 45.1% (TF-IDF) and 64.1%
  (embeddings) of the SA attribution and 24.3% / 51.3% in the broad pool (`drp/sa_shap_group_shares.csv`,
  `drp/broad_shap_group_shares.csv`).
- **PU learning** over 167,978 public, de-duplicated catalogue records, with whole dataset series held out:
  - **91.9%** of the held-out rescued datasets score above 0.60, but this rests on CDC: all 143 CDC positives do,
    against **74.2% of the 66 others** (`drp/pu_summary.csv`). A random 80/20 holdout gives 88.6%.
  - 6,337 records (3.8%) fall in the High tier; 85 of the top 100 candidates are federal. How many High-tier records
    are really at risk is unknown, because unlabeled records have no ground truth.

In short, both outcomes are partly predictable from text. Identity is a strong baseline wherever the design lets it
be one, and predictive performance drops sharply across agencies, publishers and time.
[`docs/RESULTS.md`](docs/RESULTS.md) maps every result to the notebook and CSV that produce it, and
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) lists the limitations to state with them.

## Repository layout

```
README.md                     this file
Makefile                      env / gw / drp / robustness / crawl / drp-snapshot / tables / test / upstream-check / all
pyproject.toml                the `psar` package and its dependency groups
config/                       stored Optuna best hyperparameters (gw_, drp_broad_..._2026-12, drp_sa_..._2026-12 .json)
src/psar/                     shared package: paths, text, keywords, gw, drp, catalog, models, evaluation, io, plotting
grant_witness/
  00_data/                    raw Grant Witness exports, 01_*.csv, 02_*_nomic.parquet (see docs/DATA.md)
  01_data_prep, 02_embeddings                       upstream (not executed by default)
  03_eda, 04_modeling, 05_evaluation, 06_robustness analysis
  07_original_sample_check                          rebuilds the February 2026 GW sample
data_rescue_project/
  00_data/                    DRP tracker, the checked positive list and its upstream files (see docs/DATA.md)
  00_data/snapshots/2026-12/  pools, PU pool, relocated positives and MANIFEST of the December 2026 crawl
  00_data/datagov_catalog.duckdb   crawl database (make crawl; not committed)
  00_figures/                 hand-made pipeline diagrams
  01_data_prep_drp, 02_eda_dgm_dgf                  upstream: the positive list (not executed by default)
  05a_catalog_snapshot, 05b_snapshot_pools          build the snapshot from the crawl (make drp-snapshot)
  06_01_modeling_broad, 06_02_modeling_sa,
  07_evaluation, 08_pulearning, 09_robustness       analysis
  03_deduplication, 04_embeddings, 05_negativeclass upstream chain of the February 2026 pools
general/
  data/                       keyword lists (PEN America, NYT) used for the keyword-risk features
  util/banned_words.py        backwards-compatible shim; re-exports psar.keywords
  revision/                   older revision scripts and their reference CSVs (kept as-is)
results/
  grant_witness/*.csv         every GW table (committed)
  data_rescue_project/*.csv   every DRP table, incl. snapshot_comparison.csv (committed)
  data_rescue_project_2026-02/*.csv   DRP tables of the February 2026 analysis (committed)
  figures/*.png               every figure (DRP figures of the February 2026 analysis in figures/2026-02/)
  tables/                     Word/Markdown tables from make tables (not committed)
docs/
  PIPELINE.md                 notebook by notebook: inputs, outputs, flags, runtimes, dependency order
  DATA.md                     data lineage, every data file, missing inputs and how to get them
  DATA_CREATION.md            how the DRP data were made: crawl, relocation, funnel, corrections C1-C11, rebuild
  RESULTS.md                  every result -> notebook section and CSV; comparison with the February 2026 analysis
  DECISIONS.md                the design decisions by pipeline stage, with alternatives and effects
  KNOWN_ISSUES.md             limitations of this analysis; problems found in the February 2026 analysis
scripts/
  fetch_datagov_catalog.py    crawls data.gov into a DuckDB database (make crawl)
  make_snapshot_comparison.py this analysis vs the February 2026 analysis, key metrics (make snapshot-comparison)
  make_tables.py              formats results CSVs as Word/Markdown tables (make tables)
  check_upstream.py           static check of the upstream notebooks (make upstream-check)
tests/                        pytest suite: package, notebooks, results consistency, key numbers (make test)
```

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). The analysis runs offline on a laptop CPU. The input
data take about 630 MB: `grant_witness/00_data` 291 MB, `data_rescue_project/00_data` 323 MB without the crawl
database (of which the December 2026 snapshot is 86 MB and the February 2026 files most of the rest), `general/data`
14 MB.

```bash
make env          # create .venv with uv, install pinned dependencies + psar (editable), register the Jupyter kernel "psar"
make test         # run the pytest suite (tests/)
make all          # re-execute every analysis notebook of both studies (about 4-5 hours on a laptop CPU)
```

Other targets: `make gw` (GW analysis notebooks), `make drp` (DRP analysis notebooks), `make robustness` (GW 06 and
DRP 09 only), `make crawl` and `make drp-snapshot` (re-crawl data.gov and rebuild the snapshot; network, torch and
duckdb needed, see [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md#6-how-to-re-crawl-and-rebuild)),
`make snapshot-comparison`, `make tables` (format the manuscript tables into `results/tables/`, not committed),
`make upstream-check` (a static parse-and-compile check of the upstream notebooks) and `make clean-results` (delete
`results/tables/` and SMOKE outputs). There is one target per analysis notebook, for example `make gw-modeling` or
`make drp-robustness` (`make help` lists them).

**Hyperparameter search.** The DRP notebooks refit the stored parameters in `config/drp_*_2026-12.json`. If a file is
missing, 06_01 / 06_02 search again with Optuna, 15 trials per family and condition by default
(`make drp TUNE_TRIALS=30` for more; `PSAR_RUN_OPTUNA=1|0` forces the search on or off).

**Version pins that matter.** `xgboost==3.2.0` reproduces the committed GW CSVs exactly (3.4.1 shifts XGBoost cells by
up to 0.007). `scikit-learn` must be `<1.11`, because 08 uses `SVC(probability=True)`, which 1.11 removes. The
committed results were produced with scikit-learn 1.9.1 and pandas 3.1.2 on Python 3.12, on macOS (Apple silicon,
CPU only); on other platforms some tree-model and MLP cells may differ in the last decimals. `requirements.txt` holds
the full set of exact pins.

**Opening the notebooks.** Run `.venv/bin/jupyter lab` from the repository root and choose the kernel **`psar`**. The
notebooks find the data through `psar.paths`, so the working directory does not matter. Set `PSAR_ROOT` if the
package is not installed in editable mode. To execute one notebook headless:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=psar --ExecutePreprocessor.timeout=-1 grant_witness/04_modeling.ipynb
```

Each notebook opens with a header that states its purpose, inputs, outputs and runtime, and ends with a "Key
results" cell.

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
| DRP | `05a_catalog_snapshot` | snapshot build | ~2 min | crawl database (`make crawl`, network, ~35 min) |
| DRP | `05b_snapshot_pools` | snapshot build | ~6 min | crawl database, 05a, torch + sentence-transformers, model download |
| DRP | `06_01_modeling_broad` | analysis | ~1 h (stored parameters) | snapshot pools, `config/drp_broad_optuna_best_params_2026-12.json` |
| DRP | `06_02_modeling_sa` | analysis | ~0.7 h (stored parameters); ~3.2 h with the 15-trial search | snapshot pools, `config/drp_sa_optuna_best_params_2026-12.json` |
| DRP | `07_evaluation` | analysis | <1 min | snapshot pools |
| DRP | `08_pulearning` | analysis | 28-52 min | relocated positives, PU pool |
| DRP | `09_robustness` | analysis | ~5 min | snapshot pools, DRP tracker |

The runtimes were measured on a shared, heavily loaded machine, so expect less on an idle laptop.

**Dependency order.** In GW, `04_modeling` must run before `05_evaluation` and `06_robustness`, and should run before
`07_original_sample_check`. The DRP analysis notebooks are independent of each other. The upstream and snapshot-build
notebooks are not needed for any analysis notebook, because their outputs are committed. Details and diagrams are in
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## What cannot be reproduced offline

- **Upstream data collection.** The Grant Witness downloads are manual and undated. The DRP portal scrape and
  DataCite enrichment need the network. The LLM-assisted match check behind the positive list (Claude Opus 4.6, plus a
  20% manual check) is frozen in `02_01_all_matches_checked.xlsx`. A new data.gov crawl is a new copy of the catalogue.
- **GPU embeddings.** The committed GW embeddings and the embeddings of the positive list were computed on GPUs; a
  re-run gives slightly different vectors. The DRP pool embeddings use a pinned model revision.
- **Hyperparameter searches** take hours on a CPU; the stored best parameters are refit.

[`docs/DATA.md`](docs/DATA.md) says how to obtain each missing input.

## Known caveats

- **The SA pool excludes CDC** (668 of the 1,096 rescued datasets), so its results describe the other agencies.
- **Survivor bias.** 183 rescued datasets (145 of them HIFLD) are no longer on data.gov and are not modelled.
- **One small test split.** The SA test set has 172 records (text-only CI 0.752-0.900); compare results with their
  intervals or CV means.
- **Within-publisher scope.** SA text ranks records well within a publisher it has seen and close to chance on one it
  has not.
- **PU precision is unknown**, and the PU holdout coverage outside CDC is 74.2%.
- **Optimistic tuned CV.** TF-IDF is fitted outside the CV folds of the family search; test numbers are unaffected.
- **Frozen GW keyword features.** The committed GW keyword-risk columns come from an older, case-sensitive counter
  ([`docs/DATA.md`](docs/DATA.md#frozen-keyword-features)).
- **Regenerated term tables.** The top-term tables come from one defined model (C=1).

Details in [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

## Documentation

- [`docs/PIPELINE.md`](docs/PIPELINE.md): every notebook with its purpose, exact inputs and outputs, flags, runtime,
  dependency order and flowcharts.
- [`docs/DATA.md`](docs/DATA.md): data lineage, every data file, missing inputs and how to obtain them, and the
  frozen-feature caveat.
- [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md): the December 2026 crawl, positive relocation, the funnel,
  corrections C1-C11, the files of the snapshot, and how to re-crawl and rebuild.
- [`docs/RESULTS.md`](docs/RESULTS.md): every result mapped to the notebook section and CSV that produce it.
- [`docs/DECISIONS.md`](docs/DECISIONS.md): the design decisions, stage by stage, with the alternatives and their
  effect on the numbers.
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md): the limitations of this analysis.
- `src/psar/__init__.py` and the module docstrings describe the shared package.

## Data sources and terms

The MIT licence (see [License](#license)) covers the code and documentation; our own data and results are CC BY 4.0. The data files in this repository come
from, or are derived from, the sources below, and keep those sources' terms. Full references are in the paper.

| Source | Used for | Terms |
|---|---|---|
| [Data.gov](https://data.gov) catalog API (crawled 19 Dec 2026) | DRP pools, PU file, relocated positives | U.S. federal data is "offered free and without restriction"; attribution requested ("Data retrieved from Data.gov"). Non-federal records (state, city, county, university; about 17% of the PU file) carry their own per-record licence in the catalog. |
| [Data Rescue Project](https://portal.datarescueproject.org/) portal | the DRP positive list | No data licence stated; credit the Data Rescue Project. |
| [DataCite](https://api.datacite.org) REST API | DOI metadata and abstracts of DRP entries (`drp_withdoi.csv`) | DataCite claims no ownership of the metadata; abstracts are written by the depositors. |
| [Harvard Library Innovation Lab Data.gov archive](https://source.coop/harvard-lil/gov-data) | title matching for the positive list (no files in this repository) | No data licence stated. |
| [Grant Witness](https://grantwitness.org) | GW raw exports and derived tables | Data under CC0; please cite Ross, N., Delaney, S., Scott, E. R., Shan, M., & Mairson, E. (2026). *Federal Grant Terminations under the Trump Administration, 2025–Present* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.23577373 |
| PEN America and New York Times word lists (`general/data/`) | keyword-risk features | Lists of terms taken from the cited articles; see the source links at the top of each file. |
| [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | sentence embeddings | Apache 2.0; cite Nussbaum et al. (2024), arXiv:2402.01613. |

## License

The code is released under the [MIT License](LICENSE), copyright (c) 2026 Maja Murawka and the University of
Amsterdam.

The data and results this project produces (the snapshot pools and labels in `data_rescue_project/00_data/snapshots/`,
the tables in `results/` and the figures) are released under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/),
copyright (c) 2026 Maja Murawka and the University of Amsterdam. This covers our own contribution (selection,
labelling, derived values); the third-party content in these files keeps its sources' terms (see
[Data sources and terms](#data-sources-and-terms)). Please cite the paper when you use them.

## Relation to the February 2026 analysis

This analysis adopts the approach of the February 2026 analysis (the first manuscript and its repository: the same
research questions, positive list, representations, feature groups, model families and robustness checks), with
these changes:

- **Grant Witness** uses the corrected full sample of 10,700 grants (8,560 / 2,140). The February analysis used a
  complete-case sample (5,761 / 1,431) from which a date-parsing bug had dropped every EPA grant;
  `grant_witness/07_original_sample_check` rebuilds it and reproduces its numbers.
- **DRP data** come from a recorded crawl of December 2026 with corrections C1-C11 (public records only, positives
  relocated in the crawl, series and collections of positives excluded from the negatives, broad negatives with the
  positives' federal mix, recomputed keyword features, pinned embeddings). The February analysis used an unrecorded
  February 2026 dump of 514,352 records and 1,313 positives.
- **The SA pool** is matched per agency and publisher string and excludes CDC; the February SA pool (1,313 / 1,201)
  drew negatives from the positives' publishers and included CDC.
- **Models.** DRP hyperparameters are tuned on these pools (15 trials by default); the "best family" is chosen by CV,
  not by test score; the SHAP panels use the same metadata for both representations (the February broad embeddings
  panel came from a bug); the PU learner carries scores with record ids and holds out whole dataset series.

The February DRP analysis still runs: `make drp SNAPSHOT=2026-02` executes scratch copies of the notebooks in
`build/notebooks/2026-02/` and reproduces the committed tables in `results/data_rescue_project_2026-02/`
(figures in `results/figures/2026-02/`). Do **not** execute a DRP notebook in place with `PSAR_DRP_SNAPSHOT=2026-02`,
which overwrites the committed notebook outputs. Its full PU run cannot be repeated offline (the 268,100-record pool
is not committed; 08 runs in SMOKE mode). `results/data_rescue_project/snapshot_comparison.csv` lists the two analyses
side by side, [`docs/RESULTS.md`](docs/RESULTS.md#appendix-b-the-february-2026-analysis) maps every manuscript item to
its reproduction, and [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md#part-2-problems-found-in-the-february-2026-analysis)
lists the problems found in it.
