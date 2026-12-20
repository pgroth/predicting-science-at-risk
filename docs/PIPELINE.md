# Pipeline

This document starts with the repository layout, a runtime overview, the version pins and what cannot be re-run
offline. It then lists every notebook of both studies in run order, with its purpose, exact inputs and outputs, flags,
laptop runtime and dependencies. Data files are described in [`DATA.md`](DATA.md) and the making of the DRP data in
[`DATA_CREATION.md`](DATA_CREATION.md). The result-to-CSV map is [`RESULTS.md`](RESULTS.md), the judgement calls are
in [`DECISIONS.md`](DECISIONS.md) and the limitations in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md). The last section
relates the pipeline to the February 2026 analysis.

## Repository layout

```
README.md                     overview and pointers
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

## Notebooks at a glance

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
notebooks are not needed for any analysis notebook, because their outputs are committed. Details and diagrams follow below.

## Environment and version pins

**Version pins that matter.** `xgboost==3.2.0` reproduces the committed GW CSVs exactly (3.4.1 shifts XGBoost cells by
up to 0.007). `scikit-learn` must be `<1.11`, because 08 uses `SVC(probability=True)`, which 1.11 removes. The
committed results were produced with scikit-learn 1.9.1 and pandas 3.1.2 on Python 3.12, on macOS (Apple silicon,
CPU only); on other platforms some tree-model and MLP cells may differ in the last decimals. `requirements.txt` holds
the full set of exact pins.

## What cannot be reproduced offline

- **Upstream data collection.** The Grant Witness downloads are manual and undated. The DRP portal scrape and
  DataCite enrichment need the network. The LLM-assisted match check behind the positive list (Claude Opus 4.6, plus a
  20% manual check) is frozen in `02_01_all_matches_checked.xlsx`. A new data.gov crawl is a new copy of the catalogue.
- **GPU embeddings.** The committed GW embeddings and the embeddings of the positive list were computed on GPUs; a
  re-run gives slightly different vectors. The DRP pool embeddings use a pinned model revision.
- **Hyperparameter searches** take hours on a CPU; the stored best parameters are refit.

[`DATA.md`](DATA.md) says how to obtain each missing input.

## Conventions

- **Two kinds of notebook.**
  - **Upstream** notebooks need network access, a GPU, manual downloads or an LLM/manual step. They are cleaned
    and documented but not executed by `make all`. Their outputs are committed. The DRP snapshot notebooks 05a / 05b
    are run by `make drp-snapshot` (they need the crawl database).
  - **Analysis** notebooks run offline on a laptop CPU from committed data. They are executed in place, so the
    committed notebook shows fresh outputs.
- **Shared code.** Every notebook imports the `psar` package (`src/psar`). Paths come from `psar.paths`: `ROOT`,
  `GW_DATA` = `grant_witness/00_data`, `DRP_DATA` = `data_rescue_project/00_data`, `GENERAL_DATA` = `general/data`,
  `CONFIG` = `config`, `RESULTS` = `results`, `FIGURES` = `results/figures`.
- **DRP snapshot.** The DRP analysis notebooks read the pools of the active snapshot
  (`psar.paths.snapshot_dir`): `2026-12`, the December 2026 crawl in `data_rescue_project/00_data/snapshots/2026-12/`,
  is the default (`PSAR_DRP_SNAPSHOT`).
- **Outputs.** `psar.io.save_table(df, study, name)` writes `results/<study>/<name>.csv` (DRP tables go to
  `results/data_rescue_project/`); `psar.plotting.savefig(fig, name)` writes `results/figures/<name>.png`. The tables
  below give the `name` values exactly as the notebooks pass them. CSVs and PNGs are committed, except `*_SMOKE.*`.
- **Seeds.** `random_state=42` throughout, unless stated (the PU pool shuffle uses seed 0).
- **Executing one notebook** from the repository root:

  ```bash
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.kernel_name=psar --ExecutePreprocessor.timeout=-1 <notebook>
  ```

- **Environment variables.**
  - `PSAR_ROOT`: overrides the detected repository root (only needed for a non-editable install).
  - `PSAR_DRP_SNAPSHOT`: DRP data snapshot, `2026-12` (default).
  - `PSAR_RUN_OPTUNA`: `1` / `0` forces the DRP 06_01 / 06_02 hyperparameter search on or off (default: search only
    when the snapshot's parameter file is missing).
  - `PSAR_TUNE_TRIALS`: Optuna trials per family × condition of a DRP search (default 15,
    `psar.models.DEFAULT_TUNE_TRIALS`).
  - `PSAR_ALLOW_DIRTY_BUILD=1`: lets 05b build from uncommitted code (with a warning).
  - `PSAR_GW01_OUTPUT_DIR`, `PSAR_GW02_OUTPUT_DIR`: output folders of GW 01 / 02 (default `grant_witness/00_data`).
  - `DATACITE_MAILTO`: contact address in the DataCite User-Agent (DRP 01; optional, empty by default).

## Make targets

| Target | What it does |
|---|---|
| `make env` | Creates `.venv` with uv, installs the pinned dependencies and `psar` (editable), registers the kernel `psar` |
| `make gw` | Executes the GW analysis notebooks (03-07) in dependency order |
| `make drp` | Executes the DRP analysis notebooks (06_01, 06_02, 07, 08, 09) |
| `make robustness` | Executes only GW `06_robustness` and DRP `09_robustness` (GW 06 needs 04's outputs) |
| `make crawl` | Crawls the data.gov catalogue into `data_rescue_project/00_data/datagov_catalog.duckdb` (network, ~35 min; `CRAWL_ARGS=...` passes options to `scripts/fetch_datagov_catalog.py`) |
| `make drp-snapshot` | Executes DRP `05a` and `05b`: builds the snapshot files from the crawl database (~10 min; needs torch / sentence-transformers) |
| `make snapshot-comparison` | Writes `results/data_rescue_project/snapshot_comparison.csv` (comparison with the February 2026 analysis) |
| `make tables` | Runs `snapshot-comparison`, then formats the manuscript tables into `results/tables/` (not committed) |
| `make test` | Runs the pytest suite |
| `make upstream-check` | Static check of the upstream notebooks (`scripts/check_upstream.py`): valid nbformat, every code cell compiles, no Colab/Drive paths. Nothing is executed |
| `make clean-results` | Deletes `results/tables/` and any `*_SMOKE.*` files; the committed CSVs and PNGs are kept |
| `make all` | Runs `gw`, `drp`, `tables` and `test`: the full offline reproduction |

There is also one target per analysis notebook, named as in the notebook headers: `gw-eda` (03), `gw-modeling` (04),
`gw-evaluation` (05), `gw-robustness` (06), `gw-original-sample` (07), `drp-broad` (06_01), `drp-sa` (06_02),
`drp-evaluation` (07), `drp-pu` (08) and `drp-robustness` (09). They do not check dependencies, so run `gw-modeling`
before `gw-evaluation` or `gw-robustness`. `TUNE_TRIALS=<n>` sets `PSAR_TUNE_TRIALS` for `drp`, `drp-broad` and
`drp-sa`. The `Makefile` is the authority on exactly which notebooks each target runs.

---

## Grant Witness

```mermaid
flowchart TD
  raw["00_data/{cdc,epa,nih,nsf,samhsa}_terminations.csv<br/>(manual download)"]
  kw["general/data/banned_words_PEN_2604.txt<br/>general/data/banned_words.txt"]
  n01["01_data_prep<br/>(upstream)"]
  c01["00_data/01_{agency}.csv"]
  n02["02_embeddings<br/>(upstream, GPU)"]
  p02["00_data/02_{agency}_nomic.parquet"]
  cfg["config/gw_optuna_best_params.json"]
  n03["03_eda"]
  n04["04_modeling"]
  n05["05_evaluation"]
  n06["06_robustness"]
  n07["07_original_sample_check"]
  pred["results/grant_witness/<br/>test_predictions.csv<br/>gw_model_comparison.csv<br/>gw_within_agency_aucpr.csv<br/>gw_lr_refit.csv"]
  raw --> n01
  kw --> n01
  n01 --> c01 --> n02 --> p02
  raw --> n03
  p02 --> n03
  p02 --> n04
  cfg --> n04
  n04 --> pred
  pred --> n05
  pred --> n06
  p02 --> n05
  p02 --> n06
  p02 --> n07
  cfg --> n07
  pred -. optional .-> n07
```

**Order.** Run `03` at any time. `04` must run before `05` and `06`, and should run before `07`.

**Sample.** Every analysis notebook uses the **corrected full sample**, built in memory by `psar.gw.load_gw("full")`
or `load_gw_all()`: 11,434 rows from NIH, NSF, EPA and SAMHSA; de-duplicating on abstract (290 null abstracts
collapse to one row) leaves 10,700 grants, split 80/20 stratified with seed 42 into 8,560 / 2,140. Financial values
are imputed with training medians, a missing `org_state` becomes `"missing"`, and `start_year` is not a feature
(DECISIONS 7.1, 7.2). CDC is excluded because it has no abstracts.

### 01_data_prep (upstream)

- **Purpose.** Harmonises column names across the five Grant Witness exports, tags each row with its agency, cleans
  `status`, and adds the keyword-risk features (`psar.keywords.add_flagged_column_vectorized`).
- **Inputs.** `grant_witness/00_data/{cdc,epa,nih,nsf,samhsa}_terminations.csv` (read as latin1; the mojibake is
  kept), `general/data/banned_words_PEN_2604.txt`, `general/data/banned_words.txt`.
- **Outputs.** In `OUTPUT_DIR`: `01_epa.csv`, `01_nih.csv`, `01_nsf.csv`, `01_samhsa.csv`, and `01_cdc.csv` (CDC
  without keyword columns).
- **Flags.** `PSAR_GW01_OUTPUT_DIR`. The default is the committed folder, so set it to a scratch folder for a check.
- **Runtime.** About 5 minutes, offline.
- **Reproducibility.** A re-run matches the committed files except for the keyword `total_*` columns,
  `has_flagged_terms_total` and `avg_repetition`, which come from an older case-sensitive counter
  ([`DATA.md`](DATA.md#frozen-keyword-features)).

### 02_embeddings (upstream)

- **Purpose.** Embeds abstracts and titles with `nomic-ai/nomic-embed-text-v1.5`: 768 dimensions, prefix
  `classification: `, `MAX_SEQ_LENGTH = 1024`, batch size 128.
- **Inputs.** `grant_witness/00_data/01_{epa,nih,nsf,samhsa,cdc}.csv`.
- **Outputs** (only when `RUN_EMBEDDINGS = True`). `02_{nih,nsf,epa,samhsa}_nomic.parquet` (abstract and title
  embeddings) and `02_cdc_nomic.parquet` (title embeddings only; not used by the models).
- **Flags.** `RUN_EMBEDDINGS = False` (the default only checks that the inputs exist); `MODEL_REVISION = None`;
  `PSAR_GW02_OUTPUT_DIR`.
- **Needs.** Network access to the Hugging Face Hub, `torch`, `sentence-transformers`, `einops` (the `upstream` extra).
  A GPU is recommended. **Runtime.** Minutes on a GPU, hours on a CPU.
- **Note.** The parquets line up with the 01 CSVs by row order only; there is no stable row id.

### 03_eda (analysis)

- **Purpose.** Dataset statistics and exploration: Table 1, the sample flow (11,434 → 10,700), outcome composition,
  missingness, text length, keyword features (including the EPA case-sensitivity artefact), the Duke freeze cluster,
  agency-specific terms and the structure of the embeddings.
- **Inputs.** The raw `*_terminations.csv` (Table 1 shapes only) and `02_{nih,nsf,epa,samhsa}_nomic.parquet`.
- **Outputs: tables.** `gw_table1_raw_by_agency`, `gw_sample_flow`, `gw_status_by_agency`, `gw_dataset_composition`,
  `gw_dataset_coverage`, `gw_missingness_by_group`, `gw_missingness_by_feature`, `gw_start_date_missing_by_agency`,
  `gw_text_length_by_agency`, `gw_keyword_features_by_agency`, `gw_keyword_features_by_class`, `gw_duke_cluster`,
  `gw_agency_specific_terms`, `gw_embedding_pca_variance`.
- **Outputs: figures.** `gw_status_by_agency`, `gw_text_length`, `gw_keyword_features`, `gw_embeddings_pca`,
  `gw_embeddings_tsne`.
- **Flags.** `TSNE_SAMPLE = 2000`. **Runtime.** About 1 minute.

### 04_modeling (analysis)

- **Purpose.** Text-only baselines, the logistic-regression (LR) feature-group refit, the six-family model
  comparison (stored Optuna parameters refit on CPU), SHAP group shares, top TF-IDF terms and the test-set
  predictions used by 05 and 06.
- **Inputs.** `02_{nih,nsf,epa,samhsa}_nomic.parquet` (through `psar.gw.load_gw("full")`) and
  `config/gw_optuna_best_params.json`.
- **Outputs: tables.**

  | Name | Content |
  |---|---|
  | `gw_sample_summary` | sample size and prevalence per agency and split |
  | `gw_text_baselines` | text-only baselines (Table 4, App. H) |
  | `gw_lr_refit` | LR feature-group refit |
  | `gw_model_comparison`, `gw_model_comparison_aucpr` | six families × eight conditions, per-agency AUC-PR |
  | `gw_within_agency_aucpr` | within-agency AUC-PR, mean over families |
  | `gw_shap_groups` | SHAP group shares (Figure 3) |
  | `gw_top_terms`, `gw_term_agency_profile` | top-20 terms (C=1) and the duke / supplement / agreement profile |
  | `test_predictions` | test scores read by 05 and 06 |

- **Outputs: figures.** `gw_shap_groups`.
- **Flags.** `RUN_OPTUNA = False` (True re-runs the CPU search, many hours); `RUN_MODEL_CV = False` (True adds 5-fold
  CV columns to the family comparison, about 5× slower); `N_JOBS = 8`.
- **Runtime.** 45-60 minutes, mostly the model-family refit.

### 05_evaluation (analysis, needs 04)

- **Purpose.** Error analysis on the 2,140 test grants: overall confusion, per-agency errors, what recipient state
  adds, whether false positives carry agency boilerplate, and example errors.
- **Inputs.** `results/grant_witness/test_predictions.csv` (from 04), joined on `row_id` to `load_gw("full")`.
- **Outputs.** `gw_confusion_overall`, `gw_per_agency_errors`, `gw_state_effect`, `gw_boilerplate_in_errors`,
  `gw_error_examples`.
- **Flags.** `THRESHOLD = 0.5`, `TEXT_CHARS = 300`. **Runtime.** Under 1 minute.

### 06_robustness (analysis, needs 04)

- **Purpose.** Robustness checks: label composition and identity baselines (agency, state, institution), grouped
  versus random CV, bootstrap CIs, leave-one-agency-out, results without the Duke cluster, institution and place names
  masked, and a temporal split (train before 1 May 2025). The within-agency table is read from 04 and displayed.
- **Inputs.** `02_*_nomic.parquet`; from 04: `gw_model_comparison.csv`, `gw_within_agency_aucpr.csv`,
  `test_predictions.csv` (checked to exist).
- **Outputs: tables.** `gw_status_counts`, `gw_identity_baselines`, `gw_grouped_split`, `gw_bootstrap_ci`,
  `gw_leave_agency_out`, `gw_without_duke`, `gw_masked_text`, `gw_temporal_split`, `gw_temporal_split_counts`.
- **Outputs: figures.** `gw_bootstrap_ci`.
- **Flags.** `AGENCIES_EVAL = ["EPA", "NIH", "NSF"]` (SAMHSA has one test positive). **Runtime.** About 7-10 minutes.

### 07_original_sample_check (analysis; reads 04 if present)

Rebuilds the complete-case sample of the February 2026 analysis; see the
[last section](#relation-to-the-february-2026-analysis).

---

## Data Rescue Project

```mermaid
flowchart TD
  portal["GitHub datarescueproject/portal<br/>+ DataCite API (network)"]
  n01["01_data_prep_drp<br/>(upstream)"]
  trk["00_data/datarescuetracker.csv"]
  n02["02_eda_dgm_dgf<br/>(upstream; LLM + manual match check)"]
  pos["00_data/02_03_drp_in_dgf_formodeling.parquet<br/>(frozen positive list, 1,313)"]
  api["catalog.data.gov /api/v1/search (network)"]
  crawl["scripts/fetch_datagov_catalog.py<br/>(make crawl)"]
  db["00_data/datagov_catalog.duckdb"]
  n5a["05a_catalog_snapshot"]
  rel["snapshots/2026-12/positives_relocated.parquet"]
  n5b["05b_snapshot_pools<br/>(embeddings: torch, MPS/GPU)"]
  pools["snapshots/2026-12/05_broad.parquet, 05_sa.parquet"]
  unl["snapshots/2026-12/05_unlabeled_text.parquet"]
  cfg["config/drp_*_optuna_best_params_2026-12.json"]
  a61["06_01_modeling_broad"]
  a62["06_02_modeling_sa"]
  a7["07_evaluation"]
  a8["08_pulearning"]
  a9["09_robustness"]
  portal --> n01 --> trk
  n01 --> n02 --> pos
  api --> crawl --> db --> n5a
  pos --> n5a --> rel --> n5b
  db --> n5b
  n5b --> pools
  n5b --> unl
  pools --> a61
  pools --> a62
  pools --> a7
  pools --> a9
  cfg --> a61
  cfg --> a62
  rel --> a8
  unl --> a8
  rel --> a9
  trk --> a9
```

**Order.** `make crawl` → 05a → 05b (`make drp-snapshot`) → the five analysis notebooks, which do not read each
other's outputs and can run in any order. The snapshot files are committed, so the analysis needs neither the crawl
nor 05a / 05b.

**Pools.** `psar.drp.load_drp(pool)` loads a pool and makes an 80/20 stratified split with seed 42: broad
(`snapshots/2026-12/05_broad.parquet`) 2,192 records (1,096 / 1,096), split 1,753 / 439; same-agency (SA,
`05_sa.parquet`) 856 records (428 / 428), split 684 / 172. The SA pool has no CDC record (DECISIONS 3.2).

**Publisher identity.** `psar.drp.agency_key` (agency), `psar.drp.publisher_stratum` (normalised publisher string,
the primary publisher baseline) and the raw `publisher` string; `psar.drp.is_cdc` defines CDC; `psar.drp.series_key`
defines dataset series.

### Upstream: the positive list (01, 02)

**01_data_prep_drp.** Scrapes the DRP portal's dataset metadata, recovers DOIs from rescued-copy URLs, enriches them
with DataCite, and keeps the entries that have a title and an abstract.
- Inputs: the GitHub repository `datarescueproject/portal` at `PORTAL_REF` (only when `REFRESH_SCRAPE = True`;
  otherwise the committed `datarescuetracker.csv` and `resources.csv`), the DataCite REST API, the keyword lists.
- Outputs (`00_data/`): `datarescuetracker.csv` and `resources.csv` (only when re-scraping), `01_portal_commit.txt`,
  `df_scraped.csv`, `01_datacite_raw.jsonl` (cached responses), `drp_withdoi.csv` (2,539 rows).
- Runtime: tens of minutes (about 2,400 sequential DataCite requests). A re-run overwrites committed files with the
  live state of the sources.

**02_eda_dgm_dgf.** Matches the DRP entries to the data.gov catalogue and the Harvard LIL data.gov mirror by
normalised title (exact match and rapidfuzz ≥ 80) and writes the positive list after the LLM / manual check.
- Inputs: `00_data/datagov_full.jsonl` and `00_data/metadata.jsonl` (manual downloads, not committed),
  `drp_withdoi.csv`, `02_01_all_matches.parquet`, `02_01_all_matches_checked.xlsx`.
- Outputs: `02_dgf.parquet` and `02_dgm.parquet` (not committed), `02_01_all_matches.{parquet,xlsx}`,
  `02_02_drp_leakage_analysis.parquet`, **`02_03_drp_in_dgf_formodeling.parquet`** (1,313 positives).
- Frozen step: exact matches were coded 1; the 574 non-exact matches were coded by Claude Opus 4.6 with the Appendix D
  prompt, and 20% of them were checked by hand (`02_01_all_matches_checked.xlsx`, sheet `original`, column
  `checked`). No log of the LLM run exists. A re-run rewrites `02_01_all_matches.xlsx`, which was edited by hand.

### 05a_catalog_snapshot (snapshot build)

- **Purpose.** Describe the crawl (passes, times, the catalogue's own count, drift), profile the catalogue, compare it
  with the February 2026 copy, relocate the 1,313 frozen positives (C7; 1,130 relocated, 1,096 modelling positives)
  and measure the evidence for corrections C1-C3 and C6.
- **Inputs.** `00_data/datagov_catalog.duckdb` (read-only), `00_data/02_03_drp_in_dgf_formodeling.parquet`; the
  February pools for the overlap table only.
- **Outputs.** `snapshots/2026-12/positives_relocated.parquet`, `positives_relocation.csv`, `05a_summary.json`;
  tables `snapshot_crawl_runs`, `snapshot_catalogue_profile`, `snapshot_feb_overlap`, `snapshot_relocation_summary`,
  `snapshot_relocation_not_found_publishers`, `snapshot_corrections_evidence`, `snapshot_univariate_auc_provisional`.
- **Runtime.** About 2 minutes.

### 05b_snapshot_pools (snapshot build)

- **Purpose.** Build the pools with the code and parameters of `psar.catalog` and corrections C1-C6, C11 and T1:
  public datasets only, EO 14168 notice stripped, near-dedup (title topic + TF-IDF 0.7), negatives that exclude the
  positives' keys, series and collections, case-insensitive keyword features, broad negatives matched to the
  positives' federal mix, SA negatives matched per agency and publisher string with CDC excluded
  (`psar.catalog.sample_sa_stratified`, `SA_EXCLUDE_CDC`), a feature audit, and Nomic embeddings of every pool record
  at a pinned model revision. No pool column may be filled for one class only.
- **Guard.** 05b refuses to build if `src/` or the cell sources of 05a / 05b differ from the git HEAD commit
  (`psar.catalog.require_clean_code`); `PSAR_ALLOW_DIRTY_BUILD=1` overrides with a warning.
- **Inputs.** The crawl database, 05a's outputs, `04_drp_in_dgf_nomic.parquet` (embedding check). The embedding model
  is downloaded from Hugging Face on the first run; needs `torch`, `sentence-transformers`, `einops` and `duckdb`.
- **Outputs** (`snapshots/2026-12/`): `05_broad.parquet`, `05_sa.parquet`, `05_unlabeled_text.parquet`, `funnel.csv`,
  `MANIFEST.json`; tables `snapshot_funnel`, `snapshot_pool_composition`, `snapshot_sa_strata`,
  `snapshot_univariate_auc_pools`, `snapshot_embedding_check`.
- **Runtime.** About 6 minutes on a 10-core laptop with Apple MPS.

### 06_01_modeling_broad (analysis)

- **Purpose.** All supervised models on the broad pool: feature screening, LR baselines, metadata coefficients and
  ablation, the LR refit, the six-family comparison, SHAP group shares and top terms.
- **Inputs.** `snapshots/2026-12/05_broad.parquet`, `config/drp_broad_optuna_best_params_2026-12.json`.
- **Outputs: tables.**

  | Name | Content |
  |---|---|
  | `broad_univariate_auc`, `broad_flag_rates` | feature screening (§1.2) |
  | `broad_lr_variants`, `broad_text_baselines` | text-only baselines (§2; Table 4, App. H) |
  | `broad_metadata_coefficients`, `broad_metadata_ablation` | metadata models (§3, §4.1) |
  | `broad_refit` | LR feature-group refit (§4; Tables 5 / 14) |
  | `broad_optuna_summary`, `broad_model_comparison`, `broad_best_params` | search, six-family comparison, parameters (§5; Tables 3, 18, 19) |
  | `broad_popularity_ablation` | every model with and without `popularity` (§5.1) |
  | `broad_shap_group_shares` | SHAP group shares (§6; Figure 4) |
  | `broad_top20_tfidf_terms` | top-20 terms, C=1 (§7; Table 6) |
  | `broad_snapshot_comparison` | headline cells next to the February 2026 analysis |

- **Outputs: figures.** `drp_broad_shap_groups`.
- **Flags.** `RUN_OPTUNA` is True only while the parameter file is missing (`PSAR_RUN_OPTUNA=1|0` forces it).
  Search: TPE seed 42, `TUNE_TRIALS` per family × condition (`models.tune_trials()`, default 15), MedianPruner,
  30 studies in `TUNE_WORKERS = 5` processes. The stored broad parameters come from a 30-trial search
  (`broad_optuna_summary.csv`). "Best family" rows pick the family with the highest CV AUC-PR
  (`psar.evaluation.best_family`).
- **Runtime.** About 1 hour with the stored parameters; the 30-trial search took 275 min of wall time on a loaded laptop.

### 06_02_modeling_sa (analysis)

- **Purpose.** The same analyses on the SA pool, plus identity baselines and a check of the term list of the first
  manuscript.
- **Inputs.** `snapshots/2026-12/05_sa.parquet`, `config/drp_sa_optuna_best_params_2026-12.json`.
- **Outputs: tables.**

  | Name | Content |
  |---|---|
  | `sa_univariate_auc`, `sa_flag_rates`, `sa_landing_page_by_publisher` | feature screening (§1.2) |
  | `sa_lr_variants`, `sa_text_baselines` | text-only baselines (§2) |
  | `sa_identity_baselines` | agency, normalised string, raw string, parent organisation (§2.2) |
  | `sa_metadata_coefficients`, `sa_metadata_ablation` | metadata models (§3, §4.1) |
  | `sa_refit` | LR feature-group refit (§4) |
  | `sa_popularity_ablation` | LR (§4.3) and model families (§5.3) with and without `popularity` |
  | `sa_optuna_summary`, `sa_model_comparison`, `sa_best_params` | search, six-family comparison, parameters (§5) |
  | `sa_shap_group_shares` | SHAP group shares, same metadata for both representations (§6) |
  | `sa_top20_tfidf_terms`, `sa_table6_terms_check` | top-20 terms, C=1; coefficients of the first manuscript's term list (§7) |
  | `sa_snapshot_comparison` | headline cells next to the February 2026 analysis (§9) |

- **Outputs: figures.** `drp_sa_shap_groups`.
- **Flags.** `RUN_OPTUNA` as in 06_01, plus `FORCE_RETUNE = False`. Search: `TUNE_TRIALS` (default 15),
  `TUNE_WORKERS = 2` processes with `TRIAL_JOBS = 4` concurrent trials each (`run_optuna(trial_n_jobs=4)`).
- **Runtime.** About 0.7 h with the stored parameters (estimate); the 15-trial search took 152.4 min of wall time
  (notebook about 3.2 h on a loaded laptop). Trial threads speed up XGBoost but slow HistGradBoost and the MLP (Python
  GIL); the two HistGradBoost embedding studies took about 2 h each.
- **Note.** The "L1" variants here are true L1 (liblinear, unseeded; they move by up to about 1e-3 between runs).

### 07_evaluation (analysis)

- **Purpose.** Error analysis on the SA test set (172 records): text baselines including the flagged-term ratio,
  three publisher priors (agency key, normalised string, raw string), a TP / FN / FP / TN outcome profile (risk
  vocabulary, surveillance vocabulary), per-publisher error rates (agency key), errors shared by all three text models
  and the vocabulary behind them. The CDC-specific rows are skipped with a printed note (the SA pool has no CDC).
- **Inputs.** `snapshots/2026-12/05_sa.parquet` (the same split as 06_02).
- **Outputs: tables.** `sa_error_baselines`, `sa_error_keyword_cv`, `sa_error_outcome_profile`, `sa_error_records`,
  `sa_error_by_publisher`, `sa_error_consistent`, `sa_error_top_terms`, `sa_error_class_terms`.
- **Outputs: figures.** `drp_sa_error_profile`, `drp_sa_error_by_publisher`.
- **Flags.** `THRESHOLD = 0.5`, `MIN_PUB_TEST = 10`, `TOP_N = 25`. **Runtime.** Under 30 seconds.

### 08_pulearning (analysis)

- **Purpose.** Bagged PU learning: a linear SVM per bag on TF-IDF features, positives against an equal-sized draw
  from the unlabeled pool, out-of-bag averaging, 20% of the positives' dataset series held out, review tiers (High
  > 0.60, Medium 0.35-0.60, Low < 0.35).
- **Inputs.** `snapshots/2026-12/positives_relocated.parquet` (1,096 positives, EO 14168 notice stripped on reading;
  series-grouped split 887 / 209) and `snapshots/2026-12/05_unlabeled_text.parquet` (168,071 records; the 93 records
  in a positive's series or collection are removed from the pool, leaving 167,978, and scored separately).
- **Outputs: tables.** `pu_convergence`, `pu_holdout_scores`, `pu_holdout_split_comparison` (series-grouped holdout
  vs random 80/20 split), `pu_tier_counts`, `pu_high_tier_agencies`, `pu_top_candidates`, `pu_related_scores`,
  `pu_summary` (including the CDC / non-CDC holdout and the org-type mix of the top 100 and the High tier). Every CSV
  has a `mode` column.
- **Outputs: figures.** `drp_pu_convergence`, `drp_pu_holdout_hist`, `drp_pu_tiers`.
- **Flags.**

  | Flag | Default | Meaning |
  |---|---|---|
  | `RUN_CONVERGENCE` | True | bag-count diagnostic (200 bags); the run uses its first stable checkpoint (155) |
  | `RUN_EMBEDDING_PU` | False | secondary PU run on Nomic embeddings; needs a pool with embeddings |
  | `POOL_SCOPE` | `"broad"` | `"same_agency"` restricts the pool to DRP publishers |
  | `RANK_BY` | `"pu"` | `"composite"`: mean percentile of the PU score and the TF-IDF centroid similarity |
  | `N_JOBS` | -1 | joblib workers |
  | `USE_CUML` | automatic | GPU path only if RAPIDS cuML is installed |

- **Runtime.** 28-52 minutes on a loaded 10-core laptop (`pu_summary.csv` `runtime_s_*`: diagnostic 9.8 min, PU run
  38.8 min, random-split comparison 2.2 min in the latest run).

### 09_robustness (analysis)

- **Purpose.** Robustness checks for both pools: identity baselines (§2), series-grouped CV and the series-unseen test
  (§3), bootstrap CIs (§4), agency-grouped CV and within-publisher ranking (§5), leave one agency out on SA (§6), CDC
  removed and train-without-CDC on the broad pool (§7), publisher and place names masked (§8), an approximate temporal
  split by rescue date with the CDC share of each side and a broad variant without CDC (§9), the canonical refit (§10),
  publisher-string-grouped CV, a string-balanced subset and a twin-free test (§10b). Steps that need CDC records are
  skipped for the SA pool with a printed note.
- **Inputs.** Both pools, `00_data/datarescuetracker.csv` (rescue dates), `positives_relocated.parquet` (the titles
  and publishers of the frozen list, used to match tracker entries).
- **Outputs: tables.** `identity_baselines`, `grouped_split`, `series_unseen_test`, `bootstrap_ci`,
  `publisher_grouped_cv`, `leave_one_publisher_out`, `cdc_removed`, `masked_text`, `temporal_split`,
  `corrected_pool_refit`, `corrected_pool_summary`, `publisher_string_grouped_cv`, `twin_free_test`,
  `robustness_snapshot_comparison`.
- **Outputs: figures.** `drp_bootstrap_ci`.
- **Runtime.** About 5 minutes.

---

## Relation to the February 2026 analysis

This pipeline adopts the notebooks of the February 2026 analysis (the first manuscript) and their order, with these
changes: the DRP data come from a recorded crawl through 05a / 05b instead of the February chain 03 → 04 → 05; the SA
pool is matched per agency and publisher string and excludes CDC; the DRP parameters are tuned on these pools; the
GW analysis uses the corrected sample. The same notebooks still run the February analysis.

**Running it.** `make drp SNAPSHOT=2026-02` (and every `drp-*` / `robustness` target with `SNAPSHOT=2026-02`)
executes **scratch copies** of the DRP notebooks into `build/notebooks/2026-02/` (gitignored); the tables go to
`results/data_rescue_project_2026-02/` and the figures to `results/figures/2026-02/`, and must come out byte-identical
(`git diff` is empty). Running `PSAR_DRP_SNAPSHOT=2026-02 jupyter nbconvert --execute --inplace ...` by hand, or
`make ... INPLACE=1`, **overwrites the committed notebooks' outputs**; restore them with
`git checkout -- data_rescue_project/*.ipynb`. Safe manual form: `PSAR_DRP_SNAPSHOT=2026-02 .venv/bin/jupyter nbconvert
--to notebook --execute --output-dir=build/notebooks/2026-02 --ExecutePreprocessor.kernel_name=psar
--ExecutePreprocessor.timeout=-1 <nb>`. `make tables` formats the manuscript tables from the 2026-02 results.

**What the notebooks do differently on 2026-02.**
- Inputs: `00_data/05_broad_nb.parquet` (2,626 records, 1,313 / 1,313, split 2,100 / 526) and `00_data/05_sa.parquet`
  (2,514, 1,313 / 1,201, split 2,011 / 503), both frozen; parameters `config/drp_{broad,sa}_optuna_best_params.json`
  (the original GPU searches), refit and never re-searched (a forced search uses the original settings: XGBoost 80
  trials, other broad families 20, SA 80).
- Publisher identity is the raw publisher string, as published; the `paper_*` comparison columns and the asserts
  against the manuscript's values are written; DRP 09 replays the revision's shared bootstrap RNG stream (the GW draws
  first), uses the frozen titles for the temporal split, and §10 rebuilds the broad pool with the intended 1%
  non-federal negatives from `05_c0_nonfed_nb.parquet` (`corrected_pool_composition`, `corrected_pool_refit`,
  `corrected_pool_summary`; at most 0.0056 change).
- DRP 08 needs `05_nondrp.parquet` or `05_nondrp_text.parquet` (268,100 records, not committed); without them it runs
  in **SMOKE mode** on the committed `05_c0_nonfed_nb.parquet` (14,016 records, 5 bags, a 20-bag diagnostic) and
  writes `*_SMOKE` files, which are gitignored and are not results. The holdout is a random 80/20 split.
- Runtimes: 06_01 about 55 min, 06_02 15-70 min, 07 under 1 min, 08 about 3 min (SMOKE), 09 about 4-6 min.

**The February DRP chain (upstream, not executed).**
- `03_deduplication`: near-deduplicates the February catalogue (`02_dgf.parquet`, 514,352 records → 269,083) within
  title-topic groups (exact normalised-description duplicates, then greedy TF-IDF cosine clustering at 0.7);
  `RUN_THRESHOLD_SENSITIVITY = False`; about 18 minutes; output `03_dgf_dedup.parquet` (not committed). The same code
  is `psar.catalog.topical_dedup`.
- `04_embeddings`: Nomic title and description embeddings of the de-duplicated catalogue
  (`04_dgf_dedup_nomic.parquet`, not committed) and of the 1,313 positives (`04_drp_in_dgf_nomic.parquet`, committed;
  Colab GPU fp16). `RUN_EMBEDDINGS = False`.
- `05_negativeclass`: broad negatives (no banned keyword, 99% federal / 1% non-federal intended), SA negatives (DRP
  publishers, proportional to their frequency) and the unlabeled pool (268,100 records). Writes to `00_data/rebuild/`
  by default, so a re-run never overwrites the committed pools. Cell 24 read the federal file as the non-federal pool
  (fixed; the committed `05_broad_nb.parquet` is 100% federal).

**07_original_sample_check (GW).** Rebuilds the complete-case sample of the February analysis
(`load_gw("paper")`: the date parse that fails for EPA, `start_year` as a feature, incomplete rows dropped after the
split; 5,761 / 1,431) and puts its LR refit, six-family comparison (`RUN_MODEL_COMPARISON = True`, about 20 min),
SHAP shares and per-agency errors next to the manuscript and the corrected sample. Inputs: `02_*_nomic.parquet`,
`config/gw_optuna_best_params.json`, 04's `gw_model_comparison.csv` and `gw_lr_refit.csv` (falling back to
`general/revision/results/`). Outputs: `original_sample_composition`, `original_sample_dropped_rows`,
`original_sample_lr_refit`, `original_sample_lr_refit_comparison`, `original_sample_model_comparison`,
`original_sample_table3_comparison`, `original_sample_shap_groups`, `original_sample_per_agency`. Runtime 20-25
minutes. It reproduces the manuscript's refit within 0.0044 and 35 of 36 Table 3 cells within 0.01.

How each manuscript item maps to these outputs is in [RESULTS.md appendix B](RESULTS.md#appendix-b-the-february-2026-analysis).
