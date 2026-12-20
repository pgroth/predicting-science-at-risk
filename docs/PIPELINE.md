# Pipeline

This document lists every notebook of both studies in order, with its purpose, exact inputs and outputs, flags,
laptop runtime and dependencies. It also lists where the regenerated results differ from the submitted paper.
Data files are described in [`DATA.md`](DATA.md), and how the two DRP data snapshots were made in
[`DATA_CREATION.md`](DATA_CREATION.md). The paper-item-to-CSV map is [`RESULTS.md`](RESULTS.md), the
judgement calls are in [`DECISIONS.md`](DECISIONS.md), and the paper statements that changed are in
[`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

## Conventions

- **Two kinds of notebook.**
  - **Upstream** notebooks need network access, a GPU, manual downloads or an LLM/manual step. They are cleaned
    and documented but not executed by `make`. Their outputs are committed.
  - **Analysis** notebooks run offline on a laptop CPU from committed data. They are executed in place, so the
    committed notebook shows fresh outputs.
- **Shared code.** Every notebook imports the `psar` package (`src/psar`). Paths come from `psar.paths`: `ROOT`,
  `GW_DATA` = `grant_witness/00_data`, `DRP_DATA` = `data_rescue_project/00_data`, `GENERAL_DATA` = `general/data`,
  `CONFIG` = `config`, `RESULTS` = `results`, `FIGURES` = `results/figures`.
- **DRP data snapshots.** The DRP notebooks run on one of two data snapshots
  ([DATA_CREATION.md](DATA_CREATION.md)): `2026-12` (the December 2026 crawl, default) or `2026-02` (the paper data).
  Set `PSAR_DRP_SNAPSHOT=2026-02` (or `make drp SNAPSHOT=2026-02`) to run on the paper data. The snapshot selects the
  inputs (`psar.paths.snapshot_dir`: `00_data/` for 2026-02, `00_data/snapshots/2026-12/` for 2026-12), the stored
  parameters (`config/drp_*_optuna_best_params.json` vs `..._2026-12.json`) and the output folders below.
  **Warning:** the committed notebooks show the 2026-12 outputs. `make` runs any other snapshot on scratch copies in
  `build/notebooks/<snapshot>/`; executing a DRP notebook in place with `PSAR_DRP_SNAPSHOT=2026-02` (by hand, or
  `make ... INPLACE=1`) overwrites them (see "Running the paper snapshot" below).

**Running the paper snapshot without touching the committed notebooks.** The committed DRP notebooks carry the
2026-12 outputs. `make drp SNAPSHOT=2026-02` (and every `drp-*` / `robustness` target with `SNAPSHOT=2026-02`)
therefore executes **scratch copies** into `build/notebooks/2026-02/` (gitignored); the 2026-02 tables are still
written to `results/data_rescue_project_2026-02/` and must come out byte-identical (`git diff` is empty). Running
`PSAR_DRP_SNAPSHOT=2026-02 jupyter nbconvert --execute --inplace ...` by hand, or `make ... INPLACE=1`,
**overwrites the committed notebooks' 2026-12 outputs**; restore them with `git checkout -- data_rescue_project/*.ipynb`.
Safe manual form: `PSAR_DRP_SNAPSHOT=2026-02 .venv/bin/jupyter nbconvert --to notebook --execute
--output-dir=build/notebooks/2026-02 --ExecutePreprocessor.kernel_name=psar --ExecutePreprocessor.timeout=-1 <nb>`.
- **Outputs.** `psar.io.save_table(df, study, name)` writes `results/<study>/<name>.csv`; DRP tables go to
  `results/data_rescue_project/` (2026-12) or `results/data_rescue_project_2026-02/` (paper).
  `psar.plotting.savefig(fig, name)` writes `results/figures/<name>.png`; DRP figures of the paper snapshot go to
  `results/figures/2026-02/`. The tables below give the `name` values exactly as the notebooks pass
  them. CSVs and PNGs are committed, except `*_SMOKE.*` files.
- **Seeds.** `random_state=42` throughout, unless an original seed is reproduced (for example the PU pool shuffle,
  which uses seed 0).
- **Executing one notebook** from the repository root:

  ```bash
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.kernel_name=psar --ExecutePreprocessor.timeout=-1 <notebook>
  ```

- **Environment variables.**
  - `PSAR_ROOT`: overrides the detected repository root (only needed for a non-editable install).
  - `PSAR_GW01_OUTPUT_DIR`: output folder of GW 01 (default `grant_witness/00_data`).
  - `PSAR_GW02_OUTPUT_DIR`: output folder of GW 02 (default `grant_witness/00_data`).
  - `DATACITE_MAILTO`: contact address in the DataCite User-Agent (DRP 01). It is optional and empty by default.
  - `PSAR_DRP_SNAPSHOT`: DRP data snapshot, `2026-12` (default) or `2026-02`.
  - `PSAR_RUN_OPTUNA`: `1` / `0` forces the DRP 06_01 / 06_02 hyper-parameter search on or off (default: search only
    when the snapshot's parameter file is missing).

## Make targets

| Target | What it does |
|---|---|
| `make env` | Creates `.venv` with uv, installs the pinned dependencies and `psar` (editable), and registers the kernel `psar` |
| `make gw` | Executes the GW analysis notebooks (03-07) in dependency order |
| `make drp` | Executes the DRP analysis notebooks (06_01, 06_02, 07, 08, 09) on `SNAPSHOT` (default 2026-12) |
| `make robustness` | Executes only GW `06_robustness` and DRP `09_robustness` (GW 06 needs 04's outputs) |
| `make crawl` | Crawls the data.gov catalogue into `data_rescue_project/00_data/datagov_catalog.duckdb` (network, ~35 min; `CRAWL_ARGS=...` passes options to `scripts/fetch_datagov_catalog.py`) |
| `make drp-snapshot` | Executes DRP `05a` and `05b`: builds the 2026-12 snapshot files from the crawl database (~10 min; needs torch / sentence-transformers) |
| `make snapshot-comparison` | Writes `results/data_rescue_project/snapshot_comparison.csv` (2026-02 vs 2026-12) |
| `make tables` | Runs `snapshot-comparison`, then builds the formatted paper tables into `results/tables/` (not committed). The paper tables always read the 2026-02 DRP results |
| `make test` | Runs the pytest suite |
| `make upstream-check` | Static check of the upstream notebooks (`scripts/check_upstream.py`): valid nbformat, every code cell compiles, no Colab/Drive paths. Nothing is executed |
| `make clean-results` | Deletes `results/tables/` and any `*_SMOKE.*` files; the committed CSVs and PNGs are kept |
| `make all` | Runs `gw`, `drp`, `tables` and `test`: the full offline reproduction |

There is also one target per analysis notebook, using the names in the notebook headers: `gw-eda` (03),
`gw-modeling` (04), `gw-evaluation` (05), `gw-robustness` (06), `gw-original-sample` (07), `drp-broad` (06_01),
`drp-sa` (06_02), `drp-evaluation` (07), `drp-pu` (08) and `drp-robustness` (09); the DRP ones take `SNAPSHOT=...`.
These run a single notebook and do not check dependencies, so run `gw-modeling` before `gw-evaluation` or `gw-robustness`. The `Makefile` is the
authority on exactly which notebooks each target runs.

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

**Order.** Run `03` at any time. `04` must run before `05` and `06`, and should run before `07`. 07 falls back to
the reference CSVs in `general/revision/results/` if 04's tables are missing or incomplete.

**Sample.** Every analysis notebook uses the **corrected full sample**, built in memory by `psar.gw.load_gw("full")`
or `load_gw_all()`. It has 11,434 rows from NIH, NSF, EPA and SAMHSA. De-duplicating on abstract (290 null abstracts
collapse to one row) leaves 10,700 grants, split 80/20 stratified with seed 42 into 8,560 / 2,140. Financial values
are imputed with training medians, a missing `org_state` becomes `"missing"`, and `start_year` is not a feature. The
submitted paper's complete-case sample (5,761 / 1,431 grants, with every EPA grant lost to a date-parsing bug) is
`load_gw("paper")` and is used only in 07. CDC is excluded because it has no abstracts.

### 01_data_prep (upstream)

- **Purpose.** Harmonises column names across the five Grant Witness exports, tags each row with its agency, cleans
  `status`, and adds the keyword-risk features (`psar.keywords.add_flagged_column_vectorized`).
- **Inputs.** `grant_witness/00_data/{cdc,epa,nih,nsf,samhsa}_terminations.csv` (read as latin1, which leaves
  mojibake; this is kept on purpose), `general/data/banned_words_PEN_2604.txt` and `general/data/banned_words.txt`.
- **Outputs.** In `OUTPUT_DIR`: `01_epa.csv`, `01_nih.csv`, `01_nsf.csv`, `01_samhsa.csv`, and `01_cdc.csv` (CDC
  without keyword columns).
- **Flags.** `PSAR_GW01_OUTPUT_DIR`. The default is the committed folder, so set it to a scratch folder for a check.
- **Runtime.** About 5 minutes, offline, on a CPU.
- **Reproducibility.** A re-run matches the committed files except for the keyword `total_*` columns,
  `has_flagged_terms_total` and `avg_repetition`. Those come from an older, case-sensitive counter; see
  [`DATA.md`](DATA.md#frozen-keyword-features). The raw shapes give paper Table 1.

### 02_embeddings (upstream)

- **Purpose.** Embeds abstracts and titles with `nomic-ai/nomic-embed-text-v1.5`: 768 dimensions, prefix
  `classification: `, `MAX_SEQ_LENGTH = 1024` (the paper says 8,192), batch size 128.
- **Inputs.** `grant_witness/00_data/01_{epa,nih,nsf,samhsa,cdc}.csv`.
- **Outputs** (only when `RUN_EMBEDDINGS = True`). `02_{nih,nsf,epa,samhsa}_nomic.parquet` (abstract and title
  embeddings) and `02_cdc_nomic.parquet` (title embeddings only; not used by the models).
- **Flags.**
  - `RUN_EMBEDDINGS = False`: the default only checks that the inputs exist.
  - `MODEL_REVISION = None`: the original run did not pin a revision.
  - `PSAR_GW02_OUTPUT_DIR`.
- **Needs.** Network access to the Hugging Face Hub, plus `torch`, `sentence-transformers` and `einops` (the
  `upstream` extra in `pyproject.toml`). A GPU is recommended.
- **Runtime.** Minutes on a GPU, hours on a CPU.
- **Note.** The parquets line up with the 01 CSVs by row order only; there is no stable row id.

### 03_eda (analysis)

- **Purpose.** Dataset statistics and exploration: Table 1, the sample flow (11,434 → 10,700), outcome composition,
  missingness, text length, keyword features (including the EPA case-sensitivity artefact), the Duke freeze
  cluster, agency-specific terms and the structure of the embeddings.
- **Inputs.** `grant_witness/00_data/{cdc,epa,nih,nsf,samhsa}_terminations.csv` (Table 1 shapes only) and
  `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet`.
- **Outputs: tables** (`results/grant_witness/`):
  - `gw_table1_raw_by_agency`, `gw_sample_flow`, `gw_status_by_agency`
  - `gw_dataset_composition`, `gw_dataset_coverage`
  - `gw_missingness_by_group`, `gw_missingness_by_feature`, `gw_start_date_missing_by_agency`
  - `gw_text_length_by_agency`, `gw_keyword_features_by_agency`, `gw_keyword_features_by_class`
  - `gw_duke_cluster`, `gw_agency_specific_terms`, `gw_embedding_pca_variance`
- **Outputs: figures** (`results/figures/`): `gw_status_by_agency`, `gw_text_length`, `gw_keyword_features`,
  `gw_embeddings_pca`, `gw_embeddings_tsne`.
- **Flags.** `TSNE_SAMPLE = 2000`.
- **Runtime.** About 1 minute.
- **Paper items.** Table 1; the section 3.1.1 counts; the Duke cluster; the *supplement* / *agreement* terms
  (section 4.1); the revision dataset-statistics table. This notebook supersedes the GW part of
  `general/dataset_statistics.py`. It no longer writes `00_data/03_full.parquet`, which nothing reads.

### 04_modeling (analysis)

- **Purpose.** Text-only baselines, the logistic-regression (LR) feature-group refit, the six-family model
  comparison (stored Optuna parameters refit on a CPU), SHAP group shares, top TF-IDF terms and the test-set
  predictions used by 05 and 06.
- **Inputs.** `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet` (through `psar.gw.load_gw("full")`) and
  `config/gw_optuna_best_params.json`.
- **Outputs: tables** (`results/grant_witness/`):

  | Name | Paper item |
  |---|---|
  | `gw_sample_summary` | sample size and prevalence per agency |
  | `gw_text_baselines` | Table 4 and Appendix H, GW columns |
  | `gw_lr_refit` | GW LR refit (Table 5 / Table 13), revised to the full sample |
  | `gw_model_comparison`, `gw_model_comparison_aucpr` | Table 3 GW columns, Table 15 test columns, per-agency AUC-PR |
  | `gw_within_agency_aucpr` | Table A1 (within-agency AUC-PR, mean over families) |
  | `gw_shap_groups` | Figure 3 |
  | `gw_top_terms`, `gw_term_agency_profile` | GW top-20 terms (regenerated) and the duke / supplement / agreement paragraph |
  | `test_predictions` | test scores read by 05 and 06 |

- **Outputs: figures.** `gw_shap_groups` (Figure 3).
- **Flags.**
  - `RUN_OPTUNA = False`: set True to re-run the CPU Optuna search (many hours).
  - `RUN_MODEL_CV = False`: set True to add the 5-fold CV columns of Table 15 (about 5x slower).
  - `N_JOBS = 8`: threads for XGBoost and LightGBM.
- **Runtime.** 45-60 minutes, mostly the model-family refit.

### 05_evaluation (analysis, needs 04)

- **Purpose.** Error analysis on the 2,140 test grants: overall confusion, per-agency errors, what recipient state
  adds, a check of the claim that false positives carry agency boilerplate, and example errors.
- **Inputs.** `results/grant_witness/test_predictions.csv` (from 04), and grant text and metadata from
  `psar.gw.load_gw("full")`, joined on `row_id`.
- **Outputs** (`results/grant_witness/`):
  - `gw_confusion_overall`
  - `gw_per_agency_errors` (Table A3)
  - `gw_state_effect`
  - `gw_boilerplate_in_errors`
  - `gw_error_examples`
- **Flags.** `THRESHOLD = 0.5`, `TEXT_CHARS = 300`.
- **Runtime.** Under 1 minute.

### 06_robustness (analysis, needs 04)

- **Purpose.** Revision robustness checks on the corrected sample:
  - label composition and identity baselines (agency, state, institution)
  - grouped versus random CV, and bootstrap CIs
  - leave-one-agency-out, results without the Duke cluster
  - institution and place names masked
  - a temporal split (train before 1 May 2025, test on later grants)

  Table A1 is read from 04 and displayed here, not refit.
- **Inputs.**
  - `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet`
  - from 04: `results/grant_witness/gw_model_comparison.csv`, `gw_within_agency_aucpr.csv` and
    `test_predictions.csv` (the LightGBM text+meta scores). The notebook checks that these exist.
- **Outputs: tables** (`results/grant_witness/`):

  | Name | Paper item |
  |---|---|
  | `gw_status_counts` | section 3.1 caveat |
  | `gw_identity_baselines` | Table 4b (GW rows) |
  | `gw_grouped_split` | Table A2 (GW rows) |
  | `gw_bootstrap_ci` | Table A4 (GW rows) |
  | `gw_leave_agency_out` | Table A5 (GW rows) |
  | `gw_without_duke` | Table A6 |
  | `gw_masked_text` | Table A7 (GW rows) |
  | `gw_temporal_split`, `gw_temporal_split_counts` | Table A8 |

- **Outputs: figures.** `gw_bootstrap_ci`.
- **Flags.** `AGENCIES_EVAL = ["EPA", "NIH", "NSF"]`: SAMHSA has a single positive in the test set.
- **Runtime.** About 7-10 minutes.

### 07_original_sample_check (analysis; reads 04 if present)

- **Purpose.** Rebuilds the submitted paper's complete-case sample (`load_gw("paper")`). It shows that the paper's GW
  numbers can be reproduced and puts them next to the corrected full sample. It produces no table of the revised
  paper.
- **Inputs.**
  - `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet` and `config/gw_optuna_best_params.json`.
  - The full-sample comparison uses the first complete `results/grant_witness/*model_comparison*.csv` and
    `*refit*.csv` (that is, 04's `gw_model_comparison.csv` and `gw_lr_refit.csv`). If they are missing it falls
    back to `general/revision/results/gw_model_comparison_full.csv` and `gw_refit.csv`.
  - With `RUN_MODEL_COMPARISON = False` it reads `general/revision/results/gw_model_comparison_paper.csv`.
- **Outputs** (`results/grant_witness/`):
  - `original_sample_composition`, `original_sample_dropped_rows`
  - `original_sample_lr_refit`, `original_sample_lr_refit_comparison`
  - `original_sample_model_comparison`, `original_sample_table3_comparison`
  - `original_sample_shap_groups`, `original_sample_per_agency`
- **Flags.** `RUN_MODEL_COMPARISON = True` (about 20 minutes; False skips section 4).
- **Runtime.** 20-25 minutes.
- **Findings.**
  - The LR refit matches the paper to within 0.0044.
  - Table 3: 35 of 36 cells are within 0.01. HistGB TF-IDF text differs by 0.019 (CPU against GPU, library
    versions).
  - The paper's "NIH false negatives 1 → 24" becomes 2 → 24.

---

## Data Rescue Project

```mermaid
flowchart TD
  portal["GitHub datarescueproject/portal<br/>+ DataCite API (network)"]
  n01["01_data_prep_drp<br/>(upstream)"]
  trk["00_data/datarescuetracker.csv<br/>resources.csv"]
  doi["00_data/drp_withdoi.csv"]
  dumps["datagov_full.jsonl, metadata.jsonl<br/>(manual downloads, not committed)"]
  n02["02_eda_dgm_dgf<br/>(upstream)"]
  llm["02_01_all_matches_checked.xlsx<br/>(LLM + manual check, frozen)"]
  dgf["02_dgf.parquet (not committed)"]
  pos["00_data/02_03_drp_in_dgf_formodeling.parquet"]
  n03["03_deduplication<br/>(upstream)"]
  dd["03_dgf_dedup.parquet (not committed)"]
  n04["04_embeddings<br/>(upstream, GPU)"]
  dgfe["04_dgf_dedup_nomic.parquet (not committed)"]
  pose["00_data/04_drp_in_dgf_nomic.parquet"]
  n05["05_negativeclass<br/>(upstream)"]
  broad["00_data/05_broad_nb.parquet"]
  sa["00_data/05_sa.parquet"]
  nonfed["00_data/05_c0_nonfed_nb.parquet"]
  nondrp["05_nondrp(_text).parquet (not committed)"]
  cfgb["config/drp_broad_optuna_best_params.json"]
  cfgs["config/drp_sa_optuna_best_params.json"]
  a61["06_01_modeling_broad"]
  a62["06_02_modeling_sa"]
  a7["07_evaluation"]
  a8["08_pulearning"]
  a9["09_robustness"]
  portal --> n01 --> trk
  n01 --> doi --> n02
  dumps --> n02
  llm --> n02
  n02 --> dgf --> n03 --> dd --> n04
  n02 --> pos --> n04
  n04 --> dgfe --> n05
  n04 --> pose --> n05
  n05 --> broad
  n05 --> sa
  n05 --> nonfed
  n05 --> nondrp
  broad --> a61
  cfgb --> a61
  sa --> a62
  cfgs --> a62
  sa --> a7
  pose --> a8
  nondrp -. FULL mode .-> a8
  nonfed -. SMOKE mode .-> a8
  broad --> a9
  sa --> a9
  nonfed --> a9
  trk --> a9
```

**Order.** The five analysis notebooks (06_01, 06_02, 07, 08, 09) do not read each other's outputs and can run in
any order. The upstream chain is 01 → 02 → 03 → 04 → 05. Only the committed endpoints of that chain are needed
offline.

The flowchart shows the paper snapshot (2026-02). The December 2026 snapshot replaces the chain 02-05 with a crawl and
two notebooks that read the frozen positives and write committed snapshot files:

```mermaid
flowchart TD
  api["catalog.data.gov /api/v1/search (network)"]
  crawl["scripts/fetch_datagov_catalog.py<br/>(make crawl)"]
  db["00_data/datagov_catalog.duckdb<br/>(not committed)"]
  pos["00_data/02_03_drp_in_dgf_formodeling.parquet<br/>(frozen positives)"]
  n5a["05a_catalog_snapshot"]
  rel["snapshots/2026-12/positives_relocated.parquet<br/>positives_relocation.csv, 05a_summary.json"]
  n5b["05b_snapshot_pools<br/>(embeddings: torch, MPS/GPU)"]
  pools["snapshots/2026-12/05_broad.parquet, 05_sa.parquet"]
  unl["snapshots/2026-12/05_unlabeled_text.parquet"]
  man["snapshots/2026-12/MANIFEST.json, funnel.csv"]
  cfg["config/drp_*_optuna_best_params_2026-12.json"]
  ana["06_01, 06_02, 07, 09"]
  pu["08_pulearning (FULL)"]
  api --> crawl --> db --> n5a
  pos --> n5a --> rel --> n5b
  db --> n5b
  n5b --> pools --> ana
  n5b --> unl --> pu
  rel --> pu
  n5b --> man
  cfg --> ana
```

**Pools.** `psar.drp.load_drp(pool, snapshot=None)` loads a pool of the active snapshot and makes an 80/20 stratified
split with seed 42.
- 2026-02: broad (`00_data/05_broad_nb.parquet`) 2,626 records (1,313 / 1,313), split 2,100 / 526; same-agency (SA,
  `00_data/05_sa.parquet`) 2,514 records (1,313 / 1,201), split 2,011 / 503. Both files are frozen as committed.
- 2026-12 (pool schema 3): broad (`snapshots/2026-12/05_broad.parquet`) 2,192 (1,096 / 1,096), split 1,753 / 439;
  SA (`snapshots/2026-12/05_sa.parquet`) 2,192 (1,096 / 1,096), split 1,753 / 439.

### 01_data_prep_drp (upstream)

- **Purpose.** Scrapes the DRP portal's dataset metadata, recovers DOIs from rescued-copy URLs (Table 2 /
  Appendix B), enriches them with DataCite, and keeps the entries that have a title and an abstract.
- **Inputs.** The GitHub repository `datarescueproject/portal` at `PORTAL_REF` (only when `REFRESH_SCRAPE = True`;
  otherwise the committed `datarescuetracker.csv` and `resources.csv`), the DataCite REST API, and the keyword lists
  in `general/data/`.
- **Outputs** (`data_rescue_project/00_data/`):
  - `datarescuetracker.csv` and `resources.csv` (only when re-scraping)
  - `01_portal_commit.txt` (new; only when re-scraping)
  - `df_scraped.csv` (not used downstream)
  - `01_datacite_raw.jsonl` (new: cached DataCite responses)
  - `drp_withdoi.csv` (2,539 rows)
- **Flags.**
  - `REFRESH_SCRAPE = False`
  - `PORTAL_REF = 'main'`: the original run was unpinned.
  - `DATACITE_MAILTO` (environment variable).
- **Runtime.** Tens of minutes, because of about 2,400 sequential DataCite requests.
- **Note.** A re-run overwrites committed files with the live state of the sources.

### 02_eda_dgm_dgf (upstream)

- **Purpose.** Parses the data.gov catalogue (dgf) and the Harvard LIL data.gov mirror (dgm), and matches the DRP
  entries to them by normalised title (exact match, and rapidfuzz ≥ 80). After the LLM/manual check of the matches
  it writes the 1,313 positives.
- **Inputs.**
  - `00_data/datagov_full.jsonl` and `00_data/metadata.jsonl` (manual downloads)
  - `00_data/drp_withdoi.csv`
  - `00_data/02_01_all_matches.parquet` and `00_data/02_01_all_matches_checked.xlsx`
- **Outputs** (`00_data/`):
  - `02_dgf.parquet` (514,352 records) and `02_dgm.parquet` (311,820 records): not committed
  - `02_01_all_matches.parquet` and `02_01_all_matches.xlsx`
  - `02_02_drp_leakage_analysis.parquet` (descriptive)
  - **`02_03_drp_in_dgf_formodeling.parquet`** (1,313 positives)
- **Needs.** The two dumps (several GB), `orjson`, `rapidfuzz`, and `sentence-transformers`/`torch`. The Nomic
  similarity columns are descriptive only (about 10 minutes on Apple MPS).
- **Caution.** A re-run rewrites `02_01_all_matches.xlsx`. The committed copy was edited by hand after export.
- **Frozen step.** Exact matches were coded 1. The 574 non-exact matches were coded by Claude Opus 4.6 with the
  Appendix D prompt, and 20% of them were checked by hand. The result is `02_01_all_matches_checked.xlsx` (sheet
  `original`, column `checked`). No log of the LLM run exists.

### 03_deduplication (upstream)

- **Purpose.** Near-deduplicates data.gov within title-topic groups. Exact duplicates of the normalised description
  are dropped, then descriptions are clustered greedily by TF-IDF cosine similarity at 0.7. This takes 514,352
  records down to 269,083. The step is not described in the paper.
- **Inputs.** `00_data/02_dgf.parquet`.
- **Outputs.** `00_data/03_dgf_dedup.parquet` (not committed).
- **Flags.** `RUN_THRESHOLD_SENSITIVITY = False` (about 18 minutes per threshold).
- **Runtime.** About 18 minutes on a CPU.
- **Bug fix.** With pandas ≥ 3, `title_topic` came out empty. It is now restored. The kept rows are unchanged.

### 04_embeddings (upstream)

- **Purpose.** Nomic title and description embeddings for the deduplicated catalogue and for the 1,313 positives.
- **Inputs.** `00_data/03_dgf_dedup.parquet` (not committed) and `00_data/02_03_drp_in_dgf_formodeling.parquet`.
- **Outputs.** `00_data/04_dgf_dedup_nomic.parquet` (269,083 × 34; not committed) and
  `00_data/04_drp_in_dgf_nomic.parquet` (1,313 × 31; committed). The original run wrote these as `03_*_nomic`, and
  they were renamed by hand.
- **Flags.** `RUN_EMBEDDINGS = False`, `MAX_SEQ_LENGTH = 1024`, `BATCH_SIZE = 128`. The device is chosen
  automatically (cuda, then mps, then cpu), with fp16 only on CUDA. The committed vectors are Colab GPU fp16.
- **Runtime.** Hours on a CPU for the catalogue. A few minutes for the positives alone.

### 05_negativeclass (upstream)

- **Purpose.** Builds the negative classes and the unlabeled pool:
  - Broad pool: data.gov records with no banned keyword, 99% federal / 1% non-federal.
  - SA pool: records from DRP publishers, sampled in proportion to their frequency in DRP.
  - Unlabeled pool: all 268,100 non-DRP records.
- **Inputs.** `00_data/04_dgf_dedup_nomic.parquet` (not committed) and `00_data/04_drp_in_dgf_nomic.parquet`.
- **Outputs.**
  - In `NONDRP_DIR` (default `00_data/`): `05_nondrp.parquet` (several GB) and `05_nondrp_text.parquet` (text
    columns only). Neither is committed.
  - In `POOL_DIR` (default `00_data/rebuild/`, which is gitignored): `05_c0_fed_nb.parquet`,
    `05_c0_nonfed_nb.parquet`, `05_broad_nb.parquet`, `05_sa.parquet`.
  - With the default `POOL_DIR`, a re-run never overwrites the committed canonical pools.
- **Runtime.** Tens of minutes, with about 10 GB of RAM.
- **Bug fix.** The original cell 24 read the federal file as the non-federal pool. As a result, the committed
  `05_broad_nb.parquet` has 100% federal negatives, 14 of them duplicated. The committed file stays canonical. The
  corrected pool is analysed in 09.
- **Note.** The exclusion of DRP records matches on title, identifier or slug. The paper says "normalised title".

### 05a_catalog_snapshot (snapshot 2026-12; upstream-like)

- **Purpose.** Describe the December 2026 crawl (passes, times, the catalogue's own count, drift), profile the
  catalogue, compare it with February 2026, relocate the 1,313 frozen positives in the new crawl (identifier within the
  same organisation, then slug, then normalised title within the same organisation, each key applied to all
  positives before the next; correction C7; 1,130 relocated, 1,096 modelling positives), and measure the evidence
  for corrections C1
  (access level), C2 (record type), C3 (collection children, series) and C6 (single-feature shortcuts).
- **Inputs.** `00_data/datagov_catalog.duckdb` (read-only; `make crawl`), `00_data/02_03_drp_in_dgf_formodeling.parquet`;
  the February pools `05_broad_nb`, `05_sa`, `05_c0_nonfed_nb` for the comparison only.
- **Outputs.** `snapshots/2026-12/positives_relocated.parquet`, `positives_relocation.csv`, `05a_summary.json`;
  tables `snapshot_crawl_runs`, `snapshot_catalogue_profile`, `snapshot_feb_overlap`, `snapshot_relocation_summary`,
  `snapshot_relocation_not_found_publishers`, `snapshot_corrections_evidence`, `snapshot_univariate_auc_provisional`.
- **Runtime.** About 2 minutes (1.7 min measured). Run with `make drp-snapshot` (05a then 05b).

### 05b_snapshot_pools (snapshot 2026-12; upstream-like)

- **Purpose.** Build the 2026-12 pools with the code and parameters of DRP 03-05 (`psar.catalog`) plus corrections
  C1-C6 and C11: public datasets only, near-dedup (title topic + TF-IDF 0.7), negatives that exclude the positives'
  keys, series and collections, case-insensitive keyword features, broad negatives matched to the positives'
  federal mix, SA negatives matched per agency (`psar.drp.agency_key`) and, inside each agency, per publisher
  string with a top-up inside the agency (`psar.catalog.sample_sa_stratified`, pool schema 3), a feature audit, and
  Nomic embeddings of every pool record at a pinned model revision. Since pool schema 2: the EO 14168 notice is
  stripped from all text before the funnel, the near-dedup sort is stable, bookkeeping columns are dropped (and no
  column may be filled for one class only), and `MANIFEST.json` records the Python, platform, package versions and
  code state.
- **Guard.** 05b refuses to build if `src/` or the cell sources of 05a / 05b differ from the git HEAD commit
  (`psar.catalog.require_clean_code`); `PSAR_ALLOW_DIRTY_BUILD=1` overrides with a warning. Commit code changes
  first; refreshed 05a outputs do not count.
- **Inputs.** The crawl database, 05a's outputs, `04_drp_in_dgf_nomic.parquet` (embedding check). The embedding model
  is downloaded from Hugging Face on the first run; needs `torch`, `sentence-transformers`, `einops` (pyproject extra
  `upstream`) and `duckdb`.
- **Outputs** (`snapshots/2026-12/`, committed): `05_broad.parquet`, `05_sa.parquet`, `05_unlabeled_text.parquet`,
  `funnel.csv`, `MANIFEST.json`; tables `snapshot_funnel`, `snapshot_pool_composition`, `snapshot_sa_strata`
  (SA sampling per agency and publisher string), `snapshot_univariate_auc_pools`, `snapshot_embedding_check`.
- **Runtime.** About 6 minutes (6.1 min measured) on a 10-core laptop with Apple MPS.
- **Details.** [DATA_CREATION.md](DATA_CREATION.md) (funnel, every correction with numbers, how to rebuild).

### 06_01_modeling_broad (analysis)

- **Purpose.** All supervised models on the broad pool: feature screening, LR baselines, metadata coefficients and
  ablation, the LR refit, the six-family comparison (stored parameters refit on a CPU), SHAP group shares (with the
  bug fixed) and top terms.
- **Inputs.** The broad pool of the snapshot and its parameters: `00_data/05_broad_nb.parquet` +
  `config/drp_broad_optuna_best_params.json` (2026-02), or `snapshots/2026-12/05_broad.parquet` +
  `config/drp_broad_optuna_best_params_2026-12.json` (2026-12).
- **Outputs: tables** (`results/data_rescue_project/`):

  | Name | Paper item |
  |---|---|
  | `broad_univariate_auc`, `broad_flag_rates` | feature screening |
  | `broad_lr_variants`, `broad_text_baselines` | Table 4 and Appendix H (broad) |
  | `broad_metadata_coefficients`, `broad_metadata_ablation` | metadata models |
  | `broad_refit` | Table 5 / Table 14 (broad block) |
  | `broad_model_comparison` | Table 18, Table 3 DRP-broad columns |
  | `broad_best_params` | Table 19 |
  | `broad_shap_group_shares` | Figure 4, broad panel (corrected) |
  | `broad_top20_tfidf_terms` | Table 6 (regenerated) |

  New on 2026-12 (not paper items): `broad_optuna_summary` (the search), `broad_popularity_ablation` (§5.1, every
  model with and without `popularity`), `broad_snapshot_comparison` (§8, against the 2026-02 folder).
- **Outputs: figures.** `drp_broad_shap_groups`.
- **Flags.** `RUN_OPTUNA` is False on 2026-02 (refit the stored paper parameters). On other snapshots it is True only
  while `config/drp_broad_optuna_best_params_<snapshot>.json` is missing; `PSAR_RUN_OPTUNA=1|0` forces it. The
  2026-12 search: TPE seed 42, `TUNE_TRIALS` trials per family × condition (default 15 from 20 Dec 2026,
  `psar.models.DEFAULT_TUNE_TRIALS`; `PSAR_TUNE_TRIALS=30` or `make drp-broad TUNE_TRIALS=30` restores the 30 trials
  of the pool-schema 1-3 searches; `*_optuna_summary.csv` records the count used), pruning (MedianPruner), 30
  studies in 5 worker processes (DECISIONS D51). A forced 2026-02 search uses the original settings (XGBoost 80 trials, others 20).
- **"Best family" rows** pick the family with the highest CV AUC-PR on the training split
  (`psar.evaluation.best_family`), not the highest test score. The `paper_*` columns and the "max |test − paper|"
  check are written only on 2026-02.
- **Runtime.** 2026-02: about 55 minutes under heavy load. 2026-12: about 1 hour with the stored parameters; the run
  with the search on the schema-3 pool took about 5.5 h on a heavily loaded machine (search 275.3 min).

### 06_02_modeling_sa (analysis)

- **Purpose.** The same analyses on the SA pool, plus identity baselines and a check of the published Table 6 terms.
- **Inputs.** The SA pool of the snapshot (`00_data/05_sa.parquet` or `snapshots/2026-12/05_sa.parquet`) and its
  parameters (`config/drp_sa_optuna_best_params.json` or `..._2026-12.json`).
- **Outputs: tables** (`results/data_rescue_project/`):

  | Name | Paper item |
  |---|---|
  | `sa_univariate_auc`, `sa_flag_rates`, `sa_landing_page_by_publisher` | feature screening |
  | `sa_lr_variants`, `sa_text_baselines` | Table 4 and Appendix H (SA) |
  | `sa_identity_baselines` | Table 4b (DRP SA rows) |
  | `sa_metadata_coefficients`, `sa_metadata_ablation` | metadata models |
  | `sa_refit` | Table 5 / Table 14 (SA block) |
  | `sa_model_comparison` | Table 20, Table 3 DRP-SA columns |
  | `sa_best_params` | Table 21 |
  | `sa_shap_group_shares` | Figure 4, SA panel |
  | `sa_top20_tfidf_terms`, `sa_table6_terms_check` | Table 6 (regenerated, and checked against the published list) |

  New (not paper items): `sa_optuna_summary` (2026-12 search), `sa_popularity_ablation`, `sa_snapshot_comparison`
  (2026-12 only). The `paper_*` comparison columns and the identity-baseline assert apply only on 2026-02.
- **Outputs: figures.** `drp_sa_shap_groups`.
- **Flags.** `RUN_OPTUNA` as in 06_01 (automatic per snapshot; `FORCE_RETUNE` / `PSAR_RUN_OPTUNA`). On 2026-12 the
  30 studies run in `TUNE_WORKERS` = 2 processes with `TRIAL_JOBS` = 3 concurrent trials each
  (`run_optuna(trial_n_jobs=3)`; DECISIONS D66). A forced 2026-02 search runs 80 trials per family and condition.
- **Identity baselines.** On 2026-12 the publisher baselines are the agency (`psar.drp.agency_key`), the
  normalised publisher string (`psar.drp.publisher_stratum`, "Publisher (normalised string) only", the primary
  publisher baseline) and the raw string (secondary); on 2026-02 the raw string, as published.
- **SA pool without the CDC (pool schema 4).** From 20 Dec 2026 the 2026-12 SA pool is defined without CDC records
  (`psar.catalog.SA_EXCLUDE_CDC`, 05b); the CDC-specific parts of 07 and 09 are skipped for the SA pool with a
  printed note and kept for the broad pool. "Best family" rows are chosen by CV AUC-PR.
- **Runtime.** 2026-02: about 15-20 minutes on an idle laptop (about 70 minutes under heavy load). 2026-12: about 1 h
  with the stored parameters (estimate); the run with the search on the schema-3 pool took 11.1 h on a heavily
  loaded machine (search 587.2 min wall, 19.2 h summed over studies). Trial threads sped up XGBoost but slowed
  HistGradBoost and the MLP (Python GIL); a future search should run those as separate processes.
- **Note.** The "L1" variants here are true L1. That matches the original SA run. In 06_01 the "L1" variants are
  explicitly L2 (liblinear), which matches the original broad run.

### 07_evaluation (analysis)

- **Purpose.** Error analysis on the SA pool:
  - text baselines, including the flagged-term ratio (AUC-PR 0.563 on 2026-02, 0.544 on 2026-12)
  - a TP/FN/FP/TN outcome profile (risk vocabulary, the HIFLD template, CDC surveillance vocabulary)
  - per-publisher error rates
  - errors shared by all three text models, and the vocabulary behind them
- **Inputs.** The SA pool of the snapshot (the same split as 06_02). On 2026-02 the paper's values are asserted; on
  2026-12 they are shown next to the 2026-02 results. On 2026-12 the publisher prior and the per-publisher table use
  the agency key and CDC is `psar.drp.is_cdc` (the same definitions as 05b and 09); the raw publisher string is an
  extra "Publisher prior (raw string)" row. 2026-02 keeps the raw string.
- **Outputs: tables** (`results/data_rescue_project/`):
  - `sa_error_baselines`, `sa_error_keyword_cv`
  - `sa_error_outcome_profile`, `sa_error_records`, `sa_error_by_publisher`, `sa_error_consistent`
  - `sa_error_top_terms`, `sa_error_class_terms`
- **Outputs: figures.** `drp_sa_error_profile`, `drp_sa_error_by_publisher`.
- **Flags.** `THRESHOLD = 0.5`, `MIN_PUB_TEST = 10`, `TOP_N = 25`.
- **Runtime.** Under 30 seconds.

### 08_pulearning (analysis; FULL on 2026-12, SMOKE on 2026-02 unless the pool file is present)

- **Purpose.** Bagged PU learning: a linear SVM per bag on TF-IDF features, positives against an equal-sized draw
  from the unlabeled pool, out-of-bag averaging, a 20% held-out set of positives, and review tiers (High > 0.60,
  Medium 0.35-0.60, Low < 0.35). Paper sections 3.3.3 and 4.3, Figure 5.
- **Inputs, 2026-12 (default).** `snapshots/2026-12/positives_relocated.parquet` (1,096 positives, EO 14168 notice
  stripped on reading; series-grouped split 887 train / 209 holdout) and the committed `snapshots/2026-12/05_unlabeled_text.parquet` (168,071 records). The 93 records flagged
  as in a positive's series or collection are removed from the unlabeled pool (167,978) and scored separately. FULL
  mode, convergence diagnostic in the TF-IDF space (155 bags), TF-IDF centroid similarity.
- **Inputs, 2026-02.**
  - `00_data/04_drp_in_dgf_nomic.parquet` (the positives).
  - The pool: the first of `00_data/05_nondrp.parquet` or `00_data/05_nondrp_text.parquet` that exists. Neither is
    committed.
  - If neither exists, the notebook runs in **SMOKE mode** on the committed `00_data/05_c0_nonfed_nb.parquet`
    (14,016 records) with 5 bags.
- **Outputs** (`results/data_rescue_project/`, with the suffix `_SMOKE` in SMOKE mode):
  - Tables: `pu_convergence`, `pu_holdout_scores`, `pu_tier_counts`, `pu_high_tier_agencies`,
    `pu_top_candidates`, `pu_summary`, and on 2026-12 `pu_related_scores` (the 93 related records) and
    `pu_holdout_split_comparison` (series-grouped holdout, the headline, vs the random 80/20 split). On 2026-12
    `pu_summary` also has the holdout split into CDC and non-CDC positives (`holdout_cdc_*`, `holdout_noncdc_*`) and
    the org-type mix of the top 100 and the High tier (`top100_*`, `high_tier_*`). Every CSV has a
    `mode` column. On 2026-12 the held-out positives are 20% of the positives' dataset series (`GroupShuffleSplit` on
    `psar.drp.series_key`); on 2026-02 a random 80/20 split, as published.
  - Figures: `drp_pu_convergence`, `drp_pu_holdout_hist` (Figure 5), `drp_pu_tiers`.
  - SMOKE files are gitignored and are not paper results.
- **Flags.**

  | Flag | Default | Meaning |
  |---|---|---|
  | `N_PU_BAGS_FULL` / `N_PU_BAGS_SMOKE` | 115 / 5 | bags per run on 2026-02; on 2026-12 the diagnostic's first stable checkpoint (155) |
  | `RUN_CONVERGENCE` | True | bag-count diagnostic: 200 bags in FULL mode, 20 in SMOKE mode |
  | `RUN_EMBEDDING_PU` | False | secondary embedding PU run (not in the paper); needs `05_nondrp.parquet` |
  | `POOL_SCOPE` | `"broad"` | `"same_agency"` restricts the pool to DRP publishers. The paper claims this run, but the original code never had it |
  | `RANK_BY` | `"pu"` | `"composite"` ranks by the mean percentile of the PU score and the centroid similarity. The paper's formula is not specified |
  | `N_JOBS` | -1 | joblib workers |
  | `USE_CUML` | automatic | uses the GPU path only if RAPIDS cuML is installed |

- **Runtime.** 2026-12 FULL: 28 minutes measured on a loaded 10-core machine; the latest run took 52 minutes under
  heavier load (diagnostic 9.8 min, 155 bags 38.8 min, random-split comparison 2.2 min; `pu_summary.csv`
  `runtime_s_*`).
  2026-02: about 3 minutes in SMOKE mode; a FULL run needs the missing pool file.
- **Bug fix.** The original attached the scores of a shuffled pool to the unshuffled records by position. The tier
  counts and score distribution were unaffected, but every per-record result (top candidates, agency breakdown,
  nearest-positive check) was wrong. Records now carry `identifier` and `pool_row`.
- **Reproducibility.** A CPU re-run will not reproduce the paper's holdout mean and median exactly. The original
  used an unseeded cuML GPU SVC.

### 09_robustness (analysis)

- **Purpose.** Revision robustness checks for both pools:
  - identity baselines, grouped versus random CV, and bootstrap CIs
  - publisher-grouped CV and leave-one-publisher-out
  - CDC removed, and publisher and place names masked
  - an approximate temporal split by rescue date, with the CDC share of each side and a variant without CDC
  - sub-agency checks (§10b): CV grouped by raw publisher string (all records, CDC only, and a subset with
    equal rescued and non-rescued records per string), and a test without training text twins (TF-IDF cosine ≥ 0.9)
  - a sensitivity analysis on a **corrected broad pool** (1% non-federal negatives drawn from
    `05_c0_nonfed_nb.parquet`)
- **Inputs.** The broad and SA pools of the snapshot, `00_data/datarescuetracker.csv` and, on 2026-02 only,
  `00_data/05_c0_nonfed_nb.parquet` (the corrected-pool section runs only there; on 2026-12 the broad pool already
  has the positives' federal mix, and only the canonical refit is written to `corrected_pool_refit/summary`).
- **Snapshot-specific steps (2026-12).** The agency key (`psar.drp.agency_key`; CDC, FEMA, AmeriCorps and NASA
  fragments merged) is used by every publisher analysis, with the raw string as an extra identity row
  (DECISIONS D55, D56); the February title / publisher for the temporal split are read from
  `positives_relocated.parquet`; the bootstrap uses a fresh `default_rng(42)` (the GW RNG replay only on 2026-02); unmatched tracker
  titles fall back to the February title for the temporal split.
- **Outputs: tables** (`results/data_rescue_project/`):

  | Name | Paper item |
  |---|---|
  | `identity_baselines` | Table 4b (DRP rows) |
  | `grouped_split` | Table A2 (DRP rows) |
  | `bootstrap_ci` | Table A4 (DRP rows) |
  | `publisher_grouped_cv` | Table A5 (DRP rows) |
  | `leave_one_publisher_out`, `cdc_removed`, `temporal_split` | Table A9 |
  | `masked_text` | Table A7 (DRP rows) |
  | `corrected_pool_composition`, `corrected_pool_refit`, `corrected_pool_summary` | new sensitivity analysis |
  | `series_unseen_test` | new: test records with seen / unseen dataset series (C9) |
  | `publisher_string_grouped_cv`, `twin_free_test` | new: sub-agency checks (§10b) |
  | `robustness_snapshot_comparison` | new, 2026-12 only: headline cells against the 2026-02 folder |

- **Outputs: figures.** `drp_bootstrap_ci`.
- **Runtime.** About 4-6 minutes on 2026-02, about 5 minutes on 2026-12.
- **Findings (2026-02).**
  - It reproduces every DRP row of the `general/revision/results` CSVs exactly. To do so, the bootstrap replays the
    revision's shared random-number stream.
  - The corrected pool moves the refit cells by at most 0.0056.

---

## Regenerated results versus the submitted paper

The notebooks' markdown cells give the detail, [`RESULTS.md`](RESULTS.md) gives the status of every paper item and
[`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) lists every paper statement that changed. The comparison below is for the paper
data (DRP snapshot 2026-02, `PSAR_DRP_SNAPSHOT=2026-02`). The committed DRP notebooks now show their outputs on the
December 2026 snapshot; how those differ from the paper is in [`RESULTS.md` §7](RESULTS.md#7-results-on-the-2026-12-snapshot)
and `results/data_rescue_project/snapshot_comparison.csv`. In summary:

- **GW sample.** The paper's GW tables used the complete-case sample, which lost all EPA grants to a date-parsing
  bug. The canonical results (04-06) use the corrected 10,700-grant sample, so the GW numbers in the revision
  differ. 07 reproduces the original numbers.
- **Figure 4, DRP SHAP.**
  - Broad panel, embeddings: the 95.8% "text" share came from a bug (stale SHAP values were reused). The corrected
    share is 49.4% embeddings, and flagged terms take about 20%.
  - SA panel: with the same metadata set for both models, embeddings take 69.2%. The published 94.6% (reduced
    metadata) is reproduced as a separate column.
  - TF-IDF panels: broad matches to within 0.3 percentage points. SA is within the spread of the SHAP
    background draws (text 48.5 against 48.1 published; text properties 22.7 against 23.9).
- **Tables 4 (GW terms) and 6 (DRP terms).**
  - No code produced them. They are regenerated with TF-IDF (10k features, 1-2 grams, sublinear tf, English stop words) and
    `LogisticRegression(class_weight="balanced")` with the default C.
  - The coefficients are smaller than published: duke 3.55 against 5.03; the top DRP term 2.11 against 9.56.
  - Most published GW terms recur: 17 of the 20 adverse terms.
  - The published DRP list does not match the SA pool. There, "veterans" and "housing" have negative coefficients.
- **Model-family comparison on a CPU.** Stored Optuna parameters are refit on a CPU instead of the original GPU. Most DRP cells match
  to within 0.005, and 35 of 36 GW original-sample cells to within 0.01.
  - The largest gaps: DRP broad LightGBM text+meta TF-IDF +0.0051; DRP SA HGB text embeddings +0.0068; GW
    original-sample HistGB TF-IDF text 0.019.
  - With xgboost 3.2.0 the GW XGBoost cells equal the revision CSVs.
- **Appendix H "L1".** The DRP broad TF-IDF "C=50 L1" and the GW embeddings "L1" are L2 models.
- **Appendix F.** No PyTorch MLP exists; all notebooks use scikit-learn's `MLPClassifier`. The paper's Table 21
  MLP TF-IDF text-only architecture should be (512, 128), not (512, 256).
- **Section 4.1 claims on the corrected sample.**
  - "NIH false negatives 1 → 24" becomes 66 → 119.
  - The boilerplate-in-false-positives claim is weak: EPA "agreement" appears in 22% of EPA false positives against
    80% of true positives.
- **Embeddings.** `max_seq_length` is 1,024 tokens in both studies, not the 8,192 the paper cites.
- **PU (section 4.3).** The counts (8,594 High of 268,100; 6,419 at ≥ 0.70; 4,410 at ≥ 0.80) and the 93.5% holdout
  coverage come from the original run, which cannot be repeated offline. The original stored output gives a holdout
  mean and median of 0.931 / 0.991, not the paper's 0.937 / 0.993. The per-record rankings of the original were
  misaligned (see 08).
