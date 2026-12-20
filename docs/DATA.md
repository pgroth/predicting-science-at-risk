# Data

This document covers where every data file comes from, which notebook writes it, which notebook reads it, and its
status. Notebook details are in [`PIPELINE.md`](PIPELINE.md); how the DRP data were made is in
[`DATA_CREATION.md`](DATA_CREATION.md); the decisions about frozen data are in [`DECISIONS.md`](DECISIONS.md)
(7.3-7.5, 3.7). The last section lists the files that belong to the February 2026 analysis.

**Status labels**

| Label | Meaning |
|---|---|
| **canonical** | Read by an analysis notebook, or the frozen raw input or endpoint of an upstream step. Do not change it. |
| **provenance** | Written by an upstream notebook and read only by another upstream notebook. Kept so the chain can be followed and re-run. |
| **February 2026** | Read only when the February 2026 analysis is re-run (`PSAR_DRP_SNAPSHOT=2026-02`). |
| **legacy** | No current code reads it. Kept for the record; nothing depends on it. |
| **not committed** | Needed only to re-run an upstream step. See [Missing inputs](#missing-inputs-and-how-to-obtain-them). |

Sizes are on-disk sizes.

## Lineage overview

```
Grant Witness
  grant-witness.us (manual download) -> *_terminations.csv -> 01_data_prep -> 01_*.csv
      -> 02_embeddings (GPU) -> 02_*_nomic.parquet -> psar.gw.load_gw -> 03_eda ... 07_original_sample_check

Data Rescue Project
  GitHub portal + DataCite -> 01_data_prep_drp -> datarescuetracker.csv, resources.csv, drp_withdoi.csv
  drp_withdoi.csv + data.gov dump + Harvard LIL mirror -> 02_eda_dgm_dgf -> [LLM + manual check]
      -> 02_03_drp_in_dgf_formodeling.parquet (frozen positive list, 1,313)
  catalog.data.gov API -> scripts/fetch_datagov_catalog.py (make crawl) -> 00_data/datagov_catalog.duckdb
  datagov_catalog.duckdb + frozen positive list -> 05a_catalog_snapshot
      -> snapshots/2026-12/positives_relocated.parquet, positives_relocation.csv, 05a_summary.json
  -> 05b_snapshot_pools -> snapshots/2026-12/05_broad.parquet, 05_sa.parquet, 05_unlabeled_text.parquet,
                            funnel.csv, MANIFEST.json
  -> psar.drp.load_drp -> 06_01, 06_02, 07, 09;  08 (PU) reads 05_unlabeled_text + positives_relocated
```

The analysis notebooks need only these files:

- GW: `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet` (and the raw `*_terminations.csv` for Table 1).
- DRP: `data_rescue_project/00_data/snapshots/2026-12/05_broad.parquet`, `05_sa.parquet`, `05_unlabeled_text.parquet`,
  `positives_relocated.parquet`, and `data_rescue_project/00_data/datarescuetracker.csv`. With them the DRP analyses,
  including the full PU run, need no network.
- Both: the stored hyperparameters in `config/*.json`.

## `data_rescue_project/00_data/snapshots/2026-12/` (86 MB)

Written by DRP 05a / 05b; the pools are read by `psar.drp.load_drp`. Details in
[DATA_CREATION.md section 5](DATA_CREATION.md#5-files-of-the-snapshot). The folder must be committed or shipped with
the repository for the DRP analysis to run (KNOWN_ISSUES L16).

| File | Size | Rows × cols | Written by | Read by | Status |
|---|---|---|---|---|---|
| `05_broad.parquet` | 18 MB | 2,192 × 77 | DRP 05b | `load_drp("broad")` → 06_01, 09 | **canonical** |
| `05_sa.parquet` | 7.7 MB | 856 × 77 | DRP 05b | `load_drp("sa")` → 06_02, 07, 09 | **canonical** |
| `05_unlabeled_text.parquet` | 60 MB | 168,071 × 11 | DRP 05b | DRP 08 | **canonical** (PU pool: text columns, `is_child`, `same_series_as_positive`, `same_collection_as_positive`) |
| `positives_relocated.parquet` | 0.7 MB | 1,096 rows | DRP 05a | DRP 05b, 08, 09 | **canonical** (modelling positives with December metadata; text **not** stripped of the EO 14168 notice; bookkeeping columns) |
| `positives_relocation.csv` | 0.6 MB | 1,313 rows | DRP 05a | DRP 05b | provenance (per frozen positive: key used, old and new keys, `not_found_reason`, kept or drop reason) |
| `05a_summary.json` | 6 KB | – | DRP 05a | DRP 05b | provenance |
| `funnel.csv` | 1 KB | 15 steps | DRP 05b | docs | provenance |
| `MANIFEST.json` | 12 KB | – | DRP 05b | docs, tests | provenance (`pool_schema_version` 4; crawl runs, checksums, funnel, relocation, text cleaning, sampling, pool sizes, feature audit, embedding settings, Python / platform, package versions, git commit and code state) |

Notes:
- **Schema.** The pools contain the model columns of `psar.drp` plus catalogue fields (`access_level`,
  `dcat_access_level_raw`, `is_part_of`, `type`, ...). `dcat_access_level` is constant "public" (C1).
- **No label-only columns.** The bookkeeping columns (`old_identifier`, `old_slug`, `old_title`, `old_publisher`,
  `match_key`, ...; `psar.catalog.POOL_BOOKKEEPING_COLS`) would be filled for positives only; they are in
  `positives_relocated.parquet` (join on `slug`), not in the pools.
- **Text cleaning.** The EO 14168 notice is stripped from the pool and PU text, but not from
  `positives_relocated.parquet`: strip it (`psar.catalog.strip_agency_boilerplate`) in any new code that reads that
  file, as 08 does.
- **Embeddings.** `title_embeddings_nomic` and `desc_embeddings_nomic`: nomic-embed-text-v1.5 at a pinned revision,
  MPS fp32, normalised (`MANIFEST.json` `embeddings`). Rows shared by the two pools have identical vectors.
- **Keyword features** are computed with the current case-insensitive `psar.keywords`.

## `data_rescue_project/00_data/datagov_catalog.duckdb` (crawl database, not committed)

Written by `scripts/fetch_datagov_catalog.py` (`make crawl`); read (read-only) by DRP 05a and 05b through
`psar.catalog`. 859 MB; gitignored (with its `.wal` file). Its sha256 is in `MANIFEST.json`
(`40bb82fb…4da2`).

| Object | Kind | Content |
|---|---|---|
| `crawl_runs` | table | one row per crawl pass: run id, pass number, start/end UTC, parameters, `/api/v1/stats` before and after, pages, records, complete flag, client |
| `crawl_pages` | table | one row per page: run id, page number, cursor in/out, number of results, fetch time, HTTP status |
| `raw_records` | table | one row per record per pass: run id, page, rank, slug, fetch time, the record's JSON document verbatim |
| `latest_records` | view | one row per slug, from the latest complete pass |
| `datasets` | view | one row per slug, flattened (the column names used by the catalogue code, plus `access_level`, `is_part_of`, `type`, `has_download`, `n_distributions`) |
| `crawl_summary` | view | per-slug pass coverage (drift report) |

The database holds 2 complete passes of 524,887 records each (zero drift). A re-crawl gives a different catalogue;
see [`DATA_CREATION.md`](DATA_CREATION.md#6-how-to-re-crawl-and-rebuild).

## `data_rescue_project/00_data/`: the positive list and the DRP tracker

| File | Size | Rows × cols | Written by | Read by | Status |
|---|---|---|---|---|---|
| `datarescuetracker.csv` | 1.1 MB | 2,958 × 14 | DRP 01 (portal scrape) | DRP 01, DRP 09 (rescue dates for the temporal split) | **canonical** (frozen scrape) |
| `resources.csv` | 1.2 MB | 3,023 × 11 | DRP 01 (portal scrape) | DRP 01 | canonical (frozen scrape) |
| `df_scraped.csv` | 2.1 MB | 3,023 × 25 | DRP 01 | nothing | provenance |
| `drp_withdoi.csv` | 13 MB | 2,539 × 107 | DRP 01 (DOI recovery + DataCite) | DRP 02 | provenance (its keyword columns use an older schema and are unused) |
| `02_01_all_matches.parquet` | 1.8 MB | 1,545 × 30 | DRP 02 | DRP 02 section 6 | provenance |
| `02_01_all_matches.xlsx` | 896 KB | sheets `original`, `TO CHECK` | DRP 02, then edited by hand | nothing | legacy (the exported table, as edited) |
| `02_01_all_matches_checked.xlsx` | 804 KB | sheet `original` (column `checked`) | LLM + manual check (outside code) | DRP 02 | **canonical** (frozen manual/LLM input) |
| `02_02_drp_leakage_analysis.parquet` | 1.8 MB | 1,545 × 32 | DRP 02 | nothing | provenance (descriptive) |
| `02_03_drp_in_dgf_formodeling.parquet` | 748 KB | 1,313 × 29 | DRP 02 | DRP 05a (and the February chain) | **canonical** (the frozen positive list) |
| `04_drp_in_dgf_nomic.parquet` | 4.5 MB | 1,313 × 31 | DRP 04 | DRP 05b (embedding check); February: DRP 05, 08 | **canonical** (GPU fp16 embeddings of the positive list) |

Notes:
- **Portal snapshot.** The committed `datarescuetracker.csv` and `resources.csv` (latest `last_modified`
  2026-02-09) are the frozen scrape of the DRP portal (`datarescueproject/portal`). With `REFRESH_SCRAPE = False`, the
  default, DRP 01 reads them and does not scrape; a re-scrape records the portal commit in `01_portal_commit.txt`.
- **Files a re-run writes.** DRP 01 also writes `01_datacite_raw.jsonl` (cached DataCite responses). None of these is
  committed.

## `grant_witness/00_data/` (291 MB)

| File | Size | Rows × cols | Written by | Read by | Status |
|---|---|---|---|---|---|
| `cdc_terminations.csv` | 1.2 MB | 542 × 30 | manual download | GW 01, GW 03 (Table 1) | canonical (raw) |
| `epa_terminations.csv` | 3.1 MB | 671 × 30 | manual download | GW 01, GW 03 | canonical (raw) |
| `nih_terminations.csv` | 45 MB | 5,836 × 56 | manual download | GW 01, GW 03 | canonical (raw) |
| `nsf_terminations.csv` | 7.3 MB | 1,996 × 40 | manual download | GW 01, GW 03 | canonical (raw) |
| `samhsa_terminations.csv` | 11 MB | 2,931 × 32 | manual download | GW 01, GW 03 | canonical (raw) |
| `01_cdc.csv` | 1.2 MB | 542 × 32 | GW 01 | GW 02 | provenance (no keyword columns; CDC has no abstracts) |
| `01_epa.csv` | 3.2 MB | 671 × 51 | GW 01 | GW 02 | provenance |
| `01_nih.csv` | 45 MB | 5,836 × 77 | GW 01 | GW 02 | provenance |
| `01_nsf.csv` | 7.6 MB | 1,996 × 61 | GW 01 | GW 02 | provenance |
| `01_samhsa.csv` | 12 MB | 2,931 × 53 | GW 01 | GW 02 | provenance |
| `02_epa_nomic.parquet` | 7.3 MB | 671 × 53 | GW 02 | `psar.gw.load_gw` → GW 03-07 | **canonical** |
| `02_nih_nomic.parquet` | 72 MB | 5,836 × 79 | GW 02 | `psar.gw.load_gw` → GW 03-07 | **canonical** |
| `02_nsf_nomic.parquet` | 20 MB | 1,996 × 63 | GW 02 | `psar.gw.load_gw` → GW 03-07 | **canonical** |
| `02_samhsa_nomic.parquet` | 18 MB | 2,931 × 55 | GW 02 | `psar.gw.load_gw` → GW 03-07 | **canonical** |
| `02_cdc_nomic.parquet` | 2.7 MB | 542 × 33 | GW 02 | nothing (title embeddings only) | provenance |
| `03_full.csv` | 34 MB | 11,434 × 39 | no code (a manual export) | nothing | legacy (not de-duplicated, EPA dates unparsed, no embeddings) |

Notes:
- **Raw files.** Downloaded by hand from <https://grant-witness.us>; no download date, URL or checksum was recorded,
  so the committed copies are the frozen snapshot. They are read as latin1, which leaves mojibake in the text; this
  is kept so that the committed features and embeddings stay valid.
- **Row alignment.** The `02_*_nomic.parquet` files hold the 01 table plus `abstract_embeddings_nomic` and
  `title_embeddings_nomic` (768 floats). They line up with the 01 CSVs by row order only: `grant_id` has 26
  duplicates.
- **Totals.** The four non-CDC agencies total 11,434 rows; `psar.gw.load_gw` de-duplicates on abstract to 10,700.

## `general/data/` (14 MB)

| File | Size | Read by | Status |
|---|---|---|---|
| `banned_words_PEN_2604.txt` | 8 KB | `psar.keywords` (`PEN_WORDS_FILE`) → GW 01, DRP 01, DRP 05b | **canonical** (PEN America list, April 2026 version) |
| `banned_words.txt` | 4 KB | `psar.keywords` (`NYT_WORDS_FILE`) → GW 01, DRP 01, DRP 05b | **canonical** (New York Times list, 2025-03-07 article) |
| `banned_words_PEN.txt` | 8 KB | nothing | legacy (older PEN list) |
| `banned_data.xlsx` | 14 MB | nothing | legacy (older copy of `banned_data_202602.xlsx`) |

`general/util/banned_words.py` is a shim that re-exports `psar.keywords`.

## `config/`

| File | Content |
|---|---|
| `drp_broad_optuna_best_params_2026-12.json` | best parameters of the broad-pool search (06_01; 30 trials per family × condition; summary `drp/broad_optuna_summary.csv`) |
| `drp_sa_optuna_best_params_2026-12.json` | best parameters of the SA-pool search (06_02; 15 trials; summary `drp/sa_optuna_summary.csv`) |
| `gw_optuna_best_params.json` | best parameters of the GW GPU search (parsed from the original 04 output) |
| `drp_broad_optuna_best_params.json`, `drp_sa_optuna_best_params.json` | February 2026 analysis (see the last section) |

Deleting a `*_2026-12.json` file makes 06_01 / 06_02 search again (DECISIONS 4.1). `general/revision/results/*.csv`
are the reference outputs of the older revision scripts; GW 07 uses them as a fallback.

## Missing inputs and how to obtain them

None of these files is needed for the offline analysis (`make all`).

| File (in `data_rescue_project/00_data/` unless noted) | Needed by | How to obtain |
|---|---|---|
| `datagov_catalog.duckdb` | DRP 05a, 05b | `make crawl` (a new crawl is a new snapshot: DATA_CREATION.md section 6) |
| `datagov_full.jsonl` | DRP 02 | The February 2026 dump was not kept and cannot be downloaded again. `scripts/fetch_datagov_catalog.py --export-jsonl <path>` writes a crawl database in the same one-record-per-line format, but that is a different copy of the catalogue. |
| `metadata.jsonl` | DRP 02 | Harvard Library Innovation Lab data.gov mirror metadata, <https://source.coop/harvard-lil/gov-data> (records with `signed_metadata.data_gov_metadata`). Date and checksum not recorded. |
| `02_dgf.parquet`, `02_dgm.parquet` | DRP 03 | Run DRP 02 on the two dumps. |

**Not reproducible by any route** (can only be approximated): the exact February 2026 data.gov dump and the mirror
snapshot; the unpinned portal commit and the live DataCite metadata of the original scrape; the original GPU
embeddings and Optuna searches; the LLM match coding (its result is frozen in `02_01_all_matches_checked.xlsx`).

## Frozen keyword features

The keyword-risk columns compare each text against the PEN America and NYT lists: `total_*`, `unique_*`,
`has_flagged_*`, `avg_repetition` and, in the DRP pools, `flagged_ratio`.

- **DRP pools** compute them with the current `psar.keywords.add_flagged_column_vectorized` (case-insensitive).
- **GW** uses the committed columns as they are (DECISIONS 7.4). They were not produced by the current code: the
  stored `total_*` counts come from an older, **case-sensitive** counter, while the `unique_*` counts are
  case-insensitive. EPA abstracts are entirely upper case, so in the committed GW data EPA has
  `has_flagged_terms_total` = 0.007 but `has_flagged_word_total` = 0.948; re-running the current function gives 0.948
  for both, and the mean `total_flagged_terms_total` for EPA goes from 0.010 to 17.71. These columns feed the GW
  keyword-risk group and the keyword baseline (0.341).

The `psar.keywords` docstring lists five known matching quirks of the word-list regex. They are documented but not
fixed, so that the stored features stay reproducible: a single word shadows a phrase that starts with it; phrases have
no word boundaries; entries containing `+` and `/` are matched literally; terms on both lists are counted twice;
"Black" is matched in its colour sense.

## Local-only material (not in git)

The manuscript and revision-drafting files stay local and are gitignored: the Word manuscript, the generated Word
tables, `general/tables/`, `results/tables/` and the revision drafting notes. The repository does not depend on them.

## Relation to the February 2026 analysis

The February 2026 analysis (the first manuscript) used the same positive list, DRP tracker, keyword lists and GW
inputs. Its DRP pools came from a February 2026 dump of data.gov through the upstream chain 02 → 03 → 04 → 05; these
files are kept unchanged in `data_rescue_project/00_data/` and are read only when it is re-run
(`PSAR_DRP_SNAPSHOT=2026-02`). Its results are in `results/data_rescue_project_2026-02/` and
`results/figures/2026-02/`.

| File | Size | Rows × cols | Written by | Read by | Status |
|---|---|---|---|---|---|
| `05_broad_nb.parquet` | 10 MB | 2,626 × 70 | DRP 05 (before the cell-24 fix) | `load_drp("broad", snapshot="2026-02")` → 06_01, 09 | February 2026 (frozen; 100% federal negatives, 14 duplicated identifiers) |
| `05_sa.parquet` | 10 MB | 2,514 × 70 | DRP 05 | `load_drp("sa", snapshot="2026-02")` → 06_02, 07, 09 | February 2026 (frozen; 1,313 / 1,201) |
| `05_c0_nonfed_nb.parquet` | 45 MB | 14,016 × 53 (+ stored index) | DRP 05 | DRP 08 SMOKE pool, DRP 09 §10 (corrected broad pool); DRP 05a (overlap table) | February 2026 |
| `config/drp_broad_optuna_best_params.json`, `config/drp_sa_optuna_best_params.json` | – | – | parsed from the original 06_01 / 06_02 GPU outputs, checked against manuscript Tables 19 and 21 | 06_01, 06_02 on 2026-02 | February 2026 (no CatBoost: both searches were interrupted) |
| `03_06_diff_dgf_dgm.xlsx` | 108 KB | 274 × 30 | no current code | nothing | legacy |
| `03_07_drp_in_dgf_formodeling.parquet` | 780 KB | 1,313 × 30 | no current code | nothing | legacy (02_03 plus `title_topic`) |
| `03_07_drp_leakage_analysis.parquet` | 1.8 MB | 1,545 × 32 | no current code | nothing | legacy (an earlier version of 02_02) |
| `cleanest/04_df_class0broad_nobanned.parquet` | 10 MB | 2,630 × 69 | no current code | nothing | legacy (an older broad pool) |
| `resources2.csv`, `df_drpdatagov.csv`, `df_all.csv`, `df_aff.csv`, `df_comp.csv`, `banned_data_202602.xlsx` | 0.8-54 MB | – | no current code / external | nothing | legacy (earlier DataCite designs and prototypes) |

Notes on the February files:
- **Keyword columns.** The committed `total_*` columns of `05_broad_nb.parquet` (102 rows) and `05_sa.parquet` (179
  rows) disagree with the case-insensitive `unique_*` counts, as in GW; the February analysis uses them as committed.
- **`title_topic`** is empty in both pools because of a pandas ≥ 3 issue in DRP 03 (since fixed); no model uses it.
- **Embeddings** in `04_drp_in_dgf_nomic.parquet` and `05_*` were computed on a Colab GPU in fp16 without a recorded
  model revision.
- **Not committed:** `02_dgf.parquet` (514,352 records), `03_dgf_dedup.parquet` (269,083), `04_dgf_dedup_nomic.parquet`
  (several GB) and `05_nondrp.parquet` / `05_nondrp_text.parquet` (268,100; needed for the full February PU run).
  Each is rebuilt by running the previous upstream notebook on the February dump, which no longer exists.
- **Files the original notebooks referenced that nothing needs:** `grant_witness/00_data/03_full.parquet`,
  `eval_predictions.parquet`, `04_eval_predictions.parquet`, `03_03_drp_in_dgf_formodeling.parquet` (never existed),
  and the `tfidf_pu_*.npy` / `emb_pu_*.npy` caches of the original 08.
