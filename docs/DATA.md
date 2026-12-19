# Data

This document covers where every data file comes from, which notebook writes it, which notebook reads it, and
whether it is still part of the pipeline. Notebook details are in [`PIPELINE.md`](PIPELINE.md); the decisions about
frozen data are in [`DECISIONS.md`](DECISIONS.md) (D4-D6, D23).

**Status labels**

| Label | Meaning |
|---|---|
| **canonical** | Committed. Read by an analysis notebook, or the frozen raw input or endpoint of an upstream step. Do not change it. |
| **provenance** | Committed. Written by an upstream notebook and read only by another upstream notebook. Kept so the chain can be followed and re-run. |
| **legacy** | Committed, but no current code reads it. Usually a leftover of an earlier design or a hand-made copy. Kept for the record; nothing depends on it. |
| **not committed** | Needed only to re-run an upstream step, or the full PU run. See [Missing inputs](#missing-inputs-and-how-to-obtain-them). |

Sizes are on-disk sizes. No data file was deleted or modified during the reproducibility clean-up.

## Lineage overview

```
Grant Witness
  grant-witness.us (manual download) -> *_terminations.csv -> 01_data_prep -> 01_*.csv
      -> 02_embeddings (GPU) -> 02_*_nomic.parquet -> psar.gw.load_gw -> 03_eda ... 07_original_sample_check

Data Rescue Project
  GitHub portal + DataCite -> 01_data_prep_drp -> datarescuetracker.csv, resources.csv, drp_withdoi.csv
  data.gov dump + Harvard LIL mirror (manual, not committed) + drp_withdoi.csv -> 02_eda_dgm_dgf
      -> 02_dgf.parquet (not committed), 02_01_all_matches.* -> [LLM + manual check] -> 02_01_all_matches_checked.xlsx
      -> 02_03_drp_in_dgf_formodeling.parquet (1,313 positives)
  02_dgf.parquet -> 03_deduplication -> 03_dgf_dedup.parquet (not committed)
  -> 04_embeddings (GPU) -> 04_dgf_dedup_nomic.parquet (not committed), 04_drp_in_dgf_nomic.parquet
  -> 05_negativeclass -> 05_broad_nb.parquet, 05_sa.parquet, 05_c0_nonfed_nb.parquet, 05_nondrp*.parquet (not committed)
  -> psar.drp.load_drp -> 06_01, 06_02, 07, 09;  08 (PU) needs 05_nondrp*.parquet
```

The analysis notebooks need only these committed files:

- GW: `grant_witness/00_data/02_{nih,nsf,epa,samhsa}_nomic.parquet` (and the raw `*_terminations.csv` for Table 1).
- DRP: `05_broad_nb.parquet`, `05_sa.parquet`, `05_c0_nonfed_nb.parquet`, `04_drp_in_dgf_nomic.parquet` and
  `datarescuetracker.csv`.
- Both: the stored hyperparameters in `config/*.json`.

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
| `03_full.csv` | 34 MB | 11,434 × 39 | no code (a manual export) | nothing | **legacy** (orphan) |

Notes:
- **Raw files.** The raw exports were downloaded by hand from <https://grant-witness.us>. No download date, URL or
  checksum was recorded, so the committed copies are the frozen snapshot. They are read as latin1, which leaves
  mojibake in the text. This is kept on purpose so that the committed features stay valid.
- **Row alignment.** The `02_*_nomic.parquet` files hold the 01 table plus `abstract_embeddings_nomic` and
  `title_embeddings_nomic` (lists of 768 floats). They line up with the 01 CSVs by row order only: `grant_id` has 26
  duplicates.
- **Totals.** The four non-CDC agencies total 11,434 rows. `psar.gw.load_gw` de-duplicates on abstract to 10,700
  grants.
- **`03_full.csv`.** This was a stale, hand-made export: not de-duplicated, EPA dates unparsed, and no embeddings.
  The original `05_evaluation` read it. Every notebook now builds the sample in memory.

## `data_rescue_project/00_data/` (240 MB)

| File | Size | Rows × cols | Written by | Read by | Status |
|---|---|---|---|---|---|
| `datarescuetracker.csv` | 1.1 MB | 2,958 × 14 | DRP 01 (portal scrape) | DRP 01, DRP 09 (rescue dates for the temporal split) | **canonical** (frozen scrape) |
| `resources.csv` | 1.2 MB | 3,023 × 11 | DRP 01 (portal scrape) | DRP 01 | canonical (frozen scrape) |
| `df_scraped.csv` | 2.1 MB | 3,023 × 25 | DRP 01 | nothing | provenance (intermediate; unused downstream) |
| `drp_withdoi.csv` | 13 MB | 2,539 × 107 | DRP 01 (DOI recovery + DataCite) | DRP 02 | provenance (keyword columns use an older schema and are unused) |
| `02_01_all_matches.parquet` | 1.8 MB | 1,545 × 30 | DRP 02 | DRP 02 section 6 | provenance |
| `02_01_all_matches.xlsx` | 896 KB | sheets `original`, `TO CHECK` | DRP 02, then edited by hand | nothing | legacy (the exported table, as edited) |
| `02_01_all_matches_checked.xlsx` | 804 KB | sheet `original` (column `checked`) | LLM + manual check (outside code) | DRP 02 | **canonical** (frozen manual/LLM input) |
| `02_02_drp_leakage_analysis.parquet` | 1.8 MB | 1,545 × 32 | DRP 02 | nothing | provenance (descriptive) |
| `02_03_drp_in_dgf_formodeling.parquet` | 748 KB | 1,313 × 29 | DRP 02 | DRP 04 | **canonical** (the 1,313 positives) |
| `04_drp_in_dgf_nomic.parquet` | 4.5 MB | 1,313 × 31 | DRP 04 | DRP 05, DRP 08 | **canonical** |
| `05_broad_nb.parquet` | 10 MB | 2,626 × 70 | DRP 05 (before the cell-24 fix) | `psar.drp.load_drp("broad")` → DRP 06_01, 09 | **canonical** (frozen) |
| `05_sa.parquet` | 10 MB | 2,514 × 70 | DRP 05 | `psar.drp.load_drp("sa")` → DRP 06_02, 07, 09 | **canonical** (frozen) |
| `05_c0_nonfed_nb.parquet` | 45 MB | 14,016 × 53 (+ stored index) | DRP 05 | DRP 08 (SMOKE pool), DRP 09 (corrected broad pool) | **canonical** |
| `03_06_diff_dgf_dgm.xlsx` | 108 KB | 274 × 30 | no current code | nothing | legacy |
| `03_07_drp_in_dgf_formodeling.parquet` | 780 KB | 1,313 × 30 | no current code | nothing | legacy (02_03 plus `title_topic`; same records) |
| `03_07_drp_leakage_analysis.parquet` | 1.8 MB | 1,545 × 32 | no current code | nothing | legacy (an earlier version of 02_02) |
| `cleanest/04_df_class0broad_nobanned.parquet` | 10 MB | 2,630 × 69 | no current code | nothing | legacy (an older broad pool, 1,315 / 1,315) |
| `resources2.csv` | 820 KB | 1,764 × 87 | no current code | nothing | legacy (earlier DataCite enrichment) |
| `df_drpdatagov.csv` | 2.7 MB | 2,286 × 4 | no current code | nothing | legacy (early prototype) |
| `df_all.csv` | 10 MB | 6,909 × 24 | no current code | nothing | legacy (earlier DataCite design) |
| `df_aff.csv` | 54 MB | 15,309 × 53 | no current code | nothing | legacy (same rows as `banned_data_202602.xlsx`, sheet `data_us_gov_affils`) |
| `df_comp.csv` | 36 MB | 15,447 × 49 | no current code | nothing | legacy (same rows as `banned_data_202602.xlsx`, sheet `data_not_us_gov`) |
| `banned_data_202602.xlsx` | 30 MB | 3 sheets | external / manual | nothing | legacy |

Notes:
- **Portal snapshot.** The DRP portal (`datarescueproject/portal`) was scraped from the unpinned head of `main`, and
  the commit was not recorded. The committed `datarescuetracker.csv` and `resources.csv` (latest `last_modified`
  2026-02-09) are the frozen snapshot. With `REFRESH_SCRAPE = False`, the default, DRP 01 reads them and does not
  scrape.
- **Two pools.**
  - `05_broad_nb.parquet` holds 1,313 rescued records and 1,313 negatives drawn from data.gov records with no banned
    keyword. Because of the original cell-24 bug, all of those negatives are federal, and 14 are duplicates. The file
    stays canonical. 09 rebuilds the intended pool (99% federal / 1% non-federal) offline from
    `05_c0_nonfed_nb.parquet`. That changes the refit cells by at most 0.0056.
  - `05_sa.parquet` holds 1,313 rescued records and 1,201 negatives from the same publishers. The bug does not
    affect it.
- **`title_topic`.** The column is empty in both pools because of a pandas ≥ 3 issue in DRP 03, which is now fixed.
  No model uses it.
- **Embeddings.** `04_drp_in_dgf_nomic.parquet` and `05_*` contain `title_embeddings_nomic` and
  `desc_embeddings_nomic`, computed on a Colab GPU in fp16 and stored as float64.
- **Files a re-run writes.** A re-run of DRP 01 also writes `01_datacite_raw.jsonl` (cached DataCite responses) and,
  when re-scraping, `01_portal_commit.txt`. DRP 05 writes its rebuilt pools to `00_data/rebuild/` by default. None
  of these files is committed; `rebuild/` is gitignored.

## `data_rescue_project/00_figures/`

| File | Status |
|---|---|
| `drp_preprocessing_01.png`, `drp_preprocessing_02_01.png` | Hand-made pipeline diagrams (paper Figure 1). Embedded in the DRP 01 and DRP 02 headers respectively. |
| `drp broad shap.png`, `shap broad pool.png`, `drp sa shap.png`, `shap grouped all.png` | Legacy: the original Figure 4 SHAP plots, saved by hand. The broad embeddings panel has the SHAP bug. The current figures are `results/figures/drp_broad_shap_groups.png` and `drp_sa_shap_groups.png`. |

## `general/data/` (14 MB)

| File | Size | Read by | Status |
|---|---|---|---|
| `banned_words_PEN_2604.txt` | 8 KB | `psar.keywords` (`PEN_WORDS_FILE`) → GW 01, DRP 01, DRP 05 | **canonical** (PEN America list, April 2026 version) |
| `banned_words.txt` | 4 KB | `psar.keywords` (`NYT_WORDS_FILE`) → GW 01, DRP 01, DRP 05 | **canonical** (New York Times list, 2025-03-07 article) |
| `banned_words_PEN.txt` | 8 KB | nothing | legacy (older PEN list, used by the old `add_flagged_column` that wrote the flag columns of `drp_withdoi.csv`) |
| `banned_data.xlsx` | 14 MB | nothing | legacy (older copy of `banned_data_202602.xlsx`) |

`general/util/banned_words.py` is now a shim that re-exports `psar.keywords`.

## Other committed inputs

- `config/gw_optuna_best_params.json`, `config/drp_broad_optuna_best_params.json` and
  `config/drp_sa_optuna_best_params.json` hold the best hyperparameters from the original GPU Optuna searches.
  - The GW file copies `general/revision/gw_optuna_best_params.json`, which was parsed from the original 04 output.
  - The DRP files were parsed from the original 06_01 / 06_02 outputs and checked against paper Tables 19 and 21.
  - DRP CatBoost has no stored parameters, because both original searches were interrupted.
- `general/revision/results/*.csv` are the reference outputs of the older revision scripts. GW 07 uses them as a
  fallback. The notebooks reproduce them; the only exceptions are the documented XGBoost-version and grouped-CV
  differences.

## Missing inputs and how to obtain them

None of these files is needed for the offline analysis (`make all`).

| File (in `data_rescue_project/00_data/` unless noted) | Needed by | How to obtain |
|---|---|---|
| `datagov_full.jsonl` | DRP 02 | Manual download of the full data.gov catalogue through its Catalog API: one JSON record per line, with `title`, `description`, `publisher`, `identifier`, `slug`, `organization`, `dcat`. Several GB. The original download date and checksum were not recorded, and the live catalogue has changed since, so a new download will not reproduce the 514,352 records. |
| `metadata.jsonl` | DRP 02 | Harvard Library Innovation Lab data.gov mirror metadata, <https://source.coop/harvard-lil/gov-data> (records with `signed_metadata.data_gov_metadata`). Date and checksum not recorded. |
| `02_dgf.parquet`, `02_dgm.parquet` | DRP 03 | Run DRP 02 on the two dumps. |
| `03_dgf_dedup.parquet` | DRP 04 | Run DRP 03 (about 18 minutes on a CPU). |
| `04_dgf_dedup_nomic.parquet` | DRP 05 | Run DRP 04 with `RUN_EMBEDDINGS = True` on a GPU (hours on a CPU). Several GB. |
| `05_nondrp.parquet` (268,100 rows, with embeddings, several GB) or `05_nondrp_text.parquet` (text columns only) | DRP 08 FULL mode | Run DRP 05, or ask the authors for `05_nondrp_text.parquet`. The TF-IDF PU run in the paper needs only the text file. Place it in `data_rescue_project/00_data/`; the file is gitignored. |
| `05_c0_fed_nb.parquet` | DRP 05 only | Rebuilt by DRP 05 (written to `00_data/rebuild/`). |

**Not reproducible by any route.** These can only be approximated:

- the exact data.gov and mirror snapshots
- the unpinned portal commit and the live DataCite metadata used in the original run
- the original GPU embeddings and Optuna searches
- the LLM match coding. Its result is frozen in `02_01_all_matches_checked.xlsx`, and no log of the run exists.

**Files referenced by the original notebooks that no current notebook needs.**

- `grant_witness/00_data/03_full.parquet`, `eval_predictions.parquet` and `04_eval_predictions.parquet`. The GW
  sample is now built in memory, and the predictions go to `results/grant_witness/test_predictions.csv`.
- `data_rescue_project/00_data/03_03_drp_in_dgf_formodeling.parquet`: it never existed, and the read was removed.
- The `tfidf_pu_*.npy` and `emb_pu_*.npy` caches of the original 08: the outputs are now CSVs.

## Frozen keyword features

The keyword-risk columns compare each text against the PEN America and NYT lists: `total_*`, `unique_*`,
`has_flagged_*`, `avg_repetition` and, in the DRP pools, `flagged_ratio`. The analysis notebooks **use these columns
as committed** and do not recompute them. Those committed values reproduce the published numbers.

The committed columns were **not** produced by the current code (`psar.keywords.add_flagged_column_vectorized`,
formerly `general/util/banned_words.py`):

- The stored `total_*` counts come from an older, **case-sensitive** counter. The `unique_*` counts are
  case-insensitive.
- EPA abstracts are entirely upper case, so in the committed GW data EPA has `has_flagged_terms_total` = 0.007 but
  `has_flagged_word_total` = 0.948. Re-running the current function gives 0.948 for both.
- The same inconsistency affects 102 rows of `05_broad_nb.parquet` and 179 rows of `05_sa.parquet`.

**Consequence.** Re-running GW 01 or DRP 05 changes `total_*`, `has_flagged_terms_total`, `avg_repetition` and
`flagged_ratio`. All other columns are reproduced exactly. For example, the mean `total_flagged_terms_total` for EPA
goes from 0.010 to 17.71. These columns feed the GW keyword-risk group, the keyword baselines (GW 0.341; DRP broad
0.677, SA 0.563) and the DRP "flagged terms" group.

The `psar.keywords` module docstring also lists five known matching bugs in the word-list regex. They are documented
but deliberately not fixed, so the upstream notebooks stay reproducible:

1. A single word shadows a phrase that starts with it.
2. Phrases have no word boundaries.
3. List entries containing `+` and `/` are matched literally.
4. Terms on both lists are counted twice.
5. "Black" is matched in its colour sense.

## Local-only material (not in git)

The manuscript and revision-drafting files stay local and are gitignored. That covers the Word manuscript, the
generated Word tables, `general/tables/`, `results/tables/` and the revision drafting notes. The repository does not
depend on them.
