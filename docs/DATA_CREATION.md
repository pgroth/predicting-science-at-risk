# How the DRP data snapshots were created

The Data Rescue Project (DRP) study needs a copy of the data.gov catalogue: the rescued datasets (positives) are
matched to catalogue records, and the negatives and the PU (unlabeled) pool are drawn from the rest of it. data.gov
changes every day, so every result depends on *which* copy was used. The repository therefore names each copy as a
**data snapshot**:

| Snapshot | What it is | Data folder | Results folder | Figures |
|---|---|---|---|---|
| `2026-02` | the paper data: the February 2026 catalogue dump, processed by the upstream notebooks 02-05 | `data_rescue_project/00_data/` | `results/data_rescue_project_2026-02/` | `results/figures/2026-02/` |
| `2026-12` | a fresh crawl of 19 December 2026, processed by `05a`/`05b` with corrections C1-C11; **the default** | `data_rescue_project/00_data/snapshots/2026-12/` | `results/data_rescue_project/` | `results/figures/drp_*.png` |

The active snapshot is set by the environment variable `PSAR_DRP_SNAPSHOT` (default `2026-12`), or by
`make ... SNAPSHOT=2026-02`. `psar.paths` resolves every DRP input and output folder from it, and
`psar.drp.load_drp(pool, snapshot=None)` loads the matching pool. Grant Witness is not affected (it does not use
data.gov). The paper's numbers are still reproduced exactly with `PSAR_DRP_SNAPSHOT=2026-02` (tested).

Both snapshots use the **same frozen positive list**: the 1,313 DRP-to-data.gov matches checked in February 2026
(`00_data/02_03_drp_in_dgf_formodeling.parquet`, LLM-assisted plus a manual check; no new LLM coding was done). The
DRP tracker used for the temporal split (`00_data/datarescuetracker.csv`) is also shared.

Related documents: data files in [DATA.md](DATA.md), notebooks in [PIPELINE.md](PIPELINE.md), the decisions with
their alternatives in [DECISIONS.md](DECISIONS.md) (D40-D54), results on the new snapshot in
[RESULTS.md](RESULTS.md#7-results-on-the-2026-12-snapshot) and remaining caveats in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md#d-the-drp-data-snapshots).

---

## 1. Snapshot 2026-02 (the paper data): reconstructed provenance

The original repository kept the February 2026 catalogue only as derived files. The raw dump
(`datagov_full.jsonl`, 514,352 records) was not committed, and its download date, source URL and checksum were not
recorded. The provenance below is **reconstructed from evidence**; it is very probably right, but it is not a
record made at the time.

**What it was.** A full cursor crawl of the then-new GSA data.gov catalogue search API, served at
`catalog-beta.data.gov` (`GET /search`, paged with the `after` cursor), taken between about 17:18 UTC on 22 February
2026 and 03:21 UTC on 23 February 2026.

**Evidence.**

1. **Record schema.** The fields that `02_eda_dgm_dgf` reads from `datagov_full.jsonl` (`slug`, `organization`,
   `dcat`, `publisher`, `identifier`, `popularity`, ...) are the fields of the search documents of the new catalogue
   application (GSA/datagov-catalog, `app/` search document builder), not those of the old CKAN API (which has
   `name`, `extras` and `resources`, and no `slug` or `dcat`). The application code was checked at commit `2a08cd3` of 21 February 2026, the
   last commit before the window; its `/search` route returns `per_page` results plus an opaque `after` cursor. A
   bulk export did not exist, so a cursor crawl is the only way such a dump could have been made.
2. **Record count.** The dump has 514,352 records. The catalogue's front page shows its own dataset count. In the
   Internet Archive (Wayback Machine) captures of the site that count is **514,352 only in the captures of 22 Feb 2026
   17:18 UTC and 23 Feb 2026 03:21 UTC**; it is 514,266 on 21 Feb and 514,209 on 23 Feb 18:18 UTC. The count changes
   several times a day, so a dump of exactly 514,352 records was almost certainly taken inside that window.
3. **Downstream consistency.** The 2026-02 near-dedup (`03_deduplication`) reduced 514,352 records to 269,083; after
   removing the 983 de-duplicated records that share a title, identifier or slug with a DRP positive this gives the 268,100-record PU pool of the paper.

**What is not known.** The exact start and end times, the page size and sort order, whether the crawl was repeated,
and how many records moved between pages while it ran (the API has no point-in-time snapshot). The Harvard LIL
mirror metadata (`metadata.jsonl`, used only to find extra matches in DRP 02) has no recorded date either.

**How the 2026-02 pools were built.** Upstream notebooks 02 (match DRP datasets to the dump, frozen LLM/manual check),
03 (near-dedup), 04 (Nomic embeddings on a Colab GPU, fp16), 05 (negatives, features). The committed endpoints
are canonical and are not regenerated: `05_broad_nb.parquet` (2,626 = 1,313 / 1,313), `05_sa.parquet`
(2,514 = 1,313 / 1,201), `05_c0_nonfed_nb.parquet`, `04_drp_in_dgf_nomic.parquet`. The known problems of this
snapshot (no access-level filter, the cell-24 non-federal bug, case-sensitive keyword counts, metadata stubs among
the negatives) are what corrections C1-C11 below address; they are documented in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md#d-the-drp-data-snapshots).

---

## 2. Snapshot 2026-12: the crawl

**Script.** `scripts/fetch_datagov_catalog.py` (`make crawl`). It repeats the February procedure against today's
catalogue (`https://catalog.data.gov/api/v1/search`, the same application, now at `catalog.data.gov`) and records
everything needed to describe the result:

- `GET /api/v1/search?per_page=1000` with no query and no filters, following the `after` cursor until it is absent.
  Default (relevance) order: with no query every score is equal, so the order is popularity descending, then id.
  Sorting by `last_harvested_date` would be unsafe: a record re-harvested during the crawl jumps behind the cursor
  and is silently skipped.
- Because there is no point-in-time snapshot, the script runs **two complete passes** and takes the union keyed on
  `slug` (unique in the catalogue). Slugs seen in only one pass are reported as *drift*.
- `/api/v1/stats` (the catalogue's own record count) is stored before and after every pass.
- Sequential requests with a pause and exponential back-off; no API key. Every page is committed with its cursor,
  so `--resume` continues an interrupted pass.

**Database.** `data_rescue_project/00_data/datagov_catalog.duckdb` (859 MB, gitignored). Tables `crawl_runs` (one row
per pass), `crawl_pages` (one row per page with cursors and HTTP status) and `raw_records` (each record's JSON
document verbatim, per pass); views `latest_records`, `datasets` (one row per slug, flattened, with the column names
of the old `02_dgf.parquet` plus `access_level`, `is_part_of`, `type`, `has_download`, `n_distributions`) and
`crawl_summary` (drift).

**Result** (from `snapshots/2026-12/MANIFEST.json`):

| | Pass 1 | Pass 2 |
|---|---|---|
| run id | `20261219T105951-p1-640976` | `20261219T112130-p2-c0d100` |
| UTC | 10:59:51 - 11:21:30 (21.6 min) | 11:21:30 - 11:34:42 (13.2 min) |
| pages / records | 525 / 524,887 | 525 / 524,887 |
| `/api/v1/stats` before / after | 524,887 / 524,887 | 524,887 / 524,887 |

- 524,887 unique slugs, every one seen in both passes: **drift 0**; 0 duplicate rows within a pass; 0 records with an
  empty title and description.
- DB sha256 `40bb82fb3b00a7203436e00d89abd70f2ce42b007cb04d0a52d82b7008424da2`.
- An independent check (verify stage) recomputed the crawl counts, the funnel and all seven file checksums in the
  manifest from the database and the files.

**Catalogue profile** (`results/data_rescue_project/snapshot_catalogue_profile.csv`): 91.7% federal records;
normalised access level public 292,669, non-public 228,442, restricted public 2,691, empty 1,085; record type
`dataset` 524,303, `data_series` 505, `data_service` 79; 184,032 records (35%) are collection children
(`is_part_of` set).

**February vs December.** The catalogue grew from 514,352 to 524,887 records (+10,535), but many records changed.
Share of February records still listed in December (matched by identifier within the same organisation, slug or
normalised title; `snapshot_feb_overlap.csv`): positives 86.4%, broad negatives 83.9%, SA negatives 78.0%,
non-federal candidates 92.9%. **Slugs are not stable keys**: only 285 of the 1,313 positives (21.7%; 25.1% of the 1,134 still listed) kept
their slug.

---

## 3. Relocating the frozen positives (C7)

Positives must come from the same catalogue copy as the negatives, otherwise any field that the re-harvest changed
(publisher strings, descriptions, access level) separates the classes for a reason unrelated to rescue. Each of the
1,313 frozen positives was therefore looked up in the December crawl (`05a`, `psar.catalog`), and its metadata and
text now come from the December record. Keys, in order (`positives_relocation.csv` records the key used per record):

| Key | Positives |
|---|---|
| identifier, **within the same organisation** | 1,080 |
| slug | 35 |
| normalised title (unique match) | 19 |
| ambiguous title (several candidates) | 1 (not relocated) |
| not found | 178 (not relocated) |
| **relocated** | **1,134 (86.4%)** |

- The identifier must match within the same `org_name`: identifiers such as "500" and "700" belonged to CPSC records
  in February and to DOJ records in December.
- **Not relocated (179):** HIFLD (DHS) 141, CDC 10, VA 6, FHFA 6, BTS 3, HUD 3, others at most 2
  (`snapshot_relocation_not_found_publishers.csv`). The whole HIFLD collection has left data.gov.
- 605 relocated positives now carry a different publisher string (the re-harvest renamed publishers, see
  [KNOWN_ISSUES d6](KNOWN_ISSUES.md#d-the-drp-data-snapshots)) and 69 a changed title.
- After C1 and C2 (below), **1,100 modelling positives** remain: 16 non-public, 13 with an empty access level,
  1 restricted public and 4 `data_series` records were dropped (`positives_relocated.parquet`).
- **Pool schema 2 (code fixed, rebuild pending).** The table above is the schema-1 build. The relocation was greedy
  over the positive list, and a title match could fall on another organisation's record. `relocate_positives` now
  applies each key to all still unmatched positives before the next key and accepts title matches only within the
  same organisation: identifier 1,083, slug 32, title 15; 183 not relocated (173 with no matching record, 5 duplicate
  entries of the frozen list, 5 titles found only under another organisation: 4 HIFLD layers now listed by the
  DOT / FGDC and 1 by NOAA), each with a `not_found_reason`; **1,096 modelling positives** after C1 / C2.

---

## 4. The funnel

From `snapshots/2026-12/funnel.csv` (`05b`), recomputed independently by the verify stage:

| Step | Records |
|---|---|
| Catalogue (unique slugs) | 524,887 |
| C2: `type == "dataset"` | 524,303 |
| C1: access level `public` | 292,461 |
| C3: collection children kept (24,051 children) | 292,461 |
| Not a positive, no identifier / slug / normalised title shared with a positive (1,100 positives + 251 records sharing a key removed) | 291,110 |
| C3: near-dedup as in DRP 03 (title topic + TF-IDF cosine 0.7) = **PU (unlabeled) pool** | 168,071 |
| C3: negatives exclude records in a positive's series or collection (93 removed) | 167,978 |
| Broad candidates: no flagged word in title or description (98,236 federal / 20,939 non-federal) | 119,175 |
| **Broad pool** | 2,200 (1,100 / 1,100) |
| **Same-agency (SA) pool** | 2,188 (1,100 / 1,088) |

For comparison, in 2026-02 the near-dedup ran on all 514,352 records of every access level and gave 269,083
records (268,100 after removing DRP matches).

**Pools and split.** `load_drp` applies the same split as for 2026-02 (80/20, stratified, seed 42): broad
1,760 / 440, SA 1,750 / 438. The pool files contain every column of the old `05_broad_nb.parquet` (asserted), so
the analysis notebooks run unchanged.

---

## 5. Corrections C1-C11

Each correction was evaluated with evidence in `05a` (`snapshot_corrections_evidence.csv`,
`snapshot_univariate_auc_provisional.csv`) and then applied in `05b`. The decision entries are D40-D54 in
[DECISIONS.md](DECISIONS.md).

**C1. Public records only.** Positives, negatives and the PU pool keep only records whose access level is `public`.
- *Evidence.* 97.4% of the relocated positives are public, against 55.8% of the catalogue. In the February broad pool
  770 of 1,313 negatives were non-public, against 23 of 1,313 positives; non-public records are mostly metadata
  stubs (no distribution, short description). In a provisional December broad pool built without filters, access
  level alone gives a univariate AUC of 0.74. In 2026-02 the access-level SHAP group took 14.5% (TF-IDF + metadata)
  and 10.3% (embeddings + metadata) of the broad-pool attribution.
- *Detail.* The filter uses the catalogue's normalised `access_level`, not the raw DCAT `accessLevel`: the raw field
  is empty for 104,716 public records (99,712 of them Census TIGER ISO records); where both are present they agree
  in every record. The model column `dcat_access_level` is now `access_level` (constant "public"); the raw value is
  kept as `dcat_access_level_raw`.
- *Effect.* 30 relocated positives dropped (16 non-public, 13 empty, 1 restricted public); 231,842 of the 524,303
  catalogue datasets removed. The access-level feature group is constant (SHAP share 0).

**C2. Datasets only.** Keep `type == "dataset"`; the catalogue also has 505 `data_series` and 79 `data_service`
records (aggregations and APIs, not datasets). 4 positives dropped.

**C3. Duplicates, series and collections.**
- Near-dedup: the code and parameters of DRP 03 (`psar.catalog.topical_dedup`: group by title topic, drop exact
  normalised-description duplicates, then greedy TF-IDF cosine clustering at 0.7), run after removing the positives:
  291,110 → 168,071.
- *New:* negatives exclude every record that shares an identifier, slug or normalised title with a positive (new and
  February keys; 251 records), or is in the same **dataset series** (`psar.drp.series_key` of the new and the February
  title; 238 records before dedup) or the same **collection** (`is_part_of` equal to a positive's parent or to a
  positive's identifier; 53 records before dedup) as a positive. After dedup this removes 93 records from the negative
  candidates. Such records are near-copies of rescued datasets and would be label noise as negatives.
- The PU pool keeps those 93 records but flags them (`same_series_as_positive` 64, `same_collection_as_positive` 32);
  08 scores them separately.
- *Collection children are kept.* Positives are 4.8% children (53 of 1,100, 44 of them CMS OEDA dated versions)
  against 8.2% of public datasets, so children are not rare among rescued datasets and excluding them would remove
  real positives. The near-dedup removes 4,202 of 23,832 public non-positive children; 19,630 remain in the PU pool.
  The broad negatives contain 194 children (17.6%); `is_child` is not a model input (univariate AUC 0.56).

**C4. Keyword features recomputed.** The committed 2026-02 `total_*` keyword columns came from an older
case-sensitive counter. For 2026-12 every keyword feature of every pool record is computed with the current
case-insensitive `psar.keywords.add_flagged_column_vectorized` (same PEN America and NYT lists). Check:
`has_flagged_terms_total` now equals `has_flagged_word_total` on every row; an independent recomputation reproduces
all 19 keyword columns exactly. The broad "no flagged word" filter is computed on all 167,978 candidates.

**C5. Pool composition.**
- *Broad:* negatives match the positives' federal / non-federal mix: 1,086 federal + 14 non-federal (1.27%, the
  positives' share), from records with no flagged word. Both classes are 98.73% federal (positives 1,086 federal,
  8 state, 5 city, 1 county; negatives 1,086 / 8 / 4 / 2). In 2026-02 a bug (cell 24 of DRP 05) made all broad
  negatives federal.
- *SA:* the DRP 05 procedure unchanged (negatives from the positives' publishers, a distribution-matched draw plus a
  proportional top-up), but on the **December publisher strings**: the 1,100 positives have 113 publishers, 74 of
  which have non-positive candidates; 614 distribution-matched + 474 top-up = 1,088 negatives. Because the re-harvest
  split CDC into many publisher strings, CDC sub-accounts are sampled separately (see
  [KNOWN_ISSUES d6](KNOWN_ISSUES.md#d-the-drp-data-snapshots)). **Schema 2:** the groups are agencies
  (`psar.drp.agency_key`: CDC, FEMA, AmeriCorps and NASA fragments merged; 113 publisher strings of the positives ->
  42 agencies), so each agency's positive count is matched by negatives of the same agency, whatever its publisher
  string.
- *Text cleaning (schema 2, T1):* the post-event notice "Updated on <date> to comply with the President's Executive
  Order 14168" (24 catalogue records, 22 of them positives) is stripped from every record before the funnel
  (`psar.catalog.strip_agency_boilerplate`), symmetrically for positives, negatives and the PU pool; counts per pool
  in `MANIFEST.json` (`text_cleaning`).

**C6. Feature audit.**
- Harvest artefacts are not model inputs: `has_spatial` and `last_harvested_date` are in
  `psar.drp.HARVEST_ARTEFACT_COLS`, which is asserted to be disjoint from `DRP_NUM`, `DRP_CAT` and every ablation
  condition. No harvest-date feature exists.
- Every pool column's univariate AUC was checked in a provisional pool and in the final pools; nothing used as an
  input exceeds 0.9. Highest inputs: broad 0.72 (the keyword features; by construction, broad negatives have no
  flagged word), `has_landing_page` 0.69, `n_keywords` 0.67; SA `desc_length` 0.65, `title_length` 0.61. Non-inputs:
  `has_spatial` 0.75 (broad), `n_themes` 0.75. `popularity` (page views): 0.56 broad, 0.51 SA.
- Popularity stays an input (engagement), with an ablation without it in 06_01 §5.1 and 06_02
  (`*_popularity_ablation.csv`). The feature set of `psar.drp` is unchanged.

**C7. Positive metadata from the new crawl.** See section 3.

**C8. Hyper-parameters re-tuned.** The stored February parameters were tuned on other data, so 06_01 and 06_02
re-tune on the 2026-12 training splits: Optuna TPE (seed 42), 30 trials per family and condition (6 families ×
5 conditions), stratified 5-fold CV on the training split only, the same search spaces as the paper, MedianPruner
on the running fold mean. CatBoost is not installed and was skipped. Parameters:
`config/drp_{broad,sa}_optuna_best_params_2026-12.json`; search summaries `*_optuna_summary.csv`. Cost on a shared
10-core machine: 4.1 h (broad) and 5.6 h (SA) wall for the search; later runs refit the stored parameters
(about 1 h per notebook). See D51.

**C9. Evaluation.** The same 80/20 stratified split (seed 42) stays primary, for comparability with the paper.
Series-grouped CV (`StratifiedGroupKFold` by dataset series) is now the first check in 09, with a new
`series_unseen_test.csv` (test records whose series was or was not seen in training, and a training split purged of
every test series). Bootstrap CIs as before (fresh `default_rng(42)`; the GW RNG replay is kept only for 2026-02).

**C10. PU learning.** 08 runs in FULL mode on the 2026-12 public-only PU pool: TF-IDF bagged SVM as before,
positives from `positives_relocated.parquet` (880 train / 220 holdout), the 93 series/collection records removed
from the unlabeled pool and scored separately, convergence diagnostic in the TF-IDF space (155 bags), centroid
similarity in the TF-IDF space, `RANK_BY = "pu"`, all seeds fixed.

**C11. Embeddings.** Only the 3,283 distinct pool records (positives included) are embedded, not the whole
catalogue. Model `nomic-ai/nomic-embed-text-v1.5` at revision `e9b6763023c676ca8431644204f50c2b100d9aab` (remote
code `nomic-ai/nomic-bert-2048` at `7710840340a098cfb869c4f65e87cf2b1b70caca`), Apple MPS, fp32,
`max_seq_length` 1024, prefix `"classification: "`, normalised, batch 128, title and description separately, as in
DRP 04. transformers 5.27 removed `get_extended_attention_mask`, which the remote code calls;
`psar.catalog.load_embedder` re-attaches the transformers-4 implementation. Check: re-embedding 256 February
positives gives cosine ≥ 0.9996 with the committed Colab fp16 vectors (`snapshot_embedding_check.csv`). The settings
are stored in `MANIFEST.json`.

---

## 6. Files of the 2026-12 snapshot

In `data_rescue_project/00_data/snapshots/2026-12/` (all committed, 98 MB in total):

| File | Size | Content |
|---|---|---|
| `05_broad.parquet` | 18 MB | broad pool, 2,200 × 82, with embeddings |
| `05_sa.parquet` | 18 MB | same-agency pool, 2,188 × 82, with embeddings |
| `05_unlabeled_text.parquet` | 60 MB | PU pool, 168,071 × 11 (text columns, `is_child`, the two C3 flags) |
| `positives_relocated.parquet` | 0.7 MB | the 1,100 modelling positives (December metadata) |
| `positives_relocation.csv` | 0.5 MB | one row per frozen positive: key used, old and new keys, kept or why dropped |
| `funnel.csv` | 1 KB | records after each step |
| `05a_summary.json` | 6 KB | numbers from 05a, copied into the manifest |
| `MANIFEST.json` | 10 KB | crawl runs, times, stats, drift, DB sha256, funnel, relocation, sampling, pool sizes, feature audit, embedding model and revision, file sha256, package versions, git commit |

The crawl database is not committed (859 MB); its sha256 is in the manifest. Schema-1 pool files carry bookkeeping
columns (`old_identifier`, `old_slug`, `old_title`, `old_publisher`, `match_key`) that are set only for positives;
they are not model inputs, but they must never be used as features (see KNOWN_ISSUES d9). Schema-2 pools
(`MANIFEST.json` `pool_schema_version` 2) drop them (`psar.catalog.POOL_BOOKKEEPING_COLS`); they stay in
`positives_relocated.parquet`, and 05b asserts that no pool column is filled for one class only.

Tables written by 05a/05b to `results/data_rescue_project/`: `snapshot_crawl_runs`, `snapshot_catalogue_profile`,
`snapshot_feb_overlap`, `snapshot_relocation_summary`, `snapshot_relocation_not_found_publishers`,
`snapshot_corrections_evidence`, `snapshot_univariate_auc_provisional`, `snapshot_funnel`,
`snapshot_pool_composition`, `snapshot_univariate_auc_pools`, `snapshot_embedding_check`. The cross-snapshot
summary is `snapshot_comparison.csv` (`scripts/make_snapshot_comparison.py`).

---

## 7. How to re-crawl and rebuild

```bash
make env                                   # once; then add the upstream extras:
uv pip install --python .venv/bin/python -e ".[upstream]"   # torch, sentence-transformers, einops, requests, duckdb

make crawl                                 # ~35 min, network: 2 passes into 00_data/datagov_catalog.duckdb
                                           #   (CRAWL_ARGS="--resume" continues an interrupted pass;
                                           #    CRAWL_ARGS="--passes 1 --max-pages 3 --db /tmp/t.duckdb" is a smoke test)
make drp-snapshot                          # ~10 min: executes 05a then 05b (MPS or CUDA for the embeddings;
                                           #   the first run downloads the model from Hugging Face)
make drp                                   # 06_01, 06_02, 07, 08, 09 on the default snapshot (2026-12)
make tables                                # snapshot_comparison.csv + the paper tables (from 2026-02)
make test
```

- **A new crawl is a new snapshot.** The catalogue changes daily, so a re-crawl will not give 524,887 records and the
  pools will differ. Rebuilding `2026-12` from a *different* crawl overwrites the committed snapshot files. To keep
  both, add a new id to `psar.paths.SNAPSHOTS`, set `SNAPSHOT = "<id>"` in the first code cell of 05a and 05b, and run
  the analysis notebooks with `PSAR_DRP_SNAPSHOT=<id>`.
- **Re-tuning.** 06_01 and 06_02 re-run the Optuna search automatically when the snapshot's
  `config/drp_*_optuna_best_params_<id>.json` is missing (4-6 h each on a 10-core laptop); `PSAR_RUN_OPTUNA=0|1`
  forces it off or on.
- **Determinism.** With the same database the build is deterministic: the catalogue is loaded ordered by slug, the
  near-dedup output is sorted by slug, sampling uses seed 42. Embeddings on MPS can differ in the last float32 digits
  between runs. Since pool schema 2 the near-dedup sorts stably with `slug` as tie-break and the relocation applies
  each key to all positives before the next, so neither depends on the input order (KNOWN_ISSUES d10, d11).
- **Code state.** 05b refuses to build if `src/` or the cell sources of 05a / 05b differ from the git HEAD commit
  (`psar.catalog.require_clean_code`; `PSAR_ALLOW_DIRTY_BUILD=1` overrides with a warning). `MANIFEST.json` records
  the commit, `code_dirty`, the Python version, the platform and the package versions.
- **The paper snapshot** is not rebuilt by any of these targets. `make drp SNAPSHOT=2026-02` re-runs the analyses on
  it (on scratch copies of the notebooks in `build/notebooks/2026-02/`) and reproduces the committed 2026-02 results.
