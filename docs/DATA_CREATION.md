# How the DRP data were created

The Data Rescue Project (DRP) study needs a copy of the data.gov catalogue. The rescued datasets (positives) are
matched to catalogue records, and the negatives and the positive-unlabeled (PU) pool are drawn from the rest of the
catalogue. data.gov changes every day, so every result depends on which copy was used. This analysis uses a
recorded crawl of the whole catalogue taken on **19 December 2026** and builds every modelling file from it:

```
catalog.data.gov API --(scripts/fetch_datagov_catalog.py, make crawl)--> datagov_catalog.duckdb (2 complete passes)
frozen DRP positive list (1,313) --(05a_catalog_snapshot)--> positives relocated in the crawl (1,096 modelling positives)
crawl + relocated positives --(05b_snapshot_pools)--> broad pool, same-agency pool, PU pool, funnel, MANIFEST.json
```

The files live in `data_rescue_project/00_data/snapshots/2026-12/`; the snapshot id `2026-12` is the default of the
analysis notebooks (`PSAR_DRP_SNAPSHOT`). `MANIFEST.json` records every count quoted below; its
`pool_schema_version` is 4 and it pins the code commit of the build (`git.commit` 5cdaaef, `code_dirty` false).

Related documents: data files in [DATA.md](DATA.md), notebooks in [PIPELINE.md](PIPELINE.md), the reasoning behind
each step in [DECISIONS.md](DECISIONS.md#2-drp-catalogue-crawl-and-positives), results in [RESULTS.md](RESULTS.md) and
limitations in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

---

## 1. The crawl

**Script.** `scripts/fetch_datagov_catalog.py` (`make crawl`) reads the catalogue search API of the GSA data.gov
catalogue application (`https://catalog.data.gov/api/v1/search`) and records everything needed to describe the result:

- `GET /api/v1/search?per_page=1000` with no query and no filters, following the `after` cursor until it is absent.
  With no query every relevance score is equal, so the order is popularity descending, then id. Sorting by
  `last_harvested_date` would be unsafe: a record re-harvested during the crawl jumps behind the cursor and is
  silently skipped.
- The API has no point-in-time snapshot, so the script runs **two complete passes** and takes the union keyed on
  `slug` (unique in the catalogue). Slugs seen in only one pass are reported as *drift*.
- `/api/v1/stats` (the catalogue's own record count) is stored before and after every pass.
- Sequential requests with a pause and exponential back-off; no API key. Every page is committed with its cursor,
  so `--resume` continues an interrupted pass.

**Database.** `data_rescue_project/00_data/datagov_catalog.duckdb` (859 MB, not in git). Tables `crawl_runs` (one row
per pass), `crawl_pages` (one row per page with cursors and HTTP status) and `raw_records` (each record's JSON
document verbatim, per pass); views `latest_records`, `datasets` (one row per slug, flattened; `access_level`,
`is_part_of`, `type`, `has_download`, `n_distributions` among the columns) and `crawl_summary` (drift).

**Result** (`results/data_rescue_project/snapshot_crawl_runs.csv`, `MANIFEST.json` `crawl`):

| | Pass 1 | Pass 2 |
|---|---|---|
| run id | `20261219T105951-p1-640976` | `20261219T112130-p2-c0d100` |
| UTC | 10:59:51 - 11:21:30 (21.6 min) | 11:21:30 - 11:34:42 (13.2 min) |
| pages / records | 525 / 524,887 | 525 / 524,887 |
| `/api/v1/stats` before / after | 524,887 / 524,887 | 524,887 / 524,887 |

- 524,887 unique slugs, every one seen in both passes: **drift 0**; no duplicate rows within a pass; no record with
  an empty title and description.
- DB sha256 `40bb82fb3b00a7203436e00d89abd70f2ce42b007cb04d0a52d82b7008424da2`.

**Catalogue profile** (`snapshot_catalogue_profile.csv`): 91.7% federal records; normalised access level public
292,669, non-public 228,442, restricted public 2,691, empty 1,085; record type `dataset` 524,303, `data_series` 505,
`data_service` 79; 184,032 records (35%) are collection children (`is_part_of` set).

---

## 2. The positives: the frozen DRP list, relocated in the crawl

**The list.** The positives are the 1,313 DRP-to-data.gov matches checked for the study
(`00_data/02_03_drp_in_dgf_formodeling.parquet`): rescued datasets from the DRP portal matched to data.gov records by
normalised title, with exact matches accepted and non-exact matches coded by an LLM (Claude Opus 4.6, Appendix D
prompt) with a 20% manual check (`00_data/02_01_all_matches_checked.xlsx`). The list is frozen; no new LLM coding was
done. How it was made is described in [PIPELINE.md](PIPELINE.md#upstream-the-positive-list-01-02).

**Relocation (05a, `psar.catalog.relocate_positives`).** Positives must come from the same catalogue copy as the
negatives; otherwise any field that changed between copies (publisher strings, descriptions, access level) separates
the classes for a reason unrelated to rescue. Each frozen positive is therefore looked up in the December crawl, and
its metadata and text are taken from the December record. Three keys are applied in turn, each to **all** positives
still unmatched before the next key, so the result does not depend on the order of the list:

| Key | Positives |
|---|---|
| identifier, **within the same organisation** | 1,083 |
| slug | 32 |
| normalised title, **within the same organisation** | 15 |
| **relocated** | **1,130 (86.1%)** |
| title found only under another organisation (`title_other_org`) | 5 (not relocated) |
| no record with the identifier, slug or title | 173 (not relocated) |
| record already taken by a duplicate entry of the frozen list | 5 (not relocated) |

Sources: `snapshot_relocation_summary.csv` (`not_found` 178 = 173 + 5 duplicates), `positives_relocation.csv` (one
row per frozen positive with its `not_found_reason`) and `MANIFEST.json` `positives`.

- The identifier must match within the same `org_name`: identifiers such as "500" and "700" belong to different
  organisations' records in the two copies of the catalogue.
- The 5 `title_other_org` positives are 4 HIFLD layers now listed by the DOT / FGDC and the HIFLD "Wrecks and
  Obstructions", now listed only by NOAA. They are probably the source records of the HIFLD mirrors, but not the same
  records, so they are not relocated.
- **Not relocated (183)** by publisher of the frozen record: HIFLD (DHS) 145, CDC 10, VA 6, FHFA 6, BTS 3, HUD 3,
  others at most 2 (`snapshot_relocation_not_found_publishers.csv`). The whole HIFLD collection has left data.gov.
- Slugs are not stable keys: only 282 of the 1,313 frozen positives kept their slug (`snapshot_feb_overlap.csv`).
- After the access-level and record-type filters (section 4, C1 and C2), **1,096 modelling positives** remain:
  16 non-public, 13 with an empty access level, 1 restricted public and 4 `data_series` records are dropped
  (`MANIFEST.json` `positives.dropped_by_reason`). They are saved with their December metadata in
  `positives_relocated.parquet`.

---

## 3. The funnel

From `snapshots/2026-12/funnel.csv` (05b; also `results/data_rescue_project/snapshot_funnel.csv`):

| Step | Records |
|---|---|
| Catalogue (unique slugs); text cleaning T1: EO 14168 notice stripped from 24 records (22 positives) | 524,887 |
| C2: `type == "dataset"` | 524,303 |
| C1: access level `public` | 292,461 |
| C3: collection children kept (24,051 children) | 292,461 |
| Not a positive, no identifier / slug / normalised title shared with a positive (1,096 positives + 255 records sharing a key removed) | 291,110 |
| C3: near-dedup (title topic + TF-IDF cosine 0.7) = PU file (`05_unlabeled_text.parquet`) | 168,071 |
| C3: not in a positive's dataset series or collection (93 removed) = **negative candidates and PU (unlabeled) pool** | 167,978 |
| Broad candidates: no flagged word in title or description (98,236 federal / 20,939 non-federal) | 119,175 |
| **Broad pool**: 1,096 positives + 1,096 sampled negatives | 2,192 |
| Same-agency positives: CDC excluded (668 CDC positives) | 428 |
| Same-agency negative candidates: CDC excluded (1,901 CDC candidates) | 166,077 |
| **Same-agency (SA) pool**: 428 positives + 428 sampled negatives (374 matched per agency and publisher string, 28 topped up into strings with positives, 26 from other strings of the agency) | 856 |

**Split.** `psar.drp.load_drp` makes an 80/20 stratified split with seed 42: broad 1,753 / 439, SA 684 / 172
(`MANIFEST.json` `pools`). Both pool files have the same 77 columns.

**Build checks** (05b). In both pools no negative shares an identifier, slug, normalised title, dataset series or
collection with a positive. The PU pool contains no positive. No pool column is filled for one class only. The SA pool
contains no CDC record; the broad pool keeps all 668 CDC positives. One residual duplicate is known: a broad negative,
"SARS-CoV-2 wastewater dataset/API", is the same data.cdc.gov dataset (Socrata id `j9g8-acpt`) as the positive "CDC
Wastewater Data for SARS-CoV-2"; its identifier uses another URL form, so the key checks miss it
([KNOWN_ISSUES](KNOWN_ISSUES.md#drp), item L10).

---

## 4. Corrections and design rules C1-C11

Each rule was evaluated with evidence in 05a (`snapshot_corrections_evidence.csv`,
`snapshot_univariate_auc_provisional.csv`) and applied in 05b. The reasoning and the alternatives are in
[DECISIONS.md](DECISIONS.md#3-drp-pools).

**C1. Public records only.** Positives, negatives and the PU pool keep only records whose normalised `access_level`
is `public`.
- *Evidence.* 97.4% of the relocated positives are public, against 55.8% of the catalogue. Non-public records are
  mostly metadata stubs (no distribution, short description). In a provisional pool built without the filter, access
  level alone gives a univariate AUC of 0.74 (`snapshot_corrections_evidence.csv`).
- *Detail.* The raw DCAT `accessLevel` is empty for 104,716 public records (99,712 of them Census TIGER ISO records),
  so the catalogue's normalised field is used; where both are present they agree in every record. The model column
  `dcat_access_level` is therefore constant "public"; the raw value is kept as `dcat_access_level_raw`.
- *Effect.* 30 relocated positives and 231,842 of the 524,303 catalogue datasets are removed. The access-level feature
  group is constant (SHAP share 0).

**C2. Datasets only.** Keep `type == "dataset"`; the catalogue also has 505 `data_series` and 79 `data_service`
records (aggregations and APIs, not datasets). 4 positives are dropped.

**C3. Duplicates, series and collections.**
- *Near-dedup.* `psar.catalog.topical_dedup`: group by title topic, drop exact normalised-description duplicates,
  then cluster greedily by TF-IDF cosine at 0.7 (the parameters of DRP 03), run after removing the positives:
  291,110 → 168,071. Within a cluster the representative is chosen by a stable sort on description length with `slug`
  as tie-break, so the kept records do not depend on the input order.
- *Related records.* Negatives exclude every record that shares an identifier, slug or normalised title with a
  positive (255 records), or is in the same **dataset series** (`psar.drp.series_key` of the December and the frozen
  title; 238 records before dedup) or the same **collection** (`is_part_of` equal to a positive's parent or to a
  positive's identifier; 53 records before dedup) as a positive. After dedup this removes 93 records from the
  negative candidates. Such records are near-copies of rescued datasets and would be label noise as negatives.
- The PU file keeps those 93 records but flags them (`same_series_as_positive` 64, `same_collection_as_positive` 32;
  `MANIFEST.json` `unlabeled_pool`); 08 scores them separately.
- *Collection children are kept.* 53 of the 1,096 positives are children (`snapshot_pool_composition.csv`), most of
  them CMS OEDA dated versions; excluding children would remove real positives. 19,629 children remain in the PU file.
  The broad negatives contain 195 children, the SA negatives 4 and the SA positives 47. `is_child` is not a model
  input.

**C4. Keyword features computed with the current counter.** Every keyword feature of every pool record is computed
with the case-insensitive `psar.keywords.add_flagged_column_vectorized` (PEN America and NYT lists). Check:
`has_flagged_terms_total` equals `has_flagged_word_total` on every row. The broad "no flagged word" filter is applied
to all 167,978 candidates.

**C5. Pool composition.**
- *Broad.* 1,096 negatives from the candidates with no flagged word, matching the positives' federal / non-federal
  mix: 1,082 federal + 14 non-federal (1.28%, the positives' share; `MANIFEST.json` `sampling.broad`). The broad pool
  keeps every agency, CDC included (668 CDC positives, 14 CDC negatives).
- *Same-agency (SA).* The SA pool is the same-agency design **without CDC records**: CDC positives and CDC candidates
  (`psar.drp.is_cdc`; `psar.catalog.SA_EXCLUDE_CDC`) are removed before sampling (668 positives and 1,901 candidates;
  `MANIFEST.json` `sampling.same_agency.cdc_exclusion`). The reason: the rescue took CDC's data.cdc.gov accounts almost
  whole, so CDC records cannot be matched within agency and publisher string; see
  [DECISIONS](DECISIONS.md#32-the-same-agency-pool-excludes-cdc).
- *SA sampler* (`psar.catalog.sample_sa_stratified`, seed 42). Negatives come from the positives' agencies, in two
  levels. The outer level is the agency (`psar.drp.agency_key`, which merges the FEMA, AmeriCorps and NASA fragments
  of the publisher strings and maps the offices of a single-agency organisation, such as the VA's "State Summaries
  Review Team", to that agency). The inner level is the publisher string (`psar.drp.publisher_stratum`:
  `normalize_publisher`, case-folded). Each string gets as many negatives as it has positives where candidates allow
  (**matched**). The agency's shortfall is then filled from its other strings with positives, always into the one
  with the lowest negatives-per-positive ratio, and only then from strings without positives (**top-up**).
  - Result (`MANIFEST.json` `sampling.same_agency`, `snapshot_sa_strata.csv`): 428 positives in 37 agencies and 58
    strata (60 raw strings); 374 negatives matched within their stratum, 28 topped up into strata with positives,
    26 from strata without positives (all AmeriCorps), 0 unfilled, so **428 negatives**.
  - Every agency is exactly balanced (VA 127 / 127, USGS 97 / 97, CMS OEDA 44 / 44, AmeriCorps 39 / 39).
    40 strata, with 244 positives, are exactly balanced; summed over strata, |negatives − positives| is 108.
  - The strata that stay short have few non-rescued records left: VA "State Summaries Review Team" 29 positives /
    10 negatives (all its candidates), the main AmeriCorps string 17 / 1 and FEMA Response and Recovery 8 / 7.
- *Text cleaning (T1).* The post-event notice "Updated on <date> to comply with the President's Executive Order
  14168" (and any other sentence citing EO 14168) is stripped from every record before the funnel
  (`psar.catalog.strip_agency_boilerplate`), the same way for positives, negatives and the PU pool. 24 catalogue
  records change: 22 positives and 2 PU records, no negative (`MANIFEST.json` `text_cleaning`); all 22 positives are
  CDC records, so the SA pool has none. `positives_relocated.parquet` keeps the unstripped text (08 strips it on
  reading).

**C6. Feature audit.**
- Harvest artefacts are not model inputs: `has_spatial` and `last_harvested_date` are in
  `psar.drp.HARVEST_ARTEFACT_COLS`, which is asserted to be disjoint from the model features.
- Every pool column's univariate AUC is checked in a provisional pool and in the final pools
  (`snapshot_univariate_auc_pools.csv`, `MANIFEST.json` `feature_audit_max_auc`); no model input exceeds 0.9.
  Highest inputs: broad 0.72 (the keyword features; by construction broad negatives have no flagged word),
  `has_landing_page` 0.68; SA `title_length` 0.59 and `popularity` 0.58. Highest non-inputs: broad `n_themes` 0.75
  and `has_spatial` 0.75; SA `modified_year` 0.61 and `has_download` 0.60.
- `popularity` (page views) is an engagement input, with an ablation without it in 06_01 and 06_02
  (`*_popularity_ablation.csv`).

**C7. Positive metadata from the crawl.** See section 2.

**C8. Hyperparameters tuned on these pools.** 06_01 and 06_02 tune six model families on each pool's training
split: Optuna TPE (seed 42), stratified 5-fold CV on the training split only, the search spaces in `psar.models`,
MedianPruner on the running fold mean; 15 trials per family and condition by default (`psar.models.DEFAULT_TUNE_TRIALS`,
`PSAR_TUNE_TRIALS`). The stored broad parameters come from a 30-trial search (`broad_optuna_summary.csv`), the SA
parameters from a 15-trial search (`sa_optuna_summary.csv`). Parameters: `config/drp_{broad,sa}_optuna_best_params_2026-12.json`.

**C9. Evaluation.** One 80/20 stratified split (seed 42) is primary. A "best tuned family" is the one with the highest
CV AUC-PR on the training split, not on the test set. Series-grouped CV (`StratifiedGroupKFold` by dataset series) is
the first robustness check in 09, together with `series_unseen_test.csv` (test records whose series was or was not
seen in training, and a training split purged of every test series). Bootstrap CIs use `default_rng(42)`.

**C10. PU learning.** 08 runs in FULL mode on the public-only PU pool (167,978 records): TF-IDF bagged SVM, positives
from `positives_relocated.parquet` (EO 14168 notice stripped), 20% of the positives' **dataset series** held out
(seed 42: 887 training / 209 held-out positives) with a random 80/20 split as a comparison row, the 93 related
records scored separately, a convergence diagnostic in the TF-IDF space (155 bags), all seeds fixed.

**C11. Embeddings.** Only the distinct pool records are embedded, not the whole catalogue. Model
`nomic-ai/nomic-embed-text-v1.5` at revision `e9b6763023c676ca8431644204f50c2b100d9aab` (remote code
`nomic-ai/nomic-bert-2048` at `7710840340a098cfb869c4f65e87cf2b1b70caca`), Apple MPS, fp32, `max_seq_length` 1024,
prefix `"classification: "`, normalised, batch 128, title and description separately. transformers 5 removed
`get_extended_attention_mask`, which the remote code calls; `psar.catalog.load_embedder` re-attaches the
transformers-4 implementation. Check: re-embedding 256 positives of the frozen list gives cosine ≥ 0.9995 (minimum
0.99959, description) with the GPU fp16 vectors of `04_drp_in_dgf_nomic.parquet` (`snapshot_embedding_check.csv`).
The settings are stored in `MANIFEST.json` `embeddings`.

---

## 5. Files of the snapshot

In `data_rescue_project/00_data/snapshots/2026-12/` (86 MB; sizes and sha256 in `MANIFEST.json` `files`):

| File | Size | Content |
|---|---|---|
| `05_broad.parquet` | 18 MB | broad pool, 2,192 × 77, with embeddings |
| `05_sa.parquet` | 7.7 MB | same-agency pool, 856 × 77, with embeddings |
| `05_unlabeled_text.parquet` | 60 MB | PU file, 168,071 rows (text columns, `is_child`, the two C3 flags) |
| `positives_relocated.parquet` | 0.7 MB | the 1,096 modelling positives (December metadata, unstripped text, bookkeeping columns) |
| `positives_relocation.csv` | 0.6 MB | one row per frozen positive: key used, old and new keys, `not_found_reason`, kept or why dropped |
| `funnel.csv` | 1 KB | records after each step |
| `05a_summary.json` | 6 KB | numbers from 05a, copied into the manifest |
| `MANIFEST.json` | 12 KB | see below |

**`MANIFEST.json`** (`pool_schema_version` 4) records the crawl (runs, UTC times, the catalogue's own counts, drift,
DB sha256), the relocation (`positives`), the corrections (`decisions`), the funnel, the near-dedup parameters,
`text_cleaning`, `sampling` (broad federal mix; SA sampler, CDC exclusion, agency and stratum keys, matched / top-up /
unfilled counts, imbalance), `pool_columns_dropped`, `pools` (rows, classes, columns, split), `unlabeled_pool`, the
keyword lists, the embedding settings, `feature_audit_max_auc`, file sha256 values, `runtime` (Python 3.12.9, macOS
arm64), `package_versions` and `git` (commit, branch, `dirty`, `code_dirty`).

**Bookkeeping columns.** `old_identifier`, `old_slug`, `old_title`, `old_publisher`, `match_key` and the other columns
of `psar.catalog.POOL_BOOKKEEPING_COLS` would be filled for positives only, so they are not in the pools; they stay
in `positives_relocated.parquet` (join on `slug`).

**Result tables written by 05a / 05b** (`results/data_rescue_project/`): `snapshot_crawl_runs`,
`snapshot_catalogue_profile`, `snapshot_feb_overlap`, `snapshot_relocation_summary`,
`snapshot_relocation_not_found_publishers`, `snapshot_corrections_evidence`, `snapshot_univariate_auc_provisional`,
`snapshot_funnel`, `snapshot_pool_composition`, `snapshot_sa_strata`, `snapshot_univariate_auc_pools`,
`snapshot_embedding_check`.

---

## 6. How to re-crawl and rebuild

```bash
make env                                   # once; then add the upstream extras:
uv pip install --python .venv/bin/python -e ".[upstream]"   # torch, sentence-transformers, einops, requests, duckdb

make crawl                                 # ~35 min, network: 2 passes into 00_data/datagov_catalog.duckdb
                                           #   (CRAWL_ARGS="--resume" continues an interrupted pass;
                                           #    CRAWL_ARGS="--passes 1 --max-pages 3 --db /tmp/t.duckdb" is a smoke test)
make drp-snapshot                          # ~8 min: executes 05a then 05b (MPS or CUDA for the embeddings;
                                           #   the first run downloads the model from Hugging Face)
make drp                                   # 06_01, 06_02, 07, 08, 09 on the snapshot
make snapshot-comparison                   # results/data_rescue_project/snapshot_comparison.csv
make test
```

- **A new crawl is a new snapshot.** The catalogue changes daily, so a re-crawl will not give 524,887 records and the
  pools will differ. Rebuilding `2026-12` from a different crawl overwrites the snapshot files. To keep both, add a
  new id to `psar.paths.SNAPSHOTS`, set `SNAPSHOT = "<id>"` in the first code cell of 05a and 05b, and run the
  analysis notebooks with `PSAR_DRP_SNAPSHOT=<id>`.
- **Tuning.** 06_01 and 06_02 run the Optuna search automatically when the snapshot's
  `config/drp_*_optuna_best_params_<id>.json` is missing (15 trials per family and condition; `TUNE_TRIALS=30` for
  more); `PSAR_RUN_OPTUNA=0|1` forces it off or on.
- **Determinism.** With the same database the build is deterministic: the catalogue is loaded ordered by slug, the
  near-dedup sorts stably with `slug` as tie-break, the relocation applies each key to all positives before the next,
  and sampling uses seed 42. Two runs of 05b on the same commit gave byte-identical files, embeddings included; on
  other hardware MPS / CUDA embeddings can differ in the last float32 digits.
- **Code state.** 05b refuses to build if `src/` or the cell sources of 05a / 05b differ from the git HEAD commit
  (`psar.catalog.require_clean_code`; `PSAR_ALLOW_DIRTY_BUILD=1` overrides with a warning). Commit code changes
  first.

---

## 7. Relation to the February 2026 analysis

This analysis adopts the data design of the February 2026 analysis (the first manuscript): the same frozen positive
list, the same near-dedup code and parameters, the same broad-pool rule (no flagged word, the positives' federal mix)
and the same idea of a same-agency pool, with these changes:

- **A recorded crawl.** The February copy was a dump of 514,352 records whose download was not recorded. Its
  provenance was reconstructed from evidence: a full cursor crawl of the catalogue search API at
  `catalog-beta.data.gov` (the same GSA application; record fields `slug`, `organization`, `dcat`, ... of its search
  documents, checked against commit `2a08cd3` of GSA/datagov-catalog), taken between about 17:18 UTC on 22 February
  and 03:21 UTC on 23 February 2026, the only window in which the Internet Archive captures of the site show a count
  of exactly 514,352. The dump itself cannot be recovered (the API has no point-in-time access).
- **Positives relocated** in the new crawl (C7), instead of February metadata; 1,096 of the 1,313 remain.
- **Corrections** that the February pools lacked: public records only (C1; 59% of the February broad negatives were
  non-public, `snapshot_comparison.csv`), datasets only (C2), exclusion of the positives' series and collections from
  the negatives (C3), keyword features recomputed case-insensitively (C4), broad negatives with the positives'
  non-federal share (C5; a bug in the February DRP 05 made them all federal), the EO 14168 notice stripped (T1), a
  feature audit (C6), tuning on these pools (C8), a series-grouped PU holdout (C10) and embeddings at a pinned model
  revision (C11).
- **The same-agency pool** is matched per agency and publisher string, and it excludes CDC. The February SA pool
  (2,514 records, 1,313 / 1,201) drew negatives from the positives' publishers in proportion to their frequency and
  included CDC.
- **The PU pool** is public-only and de-duplicated after removing the positives (167,978 records); the February pool
  had 268,100 records of all access levels.

**Where the February files are.** The February pools and intermediates are in `data_rescue_project/00_data/`
(`05_broad_nb.parquet`, `05_sa.parquet`, `05_c0_nonfed_nb.parquet`, `04_drp_in_dgf_nomic.parquet`; see
[DATA.md](DATA.md#relation-to-the-february-2026-analysis)). The February analysis is re-run with `PSAR_DRP_SNAPSHOT=2026-02`
(`make drp SNAPSHOT=2026-02`), which writes `results/data_rescue_project_2026-02/` and `results/figures/2026-02/`.
`results/data_rescue_project/snapshot_feb_overlap.csv` gives how many February records are still listed in December
(positives 86.1%, broad negatives 83.9%, SA negatives 77.4%), and `snapshot_comparison.csv` puts the data and the
results of the two analyses side by side.
