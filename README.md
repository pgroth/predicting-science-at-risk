# Predicting Science at Risk

This repository holds the code and data behind the paper *Predicting Science at Risk* by Maja Murawka,
Kathleen Gregory and Paul Groth.

In 2025 and 2026, political interventions in the United States terminated research grants and took public datasets
offline. Most efforts to track this record after it happens. We ask a different question: **could the
grants and datasets at risk have been recognised in advance, from their text and metadata?**

We look at this in two studies:

- **Grant Witness** ([`grant_witness/`](grant_witness/)): about 10,000 NIH, NSF, EPA and SAMHSA grants that were
  terminated or frozen in 2025. Which of these interventions persisted, and which were reversed?
- **Data Rescue Project** ([`data_rescue_project/`](data_rescue_project/)): which federal datasets on data.gov did
  volunteers of the [Data Rescue Project](https://www.datarescueproject.org/) choose to rescue? We compare the
  rescued datasets with other data.gov datasets, both across the whole catalogue and within the same agencies, and
  use positive-unlabeled learning to rank the rest of the catalogue.

Both studies represent the text with TF-IDF and sentence embeddings, add metadata (who holds or publishes the record,
funding, keywords, completeness), and compare logistic regression with several other model families.

## What we found, in brief

- **Both outcomes are partly predictable from text.** Grant text predicts which terminations persisted well above
  chance, and dataset descriptions separate rescued from non-rescued datasets, even within the same agency.
- **Identity is a strong shortcut.** Knowing the recipient institution or the publishing agency often gets you most
  of the way, so we report identity-only baselines next to every model.
- **Predictions do not travel well.** Performance drops sharply for agencies, publishers and time periods the models
  have not seen. The models recognise records like the ones they were trained on; they are not general detectors of
  risk.

The full results, each linked to the notebook and table that produce it, are in
[`docs/RESULTS.md`](docs/RESULTS.md). The limitations to keep in mind are in
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

## Getting started

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs offline on a laptop CPU from the data in
this repository.

```bash
make env     # create .venv and install the pinned dependencies and the psar package
make test    # run the test suite
make all     # re-run every analysis notebook of both studies (a few hours)
```

To explore, start Jupyter with `.venv/bin/jupyter lab` and pick the kernel **`psar`**. Each notebook opens with a
short header (purpose, inputs, outputs, runtime) and ends with a "Key results" cell. `make help` lists one target per
notebook.

## Finding your way around

| If you want to… | Look at |
|---|---|
| see the grant analysis | [`grant_witness/`](grant_witness/): `03_eda` → `04_modeling` → `05_evaluation` → `06_robustness` |
| see the dataset analysis | [`data_rescue_project/`](data_rescue_project/): `06_01_modeling_broad`, `06_02_modeling_sa`, `07_evaluation`, `08_pulearning`, `09_robustness` |
| use the shared code (data loading, features, models, evaluation) | [`src/psar/`](src/psar/) |
| get the result tables and figures | [`results/`](results/) (CSV per table, PNG per figure) |
| know how the data.gov data were collected and cleaned | [`docs/DATA_CREATION.md`](docs/DATA_CREATION.md), crawler in [`scripts/fetch_datagov_catalog.py`](scripts/fetch_datagov_catalog.py) |
| understand every data file | [`docs/DATA.md`](docs/DATA.md) |
| run or change the pipeline (layout, runtimes, flags, version pins) | [`docs/PIPELINE.md`](docs/PIPELINE.md) |
| know why something was done this way | [`docs/DECISIONS.md`](docs/DECISIONS.md) |

## Data and license

The code is released under the [MIT License](LICENSE). The data and results this project produces (the dataset pools
and labels in `data_rescue_project/00_data/snapshots/`, the tables in `results/` and the figures) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both are copyright (c) 2026 Maja Murawka and the University
of Amsterdam. CC BY covers our own contribution; third-party content in these files keeps its sources' terms:

| Source | Used for | Terms |
|---|---|---|
| [Data.gov](https://data.gov) catalog API (crawled 19 Dec 2026) | dataset pools and candidates | U.S. federal data is "offered free and without restriction"; attribution requested ("Data retrieved from Data.gov"). Non-federal records (about 17% of the unlabeled pool) carry their own per-record licence. Note, contact us for the crawl. We are trying to upload to Zenodo but there seems to be issues. |
| [Data Rescue Project](https://portal.datarescueproject.org/) portal | the list of rescued datasets | No data licence stated; please credit the Data Rescue Project. |
| [DataCite](https://api.datacite.org) REST API | DOI metadata of rescued datasets | DataCite claims no ownership of the metadata. |
| [Harvard Library Innovation Lab Data.gov archive](https://source.coop/harvard-lil/gov-data) | matching rescued datasets (no files included) | No data licence stated. |
| [Grant Witness](https://grantwitness.org) | grant terminations | CC0; please cite Ross, N., Delaney, S., Scott, E. R., Shan, M., & Mairson, E. (2026). *Federal Grant Terminations under the Trump Administration, 2025–Present* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.23577373 |
| PEN America and New York Times word lists ([`general/data/`](general/data/)) | keyword features | Terms from the cited articles; sources are linked in each file. |
| [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | sentence embeddings | Apache 2.0; cite Nussbaum et al. (2024), arXiv:2402.01613. |

If you use this code or data, please cite the paper.

## History

This repository grew out of the analysis of Maja's MSc Thesis (Spring 2026). Using Claude, we kept its
approach and reworked the data and code to make the result more reproducible: a recorded crawl of data.gov, a corrected
grant sample, and a shared, tested package. The February analysis can still be re-run
(`make drp SNAPSHOT=2026-02`). [`docs/RESULTS.md`](docs/RESULTS.md#appendix-b-the-february-2026-analysis) compares
the two, and [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md#part-2-problems-found-in-the-february-2026-analysis) lists
what we changed and why.
