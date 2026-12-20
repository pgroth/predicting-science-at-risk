# Reproduce the offline results of "Predicting science at risk".
# Run from the repository root. `make` (or `make help`) lists the targets.
#
# Notebooks are executed in place, so the committed notebooks carry fresh outputs, and they write
# results/<study>/*.csv and results/figures/*.png. Runtimes are for a 10-core laptop CPU.
#
# DRP data snapshot: SNAPSHOT=2026-12 (default; the Dec 2026 re-crawl) or SNAPSHOT=2026-02 (the paper data).
# It is passed to the notebooks as PSAR_DRP_SNAPSHOT and selects the input pools and the output folders
# (results/data_rescue_project/ for 2026-12, results/data_rescue_project_2026-02/ for 2026-02).
# Example: `make drp SNAPSHOT=2026-02` re-runs the paper analyses.
#
# The committed DRP notebooks carry the outputs of the default snapshot (2026-12). For any other SNAPSHOT the DRP
# notebooks are executed into scratch copies in build/notebooks/<SNAPSHOT>/ (gitignored), so the committed notebooks
# are not overwritten; their result tables still go to results/data_rescue_project_<SNAPSHOT>/ (for 2026-02 they
# must come out byte-identical). INPLACE=1 executes in place anyway (then restore the notebooks with git).

PY      ?= .venv/bin/python
JUPYTER ?= .venv/bin/jupyter
KERNEL  ?= psar
SNAPSHOT ?= 2026-12
CRAWL_ARGS ?=
INPLACE ?=
TUNE_TRIALS ?=
# Optuna trials per family x condition when 06_01 / 06_02 re-tune on a re-crawled snapshot: default 15
# (psar.models.DEFAULT_TUNE_TRIALS); TUNE_TRIALS=30 reproduces the setting of the pool-schema 1-3 searches.
DRP_ENV  = PSAR_DRP_SNAPSHOT=$(SNAPSHOT)$(if $(TUNE_TRIALS), PSAR_TUNE_TRIALS=$(TUNE_TRIALS))
NBRUN    = $(JUPYTER) nbconvert --to notebook --execute \
           --ExecutePreprocessor.kernel_name=$(KERNEL) --ExecutePreprocessor.timeout=-1
NBEXEC   = $(NBRUN) --inplace
ifeq ($(SNAPSHOT)$(INPLACE),2026-12)
DRP_NBEXEC = $(NBEXEC)
else ifeq ($(INPLACE),1)
DRP_NBEXEC = $(NBEXEC)
else
DRP_NBEXEC = $(NBRUN) --output-dir=build/notebooks/$(SNAPSHOT)
endif

GW_NOTEBOOKS = \
	grant_witness/03_eda.ipynb \
	grant_witness/04_modeling.ipynb \
	grant_witness/05_evaluation.ipynb \
	grant_witness/06_robustness.ipynb \
	grant_witness/07_original_sample_check.ipynb

DRP_NOTEBOOKS = \
	data_rescue_project/06_01_modeling_broad.ipynb \
	data_rescue_project/06_02_modeling_sa.ipynb \
	data_rescue_project/07_evaluation.ipynb \
	data_rescue_project/08_pulearning.ipynb \
	data_rescue_project/09_robustness.ipynb

DRP_SNAPSHOT_NOTEBOOKS = \
	data_rescue_project/05a_catalog_snapshot.ipynb \
	data_rescue_project/05b_snapshot_pools.ipynb

.DEFAULT_GOAL := help
.PHONY: help env gw drp robustness tables snapshot-comparison test upstream-check clean-results all crawl drp-snapshot \
        gw-eda gw-modeling gw-evaluation gw-robustness gw-original-sample \
        drp-broad drp-sa drp-evaluation drp-pu drp-robustness

help:
	@echo "Targets (runtimes on a 10-core laptop CPU):"
	@echo "  make env             create .venv (Python 3.12) from requirements.txt, register Jupyter kernel 'psar'  (~2 min)"
	@echo "  make gw              execute grant_witness 03,04,05,06,07 in order                      (~1.5 h)"
	@echo "                         03 eda ~1 min, 04 modeling 45-60 min, 05 evaluation <1 min,"
	@echo "                         06 robustness ~10 min, 07 original-sample check 20-25 min"
	@echo "  make drp             execute data_rescue_project 06_01,06_02,07,08,09 in order on SNAPSHOT  (~2.5 h / ~1.5 h)"
	@echo "                         2026-12: 06_01 and 06_02 ~1 h each (stored re-tuned parameters; if"
	@echo "                         config/drp_*_2026-12.json is missing they re-run Optuna: 15 trials by default, about half"
	@echo "                         the 5-7 h of the earlier 30-trial searches; TUNE_TRIALS=30 for those), 07 <1 min, 08 PU FULL ~30 min,"
	@echo "                         09 ~2 min.  2026-02: 06_01 ~55 min, 06_02 15-70 min, 07 <1 min,"
	@echo "                         08 ~3 min (SMOKE mode unless 05_nondrp.parquet is present), 09 ~5 min"
	@echo "  make robustness      execute only grant_witness/06 and data_rescue_project/09            (~15 min; needs 04's outputs)"
	@echo "  make crawl           crawl the data.gov catalogue into data_rescue_project/00_data/datagov_catalog.duckdb"
	@echo "                         (scripts/fetch_datagov_catalog.py, 2 passes, ~35 min, network; CRAWL_ARGS=... to pass options)"
	@echo "  make drp-snapshot    build the 2026-12 snapshot pools: execute data_rescue_project/05a then 05b  (~10 min)"
	@echo "                         (needs the crawl database, torch + sentence-transformers and a model download;"
	@echo "                         writes data_rescue_project/00_data/snapshots/2026-12/; see docs/DATA_CREATION.md)"
	@echo "  make tables          snapshot-comparison, then the paper's Word + Markdown tables in results/tables/"
	@echo "                         (paper tables always use the 2026-02 results)                     (~15 s)"
	@echo "  make snapshot-comparison  write results/data_rescue_project/snapshot_comparison.csv (2026-02 vs 2026-12)"
	@echo "  make test            run the test suite (pytest -q)"
	@echo "  make upstream-check  static check of the upstream notebooks (parse + compile, no execution)  (~5 s)"
	@echo "  make clean-results   delete results/tables/ and *_SMOKE outputs (committed CSVs are kept)"
	@echo "  make all             gw + drp + tables + test                                         (~4.5 h)"
	@echo ""
	@echo "Single notebooks (the names used in the notebook headers):"
	@echo "  gw-eda gw-modeling gw-evaluation gw-robustness gw-original-sample"
	@echo "  drp-broad drp-sa drp-evaluation drp-pu drp-robustness"
	@echo ""
	@echo "Variables: PY=$(PY)  JUPYTER=$(JUPYTER)  KERNEL=$(KERNEL)  SNAPSHOT=$(SNAPSHOT)  TUNE_TRIALS=$(TUNE_TRIALS)"
	@echo "  TUNE_TRIALS sets the Optuna trials per family x condition of a 2026-12 re-tune (env PSAR_TUNE_TRIALS;"
	@echo "  default 15, psar.models.DEFAULT_TUNE_TRIALS; TUNE_TRIALS=30 = the earlier setting). 2026-02 ignores it."
	@echo "  SNAPSHOT selects the DRP data snapshot for drp, robustness and drp-* targets: 2026-12 (default) or 2026-02 (paper)"
	@echo "  For SNAPSHOT != 2026-12 the DRP notebooks run on scratch copies in build/notebooks/SNAPSHOT/ (the committed"
	@echo "  notebooks keep their 2026-12 outputs); INPLACE=1 executes in place instead."

# requirements.txt holds the exact pins and ends with "-e ." (installs the psar package, editable).
env:
	uv venv .venv --python 3.12 --allow-existing
	uv pip install --python $(PY) -r requirements.txt
	$(PY) -m ipykernel install --user --name $(KERNEL) --display-name "Python 3.12 (psar)"

gw:
	@for nb in $(GW_NOTEBOOKS); do \
		echo ">>> executing $$nb"; \
		$(NBEXEC) $$nb || exit 1; \
	done

drp:
	@for nb in $(DRP_NOTEBOOKS); do \
		echo ">>> executing $$nb (DRP snapshot $(SNAPSHOT); $(if $(findstring output-dir,$(DRP_NBEXEC)),copy in build/notebooks/$(SNAPSHOT)/,in place))"; \
		$(DRP_ENV) $(DRP_NBEXEC) $$nb || exit 1; \
	done

robustness:
	$(NBEXEC) grant_witness/06_robustness.ipynb
	$(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/09_robustness.ipynb

crawl:
	$(PY) scripts/fetch_datagov_catalog.py $(CRAWL_ARGS)

drp-snapshot:
	@for nb in $(DRP_SNAPSHOT_NOTEBOOKS); do \
		echo ">>> executing $$nb"; \
		PSAR_DRP_SNAPSHOT=2026-12 $(NBEXEC) $$nb || exit 1; \
	done

# One target per analysis notebook. gw-evaluation and gw-robustness need gw-modeling's outputs.
gw-eda:             ; $(NBEXEC) grant_witness/03_eda.ipynb
gw-modeling:        ; $(NBEXEC) grant_witness/04_modeling.ipynb
gw-evaluation:      ; $(NBEXEC) grant_witness/05_evaluation.ipynb
gw-robustness:      ; $(NBEXEC) grant_witness/06_robustness.ipynb
gw-original-sample: ; $(NBEXEC) grant_witness/07_original_sample_check.ipynb
drp-broad:          ; $(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/06_01_modeling_broad.ipynb
drp-sa:             ; $(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/06_02_modeling_sa.ipynb
drp-evaluation:     ; $(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/07_evaluation.ipynb
drp-pu:             ; $(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/08_pulearning.ipynb
drp-robustness:     ; $(DRP_ENV) $(DRP_NBEXEC) data_rescue_project/09_robustness.ipynb

tables: snapshot-comparison
	$(PY) scripts/make_tables.py

snapshot-comparison:
	$(PY) scripts/make_snapshot_comparison.py

test:
	$(PY) -m pytest -q

upstream-check:
	$(PY) scripts/check_upstream.py

clean-results:
	rm -rf results/tables
	find results -name '*_SMOKE.*' -type f -print -delete

all: gw drp tables test
