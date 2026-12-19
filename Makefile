# Reproduce the offline results of "Predicting science at risk".
# Run from the repository root. `make` (or `make help`) lists the targets.
#
# Notebooks are executed in place, so the committed notebooks carry fresh outputs, and they write
# results/<study>/*.csv and results/figures/*.png. Runtimes are for a 10-core laptop CPU.

PY      ?= .venv/bin/python
JUPYTER ?= .venv/bin/jupyter
KERNEL  ?= psar
NBEXEC   = $(JUPYTER) nbconvert --to notebook --execute --inplace \
           --ExecutePreprocessor.kernel_name=$(KERNEL) --ExecutePreprocessor.timeout=-1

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

ROBUSTNESS_NOTEBOOKS = \
	grant_witness/06_robustness.ipynb \
	data_rescue_project/09_robustness.ipynb

.DEFAULT_GOAL := help
.PHONY: help env gw drp robustness tables test upstream-check clean-results all \
        gw-eda gw-modeling gw-evaluation gw-robustness gw-original-sample \
        drp-broad drp-sa drp-evaluation drp-pu drp-robustness

help:
	@echo "Targets (runtimes on a 10-core laptop CPU):"
	@echo "  make env             create .venv (Python 3.12) from requirements.txt, register Jupyter kernel 'psar'  (~2 min)"
	@echo "  make gw              execute grant_witness 03,04,05,06,07 in order                      (~1.5 h)"
	@echo "                         03 eda ~1 min, 04 modeling 45-60 min, 05 evaluation <1 min,"
	@echo "                         06 robustness ~10 min, 07 original-sample check 20-25 min"
	@echo "  make drp             execute data_rescue_project 06_01,06_02,07,08,09 in order          (~1.5 h)"
	@echo "                         06_01 broad ~55 min, 06_02 same-agency 15-70 min, 07 evaluation <1 min,"
	@echo "                         08 PU learning ~3 min (SMOKE mode unless 05_nondrp.parquet is present), 09 robustness ~5 min"
	@echo "  make robustness      execute only grant_witness/06 and data_rescue_project/09            (~15 min; needs 04's outputs)"
	@echo "  make tables          build Word + Markdown tables in results/tables/ from the results CSVs  (~10 s)"
	@echo "  make test            run the test suite (pytest -q)"
	@echo "  make upstream-check  static check of the upstream notebooks (parse + compile, no execution)  (~5 s)"
	@echo "  make clean-results   delete results/tables/ and *_SMOKE outputs (committed CSVs are kept)"
	@echo "  make all             gw + drp + tables + test                                           (~3 h)"
	@echo ""
	@echo "Single notebooks (the names used in the notebook headers):"
	@echo "  gw-eda gw-modeling gw-evaluation gw-robustness gw-original-sample"
	@echo "  drp-broad drp-sa drp-evaluation drp-pu drp-robustness"
	@echo ""
	@echo "Variables: PY=$(PY)  JUPYTER=$(JUPYTER)  KERNEL=$(KERNEL)"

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
		echo ">>> executing $$nb"; \
		$(NBEXEC) $$nb || exit 1; \
	done

robustness:
	@for nb in $(ROBUSTNESS_NOTEBOOKS); do \
		echo ">>> executing $$nb"; \
		$(NBEXEC) $$nb || exit 1; \
	done

# One target per analysis notebook. gw-evaluation and gw-robustness need gw-modeling's outputs.
gw-eda:             ; $(NBEXEC) grant_witness/03_eda.ipynb
gw-modeling:        ; $(NBEXEC) grant_witness/04_modeling.ipynb
gw-evaluation:      ; $(NBEXEC) grant_witness/05_evaluation.ipynb
gw-robustness:      ; $(NBEXEC) grant_witness/06_robustness.ipynb
gw-original-sample: ; $(NBEXEC) grant_witness/07_original_sample_check.ipynb
drp-broad:          ; $(NBEXEC) data_rescue_project/06_01_modeling_broad.ipynb
drp-sa:             ; $(NBEXEC) data_rescue_project/06_02_modeling_sa.ipynb
drp-evaluation:     ; $(NBEXEC) data_rescue_project/07_evaluation.ipynb
drp-pu:             ; $(NBEXEC) data_rescue_project/08_pulearning.ipynb
drp-robustness:     ; $(NBEXEC) data_rescue_project/09_robustness.ipynb

tables:
	$(PY) scripts/make_tables.py

test:
	$(PY) -m pytest -q

upstream-check:
	$(PY) scripts/check_upstream.py

clean-results:
	rm -rf results/tables
	find results -name '*_SMOKE.*' -type f -print -delete

all: gw drp tables test
