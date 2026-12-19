"""Static checks of the notebooks (nothing is executed).

* every notebook is valid nbformat 4 and uses the ``psar`` kernel;
* executed analysis notebooks were run top to bottom, contain no error outputs and no machine-specific
  paths (``/Users/``, ``/var/folders``);
* upstream notebooks (not executed by default: network / GPU / manual inputs) are syntactically valid Python.
"""
from __future__ import annotations

import ast

import nbformat
import pytest
from IPython.core.inputtransformer2 import TransformerManager

from psar.paths import ROOT

EXECUTED = [
    "grant_witness/03_eda.ipynb",
    "grant_witness/04_modeling.ipynb",
    "grant_witness/05_evaluation.ipynb",
    "grant_witness/06_robustness.ipynb",
    "grant_witness/07_original_sample_check.ipynb",
    "data_rescue_project/06_01_modeling_broad.ipynb",
    "data_rescue_project/06_02_modeling_sa.ipynb",
    "data_rescue_project/07_evaluation.ipynb",
    "data_rescue_project/08_pulearning.ipynb",
    "data_rescue_project/09_robustness.ipynb",
]
# Snapshot build notebooks (2026-12 data build; executed once by `make drp-snapshot`, slow and needs the local
# crawl database). Checked like the executed notebooks once they exist.
SNAPSHOT_BUILD = [rel for rel in ("data_rescue_project/05a_catalog_snapshot.ipynb",
                                  "data_rescue_project/05b_snapshot_pools.ipynb") if (ROOT / rel).is_file()]
EXECUTED += SNAPSHOT_BUILD
UPSTREAM = [
    "grant_witness/01_data_prep.ipynb",
    "grant_witness/02_embeddings.ipynb",
    "data_rescue_project/01_data_prep_drp.ipynb",
    "data_rescue_project/02_eda_dgm_dgf.ipynb",
    "data_rescue_project/03_deduplication.ipynb",
    "data_rescue_project/04_embeddings.ipynb",
    "data_rescue_project/05_negativeclass.ipynb",
]
ALL = sorted(p.relative_to(ROOT).as_posix()
             for d in ("grant_witness", "data_rescue_project") for p in (ROOT / d).glob("*.ipynb"))
FORBIDDEN = ["/Users/", "/var/folders"]


def _read(rel):
    return nbformat.read(ROOT / rel, as_version=4)


def _code_cells(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


def test_notebook_lists_are_complete():
    assert sorted(EXECUTED + UPSTREAM) == ALL


@pytest.mark.parametrize("rel", ALL)
def test_valid_nbformat_and_kernel(rel):
    nb = _read(rel)
    nbformat.validate(nb)
    assert nb.nbformat == 4
    assert nb.metadata.get("kernelspec", {}).get("name") == "psar"
    assert nb.cells and nb.cells[0].cell_type == "markdown", "first cell should be the header"


@pytest.mark.parametrize("rel", EXECUTED)
def test_executed_without_errors(rel):
    nb = _read(rel)
    for i, c in enumerate(_code_cells(nb)):
        for o in c.get("outputs", []):
            assert o.output_type != "error", f"{rel}: code cell {i} has an error output ({o.get('ename')})"
            if o.output_type == "stream":
                assert "Traceback (most recent call last)" not in o.text, f"{rel}: traceback in cell {i}"


@pytest.mark.parametrize("rel", EXECUTED)
def test_executed_in_order(rel):
    counts = [c.get("execution_count") for c in _code_cells(_read(rel)) if c.source.strip()]
    assert all(counts), f"{rel}: some code cells were not executed"
    assert counts == list(range(counts[0], counts[0] + len(counts))), f"{rel}: not run top to bottom: {counts}"


@pytest.mark.parametrize("rel", EXECUTED)
def test_no_machine_specific_paths(rel):
    raw = (ROOT / rel).read_text(encoding="utf-8")
    for s in FORBIDDEN:
        i = raw.find(s)
        found = i >= 0
        assert not found, f"{rel} contains {s!r}: ...{raw[max(i - 60, 0):i + 100]!r}..."


@pytest.mark.parametrize("rel", UPSTREAM)
def test_upstream_cells_parse(rel):
    tm = TransformerManager()
    for i, c in enumerate(_code_cells(_read(rel))):
        src = tm.transform_cell(c.source)  # turns %magics / !shell lines into plain Python
        try:
            ast.parse(src)
        except SyntaxError as e:  # pragma: no cover - reported as a test failure
            pytest.fail(f"{rel}: code cell {i} does not parse: {e}")


@pytest.mark.parametrize("rel", UPSTREAM)
def test_upstream_no_machine_specific_paths(rel):
    nb = _read(rel)
    for c in nb.cells:
        for s in FORBIDDEN + ["/content/drive", "google.colab"]:
            assert s not in c.source, f"{rel}: source contains {s!r}"
