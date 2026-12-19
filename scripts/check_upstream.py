"""Static check of the upstream (not executed) notebooks.

The upstream notebooks need network access, a GPU, an LLM or manual downloads, so they are not run by
``make gw`` / ``make drp``. This script checks that they are at least well formed, without executing anything:

* the file is a valid notebook (``nbformat.validate``);
* every code cell compiles as Python 3 (IPython magics such as ``%pip`` or ``!ls`` are first translated by
  IPython's input transformer, exactly as Jupyter does before running a cell);
* the notebook does not still contain Colab / Google Drive paths.

Usage (from the repository root)::

    .venv/bin/python scripts/check_upstream.py          # upstream notebooks only (= make upstream-check)
    .venv/bin/python scripts/check_upstream.py --all    # every notebook in grant_witness/ and data_rescue_project/

Exit status is 1 if any notebook fails.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import nbformat
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]

UPSTREAM = [
    "grant_witness/01_data_prep.ipynb",
    "grant_witness/02_embeddings.ipynb",
    "data_rescue_project/01_data_prep_drp.ipynb",
    "data_rescue_project/02_eda_dgm_dgf.ipynb",
    "data_rescue_project/03_deduplication.ipynb",
    "data_rescue_project/04_embeddings.ipynb",
    "data_rescue_project/05_negativeclass.ipynb",
]
FORBIDDEN = ["google.colab", "/content/drive", "drive.mount("]

_tm = TransformerManager()


def check_notebook(path: Path) -> list[str]:
    """Return a list of problems (empty if the notebook passes)."""
    problems: list[str] = []
    try:
        nb = nbformat.read(path, as_version=4)
    except Exception as e:  # noqa: BLE001 - report any read error
        return [f"cannot read: {e}"]
    try:
        nbformat.validate(nb)
    except nbformat.ValidationError as e:
        problems.append(f"nbformat validation: {e.message}")
    n_code = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        n_code += 1
        src = cell.source
        for pat in FORBIDDEN:
            if pat in src:
                problems.append(f"cell {i}: contains '{pat}'")
        try:
            py = _tm.transform_cell(src)
            ast.parse(py, filename=f"{path.name}[cell {i}]")
            compile(py, f"{path.name}[cell {i}]", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
        except SyntaxError as e:
            problems.append(f"cell {i}, line {e.lineno}: SyntaxError: {e.msg}")
    if n_code == 0:
        problems.append("no code cells")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="check every notebook, not only the upstream ones")
    args = ap.parse_args(argv)
    if args.all:
        paths = sorted([*ROOT.glob("grant_witness/*.ipynb"), *ROOT.glob("data_rescue_project/*.ipynb")])
    else:
        paths = [ROOT / p for p in UPSTREAM]
    n_fail = 0
    for p in paths:
        rel = p.relative_to(ROOT)
        if not p.exists():
            print(f"FAIL  {rel}: file missing")
            n_fail += 1
            continue
        probs = check_notebook(p)
        nb = nbformat.read(p, as_version=4)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        if probs:
            n_fail += 1
            print(f"FAIL  {rel} ({n_code} code cells)")
            for pr in probs:
                print(f"        {pr}")
        else:
            print(f"ok    {rel} ({n_code} code cells)")
    print(f"\n{len(paths) - n_fail}/{len(paths)} notebooks passed (static check only; nothing was executed).")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
