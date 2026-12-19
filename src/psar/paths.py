"""Repository paths.

All notebooks and scripts locate data, configuration and outputs through this module, so they run
from any working directory (no ``sys.path`` hacks, no Colab/Drive paths).

The repository root is found from the package location (``src/psar/paths.py`` -> two levels up).
Set the environment variable ``PSAR_ROOT`` to override it (e.g. for a non-editable install).
"""
from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("PSAR_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for cand in [here.parents[2], *here.parents]:
        if (cand / "grant_witness").is_dir() and (cand / "data_rescue_project").is_dir():
            return cand
    for cand in [Path.cwd(), *Path.cwd().parents]:
        if (cand / "grant_witness").is_dir() and (cand / "data_rescue_project").is_dir():
            return cand
    raise RuntimeError("Cannot locate the repository root; set PSAR_ROOT.")


ROOT: Path = _find_root()
"""Repository root."""
GW_DATA: Path = ROOT / "grant_witness" / "00_data"
"""Grant Witness committed data (raw CSVs, ``01_*.csv``, ``02_*_nomic.parquet``)."""
DRP_DATA: Path = ROOT / "data_rescue_project" / "00_data"
"""Data Rescue Project committed data (``05_broad_nb.parquet``, ``05_sa.parquet``, tracker CSV, ...)."""
GENERAL_DATA: Path = ROOT / "general" / "data"
"""Shared inputs (keyword lists ``banned_words*.txt``)."""
CONFIG: Path = ROOT / "config"
"""Stored Optuna best hyperparameters (``*_optuna_best_params.json``)."""
RESULTS: Path = ROOT / "results"
"""Committed result tables (``results/<study>/<name>.csv``)."""
FIGURES: Path = RESULTS / "figures"
"""Generated figures (``results/figures/<name>.png``; gitignored)."""

STUDIES = {"grant_witness": "grant_witness", "gw": "grant_witness",
           "data_rescue_project": "data_rescue_project", "drp": "data_rescue_project"}
"""Accepted study names / aliases for :func:`results_dir`."""


def results_dir(study: str) -> Path:
    """Return ``results/<study>/`` (created if missing).

    ``study`` is ``"grant_witness"`` or ``"data_rescue_project"`` (aliases ``"gw"`` / ``"drp"``);
    any other name is used verbatim as a sub-folder of ``results/``.
    """
    d = RESULTS / STUDIES.get(study, study)
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir() -> Path:
    """Return ``results/figures/`` (created if missing)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES
