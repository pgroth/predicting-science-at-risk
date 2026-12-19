"""Repository paths.

All notebooks and scripts locate data, configuration and outputs through this module, so they run
from any working directory (no ``sys.path`` hacks, no Colab/Drive paths).

The repository root is found from the package location (``src/psar/paths.py`` -> two levels up).
Set the environment variable ``PSAR_ROOT`` to override it (e.g. for a non-editable install).

Data Rescue Project inputs and outputs depend on the *data snapshot* (:data:`SNAPSHOTS`), selected with the
environment variable ``PSAR_DRP_SNAPSHOT`` (default ``"2026-12"``; ``"2026-02"`` = the paper data); see
:func:`snapshot_dir`, :func:`drp_results_dir` and :func:`figures_dir`. Grant Witness paths do not depend on it.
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
"""Data Rescue Project committed data: the paper snapshot ``2026-02`` (``05_broad_nb.parquet``, ``05_sa.parquet``,
...) and the shared DRP tracker CSV. Other snapshots live in ``snapshots/<id>/`` (see :func:`snapshot_dir`)."""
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

# ----------------------------------------------------------------------------- DRP data snapshots
SNAPSHOTS: tuple[str, ...] = ("2026-02", "2026-12")
"""DRP data snapshots (a snapshot id names one data build of the data.gov catalogue + modelling pools).

* ``"2026-02"``: the paper data (data.gov dump of 22-23 Feb 2026). Files in ``data_rescue_project/00_data/``
  (frozen); results in ``results/data_rescue_project_2026-02/``; figures in ``results/figures/2026-02/``.
* ``"2026-12"``: the re-crawl of 19 Dec 2026 with the corrected pool construction (default). Files in
  ``data_rescue_project/00_data/snapshots/2026-12/``; results in ``results/data_rescue_project/``; figures in
  ``results/figures/``.

Grant Witness does not depend on the snapshot.
"""
PAPER_SNAPSHOT = "2026-02"
"""Snapshot of the published paper numbers."""
DEFAULT_SNAPSHOT = "2026-12"
"""Default DRP snapshot when ``PSAR_DRP_SNAPSHOT`` is not set."""
DRP_SNAPSHOTS_DIR: Path = DRP_DATA / "snapshots"
"""Parent folder of the non-paper snapshots (``snapshots/<id>/``)."""


def _check_snapshot(snapshot: str) -> str:
    if snapshot not in SNAPSHOTS:
        raise ValueError(f"unknown DRP snapshot {snapshot!r}; expected one of {SNAPSHOTS}")
    return snapshot


DRP_SNAPSHOT: str = _check_snapshot(os.environ.get("PSAR_DRP_SNAPSHOT", DEFAULT_SNAPSHOT))
"""Active DRP snapshot: environment variable ``PSAR_DRP_SNAPSHOT`` (read at import), default ``"2026-12"``.
Change it in a running session with :func:`set_drp_snapshot`. Every function below that takes
``snapshot=None`` resolves ``None`` to the value of this attribute *at call time*."""


def set_drp_snapshot(snapshot: str) -> str:
    """Set the active DRP snapshot for this process (also exported as ``PSAR_DRP_SNAPSHOT`` so that
    subprocesses inherit it) and return it."""
    global DRP_SNAPSHOT
    DRP_SNAPSHOT = _check_snapshot(snapshot)
    os.environ["PSAR_DRP_SNAPSHOT"] = DRP_SNAPSHOT
    return DRP_SNAPSHOT


def resolve_snapshot(snapshot: str | None = None) -> str:
    """``snapshot`` if given (validated), else the active :data:`DRP_SNAPSHOT`."""
    return _check_snapshot(DRP_SNAPSHOT if snapshot is None else snapshot)


def snapshot_dir(snapshot: str | None = None) -> Path:
    """Data folder of a DRP snapshot: ``data_rescue_project/00_data/`` for ``"2026-02"``, else
    ``data_rescue_project/00_data/snapshots/<id>/`` (not created)."""
    s = resolve_snapshot(snapshot)
    return DRP_DATA if s == PAPER_SNAPSHOT else DRP_SNAPSHOTS_DIR / s


def drp_results_dir(snapshot: str | None = None, create: bool = True) -> Path:
    """DRP results folder of a snapshot: ``results/data_rescue_project/`` for the default snapshot
    (``"2026-12"``) and ``results/data_rescue_project_<id>/`` for the others (``..._2026-02`` = paper)."""
    s = resolve_snapshot(snapshot)
    d = RESULTS / ("data_rescue_project" if s == DEFAULT_SNAPSHOT else f"data_rescue_project_{s}")
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def is_drp(study: str) -> bool:
    """True for the DRP study names (``"drp"`` / ``"data_rescue_project"``)."""
    return STUDIES.get(study) == "data_rescue_project"


def results_dir(study: str, snapshot: str | None = None) -> Path:
    """Return ``results/<study>/`` (created if missing).

    ``study`` is ``"grant_witness"`` or ``"data_rescue_project"`` (aliases ``"gw"`` / ``"drp"``);
    any other name is used verbatim as a sub-folder of ``results/``. DRP is routed by snapshot
    (:func:`drp_results_dir`; ``snapshot=None`` = active snapshot); ``snapshot`` is ignored for other studies.
    """
    if is_drp(study):
        return drp_results_dir(snapshot)
    d = RESULTS / STUDIES.get(study, study)
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir(study: str | None = None, snapshot: str | None = None) -> Path:
    """Return the figures folder (created if missing).

    ``results/figures/`` for Grant Witness, for ``study=None`` and for DRP figures of the default snapshot;
    ``results/figures/<id>/`` for DRP figures of another snapshot (``results/figures/2026-02/`` = paper).
    """
    d = FIGURES
    if study is not None and is_drp(study):
        s = resolve_snapshot(snapshot)
        if s != DEFAULT_SNAPSHOT:
            d = FIGURES / s
    d.mkdir(parents=True, exist_ok=True)
    return d
