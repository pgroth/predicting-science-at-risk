"""Result tables: every table that feeds the paper is written to ``results/<study>/<name>.csv``.

DRP tables are routed by data snapshot (:func:`psar.paths.drp_results_dir`): ``results/data_rescue_project/``
for the default snapshot ``2026-12`` and ``results/data_rescue_project_2026-02/`` for the paper snapshot.
``snapshot=None`` means the active snapshot (``PSAR_DRP_SNAPSHOT``).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import results_dir


def table_path(study: str, name: str, snapshot: str | None = None) -> Path:
    """Path of ``results/<study>/<name>.csv`` (``.csv`` appended if missing; DRP routed by ``snapshot``)."""
    return results_dir(study, snapshot) / (name if name.endswith(".csv") else f"{name}.csv")


def save_table(df: pd.DataFrame, study: str, name: str, index: bool = False, float_format: str | None = None,
               snapshot: str | None = None) -> Path:
    """Write ``df`` to ``results/<study>/<name>.csv`` and return the path.

    ``study``: ``"grant_witness"`` / ``"data_rescue_project"`` (aliases ``"gw"`` / ``"drp"``).
    DRP tables go to the folder of ``snapshot`` (default: the active snapshot).
    """
    p = table_path(study, name, snapshot)
    df.to_csv(p, index=index, float_format=float_format)
    return p


def load_table(study: str, name: str, snapshot: str | None = None, **read_csv_kwargs) -> pd.DataFrame:
    """Read ``results/<study>/<name>.csv`` (DRP: of ``snapshot``, default the active snapshot)."""
    return pd.read_csv(table_path(study, name, snapshot), **read_csv_kwargs)
