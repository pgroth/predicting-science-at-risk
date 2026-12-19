"""Result tables: every table that feeds the paper is written to ``results/<study>/<name>.csv``."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import results_dir


def table_path(study: str, name: str) -> Path:
    """Path of ``results/<study>/<name>.csv`` (``.csv`` appended if missing)."""
    return results_dir(study) / (name if name.endswith(".csv") else f"{name}.csv")


def save_table(df: pd.DataFrame, study: str, name: str, index: bool = False, float_format: str | None = None) -> Path:
    """Write ``df`` to ``results/<study>/<name>.csv`` and return the path.

    ``study``: ``"grant_witness"`` / ``"data_rescue_project"`` (aliases ``"gw"`` / ``"drp"``).
    """
    p = table_path(study, name)
    df.to_csv(p, index=index, float_format=float_format)
    return p


def load_table(study: str, name: str, **read_csv_kwargs) -> pd.DataFrame:
    """Read ``results/<study>/<name>.csv``."""
    return pd.read_csv(table_path(study, name), **read_csv_kwargs)
