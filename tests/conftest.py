"""Shared fixtures for the psar test suite.

The loaders are cached per test session because several test modules use the same samples.
Run the whole suite from the repository root with ``.venv/bin/python -m pytest -q``.
"""
from __future__ import annotations

import pandas as pd
import pytest

from psar import drp, gw, paths


def pytest_configure(config):
    # The "paper" sample takes log1p of a few negative raw awards (as the original pipeline did).
    config.addinivalue_line("filterwarnings", "ignore:invalid value encountered in log1p:RuntimeWarning")


@pytest.fixture(scope="session")
def gw_full():
    """``(train, test, temporal_cols)`` of the canonical corrected GW sample."""
    return gw.load_gw("full")


@pytest.fixture(scope="session")
def gw_full_all(gw_full) -> pd.DataFrame:
    tr, te, _ = gw_full
    return pd.concat([tr, te])


@pytest.fixture(scope="session")
def gw_paper():
    """``(train, test, temporal_cols)`` of the original complete-case GW sample."""
    return gw.load_gw("paper")


# The DRP exact-reproduction tests check the paper snapshot (2026-02), whatever PSAR_DRP_SNAPSHOT says.
PAPER = paths.PAPER_SNAPSHOT


@pytest.fixture(scope="session")
def drp_broad():
    return drp.load_drp("broad", snapshot=PAPER)


@pytest.fixture(scope="session")
def drp_sa():
    return drp.load_drp("sa", snapshot=PAPER)
