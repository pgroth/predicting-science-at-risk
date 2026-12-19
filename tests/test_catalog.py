"""Snapshot build helpers (``psar.catalog``) and the DRP agency key (``psar.drp.agency_key``): relocation of the frozen
positives, near-dedup order independence, EO 14168 notice stripping, same-agency sampling per agency, CV-based
family selection, and the pool-file guarantees (no bookkeeping / label-only columns)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from psar import catalog as C
from psar import drp, paths
from psar.evaluation import best_family

NEW = "2026-12"


# ----------------------------------------------------------------------------- agency key
def _frame(rows):
    cols = ["publisher", "org_name", "identifier", "dcat_landing_page", "dcat_bureau_code"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


HHS = "U.S. Department of Health & Human Services"


def test_agency_key_merges_cdc_fragments():
    df = _frame([
        ("Centers for Disease Control and Prevention", HHS, "x1", "", ["009:20"]),
        ("aso7@cdc.gov", HHS, "https://data.cdc.gov/api/views/abcd-1234", "", ["009:00"]),
        ("National Center for Health Statistics (NCHS)", HHS, "nchs-1", "", []),
        ("GLENN DOYLE", HHS, "y", "", ["009:20"]),                                 # person, CDC bureau code
        ("SFranco", HHS, "https://data.cdc.gov/api/views/m4es-3af4", "", ["009:00"]),  # person, data.cdc.gov
        ("Office of Enterprise Data and Analytics (OEDA)", HHS, "https://data.cms.gov/x", "", ["009:38"]),
    ])
    key = drp.agency_key(df)
    assert (key.iloc[:5] == drp.CDC).all()
    assert key.iloc[5] == "Office of Enterprise Data and Analytics"
    assert drp.is_cdc(df).tolist() == [True] * 5 + [False]


def test_agency_key_other_agencies_and_normalisation():
    df = _frame([
        ("FEMA/RESILIENCE/FIMA", "Department of Homeland Security", "a", "", ["024:070"]),
        ("FEMA/Response and Recovery/Recovery Directorate", "Department of Homeland Security", "b", "", []),
        ("Unspecified", "Department of Homeland Security", "c", "", ["024:070"]),
        ("CNCS, Office of Research and Evaluation", "AmeriCorps", "d", "", []),
        ("David Sherman", "AmeriCorps", "e", "", ["485:00"]),
        ("SEDAC", "National Aeronautics and Space Administration", "f", "", ["026:00"]),
        ("Bureau of Transportation Statistics (BTS)", "Department of Transportation", "g", "", ["010:25"]),
        ("Bureau of Transportation Statistics", "Department of Transportation", "h", "", ["021:00"]),
        ("HHS/ASPA", HHS, "i", "", ["009:00"]),
        ("Department of Veterans Affairs", "Department of Veterans Affairs", "j", "", ["029:25"]),
        ("California Department of Conservation (CDC)", "State of California", "k", "https://x.ca.gov", []),
    ])
    key = drp.agency_key(df).tolist()
    assert key[:3] == ["Federal Emergency Management Agency"] * 3
    assert key[3:5] == ["AmeriCorps"] * 2
    assert key[5] == "National Aeronautics and Space Administration"
    assert key[6] == key[7] == "Bureau of Transportation Statistics"
    assert key[8] == "HHS ASPA"
    assert key[9] == "Department of Veterans Affairs"      # bureau codes are not used in general
    assert key[10] != drp.CDC                             # CDC rules apply to HHS records only


def test_agency_key_paper_pools():
    """On the paper pools the agency key keeps CDC as one key, like the paper's publisher string."""
    for pool in ("broad", "sa"):
        df, _, _ = drp.load_drp(pool, snapshot=paths.PAPER_SNAPSHOT)
        cdc_string = df["publisher"].eq(drp.CDC)
        assert (drp.is_cdc(df) | ~cdc_string).all()
        assert drp.agency_key(df).nunique() <= df["publisher"].nunique()


@pytest.mark.skipif(not drp.pool_path("sa", NEW).is_file(), reason="2026-12 pools not built yet")
def test_agency_key_defragments_2026_12():
    df, _, _ = drp.load_drp("sa", snapshot=NEW)
    key = drp.agency_key(df)
    assert key.nunique() < df["publisher"].nunique()
    cdc = drp.is_cdc(df)
    assert cdc.sum() > 900 and (key[cdc] == drp.CDC).all()


# ----------------------------------------------------------------------------- EO 14168 notices
def test_strip_agency_boilerplate():
    s = pd.Series([
        "Rates are suppressed.\n\nUpdated on April 28, 2025, to comply with the President\u2019s Executive Order 14168.",
        "A. Updated on 3/31/2025 to comply with the President's Executive Order 14168. B.",
        "dual target tests (HD214680 = 8 Lac, HD214168 = 10 Lac)",
        "Revised per Executive Order 14168 guidance. Rest.",
        None,
    ])
    out = C.strip_agency_boilerplate(s)
    assert out.iloc[0] == "Rates are suppressed."
    assert out.iloc[1] == "A. B."
    assert out.iloc[2] == s.iloc[2]
    assert out.iloc[3] == "Rest."
    assert pd.isna(out.iloc[4])
    pd.testing.assert_series_equal(C.strip_agency_boilerplate(out), out)    # idempotent
    df, changed = C.strip_boilerplate_frame(pd.DataFrame({"title": ["t"] * 5, "description": s}))
    assert changed.tolist() == [True, True, False, True, False]


# ----------------------------------------------------------------------------- relocation
def _cat():
    return pd.DataFrame({
        "identifier": ["id-1", "id-2", "id-3", "id-9", "other-7"],
        "slug": ["s-a", "s-b", "s-c", "s-d", "s-e"],
        "org_name": ["Org A", "Org A", "Org A", "Org A", "Org B"],
        "title_norm": ["alpha", "beta", "gamma", "delta", "epsilon"],
        "publisher": ["P"] * 5,
    })


def _pos():
    return pd.DataFrame({
        "identifier": ["id-1", "old-2", "id-3", "old-4", "old-5"],
        # positive 1 has the slug of the record that positive 2 (by identifier) should NOT get first
        "slug": ["x-1", "s-c", "x-3", "x-4", "x-5"],
        "org_name": ["Org A", "Org A", "Org A", "Org A", "Org A"],
        "title_norm": ["alpha", "zzz", "gamma", "delta", "epsilon"],
        "title": ["Alpha", "Zzz", "Gamma", "Delta", "Epsilon"],
        "publisher": ["P"] * 5,
    })


def test_relocate_keys_run_over_all_positives_first():
    new, rep = C.relocate_positives(_pos(), _cat())
    k = dict(zip(rep["old_identifier"], rep["match_key"]))
    # id-3 is matched by identifier although positive "old-2" (earlier in the list) carries its slug
    assert k["id-3"] == "identifier" and k["id-1"] == "identifier"
    assert k["old-4"] == "title_norm"
    # "epsilon" exists only under Org B: not a relocation
    assert k["old-5"] == "title_other_org" and "Org B" in rep.set_index("old_identifier").at["old-5", "not_found_reason"]
    assert k["old-2"] == "not_found"
    assert set(new["slug"]) == {"s-a", "s-c", "s-d"} and new["slug"].is_unique
    assert set(C.RELOCATION_COLS) <= set(new.columns)


def test_relocate_is_order_independent():
    pos = _pos()
    a = C.relocate_positives(pos, _cat())[1].set_index("old_identifier")[["match_key", "new_slug"]]
    b = C.relocate_positives(pos.iloc[::-1], _cat())[1].set_index("old_identifier")[["match_key", "new_slug"]]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


# ----------------------------------------------------------------------------- near-dedup
def test_topical_dedup_does_not_depend_on_input_order():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(6):
        for j in range(8):
            # pairs of equal-length near-duplicate descriptions: ties in desc_len
            base = f"topic {t} survey of water quality stations sampling program annual report"
            rows.append({"slug": f"t{t}-{j:02d}", "title_topic": f"topic {t}",
                         "description": base + (" extra words here" if j % 2 else " other words here")})
    df = pd.DataFrame(rows)
    a = C.topical_dedup(df, n_jobs=1, n_chunks=3)["slug"].tolist()
    b = C.topical_dedup(df.sample(frac=1, random_state=int(rng.integers(1000))), n_jobs=1, n_chunks=3)["slug"].tolist()
    assert a == b


# ----------------------------------------------------------------------------- same-agency sampling
def test_sample_sa_by_agency_key():
    pos = pd.DataFrame({"agency": ["A"] * 4 + ["B"] * 2, "publisher": ["a1", "a2", "a3", "a4", "b", "b"]})
    cands = pd.DataFrame({"agency": ["A"] * 10 + ["B"] * 1 + ["C"] * 5, "publisher": [f"x{i}" for i in range(16)]})
    neg, info = C.sample_sa(cands, pos, key="agency")
    assert info["key"] == "agency" and info["phase1_distribution_matched"] == 5
    assert set(neg["agency"]) <= {"A", "B"} and len(neg) == 6
    # by raw publisher string nothing matches
    with pytest.raises(ValueError):
        C.sample_sa(cands, pos, key="publisher")


# ----------------------------------------------------------------------------- model selection
def test_best_family_uses_cv_not_test():
    cmp = pd.DataFrame({"model": ["A", "B", "C"], "condition": ["X"] * 3,
                        "cv_aucpr": ["0.9000 ± 0.0100", "0.9500 ± 0.0100", "0.9400 ± 0.0100"],
                        "test_aucpr": [0.99, 0.90, 0.95]})
    assert best_family(cmp, "X").model == "B"
    assert best_family(cmp).model == "B"


# ----------------------------------------------------------------------------- pool files
def _manifest():
    p = paths.snapshot_dir(NEW) / "MANIFEST.json"
    return json.loads(p.read_text()) if p.is_file() else {}


@pytest.mark.skipif(_manifest().get("pool_schema_version", 1) < C.POOL_SCHEMA_VERSION,
                    reason="2026-12 pools built before pool schema 2 (rebuild with `make drp-snapshot`)")
@pytest.mark.parametrize("pool", ["broad", "sa"])
def test_pool_has_no_bookkeeping_or_label_only_columns(pool):
    df = pd.read_parquet(drp.pool_path(pool, NEW))
    assert not set(C.POOL_BOOKKEEPING_COLS) & set(df.columns)
    assert C.label_only_columns(df) == []
    assert not df["all_text"].str.contains("Executive Order 14168", regex=False).any()


@pytest.mark.skipif(_manifest().get("pool_schema_version", 1) < C.POOL_SCHEMA_VERSION,
                    reason="2026-12 pools built before pool schema 2 (rebuild with `make drp-snapshot`)")
def test_manifest_records_environment_and_clean_code():
    m = _manifest()
    assert m["runtime"]["python"] and m["runtime"]["platform"]
    for pkg in ("scikit-learn", "xgboost", "lightgbm", "sentence-transformers", "torch", "duckdb"):
        assert pkg in m["package_versions"]
    assert m["git"]["commit"] and m["git"]["code_dirty"] is False
    assert "text_cleaning" in m and m["sampling"]["same_agency"]["key"] == "agency"


def test_label_only_columns_detects_bookkeeping():
    df = pd.DataFrame({"label": [1, 1, 0, 0], "x": [1, 2, 3, 4], "old_slug": ["a", "b", None, None],
                       "empty": ["", "", "", ""]})
    assert C.label_only_columns(df) == ["old_slug"]


def test_code_state_reports_commit():
    st = C.code_state()
    assert set(st) == {"commit", "dirty", "dirty_files"}
    assert isinstance(st["dirty_files"], list)
