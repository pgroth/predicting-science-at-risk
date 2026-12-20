"""Snapshot build helpers (``psar.catalog``) and the DRP agency key (``psar.drp.agency_key``): relocation of the frozen
positives, near-dedup order independence, EO 14168 notice stripping, same-agency sampling per agency and per
publisher stratum, CV-based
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


def test_agency_key_single_agency_orgs_and_generic_strings():
    df = _frame([
        ("State Summaries Review Team", "Department of Veterans Affairs", "a", "", ["029:00"]),
        ("National Center for PTSD", "Department of Veterans Affairs", "b", "", []),
        ("Department of Veterans Affairs", "Department of Veterans Affairs", "c", "", ["029:25"]),
        ("U.S. EPA Office of Research and Development", "U.S. Environmental Protection Agency", "d", "", []),
        ("Bureau of Labor Statistics", "U.S. Department of Labor Bureau of Labor Statistics", "e", "", []),
        ("Bureau of Labor Statistics", "Department of Labor", "f", "", []),                 # umbrella: by string
        ("U.S. Geological Survey", "Department of the Interior", "g", "", []),              # umbrella: by string
        ("National Park Service", "Department of the Interior", "h", "", []),
        ("Federal Railroad Administration", "Federal Geographic Data Committee", "i", "", []),  # aggregator
        ("U.S. Geological Survey", "State of Oregon", "j", "", []),                          # non-federal org
        ("Office of the Secretary", "US International Trade Commission", "k", "", []),
        ("Office of the Secretary", "Department of Education", "l", "", []),
        ("Office of the Secretary", "District of Columbia", "m", "", []),
    ])
    df["org_type"] = ["Federal Government"] * 9 + ["State Government", "Federal Government", "Federal Government",
                                                    "City Government"]
    key = drp.agency_key(df).tolist()
    assert key[:3] == ["Department of Veterans Affairs"] * 3
    assert key[3] == "U.S. Environmental Protection Agency"
    assert key[4] == key[5] == "Bureau of Labor Statistics"
    assert key[6] == key[9] == "U.S. Geological Survey" and key[7] == "National Park Service"
    assert key[8] == "Federal Railroad Administration"
    assert key[10] == "US International Trade Commission"
    assert key[11] == "Office of the Secretary (Department of Education)"
    assert key[12] == "Office of the Secretary (District of Columbia)"
    assert drp.publisher_stratum(df.assign(publisher=["HHS/ASPA", "HHS ASPA", "NCHS (NCHS)", "", None] + [""] * 8)
                                 ).tolist()[:5] == ["hhs aspa", "hhs aspa", "nchs", "(none)", "(none)"]


def test_agency_key_paper_pools():
    """On the paper pools the agency key keeps CDC as one key, like the paper's publisher string."""
    for pool in ("broad", "sa"):
        df, _, _ = drp.load_drp(pool, snapshot=paths.PAPER_SNAPSHOT)
        cdc_string = df["publisher"].eq(drp.CDC)
        assert (drp.is_cdc(df) | ~cdc_string).all()
        assert drp.agency_key(df).nunique() <= df["publisher"].nunique()


@pytest.mark.skipif(not drp.pool_path("sa", NEW).is_file(), reason="2026-12 pools not built yet")
def test_agency_key_defragments_2026_12():
    # broad pool: from pool schema 4 the same-agency pool has no CDC records (psar.catalog.SA_EXCLUDE_CDC)
    df, _, _ = drp.load_drp("broad", snapshot=NEW)
    key = drp.agency_key(df)
    assert key.nunique() < df["publisher"].nunique()
    cdc = drp.is_cdc(df)
    assert cdc.sum() > 600 and (key[cdc] == drp.CDC).all()   # broad: 668 CDC positives + 14 negatives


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


def test_sample_sa_stratified_matches_per_string_then_tops_up():
    pos = pd.DataFrame({"agency": ["A"] * 6 + ["B"] * 2,
                        "stratum": ["a1"] * 4 + ["a2"] * 2 + ["b"] * 2, "slug": [f"p{i}" for i in range(8)]})
    cands = pd.DataFrame({"agency": ["A"] * 1 + ["A"] * 6 + ["A"] * 3 + ["B"] * 1 + ["C"] * 5,
                          "stratum": ["a1"] + ["a2"] * 6 + ["a3"] * 3 + ["b"] + ["c"] * 5})
    cands["slug"] = [f"c{i}" for i in range(len(cands))]
    neg, info, alloc = C.sample_sa_stratified(cands, pos)
    a = alloc.set_index(["agency", "stratum"])
    # a1: 1 matched, shortfall 3 (A) -> top-up from a2 (the only stratum with positives and surplus)
    assert a.loc[("A", "a1"), "matched"] == 1 and a.loc[("A", "a2"), "matched"] == 2
    assert a.loc[("A", "a2"), "topup"] == 3 and ("A", "a3") not in a.index
    # B: 1 of 2 matched, no other B candidates -> 1 unfilled; C never sampled
    assert info["unfilled"] == 1 and info["matched"] == 4 and info["topup_strata_with_positives"] == 3
    assert len(neg) == 7 and neg["slug"].is_unique and set(neg["agency"]) == {"A", "B"}
    # once the strata with positives are exhausted, the agency's other strata are used
    neg2, info2, _ = C.sample_sa_stratified(cands[cands["stratum"] != "a2"], pos)
    assert info2["topup_other_strata"] == 3 and set(neg2["stratum"]) <= {"a1", "a3", "b"}
    # deterministic
    pd.testing.assert_frame_equal(neg, C.sample_sa_stratified(cands, pos)[0])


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
                    reason=f"2026-12 pools built before pool schema {C.POOL_SCHEMA_VERSION} (rebuild with `make drp-snapshot`)")
@pytest.mark.parametrize("pool", ["broad", "sa"])
def test_pool_has_no_bookkeeping_or_label_only_columns(pool):
    df = pd.read_parquet(drp.pool_path(pool, NEW))
    assert not set(C.POOL_BOOKKEEPING_COLS) & set(df.columns)
    assert C.label_only_columns(df) == []
    assert not df["all_text"].str.contains("Executive Order 14168", regex=False).any()


@pytest.mark.skipif(_manifest().get("pool_schema_version", 1) < C.POOL_SCHEMA_VERSION,
                    reason=f"2026-12 pools built before pool schema {C.POOL_SCHEMA_VERSION} (rebuild with `make drp-snapshot`)")
def test_manifest_records_environment_and_clean_code():
    m = _manifest()
    assert m["runtime"]["python"] and m["runtime"]["platform"]
    for pkg in ("scikit-learn", "xgboost", "lightgbm", "sentence-transformers", "torch", "duckdb"):
        assert pkg in m["package_versions"]
    assert m["git"]["commit"] and m["git"]["code_dirty"] is False
    sa = m["sampling"]["same_agency"]
    assert "text_cleaning" in m and sa["key"] == "agency / stratum"
    assert sa["sampler"] == "psar.catalog.sample_sa_stratified" and sa["n"] == sa["matched"] + sa["topup_strata_with_positives"] + sa["topup_other_strata"]


def test_label_only_columns_detects_bookkeeping():
    df = pd.DataFrame({"label": [1, 1, 0, 0], "x": [1, 2, 3, 4], "old_slug": ["a", "b", None, None],
                       "empty": ["", "", "", ""]})
    assert C.label_only_columns(df) == ["old_slug"]


def test_code_state_reports_commit():
    st = C.code_state()
    assert set(st) == {"commit", "dirty", "dirty_files"}
    assert isinstance(st["dirty_files"], list)


# ----------------------------------------------------------------------------- pool schema 4: SA pool without CDC
BROAD_2026_12_FINGERPRINT = "feb6b773dafafa041c1d41d6ef205ddb00ca5c5294e9ca6cdb80c3d1fef87c64"
"""sha256 over the non-embedding columns of the 2026-12 broad pool (pool schema 3 build, 20 Dec 2026). Schema 4 only
changes the same-agency pool, so the rebuilt broad pool must keep it (embeddings may differ in the last bits: the
embedding batches change with the SA records)."""
BROAD_2026_12_NEG_SLUGS_SHA = "2bd1189a970cf2f531613020101b4df41c72ef09707d96c9581c842374642daf"
"""sha256 of the sorted broad negative slugs (newline-joined) of the same build."""


def _fingerprint(df):
    import hashlib
    h = hashlib.sha256()
    for c in [c for c in df.columns if c not in drp.EMB_COLS]:
        h.update(c.encode())
        h.update("\x1f".join(df[c].astype(str)).encode())
    return h.hexdigest()


def test_sa_excluded_is_cdc_and_can_be_switched_off(monkeypatch):
    df = _frame([
        ("Centers for Disease Control and Prevention", HHS, "x1", "", ["009:20"]),
        ("National Center for Health Statistics (NCHS)", HHS, "ftp://ftp.cdc.gov/pub/x", "", []),
        ("Department of Veterans Affairs", "Department of Veterans Affairs", "j", "", ["029:25"]),
        ("Office of Enterprise Data and Analytics (OEDA)", HHS, "https://data.cms.gov/x", "", ["009:38"]),
    ])
    assert C.SA_EXCLUDE_CDC is True and C.POOL_SCHEMA_VERSION == 4
    assert C.sa_excluded(df).tolist() == [True, True, False, False]
    assert C.sa_excluded(df).equals(drp.is_cdc(df).rename("sa_excluded"))
    monkeypatch.setattr(C, "SA_EXCLUDE_CDC", False)
    assert not C.sa_excluded(df).any()


def test_sa_sampler_without_cdc_keeps_other_agencies_draws():
    """Excluding one agency (the CDC) before sampling leaves the other agencies' negatives unchanged: the sampler
    draws per (agency, stratum), so schema 4's non-CDC negatives are schema 3's."""
    rng = np.random.default_rng(0)
    pos = pd.DataFrame({"agency": ["CDC"] * 5 + ["A"] * 4 + ["B"] * 3,
                        "stratum": ["c1"] * 3 + ["c2"] * 2 + ["a1"] * 3 + ["a2"] + ["b"] * 3})
    cands = pd.DataFrame({"agency": rng.choice(["CDC", "A", "B"], 60), "stratum": rng.choice(["c1", "a1", "a2", "b"], 60)})
    cands["slug"] = [f"c{i}" for i in range(len(cands))]
    full, _, _ = C.sample_sa_stratified(cands, pos)
    sub, info, _ = C.sample_sa_stratified(cands[cands.agency != "CDC"], pos[pos.agency != "CDC"])
    assert set(sub.slug) == set(full.loc[full.agency != "CDC", "slug"])
    assert "CDC" not in set(sub.agency) and info["agencies_with_positives"] == 2


@pytest.mark.skipif(not drp.pool_path("broad", NEW).is_file(), reason="2026-12 pools not built yet")
def test_broad_pool_unchanged_by_schema_4():
    df = pd.read_parquet(drp.pool_path("broad", NEW))
    import hashlib
    neg = sorted(df.loc[df["label"] == 0, "slug"])
    assert hashlib.sha256("\n".join(neg).encode()).hexdigest() == BROAD_2026_12_NEG_SLUGS_SHA
    assert _fingerprint(df) == BROAD_2026_12_FINGERPRINT


@pytest.mark.skipif(_manifest().get("pool_schema_version", 1) < 4,
                    reason="2026-12 pools built before pool schema 4 (rebuild with `make drp-snapshot`)")
def test_sa_pool_has_no_cdc_and_manifest_records_exclusion():
    sa = pd.read_parquet(drp.pool_path("sa", NEW))
    broad = pd.read_parquet(drp.pool_path("broad", NEW))
    assert not drp.is_cdc(sa).any()
    ex = _manifest()["sampling"]["same_agency"]["cdc_exclusion"]
    n_cdc_pos = int(drp.is_cdc(broad[broad["label"] == 1]).sum())
    assert ex["positives_before"] == int((broad["label"] == 1).sum())
    assert ex["excluded_positives"] == n_cdc_pos > 0
    assert ex["positives_after"] == int((sa["label"] == 1).sum()) == ex["positives_before"] - n_cdc_pos
    # every remaining agency is balanced, and the positives are the broad positives without the CDC
    pos_b = broad[(broad["label"] == 1) & ~drp.is_cdc(broad)]
    assert set(sa.loc[sa["label"] == 1, "slug"]) == set(pos_b["slug"])
    counts = sa.assign(agency=drp.agency_key(sa)).groupby(["agency", "label"]).size().unstack(fill_value=0)
    assert (counts[0] == counts[1]).all()
