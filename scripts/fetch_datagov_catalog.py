"""Crawl the full data.gov catalogue into a DuckDB database.

Provenance of the original ``datagov_full.jsonl`` (Feb 2026), reconstructed in docs/DATA_CREATION.md:
a full cursor crawl of the new GSA data.gov catalogue search API (then catalog-beta.data.gov,
GSA/datagov-catalog around commit 2a08cd3), taken between 22 Feb 2026 ~17:00 and 23 Feb 2026 ~03:00 UTC
(514,352 records = the site's own count in that window). There is no bulk export, so this script repeats
that procedure against today's catalogue and records everything needed to describe the snapshot.

Procedure
---------
* ``GET https://catalog.data.gov/api/v1/search?per_page=1000`` with no query and no filters, following the
  ``after`` cursor until it is absent. Default (relevance) sort: with match_all every score is equal, so the
  order is popularity desc, _id desc. Do NOT sort by last_harvested_date: a record re-harvested during the
  crawl jumps behind the cursor and is silently skipped.
* There is no point-in-time snapshot, so records can move between pages while we crawl. We therefore run
  ``--passes`` (default 2) complete passes and take the union keyed on ``slug`` (unique in the catalogue DB).
  The number of slugs seen in only one pass is stored as the crawl drift.
* ``/api/v1/stats`` is recorded before and after each pass; the unique-slug count should lie close to it.
* Requests are sequential with a pause and exponential back-off (polite crawling; no API key needed).
* Every page is committed with its cursor, so an interrupted pass resumes with ``--resume``.

DuckDB layout (``data_rescue_project/00_data/datagov_catalog.duckdb`` by default; gitignored)
---------------------------------------------------------------------------------------------
crawl_runs    one row per pass: run_id, pass_no, started/finished UTC, params, stats before/after, pages, records
crawl_pages   one row per page: run_id, page_no, cursor_in, cursor_out, n_results, fetched_at, http_status
raw_records   one row per record per pass: run_id, page_no, rank, slug, fetched_at, doc (full JSON, verbatim)
datasets      VIEW: one row per slug (latest pass wins) with the flattened columns used by the pipeline
              (same names as the original 02_dgf.parquet, plus access_level, is_part_of, type, has_download)
crawl_summary VIEW: per-slug pass coverage, used for the drift report

Usage
-----
    python scripts/fetch_datagov_catalog.py                 # 2 passes into the default DB
    python scripts/fetch_datagov_catalog.py --passes 1 --max-pages 3 --db /tmp/test.duckdb   # smoke test
    python scripts/fetch_datagov_catalog.py --resume        # continue an interrupted pass
    python scripts/fetch_datagov_catalog.py --export-jsonl data_rescue_project/00_data/datagov_full.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data_rescue_project" / "00_data" / "datagov_catalog.duckdb"
BASE = "https://catalog.data.gov"
SEARCH = f"{BASE}/api/v1/search"
STATS = f"{BASE}/api/v1/stats"
UA = "psar-research-crawler/1.0 (academic reproducibility study; sequential, rate-limited)"

SCHEMA = """
CREATE TABLE IF NOT EXISTS crawl_runs (
  run_id VARCHAR PRIMARY KEY, pass_no INTEGER, started_utc TIMESTAMP, finished_utc TIMESTAMP,
  params JSON, stats_before JSON, stats_after JSON, n_pages INTEGER, n_records BIGINT, complete BOOLEAN,
  client VARCHAR);
CREATE TABLE IF NOT EXISTS crawl_pages (
  run_id VARCHAR, page_no INTEGER, cursor_in VARCHAR, cursor_out VARCHAR, n_results INTEGER,
  fetched_utc TIMESTAMP, http_status INTEGER, PRIMARY KEY (run_id, page_no));
CREATE TABLE IF NOT EXISTS raw_records (
  run_id VARCHAR, page_no INTEGER, rank INTEGER, slug VARCHAR, fetched_utc TIMESTAMP, doc JSON);
"""

VIEWS = r"""
CREATE OR REPLACE VIEW latest_records AS
SELECT r.* FROM raw_records r
JOIN crawl_runs c USING (run_id)
WHERE c.complete
QUALIFY row_number() OVER (PARTITION BY r.slug ORDER BY c.pass_no DESC, r.fetched_utc DESC) = 1;

CREATE OR REPLACE VIEW datasets AS
SELECT
  slug,
  coalesce(doc->>'title', '')                         AS title,
  coalesce(doc->>'description', '')                   AS description,
  coalesce(doc->>'publisher', '')                     AS publisher,
  coalesce(doc->>'identifier', '')                    AS identifier,
  TRY_CAST(doc->>'has_spatial' AS BOOLEAN)            AS has_spatial,
  TRY_CAST(doc->>'popularity' AS BIGINT)              AS popularity,
  coalesce(doc->>'last_harvested_date', '')           AS last_harvested_date,
  CAST(coalesce(doc->'keyword', '[]') AS VARCHAR[])   AS keyword,
  CAST(coalesce(doc->'theme', '[]') AS VARCHAR[])     AS theme,
  coalesce(doc->'organization'->>'name', '')          AS org_name,
  coalesce(doc->'organization'->>'organization_type', '') AS org_type,
  coalesce(doc->'organization'->>'id', '')            AS org_id,
  coalesce(doc->'organization'->>'slug', '')          AS org_slug,
  coalesce(doc->'organization'->>'description', '')   AS org_description,
  coalesce(doc->'dcat'->>'issued', '')                AS dcat_issued,
  coalesce(doc->'dcat'->>'modified', '')              AS dcat_modified,
  coalesce(doc->'dcat'->>'accessLevel', '')           AS dcat_access_level,
  coalesce(doc->'dcat'->>'rights', '')                AS dcat_access_comment,
  coalesce(doc->'dcat'->>'landingPage', '')           AS dcat_landing_page,
  coalesce(CAST(doc->'dcat'->'language' AS VARCHAR), '') AS dcat_language,
  coalesce(doc->'dcat'->>'temporal', '')              AS dcat_temporal,
  coalesce(CAST(doc->'dcat'->'spatial' AS VARCHAR), '') AS dcat_spatial,
  coalesce(CAST(doc->'dcat'->'bureauCode' AS VARCHAR), '') AS dcat_bureau_code,
  coalesce(CAST(doc->'dcat'->'programCode' AS VARCHAR), '') AS dcat_program_code,
  coalesce(doc->'dcat'->>'accrualPeriodicity', '')    AS dcat_periodicity,
  coalesce(doc->'dcat'->>'license', '')               AS dcat_license,
  coalesce(doc->'dcat'->>'rights', '')                AS dcat_rights,
  json_array_length(coalesce(doc->'dcat'->'distribution', '[]')) AS n_distributions,
  doc->>'access_level'                                AS access_level,
  coalesce(doc->'dcat'->>'isPartOf', doc->>'parent_identifier') AS is_part_of,
  doc->>'type'                                        AS type,
  TRY_CAST(doc->>'has_download' AS BOOLEAN)           AS has_download,
  doc->>'harvest_record'                              AS harvest_record,
  run_id, fetched_utc
FROM latest_records;

CREATE OR REPLACE VIEW crawl_summary AS
SELECT r.slug, count(DISTINCT c.pass_no) AS n_passes_seen, list(DISTINCT c.pass_no ORDER BY c.pass_no) AS passes,
       count(*) AS n_rows
FROM raw_records r JOIN crawl_runs c USING (run_id) WHERE c.complete GROUP BY r.slug;
"""


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get(session: requests.Session, url: str, params: dict | None = None, tries: int = 8) -> requests.Response:
    delay = 5.0
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                print(f"  HTTP {r.status_code}; retry {attempt + 1}/{tries} in {delay:.0f}s", flush=True)
            else:
                r.raise_for_status()
        except requests.RequestException as e:  # network hiccup
            print(f"  {type(e).__name__}: {e}; retry {attempt + 1}/{tries} in {delay:.0f}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 300)
    raise RuntimeError(f"giving up on {url} {params}")


def stats(session) -> dict:
    return get(session, STATS).json()


def crawl_pass(con, session, pass_no: int, per_page: int, pause: float, max_pages: int | None,
               resume_run: str | None = None) -> str:
    params = {"per_page": per_page}
    if resume_run:
        run_id = resume_run
        row = con.execute("SELECT max(page_no), arg_max(cursor_out, page_no) FROM crawl_pages WHERE run_id=?",
                          [run_id]).fetchone()
        page_no, after = (row[0] or 0), row[1]
        print(f"resuming {run_id} after page {page_no}", flush=True)
    else:
        run_id = f"{now():%Y%m%dT%H%M%S}-p{pass_no}-{uuid.uuid4().hex[:6]}"
        con.execute("INSERT INTO crawl_runs VALUES (?,?,?,NULL,?,?,NULL,0,0,FALSE,?)",
                    [run_id, pass_no, now(), json.dumps({"url": SEARCH, **params}), json.dumps(stats(session)), UA])
        page_no, after = 0, None
    t0 = time.time()
    while True:
        if max_pages and page_no >= max_pages:
            break
        q = dict(params)
        if after:
            q["after"] = after
        r = get(session, SEARCH, q)
        payload = r.json()
        results = payload.get("results", [])
        fetched = now()
        page_no += 1
        rows = [(run_id, page_no, i, d.get("slug"), fetched, json.dumps(d, ensure_ascii=False))
                for i, d in enumerate(results)]
        con.execute("BEGIN")
        if rows:
            con.executemany("INSERT INTO raw_records VALUES (?,?,?,?,?,?)", rows)
        new_after = payload.get("after")
        con.execute("INSERT INTO crawl_pages VALUES (?,?,?,?,?,?,?)",
                    [run_id, page_no, after, new_after, len(results), fetched, r.status_code])
        con.execute("COMMIT")
        if page_no % 25 == 0:
            n = con.execute("SELECT count(*) FROM raw_records WHERE run_id=?", [run_id]).fetchone()[0]
            print(f"pass {pass_no} page {page_no}: {n:,} records ({time.time() - t0:.0f}s)", flush=True)
        if not new_after or not results:
            break
        after = new_after
        time.sleep(pause)
    complete = not (max_pages and page_no >= max_pages and after)
    n = con.execute("SELECT count(*) FROM raw_records WHERE run_id=?", [run_id]).fetchone()[0]
    con.execute("UPDATE crawl_runs SET finished_utc=?, stats_after=?, n_pages=?, n_records=?, complete=? "
                "WHERE run_id=?", [now(), json.dumps(stats(session)), page_no, n, bool(complete), run_id])
    print(f"pass {pass_no} done: {page_no} pages, {n:,} records, complete={complete} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return run_id


def report(con) -> dict:
    con.execute(VIEWS)
    runs = con.execute("SELECT run_id, pass_no, started_utc, finished_utc, n_pages, n_records, "
                       "stats_before->'results'->>'datasets', stats_after->'results'->>'datasets' "
                       "FROM crawl_runs WHERE complete ORDER BY pass_no").fetchall()
    out = {"runs": [dict(zip(["run_id", "pass_no", "started_utc", "finished_utc", "n_pages", "n_records",
                              "stats_before", "stats_after"], map(str, r))) for r in runs]}
    out["unique_slugs"] = con.execute("SELECT count(*) FROM datasets").fetchone()[0]
    out["dup_rows_within_pass"] = con.execute(
        "SELECT count(*) - count(DISTINCT (run_id, slug)) FROM raw_records r JOIN crawl_runs c USING(run_id) "
        "WHERE c.complete").fetchone()[0]
    out["slugs_by_passes_seen"] = dict(con.execute(
        "SELECT n_passes_seen, count(*) FROM crawl_summary GROUP BY 1 ORDER BY 1").fetchall())
    out["empty_title_and_description"] = con.execute(
        "SELECT count(*) FROM datasets WHERE title='' AND description=''").fetchone()[0]
    print(json.dumps(out, indent=2, default=str))
    return out


def export_jsonl(con, path: Path) -> None:
    con.execute(VIEWS)
    h = hashlib.sha256()
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for (doc,) in con.execute("SELECT doc FROM latest_records ORDER BY slug").fetchall():
            line = doc + "\n"
            f.write(line)
            h.update(line.encode())
            n += 1
    print(f"wrote {n:,} records to {path} sha256={h.hexdigest()}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--per-page", type=int, default=1000)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--max-pages", type=int, default=None, help="stop each pass early (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="resume the last incomplete pass first")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--export-jsonl", type=Path, default=None)
    a = ap.parse_args(argv)

    a.db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(a.db))
    con.execute(SCHEMA)
    if a.export_jsonl:
        export_jsonl(con, a.export_jsonl)
        return 0
    if not a.report_only:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        done = con.execute("SELECT coalesce(max(pass_no), 0) FROM crawl_runs WHERE complete").fetchone()[0]
        if a.resume:
            inc = con.execute("SELECT run_id, pass_no FROM crawl_runs WHERE NOT complete "
                              "ORDER BY started_utc DESC LIMIT 1").fetchone()
            if inc:
                crawl_pass(con, s, inc[1], a.per_page, a.pause, a.max_pages, resume_run=inc[0])
                done = inc[1]
        else:
            # discard partial passes from an earlier interrupted run
            con.execute("DELETE FROM raw_records WHERE run_id IN (SELECT run_id FROM crawl_runs WHERE NOT complete)")
            con.execute("DELETE FROM crawl_pages WHERE run_id IN (SELECT run_id FROM crawl_runs WHERE NOT complete)")
            con.execute("DELETE FROM crawl_runs WHERE NOT complete")
        for p in range(done + 1, a.passes + 1):
            crawl_pass(con, s, p, a.per_page, a.pause, a.max_pages)
    report(con)
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
