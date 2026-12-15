"""eICU-CRD extraction and hospital interface-completeness screening.

The external-validation trap: in eICU-CRD a missing
lab or infusion record often means the hospital had no automated interface, not
that the patient had no measurement. Imputing those patients in teaches the model
that sick patients at small hospitals have normal physiology.

So hospitals are screened on interface completeness and excluded whole, never
imputed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl

DEFAULT_ROOT = Path("data/demo/eicu-demo")

TABLES: dict[str, str] = {
    "patient": "patient.csv",
    "lab": "lab.csv",
    "infusiondrug": "infusiondrug.csv",
    "medication": "medication.csv",
    "intakeoutput": "intakeOutput.csv",
    "hospital": "hospital.csv",
    "apachepatientresult": "apachePatientResult.csv",
}


def connect(root: str | Path = DEFAULT_ROOT) -> duckdb.DuckDBPyConnection:
    root = Path(root)
    con = duckdb.connect()
    for name, rel in TABLES.items():
        path = root / rel
        if path.exists():
            con.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_csv_auto('{path.as_posix()}', "
                "union_by_name=true)"
            )
    return con


def available_tables(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = con.execute("SELECT table_name FROM information_schema.tables").fetchall()
    return sorted(r[0] for r in rows)


def hospital_completeness(
    con: duckdb.DuckDBPyConnection,
    table: str = "infusiondrug",
    min_stays: int = 5,
) -> pl.DataFrame:
    """Fraction of a hospital's ICU stays with at least one record in ``table``.

    Hospitals with fewer than ``min_stays`` stays are returned but flagged, because
    a completeness estimate from two patients is noise.
    """
    if table not in available_tables(con):
        raise KeyError(f"{table!r} not available in this eICU extract")
    if "patient" not in available_tables(con):
        raise KeyError("patient table not available")

    query = f"""
        WITH stays AS (
            SELECT hospitalid, uniquepid, patientunitstayid
            FROM patient
        ),
        with_records AS (
            SELECT DISTINCT p.hospitalid, p.patientunitstayid
            FROM patient AS p
            JOIN {table} AS r
              ON r.patientunitstayid = p.patientunitstayid
        )
        SELECT
            s.hospitalid,
            COUNT(DISTINCT s.patientunitstayid) AS n_stays,
            COUNT(DISTINCT w.patientunitstayid) AS n_with_records,
            COUNT(DISTINCT w.patientunitstayid)::DOUBLE
                / NULLIF(COUNT(DISTINCT s.patientunitstayid), 0) AS completeness
        FROM stays AS s
        LEFT JOIN with_records AS w
          ON w.hospitalid = s.hospitalid
         AND w.patientunitstayid = s.patientunitstayid
        GROUP BY s.hospitalid
        ORDER BY s.hospitalid
    """
    frame = con.execute(query).pl()
    return frame.with_columns(
        (pl.col("n_stays") >= min_stays).alias("adequate_sample")
    )


def eligible_hospitals(
    completeness: pl.DataFrame, threshold: float = 0.80
) -> list[int]:
    """Hospitals passing both the sample-size and interface-completeness gates."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    passed = completeness.filter(
        (pl.col("completeness") >= threshold) & pl.col("adequate_sample")
    )
    return sorted(int(h) for h in passed["hospitalid"].to_list())


def infusion_events(
    con: duckdb.DuckDBPyConnection, drugname_pattern: str
) -> pl.DataFrame:
    """Charted infusion records whose drug name matches ``drugname_pattern``.

    eICU stores infusion offsets in *minutes since ICU admission*, which is exactly
    the coordinate the harmonisation layer wants; no timestamp arithmetic needed.
    """
    if "infusiondrug" not in available_tables(con):
        raise KeyError("infusiondrug not available in this eICU extract")
    query = """
        SELECT
            patientunitstayid,
            infusionoffset,
            drugname,
            drugrate,
            infusionrate,
            drugamount,
            volumeoffluid,
            patientweight
        FROM infusiondrug
        WHERE lower(drugname) LIKE lower(?)
        ORDER BY patientunitstayid, infusionoffset
    """
    return con.execute(query, [f"%{drugname_pattern}%"]).pl()


def lab_events(
    con: duckdb.DuckDBPyConnection, labname_pattern: str
) -> pl.DataFrame:
    """Lab results matched by name, with the relative-minute draw offset."""
    if "lab" not in available_tables(con):
        raise KeyError("lab not available in this eICU extract")
    query = """
        SELECT
            patientunitstayid,
            labresultoffset,
            labname,
            labresult,
            labresulttext,
            labunitname
        FROM lab
        WHERE lower(labname) LIKE lower(?)
        ORDER BY patientunitstayid, labresultoffset
    """
    return con.execute(query, [f"%{labname_pattern}%"]).pl()
