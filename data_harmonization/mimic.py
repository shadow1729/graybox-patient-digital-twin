"""MIMIC-IV extraction with DuckDB.

Queries the CSV/Parquet tables directly, so no database server is needed. Item
identifiers are **discovered** from ``d_items`` rather than hard-coded: hard-coded
itemids are a classic source of silent cohort drift between MIMIC versions.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl

DEFAULT_ROOT = Path("data/demo/mimic-iv-demo")

# Logical table name -> path relative to the dataset root.
TABLES: dict[str, str] = {
    "patients": "hosp/patients.csv",
    "admissions": "hosp/admissions.csv",
    "labevents": "hosp/labevents.csv",
    "prescriptions": "hosp/prescriptions.csv",
    "icustays": "icu/icustays.csv",
    "inputevents": "icu/inputevents.csv",
    "chartevents": "icu/chartevents.csv",
    "d_items": "icu/d_items.csv",
    "d_labitems": "hosp/d_labitems.csv",
}


def connect(root: str | Path = DEFAULT_ROOT) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB with a view per available CSV table."""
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


def discover_itemids(
    con: duckdb.DuckDBPyConnection, pattern: str, table: str = "d_items"
) -> pl.DataFrame:
    """Find item identifiers whose label matches ``pattern`` (case-insensitive).

    Raises:
        KeyError: the dictionary table is not present in this dataset version.
    """
    if table not in available_tables(con):
        raise KeyError(
            f"{table!r} not available; run discover_itemids against the full dataset "
            "or supply itemids from the MIMIC-IV documentation"
        )
    query = f"SELECT * FROM {table} WHERE lower(label) LIKE lower(?) ORDER BY itemid"
    return con.execute(query, [f"%{pattern}%"]).pl()


def infusion_events(
    con: duckdb.DuckDBPyConnection,
    itemids: list[int],
    *,
    limit: int | None = None,
) -> pl.DataFrame:
    """Charted infusion records for the given item identifiers."""
    if not itemids:
        raise ValueError("itemids must not be empty")
    if "inputevents" not in available_tables(con):
        raise KeyError("inputevents not available in this dataset")

    placeholders = ", ".join("?" for _ in itemids)
    query = f"""
        SELECT
            ie.stay_id,
            ie.subject_id,
            ie.starttime,
            ie.endtime,
            ie.itemid,
            ie.amount,
            ie.amountuom,
            ie.rate,
            ie.rateuom,
            ie.orderid,
            ie.statusdescription,
            ie.orderdescription
        FROM inputevents AS ie
        WHERE ie.itemid IN ({placeholders})
        ORDER BY ie.stay_id, ie.starttime
    """
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    return con.execute(query, itemids).pl()


def lab_events(
    con: duckdb.DuckDBPyConnection,
    itemids: list[int],
    *,
    limit: int | None = None,
) -> pl.DataFrame:
    """Lab records, explicitly carrying both draw and posting time.

    Downstream code must consume ``charttime`` only; ``storetime`` is selected so
    the leakage test can prove it is ignored, not so it can be used.
    """
    if not itemids:
        raise ValueError("itemids must not be empty")
    if "labevents" not in available_tables(con):
        raise KeyError("labevents not available in this dataset")

    placeholders = ", ".join("?" for _ in itemids)
    query = f"""
        SELECT
            le.subject_id,
            le.hadm_id,
            le.itemid,
            le.charttime,
            le.storetime,
            le.valuenum,
            le.valueuom,
            le.flag
        FROM labevents AS le
        WHERE le.itemid IN ({placeholders})
        ORDER BY le.subject_id, le.charttime
    """
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    return con.execute(query, itemids).pl()


def stay_window(
    con: duckdb.DuckDBPyConnection, stay_id: int
) -> tuple[object, object]:
    """Return ``(intime, outtime)`` for one ICU stay."""
    rows = con.execute(
        "SELECT intime, outtime FROM icustays WHERE stay_id = ?", [stay_id]
    ).fetchall()
    if not rows:
        raise KeyError(f"stay_id {stay_id} not found")
    return rows[0]
