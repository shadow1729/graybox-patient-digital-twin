"""Command-line entry point for demo-data inspection.

This is a *reporting* tool, not the full ETL. It tells you exactly which tables are
present, which dosing item identifiers resolve, and how many stays are usable, so
you can start the real harmonisation with facts instead of assumptions.

Usage:
    python -m data_harmonization.cli --mimic-root data/demo/mimic-iv-demo \
                                     --eicu-root data/demo/eicu-demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from . import eicu, mimic


def _describe_mimic(root: Path) -> None:
    if not root.exists():
        print(f"[mimic] {root} not found -- skipping (download the open demo first)")
        return
    con = mimic.connect(root)
    tables = mimic.available_tables(con)
    print(f"[mimic] {root}: {len(tables)} tables -> {', '.join(tables)}")

    if "d_items" in tables:
        for pattern in ("heparin", "vancomycin"):
            try:
                items = mimic.discover_itemids(con, pattern)
            except KeyError as exc:
                print(f"[mimic] cannot resolve {pattern}: {exc}")
                continue
            if items.is_empty():
                print(f"[mimic] no itemids match {pattern!r}")
                continue
            print(f"[mimic] {pattern}: {items.height} itemid(s)")
            print(items.select(["itemid", "label"]).head(10))

    if "icustays" in tables:
        n_stays = con.execute("SELECT COUNT(*) FROM icustays").fetchone()[0]
        print(f"[mimic] ICU stays: {n_stays}")


def _describe_eicu(root: Path) -> None:
    if not root.exists():
        print(f"[eicu] {root} not found -- skipping (download the open demo first)")
        return
    con = eicu.connect(root)
    tables = eicu.available_tables(con)
    print(f"[eicu] {root}: {len(tables)} tables -> {', '.join(tables)}")

    if "infusiondrug" in tables:
        try:
            completeness = eicu.hospital_completeness(con)
            eligible = eicu.eligible_hospitals(completeness, 0.80)
            print(f"[eicu] hospitals: {completeness.height}, eligible at 80%: {len(eligible)}")
            with pl.Config(tbl_rows=15):
                print(completeness.sort("completeness", descending=True).head(15))
        except KeyError as exc:
            print(f"[eicu] completeness screen unavailable: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mimic-root", type=Path, default=mimic.DEFAULT_ROOT, help="MIMIC-IV demo root"
    )
    parser.add_argument(
        "--eicu-root", type=Path, default=eicu.DEFAULT_ROOT, help="eICU-CRD demo root"
    )
    args = parser.parse_args(argv)

    _describe_mimic(args.mimic_root)
    print()
    _describe_eicu(args.eicu_root)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
