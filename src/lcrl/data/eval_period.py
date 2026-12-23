"""Loans of the evaluation period, 2014-01 to 2017-04, outcomes included (DATA-06, DEC-31).

Only `lcrl final_eval` may use this module (tests/test_eval_period.py). Until its run-once lock
exists (M6), every folder inside the project is refused: made-up data only. The loans go through
the same build_tables() as 2007-2013, and nothing is written to disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import polars as pl

from lcrl.config import PROJECT_ROOT, Periods, load_data_config
from lcrl.data.load import DataAccessError, _read_year
from lcrl.data.parse import parse_month
from lcrl.data.registry import Feature
from lcrl.data.tables import Tables, build_tables, raw_columns


def _refuse_real_data(folder: Path) -> None:
    asked = folder.resolve()
    for real in (PROJECT_ROOT.resolve(), load_data_config().paths.yearly_parquet_dir.resolve()):
        if asked.is_relative_to(real) or real.is_relative_to(asked):
            raise DataAccessError(f"{folder}: real data stays closed until final_eval is built in M6")


def _month(text: str) -> date:
    return date.fromisoformat(f"{text}-01")


def load_eval_period(yearly_dir: Path, rows: Sequence[Feature], periods: Periods) -> Tables:
    """36-month loans up to `eval_end`, 60-month loans up to `eval_end_60m`."""
    _refuse_real_data(yearly_dir)
    first, last, last_60 = map(_month, (periods.eval_start, periods.eval_end, periods.eval_end_60m))
    parts = []
    for year in range(first.year, last.year + 1):
        df = _read_year(yearly_dir, year, raw_columns(rows))
        month = parse_month(df["issue_d"])[0].alias("m")
        if month.null_count():
            raise ValueError(f"{year}: {month.null_count()} loans without an issue month")
        end = pl.when(pl.col("term") == "60 months").then(last_60).otherwise(last)
        parts.append(df.with_columns(month).filter(pl.col("m").is_between(first, end)).drop("m"))
    return build_tables(pl.concat(parts), rows)
