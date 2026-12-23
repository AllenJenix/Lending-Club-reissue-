"""Made-up loans in the layout of the real yearly folders. No project data is read."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from lcrl.eda.leakage import DATE_COLUMNS, load_meaning
from lcrl.eda.structure import CATEGORY_COLUMNS, TEXT_COLUMNS

FILLED = {
    "term": " 36 months", "grade": "B", "sub_grade": "B2", "emp_length": "3 years",
    "home_ownership": "RENT", "verification_status": "Verified", "purpose": "car",
    "addr_state": "CA", "zip_code": "941xx", "application_type": "Individual",
    "loan_amnt": "10000", "funded_amnt": "9000", "int_rate": " 12.0%", "installment": "298.93",
    "annual_inc": "60000", "fico_range_low": "700", "fico_range_high": "704",
    "delinq_2yrs": "0", "mths_since_last_delinq": None, "earliest_cr_line": "Jan-2000",
    "loan_status": "Fully Paid", "last_pymnt_d": "Jun-2012",
}


def fake_raw(rows: list[dict[str, str | None]]) -> pl.DataFrame:
    """All 142 raw columns as text. `rows` overrides the defaults above, one dict per loan."""
    out = []
    for i, row in enumerate(rows):
        base = {}
        for m in load_meaning():
            texty = m.name in (*DATE_COLUMNS, *CATEGORY_COLUMNS, *TEXT_COLUMNS)
            base[m.name] = None if texty else "1"
        out.append(base | FILLED | {"id": str(1000 + i), "issue_d": "Dec-2011"} | row)
    return pl.DataFrame(out, schema={m.name: pl.String for m in load_meaning()})


def write_year(root: Path, year: int, rows: list[dict[str, str | None]]) -> None:
    folder = root / f"issue_year={year}"
    folder.mkdir(parents=True, exist_ok=True)
    fake_raw(rows).write_parquet(folder / "part-0.parquet")


@pytest.fixture()
def raw() -> Callable[[list[dict[str, str | None]]], pl.DataFrame]:
    return fake_raw


@pytest.fixture()
def yearly_writer() -> Callable[[Path, int, list[dict[str, str | None]]], None]:
    return write_year


@pytest.fixture()
def dev_years(tmp_path: Path) -> Path:
    """2007-2013, two finished loans a year; 2014-2020 are files that cannot be opened."""
    root = tmp_path / "years"
    for y in range(2007, 2014):
        write_year(root, y, [
            {"id": f"{y}1", "issue_d": f"Jan-{y}"},
            {"id": f"{y}2", "issue_d": f"Dec-{y}", "loan_status": "Charged Off", "term": " 60 months"},
        ])
    for y in range(2014, 2021):
        d = root / f"issue_year={y}"
        d.mkdir()
        (d / "part-0.parquet").write_bytes(b"broken")
    return root
