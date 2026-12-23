"""EDA data access rules (DEC-23, plan B-1): the four agreed tests plus `term` and parsing.

All data here is made up. No project data is read.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from lcrl.config import PROJECT_ROOT, load_data_config
from lcrl.data.load import (
    CONTENT_LAST_YEAR,
    STRUCTURE_BLOCKED,
    DataAccessError,
    load_content,
    load_structure,
)
from lcrl.data.parse import parse_month, parse_number


@pytest.fixture()
def yearly(tmp_path: Path) -> Path:
    """2012, 2013, 2014 and `unknown`, in the same folder layout as the real data."""
    for year, statuses in {
        "2012": ["Fully Paid", "Does not meet the credit policy. Status:Charged Off"],
        "2013": ["Fully Paid", "Charged Off"],
        "2014": ["Charged Off", "Current", "Default", "Fully Paid"],
        "unknown": [None],
    }.items():
        n = len(statuses)
        folder = tmp_path / f"issue_year={year}"
        folder.mkdir()
        pl.DataFrame(
            {
                "term": [" 36 months", " 60 months", " 36 months", " 36 months"][:n],
                "int_rate": [" 13.5%"] * n,
                "loan_status": statuses,
                **{c: ["1"] * n for c in sorted(STRUCTURE_BLOCKED - {"loan_status"})},
            },
            schema_overrides={"loan_status": pl.String},
        ).write_parquet(folder / "part-0.parquet")
    return tmp_path


# Test 1
@pytest.mark.parametrize("year", [2014, 2020, "unknown", "2013", 2006, True])
def test_load_content_refuses_anything_but_2007_2013(yearly: Path, year) -> None:
    with pytest.raises(DataAccessError):
        load_content(["loan_status"], years=[2013, year], yearly_dir=yearly)


def test_load_content_never_opens_later_folders(yearly: Path) -> None:
    for name in ("2014", "unknown"):  # opening either of these would now fail
        (yearly / f"issue_year={name}" / "part-0.parquet").write_bytes(b"not parquet")
    df = load_content(["loan_status", "total_pymnt", "term"], [2012, 2013], yearly)
    assert df.height == 4
    assert set(df["issue_year"]) == {2012, 2013}
    assert set(df["term"]) == {"36 months", "60 months"}  # leading space removed
    assert "Charged Off" in set(df["loan_status"])        # outcomes are visible up to 2013


def test_content_years_match_config_and_default() -> None:
    assert load_data_config().periods.content_analysis_max_year == CONTENT_LAST_YEAR == 2013


# Test 2
def test_blocked_list_has_the_33_agreed_columns() -> None:
    assert len(STRUCTURE_BLOCKED) >= 33  # additions only
    assert sum(c.startswith("hardship_") for c in STRUCTURE_BLOCKED) == 12


@pytest.mark.parametrize("column", sorted(STRUCTURE_BLOCKED - {"loan_status"}))
def test_load_structure_refuses_blocked_columns(yearly: Path, column: str) -> None:
    with pytest.raises(DataAccessError):
        load_structure(["int_rate", column], [2013], yearly)


def test_load_structure_does_not_accept_patterns_or_unknown(yearly: Path) -> None:
    with pytest.raises(KeyError):
        load_structure(["^total.*$"], [2014], yearly)
    with pytest.raises(DataAccessError):
        load_structure(["int_rate"], ["unknown"], yearly)
    with pytest.raises(DataAccessError):
        load_structure([], [2014], yearly)


# Test 3
def test_load_structure_status_has_two_values_only(yearly: Path) -> None:
    df = load_structure(["loan_status"], [2012, 2013, 2014], yearly)
    assert set(df["loan_status"]) == {"terminal", "nonterminal"}
    got = df.filter(pl.col("issue_year") == 2014)["loan_status"].to_list()
    assert got == ["terminal", "nonterminal", "nonterminal", "terminal"]


def test_load_structure_stops_on_unclassified_status(yearly: Path) -> None:
    pl.DataFrame({"loan_status": ["Something new"]}).write_parquet(
        yearly / "issue_year=2014" / "part-0.parquet"
    )
    with pytest.raises(ValueError, match="unclassified"):
        load_structure(["loan_status"], [2014], yearly)


# DEC-23 supplement: counts by term are allowed for every year.
def test_load_structure_gives_term(yearly: Path) -> None:
    df = load_structure(["term", "loan_status"], [2014], yearly)
    assert df.group_by("term").len().sort("term").rows() == [("36 months", 3), ("60 months", 1)]


# Test 4
PARQUET_READERS = re.compile(
    r"read_parquet|scan_parquet|pyarrow\.dataset|pyarrow\.parquet|pyarrow import (dataset|parquet)"
    r"|ParquetFile|ParquetDataset|read_table|duckdb"
)
# load.py is the EDA loader. convert.py and status_table.py are M0 steps. envcheck.py only
# imports the package by name to see that it is installed; it opens no file. tables.py reads back
# state and outcomes, which hold issues up to 2013 only (M1b plan, A6).
MAY_READ_PARQUET = {"data/load.py", "data/convert.py", "data/status_table.py", "envcheck.py",
                    "data/tables.py"}


def test_only_the_loader_reads_parquet() -> None:
    src = PROJECT_ROOT / "src" / "lcrl"
    hits = {
        p.relative_to(src).as_posix()
        for p in src.rglob("*.py")
        if PARQUET_READERS.search(p.read_text(encoding="utf-8"))
    }
    assert "data/load.py" in hits  # the pattern does find readers
    assert hits <= MAY_READ_PARQUET, f"read parquet only through data/load.py: {hits}"


# Parsing: failures are counted, not dropped.
def test_parse_number_counts_blank_and_failed() -> None:
    s = pl.Series("int_rate", [" 13.5%", "10000", "n/a", None, "", "abc", "inf"])
    v, c = parse_number(s)
    assert v.to_list() == [13.5, 10000.0, None, None, None, None, None]
    assert (c.column, c.rows, c.blank, c.failed) == ("int_rate", 7, 3, 2)


def test_parse_month_counts_blank_and_failed() -> None:
    v, c = parse_month(pl.Series("issue_d", ["Dec-2011", " Jan-2009", None, "2011-12"]))
    assert v.to_list() == [date(2011, 12, 1), date(2009, 1, 1), None, None]
    assert (c.blank, c.failed) == (1, 1)
