"""The only two functions that read loan data for EDA (DEC-23, plan B-1).

load_content()    2007-2013 issues, every column. For content analysis (default rates, returns).
                  2014+ and `unknown` folders raise. Folders are opened one by one by path, so
                  later years never reach memory (no "read everything, then filter").
load_structure()  all years, but only columns whose missing rate does not reveal the outcome.
                  `loan_status` comes out as terminal / nonterminal only.

What this does NOT enforce: for 2014+ issues, input columns may be used for format checks only
(conversion success, date format, category lists, counts by `term`). Means, quantiles and
per-category counts are forbidden by DEC-23 (b), and the caller must respect that.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from lcrl.config import load_data_config
from lcrl.data.status_table import classify

# A rule, not a setting (absolute rule 7), so it is not read from a config file.
# tests/test_load.py checks that configs/data.yaml agrees.
CONTENT_FIRST_YEAR = 2007
CONTENT_LAST_YEAR = 2013
STRUCTURE_LAST_YEAR = 2020

TERMINAL = "terminal"
NONTERMINAL = "nonterminal"

# Columns whose missing rate alone reveals the outcome (plan B-1). Additions only, with a record
# in reports/eda.md. Separate from the state ban list (feature registry, M1b).
BLOCKED_REPAYMENT = (
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "pymnt_plan",
)
BLOCKED_REQUERIED = ("last_credit_pull_d", "last_fico_range_high", "last_fico_range_low")
BLOCKED_HARDSHIP = (
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status", "hardship_amount",
    "hardship_start_date", "hardship_end_date", "hardship_length", "hardship_dpd",
    "hardship_loan_status", "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "deferral_term", "payment_plan_start_date", "orig_projected_additional_accrued_interest",
    "debt_settlement_flag",
)
# The raw values are blocked; load_structure() returns the two-value version under this name.
BLOCKED_RAW_STATUS = ("loan_status",)
STRUCTURE_BLOCKED = frozenset(
    BLOCKED_REPAYMENT + BLOCKED_REQUERIED + BLOCKED_HARDSHIP + BLOCKED_RAW_STATUS
)


class DataAccessError(Exception):
    """A request the EDA data access rules do not allow (DEC-23)."""


def _check_years(years: Iterable[int], last_allowed: int, func: str) -> list[int]:
    out: list[int] = []
    for y in years:
        if isinstance(y, bool) or not isinstance(y, int):
            raise DataAccessError(f"{func}: year must be an int, got {y!r}")
        if not CONTENT_FIRST_YEAR <= y <= last_allowed:
            raise DataAccessError(
                f"{func}: issue year {y} is not allowed ({CONTENT_FIRST_YEAR}-{last_allowed} only)"
            )
        out.append(y)
    if not out or len(set(out)) != len(out):
        raise DataAccessError(f"{func}: years must be a non-empty list without duplicates")
    return sorted(out)


def _check_columns(columns: Sequence[str], func: str) -> list[str]:
    if isinstance(columns, str) or not columns:
        raise DataAccessError(f"{func}: name the columns you need, as a list")
    cols = list(columns)
    if len(set(cols)) != len(cols):
        raise DataAccessError(f"{func}: duplicate column names")
    return cols


def _read_year(yearly_dir: Path, year: int, columns: list[str]) -> pl.DataFrame:
    folder = yearly_dir / f"issue_year={year}"
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet file in {folder} (run `lcrl data` first)")
    parts = []
    for f in files:
        # Names are matched literally here. (polars would read "^total.*$" as a pattern.)
        with pq.ParquetFile(f) as reader:
            missing = [c for c in columns if c not in reader.schema_arrow.names]
            if missing:
                raise KeyError(f"columns not in {f}: {missing}")
            parts.append(reader.read(columns=columns))
    df = pl.from_arrow(pa.concat_tables(parts)).select(columns)
    if "term" in columns:  # raw values have a leading space (" 36 months")
        df = df.with_columns(pl.col("term").str.strip_chars())
    return df.with_columns(pl.lit(year, dtype=pl.Int32).alias("issue_year"))


def _yearly_dir(yearly_dir: Path | None) -> Path:
    return yearly_dir if yearly_dir is not None else load_data_config().paths.yearly_parquet_dir


def load_content(
    columns: Sequence[str],
    years: Iterable[int] = range(CONTENT_FIRST_YEAR, CONTENT_LAST_YEAR + 1),
    yearly_dir: Path | None = None,
) -> pl.DataFrame:
    """Issues of 2007-2013, outcome columns included. All values are strings, plus `issue_year`."""
    ys = _check_years(years, CONTENT_LAST_YEAR, "load_content")
    cols = _check_columns(columns, "load_content")
    base = _yearly_dir(yearly_dir)
    return pl.concat([_read_year(base, y, cols) for y in ys])


def _two_value_status(raw: pl.Series, year: int) -> pl.Series:
    mapping = {v: classify(v) for v in raw.unique().to_list()}
    unknown = [v for v, c in mapping.items() if c not in (TERMINAL, NONTERMINAL)]
    if unknown:
        raise ValueError(f"unclassified loan_status in {year}: {unknown}")
    return pl.Series(raw.name, [mapping[v] for v in raw.to_list()], dtype=pl.String)


def load_structure(
    columns: Sequence[str],
    years: Iterable[int] = range(CONTENT_FIRST_YEAR, STRUCTURE_LAST_YEAR + 1),
    yearly_dir: Path | None = None,
) -> pl.DataFrame:
    """All issue years, blocked columns refused. `loan_status` is terminal / nonterminal only.

    The `unknown` folder (one divider row that is not a loan, counted in M0) is not readable.
    Read few columns or few years at a time: the full table does not fit in laptop memory.
    """
    ys = _check_years(years, STRUCTURE_LAST_YEAR, "load_structure")
    cols = _check_columns(columns, "load_structure")
    blocked = sorted((set(cols) & STRUCTURE_BLOCKED) - set(BLOCKED_RAW_STATUS))
    if blocked:
        raise DataAccessError(f"load_structure: blocked columns (they reveal outcomes): {blocked}")
    base = _yearly_dir(yearly_dir)
    parts = []
    for y in ys:
        df = _read_year(base, y, cols)
        if "loan_status" in cols:
            df = df.with_columns(_two_value_status(df["loan_status"], y))
        parts.append(df)
    return pl.concat(parts)
