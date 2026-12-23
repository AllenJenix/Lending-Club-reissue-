"""The state and outcomes tables (DATA-02, DATA-04, plan C-1): one row per finished loan.

state     what is known at application: keys, allowed raw columns, derived variables
outcomes  what happened afterwards: label, D9 tag, columns for the return calculation

The two are joined by `id` only. build_tables() takes a table that was already read, so the same
code serves 2007-2013 (`prepare`) and the evaluation period (`final_eval`, M6). Preprocessing
learned from training data (steps 4-6 of plan C-3) is not done here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from lcrl.data.load import CONTENT_LAST_YEAR, TERMINAL
from lcrl.data.parse import is_blank, parse_month, parse_number
from lcrl.data.registry import Feature, add_derived
from lcrl.data.status_table import D9_VALUES, classify
from lcrl.eda.leakage import DATE_COLUMNS, is_default
from lcrl.eda.structure import CATEGORY_COLUMNS, TEXT_COLUMNS

KEYS = ("id", "issue_month")
OUTCOME_COLUMNS = (  # DATA-04
    "funded_amnt", "int_rate", "installment", "term", "issue_d", "loan_status", "total_pymnt",
    "total_rec_prncp", "total_rec_int", "recoveries", "last_pymnt_d",
    # to check the parts of total_pymnt and settle the collection fee in M2 (plan C-1)
    "collection_recovery_fee", "total_rec_late_fee",
)
SHARED = {*KEYS, "int_rate", "term"}  # both tables may hold these and nothing else
TERMS = {"36 months": 36, "60 months": 60}
AS_TEXT = {*CATEGORY_COLUMNS, *TEXT_COLUMNS, "id", "loan_status"} - {"term"}
# (months since the event, number of events): 0 months with 0 events means "never happened".
ZERO_MEANS_NEVER = (("mths_since_last_delinq", "delinq_2yrs"), ("mths_since_last_record", "pub_rec"))
NEVER_BLANK = ("id", "issue_d", "term", "int_rate", "loan_amnt", "funded_amnt", "installment")
STATE_FILE, OUTCOMES_FILE = "state.parquet", "outcomes.parquet"


class TableError(Exception):
    """The tables break a rule of plan C-1 or C-4."""


@dataclass(frozen=True)
class Tables:
    state: pl.DataFrame
    outcomes: pl.DataFrame
    rows_read: int
    unfinished_excluded: int
    zeros_made_blank: dict[str, int]  # column -> loans


def raw_columns(rows: Sequence[Feature]) -> list[str]:
    """The raw columns build_tables() needs."""
    allowed = [r.name for r in rows if r.kind == "raw" and r.allowed]
    return list(dict.fromkeys(["id", "issue_d", *allowed, *OUTCOME_COLUMNS]))


def _convert(s: pl.Series) -> pl.Series:
    if s.name == "term":
        value = s.str.strip_chars().replace_strict(TERMS, default=None, return_dtype=pl.Int32)
        failed = int((value.is_null() & ~is_blank(s)).sum())
    elif s.name in AS_TEXT:
        text = pl.DataFrame({"v": s.str.strip_chars(), "blank": is_blank(s)})
        value = text.select(pl.when(~pl.col("blank")).then(pl.col("v")).alias(s.name)).to_series()
        failed = 0
    else:
        value, count = (parse_month if s.name in DATE_COLUMNS else parse_number)(s)
        failed = count.failed
    if failed:
        raise TableError(f"{s.name}: {failed} values could not be converted")
    if s.name in NEVER_BLANK and value.null_count():
        raise TableError(f"{s.name}: {value.null_count()} blank values")
    return value


def prepare_values(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Steps 1 and 2 of plan C-3: text to values, then zeros that mean "not applicable" to blank.

    Some loans of 2007-2009 have 0 months since the last delinquency (or public record) although
    they had none; read as it stands it says "delinquent this month" (DEC-38 (d)).
    """
    df = pl.DataFrame([_convert(s) for s in raw.get_columns()])
    fixed = {}
    for months, count in ZERO_MEANS_NEVER:
        wrong = ((pl.col(months) == 0) & (pl.col(count) == 0)).fill_null(False)
        fixed[months] = int(df.select(wrong.sum()).item())
        df = df.with_columns(pl.when(~wrong).then(pl.col(months)).alias(months))
    return df, fixed


def build_tables(raw: pl.DataFrame, rows: Sequence[Feature]) -> Tables:
    status = raw["loan_status"]
    if unknown := [v for v in status.unique().to_list() if classify(v) == "unclassified"]:
        raise ValueError(f"loan_status values never seen before: {unknown}")
    finished = pl.Series([classify(v) == TERMINAL for v in status.to_list()], dtype=pl.Boolean)
    kept = raw.select(raw_columns(rows)).filter(finished)
    values, zeros = prepare_values(kept)
    df = add_derived(values).with_columns(
        pl.col("issue_d").alias("issue_month"),
        is_default(values["loan_status"]),
        pl.col("loan_status").is_in(D9_VALUES).alias("is_d9"),
    ).sort("issue_month", "id")
    allowed = [r.name for r in rows if r.allowed]
    state = df.select(*KEYS, *allowed)
    outcomes = df.select(*KEYS, "default", "is_d9", *OUTCOME_COLUMNS)
    check_tables(state, outcomes, rows)
    return Tables(state, outcomes, raw.height, raw.height - kept.height, zeros)


def check_tables(state: pl.DataFrame, outcomes: pl.DataFrame, rows: Sequence[Feature]) -> None:
    """R5 and L2."""
    allowed = {r.name for r in rows if r.allowed}
    if extra := sorted(set(state.columns) - allowed - set(KEYS)):
        raise TableError(f"columns that may not be in state: {extra}")
    if (both := set(state.columns) & set(outcomes.columns)) != SHARED:
        raise TableError(f"state and outcomes share {sorted(both)}, expected {sorted(SHARED)}")
    for name, t in (("state", state), ("outcomes", outcomes)):
        if t["id"].null_count() or t["id"].n_unique() != t.height:
            raise TableError(f"{name}: blank or repeated id")
    if set(state["id"]) != set(outcomes["id"]):
        raise TableError("state and outcomes do not hold the same id values")
    a, b = (t.select(sorted(SHARED)).sort("id") for t in (state, outcomes))
    if wrong := [c for c in a.columns if not a[c].equals(b[c], null_equal=True)]:
        raise TableError(f"state and outcomes disagree on {wrong}")


def check_last_month(*tables: pl.DataFrame) -> None:
    """A3: files on disk never hold issues after 2013 (DEC-31)."""
    for t in tables:
        last = t["issue_month"].max()
        if last is not None and last > date(CONTENT_LAST_YEAR, 12, 1):
            raise TableError(f"issue month {last:%Y-%m} is after {CONTENT_LAST_YEAR}-12")


def label_summary(outcomes: pl.DataFrame) -> list[dict[str, float]]:
    """L3 (DATA-02): default rate by term, with and without the D9 loans. 2007-2013 only."""
    check_last_month(outcomes)
    return (
        outcomes.group_by("term").agg(
            pl.len().alias("loans"), pl.col("default").cast(pl.Int64).sum().alias("defaults"),
            pl.col("default").mean().alias("default_rate"),
            pl.col("is_d9").sum().alias("d9_loans"),
            pl.col("default").filter(~pl.col("is_d9")).mean().alias("default_rate_without_d9"),
        ).sort("term").to_dicts()
    )


def write_tables(t: Tables, folder: Path, rows: Sequence[Feature]) -> list[Path]:
    check_tables(t.state, t.outcomes, rows)
    check_last_month(t.state, t.outcomes)
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / STATE_FILE, folder / OUTCOMES_FILE]
    for table, path in zip((t.state, t.outcomes), files, strict=True):
        table.write_parquet(path)
    return files


def read_tables(folder: Path, rows: Sequence[Feature]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The only place that reads the two files. Checked again on every read."""
    state, outcomes = (pl.read_parquet(folder / f) for f in (STATE_FILE, OUTCOMES_FILE))
    check_tables(state, outcomes, rows)
    check_last_month(state, outcomes)
    return state, outcomes
