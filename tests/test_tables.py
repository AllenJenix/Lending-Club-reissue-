"""state and outcomes tables, label, and `lcrl prepare`: tests R5, L1-L3, A2, A3, P4 of the M1b plan."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from lcrl.config import DataConfig, load_data_config
from lcrl.data import tables as tb
from lcrl.data.prepare import run_prepare
from lcrl.data.registry import build_registry
from lcrl.data.status_table import D9_CHARGED, D9_PAID

ROWS = build_registry()


@pytest.fixture()
def built(raw) -> tb.Tables:
    return tb.build_tables(raw([
        {"loan_status": "Fully Paid"},
        {"loan_status": "Charged Off", "term": " 60 months"},
        {"loan_status": D9_PAID},
        {"loan_status": D9_CHARGED},
        {"loan_status": "Current"},
        {"loan_status": "Default"},
    ]), ROWS)


# L1
def test_l1_four_finished_values_and_the_rest_excluded(built) -> None:
    out = built.outcomes
    assert dict(out.select("loan_status", "default").iter_rows()) == {
        "Fully Paid": 0, "Charged Off": 1, D9_PAID: 0, D9_CHARGED: 1}
    assert (built.rows_read, built.unfinished_excluded, out.height) == (6, 2, 4)


@pytest.mark.parametrize("status", ["Something new", "Charged Off (new wording)", None])
def test_l1_stops_on_an_unknown_status(raw, status) -> None:
    with pytest.raises(ValueError, match="loan_status"):
        tb.build_tables(raw([{}, {"loan_status": status}]), ROWS)


# L2
def test_l2_same_ids_no_repeats(built) -> None:
    assert built.state["id"].to_list() == built.outcomes["id"].to_list()
    tb.check_tables(built.state, built.outcomes, ROWS)
    with pytest.raises(tb.TableError, match="id"):
        tb.check_tables(built.state[1:], built.outcomes, ROWS)
    with pytest.raises(tb.TableError, match="id"):
        tb.check_tables(*(pl.concat([t, t[:1]]) for t in (built.state, built.outcomes)), ROWS)


def test_l2_catches_different_values_for_one_loan(built) -> None:
    with pytest.raises(tb.TableError, match="int_rate"):
        tb.check_tables(built.state.with_columns(pl.col("int_rate") + 1), built.outcomes, ROWS)


@pytest.mark.parametrize("bad", [None, " ", "1000"])
def test_l2_stops_on_blank_or_repeated_id(raw, bad) -> None:
    with pytest.raises(tb.TableError, match="id"):
        tb.build_tables(raw([{}, {"id": bad}]), ROWS)


# L3
def test_l3_d9_count_and_rate_without_them(raw) -> None:
    status = ["Fully Paid"] * 3 + ["Charged Off", D9_PAID, D9_CHARGED, D9_CHARGED]
    t = tb.build_tables(raw([{"loan_status": s} for s in status]), ROWS)
    assert tb.label_summary(t.outcomes) == [
        {"term": 36, "loans": 7, "defaults": 3, "default_rate": 3 / 7,
         "d9_loans": 3, "default_rate_without_d9": 1 / 4}]


# R5
def test_r5_outcomes_stay_out_of_state(built) -> None:
    assert set(built.state.columns) & set(built.outcomes.columns) == {
        "id", "issue_month", "int_rate", "term"}
    allowed = {r.name for r in ROWS if r.allowed}
    assert set(built.state.columns) == allowed | {"id", "issue_month"}
    assert len(allowed) == 69 + 4
    assert set(built.outcomes.columns) == {
        "id", "issue_month", "funded_amnt", "int_rate", "installment", "term", "issue_d",
        "loan_status", "total_pymnt", "total_rec_prncp", "total_rec_int", "recoveries",
        "last_pymnt_d", "collection_recovery_fee", "total_rec_late_fee", "default", "is_d9"}


@pytest.mark.parametrize("column", ["total_pymnt", "is_d9", "default", "last_fico_range_high", "issue_d",
                                    "not_registered"])
def test_r5_catches_an_outcome_or_unregistered_column_in_state(built, column: str) -> None:
    with pytest.raises(tb.TableError, match=column):
        tb.check_tables(built.state.with_columns(pl.lit(1).alias(column)), built.outcomes, ROWS)


# Values
def test_values_are_typed_and_failures_stop(raw) -> None:
    s = tb.build_tables(raw([{"emp_length": "n/a", "home_ownership": "NONE"}]), ROWS).state
    row = s.row(0, named=True)
    assert (row["term"], row["int_rate"], row["loan_amnt"]) == (36, 12.0, 10000.0)
    assert row["issue_month"] == date(2011, 12, 1) and row["earliest_cr_line"] == date(2000, 1, 1)
    assert row["emp_length"] is None and row["home_ownership"] == "NONE"
    for bad in ({"dti": "abc"}, {"earliest_cr_line": "2000-01"}, {"term": " 48 months"},
                {"issue_d": None}, {"int_rate": None}):
        with pytest.raises(tb.TableError, match=next(iter(bad))):
            tb.build_tables(raw([{}, bad]), ROWS)


# P4
@pytest.mark.parametrize(("months", "count"), [("mths_since_last_delinq", "delinq_2yrs"),
                                               ("mths_since_last_record", "pub_rec")])
def test_p4_only_the_zero_that_means_not_applicable_becomes_blank(raw, months, count) -> None:
    pairs = [("0", "0"), ("0", "1"), ("5", "0"), (None, "0"), ("0", None)]
    t = tb.build_tables(raw([{months: a, count: b} for a, b in pairs]), ROWS)
    assert t.state[months].to_list() == [None, 0, 5, None, 0]
    assert t.zeros_made_blank == {"mths_since_last_delinq": 0, "mths_since_last_record": 0} | {months: 1}


# A3
def test_a3_nothing_after_2013(raw, tmp_path: Path) -> None:
    ok = tb.build_tables(raw([{"issue_d": "Dec-2013"}]), ROWS)
    tb.write_tables(ok, tmp_path, ROWS)
    state, outcomes = tb.read_tables(tmp_path, ROWS)
    assert state.equals(ok.state) and outcomes.equals(ok.outcomes)

    late = tb.build_tables(raw([{}, {"issue_d": "Jan-2014"}]), ROWS)
    with pytest.raises(tb.TableError, match="2014-01"):
        tb.write_tables(late, tmp_path / "late", ROWS)
    assert not (tmp_path / "late").exists()
    late.state.write_parquet(tmp_path / tb.STATE_FILE)
    late.outcomes.write_parquet(tmp_path / tb.OUTCOMES_FILE)
    with pytest.raises(tb.TableError, match="2014-01"):
        tb.read_tables(tmp_path, ROWS)


# A2
@pytest.fixture()
def cfg(tmp_path: Path, dev_years: Path) -> DataConfig:
    c = load_data_config()
    c.paths.yearly_parquet_dir = dev_years
    c.paths.processed_dir = tmp_path / "processed"
    c.paths.feature_registry = tmp_path / "feature_registry.csv"
    return c


def test_a2_prepare_never_opens_2014_or_later(cfg: DataConfig) -> None:
    with pytest.raises(Exception):  # noqa: B017  the later files really are broken
        pl.read_parquet(cfg.paths.yearly_parquet_dir / "issue_year=2014" / "part-0.parquet")
    r = run_prepare(cfg)
    state, outcomes = tb.read_tables(cfg.paths.processed_dir, ROWS)
    assert state.height == outcomes.height == 14
    assert state["issue_month"].max() == date(2013, 12, 1)
    assert r.loans_36m_up_to == {y: y - 2006 for y in range(2007, 2014)}
    assert all(f.exists() for f in r.files) and cfg.paths.feature_registry in r.files
