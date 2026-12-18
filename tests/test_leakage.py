"""Column verdicts, leakage signals, and what the structure check may touch. Made-up data only."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from lcrl.data.load import STRUCTURE_BLOCKED
from lcrl.data.parse import is_blank
from lcrl.eda import leakage as lk
from lcrl.eda import structure as st


def test_every_column_has_a_verdict() -> None:
    m = lk.load_meaning()
    assert len(m) == 142 == len({x.name for x in m})
    assert {x.bucket for x in m} == set(lk.BUCKETS)
    assert {x.final for x in m} == {"allow", "ban"}


def test_confirmed_table_has_69_allowed_and_73_banned() -> None:  # DEC-27
    final = [x.final for x in lk.load_meaning()]
    assert (final.count("allow"), final.count("ban")) == (69, 73)


def test_only_application_columns_are_allowed_and_signals_never_open_a_column() -> None:
    for x in lk.load_meaning():
        if x.final == "allow":
            assert x.bucket == "application" and x.verdict == "allow", x.name
        if x.final != x.verdict:
            assert x.note, f"{x.name}: changed without a reason"


def test_blocked_and_default_banned_columns_are_banned() -> None:
    final = {x.name: x.final for x in lk.load_meaning()}
    listed = {"funded_amnt", "funded_amnt_inv", "last_fico_range_high", "last_credit_pull_d",
              "installment", "id", "_row_index"}
    for c in STRUCTURE_BLOCKED | listed:  # DATA-03 default list is inside these two
        assert final[c] == "ban", c


def test_structure_check_never_asks_for_a_blocked_column() -> None:
    cols = st.structure_columns(lk.load_meaning())
    assert len(cols) == 142 - 33
    assert not set(cols) & STRUCTURE_BLOCKED


def test_home_ownership_none_is_a_category() -> None:
    assert is_blank(pl.Series("home_ownership", ["NONE", "RENT", None])).to_list() == [False, False, True]
    assert is_blank(pl.Series("title", ["None", "n/a"])).to_list() == [True, True]


def test_auc() -> None:
    y = np.array([0, 0, 1, 1])
    assert lk.auc(np.array([1.0, 2, 3, 4]), y) == 1.0
    assert lk.auc(np.array([1.0, 1, 1, 1]), y) == 0.5
    assert lk.auc(np.array([1.0, 3, 2, 4]), y) == 0.75
    assert math.isnan(lk.auc(np.array([1.0, 2]), np.array([0, 0])))


def test_is_default_merges_d9() -> None:
    s = pl.Series(["Fully Paid", "Charged Off", "Current", None,
                   "Does not meet the credit policy. Status:Charged Off"])
    assert lk.is_default(s).to_list() == [0, 1, None, None, 1]


def test_s3_compares_inside_a_year() -> None:
    # Both years: no gap inside. Pooled, the filled year has the higher default rate.
    blank = pl.Series([True] * 90 + [False] * 10 + [True] * 10 + [False] * 90)
    y = pl.Series(([0] * 9 + [1]) * 10 + ([0] * 5 + [1] * 5) * 10)
    year = pl.Series([2012] * 100 + [2013] * 100)
    gap, n_with, n_without = lk.s3_gap(blank, y, year)
    assert gap == pytest.approx(0) and (n_with, n_without) == (100, 100)


def test_s4_finds_introduction_month_and_earlier_values() -> None:
    month = pl.Series([date(2012, m, 1) for m in (1, 2, 3, 4) for _ in range(100)])
    blank = pl.Series([True] * 98 + [False] * 2 + [True] * 100 + [False] * 200)
    start, usual, early = lk.s4_early(blank, month)
    assert (start, usual, early) == (date(2012, 3, 1), 0.51, 2)


def test_first_filled_month() -> None:
    t = pl.DataFrame({"month": [date(2012, m, 1) for m in (1, 2, 3, 4)],
                      "loans": [100] * 4, "blank": [100, 80, 2, 0]})
    assert st.first_filled_month(t) == date(2012, 3, 1)
    assert st.first_filled_month(t.with_columns(pl.lit(100).alias("blank"))) is None
