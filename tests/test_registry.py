"""Feature registry (DATA-03, DEC-17, DEC-27, DEC-33): tests R1-R3, R6-R9 of the M1b plan.

Every rule is also tried on an input that breaks it: a check that lets it pass proves nothing.
R5 is in test_tables.py. R4 comes with the preprocessing (session 3).
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

from lcrl.config import load_data_config
from lcrl.data import registry as rg
from lcrl.data.tables import prepare_values
from lcrl.eda.leakage import load_meaning
from lcrl.eda.simple_models import RAW_INPUTS, base_inputs


@pytest.fixture()
def rows() -> list[rg.Feature]:
    """The committed file, not a freshly built one."""
    return rg.read_registry(load_data_config().paths.feature_registry)


def derived(name: str, *ingredients: str, allowed: bool = True, scope: str = "row") -> rg.Feature:
    return rg.Feature(name, "derived", ingredients, "made up", scope, allowed, "test")


def test_committed_file_is_what_the_code_builds(rows) -> None:
    assert rows == rg.build_registry()


# R1
def test_r1_every_raw_column_with_the_confirmed_verdict(rows) -> None:
    rg.check_raw_columns(rows, load_meaning())
    verdicts = [r.allowed for r in rows if r.kind == "raw"]
    assert (verdicts.count(True), verdicts.count(False)) == (69, 73)
    assert [r.name for r in rows if r.kind == "derived"] == [
        "fico_avg", "credit_history_months", "installment_requested", "payment_to_income"]


def test_r1_catches_a_missing_or_changed_or_repeated_column(rows) -> None:
    flipped = [replace(r, allowed=True) if r.name == "funded_amnt" else r for r in rows]
    for bad in (rows[1:], flipped, [*rows, rows[0]]):
        with pytest.raises(rg.RegistryError):
            rg.check_raw_columns(bad, load_meaning())


# R2
def test_r2_inputs_are_registered_and_allowed(rows) -> None:
    f = rg.load_features()
    rg.check_inputs(f, rows)
    assert len(f.credit_model) == 20 and f.credit_model == f.rl_policy  # DEC-33
    assert f.m4_candidates == ["payment_to_income", "mths_since_last_delinq"]


@pytest.mark.parametrize("bad", ["funded_amnt", "issue_d", "id", "installment", "not_registered"])
@pytest.mark.parametrize("where", ["credit_model", "rl_policy", "m4_candidates"])
def test_r2_catches_banned_and_unregistered(rows, bad: str, where: str) -> None:
    f = rg.load_features()
    with pytest.raises(rg.RegistryError, match=bad):
        rg.check_inputs(f.model_copy(update={where: [*getattr(f, where), bad]}), rows)


# R3
def test_r3_no_banned_ingredient_all_the_way_down(rows) -> None:
    rg.check_ingredients(rows)
    assert rg.raw_ingredients("payment_to_income", rows) == {
        "loan_amnt", "int_rate", "term", "annual_inc"}


@pytest.mark.parametrize("added", [
    [derived("funded_share", "funded_amnt", "loan_amnt")],
    [derived("funded_share", "funded_amnt", "loan_amnt", allowed=False),
     derived("second_step", "funded_share", "annual_inc")],
    [derived("payment_raw", "installment", "annual_inc")],
    [derived("is_policy_noncompliant", "loan_status")],
    [derived("a", "b"), derived("b", "a")],
    [derived("uses_unknown", "not_registered")],
    [derived("from_nothing")],
], ids=["banned", "two steps", "raw installment", "D9 tag", "circle", "unregistered", "none given"])
def test_r3_catches(rows, added: list[rg.Feature]) -> None:
    with pytest.raises(rg.RegistryError):
        rg.check_ingredients([*rows, *added])


def test_r3_a_banned_variable_may_be_registered_as_banned(rows) -> None:
    rg.check_ingredients([*rows, derived("is_policy_noncompliant", "loan_status", allowed=False)])


# R6
def test_r6_issue_month_is_used_by_credit_history_only(rows) -> None:
    assert [r.name for r in rows if "issue_d" in r.ingredients] == ["credit_history_months"]
    with pytest.raises(rg.RegistryError, match="issue_year"):
        rg.check_ingredients([*rows, derived("issue_year", "issue_d")])


# R7
@pytest.fixture()
def values(raw) -> pl.DataFrame:
    return prepare_values(raw([
        {},
        {"loan_amnt": "35000", "int_rate": "7.5%", "term": " 60 months", "annual_inc": "0"},
        {"earliest_cr_line": None, "annual_inc": None},
        {"int_rate": "0%", "fico_range_low": "660", "fico_range_high": "664"},
    ]))[0]


def test_r7_registered_ingredients_are_enough(values) -> None:
    done = rg.add_derived(values)
    for d in rg.DERIVED:
        assert d.compute(done.select(d.ingredients)).to_list() == done[d.name].to_list()


def test_r7_catches_an_ingredient_that_is_not_registered(values) -> None:
    hidden = rg.Derived("x", ("loan_amnt",), "loan_amnt", pl.col("loan_amnt") / pl.col("annual_inc"), "-")
    with pytest.raises(rg.RegistryError, match="annual_inc"):
        rg.add_derived(values, [hidden])


def test_derived_values(values) -> None:
    out = rg.add_derived(values)
    assert out["fico_avg"].to_list() == [702, 702, 702, 662]
    assert out["credit_history_months"].to_list() == [143, 143, None, 143]
    pay = out["installment_requested"].to_list()
    assert pay[0] == pytest.approx(332.14, abs=0.01)     # 10,000 requested, not 9,000 funded
    assert pay[3] == pytest.approx(10000 / 36)
    assert out["payment_to_income"].to_list() == [pytest.approx(pay[0] / 5000), None, None,
                                                  pytest.approx(pay[3] / 5000)]


def test_derived_values_match_the_eda(raw) -> None:
    r = raw([{}, {"term": " 60 months", "earliest_cr_line": "Mar-1995"}])
    eda, now = base_inputs(r.select([*RAW_INPUTS, "issue_d"])), rg.add_derived(prepare_values(r)[0])
    for c in ("credit_history_months", "installment_requested"):
        assert now[c].to_list() == eda[c].to_list()


# R8
def test_r8_row_variables_need_one_loan_only(values) -> None:
    for d in rg.DERIVED:
        rg.check_row_scope(d, rg.add_derived(values))


def test_r8_catches_a_statistic_registered_as_row(values) -> None:
    d = rg.Derived("x", ("loan_amnt",), "-", pl.col("loan_amnt") - pl.col("loan_amnt").mean(), "-")
    with pytest.raises(rg.RegistryError, match="row"):
        rg.check_row_scope(d, values)


# R9
def test_r9_rl_knows_nothing_the_credit_model_does_not(rows) -> None:
    f = rg.load_features()
    rg.check_same_information(f, rows)
    ok = f.model_copy(update={"rl_policy": [*f.rl_policy, "payment_to_income"]})
    rg.check_same_information(ok, rows)
    bad = f.model_copy(update={"rl_policy": [*f.rl_policy, "mths_since_last_delinq"]})
    with pytest.raises(rg.RegistryError, match="mths_since_last_delinq"):
        rg.check_same_information(bad, rows)
