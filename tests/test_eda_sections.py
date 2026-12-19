"""Sections 2-4 of the EDA and the gauge models. Made-up data only."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from lcrl.eda import derived
from lcrl.eda import simple_models as sm
from lcrl.eda.drift import rate_table_changes
from lcrl.eda.label import shares
from lcrl.eda.leakage import load_meaning
from lcrl.eda.realized import pooled_irr
from lcrl.returns.irr import loan_irr


def raw_loans(n: int = 4) -> pl.DataFrame:
    """Raw text columns, as the loader returns them."""
    values = {
        "loan_amnt": "10000", "int_rate": " 12.0%", "annual_inc": "60000", "dti": "10",
        "delinq_2yrs": "0", "fico_range_low": "700", "fico_range_high": "704",
        "inq_last_6mths": "1", "open_acc": "8", "pub_rec": "0", "revol_bal": "5000",
        "revol_util": "40%", "total_acc": "20", "home_ownership": "RENT",
        "verification_status": "Verified", "purpose": "car", "term": "36 months", "grade": "B",
        "sub_grade": "B2", "emp_length": "< 1 year", "earliest_cr_line": "Jan-2000", "issue_d": "Mar-2011",
    }
    return pl.DataFrame({k: [v] * n for k, v in values.items()})


# --- label ---

def test_month_shares_by_hand() -> None:
    k = pl.Series([1, 6, 7, 12, 13, None])
    assert shares(k, (6, 12)) == pytest.approx([0.4, 0.4, 0.2])  # the null is left out


# --- changes over time ---

def test_rate_table_change_needs_half_of_the_sub_grades() -> None:
    def month(m: int, rates: dict[str, float]) -> list[dict]:
        return [{"month": date(2010, m, 1), "sub_grade": g, "int_rate": r} for g, r in rates.items()]

    df = pl.DataFrame(
        month(1, {"A1": 6.0, "A2": 7.0, "A3": 8.0}) + month(2, {"A1": 6.0, "A2": 7.0, "A3": 8.5})
        + month(3, {"A1": 5.0, "A2": 6.0, "A3": 8.5}))
    assert rate_table_changes(df) == [date(2010, 3, 1)]


# --- pooled IRR ---

def test_pooled_irr_of_one_loan_is_its_own_irr() -> None:
    cases = [(2000, 180, 2100, 0, 12), (2000, 180, 700, 100, 6), (2000, 180, 300, 300, None)]
    for funded, inst, total, rec, held in cases:
        last = None if held is None else date(2011 + (held >= 12), held % 12 + 1, 1)
        one = pl.DataFrame({
            "issue_month": [date(2011, 1, 1)], "last_pymnt_month": pl.Series([last], dtype=pl.Date),
            "funded_amnt": [float(funded)], "installment": [float(inst)],
            "total_pymnt": [float(total)], "recoveries": [float(rec)]})
        done = loan_irr(one, 0.01, 0)
        if done["irr"][0] > -0.99:
            assert pooled_irr(done, 0.01)["pooled"][0] == pytest.approx(done["irr"][0], abs=1e-6)


def test_pooled_irr_is_not_the_mean_of_annual_irrs() -> None:
    """An early default has an annual IRR near -100%, but costs the pool only its own principal."""
    two = pl.DataFrame({
        "issue_month": [date(2011, 1, 1)] * 2, "last_pymnt_month": [date(2014, 1, 1), date(2011, 2, 1)],
        "funded_amnt": [9000.0, 1000.0], "installment": [300.0, 33.0],
        "total_pymnt": [10800.0, 33.0], "recoveries": [0.0, 0.0]})
    done = loan_irr(two, 0.0, 0)
    mean = (done["irr"] * done["funded_amnt"]).sum() / 10000
    assert done["irr"][1] < -0.99 and pooled_irr(done, 0.0)["pooled"][0] > mean + 0.02


# --- model inputs ---

def test_the_22_inputs() -> None:
    x = sm.base_inputs(raw_loans())
    assert x.width == 22 and x.null_count().sum_horizontal()[0] == 0
    row = x.row(0, named=True)
    assert row[sm.RECOMPUTED] == pytest.approx(332.14, abs=0.01)  # 10,000 at 12% over 36 months
    assert row[sm.HISTORY] == 134 and row["sub_grade"] == 7 and row["emp_length"] == 0
    assert not {"installment", "issue_d", "earliest_cr_line", "funded_amnt"} & set(x.columns)


def test_inputs_refuse_a_banned_column(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sm, "RAW_INPUTS", (*sm.RAW_INPUTS, "funded_amnt"))
    with pytest.raises(ValueError, match="funded_amnt"):
        sm.base_inputs(raw_loans())


def test_categories_are_learned_on_the_training_part_only() -> None:
    train = pl.DataFrame({"p": ["a", "b", None], "v": [1.0, None, 3.0]})
    test = pl.DataFrame({"p": ["c", "b"], "v": [5.0, 6.0]})
    a, b = sm.matrices(train, test)
    assert a.shape == (3, 3) and b[:, :2].tolist() == [[0, 0], [0, 1]]  # "c" is unknown: all zero
    assert np.isnan(a[1, 2])


def test_no_loan_is_predicted_by_a_model_that_saw_it() -> None:
    x = pl.DataFrame({"i": [float(i) for i in range(53)]})

    def check(train: pl.DataFrame, y: np.ndarray, test: pl.DataFrame, _: int) -> np.ndarray:
        assert not set(train["i"]) & set(test["i"]) and len(y) == train.height
        assert (y == train["i"].to_numpy()).all()
        return test["i"].to_numpy()

    assert (sm.cross_predict(x, x["i"].to_numpy(), 1, 5, check) == x["i"].to_numpy()).all()


# --- derived variables ---

def test_candidates_by_hand() -> None:
    x = sm.base_inputs(raw_loans())
    row = x.select(c.value.alias(c.name) for c in (*derived.ADDED, derived.FICO_AVG)).row(0, named=True)
    assert row == pytest.approx({
        "payment_to_income": 332.143 / 5000, "loan_to_income": 1 / 6, "dti_after_loan": 10 + 6.64286,
        "revol_bal_to_income": 1 / 12, "revol_limit": 12500, "open_acc_share": 0.4, "fico_avg": 702}, abs=1e-4)


def test_candidates_stay_blank_when_they_cannot_be_computed() -> None:
    x = sm.base_inputs(raw_loans().with_columns(annual_inc=pl.lit("0"), revol_util=pl.lit("0%")))
    row = x.select(c.value.alias(c.name) for c in derived.ADDED).row(0, named=True)
    assert [k for k, v in row.items() if v is not None] == ["open_acc_share"]


def test_candidate_ingredients_are_allowed_and_complete() -> None:
    """A banned ingredient bans the derived variable (DEC-17)."""
    allowed = {m.name for m in load_meaning() if m.final == "allow"}
    x = sm.base_inputs(raw_loans())
    for c in (*derived.ADDED, derived.FICO_AVG):
        used = set(c.value.meta.root_names())
        if sm.RECOMPUTED in used:
            used = used - {sm.RECOMPUTED} | {"loan_amnt", "int_rate", "term"}
        assert used == set(c.ingredients) and used <= allowed & set(x.columns)


def test_candidates_use_one_loan_only() -> None:
    raw = raw_loans(3).with_columns(annual_inc=pl.Series(["30000", "60000", "90000"]))
    exprs = [c.value.alias(c.name) for c in (*derived.ADDED, derived.FICO_AVG)]
    whole = sm.base_inputs(raw).select(exprs)
    assert sm.base_inputs(raw[1:2]).select(exprs).equals(whole[1:2])


def test_logistic_learns_medians_and_scales_on_the_training_part_only() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(400, 2))
    y = (a[:, 0] + rng.normal(size=400) > 0).astype(int)
    a[:20, 1] = np.nan
    b = np.array([[1.0, np.nan], [-1.0, 0.5]])
    alone = sm.logistic(a, y, b[:1])
    assert sm.logistic(a, y, b)[0] == pytest.approx(alone[0]) and alone[0] > 0.5


def test_comparison_finds_a_real_column_and_not_a_copy() -> None:
    rng = np.random.default_rng(0)
    known, new = rng.normal(size=(2, 4000))
    y = (known + new + rng.normal(size=4000) > 0).astype(int)
    base, more, copy = (np.column_stack(c) for c in ((known,), (known, new), (known, known)))
    half = 2000
    _, res = derived.compare({k: (m[:half], m[half:]) for k, m in (("new", more), ("copy", copy))},
                             (base[:half], base[half:]), y[:half], y[half:], sm.logistic, 20, 1)
    assert res["new"].passes and res["new"].gain > 0.05
    assert not res["copy"].passes and abs(res["copy"].gain) < 1e-3


def test_decision_rules() -> None:
    names = [*(c.name for c in derived.ADDED), derived.TOGETHER, derived.PLACEBO, "fico_avg",
             *(f"-{c}" for c in derived.REMOVED)]
    flat, good, best = derived.Change(0.0, 0.0003), derived.Change(0.002, 0.0005), derived.Change(0.003, 0.0005)
    noisy, small = derived.Change(0.004, 0.003), derived.Change(0.0005, 0.0001)
    trees, logit = dict.fromkeys(names, flat), dict.fromkeys(names, flat)
    trees |= {"loan_to_income": good, "dti_after_loan": best, "revol_limit": noisy, "open_acc_share": small}
    logit |= {"payment_to_income": best, "revol_bal_to_income": good}
    out = derived.decide({derived.TREES: trees, derived.LOGISTIC: logit})
    assert out["dti_after_loan"] == "채택" and out["revol_bal_to_income"].startswith("RL용 후보")
    assert "겹쳐서" in out["loan_to_income"] and "겹쳐서" in out["payment_to_income"]
    assert out["revol_limit"] == out["open_acc_share"] == "버림"
    assert out["fico_avg"].startswith("채택") and out[f"-{sm.HISTORY}"] == "유지"
    with pytest.raises(ValueError, match="random"):
        derived.decide({derived.TREES: trees | {derived.PLACEBO: good}, derived.LOGISTIC: logit})
