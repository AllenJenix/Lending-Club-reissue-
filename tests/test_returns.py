"""R-B loan returns and p_t against hand-calculated loans (RL-03, R-B part). Made-up data only."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from lcrl.returns.cohort import cohort_returns, cohort_sharpe, monthly_risk_free
from lcrl.returns.irr import irr_case_counts, loan_irr

JAN = date(2010, 1, 1)


def loan(funded=1000.0, inst=100.0, total=0.0, rec=0.0, last: date | None = None,
         issue: date | None = JAN) -> dict:
    return {"funded_amnt": funded, "installment": inst, "total_pymnt": total, "recoveries": rec,
            "issue_month": issue, "last_pymnt_month": last}


def run(*loans: dict, fee=0.0, lag=0) -> pl.DataFrame:
    schema = {"funded_amnt": pl.Float64, "installment": pl.Float64, "total_pymnt": pl.Float64,
              "recoveries": pl.Float64, "issue_month": pl.Date, "last_pymnt_month": pl.Date}
    return loan_irr(pl.DataFrame(list(loans), schema=schema), fee, lag)


def annual(monthly: float) -> float:
    return (1 + monthly) ** 12 - 1


def one(*args, **kw) -> tuple[float, str]:
    r = run(*args, **kw)
    return r["irr"][0], r["irr_case"][0]


def test_normal_loan() -> None:
    # 100 * (1/1.1 + 1/1.1^2) = 173.5537..., so two payments of 100 earn 10% a month.
    irr, case = one(loan(funded=100 / 1.1 + 100 / 1.21, total=200, last=date(2010, 3, 1)))
    assert irr == pytest.approx(annual(0.10)) and case == "normal"


def test_36_month_loan_returns_its_contract_rate() -> None:
    r = 0.01
    inst = 1000 * r / (1 - (1 + r) ** -36)
    irr, _ = one(loan(inst=inst, total=36 * inst, last=date(2013, 1, 1)))
    assert irr == pytest.approx(annual(r))


def test_service_fee_is_taken_from_every_cash_flow() -> None:
    # One payment of 1111.11.. after one month; 1% fee leaves 1100 -> 10% a month.
    irr, _ = one(loan(total=1100 / 0.99, last=date(2010, 2, 1)), fee=0.01)
    assert irr == pytest.approx(annual(0.10))


def test_early_payoff_puts_the_balance_in_the_last_month() -> None:
    # 100 in month 1, then 990 in month 2: 1000 = 100/v + 990/v^2 -> v = 1.0462...
    v = (100 + np.sqrt(100**2 + 4 * 1000 * 990)) / 2000
    irr, case = one(loan(total=1090, last=date(2010, 3, 1)))
    assert irr == pytest.approx(v**12 - 1) and case == "normal"
    # Spreading it evenly (545 + 545) would overstate the return.
    u = (545 + np.sqrt(545**2 + 4 * 1000 * 545)) / 2000
    assert irr < u**12 - 1


def test_default_without_recovery_is_negative() -> None:
    # Pays 100 in months 1 and 2, then nothing: 1000 = 100/v + 100/v^2.
    v = (100 + np.sqrt(100**2 + 4 * 1000 * 100)) / 2000
    irr, _ = one(loan(total=200, last=date(2010, 3, 1)))
    assert irr == pytest.approx(v**12 - 1) and irr < 0


def test_negative_balance_switches_to_equal_payments() -> None:
    # 3 months held but only 150 received: 150 - 2*100 < 0 -> 50 a month.
    irr, case = one(loan(funded=50 / 1.1 + 50 / 1.21 + 50 / 1.331, total=150, last=date(2010, 4, 1)))
    assert irr == pytest.approx(annual(0.10)) and case == "uniform"


def test_recovery_lag_moves_only_the_recovery() -> None:
    # 100 at month 1, recovery 121 (part of total_pymnt 221) at month 1 + L.
    funded_l1 = 100 / 1.1 + 121 / 1.21
    at = {"total": 221, "rec": 121, "last": date(2010, 2, 1)}
    assert one(loan(funded=funded_l1, **at), lag=1)[0] == pytest.approx(annual(0.10))
    assert one(loan(funded=221 / 1.1, **at), lag=0)[0] == pytest.approx(annual(0.10))
    lags = [one(loan(**at), lag=k)[0] for k in (0, 3)]
    assert lags[0] < lags[1]  # a loss spread over more months is a smaller loss per year


def test_never_paid_loan() -> None:
    # Only a recovery of 500 on 1000. L = 0 is treated as month 1; L = 3 as month 3.
    irr0, case = one(loan(total=500, rec=500), lag=0)
    assert irr0 == pytest.approx(0.5**12 - 1) and case == "no_payment"
    assert one(loan(total=500, rec=500), lag=3)[0] == pytest.approx(0.5**4 - 1)


def test_nothing_received_is_minus_100_percent() -> None:
    assert one(loan()) == (-1.0, "total_loss")
    assert one(loan(last=date(2010, 5, 1))) == (-1.0, "total_loss")


def test_same_month_payment_counts_as_one_month() -> None:
    r = run(loan(total=1010, last=JAN))
    assert r["months_held"][0] == 1 and r["irr"][0] == pytest.approx(annual(0.01))


def test_zero_return_and_tiny_receipt_are_solved() -> None:
    assert one(loan(total=1000, last=date(2010, 11, 1)))[0] == pytest.approx(0.0, abs=1e-9)
    irr, _ = one(loan(funded=35000, inst=1200, total=0.01, last=date(2016, 1, 1)))
    assert -1 <= irr < -0.8


def test_missing_input_is_counted_not_dropped() -> None:
    r = run(loan(total=1010, last=JAN), loan(inst=None), loan(issue=None),
            loan(total=5, rec=9, last=JAN), loan(total=50), loan(total=1, last=date(2009, 1, 1)))
    assert r.height == 6
    assert r["irr"].null_count() == 2
    c = irr_case_counts(r)
    assert c["missing_input"] == 2
    assert c["recoveries_above_total_pymnt"] == 1
    assert c["paid_but_no_last_pymnt_month"] == 1
    assert c["last_pymnt_before_issue"] == 1
    assert sum(c[k] for k in ("normal", "uniform", "no_payment", "total_loss", "missing_input")) == 6


def test_vectorized_matches_direct_discounting() -> None:
    rng = np.random.default_rng(0)
    for lag in (0, 3):
        for _ in range(100):
            m = int(rng.integers(1, 40))
            inst, rec = 100.0, float(rng.choice([0, 80]))
            final = float(rng.uniform(0, 2500))
            total = (m - 1) * inst + final + rec
            last = date(2010 + m // 12, m % 12 + 1, 1)
            irr, _ = one(loan(total=total, rec=rec, last=last), fee=0.01, lag=lag)
            r = (1 + irr) ** (1 / 12) - 1
            pv = sum(inst / (1 + r) ** k for k in range(1, m))
            pv += final / (1 + r) ** m + rec / (1 + r) ** (m + lag)
            assert 0.99 * pv == pytest.approx(1000, rel=1e-6)


# --- p_t and Sharpe ---

def test_risk_free_uses_the_15th_then_the_median(tmp_path) -> None:
    f = tmp_path / "DTB3.csv"
    f.write_text("observation_date,DTB3\n2010-01-14,9\n2010-01-15,2.0\n2010-01-18,\n"
                 "2010-02-12,1.0\n2010-02-15,\n2010-02-16,4.0\n2010-02-17,3.0\n")
    assert monthly_risk_free(f)["rf"].to_list() == pytest.approx([0.02, 0.03])


def test_cohort_return_is_amount_weighted_excess() -> None:
    feb = date(2010, 2, 1)
    loans = pl.DataFrame({"issue_month": [feb, JAN, JAN, JAN], "funded_amnt": [500., 100, 300, 600],
                          "irr": [0.05, 0.10, 0.02, -1.0]})
    rf = pl.DataFrame({"issue_month": [JAN, feb], "rf": [0.01, 0.02]})
    b0 = cohort_returns(loans, rf)
    # Jan: (100*0.09 + 300*0.01 + 600*-1.01) / 1000 = -0.594; Feb: 0.03
    assert b0["p"].to_list() == pytest.approx([-0.594, 0.03])
    # Rejecting the bad loan: (9 + 3) / 400 = 0.03. Rejected loans are left out, not set to 0.
    pol = cohort_returns(loans, rf, np.array([True, True, True, False]))
    assert pol["p"].to_list() == pytest.approx([0.03, 0.03])
    assert pol["volume_share"].to_list() == pytest.approx([0.4, 1.0])
    with pytest.raises(ValueError, match="without any approved"):
        cohort_returns(loans, rf, np.array([False, True, True, True]))
    with pytest.raises(ValueError, match="risk-free"):
        cohort_returns(loans, rf.head(1))
    with pytest.raises(ValueError, match="missing IRR"):
        cohort_returns(loans.with_columns(pl.lit(None, pl.Float64).alias("irr")), rf)


def test_cohort_sharpe_uses_t_minus_1() -> None:
    # 1, 2, 3: mean 2, sample sd 1 -> 2.0 (dividing by T would give 2.449)
    assert cohort_sharpe(np.array([0.01, 0.02, 0.03])) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cohort_sharpe(np.array([0.1, 0.1, 0.1]))
