"""Return definition R-B: annualized approximate IRR after the investor service fee (spec 7.2).

PROVISIONAL until M2 (decisions.md, "M1a p_t 임시 계산"):
- money received P = `total_pymnt`, assumed to already include `recoveries`
  (checked against the data in M1a step 4; rows where that is impossible are counted here);
- the service fee also applies to recoveries;
- recovery lag L = 0 months (L = 3 reported next to it).

Cash flows of one loan held for m months (issue month to last payment month, at least 1):
  months 1..m-1   installment
  month  m        P - recoveries - (m-1) * installment
  month  m+L      recoveries
Exceptions:
  month-m amount < 0      equal payments (P - recoveries) / m instead            -> "uniform"
  no last payment month   everything received arrives at month max(L, 1)         -> "no_payment"
  nothing received        IRR = -100%                                            -> "total_loss"
  an input is missing     no IRR; counted, never dropped silently                -> "missing_input"
"""

from __future__ import annotations

import numpy as np
import polars as pl

NORMAL, UNIFORM, NO_PAYMENT = "normal", "uniform", "no_payment"
TOTAL_LOSS, MISSING_INPUT = "total_loss", "missing_input"

REQUIRED = ("funded_amnt", "installment", "total_pymnt", "recoveries", "issue_month")
INPUT_COLUMNS = (*REQUIRED, "last_pymnt_month")

_BISECTION_STEPS = 80


def _present_value(y: np.ndarray, inst: np.ndarray, n_inst: np.ndarray, last: np.ndarray,
                   m: np.ndarray, rec: np.ndarray, m_rec: np.ndarray) -> np.ndarray:
    """Value today of the cash flows at monthly rate r, with y = ln(1 + r)."""
    with np.errstate(all="ignore"):
        small = np.abs(y) < 1e-12
        safe = np.where(small, 1.0, y)
        annuity = np.where(
            small, n_inst, np.exp(-safe) * np.expm1(-n_inst * safe) / np.expm1(-safe)
        )
        pv = np.where((inst > 0) & (n_inst > 0), inst * annuity, 0.0)
        pv = pv + np.where(last > 0, last * np.exp(-m * y), 0.0)
        return pv + np.where(rec > 0, rec * np.exp(-m_rec * y), 0.0)


def _solve_annual_irr(funded: np.ndarray, inst: np.ndarray, n_inst: np.ndarray, last: np.ndarray,
                      m: np.ndarray, rec: np.ndarray, m_rec: np.ndarray) -> np.ndarray:
    """Bisection. Present value falls as the rate rises, so there is exactly one root.

    Bracket: if everything received came at month 1, 1 + r = received / funded; if it all came in
    the final month n, 1 + r = (received / funded) ** (1 / n). The truth lies between the two.
    """
    y_first = np.log((inst * n_inst + last + rec) / funded)
    y_last = y_first / np.maximum(m, np.where(rec > 0, m_rec, 1.0))
    lo, hi = np.minimum(y_first, y_last) - 1e-9, np.maximum(y_first, y_last) + 1e-9
    for _ in range(_BISECTION_STEPS):
        mid = (lo + hi) / 2
        too_low = _present_value(mid, inst, n_inst, last, m, rec, m_rec) > funded
        lo, hi = np.where(too_low, mid, lo), np.where(too_low, hi, mid)
    return np.expm1(12 * (lo + hi) / 2)


def loan_irr(loans: pl.DataFrame, fee: float, recovery_lag_months: int) -> pl.DataFrame:
    """Add `irr` (annual, decimal, after fee), `months_held` and `irr_case` to each loan.

    Needs INPUT_COLUMNS: amounts as numbers, months as the first day of the month.
    A missing `last_pymnt_month` means the borrower never paid; other missing inputs give no IRR.
    """
    if not 0 <= fee < 1:
        raise ValueError(f"fee must be in [0, 1): {fee}")
    if recovery_lag_months < 0:
        raise ValueError(f"recovery_lag_months must be >= 0: {recovery_lag_months}")
    missing_cols = [c for c in INPUT_COLUMNS if c not in loans.columns]
    if missing_cols:
        raise KeyError(f"missing columns: {missing_cols}")

    def month_no(c: str) -> pl.Expr:
        return pl.col(c).dt.year().cast(pl.Int64) * 12 + pl.col(c).dt.month()

    t = loans.select(
        *(pl.col(c).cast(pl.Float64) for c in REQUIRED[:4]),
        (month_no("last_pymnt_month") - month_no("issue_month")).cast(pl.Float64).alias("gap"),
        pl.col("issue_month").is_null().alias("no_issue"),
        pl.col("last_pymnt_month").is_null().alias("never_paid"),
    )
    funded, inst, total, rec = (t[c].to_numpy() for c in REQUIRED[:4])
    never_paid = t["never_paid"].to_numpy()
    ok = np.isfinite(funded) & np.isfinite(inst) & np.isfinite(total) & np.isfinite(rec)
    ok &= ~t["no_issue"].to_numpy()
    with np.errstate(invalid="ignore"):
        ok &= (funded > 0) & (inst >= 0) & (total >= 0) & (rec >= 0)

    m = np.maximum(np.where(never_paid, 1.0, t["gap"].to_numpy()), 1.0)
    rec_in = np.minimum(np.where(ok, rec, 0.0), np.where(ok, total, 0.0))
    main = np.where(ok, total, 0.0) - rec_in
    inst = np.where(ok, inst, 0.0)

    # Never paid: everything received arrives at once, at month max(L, 1). With L = 0 the spec
    # would put it at month 0, where no IRR exists (a minimum of 1 month, like m).
    rec_in = np.where(never_paid, rec_in + main, rec_in)
    main = np.where(never_paid, 0.0, main)
    m_rec = np.where(never_paid, max(recovery_lag_months, 1), m + recovery_lag_months)

    last = main - (m - 1) * inst
    uniform = ~never_paid & (last < 0)
    inst = np.where(never_paid, 0.0, np.where(uniform, main / m, inst))
    last = np.where(never_paid, 0.0, np.where(uniform, main / m, last))
    n_inst = np.where(never_paid, 0.0, m - 1)

    lost = ok & (main + rec_in <= 0)
    solve = ok & ~lost
    irr = np.full(len(loans), np.nan)
    irr[lost] = -1.0
    net = 1 - fee
    irr[solve] = _solve_annual_irr(
        funded[solve], net * inst[solve], n_inst[solve], net * last[solve], m[solve],
        net * rec_in[solve], m_rec[solve],
    )
    case = np.select(
        [~ok, lost, never_paid, uniform], [MISSING_INPUT, TOTAL_LOSS, NO_PAYMENT, UNIFORM], NORMAL
    )
    return loans.with_columns(
        pl.Series("irr", irr).fill_nan(None),
        pl.Series("months_held", m).cast(pl.Int32),
        pl.Series("irr_case", case.tolist(), dtype=pl.String),
    )


def irr_case_counts(loans: pl.DataFrame) -> dict[str, int]:
    """Counts to report with every R-B number (output of loan_irr)."""
    cases = loans["irr_case"]
    counts = {
        c: int((cases == c).sum())
        for c in (NORMAL, UNIFORM, NO_PAYMENT, TOTAL_LOSS, MISSING_INPUT)
    }
    # Signs that the provisional assumptions or the dates are wrong.
    counts["recoveries_above_total_pymnt"] = int(
        (loans["recoveries"] > loans["total_pymnt"]).sum()
    )
    counts["paid_but_no_last_pymnt_month"] = int(
        (loans["last_pymnt_month"].is_null() & (loans["total_pymnt"] > loans["recoveries"])).sum()
    )
    counts["last_pymnt_before_issue"] = int(
        (loans["last_pymnt_month"] < loans["issue_month"]).sum()
    )
    return counts
