"""Monthly cohort return p_t and the issue-month cohort Sharpe (DEC-11, EVAL-02).

p_t = funded-amount-weighted mean of (loan IRR - risk-free rate of the issue month) over the
loans a policy approved among those issued in month t. It is already an annual rate, so the
Sharpe is never multiplied by sqrt(12).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def monthly_risk_free(dtb3_csv: Path) -> pl.DataFrame:
    """Month and annual rate as a decimal: the 15th's DTB3, else the month's median (DATA-09)."""
    df = pl.read_csv(dtb3_csv, schema_overrides={"observation_date": pl.Date, "DTB3": pl.Float64})
    return (
        df.drop_nulls("DTB3")
        .with_columns(pl.col("observation_date").dt.truncate("1mo").alias("issue_month"))
        .group_by("issue_month")
        .agg(
            pl.col("DTB3").filter(pl.col("observation_date").dt.day() == 15).first().alias("mid"),
            pl.col("DTB3").median().alias("median"),
        )
        .select("issue_month", (pl.coalesce("mid", "median") / 100).alias("rf"))
        .sort("issue_month")
    )


def cohort_returns(loans: pl.DataFrame, risk_free: pl.DataFrame,
                   approved: np.ndarray | None = None) -> pl.DataFrame:
    """One row per issue month: p_t, approved count and amount, share of the month's amount.

    `loans` needs issue_month, funded_amnt, irr. `approved` is a True/False per loan (None: all,
    which is policy B0). Loans without an IRR must be removed, and counted, by the caller first.
    """
    mask = np.ones(loans.height, dtype=bool) if approved is None else np.asarray(approved)
    if mask.dtype != bool or mask.shape != (loans.height,):
        raise ValueError("approved must be one True/False per loan")
    if loans.select(pl.col("issue_month", "funded_amnt", "irr").null_count()).sum_horizontal()[0]:
        raise ValueError("loans with a missing IRR, amount or month: remove and count them first")
    df = loans.select("issue_month", "funded_amnt", "irr").with_columns(
        pl.Series("approved", mask)
    ).join(risk_free, on="issue_month", how="left")
    if df["rf"].null_count():
        raise ValueError("no risk-free rate for some issue months")
    w = pl.col("funded_amnt").filter(pl.col("approved"))
    excess = (pl.col("irr") - pl.col("rf")).filter(pl.col("approved"))
    out = df.group_by("issue_month").agg(
        ((w * excess).sum() / w.sum()).alias("p"),
        pl.col("approved").sum().alias("n_approved"),
        w.sum().alias("amount_approved"),
        (w.sum() / pl.col("funded_amnt").sum()).alias("volume_share"),
    ).sort("issue_month")
    if (out["n_approved"] == 0).any():
        raise ValueError("a month without any approved loan has no p_t")
    return out


def cohort_sharpe(p: np.ndarray) -> np.ndarray | float:
    """mean / sample standard deviation (divide by T-1) over the last axis."""
    p = np.asarray(p, dtype=float)
    if p.shape[-1] < 2 or not np.isfinite(p).all():
        raise ValueError("cohort Sharpe needs at least 2 months and no missing values")
    sd = p.std(axis=-1, ddof=1)
    if np.any(sd <= 1e-14 * np.abs(p).max()):
        raise ValueError("p_t does not vary, so the Sharpe is undefined")
    s = p.mean(axis=-1) / sd
    return float(s) if s.ndim == 0 else s
