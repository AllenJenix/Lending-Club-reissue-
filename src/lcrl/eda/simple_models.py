"""Untuned models used only inside the EDA: the exam gauge (DEC-25) and section 5.

Settings were fixed before any result was seen: XGBoost defaults, one fixed seed, CPU. Not the
project's credit model (M3) and never a source of reported performance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl

from lcrl.data.parse import is_blank, parse_month, parse_number
from lcrl.eda.leakage import load_meaning

# The 22 inputs of plan B-5. `installment` is recomputed from the requested amount (DEC-27), and
# `earliest_cr_line` enters as the length of the credit history (the only use of `issue_d`).
NUMBER_INPUTS = (
    "loan_amnt", "int_rate", "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
)
CATEGORY_INPUTS = ("home_ownership", "verification_status", "purpose")
OTHER_INPUTS = ("term", "grade", "sub_grade", "emp_length", "earliest_cr_line")
RAW_INPUTS = (*NUMBER_INPUTS, *CATEGORY_INPUTS, *OTHER_INPUTS)
RECOMPUTED = "installment_requested"
HISTORY = "credit_history_months"


def monthly_payment(amount: pl.Expr, rate_percent: pl.Expr, months: pl.Expr) -> pl.Expr:
    """Level monthly payment of a loan; with no interest, the amount split evenly."""
    r = rate_percent / 1200
    return pl.when(r == 0).then(amount / months).otherwise(amount * r / (1 - (1 + r) ** -months))


def base_inputs(raw: pl.DataFrame) -> pl.DataFrame:
    """The 22 inputs, one row per loan, using values of that loan only. Needs RAW_INPUTS + issue_d."""
    allowed = {m.name for m in load_meaning() if m.final == "allow"}
    banned = [c for c in RAW_INPUTS if c not in allowed]
    if banned:
        raise ValueError(f"columns not allowed as inputs (DEC-27): {banned}")
    history = (parse_month(raw["issue_d"])[0], parse_month(raw["earliest_cr_line"])[0])
    months = [s.dt.year().cast(pl.Int32) * 12 + s.dt.month() for s in history]
    years = raw["emp_length"].str.replace("< 1", "0", literal=True).str.extract(r"(\d+)")
    out = pl.DataFrame([
        *(parse_number(raw[c])[0] for c in NUMBER_INPUTS),
        raw["term"].str.extract(r"(\d+)").cast(pl.Float64).alias("term"),
        raw["grade"].replace_strict({g: i for i, g in enumerate("ABCDEFG")}, return_dtype=pl.Float64),
        raw["sub_grade"].replace_strict(
            {f"{g}{k}": 5 * i + k for i, g in enumerate("ABCDEFG") for k in range(1, 6)},
            return_dtype=pl.Float64),
        years.cast(pl.Float64).alias("emp_length"),
        (months[0] - months[1]).cast(pl.Float64).alias(HISTORY),
        *(pl.select(pl.when(~is_blank(raw[c])).then(raw[c]).alias(c)).to_series() for c in CATEGORY_INPUTS),
    ])
    return out.with_columns(
        monthly_payment(pl.col("loan_amnt"), pl.col("int_rate"), pl.col("term")).alias(RECOMPUTED))


def matrices(train: pl.DataFrame, test: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Numbers as they are (missing stays missing); categories one-hot, learned on `train` only."""
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for c in train.columns:
        if train[c].dtype == pl.String:
            for v in sorted(train[c].drop_nulls().unique().to_list()):
                blocks.append(tuple((x[c] == v).fill_null(False).to_numpy().astype(float) for x in (train, test)))
        else:
            blocks.append(tuple(x[c].cast(pl.Float64).fill_null(float("nan")).to_numpy() for x in (train, test)))
    a, b = zip(*blocks, strict=True)
    return np.column_stack(a), np.column_stack(b)


def predict_default(train: pl.DataFrame, y: np.ndarray, test: pl.DataFrame, seed: int) -> np.ndarray:
    from xgboost import XGBClassifier

    a, b = matrices(train, test)
    return XGBClassifier(random_state=seed, device="cpu").fit(a, y).predict_proba(b)[:, 1].astype(float)


def predict_return(train: pl.DataFrame, y: np.ndarray, test: pl.DataFrame, seed: int) -> np.ndarray:
    from xgboost import XGBRegressor

    a, b = matrices(train, test)
    return XGBRegressor(random_state=seed, device="cpu").fit(a, y).predict(b).astype(float)


def cross_predict(inputs: pl.DataFrame, y: np.ndarray, seed: int, n_folds: int,
                  predict: Callable[[pl.DataFrame, np.ndarray, pl.DataFrame, int], np.ndarray]) -> np.ndarray:
    """Every loan is predicted by a model that did not see it.

    Random split: the one exception to "split by time" (absolute rule 3), allowed by DEC-25 for
    the gauge only, because the gauge wants an unfairly good filter on purpose.
    """
    fold = np.random.default_rng(seed).permutation(inputs.height) % n_folds
    out = np.empty(inputs.height)
    for k in range(n_folds):
        test = fold == k
        out[test] = predict(inputs.filter(~test), y[~test], inputs.filter(test), seed)
    return out


# --- section 5 (derived variables) ---
# The gauge's default XGBoost overfits 17,000 loans (worse than the rate alone), so section 5 uses
# these two. Fixed on <=2010 -> 2011 with the 22 inputs, before any candidate was tried (eda.md 8.2).

def shallow_trees(a: np.ndarray, y: np.ndarray, b: np.ndarray, threads: int = 4) -> np.ndarray:
    from xgboost import XGBClassifier

    model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, device="cpu", n_jobs=threads)
    return model.fit(a, y).predict_proba(b)[:, 1].astype(float)


def logistic(a: np.ndarray, y: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Logistic regression. Medians, missing flags, means and scales are learned on `a` only."""
    from sklearn.linear_model import LogisticRegression

    median, flagged = np.nanmedian(a, axis=0), np.isnan(a).any(axis=0)

    def fill(m: np.ndarray) -> np.ndarray:
        blank = np.isnan(m)
        return np.column_stack([np.where(blank, median, m), blank[:, flagged].astype(float)])

    a, b = fill(a), fill(b)
    mean, scale = a.mean(axis=0), a.std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(max_iter=1000).fit((a - mean) / scale, y)
    return model.predict_proba((b - mean) / scale)[:, 1].astype(float)
