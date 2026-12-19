"""Section 2 of the EDA: what the label means and when loans end (plan B-2 (2), 2007-2013 only)."""

from __future__ import annotations

import itertools
from pathlib import Path

import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.data.parse import parse_month, parse_number
from lcrl.data.status_table import D9_VALUES, NONTERMINAL_VALUES
from lcrl.eda.leakage import is_default

TERMS = (36, 60)
YEARS = range(2007, 2014)
# Months from the issue month to the last payment, right end included.
DEFAULT_BINS = (6, 12, 18, 24, 30, 36)
PAID_BINS = (12, 24, 35)


def month_number(s: pl.Series) -> pl.Series:
    return s.dt.year().cast(pl.Int32) * 12 + s.dt.month().cast(pl.Int32)


def label_table(yearly_dir: Path | None = None) -> pl.DataFrame:
    """One row per loan: status, label, term (number), months to the last payment."""
    raw = load_content(["issue_d", "term", "loan_status", "last_pymnt_d", "funded_amnt",
                        "total_rec_prncp"], yearly_dir=yearly_dir)
    issued, last = parse_month(raw["issue_d"])[0], parse_month(raw["last_pymnt_d"])[0]
    return pl.DataFrame({
        "year": raw["issue_year"], "status": raw["loan_status"],
        "term": raw["term"].str.extract(r"^(\d+)").cast(pl.Int32),
        "default": is_default(raw["loan_status"]),
        "d9": raw["loan_status"].is_in(D9_VALUES),
        "last": month_number(last) - month_number(issued),
        "funded": parse_number(raw["funded_amnt"])[0],
        "principal": parse_number(raw["total_rec_prncp"])[0],
    })


def shares(months: pl.Series, bins: tuple[int, ...]) -> list[float]:
    """Share of loans in each bin; the last one is "after the last edge", nulls are left out."""
    k = months.drop_nulls()
    edges = [-1, *bins, 10**6]
    return [float(((k > a) & (k <= b)).mean()) for a, b in itertools.pairwise(edges)]


def _in_year(y: int | None) -> pl.Expr:
    return pl.lit(True) if y is None else pl.col("year") == y


def _p(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _range_names(bins: tuple[int, ...]) -> list[str]:
    starts = [0, *(b + 1 for b in bins)]
    return [f"{a}\\~{b}" for a, b in zip(starts, bins, strict=False)] + [f"{starts[-1]}\\~"]


def section(cfg: DataConfig, _: EdaConfig) -> str:
    df = label_table(cfg.paths.yearly_parquet_dir)
    lines = ["### 상태 값과 label", "", "| `loan_status` | label | 36개월 | 60개월 |",
             "| --- | --- | ---: | ---: |"]
    for status in sorted(set(df["status"].unique()) | NONTERMINAL_VALUES):
        part = df.filter(pl.col("status") == status)
        label = "제외" if status in NONTERMINAL_VALUES else str(is_default(pl.Series([status]))[0])
        lines.append(f"| {status} | {label} | "
                     + " | ".join(f"{(part['term'] == t).sum():,}" for t in TERMS) + " |")
    full = df["principal"] >= df["funded"] - 1
    lines += ["", (f"원금을 다 갚았는데 부도인 대출 {int((full & (df['default'] == 1)).sum()):,}건, "
              f"원금이 남았는데 완납인 대출 {int((~full & (df['default'] == 0)).sum()):,}건.")]

    lines += ["", "### 발행 연도와 만기별 부도율", "",
              "| 발행 연도 | 36개월 건수 | 부도율 | D9를 뺀 부도율 | 60개월 건수 | 부도율 | D9를 뺀 부도율 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for y in [*YEARS, None]:
        cells = []
        for t in TERMS:
            x = df.filter(pl.col("term") == t)
            x = x if y is None else x.filter(pl.col("year") == y)
            if x.height == 0:
                cells += ["0", "-", "-"]
                continue
            cells += [f"{x.height:,}", _p(x["default"].mean()),
                      _p(x.filter(~pl.col("d9"))["default"].mean())]
        lines.append(f"| {y or '전체'} | " + " | ".join(cells) + " |")

    lines += ["", "### 부도 대출은 언제 상환을 멈추나", "",
              "발행월부터 마지막 상환월까지의 개월 수다. 한 번도 갚지 않은 대출은 비율에서 뺐다.", "",
              "| 만기 | 발행 연도 | 부도 건수 | 한 번도 안 갚음 | 중앙값 | "
              + " | ".join(_range_names(DEFAULT_BINS)) + " |",
              "| --- | --- | ---: | ---: | ---: |" + " ---: |" * (len(DEFAULT_BINS) + 1)]
    bad = df.filter(pl.col("default") == 1)
    groups = [(36, y) for y in YEARS] + [(36, None), (60, None)]
    for t, y in groups:
        x = bad.filter((pl.col("term") == t) & _in_year(y))
        lines.append(f"| {t} | {y or '전체'} | {x.height:,} | {x['last'].null_count():,} | "
                     f"{x['last'].median():.0f} | "
                     + " | ".join(_p(s) for s in shares(x["last"], DEFAULT_BINS)) + " |")
    x = df.filter(pl.col("term") == 36)
    late = int(((x["default"] == 1) & (x["last"] >= 32)).sum())
    lines += ["", (f"36개월물 가운데 32개월째 이후까지 갚다가 부도난 대출: {late:,}건, "
              f"부도 대출의 {_p(late / int((x['default'] == 1).sum()))}, 전체 대출의 {_p(late / x.height, 2)}.")]

    lines += ["", "### 완납 대출은 언제 끝나나", "",
              "| 만기 | 발행 연도 | 완납 건수 | 중앙값 | " + " | ".join(_range_names(PAID_BINS)) + " |",
              "| --- | --- | ---: | ---: |" + " ---: |" * (len(PAID_BINS) + 1)]
    paid = df.filter(pl.col("default") == 0)
    for t, y in groups:
        x = paid.filter((pl.col("term") == t) & _in_year(y))
        lines.append(f"| {t} | {y or '전체'} | {x.height:,} | {x['last'].median():.0f} | "
                     + " | ".join(_p(s) for s in shares(x["last"], PAID_BINS)) + " |")
    return "\n".join(lines)
