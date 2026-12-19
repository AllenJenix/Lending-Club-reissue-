"""Section 4 of the EDA: realized returns, 2007-2013 issues (plan B-2 (4)).

PROVISIONAL ("임시 계산") until M2: the return settings come from configs/eda.yaml.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.data.parse import parse_month, parse_number
from lcrl.eda.leakage import is_default
from lcrl.eval.bootstrap import autocorrelation
from lcrl.returns.cohort import cohort_returns, cohort_sharpe, monthly_risk_free
from lcrl.returns.irr import NO_PAYMENT, TOTAL_LOSS, UNIFORM, irr_case_counts, loan_irr

MONEY = ("funded_amnt", "installment", "total_pymnt", "total_rec_prncp", "total_rec_int",
         "total_rec_late_fee", "recoveries", "collection_recovery_fee", "int_rate")
HELD_BINS = ((1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 35), (36, 999))
HIGH_IRR = 0.4


def outcome_loans(yearly_dir: Path | None = None, term: str | None = None) -> pl.DataFrame:
    """One row per loan (`id`) with the columns loan_irr() needs. Outcome columns: never inputs."""
    raw = load_content(["id", "issue_d", "last_pymnt_d", "term", "grade", "loan_status", *MONEY],
                       yearly_dir=yearly_dir)
    df = raw.select(
        "id", "term", "grade", "issue_year",
        parse_month(raw["issue_d"])[0].alias("issue_month"),
        parse_month(raw["last_pymnt_d"])[0].alias("last_pymnt_month"),
        is_default(raw["loan_status"]).alias("default"),
        *(parse_number(raw[c])[0] for c in MONEY),
    )
    return df if term is None else df.filter(pl.col("term") == term)


def pooled_irr(loans: pl.DataFrame, fee: float) -> pl.DataFrame:
    """Annual IRR of each issue month's cash flows added together (recoveries at month m).

    `loans` is the output of loan_irr(..., recovery_lag_months=0). Compared with p_t, which
    averages the loans' own annual IRRs (DEC-11 calls that an approximation).
    """
    out = []
    for (month,), x in loans.sort("issue_month").group_by("issue_month", maintain_order=True):
        m = x["months_held"].to_numpy().astype(int)
        rec = x["recoveries"].to_numpy()
        main = x["total_pymnt"].to_numpy() - rec
        case = x["irr_case"].to_numpy()
        level = np.where(case == UNIFORM, main / m, x["installment"].to_numpy())
        level = np.where(np.isin(case, (NO_PAYMENT, TOTAL_LOSS)), 0.0, level)
        n = m.max() + 2
        # Level payments in months 1..m-1 (a step up at 1, down at m), the rest at month m.
        step = np.bincount(np.ones_like(m), level, n) - np.bincount(m, level, n)
        flow = np.cumsum(step) + np.bincount(m, main - (m - 1) * level + rec, n)
        flow *= 1 - fee
        lo, hi, when = -0.9, 1.0, np.arange(n)
        for _ in range(60):
            mid = (lo + hi) / 2
            if (flow * (1 + mid) ** -when).sum() > x["funded_amnt"].sum():
                lo = mid
            else:
                hi = mid
        out.append((month, (1 + lo) ** 12 - 1))
    return pl.DataFrame(out, schema={"issue_month": pl.Date, "pooled": pl.Float64}, orient="row")


def _p(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _month(s: str) -> date:
    return date(int(s[:4]), int(s[5:7]), 1)


def section(cfg: DataConfig, eda: EdaConfig) -> str:
    fee = eda.provisional_returns.investor_service_fee
    lag, also = eda.provisional_returns.recovery_lag_months, eda.provisional_returns.recovery_lag_months_also
    df = outcome_loans(cfg.paths.yearly_parquet_dir)
    c = pl.col
    parts = c("total_rec_prncp") + c("total_rec_int") + c("total_rec_late_fee")
    gap = df.select((c("total_pymnt") - parts - c("recoveries")).abs()).to_series()
    rec = df.filter(c("recoveries") > 0)
    gap_without = rec.select((c("total_pymnt") - parts).abs()).to_series()
    cost = rec["collection_recovery_fee"].sum() / rec["recoveries"].sum()
    paid, bad = df.filter(c("default") == 0), df.filter(c("default") == 1)
    lines = [
        "### `total_pymnt`에 무엇이 들어 있나", "",
        "| 확인 | 결과 |", "| --- | --- |",
        f"| `total_pymnt` = 원금 + 이자 + 연체료 + `recoveries`, 차이의 최댓값 | {gap.max():.2f}달러({df.height:,}건) |",
        (f"| 회수금이 있는 {rec.height:,}건에서 `recoveries`를 빼고 더하면 1달러 안에 맞는 비율 | "
         f"{_p((gap_without < 1).mean())} |"),
        f"| 완납인데 회수금이 있는 대출 | {(paid['recoveries'] > 0).sum():,}건 |",
        f"| 완납인데 `total_pymnt` < `funded_amnt`인 대출 | {(paid['total_pymnt'] < paid['funded_amnt'] - 1).sum():,}건 |",
        f"| 부도 대출의 `recoveries` ÷ `funded_amnt`(합계 기준) | {_p(bad['recoveries'].sum() / bad['funded_amnt'].sum())} |",
        f"| `collection_recovery_fee` ÷ `recoveries`(합계 기준) | {_p(cost)} |",
    ]

    by_lag = {k: loan_irr(df, fee, k) for k in (lag, *also)}
    loans = by_lag[lag]
    counts = irr_case_counts(loans)
    names = {"normal": "약정대로 재구성", "uniform": "마지막 달 잔액이 음수라 균등 가정", "no_payment": "한 번도 상환하지 않음",
             "total_loss": "받은 돈이 0(-100%)", "missing_input": "입력값 빠짐(제외)",
             "recoveries_above_total_pymnt": "가정 위반: 회수금 > 받은 총액",
             "paid_but_no_last_pymnt_month": "가정 위반: 받은 돈은 있는데 마지막 상환월 없음",
             "last_pymnt_before_issue": "가정 위반: 마지막 상환월이 발행 전"}
    lines += ["", "### 임시 계산: 대출별 실현 IRR(R-B, 수수료 차감, rf 빼기 전)", "",
              "| 계산 방식 | 완납 | 부도 |", "| --- | ---: | ---: |"]
    split = [irr_case_counts(loans.filter(c("default") == k)) for k in (0, 1)]
    lines += [f"| {names[k]} | {split[0][k]:,} | {split[1][k]:,} |" for k in counts]
    lines += ["", "| 만기 | 등급 | 건수 | 약정 금리 | 평균 IRR | 중앙값 | 완납 평균 | 부도 평균 | 하위 1% | "
              + " | ".join(f"평균 IRR(L = {k})" for k in also) + " |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |" + " ---: |" * len(also)]
    for t in ("36 months", "60 months"):
        for g in (*"ABCDEFG", None):
            pick = (c("term") == t) & (pl.lit(True) if g is None else c("grade") == g)
            x = loans.filter(pick)
            lines.append(f"| {t[:2]} | {g or '전체'} | {x.height:,} | " + " | ".join(_p(v) for v in (
                x["int_rate"].mean() / 100, x["irr"].mean(), x["irr"].median(),
                x.filter(c("default") == 0)["irr"].mean(), x.filter(c("default") == 1)["irr"].mean(),
                x["irr"].quantile(0.01), *(by_lag[k].filter(pick)["irr"].mean() for k in also))) + " |")

    high = loans.filter(c("irr") > HIGH_IRR)
    lines += ["", (f"IRR이 {_p(HIGH_IRR, 0)}를 넘는 대출은 {high.height}건이고 그중 부도가 {(high['default'] == 1).sum()}건이다"
              f"(최댓값 {_p(high['irr'].max(), 0)}). L = {also[0]}이면 최댓값은 {_p(by_lag[also[0]]['irr'].max(), 0)}다.")]
    lines += ["", "**36개월물: 보유 개월 수에 따른 IRR**", "",
              "| 보유 개월 | 완납 건수 | 약정 금리 | 평균 IRR | 부도 건수 | 평균 IRR |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    a = loans.filter(c("term") == "36 months")
    for lo, hi in HELD_BINS:
        x = a.filter(c("months_held").is_between(lo, hi))
        ok, lost = x.filter(c("default") == 0), x.filter(c("default") == 1)
        label = str(lo) if lo == hi else f"{lo}\\~{hi if hi < 999 else ''}"
        lines.append(f"| {label} | {ok.height:,} | {_p(ok['int_rate'].mean() / 100)} | {_p(ok['irr'].mean())} | "
                     f"{lost.height:,} | {_p(lost['irr'].mean())} |")

    first, last = _month(eda.gauge.first_month), _month(eda.gauge.last_month)
    window = (c("term") == "36 months") & c("issue_month").is_between(first, last)
    rf = monthly_risk_free(cfg.paths.dtb3_csv)

    def p_t(x: pl.DataFrame) -> np.ndarray:
        return cohort_returns(x.filter(window), rf)["p"].to_numpy()

    net = df.with_columns(c("total_pymnt") - c("collection_recovery_fee"),
                          c("recoveries") - c("collection_recovery_fee"))
    base = p_t(loans)
    pooled = pooled_irr(loan_irr(df, fee, 0).filter(window), fee).join(rf, on="issue_month").sort("issue_month")
    series = {f"p_t(L = {lag}), 기준": base,
              **{f"p_t(L = {k})": p_t(by_lag[k]) for k in also},
              "p_t, 추심 수수료도 뺌": p_t(loan_irr(net, fee, lag)),
              "p_t, 투자자 수수료 없음": p_t(loan_irr(df, 0.0, lag)),
              "같은 달 현금흐름을 합쳐 푼 IRR - rf": (pooled["pooled"] - pooled["rf"]).to_numpy()}
    lines += ["", f"### 임시 계산: B0(전체 승인)의 월별 p_t(36개월물, {eda.gauge.first_month}\\~{eda.gauge.last_month})", "",
              "| 계산 방식 | 평균 | 표준편차 | Sharpe | 기준과의 상관 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, s in series.items():
        lines.append(f"| {name} | {_p(s.mean(), 2)} | {_p(s.std(ddof=1), 2)} | {cohort_sharpe(s):.2f} | "
                     f"{np.corrcoef(s, base)[0, 1]:.3f} |")
    months = pooled["issue_month"].to_list()
    lines += ["", "| 발행월 | " + " | ".join(str(k) for k in range(1, 13)) + " |",
              "| --- |" + " ---: |" * 12]
    for y in range(first.year, last.year + 1):
        lines.append(f"| {y} | " + " | ".join(
            _p(v) for m, v in zip(months, base, strict=True) if m.year == y) + " |")
    lines += ["", "자기상관(1\\~12개월 간격): " + ", ".join(f"{v:.2f}" for v in autocorrelation(base, 12)) + "."]
    return "\n".join(lines)
