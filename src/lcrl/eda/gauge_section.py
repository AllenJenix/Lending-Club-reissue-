"""The exam gauge on 2010-2013 issues (DEC-25, plan B-4). PROVISIONAL returns until M2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.eda.gauge import (
    HIGH_RETURN,
    LOW_PD,
    LOW_RATE,
    POLICIES,
    GaugeResult,
    approve_by_amount,
    evaluate_gauge,
)
from lcrl.eda.leakage import auc
from lcrl.eda.realized import outcome_loans
from lcrl.eda.simple_models import (
    RAW_INPUTS,
    base_inputs,
    cross_predict,
    predict_default,
    predict_return,
)
from lcrl.returns.cohort import cohort_returns, monthly_risk_free
from lcrl.returns.irr import loan_irr

N_FOLDS = 5  # DEC-25
# Looked at only after the agreed seed had triggered the stop rule (2026-12-19). For the report:
# the decision always uses the seed in configs/eda.yaml.
REFERENCE_SEEDS = (1, 2, 3, 4)
NAMES = {"b0": "B0 전체 승인", LOW_RATE: "(ㄱ) 금리 낮은 순", LOW_PD: "(ㄴ) 예측 부도확률 낮은 순",
         HIGH_RETURN: "(ㄷ) 예측 수익률 높은 순"}


@dataclass(frozen=True)
class GaugeData:
    loans: pl.DataFrame                # id, issue_month, funded_amnt, int_rate, default, irr
    score: dict[str, np.ndarray]       # lower is approved first
    approved: dict[str, np.ndarray]


def gauge_data(cfg: DataConfig, eda: EdaConfig, yearly_dir: Path | None = None) -> GaugeData:
    yearly = yearly_dir or cfg.paths.yearly_parquet_dir
    years = range(int(eda.gauge.first_month[:4]), int(eda.gauge.last_month[:4]) + 1)
    raw = load_content(["id", "issue_d", *RAW_INPUTS], years, yearly).filter(pl.col("term") == "36 months")
    r = eda.provisional_returns
    out = loan_irr(outcome_loans(yearly, "36 months"), r.investor_service_fee, r.recovery_lag_months)
    loans = raw.select("id").join(
        out.select("id", "issue_month", "funded_amnt", "int_rate", "default", "irr"),
        on="id", how="left", maintain_order="left", validate="1:1")
    if loans["irr"].null_count():
        raise ValueError("loans without an IRR: remove and count them first")
    inputs, seed = base_inputs(raw), eda.gauge.seed
    score = {
        LOW_RATE: loans["int_rate"].to_numpy(),
        LOW_PD: cross_predict(inputs, loans["default"].to_numpy(), seed, N_FOLDS, predict_default),
        HIGH_RETURN: -cross_predict(inputs, loans["irr"].to_numpy(), seed, N_FOLDS, predict_return),
    }
    month = loans["issue_month"].cast(pl.Int32).to_numpy()
    approved = {k: approve_by_amount(s, loans["funded_amnt"].to_numpy(), month,
                                     eda.gauge.min_volume_share, seed) for k, s in score.items()}
    return GaugeData(loans, score, approved)


def gauge_result(data: GaugeData, cfg: DataConfig, eda: EdaConfig) -> GaugeResult:
    rf, g = monthly_risk_free(cfg.paths.dtb3_csv), eda.gauge
    p = {k: cohort_returns(data.loans, rf, a)["p"].to_numpy() for k, a in data.approved.items()}
    return evaluate_gauge(
        cohort_returns(data.loans, rf)["p"].to_numpy(), p, sample_months=g.sample_months,
        n_boot=g.n_boot, min_block=g.min_block_months, sensitivity_blocks=g.sensitivity_blocks,
        multiplier=g.multiplier, seed=g.seed)


def seed_rows(first: GaugeResult, cfg: DataConfig, eda: EdaConfig) -> list[str]:
    """The same calculation with other seeds (random split, models, ties, bootstrap draws)."""
    rows = []
    for seed in (eda.gauge.seed, *REFERENCE_SEEDS):
        if seed == eda.gauge.seed:
            r = first
        else:
            other = eda.model_copy(deep=True)
            other.gauge.seed = seed
            r = gauge_result(gauge_data(cfg, other), cfg, other)
        gain = r.gain_over_b0
        rows.append(f"| {seed}{' (판단 기준)' if seed == eda.gauge.seed else ''} | {gain[LOW_PD]:+.2f} | "
                    f"{gain[HIGH_RETURN]:+.2f} | {r.g:.2f} | {r.h1.gauge:.2f} | {r.h2.gauge:.2f} | "
                    f"{gain[HIGH_RETURN] - gain[LOW_PD]:+.2f} |")
    return rows


def section(cfg: DataConfig, eda: EdaConfig) -> str:
    data = gauge_data(cfg, eda)
    res = gauge_result(data, cfg, eda)
    loans, rf = data.loans, monthly_risk_free(cfg.paths.dtb3_csv)
    y = loans["default"].to_numpy()
    lines = [f"2010-01\\~2013-12 발행 36개월물 {loans.height:,}건, {res.months}개월. 임시 계산(수익률 설정은 ④와 같다).", "",
             "| 정책 | 승인 금액 비율 | 승인 건수 | 승인 대출의 부도율 | 평균 금리 | p_t 평균 | p_t 표준편차 | Sharpe | B0보다 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in ("b0", *POLICIES):
        a = np.ones(loans.height, dtype=bool) if k == "b0" else data.approved[k]
        x, p = loans.filter(a), cohort_returns(loans, rf, a)["p"]
        lines.append(
            f"| {NAMES[k]} | {100 * x['funded_amnt'].sum() / loans['funded_amnt'].sum():.1f}% | {x.height:,} | "
            f"{100 * x['default'].mean():.1f}% | {x['int_rate'].mean():.1f}% | {100 * p.mean():.2f}% | "
            f"{100 * p.std():.2f}% | {res.sharpe[k]:.2f} | "
            + ("-" if k == "b0" else f"{res.gain_over_b0[k]:+.2f}") + " |")
    lines += ["", "부도를 구분하는 힘(AUC): " + ", ".join(
        f"{NAMES[k]} {auc(data.score[k], y):.3f}" for k in POLICIES) + ".", "",
        f"선 G = {res.g:.2f}({NAMES[res.g_policy]})", "",
        "| 가설 | 비교 | 블록 길이(개월) | 표준오차 | 눈금(2.8 × 표준오차) | G보다 큰가 |",
        "| --- | --- | ---: | ---: | ---: | --- |"]
    for name, h in (("H1", res.h1), ("H2", res.h2)):
        for i, (block, se) in enumerate(h.se_by_block.items()):
            lines.append(f"| {name} | {NAMES[h.policy_a]} 대 {NAMES[h.policy_b]} | "
                         f"{block}{'(자동 선택, 판단 기준)' if i == 0 else ''} | {se:.2f} | "
                         f"{h.gauge_by_block[block]:.2f} | {'예' if h.gauge_by_block[block] > res.g else '아니오'} |")
    lines += ["", "B0의 평균 초과수익: " + f"{100 * res.b0_mean_excess:.2f}%. "
              + "멈추는 조건: " + ("; ".join(res.stop_reasons) or "해당 없음") + "."]
    lines += ["", "**참고: seed를 바꾸면**(판단에는 쓰지 않는다)", "",
              "| seed | (ㄴ)의 개선폭 | (ㄷ)의 개선폭 | G | H1 눈금 | H2 눈금 | (ㄷ) - (ㄴ) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |", *seed_rows(res, cfg, eda)]
    return "\n".join(lines)
