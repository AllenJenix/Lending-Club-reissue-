"""How sensitive is the final exam? Smallest detectable Sharpe difference (DEC-25, plan B-4).

gauge   2.8 x SE of the 40-month Sharpe difference: the smallest true difference we would detect
        80% of the time at the 5% level (1.96 + 0.84).
line G  the largest Sharpe gain over B0 among three simple filters. If even these, which have an
        unfair advantage, gain less than the gauge, the exam is too blunt: stop and discuss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from lcrl.eval.bootstrap import auto_block_length, autocorrelation, paired_sharpe_differences
from lcrl.returns.cohort import cohort_sharpe

LOW_RATE, LOW_PD, HIGH_RETURN = "low_rate", "low_pd", "high_return"
POLICIES = (LOW_RATE, LOW_PD, HIGH_RETURN)


def approve_by_amount(score: np.ndarray, amount: np.ndarray, month: np.ndarray,
                      min_share: float, seed: int) -> np.ndarray:
    """Each month, approve loans from the lowest score up until `min_share` of the amount.

    The loan that crosses the line is approved too, because 80% is a floor (DEC-06). Equal scores
    (many loans share one interest rate) are ordered at random with `seed`: file order must not
    decide, since the source file may be sorted by outcome.
    """
    score, amount, month = np.asarray(score, float), np.asarray(amount, float), np.asarray(month)
    if not (score.shape == amount.shape == month.shape and score.ndim == 1):
        raise ValueError("score, amount and month need one value per loan")
    if not np.isfinite(score).all() or not (np.isfinite(amount) & (amount > 0)).all():
        raise ValueError("scores and amounts must not be missing, amounts must be positive")
    if not 0 < min_share <= 1:
        raise ValueError(f"min_share must be in (0, 1]: {min_share}")
    _, month_id = np.unique(month, return_inverse=True)
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), score, month_id))
    approved = np.zeros(len(score), dtype=bool)
    ends = np.cumsum(np.bincount(month_id))
    for start, end in zip(np.r_[0, ends[:-1]], ends, strict=True):
        loans = order[start:end]
        before = np.cumsum(amount[loans]) - amount[loans]
        total = amount[loans].sum()
        approved[loans] = before < min_share * total - 1e-9 * total
    return approved


@dataclass(frozen=True)
class HypothesisGauge:
    policy_a: str
    policy_b: str
    auto_block: int
    se_by_block: dict[int, float]      # auto block first, then the 3/6/12 sensitivity
    gauge_by_block: dict[int, float]
    gauge: float                       # the one used for the decision (auto block)
    too_blunt: bool                    # gauge > G


@dataclass(frozen=True)
class GaugeResult:
    months: int
    sharpe: dict[str, float]
    gain_over_b0: dict[str, float]
    g: float
    g_policy: str
    b0_mean_excess: float
    b0_autocorrelation: list[float]    # lags 1..12, for the report only
    h1: HypothesisGauge
    h2: HypothesisGauge
    stop_reasons: list[str]            # empty: continue as planned

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_gauge(p_b0: np.ndarray, p_policy: dict[str, np.ndarray], *, sample_months: int,
                   n_boot: int, min_block: int, sensitivity_blocks: list[int],
                   multiplier: float, seed: int) -> GaugeResult:
    """All series are monthly p_t over the same months, in order."""
    if set(p_policy) != set(POLICIES):
        raise ValueError(f"need exactly these policies: {POLICIES}")
    series = {"b0": np.asarray(p_b0, float), **{k: np.asarray(v, float) for k, v in p_policy.items()}}
    if len({s.shape for s in series.values()}) != 1:
        raise ValueError("all policies need the same months")
    sharpe = {k: cohort_sharpe(s) for k, s in series.items()}
    gain = {k: sharpe[k] - sharpe["b0"] for k in POLICIES}
    g_policy = max(POLICIES, key=gain.__getitem__)
    g = gain[g_policy]

    def measure(a: str, b: str) -> HypothesisGauge:
        auto = auto_block_length(series[a] - series[b], min_block)
        se = {
            block: float(paired_sharpe_differences(
                series[a], series[b], sample_months, block, n_boot, seed).std(ddof=1))
            for block in dict.fromkeys([auto, *sensitivity_blocks])
        }
        gauges = {block: multiplier * v for block, v in se.items()}
        return HypothesisGauge(a, b, auto, se, gauges, gauges[auto], gauges[auto] > g)

    h1, h2 = measure(g_policy, "b0"), measure(HIGH_RETURN, LOW_PD)
    b0_mean = float(series["b0"].mean())
    reasons = []
    if h1.too_blunt:
        reasons.append("H1: gauge is larger than G")
    if h2.too_blunt:
        reasons.append("H2: gauge is larger than G")
    if g <= 0:
        reasons.append("G is 0 or less: no filter beats approving everything")
    if b0_mean <= 0:
        reasons.append("mean excess return of B0 is 0 or less")
    return GaugeResult(
        months=len(series["b0"]), sharpe=sharpe, gain_over_b0=gain, g=g, g_policy=g_policy,
        b0_mean_excess=b0_mean, b0_autocorrelation=autocorrelation(series["b0"], 12).tolist(),
        h1=h1, h2=h2, stop_reasons=reasons,
    )
