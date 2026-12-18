"""Block length, circular block bootstrap and the exam gauge (DEC-12, DEC-25). Made-up data only."""

from __future__ import annotations

import numpy as np
import pytest

from lcrl.eda.gauge import HIGH_RETURN, LOW_PD, LOW_RATE, approve_by_amount, evaluate_gauge
from lcrl.eval.bootstrap import (
    auto_block_length,
    autocorrelation,
    block_length_formula,
    circular_block_indices,
    paired_sharpe_differences,
)


def ar1(rho: float, n: int, rng: np.random.Generator) -> np.ndarray:
    e = rng.normal(size=n + 200)
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


# --- block length ---

@pytest.mark.parametrize(("rho", "n", "published"), [
    (0.7, 200, 13.12), (0.7, 800, 20.83), (0.1, 200, 2.31), (0.1, 800, 3.66),
    (-0.4, 200, 6.48),
    # The paper prints 10.23 here, which disagrees with its own table: 6.48 * 4^(1/3) = 10.29, and
    # the stationary value 8.99 * 1.5^(1/3) = 10.29 (1.5 = ratio of the two constants, 2 / (4/3)).
    (-0.4, 800, 8.99 * 1.5 ** (1 / 3)),
])
def test_formula_matches_published_table(rho: float, n: int, published: float) -> None:
    """Patton, Politis & White (2009), Table 1, b_opt,CB: exact AR(1) autocovariances."""
    acov = rho ** np.arange(401.0)  # lags up to 200 get full weight; the rest is ~0
    assert block_length_formula(acov, n, 400) == pytest.approx(published, abs=0.006)


def test_auto_length_grows_with_autocorrelation() -> None:
    rng = np.random.default_rng(1)
    mean = {
        rho: np.mean([auto_block_length(ar1(rho, 200, rng), min_length=1) for _ in range(200)])
        for rho in (0.0, 0.7)
    }
    assert mean[0.0] < 6 < mean[0.7]
    # Table 3 of the paper: estimates average about 0.9 of the true 13.12 (rounded up here).
    assert 10.5 < mean[0.7] < 14


def test_auto_length_respects_floor_and_cap_at_48_months() -> None:
    rng = np.random.default_rng(2)
    lengths = [auto_block_length(ar1(rho, 48, rng)) for rho in (0.0, 0.5, 0.95) for _ in range(100)]
    assert min(lengths) == 3 and max(lengths) <= 16
    with pytest.raises(ValueError):
        auto_block_length(np.ones(48))


def test_autocorrelation_by_hand() -> None:
    # 1,2,3,4: deviations -1.5,-.5,.5,1.5; lag 1 = (.75-.25+.75)/5 = 0.25
    assert autocorrelation(np.array([1., 2, 3, 4]), 1)[0] == pytest.approx(0.25)


# --- bootstrap ---

def test_circular_blocks_are_consecutive_and_wrap_around() -> None:
    idx = circular_block_indices(48, 45, 6, 4000, np.random.default_rng(0))
    assert idx.shape == (4000, 45)
    steps = (np.diff(idx, axis=1) % 48)[:, [i for i in range(44) if (i + 1) % 6]]
    assert (steps == 1).all()
    assert ((idx[:, :-1] == 47) & (idx[:, 1:] == 0)).any()
    share = np.bincount(idx.ravel(), minlength=48) / idx.size * 48
    assert share.min() > 0.93 and share.max() < 1.07  # edge months drawn as often as others


def test_bootstrap_is_paired_and_reproducible() -> None:
    p = np.random.default_rng(3).normal(0.05, 0.02, 48)
    assert np.allclose(paired_sharpe_differences(p, p, 45, 3, 200, 0), 0)
    # Doubling every month leaves the Sharpe unchanged, so paired draws differ by 0.
    assert np.allclose(paired_sharpe_differences(2 * p, p, 45, 3, 200, 0), 0)
    q = p + np.random.default_rng(4).normal(0, 0.01, 48)
    a, b = (paired_sharpe_differences(q, p, 45, 3, 200, 7) for _ in range(2))
    assert (a == b).all()


def test_bootstrap_se_matches_theory_for_independent_months() -> None:
    """For independent normal months SE(Sharpe a - Sharpe b) is about sqrt(2 * (1 + S^2/2) / T)
    when a and b are independent of each other."""
    rng = np.random.default_rng(5)
    s, n = 1.0, 400
    se = np.mean([
        paired_sharpe_differences(rng.normal(s, 1, n), rng.normal(s, 1, n), n, 3, 400, i).std()
        for i in range(30)
    ])
    assert se == pytest.approx(np.sqrt(2 * (1 + s**2 / 2) / n), rel=0.08)


# --- approval ---

def test_approval_stops_at_the_loan_that_reaches_80_percent() -> None:
    month = np.array([1] * 5 + [2] * 3)
    score = np.array([5, 4, 3, 2, 1, 1, 2, 3])
    amount = np.array([100.] * 5 + [100, 650, 250])
    got = approve_by_amount(score, amount, month, 0.8, seed=0)
    # Month 1: exactly 400 of 500. Month 2: 750 of 1000 is short, so the last loan enters too.
    assert got.tolist() == [False, True, True, True, True, True, True, True]


def test_ties_do_not_follow_file_order() -> None:
    n = 1000
    got = approve_by_amount(np.ones(n), np.ones(n), np.zeros(n), 0.8, seed=0)
    assert got.sum() == 800
    assert 350 < got[: n // 2].sum() < 450  # about half from each half, not the first 800 rows
    again = approve_by_amount(np.ones(n), np.ones(n), np.zeros(n), 0.8, seed=0)
    assert (got == again).all()


def test_approval_rejects_missing_scores() -> None:
    with pytest.raises(ValueError):
        approve_by_amount(np.array([1, np.nan]), np.ones(2), np.ones(2), 0.8, seed=0)


# --- gauge and stop conditions ---

SETTINGS = {"sample_months": 40, "n_boot": 1000, "min_block": 3, "sensitivity_blocks": [3, 6, 12],
            "multiplier": 2.8, "seed": 0}


def world(gain: float, noise: float, mean: float = 0.05) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(6)
    b0 = mean + 0.02 * rng.normal(size=48)
    return b0, {k: b0 + gain * w + noise * rng.normal(size=48)
                for k, w in ((LOW_RATE, 0.3), (LOW_PD, 0.6), (HIGH_RETURN, 1.0))}


def test_sharp_exam_continues() -> None:
    r = evaluate_gauge(*world(gain=0.06, noise=0.002), **SETTINGS)
    assert r.g_policy == HIGH_RETURN == r.h1.policy_a and r.h1.policy_b == "b0"
    assert (r.h2.policy_a, r.h2.policy_b) == (HIGH_RETURN, LOW_PD)
    assert r.g == max(r.gain_over_b0.values()) == pytest.approx(
        r.sharpe[HIGH_RETURN] - r.sharpe["b0"])
    assert r.h1.gauge == pytest.approx(2.8 * r.h1.se_by_block[r.h1.auto_block])
    assert {3, 6, 12} <= set(r.h1.gauge_by_block)
    assert r.stop_reasons == [] and len(r.b0_autocorrelation) == 12


def test_blunt_exam_stops() -> None:
    r = evaluate_gauge(*world(gain=0.002, noise=0.02), **SETTINGS)
    assert r.h1.too_blunt and any(s.startswith("H1") for s in r.stop_reasons)


def test_no_gain_and_negative_b0_stop() -> None:
    r = evaluate_gauge(*world(gain=-0.03, noise=0.002), **SETTINGS)
    assert r.g <= 0 and any("G is 0" in s for s in r.stop_reasons)
    r = evaluate_gauge(*world(gain=0.06, noise=0.002, mean=-0.05), **SETTINGS)
    assert any("B0" in s for s in r.stop_reasons)
