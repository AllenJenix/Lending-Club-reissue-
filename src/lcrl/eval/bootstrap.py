"""Circular block bootstrap for Sharpe differences, with automatic block length (DEC-12).

Block length rule: Politis & White (2004), Econometric Reviews 23(1), 53-70, with the correction
by Patton, Politis & White (2009), Econometric Reviews 28(4), 372-375. The steps and constants
were checked on 2026-12-18 against the R code hosted on A. Patton's site
(public.econ.duke.edu/~ap172/ppw.R.txt) and the `arch` package; tests compare the formula with
Table 1 of the 2009 paper. The 2004 paper itself was not read.
"""

from __future__ import annotations

import math

import numpy as np

from lcrl.returns.cohort import cohort_sharpe


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation at lags 1..max_lag (autocovariances divided by T)."""
    acov = _autocovariance(x, max_lag)
    return acov[1:] / acov[0]


def _autocovariance(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if x.ndim != 1 or not np.isfinite(x).all() or max_lag >= n:
        raise ValueError("need a 1-d series without missing values, longer than max_lag")
    d = x - x.mean()
    if d @ d <= (1e-14 * np.abs(x).max()) ** 2 * n:
        raise ValueError("the series does not vary")
    return np.array([d[k:] @ d[: n - k] / n for k in range(max_lag + 1)])


def block_length_formula(acov: np.ndarray, n: int, big_m: int) -> float:
    """(2 G^2 / D)^(1/3) * n^(1/3) with D = (4/3) g(0)^2, the circular bootstrap constant."""
    k = np.arange(big_m + 1)
    t = k / big_m
    weight = np.where(t <= 0.5, 1.0, 2 * (1 - t))     # flat-top lag window
    two_sided = np.where(k == 0, 1.0, 2.0) * weight * acov[: big_m + 1]
    g_hat = float((two_sided * k).sum())
    spectrum0 = float(two_sided.sum())
    if spectrum0 == 0:
        return math.inf
    return (2 * g_hat**2 / (4 / 3 * spectrum0**2)) ** (1 / 3) * n ** (1 / 3)


def auto_block_length(x: np.ndarray, min_length: int = 3) -> int:
    """Block length in months: the rule's value rounded up, at least `min_length` (DEC-12)."""
    n = len(x)
    if n < 20:
        raise ValueError(f"too few months to choose a block length: {n}")
    k_n = max(5, math.ceil(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + k_n
    b_max = math.ceil(min(3 * math.sqrt(n), n / 3))
    acov = _autocovariance(x, m_max)
    significant = np.abs(acov[1:] / acov[0]) >= 1.96 * math.sqrt(math.log10(n) / n)

    # m: the first lag that starts k_n insignificant lags in a row; else the last significant one.
    m_hat = None
    for lag in range(1, m_max - k_n + 2):
        if not significant[lag - 1 : lag - 1 + k_n].any():
            m_hat = lag
            break
    if m_hat is None:
        m_hat = int(np.flatnonzero(significant)[-1]) + 1
    b = min(block_length_formula(acov, n, min(2 * m_hat, m_max)), b_max)
    return max(math.ceil(b), min_length)


def circular_block_indices(n: int, sample_length: int, block: int, n_boot: int,
                           rng: np.random.Generator) -> np.ndarray:
    """(n_boot, sample_length) month numbers: blocks of consecutive months, end joined to start."""
    if not 1 <= block <= n:
        raise ValueError(f"block length must be in 1..{n}: {block}")
    n_blocks = math.ceil(sample_length / block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return idx.reshape(n_boot, -1)[:, :sample_length]


def paired_sharpe_differences(p_a: np.ndarray, p_b: np.ndarray, sample_length: int, block: int,
                              n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap draws of Sharpe(a) - Sharpe(b), using the same months for both policies."""
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    if p_a.shape != p_b.shape or p_a.ndim != 1:
        raise ValueError("the two policies need the same months")
    idx = circular_block_indices(
        len(p_a), sample_length, block, n_boot, np.random.default_rng(seed)
    )
    return cohort_sharpe(p_a[idx]) - cohort_sharpe(p_b[idx])
