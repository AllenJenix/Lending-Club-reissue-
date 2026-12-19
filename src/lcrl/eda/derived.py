"""Section 5 of the EDA: do derived variables add anything to the 22 inputs? (plan B-2 (5), DEC-24)

36-month loans, trained on 2007-2011 and checked on 2012. 2013 is left for M4 stage 1. Candidates
use values of one loan only. The rules below were written in reports/eda.md 8.3 before any result.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.eda.leakage import auc, is_default
from lcrl.eda.simple_models import (
    HISTORY,
    RAW_INPUTS,
    RECOMPUTED,
    base_inputs,
    logistic,
    matrices,
    shallow_trees,
)

TRAIN_YEARS, TEST_YEAR = range(2007, 2012), 2012
MIN_GAIN = 0.001   # 21 variables added 0.018 to the rate alone in the gauge: 0.0009 each
N_RESAMPLES = 100
WORKERS = 4
TREES, LOGISTIC = "XGBoost(얕은 설정)", "로지스틱 회귀"
MODELS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = {
    TREES: shallow_trees, LOGISTIC: logistic}
PLACEBO, TOGETHER = "placebo", "all_added"

INCOME = pl.when(pl.col("annual_inc") > 0).then(pl.col("annual_inc"))
PAYMENT_TO_INCOME = pl.col(RECOMPUTED) / (INCOME / 12)


@dataclass(frozen=True)
class Candidate:
    name: str
    ingredients: tuple[str, ...]  # raw columns, all the way down
    value: pl.Expr                # on the columns of base_inputs()
    burden: bool = False          # the three "burden of this loan" candidates: at most one is kept


ADDED = (
    Candidate("payment_to_income", ("loan_amnt", "int_rate", "term", "annual_inc"), PAYMENT_TO_INCOME, True),
    Candidate("loan_to_income", ("loan_amnt", "annual_inc"), pl.col("loan_amnt") / INCOME, True),
    Candidate("dti_after_loan", ("dti", "loan_amnt", "int_rate", "term", "annual_inc"),
              pl.col("dti") + 100 * PAYMENT_TO_INCOME, True),
    Candidate("revol_bal_to_income", ("revol_bal", "annual_inc"), pl.col("revol_bal") / INCOME),
    Candidate("revol_limit", ("revol_bal", "revol_util"),
              pl.when(pl.col("revol_util") > 0).then(pl.col("revol_bal") / (pl.col("revol_util") / 100))),
    Candidate("open_acc_share", ("open_acc", "total_acc"),
              pl.when(pl.col("total_acc") > 0).then(pl.col("open_acc") / pl.col("total_acc"))),
)
FICO_AVG = Candidate("fico_avg", ("fico_range_low", "fico_range_high"),
                     (pl.col("fico_range_low") + pl.col("fico_range_high")) / 2)
REMOVED = (HISTORY, RECOMPUTED)
# Right-skewed amounts and ratios: the logistic model sees log(1 + x).
SKEWED = ("loan_amnt", "annual_inc", "revol_bal", RECOMPUTED, "payment_to_income", "loan_to_income",
          "revol_bal_to_income", "revol_limit")


def variants(x: pl.DataFrame, seed: int) -> dict[str, pl.DataFrame]:
    """The input table of every comparison, keyed by what changed against the 22 inputs."""
    noise = pl.Series(PLACEBO, np.random.default_rng(seed).normal(size=x.height))
    out = {c.name: x.with_columns(c.value.alias(c.name)) for c in ADDED}
    out[TOGETHER] = x.with_columns(c.value.alias(c.name) for c in ADDED)
    out[PLACEBO] = x.with_columns(noise)
    out[FICO_AVG.name] = x.with_columns(FICO_AVG.value.alias(FICO_AVG.name)).drop(FICO_AVG.ingredients)
    return out | {f"-{c}": x.drop(c) for c in REMOVED}


@dataclass(frozen=True)
class Change:
    """AUC with the change minus AUC of the 22 inputs."""

    gain: float
    sd: float   # over resampled training and test loans

    @property
    def low(self) -> float:
        return self.gain - 1.96 * self.sd

    @property
    def high(self) -> float:
        return self.gain + 1.96 * self.sd

    @property
    def passes(self) -> bool:
        return self.gain >= MIN_GAIN and self.low > 0


def compare(tables: dict[str, tuple[np.ndarray, np.ndarray]], base: tuple[np.ndarray, np.ndarray],
            y: np.ndarray, y_test: np.ndarray, model: Callable[..., np.ndarray], n: int,
            seed: int) -> tuple[float, dict[str, Change]]:
    """Base AUC and the change for every table. Both sides always see the same resampled loans."""
    def gains(draw: tuple[np.ndarray, np.ndarray]) -> list[float]:
        i, j = draw
        scores = [auc(model(a[i], y[i], b[j]), y_test[j]) for a, b in (base, *tables.values())]
        return [scores[0], *(s - scores[0] for s in scores[1:])]

    rng = np.random.default_rng(seed)
    draws = [(np.arange(len(y)), np.arange(len(y_test)))]
    draws += [(rng.integers(0, len(y), len(y)), rng.integers(0, len(y_test), len(y_test))) for _ in range(n)]
    with ThreadPoolExecutor(WORKERS) as pool:
        full, *rest = pool.map(gains, draws)
    sd = np.std(rest, axis=0, ddof=1)
    return full[0], {k: Change(full[i], float(sd[i])) for i, k in enumerate(tables, start=1)}


def decide(res: dict[str, dict[str, Change]]) -> dict[str, str]:
    """The rules of eda.md 8.3. `res[model][variant]`."""
    trees, logit = res[TREES], res[LOGISTIC]
    if trees[PLACEBO].passes or logit[PLACEBO].passes:
        raise ValueError("a column of random numbers passed the rule: the comparison is broken")
    out = {}
    for kept, word in ((trees, "채택"), (logit, "RL용 후보(M4에서 확인)")):
        passed = [c for c in ADDED if kept[c.name].passes and c.name not in out]
        burden = [c.name for c in ADDED if c.burden and out.get(c.name) == "채택"]
        best = max((kept[c.name].gain for c in passed if c.burden), default=0.0)
        for c in passed:
            overlap = c.burden and (burden or kept[c.name].gain < best)
            out[c.name] = "통과했지만 겹쳐서 뺌" if overlap else word
    out = {c.name: out.get(c.name, "버림") for c in ADDED}
    ok = all(r[FICO_AVG.name].low > -MIN_GAIN for r in (trees, logit))
    out[FICO_AVG.name] = "채택(두 열을 대신함)" if ok else "버림(두 열 유지)"
    for c in REMOVED:
        better = trees[f"-{c}"].passes or logit[f"-{c}"].passes
        out[f"-{c}"] = "빼는 것을 검토" if better else "유지"
    return out


def load_split(yearly_dir: Path | None = None) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The 22 inputs, the label, and which rows are the training years."""
    raw = load_content(["issue_d", "loan_status", *RAW_INPUTS], [*TRAIN_YEARS, TEST_YEAR], yearly_dir)
    raw = raw.filter(pl.col("term") == "36 months")
    y = is_default(raw["loan_status"])
    if y.null_count():
        raise ValueError("unfinished loans in the sample")
    return base_inputs(raw), y.to_numpy(), (raw["issue_year"] < TEST_YEAR).to_numpy()


def logged(x: pl.DataFrame) -> pl.DataFrame:
    return x.with_columns(pl.col([c for c in SKEWED if c in x.columns]).log1p())


def section(cfg: DataConfig, eda: EdaConfig) -> str:
    x, y, train = load_split(cfg.paths.yearly_parquet_dir)
    seed, y_test = eda.gauge.seed, y[~train]
    changed = variants(x, seed)
    base, res = {}, {}
    for name, model in MODELS.items():
        ready = (lambda t: t) if name == TREES else logged
        tables = {k: matrices(ready(t).filter(train), ready(t).filter(~train)) for k, t in changed.items()}
        before = matrices(ready(x).filter(train), ready(x).filter(~train))
        base[name], res[name] = compare(tables, before, y[train], y_test, model, N_RESAMPLES, seed)
    verdict = decide(res)

    def alone(c: Candidate) -> str:
        s = changed[c.name].filter(~train)[c.name]
        has = s.is_not_null().to_numpy()
        v = auc(s.drop_nulls().to_numpy(), y_test[has])
        return f"{max(v, 1 - v):.3f}"

    rate = auc(x.filter(~train)["int_rate"].to_numpy(), y_test)
    lines = [(f"36개월물. 학습 2007\\~2011 발행 {int(train.sum()):,}건(부도율 {100 * y[train].mean():.1f}%), "
             f"확인 2012 발행 {int((~train).sum()):,}건({100 * y_test.mean():.1f}%). 2013은 쓰지 않았다."), "",
             f"2012년의 AUC: 금리 하나만 {rate:.3f}, "
             + ", ".join(f"22개 입력의 {k} {v:.3f}" for k, v in base.items()) + ".", "",
             (f"AUC 차이(22개 입력 대비) × 1000. 괄호는 95% 구간(학습·확인 대출을 {N_RESAMPLES}번 다시 뽑음). "
             f"통과 = {1000 * MIN_GAIN:.0f} 이상이고 구간이 0보다 위."), "",
             f"| 바꾼 것 | 2012년 단독 AUC | {TREES} | {LOGISTIC} | 판정 |", "| --- | ---: | ---: | ---: | --- |"]
    labels = {**{c.name: (f"+ `{c.name}`", alone(c)) for c in ADDED},
              TOGETHER: ("+ 위 여섯 개 모두", "-"), PLACEBO: ("+ 무작위 숫자 열", "-"),
              FICO_AVG.name: ("FICO 두 열 → `fico_avg`", alone(FICO_AVG)),
              **{f"-{c}": (f"- `{c}`", "-") for c in REMOVED}}
    for k, (label, single) in labels.items():
        cells = [f"{1000 * r[k].gain:+.1f} ({1000 * r[k].low:+.1f}\\~{1000 * r[k].high:+.1f})" for r in res.values()]
        lines.append(f"| {label} | {single} | {' | '.join(cells)} | {verdict.get(k, '참고')} |")
    return "\n".join(lines)
