"""Section 1 of the EDA: is each column known when the loan is approved? (DEC-24, plan B-2)

The verdict comes from the meaning of a column (configs/column_meaning.csv, written before any
number here was computed). The signals below only raise alarms; they never allow a column.

S1  a single column separates default from paid about as well as `int_rate`
S2  dates later than the issue month
S3  loans with and without a value have different default rates
S4  scattered values before the month the column was introduced (back-filled?)
S5  columns that must agree if the credit report was pulled once, at application

Content analysis: 2007-2013 issues only, through load_content().
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from lcrl.config import CONFIG_DIR, DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.data.parse import is_blank, parse_month, parse_number

DATE_COLUMNS = (
    "issue_d", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d", "last_credit_pull_d",
    "sec_app_earliest_cr_line", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date",
)
MAX_CATEGORIES = 60   # more than this: rates are learned on <=2012 and scored on 2013
MIN_GROUP = 100       # smallest group for which a default rate is compared
BATCH = 24            # columns read at once

# Alarm lines, chosen after seeing the ~2013 numbers. Reasons are in reports/eda.md.
S1_MARGIN = 0.02      # AUC at least int_rate's AUC (same rows) minus this
S3_GAP = 0.05         # default rate gap with / without a value, within year and term
S4_PLATEAU_SHARE = 0.5  # introduced: first month reaching half of the column's usual fill rate


@dataclass(frozen=True)
class Meaning:
    name: str
    dictionary_name: str
    bucket: str   # application / funding / after_funding / id_text_other
    verdict: str  # allow / ban, from meaning alone
    timing: str   # clear / check
    meaning: str
    reason: str
    final: str    # allow / ban after the signals; differs from `verdict` only with a note
    note: str


def load_meaning(path: Path | None = None) -> list[Meaning]:
    with (path or CONFIG_DIR / "column_meaning.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Meaning(r["name"], r["dictionary_name"], r["bucket"], r["verdict_by_meaning"],
                r["timing"], r["meaning"], r["reason"], r["verdict"], r["verdict_note"])
        for r in rows
    ]


def is_default(status: pl.Series) -> pl.Series:
    """1 = charged off, 0 = fully paid, null = not finished. D9 values are merged (DEC-19)."""
    s = pl.col("s")
    label = pl.when(s.str.contains("Charged Off")).then(1).when(s.str.contains("Fully Paid")).then(0)
    return pl.DataFrame({"s": status}).select(label.cast(pl.Int8).alias("default")).to_series()


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Chance that a defaulted loan scores higher than a paid one; ties count half."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pl.Series(score).rank("average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def as_score(raw: pl.Series, y: pl.Series, year: pl.Series) -> tuple[pl.Series, str]:
    """A number per loan for S1. Categories become their default rate."""
    blank = is_blank(raw)
    if raw.name in DATE_COLUMNS:
        return parse_month(raw)[0].cast(pl.Int32).cast(pl.Float64), "date"
    value, count = parse_number(raw)
    if count.failed == 0:
        return value, "number"
    df = pl.DataFrame({"k": raw, "y": y, "year": year, "blank": blank})
    few = raw.n_unique() <= MAX_CATEGORIES
    learn = df.filter(~pl.col("blank") & (pl.lit(few) | (pl.col("year") <= 2012)))
    rates = learn.group_by("k").agg(pl.col("y").mean().alias("rate"))
    out = df.join(rates, on="k", how="left", maintain_order="left").select(
        pl.when(~pl.col("blank") & (pl.lit(few) | (pl.col("year") == 2013))).then(pl.col("rate"))
    ).to_series()
    return out, "category" if few else "category (<=2012 -> 2013)"


def s1_auc(score: pl.Series, rate: pl.Series, y: pl.Series) -> tuple[float, float, int]:
    """(AUC of the column, AUC of int_rate on the same rows, rows). Direction is ignored."""
    ok = (score.is_not_null() & y.is_not_null()).to_numpy()
    if ok.sum() < MIN_GROUP or score.filter(pl.Series(ok)).n_unique() < 2:
        return float("nan"), float("nan"), int(ok.sum())
    yy = y.to_numpy()[ok]
    a, r = auc(score.to_numpy()[ok], yy), auc(rate.to_numpy()[ok], yy)
    return max(a, 1 - a), max(r, 1 - r), int(ok.sum())


def s3_gap(blank: pl.Series, y: pl.Series, stratum: pl.Series) -> tuple[float, int, int]:
    """Default rate with a value minus without, compared inside year x term, then averaged.

    The weight of a stratum is the size of its smaller group, so years in which a column did
    not exist at all add nothing.
    """
    t = (
        pl.DataFrame({"b": blank, "y": y, "s": stratum}).drop_nulls()
        .group_by("s").agg(
            pl.col("y").filter(~pl.col("b")).mean().alias("with"),
            pl.col("y").filter(pl.col("b")).mean().alias("without"),
            (~pl.col("b")).sum().alias("n_with"), pl.col("b").sum().alias("n_without"),
        ).drop_nulls()
    )
    if t.height == 0:
        return float("nan"), 0, 0
    w = np.minimum(t["n_with"].to_numpy(), t["n_without"].to_numpy()).astype(float)
    gap = float(((t["with"] - t["without"]).to_numpy() * w).sum() / w.sum())
    return gap, int(t["n_with"].sum()), int(t["n_without"].sum())


def s4_early(blank: pl.Series, month: pl.Series) -> tuple[date | None, float, int]:
    """(month introduced, usual fill rate, values before that month)."""
    t = (
        pl.DataFrame({"b": blank, "m": month}).group_by("m")
        .agg((~pl.col("b")).mean().alias("fill"), (~pl.col("b")).sum().alias("n"), pl.len())
        .sort("m")
    )
    big = t.filter(pl.col("len") >= MIN_GROUP)
    if big.height == 0 or big["fill"].max() == 0:
        return None, 0.0, 0
    usual = float(big["fill"].tail(12).median() or big["fill"].max())
    start = t.filter((pl.col("fill") >= S4_PLATEAU_SHARE * usual) & (pl.col("n") > 0))["m"].min()
    return start, usual, int(t.filter(pl.col("m") < start)["n"].sum())


@dataclass(frozen=True)
class Signals:
    name: str
    kind: str
    missing: float
    auc36: float
    rate36: float
    auc60: float
    rate60: float
    late_dates: float     # share of dates after the issue month; nan if not a date
    gap: float
    n_with: int
    n_without: int
    start: date | None
    early: int

    @property
    def s1(self) -> bool:
        return self.auc36 >= self.rate36 - S1_MARGIN or self.auc60 >= self.rate60 - S1_MARGIN

    @property
    def s2(self) -> bool:
        return self.late_dates > 0

    @property
    def s3(self) -> bool:
        return abs(self.gap) >= S3_GAP and min(self.n_with, self.n_without) >= MIN_GROUP

    @property
    def s4(self) -> bool:
        return self.early > 0

    @property
    def alarms(self) -> str:
        return " ".join(k for k in ("S1", "S2", "S3", "S4") if getattr(self, k.lower())) or "-"


def compute_signals(names: list[str], yearly_dir: Path | None = None) -> list[Signals]:
    base = load_content(["issue_d", "term", "loan_status", "int_rate"], yearly_dir=yearly_dir)
    y = is_default(base["loan_status"])
    month = parse_month(base["issue_d"])[0]
    rate = parse_number(base["int_rate"])[0]
    year = base["issue_year"]
    stratum = year.cast(pl.String) + base["term"]
    is36 = base["term"] == "36 months"
    out = []
    for i in range(0, len(names), BATCH):
        batch = names[i : i + BATCH]
        df = load_content(batch, yearly_dir=yearly_dir)
        for c in batch:
            raw = df[c]
            blank = is_blank(raw)
            score, kind = as_score(raw, y, year)
            a36 = s1_auc(score.filter(is36), rate.filter(is36), y.filter(is36))
            a60 = s1_auc(score.filter(~is36), rate.filter(~is36), y.filter(~is36))
            late = float("nan")
            if c in DATE_COLUMNS and c != "issue_d":
                d = parse_month(raw)[0]
                late = float((d > month).mean()) if d.is_not_null().any() else float("nan")
            gap, n1, n0 = s3_gap(blank, y, stratum)
            start, _, early = s4_early(blank, month)
            out.append(Signals(c, kind, float(blank.mean()), a36[0], a36[1], a60[0], a60[1],
                               late, gap, n1, n0, start, early))
    return out


def _n(x: float, digits: int = 3) -> str:
    return "-" if math.isnan(x) else f"{x:.{digits}f}"


def _pct(x: float, digits: int = 1) -> str:
    return "-" if math.isnan(x) else f"{100 * x:.{digits}f}%"


BUCKETS = {
    "application": "신청·심사 시점", "funding": "실행 시점",
    "after_funding": "실행 이후", "id_text_other": "식별자·텍스트·기타",
}
VERDICT = {"allow": "허용", "ban": "금지"}


def s5_same_pull(yearly_dir: Path | None = None) -> str:
    """Do the undated credit columns come from the report pulled at application?"""
    num = ["loan_amnt", "funded_amnt", "int_rate", "installment", "open_acc", "num_sats",
           "revol_bal", "revol_util", "total_rev_hi_lim", "pub_rec", "pub_rec_bankruptcies",
           "tax_liens", "mo_sin_old_rev_tl_op", "mo_sin_old_il_acct", "fico_range_low"]
    raw = load_content([*num, "term", "issue_d", "earliest_cr_line", "loan_status"],
                       yearly_dir=yearly_dir)
    df = raw.with_columns(
        [parse_number(raw[c])[0] for c in num]
        + [parse_month(raw[c])[0] for c in ("issue_d", "earliest_cr_line")]
        + [is_default(raw["loan_status"]), raw["loan_status"].str.contains("policy").alias("d9"),
           raw["term"].str.slice(0, 2).cast(pl.Int32).alias("n")]
    )
    r = pl.col("int_rate") / 1200
    pay = {a: pl.col(a) * r / (1 - (1 + r) ** (-pl.col("n"))) for a in ("loan_amnt", "funded_amnt")}
    diff = df.filter(pl.col("loan_amnt") != pl.col("funded_amnt"))
    by = {a: float(diff.select((e - pl.col("installment")).abs() < 1).to_series().mean())
          for a, e in pay.items()}

    days = (pl.col("issue_d") - pl.col("earliest_cr_line")).dt.total_days()
    cal = (pl.col("issue_d").dt.year().cast(pl.Int32) * 12 + pl.col("issue_d").dt.month()
           - pl.col("earliest_cr_line").dt.year().cast(pl.Int32) * 12
           - pl.col("earliest_cr_line").dt.month())
    old = pl.max_horizontal("mo_sin_old_rev_tl_op", "mo_sin_old_il_acct")
    t = (
        df.with_columns((old - cal).alias("cal"), (old - days / 30).alias("d30"),
                        ((cal / 120).floor() * 10).cast(pl.Int32).alias("age"))
        .filter(pl.col("cal").is_between(-12, 12) & (pl.col("age") <= 30))
        .with_columns(pl.when(pl.col("issue_d") < date(2013, 10, 1)).then(pl.lit("~2013-09"))
                      .when(pl.col("issue_d") >= date(2013, 12, 1)).then(pl.lit("2013-12"))
                      .alias("period"))
        .filter(pl.col("period").is_not_null())
        .group_by("period", "age")
        .agg(pl.len().alias("n"), pl.col("cal").mean(), pl.col("d30").mean())
        .sort("period", "age", descending=[True, False])
    )
    checks = [
        ("`num_sats` = `open_acc`", pl.col("num_sats") == pl.col("open_acc")),
        ("`revol_bal` ÷ `total_rev_hi_lim` ≈ `revol_util`(1%p 이내)",
         (pl.col("revol_bal") / pl.col("total_rev_hi_lim") * 100 - pl.col("revol_util")).abs() < 1),
        ("`pub_rec` ≥ 파산 + 세금 압류",
         pl.col("pub_rec") >= pl.col("pub_rec_bankruptcies") + pl.col("tax_liens")),
    ]
    lines = [
        "### S5. 같은 시점에 조회한 값인가", "",
        (f"**월 상환액의 기준**: 신청 금액과 실행 금액이 다른 대출 {diff.height:,}건에서 `installment`가 "
        f"신청 금액으로 계산한 값과 맞는 비율 {_pct(by['loan_amnt'])}, "
        f"실행 금액으로 계산한 값과 맞는 비율 {_pct(by['funded_amnt'])}."), "",
        ("**조회한 달 역산**: 가장 오래된 계좌 후 지난 달 수(`mo_sin_old_*`)에서 "
        "첫 계좌 달부터 발행월까지의 달 수를 뺀 값. 0 이하면 발행 전에 조회한 것이다. "
        "차이가 12개월을 넘는 대출(서로 다른 계좌를 센 경우)은 뺐다."), "",
        "| 발행 시기 | 계좌 나이(년) | 건수 | 달력으로 셀 때 | 일수 ÷ 30으로 셀 때 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [f"| {p} | {a}\\~{a + 9} | {n:,} | {c:+.2f} | {d:+.2f} |"
              for p, a, n, c, d in t.select("period", "age", "n", "cal", "d30").iter_rows()]
    lines += ["", "**서로 맞아야 하는 열**", "",
              "| 관계 | 비교한 대출 | 맞는 비율 | 부도율(맞음) | 부도율(안 맞음) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, expr in checks:
        z = df.with_columns(expr.alias("k")).filter(pl.col("k").is_not_null())
        yes, no = z.filter("k")["default"].mean(), z.filter(~pl.col("k"))["default"].mean()
        lines.append(f"| {label} | {z.height:,} | {_pct(float(z['k'].mean()))} | {_pct(yes)} | "
                     f"{_pct(no) if no is not None else '-'} |")
    low = df.group_by("d9").agg((pl.col("fico_range_low") < 660).sum().alias("low"), pl.len())
    d = {k: (a, n) for k, a, n in low.select("d9", "low", "len").iter_rows()}
    lines += ["", "**FICO 660 미만**: " + ", ".join(
        f"{'정책 미충족(D9)' if k else '일반'} 대출 {d[k][1]:,}건 중 {d[k][0]:,}건" for k in sorted(d))]
    return "\n".join(lines)


def file_order(yearly_dir: Path | None = None) -> str:
    df = load_content(["_row_index", "loan_status"], range(2007, 2011), yearly_dir)
    df = df.with_columns(df["_row_index"].cast(pl.Int64), df["loan_status"].str.contains("policy").alias("d9"))
    lines = ["### 원본 파일의 줄 순서", "",
             "| 발행 연도 | 일반 대출의 마지막 줄 번호 | 정책 미충족(D9) 대출의 첫 줄 번호 |",
             "| --- | ---: | ---: |"]
    for (year,), g in df.sort("issue_year").group_by("issue_year", maintain_order=True):
        a = g.filter(~pl.col("d9"))["_row_index"].max()
        b = g.filter("d9")["_row_index"].min()
        lines.append(f"| {year} | {a if a is None else format(a, ',')} | {b if b is None else format(b, ',')} |")
    return "\n".join(lines)


def verdict_table(meaning: list[Meaning], signals: list[Signals]) -> str:
    sig = {s.name: s for s in signals}
    n = {v: sum(m.final == v for m in meaning) for v in VERDICT}
    lines = [
        "# 142개 열의 허용·금지 표", "",
        "`uv run lcrl eda`가 `configs/column_meaning.csv`와 \\~2013 신호로 만든다. 손으로 고치지 않는다.",
        "판단 이유는 `reports/eda.md` 1절에 있다. 2026-12-19 사용자 확정(DEC-27).", "",
        (f"허용 {n['allow']}개, 금지 {n['ban']}개. 경보 뜻: S1 혼자서도 부도를 `int_rate`만큼 구분, "
        "S2 발행월보다 늦은 날짜, S3 값이 있고 없음에 따라 부도율이 다름, S4 도입 전에 값이 드문드문 있음."),
        "AUC는 36개월물 기준이고 괄호는 같은 대출에서 `int_rate`의 AUC다. 0.5면 구분하지 못한다.", "",
    ]
    for b, title in BUCKETS.items():
        group = [m for m in meaning if m.bucket == b]
        lines += [f"## {title} ({len(group)}개)", "",
                  "| 열 | 판정 | 뜻 | 결측률(\\~2013) | AUC | 경보 | 이유 |",
                  "| --- | --- | --- | ---: | ---: | --- | --- |"]
        for m in sorted(group, key=lambda m: m.final):
            s = sig[m.name]
            auc_text = "-" if math.isnan(s.auc36) else f"{s.auc36:.3f} ({s.rate36:.3f})"
            why = f"{m.reason}. **{m.note}**" if m.note else m.reason
            lines.append(f"| `{m.name}` | {VERDICT[m.final]} | {m.meaning.replace('|', '/')} | "
                         f"{_pct(s.missing)} | {auc_text} | {s.alarms} | {why.replace('~', chr(92) + '~')} |")
        lines.append("")
    return "\n".join(lines)


def section(cfg: DataConfig, _: EdaConfig) -> tuple[str, list[Path]]:
    yearly = cfg.paths.yearly_parquet_dir
    meaning = load_meaning()
    signals = compute_signals([m.name for m in meaning], yearly)
    path = cfg.paths.reports_dir / "column_verdicts.md"
    path.write_text(verdict_table(meaning, signals), encoding="utf-8", newline="\n")
    by = {m.name: m for m in meaning}
    lines = [
        "열마다의 판정과 신호 전체는 `column_verdicts.md`에 있다.", "",
        "### 분류별 개수", "", "| 칸 | 허용 | 금지 |", "| --- | ---: | ---: |",
    ]
    for b, title in BUCKETS.items():
        g = [m.final for m in meaning if m.bucket == b]
        lines.append(f"| {title} | {g.count('allow')} | {g.count('ban')} |")
    lines.append(f"| 합계 | {sum(m.final == 'allow' for m in meaning)} | {sum(m.final == 'ban' for m in meaning)} |")
    lines += [
        "", (f"경보 기준: S1은 같은 대출에서 `int_rate` AUC - {S1_MARGIN} 이상, S3은 발행 연도·만기 안에서 비교한 "
        f"부도율 차이 {100 * S3_GAP:.0f}%p 이상이고 두 집단 모두 {MIN_GROUP}건 이상."), "",
        "### 의미로는 신청 시점인데 경보가 울린 열", "",
        "| 열 | 경보 | AUC 36개월(`int_rate`) | 부도율 차이(있음 - 없음) | 있음 / 없음 건수 | 도입한 달 | 도입 전 값 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for s in signals:
        if by[s.name].bucket == "application" and s.alarms != "-":
            lines.append(f"| `{s.name}` | {s.alarms} | {_n(s.auc36)} ({_n(s.rate36)}) | {_pct(s.gap)} | "
                         f"{s.n_with:,} / {s.n_without:,} | {str(s.start)[:7]} | {s.early:,} |")
    quiet = [s for s in signals if by[s.name].bucket == "after_funding" and s.alarms == "-"]
    lines += ["", "### 의미로는 실행 이후인데 경보가 하나도 울리지 않은 열", "",
              ", ".join(f"`{s.name}`(AUC {_n(s.auc36)})" for s in quiet), "",
              s5_same_pull(yearly), "", file_order(yearly)]
    return "\n".join(lines), [path]
