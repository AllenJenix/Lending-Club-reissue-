"""Section 3 of the EDA: what changed over time (plan B-2 (3)).

Loan counts by month and term cover every year (DEC-23 exception for `term`). Everything else,
amounts included, is 2007-2013 only.
"""

from __future__ import annotations

import itertools
from datetime import date
from pathlib import Path

import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import load_content
from lcrl.data.parse import parse_month, parse_number
from lcrl.data.status_table import D9_VALUES
from lcrl.eda.leakage import is_default
from lcrl.eda.structure import counts_by_month

YEARS = range(2007, 2014)
GRADES = "ABCDEFG"
FICO_BANDS = ((0, 680), (680, 700), (700, 720), (720, 740), (740, 780), (780, 900))
VERIFICATION = ("Not Verified", "Source Verified", "Verified")
NUMBERS = ("loan_amnt", "funded_amnt", "int_rate", "fico_range_low", "dti", "annual_inc",
           "delinq_2yrs")
MIN_CELL = 100        # default rates on fewer loans are not shown
TABLE_CHANGED = 0.5   # a new rate table: at least half of the sub-grades got another rate


def policy_table(yearly_dir: Path | None = None) -> pl.DataFrame:
    """2007-2013 loans with the columns that show LC's policy. `d9` marks exceptions to it."""
    raw = load_content([*NUMBERS, "issue_d", "term", "grade", "sub_grade", "verification_status",
                        "loan_status"], yearly_dir=yearly_dir)
    return raw.select(
        pl.col("issue_year").alias("year"), "term", "grade", "sub_grade", "verification_status",
        parse_month(raw["issue_d"])[0].alias("month"),
        is_default(raw["loan_status"]).alias("default"),
        pl.col("loan_status").is_in(D9_VALUES).alias("d9"),
        *(parse_number(raw[c])[0] for c in NUMBERS),
    )


def rate_table_changes(df: pl.DataFrame, share: float = TABLE_CHANGED) -> list[date]:
    """Months in which at least `share` of the sub-grades had another usual rate than before.

    The usual rate is the most common one of the month (the lower one if two are tied). Each
    month is compared with the previous month that has loans, on sub-grades present in both.
    """
    usual = (df.group_by("month", "sub_grade", "int_rate").len()
             .sort(["month", "sub_grade", "len", "int_rate"], descending=[False, False, True, False])
             .group_by("month", "sub_grade", maintain_order=True).first())
    by_month = {m: dict(part.select("sub_grade", "int_rate").iter_rows())
                for (m,), part in usual.group_by("month")}
    months, out = sorted(by_month), []
    for before, now in itertools.pairwise(months):
        both = by_month[before].keys() & by_month[now].keys()
        changed = sum(by_month[before][g] != by_month[now][g] for g in both)
        if both and changed >= share * len(both):
            out.append(now)
    return out


def _p(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def _rate(x: pl.DataFrame) -> str:
    return _p(x["default"].mean()) if x.height >= MIN_CELL else "-"


def _row(name: object, cells: list[str]) -> str:
    return f"| {name} | " + " | ".join(cells) + " |"


def _head(first: str, names: list[str]) -> list[str]:
    return [_row(first, names), "| --- |" + " ---: |" * len(names)]


def draw(counts: pl.DataFrame, loans: pl.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    with plt.rc_context({"font.family": ["Malgun Gothic", "DejaVu Sans"], "text.color": ink,
                         "axes.edgecolor": "#cccccc", "xtick.color": muted, "ytick.color": muted,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, (top, low) = plt.subplots(2, 1, figsize=(10, 7))
        for term, color, name in (("36 months", "#257de0", "36개월물"),
                                  ("60 months", "#f47230", "60개월물")):
            x = counts.filter(pl.col("term") == term)
            top.plot(x["month"], x["loans"], color=color, lw=2, label=name)
        top.axvspan(date(2014, 1, 1), date(2017, 5, 1), color="#eeeeee", lw=0, zorder=0)
        top.text(date(2014, 2, 1), counts["loans"].max(), "공식 평가 기간", color=muted,
                 fontsize=9, va="top")
        top.set_title("월별 발행 건수", loc="left", fontsize=11)
        top.legend(frameon=False, loc="upper left")
        top.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        x = loans.filter((pl.col("term") == "36 months") & (pl.col("year") >= 2009))
        mix = x.group_by("month").agg(
            *((pl.col("grade") == g).mean().alias(g) for g in "ABC"),
            pl.col("grade").is_in(list("DEFG")).mean().alias("D~G"),
        ).sort("month")
        names = [c for c in mix.columns if c != "month"]
        low.stackplot(mix["month"], *(100 * mix[c] for c in names), edgecolor="white", linewidth=1,
                      colors=["#cfe2f9", "#86b7ee", "#257de0", "#0f4585"])
        base = 0.0
        for c, color in zip(names, (ink, ink, "white", "white"), strict=True):
            share = 100 * mix[c][-1]
            low.text(date(2013, 11, 15), base + share / 2, c, color=color, ha="right", va="center")
            base += share
        low.set(ylim=(0, 100), xlim=(mix["month"][0], mix["month"][-1]))
        low.set_title("36개월물의 등급 구성(건수 비율 %, 2009~2013)", loc="left", fontsize=11)
        for ax in (top, low):
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)


def section(cfg: DataConfig, _: EdaConfig) -> tuple[str, list[Path]]:
    yearly = cfg.paths.yearly_parquet_dir
    counts = counts_by_month(yearly)
    df = policy_table(yearly)
    figure = cfg.paths.reports_dir / "figures" / "eda" / "issuance_and_grades.png"
    draw(counts, df, figure)

    lines = ["그림: `figures/eda/issuance_and_grades.png`", "",
             "### 36개월물의 월 발행 건수(전체 기간)", "",
             *_head("발행 연도", ["가장 적은 달", "중앙값", "가장 많은 달"])]
    c36 = counts.filter(pl.col("term") == "36 months")
    for y in range(2007, 2021):
        n = c36.filter(pl.col("month").dt.year() == y)["loans"]
        lines.append(_row(y, [f"{n.min():,}", f"{n.median():,.0f}", f"{n.max():,}"]))
    start, end = (date(*map(int, s.split("-")), 1) for s in (cfg.periods.eval_start, cfg.periods.eval_end))
    n = c36.filter(pl.col("month").is_between(start, end)).sort("loans")
    lines += ["", (f"공식 평가 {n.height}개월에서 가장 적은 달은 {str(n['month'][0])[:7]}의 {n['loans'][0]:,}건, "
              f"가장 많은 달은 {str(n['month'][-1])[:7]}의 {n['loans'][-1]:,}건이다.")]

    ok = df.filter(~pl.col("d9"))
    lines += ["", "### 발행 금액과 심사 조건(\\~2013, D9 제외. 금액만 D9 포함)", "",
              *_head("발행 연도", ["36개월 금액(백만 달러)", "60개월 금액", "FICO 최솟값", "FICO 하위 1%",
                                "FICO 중앙값", "2.5만 달러 초과", "DTI 25 초과", "DTI 30 초과",
                                "연 소득 중앙값"])]
    for y in YEARS:
        x, every = ok.filter(pl.col("year") == y), df.filter(pl.col("year") == y)
        money = [every.filter(pl.col("term") == t)["funded_amnt"].sum() / 1e6
                 for t in ("36 months", "60 months")]
        fico = x["fico_range_low"]
        lines.append(_row(y, [
            *(f"{v:,.1f}" for v in money), f"{fico.min():.0f}", f"{fico.quantile(0.01):.0f}",
            f"{fico.median():.0f}", _p((x["loan_amnt"] > 25000).mean()), _p((x["dti"] > 25).mean()),
            _p((x["dti"] > 30).mean()), f"{x['annual_inc'].median():,.0f}"]))
    for name, cond in (("2.5만 달러 초과", pl.col("loan_amnt") > 25000), ("DTI 25 초과", pl.col("dti") > 25),
                       ("DTI 30 초과", pl.col("dti") > 30)):
        low = ok.group_by("month").agg(cond.mean().alias("s")).filter(pl.col("s") < 0.01)
        first = ok.filter(pl.col("month") > low["month"].max())["month"].min()
        lines.append(("\n" if name.startswith("2.5") else "")
                     + f"- {name} 대출이 매달 1% 이상 나오기 시작한 달: {str(first)[:7]}")

    a = ok.filter(pl.col("term") == "36 months")
    lines += ["", "### 36개월물의 등급 구성, 금리, 부도율(D9 제외)", "",
              "100건 미만인 칸의 부도율은 적지 않았다. 칸은 구성비 / 평균 금리 / 부도율이다.", "",
              *_head("발행 연도", list(GRADES))]
    for y in YEARS:
        x = a.filter(pl.col("year") == y)
        cells = []
        for g in GRADES:
            z = x.filter(pl.col("grade") == g)
            cells.append(f"{_p(z.height / x.height)} / {z['int_rate'].mean():.1f} / {_rate(z)}"
                         if z.height else "-")
        lines.append(_row(y, cells))
    changes = [m for m in rate_table_changes(a) if m.year >= 2009]
    lines += ["", f"2009\\~2013년에 세부 등급의 절반 이상에서 금리가 바뀐 달 {len(changes)}번: "
              + ", ".join(str(m)[:7] for m in changes) + "."]

    lines += ["", "### 36개월물의 FICO 구간별 부도율(D9 제외)", "",
              *_head("발행 연도", ["\\~679", "680\\~699", "700\\~719", "720\\~739", "740\\~779", "780\\~"])]
    for y in YEARS:
        x = a.filter(pl.col("year") == y)
        lines.append(_row(y, [_rate(x.filter(pl.col("fico_range_low").is_between(lo, hi, closed="left")))
                              for lo, hi in FICO_BANDS]))

    lines += ["", "### 소득 확인 상태(36개월물, D9 제외): 구성비 / 부도율", "",
              *_head("발행 연도", list(VERIFICATION))]
    for y in YEARS:
        x = a.filter(pl.col("year") == y)
        parts = [x.filter(pl.col("verification_status") == v) for v in VERIFICATION]
        lines.append(_row(y, [f"{_p(z.height / x.height)} / {_rate(z)}" for z in parts]))

    lines += ["", "### 2012년 12월 앞뒤(만기 전체, D9 제외)", "",
              *_head("발행월", ["건수", "최근 2년 연체 있음", "그 대출의 부도율", "나머지의 부도율",
                             "FICO 중앙값", "연 소득 중앙값"])]
    for m in (date(2012, 10, 1), date(2012, 11, 1), date(2012, 12, 1), date(2013, 1, 1), date(2013, 2, 1)):
        x = ok.filter(pl.col("month") == m)
        late = pl.col("delinq_2yrs") > 0
        lines.append(_row(str(m)[:7], [
            f"{x.height:,}", _p((x["delinq_2yrs"] > 0).mean()), _rate(x.filter(late)),
            _rate(x.filter(~late)), f"{x['fico_range_low'].median():.0f}",
            f"{x['annual_inc'].median():,.0f}"]))
    return "\n".join(lines), [figure]
