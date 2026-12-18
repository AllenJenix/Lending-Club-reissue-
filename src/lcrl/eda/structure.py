"""Whole-period structure check and the first-fold data condition (DEC-23, DEC-26).

For 2014+ issues this module gives out only what DEC-23 allows: row counts, counts by `term`,
finished / unfinished counts, missing rates, conversion failures, and the list of category names.
No mean, quantile, or per-category count of an input column is computed for those years.
Run after the blocked list is final (section 1).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from pathlib import Path

import polars as pl

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import (
    CONTENT_LAST_YEAR,
    NONTERMINAL,
    STRUCTURE_BLOCKED,
    STRUCTURE_LAST_YEAR,
    TERMINAL,
    load_content,
    load_structure,
)
from lcrl.data.parse import is_blank, parse_month, parse_number
from lcrl.eda.leakage import DATE_COLUMNS, Meaning, is_default, load_meaning

YEARS = range(2007, STRUCTURE_LAST_YEAR + 1)
CATEGORY_COLUMNS = (
    "term", "grade", "sub_grade", "emp_length", "home_ownership", "verification_status",
    "verification_status_joint", "purpose", "addr_state", "initial_list_status",
    "application_type",
)
TEXT_COLUMNS = ("emp_title", "title", "url", "zip_code")
MAX_LISTED = 50  # DEC-23 (b): category names may be listed only up to this many
BATCH = 30

# Core application variables (DEC-26). FICO counts once.
CORE_15 = {
    "emp_length": ("emp_length",), "home_ownership": ("home_ownership",),
    "annual_inc": ("annual_inc",), "verification_status": ("verification_status",),
    "purpose": ("purpose",), "dti": ("dti",), "delinq_2yrs": ("delinq_2yrs",),
    "earliest_cr_line": ("earliest_cr_line",), "fico": ("fico_range_low", "fico_range_high"),
    "inq_last_6mths": ("inq_last_6mths",), "open_acc": ("open_acc",), "pub_rec": ("pub_rec",),
    "revol_bal": ("revol_bal",), "revol_util": ("revol_util",), "total_acc": ("total_acc",),
}
# Blank because it does not apply: (column, column that explains it, value). Checked on ~2013.
NOT_APPLICABLE = (
    ("mths_since_last_delinq", "delinq_2yrs", 0), ("mths_since_last_record", "pub_rec", 0),
    ("mths_since_last_major_derog", "num_accts_ever_120_pd", 0),
    ("mths_since_recent_inq", "inq_last_6mths", 0), ("mo_sin_old_il_acct", "num_il_tl", 0),
    ("mths_since_recent_bc_dlq", "pct_tl_nvr_dlq", 100),
    ("mths_since_recent_revol_delinq", "pct_tl_nvr_dlq", 100), ("bc_util", "num_bc_sats", 0),
)
CORE_ABSENT_AT = 0.5
CORE_ABSENT_LIMIT = 8


def counts_by_month(yearly_dir: Path | None = None) -> pl.DataFrame:
    """issue month x term: loans and how many are finished. All years."""
    df = load_structure(["issue_d", "term", "loan_status"], yearly_dir=yearly_dir)
    df = df.with_columns(parse_month(df["issue_d"])[0].alias("month"))
    return (
        df.group_by("issue_year", "month", "term")
        .agg(pl.len().alias("loans"),
             (pl.col("loan_status") == TERMINAL).sum().alias("finished"),
             (pl.col("loan_status") == NONTERMINAL).sum().alias("unfinished"))
        .sort("month", "term")
    )


def missing_by_month(names: list[str], yearly_dir: Path | None = None) -> pl.DataFrame:
    """Long table: column, month, loans, blank. Blocked columns must not be passed in."""
    parts = []
    for year in YEARS:
        for i in range(0, len(names), BATCH):
            batch = names[i : i + BATCH]
            cols = batch if "issue_d" in batch else [*batch, "issue_d"]
            df = load_structure(cols, [year], yearly_dir)
            month = parse_month(df["issue_d"])[0]
            flags = pl.DataFrame([is_blank(df[c]).alias(c) for c in batch])
            parts.append(
                flags.with_columns(month.alias("month"))
                .unpivot(index="month", variable_name="column", value_name="blank")
                .group_by("column", "month")
                .agg(pl.len().alias("loans"), pl.col("blank").sum())
            )
    return pl.concat(parts).sort("column", "month")


def check_formats(names: list[str], yearly_dir: Path | None = None
                  ) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, set[str]]]]:
    """Conversion failures and category names, split into ~2013 and 2014+."""
    failed: dict[str, dict[str, int]] = {}
    values: dict[str, dict[str, set[str]]] = {}
    for year in YEARS:
        era = "early" if year <= CONTENT_LAST_YEAR else "late"
        for i in range(0, len(names), BATCH):
            batch = names[i : i + BATCH]
            df = load_structure(batch, [year], yearly_dir)
            for c in batch:
                if c in TEXT_COLUMNS:
                    continue
                if c in CATEGORY_COLUMNS:
                    seen = set(df[c].filter(~is_blank(df[c])).unique().to_list())
                    values.setdefault(c, {"early": set(), "late": set()})[era] |= seen
                    continue
                count = (parse_month if c in DATE_COLUMNS else parse_number)(df[c])[1]
                failed.setdefault(c, {"early": 0, "late": 0})[era] += count.failed
    return failed, values


def first_filled_month(t: pl.DataFrame) -> date | None:
    """First month in which at least half of the column's usual fill rate is reached.

    `t`: one column of missing_by_month().
    """
    t = t.with_columns((1 - pl.col("blank") / pl.col("loans")).alias("fill")).sort("month")
    if t["fill"].max() == 0:
        return None
    usual = t.filter(pl.col("fill") > 0)["fill"].median()
    return t.filter((pl.col("fill") >= 0.5 * usual) & (pl.col("fill") > 0))["month"].min()


def core_missing(yearly_dir: Path | None = None) -> tuple[int, dict[str, float]]:
    """DEC-26: missing rate of the 15 core variables in finished 36-month loans of 2007-2010."""
    cols = [c for group in CORE_15.values() for c in group]
    df = load_content([*cols, "term", "loan_status"], range(2007, 2011), yearly_dir)
    df = df.filter((pl.col("term") == "36 months")
                   & is_default(df["loan_status"]).is_not_null())
    out = {}
    for name, group in CORE_15.items():
        blank = pl.Series([False] * df.height)
        for c in group:
            blank = blank | is_blank(df[c])
        out[name] = float(blank.mean())
    return df.height, out


def structure_columns(meaning: list[Meaning]) -> list[str]:
    return [m.name for m in meaning if m.name not in STRUCTURE_BLOCKED]


def fold_availability(names: list[str], yearly_dir: Path | None = None
                      ) -> list[tuple[date | None, list[str], list[float]]]:
    """Per introduction month: columns, and the share of 36-month training loans issued since.

    Training ends in 2010, 2011, 2012, 2013 for the folds tested on 2014, 2015, 2016, 2017.
    """
    df = load_content(list(dict.fromkeys([*names, "issue_d", "term"])), yearly_dir=yearly_dir)
    month = parse_month(df["issue_d"])[0]
    groups: dict[date | None, list[str]] = defaultdict(list)
    for c in names:
        t = (pl.DataFrame({"month": month, "b": is_blank(df[c])}).group_by("month")
             .agg(pl.len().alias("loans"), pl.col("b").sum().alias("blank")))
        groups[first_filled_month(t)].append(c)
    base = pl.DataFrame({"m": month, "y": df["issue_year"], "t": df["term"]}).filter(
        pl.col("t") == "36 months")
    out = []
    for start in sorted(groups, key=lambda d: (d is None, d)):
        share = [0.0 if start is None
                 else float((base.filter(pl.col("y") <= last)["m"] >= start).mean())
                 for last in (2010, 2011, 2012, 2013)]
        out.append((start, groups[start], share))
    return out


def not_applicable(yearly_dir: Path | None = None) -> list[tuple[str, str, float, float]]:
    """2013 issues: share of blanks explained by the other column, next to the blank rate."""
    cols = list(dict.fromkeys(c for a, b, _ in NOT_APPLICABLE for c in (a, b)))
    df = load_content(cols, [2013], yearly_dir)
    out = []
    for c, other, value in NOT_APPLICABLE:
        blank = is_blank(df[c])
        hit = (parse_number(df[other])[0] == value).fill_null(False)
        out.append((c, f"`{other}` = {value}", float(blank.mean()), float(hit.filter(blank).mean())))
    return out


def zero_means_none(yearly_dir: Path | None = None) -> list[tuple[str, str, int, int, int]]:
    """Early loans say 0 ("0 months ago") where later loans are blank ("never")."""
    df = load_content(["issue_d", "delinq_2yrs", "pub_rec", "mths_since_last_delinq",
                       "mths_since_last_record"], yearly_dir=yearly_dir)
    late = parse_month(df["issue_d"])[0] >= date(2008, 7, 1)
    out = []
    for c, other in (("mths_since_last_delinq", "delinq_2yrs"), ("mths_since_last_record", "pub_rec")):
        zero = (parse_number(df[c])[0] == 0).fill_null(False)
        odd = zero & (parse_number(df[other])[0] == 0).fill_null(False)
        out.append((c, other, int((odd & ~late).sum()), int((odd & late).sum()), int((~late).sum())))
    return out


def months_to_finish(yearly_dir: Path | None = None) -> str:
    """~2013 only: how long paid loans took, and whether any month is missing in the records."""
    raw = load_content(["issue_d", "last_pymnt_d", "term", "loan_status"], yearly_dir=yearly_dir)
    issued, last = parse_month(raw["issue_d"])[0], parse_month(raw["last_pymnt_d"])[0]

    def number(s: pl.Series) -> pl.Series:
        return s.dt.year().cast(pl.Int32) * 12 + s.dt.month()

    df = pl.DataFrame({"k": number(last) - number(issued), "term": raw["term"],
                       "y": is_default(raw["loan_status"])}).filter(pl.col("y") == 0).drop_nulls()
    lines = ["**완납 대출이 끝나기까지 걸린 개월 수**(\\~2013 발행분)", "",
             "| 만기 | 완납 건수 | 만기 전 | 만기\\~만기 + 1개월 | 그 뒤 |", "| --- | ---: | ---: | ---: | ---: |"]
    for n in (36, 60):
        k = df.filter(pl.col("term") == f"{n} months")["k"]
        lines.append(f"| {n}개월 | {len(k):,} | {_p(float((k < n).mean()))} | "
                     f"{_p(float(k.is_between(n, n + 1).mean()))} | {_p(float((k > n + 1).mean()))} |")
    seen = set(number(last.drop_nulls()).to_list())
    gaps = [m for m in range(2008 * 12 + 1, 2018 * 12 + 13) if m not in seen]
    lines += ["", f"2008\\~2018년 가운데 마지막 상환이 한 건도 기록되지 않은 달: {len(gaps)}개."]
    return "\n".join(lines)


def draw_missing_map(missing: pl.DataFrame, order: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    wide = (missing.with_columns((100 * pl.col("blank") / pl.col("loans")).alias("r"))
            .pivot(on="column", index="month", values="r").sort("month"))
    cols = [c for c in order if wide[c].max() > 5]
    data = np.array([wide[c].to_list() for c in cols], dtype=float)
    months = wide["month"].to_list()
    with plt.rc_context({"font.family": ["Malgun Gothic", "DejaVu Sans"]}):
        fig, ax = plt.subplots(figsize=(12, 0.17 * len(cols) + 1.5))
        im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        ax.set_yticks(range(len(cols)), cols, fontsize=7)
        ticks = [i for i, m in enumerate(months) if m.month == 1]
        ax.set_xticks(ticks, [str(months[i].year) for i in ticks], fontsize=8)
        ax.axvline(months.index(date(2014, 1, 1)) - 0.5, color="black", lw=1)
        ax.set_title("월별 결측률(%): 진할수록 비어 있다. 세로선은 2014-01(평가 기간 시작)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)


def _p(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def section(cfg: DataConfig, _: EdaConfig) -> tuple[str, list[Path]]:
    yearly = cfg.paths.yearly_parquet_dir
    meaning = load_meaning()
    names = structure_columns(meaning)
    counts = counts_by_month(yearly)
    lines = [
        f"차단 열 {len(STRUCTURE_BLOCKED)}개는 읽지 않았다. 2014년 이후는 건수, 종결 여부, 결측률, 형식만 본다.", "",
        "### 발행 연도와 만기별 건수", "",
        "| 발행 연도 | 36개월 | 미종결 | 60개월 | 미종결 |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    by_year = {(y, t): (n, u) for y, t, n, u in counts.group_by("issue_year", "term").agg(
        pl.col("loans").sum(), pl.col("unfinished").sum()).iter_rows()}
    for y in YEARS:
        cells = []
        for t in ("36 months", "60 months"):
            n, u = by_year.get((y, t), (0, 0))
            cells += [f"{n:,}", _p(u / n, 2) if n else "-"]
        lines.append(f"| {y} | " + " | ".join(cells) + " |")

    lines += ["", "### 만기 직전 발행월의 미종결 비율", "",
              "36개월물과 60개월물을 만기가 같은 달끼리 나란히 놓았다.", "",
              "| 만기가 돌아오는 달 | 36개월물 발행월 | 건수 | 미종결 | 60개월물 발행월 | 건수 | 미종결 |",
              "| --- | --- | ---: | ---: | --- | ---: | ---: |"]
    cell = {(m, t): (n, u) for m, t, n, u in
            counts.select("month", "term", "loans", "unfinished").iter_rows()}
    for k in range(12):
        due_y, due_m = 2019 + (9 + k) // 12, (9 + k) % 12 + 1
        row = [f"{due_y}-{due_m:02d}"]
        for years, t in ((3, "36 months"), (5, "60 months")):
            n, u = cell[(date(due_y - years, due_m, 1), t)]
            row += [f"{due_y - years}-{due_m:02d}", f"{n:,}", _p(u / n, 2)]
        lines.append("| " + " | ".join(row) + " |")
    ev = counts.filter((pl.col("term") == "36 months") & (pl.col("month") >= date(2014, 1, 1)))
    lines += ["", "**36개월물 평가 기간의 끝에 따른 미종결 비율**(2014-01부터 누적)", "",
              "| 끝나는 발행월 | 개월 수 | 건수 | 미종결 건수 | 비율 |", "| --- | ---: | ---: | ---: | ---: |"]
    for end in (date(2016, 12, 1), date(2017, 3, 1), date(2017, 4, 1), date(2017, 5, 1), date(2017, 9, 1)):
        x = ev.filter(pl.col("month") <= end)
        n, u = x["loans"].sum(), x["unfinished"].sum()
        lines.append(f"| {str(end)[:7]} | {x.height} | {n:,} | {u:,} | {_p(u / n, 2)} |")

    lines += ["", f"대출이 발행된 달: {counts['month'].n_unique()}개월(2007-06\\~2020-09는 160개월).", "",
              months_to_finish(yearly)]

    missing = missing_by_month(names, yearly)
    figure = cfg.paths.reports_dir / "figures" / "eda" / "missing_by_month.png"
    draw_missing_map(missing, names, figure)
    rates = {(c, y): b / n for c, y, b, n in missing.group_by("column", pl.col("month").dt.year().alias("y"))
             .agg(pl.col("blank").sum(), pl.col("loans").sum())
             .select("column", "y", "blank", "loans").iter_rows()}
    always = [c for c in names if max(rates[c, y] for y in YEARS) < 0.001]
    lines += ["", "### 열별 결측률(%)", "",
              f"모든 해에 0.1% 미만인 열 {len(always)}개는 뺐다: " + ", ".join(f"`{c}`" for c in always) + ".", "",
              "월별 그림: `figures/eda/missing_by_month.png`", "",
              "| 열 | 값이 처음 나온 달 | " + " | ".join(str(y) for y in YEARS) + " |",
              "| --- | --- |" + " ---: |" * len(YEARS)]
    first = dict(missing.filter(pl.col("blank") < pl.col("loans")).group_by("column")
                 .agg(pl.col("month").min()).iter_rows())
    for c in names:
        if c not in always:
            lines.append(f"| `{c}` | {str(first.get(c, '-'))[:7]} | "
                         + " | ".join(f"{100 * rates[c, y]:.1f}" for y in YEARS) + " |")

    failed, values = check_formats(names, yearly)
    bad = {c: n for c, n in failed.items() if n["early"] + n["late"]}
    lines += ["", "### 형식", "",
              f"숫자·날짜 열 {len(failed)}개 중 변환에 실패한 값이 있는 열: "
              + (", ".join(f"`{c}`({n['early']:,} / {n['late']:,})" for c, n in bad.items()) or "없음") + ".", "",
              "| 범주 열 | 범주 수(\\~2013) | 범주 수(2014\\~) | 2014년 이후에만 있는 값 | \\~2013에만 있는 값 |",
              "| --- | ---: | ---: | --- | --- |"]
    for c, v in values.items():
        listed = len(v["early"] | v["late"]) <= MAX_LISTED
        new = ", ".join(sorted(v["late"] - v["early"])) if listed else "목록 생략(50개 초과)"
        gone = ", ".join(sorted(v["early"] - v["late"])) if listed else "목록 생략"
        lines.append(f"| `{c}` | {len(v['early'])} | {len(v['late'])} | {new or '-'} | {gone or '-'} |")

    lines += ["", "### 비어 있는 까닭: 해당 사항이 없는 경우(2013년 발행분)", "",
              "| 열 | 결측률 | 빈 대출 중 오른쪽 조건에 맞는 비율 | 조건 |", "| --- | ---: | ---: | --- |"]
    lines += [f"| `{c}` | {_p(b)} | {_p(h)} | {why} |" for c, why, b, h in not_applicable(yearly)]

    lines += ["", "**반대로, 해당 사항이 없는데 0으로 적힌 대출**(0은 '0개월 전'이라는 뜻이 된다)", "",
              "| 열 | 모순의 조건 | 2008-06까지 | 2008-07\\~2013 | 2008-06까지의 전체 대출 |",
              "| --- | --- | ---: | ---: | ---: |"]
    lines += [f"| `{c}` = 0 | `{o}` = 0 | {a:,} | {b:,} | {n:,} |"
              for c, o, a, b, n in zero_means_none(yearly)]

    allowed = [m.name for m in meaning if m.final == "allow"]
    lines += ["", "### fold별로 학습할 수 있는 변수(허용 열, 36개월물)", "",
              "값은 학습 데이터 가운데 그 열을 수집하기 시작한 달 이후에 발행된 대출의 비율이다.", "",
              "| 수집 시작 | 열 수 | test 2014(\\~2010) | test 2015(\\~2011) | test 2016(\\~2012) | test 2017(\\~2013) | 열 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for start, cols, share in fold_availability(allowed, yearly):
        lines.append(f"| {str(start)[:7]} | {len(cols)} | " + " | ".join(_p(x) for x in share)
                     + " | " + ", ".join(f"`{c}`" for c in cols) + " |")
    return "\n".join(lines), [figure]


def first_fold_section(cfg: DataConfig, _: EdaConfig) -> str:
    n, missing = core_missing(cfg.paths.yearly_parquet_dir)
    absent = [c for c, r in missing.items() if r >= CORE_ABSENT_AT]
    lines = [
        f"2007\\~2010 발행 36개월물 종결 대출 {n:,}건 기준이다.", "",
        "| 핵심 신청 변수 | 결측률 | 부재(50% 이상) |", "| --- | ---: | --- |",
    ]
    lines += [f"| `{c}` | {_p(r, 2)} | {'예' if r >= CORE_ABSENT_AT else '아니오'} |" for c, r in missing.items()]
    lines += ["", f"- (a) 1만 건 미만인가: {'예' if n < 10_000 else '아니오'}({n:,}건)",
              (f"- (b) 15개 중 {CORE_ABSENT_LIMIT}개 이상 부재인가: "
              f"{'예' if len(absent) >= CORE_ABSENT_LIMIT else '아니오'}({len(absent)}개)")]
    return "\n".join(lines)
