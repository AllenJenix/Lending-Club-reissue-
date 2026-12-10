"""`loan_status` full value table for M0 (DATA-02, DEC-19), split by DATA-13 layers.

Absolute rule 7: for issue years after `content_analysis_max_year` (2014+), outcome
numbers must not be seen. So this module only ever emits, for those years:
row count, terminal / non-terminal counts, and the combined count of the two
"Does not meet the credit policy" values (a presence check, not an outcome split).
Per-value counts (e.g. Charged Off vs Fully Paid) are emitted only for <= max year.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.dataset as ds

FULLY_PAID = "Fully Paid"
CHARGED_OFF = "Charged Off"
D9_PAID = "Does not meet the credit policy. Status:Fully Paid"
D9_CHARGED = "Does not meet the credit policy. Status:Charged Off"
D9_VALUES = (D9_PAID, D9_CHARGED)

# Terminal = outcome known. Default label mapping (0/1/exclude) is fixed in M1b (DATA-02).
TERMINAL_VALUES = frozenset({FULLY_PAID, CHARGED_OFF, D9_PAID, D9_CHARGED})
NONTERMINAL_VALUES = frozenset(
    {"Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Default", "Issued"}
)


def classify(value: str | None) -> str:
    if value in TERMINAL_VALUES:
        return "terminal"
    if value in NONTERMINAL_VALUES:
        return "nonterminal"
    return "unclassified"


@dataclass
class StatusTables:
    max_content_year: int
    distinct_values: list[str]                       # all years, values only (no counts)
    unclassified_values: list[str]
    # <= max year: {(year, term, status): count}
    content_counts: dict[tuple[str, str, str], int] = field(default_factory=dict)
    # > max year: {year: {"rows", "terminal", "nonterminal", "unclassified", "d9_combined"}}
    structure_only: dict[str, dict[str, int]] = field(default_factory=dict)


def _is_content_year(year: str, max_year: int) -> bool:
    return year.isdigit() and int(year) <= max_year


def build_status_tables(yearly_dir: Path, max_content_year: int) -> StatusTables:
    dataset = ds.dataset(str(yearly_dir), format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["issue_year", "term", "loan_status"])
    grouped = table.group_by(["issue_year", "term", "loan_status"]).aggregate(
        [([], "count_all")]
    ).to_pylist()

    distinct = sorted({str(r["loan_status"]) for r in grouped})
    tables = StatusTables(
        max_content_year=max_content_year,
        distinct_values=distinct,
        unclassified_values=[v for v in distinct if classify(v) == "unclassified"],
    )
    for r in grouped:
        year, term, status, n = str(r["issue_year"]), r["term"], r["loan_status"], r["count_all"]
        if _is_content_year(year, max_content_year):
            key = (year, str(term).strip(), str(status))
            tables.content_counts[key] = tables.content_counts.get(key, 0) + n
        else:
            s = tables.structure_only.setdefault(
                year, {"rows": 0, "terminal": 0, "nonterminal": 0, "unclassified": 0, "d9_combined": 0}
            )
            s["rows"] += n
            s[classify(status)] += n
            if status in D9_VALUES:
                s["d9_combined"] += n
    return tables


def d9_summary(t: StatusTables, first_fold_last_year: int = 2010) -> dict:
    """D9 counts and default rates (content years only) + DEC-19 reopen inputs."""
    by_year: dict[str, dict[str, int]] = {}
    for (year, term, status), n in t.content_counts.items():
        y = by_year.setdefault(year, {"fp": 0, "co": 0, "d9_fp": 0, "d9_co": 0})
        key = {FULLY_PAID: "fp", CHARGED_OFF: "co", D9_PAID: "d9_fp", D9_CHARGED: "d9_co"}.get(status)
        if key:
            y[key] += n

    def rate(co: int, fp: int) -> float | None:
        return co / (co + fp) if (co + fp) else None

    # First fold (test 2014) trains on 36-month loans issued <= 2010 (strict embargo).
    ff = {"terminal": 0, "d9": 0}
    for (year, term, status), n in t.content_counts.items():
        if int(year) <= first_fold_last_year and term.startswith("36") and status in TERMINAL_VALUES:
            ff["terminal"] += n
            if status in D9_VALUES:
                ff["d9"] += n

    years_with_d9 = sorted(y for y, v in by_year.items() if v["d9_fp"] + v["d9_co"] > 0)
    later_years_with_d9 = sorted(y for y, s in t.structure_only.items() if s["d9_combined"] > 0)
    tot = {k: sum(v[k] for v in by_year.values()) for k in ("fp", "co", "d9_fp", "d9_co")}
    return {
        "by_year": {
            y: {
                **v,
                "default_rate_main": rate(v["co"], v["fp"]),
                "default_rate_d9": rate(v["d9_co"], v["d9_fp"]),
                "default_rate_merged": rate(v["co"] + v["d9_co"], v["fp"] + v["d9_fp"]),
            }
            for y, v in sorted(by_year.items())
        },
        "total_content_years": {
            **tot,
            "default_rate_main": rate(tot["co"], tot["fp"]),
            "default_rate_d9": rate(tot["d9_co"], tot["d9_fp"]),
            "default_rate_merged": rate(tot["co"] + tot["d9_co"], tot["fp"] + tot["d9_fp"]),
        },
        "years_with_d9_content": years_with_d9,
        "years_with_d9_after_content": later_years_with_d9,
        "first_fold_36m_terminal": ff["terminal"],
        "first_fold_36m_d9": ff["d9"],
        "first_fold_d9_share": ff["d9"] / ff["terminal"] if ff["terminal"] else None,
    }
