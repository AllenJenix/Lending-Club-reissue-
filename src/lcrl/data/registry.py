"""Feature registry (DATA-03, DEC-17): which variables may be used, and what derived ones are made of.

data/feature_registry.csv says what MAY be used; configs/features.yaml says what IS used.
The raw rows come from the confirmed verdicts in configs/column_meaning.csv (DEC-27) and the
derived rows from DERIVED below, so the file and the code cannot drift apart.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict

from lcrl.config import CONFIG_DIR
from lcrl.eda.derived import FICO_AVG, PAYMENT_TO_INCOME
from lcrl.eda.leakage import BUCKETS, Meaning, load_meaning
from lcrl.eda.simple_models import HISTORY, RECOMPUTED, monthly_payment

FIELDS = ("name", "kind", "ingredients", "formula", "scope", "allowed", "evidence")
SCOPES = ("row", "cross_row", "uses_label")
# (variable, banned ingredient): the only exception to "a banned ingredient bans the variable".
EXCEPTION = (HISTORY, "issue_d")  # DEC-27


class RegistryError(Exception):
    """A variable breaks the rules of the feature registry."""


@dataclass(frozen=True)
class Feature:
    name: str
    kind: str                     # raw / derived
    ingredients: tuple[str, ...]  # derived only
    formula: str
    scope: str                    # row / cross_row / uses_label
    allowed: bool
    evidence: str


@dataclass(frozen=True)
class Derived:
    name: str
    ingredients: tuple[str, ...]
    formula: str
    value: pl.Expr
    evidence: str

    def compute(self, df: pl.DataFrame) -> pl.Series:
        """The formula sees the registered ingredients and nothing else (R7)."""
        try:
            return df.select(self.ingredients).select(self.value.alias(self.name)).to_series()
        except pl.exceptions.ColumnNotFoundError as e:
            raise RegistryError(f"{self.name}: not a registered ingredient: {e}") from e


def _month_number(column: str) -> pl.Expr:
    return pl.col(column).dt.year().cast(pl.Int32) * 12 + pl.col(column).dt.month()


# All use values of one loan only (DEC-35). A later one may use an earlier one.
DERIVED = (
    Derived("fico_avg", ("fico_range_low", "fico_range_high"),
            "(fico_range_low + fico_range_high) / 2", FICO_AVG.value, "reports/eda.md 8.3절, 8.6절"),
    Derived(HISTORY, ("issue_d", "earliest_cr_line"),
            "issue_d - earliest_cr_line (months)",
            (_month_number("issue_d") - _month_number("earliest_cr_line")).cast(pl.Float64),
            "reports/eda.md 8.3절; DEC-27(issue_d 예외)"),
    Derived(RECOMPUTED, ("loan_amnt", "int_rate", "term"),
            "loan_amnt * r / (1 - (1 + r)^-term), r = int_rate / 1200",
            monthly_payment(pl.col("loan_amnt"), pl.col("int_rate"), pl.col("term").cast(pl.Float64)),
            "reports/eda.md 8.3절; DEC-27(원본 installment 금지)"),
    Derived("payment_to_income", (RECOMPUTED, "annual_inc"),
            "installment_requested / (annual_inc / 12); blank if annual_inc is 0",
            PAYMENT_TO_INCOME, "reports/eda.md 8.4절, 8.6절; DEC-33(M4 후보)"),
)


def add_derived(df: pl.DataFrame, derived: Iterable[Derived] = DERIVED) -> pl.DataFrame:
    for d in derived:
        df = df.with_columns(d.compute(df))
    return df


def build_registry(meaning: list[Meaning] | None = None) -> list[Feature]:
    raw = [
        Feature(m.name, "raw", (), "", "row", m.final == "allow",
                f"DEC-27; reports/column_verdicts.md({BUCKETS[m.bucket]})")
        for m in (load_meaning() if meaning is None else meaning)
    ]
    return raw + [Feature(d.name, "derived", d.ingredients, d.formula, "row", True, d.evidence)
                  for d in DERIVED]


def write_registry(rows: list[Feature], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for r in rows:
            w.writerow([r.name, r.kind, ";".join(r.ingredients), r.formula, r.scope,
                        "allow" if r.allowed else "ban", r.evidence])


def read_registry(path: Path) -> list[Feature]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if (r["kind"] not in ("raw", "derived") or r["scope"] not in SCOPES
                or r["allowed"] not in ("allow", "ban")):
            raise RegistryError(f"{r['name']}: unknown kind, scope or verdict")
        out.append(Feature(r["name"], r["kind"], tuple(filter(None, r["ingredients"].split(";"))),
                           r["formula"], r["scope"], r["allowed"] == "allow", r["evidence"]))
    return out


def _by_name(rows: Sequence[Feature]) -> dict[str, Feature]:
    by = {r.name: r for r in rows}
    if len(by) != len(rows):
        raise RegistryError("a name is registered twice")
    return by


def check_raw_columns(rows: Sequence[Feature], meaning: list[Meaning]) -> None:
    """R1: every raw column is registered, with the confirmed verdict."""
    have = {n: r.allowed for n, r in _by_name(rows).items() if r.kind == "raw"}
    want = {m.name: m.final == "allow" for m in meaning}
    if have != want:
        wrong = sorted(n for n in have.keys() | want.keys() if have.get(n) != want.get(n))
        raise RegistryError(f"raw columns that differ from column_meaning.csv: {wrong}")


def raw_ingredients(name: str, rows: Sequence[Feature], _path: tuple[str, ...] = ()) -> set[str]:
    """Raw columns behind a variable, all the way down."""
    if name in _path:
        raise RegistryError(f"variables made of each other: {(*_path, name)}")
    r = next((r for r in rows if r.name == name), None)
    if r is None:
        raise RegistryError(f"not registered: {name}")
    if r.kind == "raw":
        return {name}
    if not r.ingredients:
        raise RegistryError(f"{name}: derived without ingredients")
    return set().union(*(raw_ingredients(i, rows, (*_path, name)) for i in r.ingredients))


def check_ingredients(rows: Sequence[Feature]) -> None:
    """R3, R6: a banned ingredient bans the variable, however many steps away."""
    by = _by_name(rows)

    def banned(name: str) -> set[str]:
        """Banned variables below `name`. The exception holds for that one variable only."""
        found: set[str] = set()
        for i in by[name].ingredients:
            if not by[i].allowed and (name, i) != EXCEPTION:
                found.add(i)
            found |= banned(i)
        return found

    for r in rows:
        if r.kind == "derived":
            raw_ingredients(r.name, rows)  # unregistered names and circles stop here
            if r.allowed and (bad := banned(r.name)):
                raise RegistryError(f"{r.name}: allowed but made of banned {sorted(bad)}")


def check_row_scope(d: Derived, df: pl.DataFrame) -> None:
    """R8: computed one loan at a time, a `row` variable gives the same values."""
    whole = d.compute(df)
    single = pl.concat([d.compute(df[i : i + 1]) for i in range(df.height)])
    if not whole.equals(single, null_equal=True):
        raise RegistryError(f"{d.name}: registered as row but depends on other loans")


class Features(BaseModel):
    """configs/features.yaml: the inputs each model really gets."""

    model_config = ConfigDict(extra="forbid")

    credit_model: list[str]
    rl_policy: list[str]
    m4_candidates: list[str]  # not used until M4 stage 1 confirms them (DEC-33)


def load_features(path: Path | None = None) -> Features:
    with (path or CONFIG_DIR / "features.yaml").open(encoding="utf-8") as f:
        return Features(**yaml.safe_load(f))


def check_inputs(features: Features, rows: Sequence[Feature]) -> None:
    """R2: every input is registered and allowed."""
    ok = {n for n, r in _by_name(rows).items() if r.allowed}
    for model, names in features.model_dump().items():
        if bad := sorted(set(names) - ok):
            raise RegistryError(f"{model}: banned or not registered: {bad}")
        if len(set(names)) != len(names):
            raise RegistryError(f"{model}: an input is listed twice")


def check_same_information(features: Features, rows: Sequence[Feature]) -> None:
    """R9: the RL policy gets no raw information the credit model lacks (DEC-33)."""
    rl, credit = (set().union(*(raw_ingredients(n, rows) for n in names))
                  for names in (features.rl_policy, features.credit_model))
    if extra := sorted(rl - credit):
        raise RegistryError(f"only the RL policy sees {extra}")


def check_registry(rows: Sequence[Feature], features: Features) -> None:
    check_raw_columns(rows, load_meaning())
    check_ingredients(rows)
    check_inputs(features, rows)
    check_same_information(features, rows)
