"""Turn raw strings into numbers and months, and count what could not be converted.

The yearly parquet keeps every column as text (DATA-01 rule b). Failures are never dropped
silently: each function returns the converted values together with a ParseCount.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

# Text that means "no value" (DEC-26: a written-out `n/a` counts as missing).
BLANK_TEXT = ("", "n/a", "na", "nan", "none", "null")
# In these columns "NONE" is a real category, not a missing value (2007-2013: 50 loans).
NONE_IS_A_VALUE = ("home_ownership",)


@dataclass(frozen=True)
class ParseCount:
    column: str
    rows: int
    blank: int    # null or text meaning "no value"
    failed: int   # had a value, but it could not be converted


def is_blank(s: pl.Series) -> pl.Series:
    """True where the value is null or only says "no value"."""
    blank = [t for t in BLANK_TEXT if not (t == "none" and s.name in NONE_IS_A_VALUE)]
    return s.is_null() | s.str.strip_chars().str.to_lowercase().is_in(blank).fill_null(True)


def _finish(raw: pl.Series, value: pl.Series) -> tuple[pl.Series, ParseCount]:
    blank = is_blank(raw)
    failed = value.is_null() & ~blank
    return value, ParseCount(raw.name, len(raw), int(blank.sum()), int(failed.sum()))


def parse_number(s: pl.Series) -> tuple[pl.Series, ParseCount]:
    """'10000' -> 10000.0, ' 13.5%' -> 13.5 (percent stays percent; divide by 100 yourself)."""
    text = s.str.strip_chars().str.strip_suffix("%").str.strip_chars()
    value = text.cast(pl.Float64, strict=False)
    df = pl.DataFrame({"v": value, "blank": is_blank(s)})
    value = df.select(
        pl.when(pl.col("v").is_finite() & ~pl.col("blank")).then(pl.col("v")).alias(s.name)
    ).to_series()
    return _finish(s, value)


def parse_month(s: pl.Series) -> tuple[pl.Series, ParseCount]:
    """'Dec-2011' -> 2011-12-01."""
    value = ("01-" + s.str.strip_chars()).str.to_date("%d-%b-%Y", strict=False).alias(s.name)
    return _finish(s, value)
