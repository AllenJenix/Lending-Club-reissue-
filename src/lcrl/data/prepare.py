"""`lcrl prepare` (M1b): registry, then the state and outcomes tables for issues up to 2013.

Issues of 2014 and later are never opened here (DEC-31). Folds and preprocessing come next.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from lcrl.config import DataConfig
from lcrl.data.load import CONTENT_FIRST_YEAR, CONTENT_LAST_YEAR, load_content
from lcrl.data.registry import build_registry, check_registry, load_features, write_registry
from lcrl.data.tables import build_tables, label_summary, raw_columns, write_tables


@dataclass(frozen=True)
class PrepareResult:
    files: list[Path]
    rows_read: int
    unfinished_excluded: int
    zeros_made_blank: dict[str, int]
    loans: int
    loans_36m_up_to: dict[int, int]  # issue year -> 36-month loans issued up to that year
    labels: list[dict[str, float]]


def run_prepare(cfg: DataConfig) -> PrepareResult:
    rows = build_registry()
    check_registry(rows, load_features())
    write_registry(rows, cfg.paths.feature_registry)

    raw = load_content(raw_columns(rows), yearly_dir=cfg.paths.yearly_parquet_dir)
    t = build_tables(raw, rows)
    files = write_tables(t, cfg.paths.processed_dir, rows)
    year = t.state.filter(pl.col("term") == 36)["issue_month"].dt.year()
    return PrepareResult(
        [cfg.paths.feature_registry, *files], t.rows_read, t.unfinished_excluded,
        t.zeros_made_blank, t.state.height,
        {y: int((year <= y).sum()) for y in range(CONTENT_FIRST_YEAR, CONTENT_LAST_YEAR + 1)},
        label_summary(t.outcomes),
    )
