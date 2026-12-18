"""`lcrl eda` skeleton: input checks, output file, agreed settings. No loan data is read."""

from __future__ import annotations

from pathlib import Path

import pytest

from lcrl.config import DataConfig, load_data_config, load_eda_config
from lcrl.eda.run import check_inputs, run_eda


@pytest.fixture()
def cfg(tmp_path: Path) -> DataConfig:
    c = load_data_config()
    c.paths.yearly_parquet_dir = tmp_path / "years"
    c.paths.reports_dir = tmp_path / "reports"
    c.paths.dtb3_csv = tmp_path / "DTB3.csv"
    c.paths.dtb3_csv.write_text("observation_date,DTB3\n")
    for y in range(2007, 2021):
        d = c.paths.yearly_parquet_dir / f"issue_year={y}"
        d.mkdir(parents=True)
        (d / "part-0.parquet").write_bytes(b"never opened")
    return c


def test_input_checks(cfg: DataConfig) -> None:
    assert check_inputs(cfg) == []
    cfg.paths.dtb3_csv.unlink()
    (cfg.paths.yearly_parquet_dir / "issue_year=2015" / "part-0.parquet").unlink()
    cfg.periods.content_analysis_max_year = 2014
    assert len(check_inputs(cfg)) == 3


def test_run_writes_numbers_file(cfg: DataConfig) -> None:
    r = run_eda(cfg, load_eda_config(), [("가", lambda c, e: "| 표 |"), ("나", None)])
    text = r.files[0].read_text(encoding="utf-8")
    assert r.sections_done == ["가"] and r.files[0].name == "eda_numbers.md"
    assert "| 표 |" in text and "아직 계산하지 않았다" in text


def test_agreed_settings() -> None:
    e = load_eda_config()
    assert (e.provisional_returns.investor_service_fee, e.provisional_returns.recovery_lag_months,
            e.provisional_returns.recovery_lag_months_also) == (0.01, 0, [3])
    g = e.gauge
    assert (g.min_volume_share, g.sample_months, g.min_block_months, g.multiplier) == (0.8, 40, 3, 2.8)
    assert g.sensitivity_blocks == [3, 6, 12] and g.n_boot >= 1000
    assert (g.first_month, g.last_month) == ("2010-01", "2013-12")


def test_gauge_length_is_the_evaluation_length() -> None:  # DEC-28: 40 months
    p = load_data_config().periods
    (y0, m0), (y1, m1) = (tuple(map(int, d.split("-"))) for d in (p.eval_start, p.eval_end))
    assert (y1 - y0) * 12 + m1 - m0 + 1 == load_eda_config().gauge.sample_months == 40
