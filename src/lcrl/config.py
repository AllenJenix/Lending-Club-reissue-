"""Load YAML configs into validated objects (SW-04: no hard-coded paths)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class DataPaths(BaseModel):
    raw_csv: Path
    data_dictionary: Path
    yearly_parquet_dir: Path
    dtb3_csv: Path
    feature_registry: Path
    processed_dir: Path
    reports_dir: Path
    experiments_dir: Path

    def resolved(self) -> DataPaths:
        return DataPaths(
            **{k: (PROJECT_ROOT / v if not Path(v).is_absolute() else Path(v))
               for k, v in self.model_dump().items()}
        )


class RawSpec(BaseModel):
    index_column_rename: str
    issue_date_column: str


class Periods(BaseModel):
    content_analysis_max_year: int
    dev_end: str
    eval_start: str
    eval_end: str
    eval_end_60m: str
    embargo_months: int


class DataConfig(BaseModel):
    paths: DataPaths
    raw: RawSpec
    periods: Periods


class ProvisionalReturns(BaseModel):
    """R-B settings used in M1a only; confirmed or changed in M2."""

    investor_service_fee: float = Field(ge=0, lt=1)
    recovery_lag_months: int = Field(ge=0)
    recovery_lag_months_also: list[int]


class GaugeSettings(BaseModel):
    """Exam gauge (DEC-25, plan B-4)."""

    first_month: str
    last_month: str
    min_volume_share: float = Field(gt=0, le=1)
    sample_months: int = Field(ge=2)
    n_boot: int = Field(ge=1000)  # EVAL-05
    min_block_months: int = Field(ge=3)  # DEC-12
    sensitivity_blocks: list[int]
    multiplier: float = Field(gt=0)
    seed: int


class EdaConfig(BaseModel):
    provisional_returns: ProvisionalReturns
    gauge: GaugeSettings


class Profile(BaseModel):
    name: str
    sample_frac: float = Field(gt=0, le=1)
    workers: int = Field(ge=1)
    device: str
    csv_block_size_mb: int = Field(ge=1)


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data_config(path: Path | None = None) -> DataConfig:
    cfg = DataConfig(**_read_yaml(path or CONFIG_DIR / "data.yaml"))
    cfg.paths = cfg.paths.resolved()
    return cfg


def load_eda_config(path: Path | None = None) -> EdaConfig:
    return EdaConfig(**_read_yaml(path or CONFIG_DIR / "eda.yaml"))


def load_profile(name: str) -> Profile:
    path = CONFIG_DIR / f"profile_{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"profile not found: {path}")
    return Profile(**_read_yaml(path))
