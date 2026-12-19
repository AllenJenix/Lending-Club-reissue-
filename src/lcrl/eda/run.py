"""`lcrl eda`: run the EDA sections in the agreed order and write reports/eda_numbers.md.

Sections are added in sessions 3 and 4 (plan B-6). A section is a function that takes the two
configs and returns Markdown, or (Markdown, extra files it wrote). Order matters: leakage first, then the structure check (DEC-23).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from lcrl.config import DataConfig, EdaConfig
from lcrl.data.load import CONTENT_FIRST_YEAR, CONTENT_LAST_YEAR, STRUCTURE_LAST_YEAR
from lcrl.eda import derived, drift, gauge_section, label, leakage, realized, structure

Section = Callable[[DataConfig, EdaConfig], str | tuple[str, list[Path]]]

# (title, function). None: not implemented yet.
SECTIONS: list[tuple[str, Section | None]] = [
    ("① 누수 분석(~2013)", leakage.section),
    ("전체 기간 구조 점검", structure.section),
    ("첫 fold 학습 데이터 조건(DEC-26)", structure.first_fold_section),
    ("② label 정의와 검열", label.section),
    ("③ 시기별 변화", drift.section),
    ("④ 실현 수익률(임시 계산)", realized.section),
    ("시험의 눈금(DEC-25)", gauge_section.section),
    ("⑤ 파생변수 후보", derived.section),
]


@dataclass
class EdaResult:
    sections_done: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)


def check_inputs(cfg: DataConfig) -> list[str]:
    """Problems that must stop the run. Looks at file names only, opens no loan data."""
    problems = []
    if cfg.periods.content_analysis_max_year != CONTENT_LAST_YEAR:
        problems.append(
            f"data.yaml content_analysis_max_year must be {CONTENT_LAST_YEAR} (absolute rule 7)"
        )
    for year in range(CONTENT_FIRST_YEAR, STRUCTURE_LAST_YEAR + 1):
        folder = cfg.paths.yearly_parquet_dir / f"issue_year={year}"
        if not any(folder.glob("*.parquet")):
            problems.append(f"missing {folder} (run `uv run lcrl data` first)")
    if not cfg.paths.dtb3_csv.exists():
        problems.append(f"missing {cfg.paths.dtb3_csv} (FRED DTB3, DATA-09)")
    return problems


def run_eda(cfg: DataConfig, eda_cfg: EdaConfig,
            sections: list[tuple[str, Section | None]] | None = None) -> EdaResult:
    result = EdaResult()
    path = cfg.paths.reports_dir / "eda_numbers.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# EDA 숫자 표",
        "",
        "`uv run lcrl eda`가 자동으로 만든다. 손으로 고치지 않는다. 판단과 근거는 `eda.md`에 적는다.",
        "",
    ]
    for title, func in SECTIONS if sections is None else sections:
        lines += [f"## {title}", ""]
        if func is None:
            lines += ["아직 계산하지 않았다.", ""]
        else:
            out = func(cfg, eda_cfg)
            text, files = out if isinstance(out, tuple) else (out, [])
            lines += [text, ""]
            result.files += files
            result.sections_done.append(title)
    path.write_text("\n".join(lines), encoding="utf-8")
    result.files.insert(0, path)
    return result
