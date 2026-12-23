"""`uv run lcrl <command>`: the only entry point for pipeline steps (DEC-21, SW-03).

Roles: (1) automation from config files, (2) checks before each step,
(3) a run record under experiments/ for every run.

Commands (names fixed in M0; implemented in the milestone shown):
  check_gpu   M0   environment / GPU check
  data        M0   raw CSV -> yearly parquet, loan_status table
  eda         M1a  EDA (<=2013 content analysis only)
  prepare     M1b  label, registry, outcomes, fold/embargo split, preprocessing
  check       M1b  registry and split/embargo checks
  baselines   M3   B0-B5, credit model, replication
  train       M4   RL training for one fold and seed
  final_eval  M6   the only command that opens test; runs once, then locks
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from typing import Annotated

import psutil
import typer

from lcrl.config import PROJECT_ROOT, load_data_config, load_eda_config, load_profile
from lcrl.runlog import file_sha256, write_run_record

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

ProfileOpt = Annotated[str, typer.Option("--profile", "-p", help="laptop | desktop")]


def _gb(n: float) -> str:
    return f"{n / 1024**3:.1f} GB"


@app.command("check_gpu")
def check_gpu(profile: ProfileOpt = "laptop") -> None:
    """Python, package versions, GPU visibility for torch and XGBoost, CPU fallback."""
    from lcrl.envcheck import check_environment

    prof = load_profile(profile)
    cfg = load_data_config()
    info = check_environment()
    typer.echo(json.dumps(info, indent=2, ensure_ascii=False))
    run_dir = write_run_record(
        cfg.paths.experiments_dir, "check_gpu",
        {"profile": prof.model_dump(), "result": info},
    )
    typer.echo(f"record: {run_dir}")


@app.command("data")
def data(
    profile: ProfileOpt = "laptop",
    overwrite: Annotated[bool, typer.Option(help="rebuild yearly parquet if it exists")] = False,
) -> None:
    """Convert the raw CSV to yearly parquet once and write reports/m0_data_check.md."""
    from lcrl.data import m0_report
    from lcrl.data.convert import convert_to_yearly_parquet, inspect_raw
    from lcrl.data.status_table import build_status_tables, d9_summary

    prof = load_profile(profile)
    cfg = load_data_config()
    raw = cfg.paths.raw_csv
    out = cfg.paths.yearly_parquet_dir
    if not raw.exists():
        raise typer.BadParameter(f"raw file not found: {raw}")

    # Checks before running (SW-02): memory and disk.
    vm = psutil.virtual_memory()
    out.parent.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(out.parent).free
    resources = {
        "프로필": prof.name,
        "전체 메모리": _gb(vm.total),
        "사용 가능 메모리(실행 직전)": _gb(vm.available),
        "디스크 여유(출력 위치)": _gb(disk_free),
        "CSV 묶음 크기": f"{prof.csv_block_size_mb} MB",
    }
    typer.echo(json.dumps(resources, ensure_ascii=False))
    if disk_free < 10 * 1024**3:
        typer.echo("disk free < 10GB; stop (SW-02)")
        raise typer.Exit(code=1)

    fmt = inspect_raw(raw, cfg.raw.index_column_rename)
    typer.echo(f"raw: gzip={fmt.is_gzip}, first bytes {fmt.first_bytes_hex}, {len(fmt.columns)} columns")
    raw_hash = file_sha256(raw, cache_dir=out.parent / ".hash_cache")

    conv = convert_to_yearly_parquet(
        raw, out, cfg.raw.index_column_rename, cfg.raw.issue_date_column,
        prof.csv_block_size_mb, overwrite=overwrite,
    )
    typer.echo(f"converted {conv.rows_written:,} rows into {out}")
    resources["최대 프로세스 메모리(RSS, 변환 후)"] = _gb(psutil.Process().memory_info().rss)

    tables = build_status_tables(out, cfg.periods.content_analysis_max_year)
    d9 = d9_summary(tables)
    report = m0_report.render(
        raw.relative_to(PROJECT_ROOT).as_posix(), raw.stat().st_size, raw_hash,
        fmt, conv, tables, d9, resources,
    )
    cfg.paths.reports_dir.mkdir(exist_ok=True)
    report_path = cfg.paths.reports_dir / "m0_data_check.md"
    report_path.write_text(report, encoding="utf-8")

    run_dir = write_run_record(
        cfg.paths.experiments_dir, "data",
        {
            "profile": prof.model_dump(),
            "raw_sha256": raw_hash,
            "raw_format": asdict(fmt),
            "convert": asdict(conv),
            "resources": resources,
            "report": str(report_path),
        },
    )
    typer.echo(f"report: {report_path}\nrecord: {run_dir}")


def _not_yet(milestone: str) -> None:
    typer.echo(f"이 명령은 {milestone}에서 구현한다(docs/spec.md 10절).")
    raise typer.Exit(code=2)


@app.command("eda")
def eda(profile: ProfileOpt = "laptop") -> None:
    """M1a: EDA on <=2013 issues (DATA-13). Writes reports/eda_numbers.md."""
    from lcrl.eda.run import check_inputs, run_eda

    prof = load_profile(profile)
    cfg = load_data_config()
    eda_cfg = load_eda_config()
    problems = check_inputs(cfg)
    if problems:
        typer.echo("\n".join(problems))
        raise typer.Exit(code=1)
    result = run_eda(cfg, eda_cfg)
    run_dir = write_run_record(
        cfg.paths.experiments_dir, "eda",
        {
            "profile": prof.model_dump(),
            "config": {"data": cfg.model_dump(), "eda": eda_cfg.model_dump()},
            "dtb3_sha256": file_sha256(cfg.paths.dtb3_csv),
            "available_memory": _gb(psutil.virtual_memory().available),
            "sections_done": result.sections_done,
            "files": [str(f) for f in result.files],
        },
    )
    if not result.sections_done:
        typer.echo("계산하는 절이 아직 없다. 설정과 입력 파일만 확인했다.")
    typer.echo("만든 파일:")
    for f in [*result.files, run_dir / "run.json"]:
        typer.echo(f"  {f.resolve()}")


@app.command("prepare")
def prepare(profile: ProfileOpt = "laptop") -> None:
    """M1b: registry, label, state and outcomes tables for <=2013 issues (folds: next step)."""
    from lcrl.data.prepare import run_prepare

    prof = load_profile(profile)
    cfg = load_data_config()
    r = run_prepare(cfg)
    typer.echo(f"읽은 대출 {r.rows_read:,}건, 미종결이라 뺀 대출 {r.unfinished_excluded:,}건, "
               f"표에 담은 대출 {r.loans:,}건")
    typer.echo("0으로 적힌 '해당 없음'을 빈 값으로 고친 대출: "
               + ", ".join(f"{c} {n:,}건" for c, n in r.zeros_made_blank.items()))
    for t in r.labels:
        typer.echo(f"{t['term']}개월물 {t['loans']:,}건, 부도율 {t['default_rate']:.2%} "
                   f"(D9 {t['d9_loans']:,}건을 빼면 {t['default_rate_without_d9']:.2%})")
    typer.echo("36개월물 누적: " + ", ".join(f"~{y} {n:,}" for y, n in r.loans_36m_up_to.items()))
    run_dir = write_run_record(
        cfg.paths.experiments_dir, "prepare",
        {"profile": prof.model_dump(), "config": cfg.model_dump(), "result": asdict(r)},
    )
    typer.echo("만든 파일:")
    for f in [*r.files, run_dir / "run.json"]:
        typer.echo(f"  {f.resolve()}")
    typer.echo("분할과 전처리는 아직 없다(M1b 세션 3).")


@app.command("check")
def check(profile: ProfileOpt = "laptop") -> None:
    """M1b: registry and split/embargo checks."""
    _not_yet("M1b")


@app.command("baselines")
def baselines(profile: ProfileOpt = "laptop") -> None:
    """M3: baselines B0-B5, credit model (C2), first replication."""
    _not_yet("M3")


@app.command("train")
def train(
    fold: Annotated[int, typer.Option(help="fold number 1-4")],
    seed: Annotated[int, typer.Option(help="training seed")],
    profile: ProfileOpt = "laptop",
) -> None:
    """M4: RL training for one fold and one seed."""
    _not_yet("M4")


@app.command("final_eval")
def final_eval(profile: ProfileOpt = "desktop") -> None:
    """M6: the only command that opens test. Refuses if run before or sample_frac != 1.0."""
    _not_yet("M6")
