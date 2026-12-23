"""Who may read issues of 2014 and later, and from where (DATA-06, DEC-31): tests A1 and A4.

A2 and A3 are in test_tables.py, A6 is the parquet reader list in test_load.py. Made-up data only.
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

import pytest

from lcrl.config import PROJECT_ROOT, load_data_config
from lcrl.data import eval_period as ep
from lcrl.data.load import DataAccessError
from lcrl.data.registry import build_registry

ROWS = build_registry()
PERIODS = load_data_config().periods

# Any mention counts: import, call, or a module name in a string. M6 adds the final_eval file here.
MENTION = re.compile(r"eval_period")
MAY_MENTION = {"data/eval_period.py"}
# The unchecked reader behind every loader. Reaching for it directly would skip all the rules.
RAW_READER = re.compile(r"\b_read_year\b")
MAY_USE_RAW_READER = {"data/load.py", "data/eval_period.py"}


def offenders(sources: dict[str, str], pattern: re.Pattern[str], allowed: set[str]) -> set[str]:
    return {name for name, text in sources.items() if pattern.search(text)} - allowed


# A1
def test_a1_nothing_outside_final_eval_uses_the_reader() -> None:
    src = PROJECT_ROOT / "src" / "lcrl"
    sources = {p.relative_to(src).as_posix(): p.read_text(encoding="utf-8") for p in src.rglob("*.py")}
    assert MENTION.search(sources["data/eval_period.py"])  # the pattern does find it
    assert offenders(sources, MENTION, MAY_MENTION) == set()
    assert offenders(sources, RAW_READER, MAY_USE_RAW_READER) == set()


@pytest.mark.parametrize("text", [
    "from lcrl.data.eval_period import load_eval_period",
    "from lcrl.data import eval_period as x",
    "importlib.import_module('lcrl.data.eval_period')",
])
def test_a1_catches(text: str) -> None:
    assert offenders({"agents/train.py": text}, MENTION, MAY_MENTION) == {"agents/train.py"}


# A4
def test_a4_refuses_the_real_folder_until_m6(tmp_path: Path, monkeypatch) -> None:
    def never(*_):
        raise AssertionError("a file was opened")

    monkeypatch.setattr(ep, "_read_year", never)
    real = load_data_config().paths.yearly_parquet_dir
    monkeypatch.chdir(PROJECT_ROOT)
    for folder in (real, real / "issue_year=2014", real.parent, Path(os.path.relpath(real)),
                   real / ".." / real.name, PROJECT_ROOT / "data", PROJECT_ROOT):
        with pytest.raises(DataAccessError, match="M6"):
            ep.load_eval_period(folder, ROWS, PERIODS)


def test_reads_the_evaluation_months_only(tmp_path: Path, yearly_writer) -> None:
    yearly_writer(tmp_path, 2014, [{"id": "1", "issue_d": "Jan-2014"},
                                   {"id": "2", "issue_d": "Feb-2014", "loan_status": "Current"}])
    yearly_writer(tmp_path, 2015, [
        {"id": "3", "issue_d": "Apr-2015", "term": " 60 months"},
        {"id": "4", "issue_d": "May-2015", "term": " 60 months"},  # after the 60-month limit
        {"id": "5", "issue_d": "May-2015"}])
    yearly_writer(tmp_path, 2016, [{"id": "6", "issue_d": "Dec-2016", "home_ownership": "ANY"}])
    yearly_writer(tmp_path, 2017, [{"id": "7", "issue_d": "Apr-2017", "loan_status": "Charged Off"},
                                   {"id": "8", "issue_d": "May-2017"}])
    for year in (2013, 2018):  # opening either would fail
        (tmp_path / f"issue_year={year}").mkdir()
        (tmp_path / f"issue_year={year}" / "part-0.parquet").write_bytes(b"broken")
    t = ep.load_eval_period(tmp_path, ROWS, PERIODS)
    assert t.state["id"].to_list() == t.outcomes["id"].to_list() == ["1", "3", "5", "6", "7"]
    assert (t.rows_read, t.unfinished_excluded) == (6, 1)
    assert t.state["issue_month"].max() == date(2017, 4, 1)
