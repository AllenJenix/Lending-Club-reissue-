"""M0: raw -> yearly parquet conversion and the DATA-13-split loan_status table."""

from __future__ import annotations

from pathlib import Path

import pyarrow.dataset as ds
import pytest

from lcrl.data import m0_report
from lcrl.data.convert import convert_to_yearly_parquet, inspect_raw
from lcrl.data.status_table import build_status_tables, d9_summary

D9P = "Does not meet the credit policy. Status:Fully Paid"
D9C = "Does not meet the credit policy. Status:Charged Off"

# First column has an empty name like the real file; one quoted field holds a newline;
# 'emp_title' holds the literal text NA (must stay text, not null); one bad issue_d.
CSV = f""",id,term,issue_d,loan_status,emp_title,mths_since_last_record
0,1, 36 months,Dec-2010,Fully Paid,NA,
1,2, 36 months,Dec-2010,Charged Off,"multi
line",5
2,3, 36 months,Jan-2009,{D9P},x,
3,4, 36 months,Jan-2009,{D9C},y,
4,5, 60 months,Mar-2015,Charged Off,z,
5,6, 60 months,Mar-2015,Fully Paid,z,
6,7, 36 months,Apr-2015,Current,z,
7,8, 36 months,,Fully Paid,z,
"""


@pytest.fixture()
def raw_csv(tmp_path: Path) -> Path:
    p = tmp_path / "raw.gzip"  # same misleading extension as the real file
    p.write_text(CSV, encoding="utf-8", newline="\n")
    return p


def test_inspect_raw_detects_plain_csv_and_renames_index(raw_csv: Path) -> None:
    fmt = inspect_raw(raw_csv, "_row_index")
    assert not fmt.is_gzip
    assert fmt.raw_header[0] == ""
    assert fmt.columns[0] == "_row_index"
    assert len(fmt.columns) == 7


def test_convert_streams_all_rows_as_strings_into_year_folders(raw_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "yearly"
    res = convert_to_yearly_parquet(raw_csv, out, "_row_index", "issue_d", block_size_mb=1)
    assert res.rows_read == res.rows_written == 8
    assert res.rows_by_year == {"2009": 2, "2010": 2, "2015": 3, "unknown": 1}
    assert {p.name for p in out.iterdir()} == {
        "issue_year=2009", "issue_year=2010", "issue_year=2015", "issue_year=unknown"
    }
    t = ds.dataset(str(out), format="parquet", partitioning="hive").to_table()
    # every raw column is string (rule b)
    for f in t.schema:
        if f.name != "issue_year":
            assert str(f.type) == "string", f.name
    rows = {r["id"]: r for r in t.to_pylist()}
    assert rows["1"]["emp_title"] == "NA"              # literal NA kept as text
    assert rows["2"]["emp_title"] == "multi\nline"     # quoted newline parsed
    assert rows["1"]["mths_since_last_record"] is None  # empty field -> null


def test_convert_refuses_to_overwrite(raw_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "yearly"
    convert_to_yearly_parquet(raw_csv, out, "_row_index", "issue_d", block_size_mb=1)
    with pytest.raises(FileExistsError):
        convert_to_yearly_parquet(raw_csv, out, "_row_index", "issue_d", block_size_mb=1)


def test_status_table_hides_outcomes_after_content_years(raw_csv: Path, tmp_path: Path) -> None:
    """Absolute rule 7: no per-value outcome counts for 2014+ issues."""
    out = tmp_path / "yearly"
    conv = convert_to_yearly_parquet(raw_csv, out, "_row_index", "issue_d", block_size_mb=1)
    t = build_status_tables(out, max_content_year=2013)

    assert all(int(y) <= 2013 for (y, _, _) in t.content_counts)
    assert set(t.structure_only) == {"2015", "unknown"}
    s2015 = t.structure_only["2015"]
    assert set(s2015) == {"rows", "terminal", "nonterminal", "unclassified", "d9_combined"}
    assert s2015 == {"rows": 3, "terminal": 2, "nonterminal": 1, "unclassified": 0, "d9_combined": 0}

    d9 = d9_summary(t)
    assert d9["years_with_d9_content"] == ["2009"]
    assert d9["by_year"]["2009"]["default_rate_d9"] == 0.5
    assert d9["first_fold_36m_terminal"] == 4 and d9["first_fold_36m_d9"] == 2
    assert "2015" not in d9["by_year"]

    fmt = inspect_raw(raw_csv, "_row_index")
    text = m0_report.render("raw.gzip", 1, "hash", fmt, conv, t, d9, {})
    # The 2015 section must not split terminal loans into paid / charged off.
    sec6 = text.split("## 6.")[1].split("## 7.")[0]
    assert "Charged Off" not in sec6 and "Fully Paid" not in sec6
