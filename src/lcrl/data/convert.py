"""Raw CSV -> yearly parquet, once (DATA-01 rules a-c, SW-02, DEC-22 decision 6).

(a) Stream the file block by block; never hold the whole file in memory.
(b) Read every column as string. Types are decided later from a schema (early years
    have many empty columns, so type inference from the first rows would break).
(c) Write hive folders `issue_year=YYYY`, so EDA code can be handed only <=2013 paths.

The conversion is mechanical: it looks at no outcome numbers (not a DATA-13 issue).
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.dataset as ds

GZIP_MAGIC = b"\x1f\x8b"
UNKNOWN_YEAR = "unknown"


@dataclass
class RawFormat:
    is_gzip: bool
    first_bytes_hex: str
    columns: list[str]          # names as they will appear in parquet (index column renamed)
    raw_header: list[str]       # names exactly as in the file


@dataclass
class ConvertResult:
    rows_read: int
    rows_written: int
    n_columns: int
    rows_by_year: dict[str, int] = field(default_factory=dict)


def inspect_raw(path: Path, index_rename: str) -> RawFormat:
    """Read the first bytes and the header line only."""
    with path.open("rb") as f:
        head = f.read(4)
    is_gzip = head[:2] == GZIP_MAGIC
    if is_gzip:
        import gzip

        opener = lambda: gzip.open(path, "rt", encoding="utf-8", newline="")  # noqa: SIM115
    else:
        opener = lambda: path.open("r", encoding="utf-8", newline="")
    with opener() as f:
        raw_header = next(csv.reader(f))
    if raw_header and raw_header[0].startswith("﻿"):
        raw_header[0] = raw_header[0][1:]
    columns = [index_rename if (i == 0 and name == "") else name for i, name in enumerate(raw_header)]
    if "" in columns:
        raise ValueError("empty column name outside position 0; inspect the header")
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate column names in header")
    return RawFormat(is_gzip, head.hex(" "), columns, raw_header)


def _year_column(issue: pa.Array) -> pa.Array:
    """'Dec-2011' -> '2011'. Anything not ending in a 4-digit year -> 'unknown'."""
    year = pc.utf8_slice_codeunits(issue, start=-4)
    valid = pc.match_substring_regex(year, r"^(19|20)\d\d$")
    year = pc.if_else(pc.fill_null(valid, False), year, pa.scalar(UNKNOWN_YEAR))
    return pc.fill_null(year, UNKNOWN_YEAR)


def convert_to_yearly_parquet(
    raw_csv: Path,
    out_dir: Path,
    index_rename: str,
    issue_col: str,
    block_size_mb: int,
    overwrite: bool = False,
) -> ConvertResult:
    fmt = inspect_raw(raw_csv, index_rename)
    if issue_col not in fmt.columns:
        raise ValueError(f"{issue_col!r} not in header")
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to rebuild")
        shutil.rmtree(out_dir)
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    source = pa.OSFile(str(raw_csv), "rb")
    if fmt.is_gzip:
        source = pa.CompressedInputStream(source, "gzip")

    reader = pacsv.open_csv(
        source,
        read_options=pacsv.ReadOptions(
            column_names=fmt.columns, skip_rows=1, block_size=block_size_mb * 1024 * 1024
        ),
        # Quoted fields may contain newlines; this keeps parsing correct.
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in fmt.columns},
            # Only a truly empty field becomes null; literal "NA" etc. stay as text.
            null_values=[""],
            strings_can_be_null=True,
            quoted_strings_can_be_null=False,
        ),
    )

    result = ConvertResult(rows_read=0, rows_written=0, n_columns=len(fmt.columns))
    out_schema = reader.schema.append(pa.field("issue_year", pa.string()))

    def batches():
        for batch in reader:
            year = _year_column(batch.column(issue_col))
            counts = pc.value_counts(year)
            for v, n in zip(counts.field("values").to_pylist(), counts.field("counts").to_pylist()):
                result.rows_by_year[v] = result.rows_by_year.get(v, 0) + n
            result.rows_read += batch.num_rows
            yield pa.RecordBatch.from_arrays([*batch.columns, year], schema=out_schema)

    ds.write_dataset(
        pa.RecordBatchReader.from_batches(out_schema, batches()),
        base_dir=str(tmp_dir),
        format="parquet",
        partitioning=ds.partitioning(pa.schema([("issue_year", pa.string())]), flavor="hive"),
        basename_template="part-{i}.parquet",
        # Small per-partition buffer keeps memory low on the laptop (~15 partitions).
        min_rows_per_group=10_000,
        max_rows_per_group=200_000,
        file_options=ds.ParquetFileFormat().make_write_options(compression="zstd"),
        existing_data_behavior="error",
    )
    source.close()

    written = ds.dataset(str(tmp_dir), format="parquet", partitioning="hive")
    result.rows_written = written.count_rows()
    if result.rows_written != result.rows_read:
        raise RuntimeError(f"row mismatch: read {result.rows_read}, wrote {result.rows_written}")
    tmp_dir.rename(out_dir)
    result.rows_by_year = dict(sorted(result.rows_by_year.items()))
    return result
