from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, TextIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tls_sentinel.engine.pipeline import Sink
from tls_sentinel.exceptions import TlsSentinelError
from tls_sentinel.stages.feature_extract import FeatureValue, FlowFeatureRow
from tls_sentinel.stages.schema import (
    ALL_COLUMNS,
    FLOAT_COLUMN_SET,
    INT_FEATURE_COLUMNS,
    STRING_COLUMN_SET,
)

DEFAULT_PARQUET_BATCH_SIZE = 4096


def resolve_tabular_format(path: str | Path, fmt: str | None = None) -> str:
    """Resolve `'csv'` or `'parquet'` from an explicit format string or output file extension."""
    if fmt is not None and fmt.lower() != "auto":
        cleaned = fmt.lower().strip()
        if cleaned in ("csv", "parquet"):
            return cleaned
        raise TlsSentinelError(f"Unsupported tabular format '{fmt}' (expected 'csv' or 'parquet').")

    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in (".parquet", ".pq"):
        return "parquet"
    raise TlsSentinelError(
        f"Cannot infer output format from extension '{suffix}'; use .csv, .parquet, or --format."
    )


def build_pyarrow_schema() -> pa.Schema:
    """Build the authoritative PyArrow columnar schema matching `ALL_COLUMNS`."""
    fields: list[pa.Field[Any]] = []
    for col in ALL_COLUMNS:
        if col in STRING_COLUMN_SET:
            fields.append(pa.field(col, pa.string(), nullable=False))
        elif col in INT_FEATURE_COLUMNS:
            fields.append(pa.field(col, pa.int64(), nullable=False))
        elif col in FLOAT_COLUMN_SET:
            fields.append(pa.field(col, pa.float64(), nullable=False))
        else:
            raise RuntimeError(f"Unclassified column '{col}' in tabular schema.")
    return pa.schema(fields)


class CsvSink(Sink[FlowFeatureRow]):
    """Streaming CSV sink writing `FlowFeatureRow` records row by row in constant memory."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._handle: TextIO | None = None
        self._writer: Any = None
        self.rows_written = 0

    @property
    def path(self) -> Path:
        """Return target CSV file path."""
        return self._path

    def open(self) -> None:
        """Create parent directories, open the CSV file, and emit the header row."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self._path, "w", encoding="utf-8", newline="")
        except OSError as exc:
            raise TlsSentinelError(f"Unable to open CSV output '{self._path}': {exc}") from exc
        self._writer = csv.writer(self._handle)
        self._writer.writerow(ALL_COLUMNS)
        self.rows_written = 0

    def consume(self, item: FlowFeatureRow) -> None:
        """Write a single schema-ordered feature row to the CSV stream."""
        if self._writer is None:
            raise TlsSentinelError("CsvSink.consume() called before open().")
        vals = item.values
        self._writer.writerow([vals[col] for col in ALL_COLUMNS])
        self.rows_written += 1

    def close(self) -> None:
        """Flush and close the underlying CSV file handle."""
        if self._handle is not None:
            try:
                self._handle.flush()
                self._handle.close()
            finally:
                self._handle = None
                self._writer = None


class ParquetSink(Sink[FlowFeatureRow]):
    """Chunked Parquet sink flushing bounded PyArrow RecordBatches in constant memory."""

    def __init__(self, path: str | Path, *, batch_size: int = DEFAULT_PARQUET_BATCH_SIZE) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self._path = Path(path)
        self._batch_size = batch_size
        self._schema = build_pyarrow_schema()
        self._writer: pq.ParquetWriter | None = None
        self._buffer: dict[str, list[FeatureValue]] = {col: [] for col in ALL_COLUMNS}
        self._buffered_count = 0
        self.rows_written = 0

    @property
    def path(self) -> Path:
        """Return target Parquet file path."""
        return self._path

    def open(self) -> None:
        """Create parent directories and initialize the PyArrow `ParquetWriter`."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self._path, self._schema, compression="snappy")
        except (OSError, pa.ArrowException) as exc:
            raise TlsSentinelError(f"Unable to open Parquet output '{self._path}': {exc}") from exc
        for col in ALL_COLUMNS:
            self._buffer[col].clear()
        self._buffered_count = 0
        self.rows_written = 0

    def _flush_batch(self) -> None:
        """Convert buffered column lists into a `pa.Table` and write one row group/batch."""
        if self._writer is None or self._buffered_count == 0:
            return
        table = pa.Table.from_pydict(self._buffer, schema=self._schema)
        self._writer.write_table(table)
        for col in ALL_COLUMNS:
            self._buffer[col].clear()
        self._buffered_count = 0

    def consume(self, item: FlowFeatureRow) -> None:
        """Append one `FlowFeatureRow` to the batch buffer and flush when full."""
        if self._writer is None:
            raise TlsSentinelError("ParquetSink.consume() called before open().")
        vals = item.values
        for col in ALL_COLUMNS:
            self._buffer[col].append(vals[col])
        self._buffered_count += 1
        self.rows_written += 1

        if self._buffered_count >= self._batch_size:
            self._flush_batch()

    def close(self) -> None:
        """Flush any trailing rows (or an empty typed table) and close the Parquet file."""
        if self._writer is not None:
            try:
                if self._buffered_count > 0:
                    self._flush_batch()
                elif self.rows_written == 0:
                    empty_table = pa.Table.from_pydict(self._buffer, schema=self._schema)
                    self._writer.write_table(empty_table)
            finally:
                self._writer.close()
                self._writer = None


def create_tabular_sink(
    path: str | Path,
    *,
    fmt: str | None = None,
    parquet_batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
) -> CsvSink | ParquetSink:
    """Instantiate a `CsvSink` or `ParquetSink` dynamically from `fmt` or `path` suffix."""
    resolved = resolve_tabular_format(path, fmt)
    if resolved == "csv":
        return CsvSink(path)
    return ParquetSink(path, batch_size=parquet_batch_size)


def load_feature_dataframe(path: str | Path, *, fmt: str | None = None) -> pd.DataFrame:
    """Load a CSV or Parquet feature table into a pandas DataFrame with identical strict column dtypes."""
    resolved = resolve_tabular_format(path, fmt)
    target = Path(path)
    if not target.exists():
        raise TlsSentinelError(f"Feature table '{target}' does not exist.")

    try:
        if resolved == "parquet":
            df = pd.read_parquet(target)
        else:
            df = pd.read_csv(target, keep_default_na=False)
    except (OSError, ValueError, pd.errors.ParserError, pa.ArrowException) as exc:
        raise TlsSentinelError(f"Failed to read feature table '{target}': {exc}") from exc

    missing = [col for col in ALL_COLUMNS if col not in df.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise TlsSentinelError(
            f"Feature table '{target}' is missing {len(missing)} required schema columns ({preview})."
        )

    df = df.loc[:, list(ALL_COLUMNS)].copy()
    try:
        for col in STRING_COLUMN_SET:
            df[col] = df[col].fillna("").astype("string")
        for col in INT_FEATURE_COLUMNS:
            df[col] = df[col].astype("int64")
        for col in FLOAT_COLUMN_SET:
            df[col] = df[col].astype("float64")
    except (ValueError, TypeError) as exc:
        raise TlsSentinelError(f"Invalid column data types in '{target}': {exc}") from exc
    return df
