"""Reading and writing Parquet files."""

import base64
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence

from . import _native
from ._dataframe import DataFrame, as_dataframe
from ._metadata import (
    arrow_hints,
    expand_path,
    read_native_metadata,
    restore_on_error,
    top_level_columns,
)
from ._options import ParquetOptions
from ._schema import CODECS, ENCODINGS, match_schema


def read_parquet(
    file,
    columns: Sequence[str] | Sequence[int] | None = None,
    options: ParquetOptions | None = None,
) -> DataFrame:
    """Read a Parquet file into a data frame.

    Parameters
    ----------
    file
        Path to a Parquet file, or a binary file object.
    columns
        Names or (zero-based) positions of the columns to read, by default all
        of them. The result has the columns in this order.
    options
        See `parquet_options()`.
    """
    options = options or ParquetOptions()
    if hasattr(file, "read"):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "file.parquet")
            with open(path, "wb") as out:
                shutil.copyfileobj(file, out)
            return read_parquet(path, columns, options)

    path = expand_path(file)
    metadata = read_native_metadata(path)
    names = [name for name, _ in top_level_columns(metadata["schema"])]
    selected = None if columns is None else _select_columns(columns, names)
    pairs, num_rows = _native.read_table(path, selected, arrow_hints(metadata, options))
    return DataFrame._from_native(pairs, num_rows)


def _select_columns(columns, names: list[str]) -> list[int]:
    if isinstance(columns, (str, bytes)):
        raise TypeError("`columns` must be a list of names or positions")
    columns = list(columns)
    duplicated = [str(x) for x, n in Counter(columns).items() if n > 1]
    if duplicated:
        raise ValueError(f"columns selected multiple times: {', '.join(duplicated)}")
    res = []
    for col in columns:
        if isinstance(col, str):
            if col not in names:
                raise KeyError(f"column {col!r} does not exist in the Parquet file")
            res.append(names.index(col))
        elif isinstance(col, int) and not isinstance(col, bool):
            if not 0 <= col < len(names):
                raise IndexError(f"column {col} does not exist in the Parquet file")
            res.append(col)
        else:
            raise TypeError("`columns` must be a list of names or positions")
    return res


def write_parquet(
    df,
    file,
    schema=None,
    compression: str = "snappy",
    encoding: str | Mapping[str, str] | None = None,
    metadata: Mapping[str, str] | None = None,
    row_groups: Sequence[int] | None = None,
    options: ParquetOptions | None = None,
) -> None:
    """Write a data frame to a Parquet file.

    Parameters
    ----------
    df
        A `DataFrame`, a mapping from column names to sequences of values, a
        Pandas data frame (its index is ignored), or any table that supports
        the Arrow PyCapsule interface, e.g. from Polars, DuckDB or PyArrow.
    file
        Path to the file, or a binary file object.
    schema
        The Parquet types of the columns, from `parquet_schema()`, or a mapping
        from column names to types. The types of the columns that are not in
        the schema are detected automatically.
    compression
        `"snappy"`, `"gzip"`, `"zstd"` or `"uncompressed"`.
    encoding
        `"PLAIN"`, `"RLE_DICTIONARY"`, or (only for booleans) `"RLE"`, for all
        columns, or a mapping from column names to encodings. By default it is
        chosen for each column, based on the data.
    metadata
        Key-value metadata to add to the file.
    row_groups
        The (zero-based) position of the first row of each row group.
    options
        See `parquet_options()`.
    """
    options = options or ParquetOptions()
    df = as_dataframe(df)
    columns = match_schema(df, schema)

    metadata = dict(metadata or {})
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("metadata keys and values must be strings")
    if options.write_arrow_metadata and "ARROW:schema" not in metadata:
        metadata["ARROW:schema"] = _arrow_schema(columns)

    is_path = not hasattr(file, "write")
    path = expand_path(file) if is_path else None
    data = _write(
        path, False, columns, len(df), compression, encoding, row_groups, options,
        list(metadata.items()),
    )  # fmt: skip
    if not is_path:
        file.write(data)


def append_parquet(
    df,
    file,
    compression: str = "snappy",
    encoding: str | Mapping[str, str] | None = None,
    row_groups: Sequence[int] | None = None,
    options: ParquetOptions | None = None,
) -> None:
    """Append a data frame to a Parquet file, without rewriting the file.

    The new data is always in new row groups, at the end of the file, so do not
    use this to add a few rows at a time. If it fails, the original file is
    restored. If the file does not exist, then it is created.

    Parameters
    ----------
    df
        The data to append, see `write_parquet()`. It must have the same
        columns as the file, in any order.
    file
        Path to the Parquet file.
    compression, encoding, options
        See `write_parquet()`.
    row_groups
        The (zero-based) position of the first row of each new row group,
        within the new data.
    """
    path = expand_path(file)
    if not os.path.exists(path):
        return write_parquet(
            df, path, compression=compression, encoding=encoding,
            row_groups=row_groups, options=options,
        )  # fmt: skip

    options = options or ParquetOptions()
    df = as_dataframe(df)
    groups = top_level_columns(read_native_metadata(path)["schema"])
    names = [name for name, _ in groups]
    if sorted(names) != sorted(df.columns):
        raise ValueError(
            f"the data must have the same columns as the file: {', '.join(names)}"
        )
    if len(set(names)) != len(names):
        raise ValueError("cannot append to a file with duplicated column names")
    columns = [(name, df[name]._native, elements) for name, elements in groups]
    with restore_on_error(path):
        _write(
            path, True, columns, len(df), compression, encoding, row_groups, options, []
        )


def _write(
    path, append, columns, num_rows, compression, encoding, row_groups, options, metadata
):
    if compression not in ("snappy", "gzip", "zstd", "uncompressed"):
        raise ValueError(f"unknown compression: {compression!r}")
    level = options.compression_level
    if level is None:
        level = 3 if compression == "zstd" else -1
    level = max(min(level, 1000), -(2**31))

    names = [name for name, _, _ in columns]
    if isinstance(encoding, Mapping):
        unknown = [name for name in encoding if name not in names]
        if unknown:
            raise ValueError(f"`encoding` has unknown columns: {', '.join(unknown)}")
        encodings = [encoding.get(name) for name in names]
    else:
        encodings = [encoding] * len(names)
    for x in encodings:
        if x is not None and x not in ENCODINGS:
            raise ValueError(f"unknown encoding: {x!r}")

    if row_groups is None:
        starts = list(range(0, num_rows, options.num_rows_per_row_group))
    else:
        starts = list(row_groups)
        if (
            not all(isinstance(x, int) for x in starts)
            or any(a >= b for a, b in zip(starts, [*starts[1:], num_rows]))
            or starts[:1] != ([0] if num_rows > 0 else [])
        ):
            raise ValueError(
                "`row_groups` must be increasing row positions, starting with 0"
            )

    try:
        return _native.write_table(
            path,
            append,
            [
                (name, col, elements, None if enc is None else ENCODINGS.index(enc))
                for (name, col, elements), enc in zip(columns, encodings)
            ],
            num_rows,
            CODECS.index(compression.upper()),
            level,
            options.write_data_page_version,
            options.write_minmax_values,
            starts,
            metadata,
        )
    except _native.ParquetError as e:
        if str(e).startswith(("Cannot open file", "Failed to write")):
            raise OSError(str(e)) from None
        raise


def _arrow_schema(columns) -> str:
    """Parquet cannot store some types, so we add an Arrow schema to the file"""
    types = []
    for _, col, elements in columns:
        format = elements[-1]["format"]
        if len(elements) == 3:
            format = "+L" + format
        elif col.format.startswith("tD") and format == "l":
            format = col.format
        elif col.format.startswith("ts") and format.endswith(":UTC"):
            format = format[:4] + col.format[4:]
        types.append((format, col.dictionary is not None, col.ordered))
    names = [name for name, _, _ in columns]
    nullable = [elements[0]["repetition_type"] != 0 for _, _, elements in columns]
    return base64.b64encode(
        _native.encode_arrow_schema(names, types, nullable)
    ).decode()
