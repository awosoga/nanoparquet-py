"""Reading and editing the metadata of Parquet files."""

import base64
import contextlib
import os
import warnings
from collections.abc import Mapping

from . import _native
from ._dataframe import DataFrame
from ._options import ParquetOptions
from ._schema import CODECS, ENCODINGS, TYPES, ParquetSchema, _column_type, lookup


def read_native_metadata(path: str) -> dict:
    # For a proper OSError if the file does not exist, etc.
    with open(path, "rb"):
        pass
    return _native.read_metadata(path)


def expand_path(file) -> str:
    path = os.path.expanduser(os.fspath(file))
    return os.fsdecode(path)


def top_level_columns(schema: list[dict]) -> list[tuple[str, list[dict]]]:
    """Group the schema elements by the columns they belong to."""
    groups = []
    i = 1
    while i < len(schema):
        start, left = i, 1
        while left > 0 and i < len(schema):
            left += (schema[i]["num_children"] or 0) - 1
            i += 1
        groups.append((schema[start]["name"], schema[start:i]))
    return groups


def arrow_hints(metadata: dict, options: ParquetOptions) -> list[tuple]:
    """Format, is it a dictionary, is it ordered, for each column."""
    value = dict(metadata["key_value_metadata"]).get("ARROW:schema")
    if value is None or not options.use_arrow_metadata:
        return []
    try:
        return _native.parse_arrow_schema(base64.b64decode(value))
    except ValueError:
        warnings.warn("Cannot parse the Arrow schema in the Parquet file", stacklevel=3)
        return []


def read_parquet_info(file) -> dict:
    """Basic information about a Parquet file.

    Returns
    -------
    dict
        With keys `file_name`, `num_cols`, `num_rows`, `num_row_groups`,
        `file_size`, `parquet_version` and `created_by`.
    """
    path = expand_path(file)
    metadata = read_native_metadata(path)
    return {
        "file_name": path,
        "num_cols": len(top_level_columns(metadata["schema"])),
        "num_rows": metadata["num_rows"],
        "num_row_groups": len(metadata["row_groups"]),
        "file_size": os.path.getsize(path),
        "parquet_version": metadata["version"],
        "created_by": metadata["created_by"],
    }


def read_parquet_schema(file, options: ParquetOptions | None = None) -> ParquetSchema:
    """Read the schema of a Parquet file.

    Returns
    -------
    ParquetSchema
        A `DataFrame` with a row for each schema element. `column_type` is the
        type of the column in the result of `read_parquet()`. You can use it as
        the `schema` argument of `write_parquet()`.
    """
    metadata = read_native_metadata(expand_path(file))
    return _format_schema(metadata, options or ParquetOptions())


def _format_schema(metadata, options):
    schema = metadata["schema"]
    groups = top_level_columns(schema)
    types = [_column_type(elements) for _, elements in groups]
    hints = arrow_hints(metadata, options)
    if len(hints) == len(groups):
        for i, (format, dictionary, _) in enumerate(hints):
            if types[i] == "string" and dictionary:
                types[i] = "categorical"
            elif types[i] == "int64" and format.startswith("tD"):
                types[i] = _column_type([{**groups[i][1][0], "format": format}])
            elif (types[i] or "").endswith(", UTC]") and len(format) > 4:
                types[i] = types[i].replace("UTC", format[4:])
    return ParquetSchema._from_groups(groups, root=schema[0], types=types)


def read_parquet_metadata(file, options: ParquetOptions | None = None) -> dict:
    """Read all metadata of a Parquet file.

    Returns
    -------
    dict
        * `file_meta_data`: a dictionary, with keys `file_name`, `version`,
          `num_rows`, `key_value_metadata` and `created_by`,
        * `schema`: see `read_parquet_schema()`,
        * `row_groups`: a `DataFrame` with a row for each row group,
        * `column_chunks`: a `DataFrame` with a row for each column chunk.
          `min_value` and `max_value` are the raw bytes from the file.
    """
    path = expand_path(file)
    metadata = read_native_metadata(path)
    chunks = metadata["column_chunks"]
    for chunk in chunks:
        chunk["type"] = lookup(TYPES, chunk["type"])
        chunk["codec"] = lookup(CODECS, chunk["codec"])
        chunk["encodings"] = [lookup(ENCODINGS, x) for x in chunk["encodings"]]
    return {
        "file_meta_data": {
            "file_name": path,
            "version": metadata["version"],
            "num_rows": metadata["num_rows"],
            "key_value_metadata": dict(metadata["key_value_metadata"]),
            "created_by": metadata["created_by"],
        },
        "schema": _format_schema(metadata, options or ParquetOptions()),
        "row_groups": _from_rows(metadata["row_groups"]),
        "column_chunks": _from_rows(chunks),
    }


def _from_rows(rows: list[dict]) -> DataFrame:
    return DataFrame({key: [row[key] for row in rows] for key in rows[0]} if rows else {})


@contextlib.contextmanager
def restore_on_error(path: str):
    """Both editing and appending only write after the end of the file, so if
    they fail, we can restore the original by removing the new data."""
    size = os.path.getsize(path)
    try:
        yield
    except BaseException:
        if os.path.getsize(path) != size:
            os.truncate(path, size)
        raise


def edit_parquet_metadata(file, metadata: Mapping[str, str | None] | None) -> None:
    """Change the key-value metadata of a Parquet file, without rewriting it.

    The new metadata is added to the end of the file, so the file will be
    slightly larger every time you edit it.

    Parameters
    ----------
    file
        Path to the Parquet file.
    metadata
        Mapping from keys to their new values. Other keys do not change. Use
        `None` as the value to remove a key. Use `None` instead of the mapping
        to remove all keys.
    """
    path = expand_path(file)
    current = read_native_metadata(path)["key_value_metadata"]
    if metadata is None:
        new = {}
    else:
        new = dict(current)
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str | None):
                raise TypeError("metadata keys and values must be strings")
            if value is None:
                new.pop(key, None)
            else:
                new[key] = value
    with restore_on_error(path):
        _native.write_key_value_metadata(path, list(new.items()))
