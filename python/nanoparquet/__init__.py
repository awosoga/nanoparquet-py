"""Read and write Parquet files, without dependencies."""

from importlib.metadata import version

from ._dataframe import Column, DataFrame
from ._io import append_parquet, read_parquet, write_parquet
from ._metadata import (
    edit_parquet_metadata,
    read_parquet_info,
    read_parquet_metadata,
    read_parquet_schema,
)
from ._native import ParquetError
from ._options import ParquetOptions, parquet_options
from ._schema import infer_parquet_schema, parquet_schema

__version__ = version("nanoparquet-py")

__all__ = [
    "Column",
    "DataFrame",
    "ParquetError",
    "ParquetOptions",
    "append_parquet",
    "edit_parquet_metadata",
    "infer_parquet_schema",
    "parquet_options",
    "parquet_schema",
    "read_parquet",
    "read_parquet_info",
    "read_parquet_metadata",
    "read_parquet_schema",
    "write_parquet",
]
