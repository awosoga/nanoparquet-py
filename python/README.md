# nanoparquet for Python

Read and write Parquet files in Python, without any dependencies. You do not
need PyArrow, Pandas, or even NumPy.

This is a Python version of the
[nanoparquet R package](https://github.com/r-lib/nanoparquet), and it uses the
same C++ code.

## Installation

You need Python 3.11 or later, and a C++17 compiler: GCC, Clang, or on Windows
the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/):

```sh
pip install git+https://github.com/awosoga/nanoparquet-py
```

It works on macOS, Linux and Windows, on 64 bit systems.

Windows does not have time zone data, so if `to_list()` or `to_dict()` cannot
find a time zone, then install the `tzdata` package. You do not need it for UTC,
or for times without a time zone.

## Usage

```python
import nanoparquet

nanoparquet.write_parquet(
    {"name": ["Ada", "Grace", None], "born": [1815, 1906, None]},
    "people.parquet",
)

df = nanoparquet.read_parquet("people.parquet")
df                          # prints the first rows
df.shape                    # (3, 2)
df["name"].to_list()        # ['Ada', 'Grace', None]
df[0:2].to_dict()           # {'name': ['Ada', 'Grace'], 'born': [1815, 1906]}

# read some of the columns
nanoparquet.read_parquet("people.parquet", columns=["born"])
```

### Other data frames

`read_parquet()` returns a small, read-only `DataFrame`. Convert it if you want
to do more with it:

```python
df.to_pandas()              # needs Pandas, but not PyArrow
df.to_polars()              # needs Polars
pyarrow.table(df)
duckdb.sql("SELECT * FROM df")
```

`write_parquet()` can write all of these as well. It ignores the index of
Pandas data frames.

### Append, inspect, edit

```python
nanoparquet.append_parquet({"name": ["Alan"], "born": [1912]}, "people.parquet")

nanoparquet.read_parquet_info("people.parquet")
nanoparquet.read_parquet_schema("people.parquet")
nanoparquet.read_parquet_metadata("people.parquet")

nanoparquet.edit_parquet_metadata("people.parquet", {"source": "Wikipedia"})
```

Appending never changes the existing data in the file, and if it fails, the
original file is restored. Each call adds at least one new row group, so do not
use it to add a few rows at a time.

### Choose the Parquet types

```python
nanoparquet.write_parquet(
    df,
    "people.parquet",
    schema={"born": "INT_16"},
    compression="zstd",
    options=nanoparquet.parquet_options(compression_level=10),
)
```

See `help(nanoparquet.parquet_schema)` for the possible types, and
`help(nanoparquet.ParquetOptions)` for the options.

## Types

| Python | Parquet, by default | Type name |
|---|---|---|
| `bool` | `BOOLEAN` | `bool` |
| `int` | `INT64`, unsigned if needed | `int64`, `uint64` |
| `float` | `DOUBLE` | `float64` |
| `str` | `STRING` | `string` |
| `bytes` | `BYTE_ARRAY` | `binary` |
| `datetime.date` | `DATE` | `date` |
| `datetime.time` | `TIME(MICROS)` | `time[us]` |
| `datetime.datetime` | `TIMESTAMP(MICROS)` | `timestamp[us]` |
| `datetime.timedelta` | `INT64` | `duration[us]` |
| `decimal.Decimal` | `DECIMAL` | `decimal(precision, scale)` |
| `uuid.UUID` | `UUID` | `uuid` |
| `list` of these | `LIST` | `list[...]` |

Other sizes of integers, floats and time units are also supported, e.g. from
NumPy, Pandas or Polars. Missing values are `None`.

Categorical columns, durations and time zones do not have a Parquet type. They
are restored with the help of the Arrow schema in the file, that PyArrow, Polars
and the R package use as well.

Python does not have nanoseconds, so `to_list()` and `to_dict()` cut
nanosecond times to microseconds. `to_pandas()` and `to_polars()` keep them.

## Limitations

* Nested columns are not supported, except for lists of simple types.
* Only Snappy, Gzip and Zstd compression is supported.
* Encrypted files are not supported.
* The whole file (or the selected columns) is read into memory.

## Differences from the R package

* 64 bit integers and decimals are exact, they are not converted to floating
  point numbers.
* Positions of columns and row groups start with zero.
* `append_parquet()` always creates new row groups.
* INT96 timestamps have microsecond precision, instead of milliseconds.

## License

MIT. See the [copyright holders](../inst/COPYRIGHTS) of the bundled libraries.
