"""Data from and to other packages. Skipped if they are not installed."""

import datetime as dt

import pytest
from conftest import DATA, assert_same
from test_write import ALL

import nanoparquet as nano


def test_polars(tmp):
    pl = pytest.importorskip("polars")
    data = {k: v for k, v in ALL.items() if "uuid" not in k}
    expected = pl.DataFrame(data)
    nano.write_parquet(expected, tmp)
    assert_same(nano.read_parquet(tmp).to_dict(), expected.to_dict(as_series=False))
    assert pl.read_parquet(tmp).equals(expected)
    assert nano.read_parquet(tmp).to_polars().equals(expected)


def test_polars_types(tmp):
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"x": ["b", "a", None, "b"] * 3})
    df = df.with_columns(
        cat=pl.col("x").cast(pl.Categorical),
        enum=pl.col("x").cast(pl.Enum(["c", "b", "a"])),
        small=pl.lit(-1).cast(pl.Int8),
        list=pl.concat_list(pl.lit(1, pl.Int16), pl.lit(None, pl.Int16)),
        null=pl.lit(None),
        long=pl.col("x") + "a string that is longer than 12 bytes",
    )
    nano.write_parquet(df, tmp)
    res = nano.read_parquet(tmp)
    assert [res[x].type for x in res.columns] == [
        "string", "categorical", "categorical", "int8", "list[int16]", "bool", "string",
    ]  # fmt: skip
    assert res["enum"].categories == ["c", "b", "a"]
    assert res.to_dict() == df.to_dict(as_series=False)
    # several chunks, and a slice
    chunks = pl.concat([df, df[3:7]], rechunk=False)
    nano.write_parquet(chunks, tmp)
    assert nano.read_parquet(tmp).to_dict() == chunks.to_dict(as_series=False)


def test_duckdb(tmp):
    duckdb = pytest.importorskip("duckdb")
    nano.write_parquet(ALL, tmp)
    rows = duckdb.sql(f"SELECT * EXCLUDE (timedelta, timedelta_na) FROM '{tmp}'")
    names = rows.columns
    expected = list(zip(*(ALL[name] for name in names)))
    tz = dt.timezone.utc

    def fix(x):
        return x.astimezone(tz) if isinstance(x, dt.datetime) and x.tzinfo else x

    assert [tuple(map(fix, row)) for row in rows.fetchall()] == expected

    df = nano.read_parquet(tmp)  # noqa: F841, used in the query
    assert duckdb.sql("SELECT sum(int_few) FROM df").fetchall() == [(400,)]
    nano.write_parquet(duckdb.sql("SELECT 1 AS a, 'b' AS b, [1, 2] AS c"), tmp)
    assert nano.read_parquet(tmp).to_dict() == {"a": [1], "b": ["b"], "c": [[1, 2]]}


def test_pyarrow(tmp):
    pa = pytest.importorskip("pyarrow")
    table = pa.table(nano.DataFrame(ALL))
    assert table.num_rows == 200
    nano.write_parquet(table, tmp)
    expected = {**ALL}
    for name in ("uuid", "uuid_na"):  # plain bytes in the Arrow data
        expected[name] = [x and x.bytes for x in ALL[name]]
    assert_same(nano.read_parquet(tmp).to_dict(), expected)


def test_pyarrow_types(tmp):
    pa = pytest.importorskip("pyarrow")
    days = [dt.date(1950, 1, 2), None, dt.date(2020, 3, 4)]
    times = [dt.datetime(2020, 1, 1, 2, 3, 4), None, dt.datetime(1950, 1, 1)]
    ints = [1, None, 3]
    table = pa.table(
        {
            "half": pa.array([1.5, None, float("-inf")], pa.float16()),
            "date64": pa.array(days, pa.date64()),
            "time_s": pa.array([dt.time(1, 2, 3), None, dt.time(0)], pa.time32("s")),
            "ts_s": pa.array(times, pa.timestamp("s")),
            "ts_ns": pa.array(times, pa.timestamp("ns", "Europe/Paris")),
            "dur_s": pa.array(ints, pa.duration("s")),
            "dict_int": pa.array([7, None, 7]).dictionary_encode(),
            "dict_str": pa.array(["b", None, "a"]).dictionary_encode(),
            "view": pa.array(["x" * 20, None, "y"], pa.string_view()),
            "binary_view": pa.array([b"x" * 20, None, b"y"], pa.binary_view()),
            "fixed": pa.array([b"ab", None, b"cd"], pa.binary(2)),
            "fixed_list": pa.array([[1, 2], None, [3, 4]], pa.list_(pa.int8(), 2)),
            "large_list": pa.array([[1], None, []], pa.large_list(pa.int64())),
            "list_view": pa.array([["a"], None, []], pa.list_view(pa.string())),
            "list_dict": pa.array(
                [["a"], None, ["b", None]],
                pa.list_(pa.dictionary(pa.int8(), pa.string())),
            ),
            "dec32": pa.array([1, None, -3], pa.decimal32(5, 2)),
            "dec64": pa.array([1, None, -3], pa.decimal64(15, 2)),
            "dec256": pa.array([1, None, -3], pa.decimal256(60, 2)),
            "null": pa.nulls(3),
        }
    )
    table = pa.concat_tables([table, table.slice(1)])
    nano.write_parquet(table, tmp)
    expected = table.to_pydict()
    actual = nano.read_parquet(tmp)
    paris = actual["ts_ns"].to_list()
    assert paris == expected.pop("ts_ns")
    res = actual.to_dict()
    del res["ts_ns"]
    assert res == expected

    with pytest.raises(nano.ParquetError, match="'s'.*not supported"):
        nano.write_parquet(pa.table({"s": [{"a": 1}]}), tmp)


@pytest.fixture
def no_pyarrow(monkeypatch):
    """Make sure that we do not need PyArrow."""
    import sys

    monkeypatch.setitem(sys.modules, "pyarrow", None)


def test_pandas(tmp):
    pd = pytest.importorskip("pandas")
    stamps = ["2020-01-01 10:00", None, "1950-06-07"]
    df = pd.DataFrame(
        {
            "int": [1, 2, 3],
            "float": [1.5, None, 3],
            "float32": pd.Series([1.5, None, 3], dtype="float32"),
            "bool": [True, False, True],
            "str": ["a", None, "é"],
            "object": [b"a", None, b"b"],
            "Int64": pd.Series([1, None, 2**62 + 1], dtype="Int64"),
            "UInt8": pd.Series([1, None, 255], dtype="UInt8"),
            "boolean": pd.Series([True, None, False], dtype="boolean"),
            "Float64": pd.Series([1.5, None, 2], dtype="Float64"),
            "datetime": pd.to_datetime(stamps, format="mixed"),
            "tz": pd.to_datetime(stamps, format="mixed").tz_localize("Asia/Tokyo"),
            "offset": pd.to_datetime(stamps, format="mixed").tz_localize("+05:30"),
            "timedelta": pd.to_timedelta([1, None, -3], unit="h"),
            "cat": pd.Categorical(["b", None, "a"], categories=["b", "z", "a"]),
            "ordered": pd.Categorical(["b", None, "a"], ["b", "a"], ordered=True),
            "list": [[1, 2], None, []],
        }
    )
    df.index = [5, 6, 7]
    nano.write_parquet(df, tmp)
    res = nano.read_parquet(tmp)
    types = {name: res[name].type for name in res.columns}
    assert types["int"] == "int64"
    assert types["float32"] == "float32"
    assert types["UInt8"] == "uint8"
    assert types["tz"].endswith(", Asia/Tokyo]")
    assert types["offset"].endswith(", +05:30]")
    assert types["cat"] == "categorical"
    assert res["cat"].categories == ["b", "z", "a"]
    assert res["float"].to_list() == [1.5, None, 3]
    assert res["Int64"].to_list() == [1, None, 2**62 + 1]
    assert res["str"].to_list() == ["a", None, "é"]
    assert res["list"].to_list() == [[1, 2], None, []]

    back = res.to_pandas()
    expected = df.reset_index(drop=True)
    expected["Float64"] = expected["Float64"].astype("float64")
    expected["offset"] = expected["offset"].dt.tz_convert(back["offset"].dtype.tz)
    pd.testing.assert_frame_equal(back, expected)


def test_pandas_without_pyarrow(tmp, no_pyarrow):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    nano.write_parquet(df, tmp)
    assert nano.read_parquet(tmp).to_pandas().to_dict("list") == df.to_dict("list")


def test_pandas_other_categories(tmp):
    pd = pytest.importorskip("pandas")
    nano.write_parquet(pd.DataFrame({"x": pd.Categorical([3, 1, 3])}), tmp)
    assert nano.read_parquet(tmp).to_dict() == {"x": [3, 1, 3]}


def test_to_pandas_all_files():
    pytest.importorskip("pandas")
    from test_read import FILES, NESTED

    for file in set(FILES) - NESTED:
        df = nano.read_parquet(DATA / file)
        pdf = df.to_pandas()
        assert pdf.shape == df.shape
        for name in df.columns:
            assert pdf[name].isna().sum() >= df[name].null_count


def test_numpy(tmp):
    np = pytest.importorskip("numpy")
    data = {
        "int16": np.arange(5, dtype="int16"),
        "strided": np.arange(10)[::2],
        "big_endian": np.arange(5, dtype=">i4"),
        "half": np.arange(5, dtype="float16"),
        "bool": np.arange(5) % 2 == 0,
        "day": np.array(["2020-01-01", "NaT"] + ["1950-01-01"] * 3, "datetime64[D]"),
        "ms": np.array(["2020-01-01", "NaT"] + ["1950-01-01"] * 3, "datetime64[ms]"),
        "str": np.array(["a", "b", "c", "d", "e"]),
        "scalars": [np.int64(1), np.int8(2), None, 4, 5],
        "arrays": [np.arange(i) for i in range(5)],
    }
    nano.write_parquet(data, tmp)
    df = nano.read_parquet(tmp)
    old = dt.date(1950, 1, 1)
    assert df["day"].to_list() == [dt.date(2020, 1, 1), None, old, old, old]
    assert df["ms"][0] == dt.datetime(2020, 1, 1) and df["ms"][1] is None
    assert df["int16"].type == "int16"
    for name in ("strided", "big_endian", "half", "bool", "str"):
        assert df[name].to_list() == data[name].tolist()
    assert df["scalars"].to_list() == [1, 2, None, 4, 5]
    assert df["arrays"][3] == [0, 1, 2]
    with pytest.raises(ValueError, match="'x'"):
        nano.write_parquet({"x": np.zeros((2, 2))}, tmp)
