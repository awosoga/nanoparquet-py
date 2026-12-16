import datetime as dt
import io
import itertools
import uuid
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from conftest import assert_same

import nanoparquet as nano

UTC = dt.timezone.utc
N = 200
COLUMNS = {
    "bool": [i % 3 == 0 for i in range(N)],
    "bool_runs": [i < 100 for i in range(N)],
    "int": [i * 10**15 - 7 for i in range(N)],
    "int_few": [i % 5 for i in range(N)],
    "uint64": [2**64 - 1 - i for i in range(N)],
    "float": [i / 7 for i in range(N)],
    "float_few": [float(i % 4) for i in range(N)],
    "string": [f"é{i}" * (i % 4) for i in range(N)],
    "string_few": ["abc"[i % 3] for i in range(N)],
    "binary": [bytes([i, 0, 255]) * (i % 3) for i in range(N)],
    "date": [dt.date(1960, 1, 1) + dt.timedelta(days=i) for i in range(N)],
    "time": [dt.time(i % 24, 59, 1, i) for i in range(N)],
    "datetime": [dt.datetime(1969, 12, 31, 23, 0, 0, i) for i in range(N)],
    "datetime_utc": [dt.datetime(2024, 2, 29, i % 24, tzinfo=UTC) for i in range(N)],
    "timedelta": [dt.timedelta(days=-1, microseconds=i) for i in range(N)],
    "decimal": [Decimal(i - 50) / 100 for i in range(N)],
    "decimal_big": [Decimal(10) ** 30 + i for i in range(N)],
    "uuid": [uuid.UUID(int=i * 2**100) for i in range(N)],
    "list_int": [list(range(i % 4)) for i in range(N)],
    "list_string": [["x", "yy"][: i % 3] for i in range(N)],
}


def with_missing(values):
    res = list(values)
    res[0] = res[7] = res[-1] = None
    if isinstance(values[3], list):
        res[3] = [None, values[2][0]]
    return res


ALL = {**COLUMNS, **{f"{k}_na": with_missing(v) for k, v in COLUMNS.items()}}
ALL["all_missing"] = [None] * N


def read_pyarrow(path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).read().to_pydict()


@pytest.mark.parametrize("page_version", [1, 2])
@pytest.mark.parametrize("compression", ["uncompressed", "snappy", "gzip", "zstd"])
@pytest.mark.parametrize("encoding", [None, "PLAIN", "dict"])
@pytest.mark.parametrize("pages", ["single", "many"])
def test_round_trip(tmp, monkeypatch, page_version, compression, encoding, pages):
    if pages == "many":
        monkeypatch.setenv("NANOPARQUET_PAGE_SIZE", "1024")
    if encoding == "dict":
        encoding = {
            k: "RLE" if "bool" in k or k == "all_missing" else "RLE_DICTIONARY"
            for k in ALL
        }
    nano.write_parquet(
        ALL, tmp, compression=compression, encoding=encoding, row_groups=[0, 3, 100],
        options=nano.parquet_options(write_data_page_version=page_version),
    )  # fmt: skip
    df = nano.read_parquet(tmp)
    assert_same(df.to_dict(), ALL)
    assert df["uint64"].type == "uint64"
    assert nano.read_parquet_info(tmp)["num_row_groups"] == 3
    assert_same(read_pyarrow(tmp), ALL)


def test_statistics(tmp):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    data = {
        "int": [3, -5, None, 2],
        "uint": [2**64 - 1, 0, 1, 2],
        "float": [1.5, float("nan"), -2.0, 0.0],
        "zero": [0.0, 0.0, 0.0, 0.0],
        "string": ["b", "é", "a", None],
        "bool": [True, True, None, True],
        "missing": [None] * 4,
        "binary": [b"a", b"b", b"c", b"d"],
        "long": ["x" * 5000] * 4,
        "date": [dt.date(2020, 1, 1), dt.date(1950, 1, 1), None, None],
    }
    nano.write_parquet(data, tmp)
    rg = pq.read_metadata(tmp).row_group(0)
    stats = {name: rg.column(i).statistics for i, name in enumerate(data)}
    ranges = {k: (s.min, s.max) if s.has_min_max else None for k, s in stats.items()}
    assert ranges == {
        "int": (-5, 3),
        "uint": (0, 2**64 - 1),
        "float": (-2.0, 1.5),
        "zero": (0.0, 0.0),
        "string": ("a", "é"),
        "bool": (True, True),
        "missing": None,
        "binary": None,
        "long": None,
        "date": (dt.date(1950, 1, 1), dt.date(2020, 1, 1)),
    }
    assert [s.null_count for s in stats.values()] == [1, 0, 0, 0, 1, 1, 4, 0, 0, 2]

    nano.write_parquet(
        data, tmp, options=nano.parquet_options(write_minmax_values=False)
    )
    rg = pq.read_metadata(tmp).row_group(0)
    assert not any(rg.column(i).statistics.has_min_max for i in range(len(data)))


def test_empty(tmp):
    nano.write_parquet({}, tmp)
    assert nano.read_parquet(tmp).shape == (0, 0)
    nano.write_parquet({"a": [], "b": []}, tmp)
    assert nano.read_parquet(tmp).to_dict() == {"a": [], "b": []}
    assert read_pyarrow(tmp) == {"a": [], "b": []}
    nano.write_parquet({"a": ["x"], "b": [[1]]}, tmp)
    empty = nano.read_parquet(tmp)[0:0]
    nano.write_parquet(empty, tmp)
    df = nano.read_parquet(tmp)
    assert [df[x].type for x in df.columns] == ["string", "list[int64]"]


def test_time_zones(tmp):
    try:
        toronto = ZoneInfo("America/Toronto")
    except ZoneInfoNotFoundError:
        pytest.skip("needs the tzdata package")
    data = {"t": [dt.datetime(2024, m, 1, 12, tzinfo=toronto) for m in (1, 7)]}
    nano.write_parquet(data, tmp)
    df = nano.read_parquet(tmp)
    assert df["t"].type == "timestamp[us, America/Toronto]"
    assert nano.read_parquet_schema(tmp)["column_type"][1] == df["t"].type
    assert_same(df.to_dict(), data)
    plain = nano.read_parquet(tmp, options=nano.parquet_options(use_arrow_metadata=False))
    assert plain["t"].type == "timestamp[us, UTC]"
    assert plain["t"].to_list() == data["t"]
    with pytest.raises(TypeError, match="'t': cannot mix"):
        nano.write_parquet({"t": [data["t"][0], dt.datetime(2024, 1, 1)]}, tmp)


def test_row_groups(tmp):
    data = {"x": list(range(10))}

    def sizes(**kwargs):
        nano.write_parquet(data, tmp, **kwargs)
        assert nano.read_parquet(tmp).to_dict() == data
        return nano.read_parquet_metadata(tmp)["row_groups"]["num_rows"].to_list()

    assert sizes() == [10]
    assert sizes(options=nano.parquet_options(num_rows_per_row_group=4)) == [4, 4, 2]
    assert sizes(row_groups=[0, 1, 9]) == [1, 8, 1]
    for bad in ([], [1], [0, 0], [0, 5, 3], [0, 10], [0, 2.5]):
        with pytest.raises(ValueError, match="row_groups"):
            nano.write_parquet(data, tmp, row_groups=bad)


def test_default_encodings(tmp):
    nano.write_parquet(COLUMNS, tmp)
    chunks = nano.read_parquet_metadata(tmp)["column_chunks"]
    encodings = dict(zip(COLUMNS, chunks["encodings"]))
    assert encodings["int"] == ["PLAIN"]
    assert encodings["int_few"] == ["PLAIN", "RLE_DICTIONARY"]
    assert encodings["bool"] == ["PLAIN"]
    assert encodings["bool_runs"] == ["RLE"]


def test_file_object():
    out = io.BytesIO()
    nano.write_parquet(ALL, out)
    out.seek(0)
    assert_same(nano.read_parquet(out).to_dict(), ALL)


def test_metadata(tmp):
    nano.write_parquet({"x": [1]}, tmp, metadata={"key": "välue"})
    kv = nano.read_parquet_metadata(tmp)["file_meta_data"]["key_value_metadata"]
    assert kv["key"] == "välue"
    assert list(kv) == ["key", "ARROW:schema"]
    options = nano.parquet_options(write_arrow_metadata=False)
    nano.write_parquet({"x": [1]}, tmp, options=options)
    kv = nano.read_parquet_metadata(tmp)["file_meta_data"]["key_value_metadata"]
    assert kv == {}


@pytest.mark.parametrize("compression", ["uncompressed", "snappy"])
def test_missing_directory(tmp_path, compression):
    with pytest.raises(OSError, match="Cannot open file"):
        nano.write_parquet(
            {"x": [1]}, tmp_path / "nope" / "x.parquet", compression=compression
        )


def test_errors_keep_the_old_file(tmp):
    nano.write_parquet({"x": [1, 2, 3]}, tmp)
    before = tmp.read_bytes()
    bad = [
        ({"x": [1, "a"]}, {}, TypeError),
        ({"x": [object()]}, {}, TypeError),
        ({"x": [[[1]]]}, {}, TypeError),
        ({"x": [2**64]}, {}, ValueError),
        ({"x": [1], "y": [1, 2]}, {}, ValueError),
        ({1: [1]}, {}, TypeError),
        ({"x": ["a"]}, {"schema": {"x": "INT32"}}, nano.ParquetError),
        ({"x": [2**31]}, {"schema": {"x": "INT32"}}, nano.ParquetError),
        ({"x": [1]}, {"schema": {"y": "INT32"}}, ValueError),
        ({"x": [1]}, {"compression": "lzo"}, ValueError),
        ({"x": [1]}, {"encoding": "nope"}, ValueError),
        ({"x": [1]}, {"encoding": "DELTA_BINARY_PACKED"}, nano.ParquetError),
        ({"x": [1]}, {"encoding": {"y": "PLAIN"}}, ValueError),
        ({"x": [1]}, {"metadata": {"a": 1}}, TypeError),
        ("x", {}, TypeError),
    ]
    for data, kwargs, error in bad:
        with pytest.raises(error):
            nano.write_parquet(data, tmp, **kwargs)
        assert tmp.read_bytes() == before


def test_compression_level(tmp):
    data = {"x": [str(i % 97) + "abc" for i in range(20000)]}
    for compression, levels in {"gzip": (0, 9, 100), "zstd": (-5, 1, 22, 99)}.items():
        sizes = []
        for level in levels:
            nano.write_parquet(
                data, tmp, compression=compression, encoding="PLAIN",
                options=nano.parquet_options(compression_level=level),
            )  # fmt: skip
            assert nano.read_parquet(tmp).to_dict() == data
            sizes.append(tmp.stat().st_size)
        assert sizes[0] > sizes[-1]


def test_missing_time_zone(tmp):
    # e.g. on Windows, without the tzdata package
    col = nano._native.column_from_list("tsu:Mars/Olympus", [0])
    df = nano.DataFrame._from_native([("t", col)], 1)
    nano.write_parquet(df, tmp)
    df = nano.read_parquet(tmp)
    assert df["t"].type == "timestamp[us, Mars/Olympus]"
    with pytest.raises(ZoneInfoNotFoundError, match="pip install tzdata"):
        df["t"].to_list()


def test_file_names(tmp_path):
    path = tmp_path / "дані-数据-é.parquet"
    nano.write_parquet({"x": [1]}, path)
    nano.append_parquet({"x": [2]}, path)
    nano.edit_parquet_metadata(path, {"a": "b"})
    assert nano.read_parquet(path).to_dict() == {"x": [1, 2]}
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_decimal_limits(tmp):
    big = Decimal(10**38 - 1)
    negative = big.copy_negate()  # `-big` is rounded to 28 digits
    nano.write_parquet({"x": [big, negative, Decimal(0)]}, tmp)
    assert nano.read_parquet(tmp)["x"].to_list() == [big, negative, 0]

    def write(values, precision, scale):
        spec = {
            "type": "DECIMAL",
            "precision": precision,
            "scale": scale,
            "primitive_type": "BYTE_ARRAY",
        }
        nano.write_parquet({"x": values}, tmp, schema={"x": spec})
        return nano.read_parquet(tmp)["x"].to_list()

    # add and remove digits
    x = Decimal(10**28 - 1)
    assert write([x, -x, Decimal(0)], 38, 10) == [x, -x, 0]
    assert write([Decimal("-1.50"), Decimal("12.30")], 3, 1) == [
        Decimal("-1.5"),
        Decimal("12.3"),
    ]
    assert write([2**63 - 1, -(2**63)], 38, 19) == [2**63 - 1, -(2**63)]
    # doubles that need more than 64 bits
    assert write([2.0**100, -(2.0**100), 2.0**64, -1.0], 38, 0) == [
        2**100, -(2**100), 2**64, -1,
    ]  # fmt: skip

    for values, precision, scale in [
        ([x + 1], 38, 10),
        ([-x - 1], 38, 10),
        ([10**18], 38, 20),
        ([-(10**18)], 38, 20),
        ([1e38], 38, 0),
        ([Decimal(1)], 38, 38),
        ([Decimal("-1.55")], 3, 1),
    ]:
        with pytest.raises(nano.ParquetError, match="out of range"):
            write(values, precision, scale)


def test_large_numbers_to_double(tmp):
    ints = [2**63 - 1, -(2**63), 2**53 + 1, 0]
    nano.write_parquet({"x": ints}, tmp, schema={"x": "DOUBLE"})
    assert nano.read_parquet(tmp)["x"].to_list() == [float(x) for x in ints]
    nano.write_parquet({"x": [2**64 - 1]}, tmp, schema={"x": "DOUBLE"})
    assert nano.read_parquet(tmp)["x"].to_list() == [float(2**64 - 1)]
