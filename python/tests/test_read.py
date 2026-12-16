import datetime as dt
import io
from decimal import Decimal

import pytest
from conftest import DATA, ROOT, assert_same

import nanoparquet as nano

FILES = sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*.parquet"))
# structs, maps and nested lists are not supported, same as in R
NESTED = {
    "enum.parquet",
    "map.parquet",
    "nested_lists.snappy.parquet",
    "old_list_structure.parquet",
    "repeated_primitive_no_list.parquet",
}


def test_there_are_files():
    assert len(FILES) == 60


@pytest.mark.parametrize("file", sorted(NESTED))
def test_nested(file):
    with pytest.raises(nano.ParquetError, match="nest|Nest|LIST"):
        nano.read_parquet(DATA / file)
    assert nano.read_parquet_info(DATA / file)["num_rows"] > 0
    assert len(nano.read_parquet_schema(DATA / file)) > 1


def pyarrow_values(path):
    """What PyArrow reads, except for the types we read differently."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    # nanoseconds would overflow for years before 1677
    table = pq.read_table(path, coerce_int96_timestamp_unit="us")
    schema = nano.read_parquet_schema(path)
    res = {}
    for i, name in enumerate(table.column_names):
        col, row = table.column(i), schema["column"].to_list().index(i)
        if pa.types.is_dictionary(col.type):
            col = col.cast(col.type.value_type)
        if pa.types.is_timestamp(col.type) and col.type.unit == "ns":
            tz = col.type.tz
            col = col.cast(pa.timestamp("us", tz), safe=False)
        values = col.to_pylist()
        converted = schema["converted_type"][row]
        logical = schema["logical_type"][row]
        if "ENUM" in (converted, logical):
            values = [x if x is None or isinstance(x, str) else x.decode() for x in values]
        if logical is None and (converted or "").startswith("TIMESTAMP"):
            # in UTC, according to the specification
            values = [x and x.replace(tzinfo=dt.timezone.utc) for x in values]
        res[name] = values
    return res


@pytest.mark.parametrize("file", [f for f in FILES if f not in NESTED])
def test_same_as_pyarrow(file):
    df = nano.read_parquet(DATA / file)
    assert_same(df.to_dict(), pyarrow_values(DATA / file))


def test_userdata():
    path = ROOT / "inst" / "extdata" / "userdata1.parquet"
    df = nano.read_parquet(path)
    assert df.shape == (1000, 13)
    assert df["gender"].type == "categorical"
    assert df["first_name"][0] == "Amanda"
    assert df["birthdate"][4] is None
    assert_same(df.to_dict(), pyarrow_values(path))


@pytest.mark.parametrize("version", ["", "v2-"])
@pytest.mark.parametrize(
    "layout, expected",
    [
        ("req-req", [[1, 2, 3], [], [4]]),
        ("req-opt", [[1, None, 3], [], [4]]),
        ("opt-req", [[1, 2, 3], [], None, [4]]),
        ("opt-opt", [[1, None, 3], [], None, [4]]),
    ],
)
def test_lists(version, layout, expected):
    df = nano.read_parquet(DATA / f"list-{version}{layout}.parquet")
    (name,) = df.columns
    assert df[name].type == "list[int32]"
    assert df[name].to_list() == expected


def test_select_columns():
    path = DATA / "alltypes_plain.parquet"
    df = nano.read_parquet(path)
    sub = nano.read_parquet(path, columns=["string_col", "id"])
    assert sub.columns == ["string_col", "id"]
    assert sub["id"].to_list() == df["id"].to_list()
    assert sub.to_dict() == nano.read_parquet(path, columns=[9, 0]).to_dict()
    assert nano.read_parquet(path, columns=[]).shape == (8, 0)

    with pytest.raises(KeyError, match="nope"):
        nano.read_parquet(path, columns=["nope"])
    with pytest.raises(IndexError):
        nano.read_parquet(path, columns=[11])
    with pytest.raises(IndexError):
        nano.read_parquet(path, columns=[-1])
    with pytest.raises(ValueError, match="multiple times: id"):
        nano.read_parquet(path, columns=["id", "id"])
    with pytest.raises(TypeError):
        nano.read_parquet(path, columns="id")


def test_select_list_columns():
    path = DATA / "list_columns.parquet"
    df = nano.read_parquet(path)
    for name in df.columns:
        sub = nano.read_parquet(path, columns=[name])
        assert sub[name].to_list() == df[name].to_list()


def test_file_object():
    path = DATA / "factor.parquet"
    expected = nano.read_parquet(path).to_dict()
    with open(path, "rb") as f:
        assert nano.read_parquet(f).to_dict() == expected
    assert nano.read_parquet(io.BytesIO(path.read_bytes())).to_dict() == expected


def test_without_arrow_metadata():
    path = DATA / "factor.parquet"
    df = nano.read_parquet(path)
    plain = nano.read_parquet(path, options=nano.parquet_options(use_arrow_metadata=False))
    assert "categorical" in [df[x].type for x in df.columns]
    assert "categorical" not in [plain[x].type for x in plain.columns]
    assert plain.to_dict() == df.to_dict()


def test_decimals_are_exact():
    df = nano.read_parquet(DATA / "int32_decimal.parquet")
    assert df[df.columns[0]].to_list()[:2] == [Decimal("1.00"), Decimal("2.00")]


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        nano.read_parquet(tmp_path / "nope.parquet")
    # the latter is on Windows
    with pytest.raises((IsADirectoryError, PermissionError)):
        nano.read_parquet(tmp_path)
    for content in (b"", b"PAR1", b"PAR1PAR1", b"not a parquet file"):
        path = tmp_path / "bad.parquet"
        path.write_bytes(content)
        with pytest.raises(nano.ParquetError):
            nano.read_parquet(path)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_empty_pages(tmp, version):
    # PyArrow writes a data page with zero values
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    types = [pa.int64(), pa.string(), pa.bool_(), pa.list_(pa.int32()), pa.float16()]
    table = pa.table({f"x{i}": pa.array([], type) for i, type in enumerate(types)})
    with pq.ParquetWriter(tmp, table.schema, data_page_version=version) as writer:
        writer.write_table(table)
        writer.write_table(table, row_group_size=10)
    df = nano.read_parquet(tmp)
    assert df.shape == (0, 5)
    assert df["x3"].type == "list[int32]"
