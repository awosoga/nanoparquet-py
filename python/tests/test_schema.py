import datetime as dt
import math
import uuid
from decimal import Decimal

import pytest
from conftest import assert_same

import nanoparquet as nano

UTC = dt.timezone.utc


def decimal(precision, scale, primitive, **kwargs):
    return {
        "type": "DECIMAL",
        "precision": precision,
        "scale": scale,
        "primitive_type": primitive,
        **kwargs,
    }


def timestamp(unit, utc=False, type="TIMESTAMP"):
    return {"type": type, "is_adjusted_to_utc": utc, "unit": unit}


NAIVE = dt.datetime(2024, 5, 6, 7, 8, 9, 123000)
AWARE = NAIVE.replace(tzinfo=UTC)
DECIMALS = [Decimal("1.25"), Decimal("-99.99")]
FLBA = "FIXED_LEN_BYTE_ARRAY"

# type, values, physical type, type when reading it back
CASES = [
    ("BOOLEAN", [True, False], "BOOLEAN", "bool"),
    ("INT32", [-(2**31), 2**31 - 1], "INT32", "int32"),
    ("INT32", [1.0, -2.0], "INT32", "int32"),
    ("INT64", [-(2**63), 2**63 - 1], "INT64", "int64"),
    ("INT_8", [-128, 127], "INT32", "int8"),
    ("INT_16", [-(2**15), 2**15 - 1], "INT32", "int16"),
    ("INT_32", [1, 2], "INT32", "int32"),
    ("INT_64", [1, 2], "INT64", "int64"),
    ("UINT_8", [0, 255], "INT32", "uint8"),
    ("UINT_16", [0, 2**16 - 1], "INT32", "uint16"),
    ("UINT_32", [0, 2**32 - 1], "INT32", "uint32"),
    ("UINT_64", [0, 2**64 - 1], "INT64", "uint64"),
    ("FLOAT", [1.5, math.inf], "FLOAT", "float32"),
    ("FLOAT", [1, 2], "FLOAT", "float32"),
    ("DOUBLE", [1, 2], "DOUBLE", "float64"),
    ("FLOAT16", [1.5, -65504.0], FLBA, "float32"),
    ("FLOAT16", [2.0**-24, -(2.0**-14)], FLBA, "float32"),
    ("FLOAT16", [-math.inf, math.nan], FLBA, "float32"),
    ("STRING", ["a", "b"], "BYTE_ARRAY", "string"),
    ("ENUM", ["a", "b"], "BYTE_ARRAY", "string"),
    ("JSON", ["{}", "[]"], "BYTE_ARRAY", "string"),
    ("BSON", [b"a", b""], "BYTE_ARRAY", "binary"),
    ("BYTE_ARRAY", [b"a", b""], "BYTE_ARRAY", "binary"),
    ({"type": FLBA, "type_length": 2}, [b"ab", b"cd"], FLBA, "fixed_size_binary[2]"),
    ("UUID", [uuid.UUID(int=1), uuid.UUID(int=2)], FLBA, "uuid"),
    ("DATE", [dt.date(1, 1, 1), dt.date(9999, 12, 31)], "INT32", "date"),
    ("INT96", [NAIVE, dt.datetime(1, 1, 1)], "INT96", "timestamp[us]"),
    (timestamp("MILLIS"), [NAIVE, NAIVE], "INT64", "timestamp[ms]"),
    (timestamp("MICROS"), [NAIVE, NAIVE], "INT64", "timestamp[us]"),
    (timestamp("NANOS"), [NAIVE, NAIVE], "INT64", "timestamp[ns]"),
    ("TIMESTAMP_MILLIS", [AWARE, AWARE], "INT64", "timestamp[ms, UTC]"),
    ("TIMESTAMP_MICROS", [AWARE, AWARE], "INT64", "timestamp[us, UTC]"),
    ("TIME_MILLIS", [dt.time(1, 2, 3, 4000)] * 2, "INT32", "time[ms]"),
    ("TIME_MICROS", [dt.time(1, 2, 3, 4)] * 2, "INT64", "time[us]"),
    (timestamp("NANOS", type="TIME"), [dt.time(1, 2, 3, 4)] * 2, "INT64", "time[ns]"),
    (decimal(5, 2, "INT32"), DECIMALS, "INT32", "decimal(5, 2)"),
    (decimal(15, 3, "INT64"), DECIMALS, "INT64", "decimal(15, 3)"),
    (decimal(38, 4, "BYTE_ARRAY"), DECIMALS, "BYTE_ARRAY", "decimal(38, 4)"),
    (decimal(5, 2, FLBA, type_length=3), DECIMALS, FLBA, "decimal(5, 2)"),
    (decimal(5, 2, FLBA, type_length=16), DECIMALS, FLBA, "decimal(5, 2)"),
    (decimal(5, 2, "INT32"), [1.25, -99.99], "INT32", "decimal(5, 2)"),
    (decimal(5, 2, "INT32"), [1, -99], "INT32", "decimal(5, 2)"),
    ({"type": "LIST", "element": "INT32"}, [[1], []], None, "list[int32]"),
    ({"type": "LIST", "element": "FLOAT"}, [[1.5], []], None, "list[float32]"),
]


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("spec, values, physical, type", CASES)
def test_types(tmp, spec, values, physical, type, missing):
    if missing:
        values = [None, *values, None]
    nano.write_parquet({"x": values}, tmp, schema={"x": spec})
    df = nano.read_parquet(tmp)
    assert df["x"].type == type
    schema = nano.read_parquet_schema(tmp)
    assert schema["type"][1] == physical
    assert schema["column_type"][1] == type
    expected = values
    if "decimal" in type:
        scale = Decimal(1).scaleb(-spec["scale"])
        expected = [x if x is None else Decimal(str(x)).quantize(scale) for x in values]
    elif type.startswith("float"):
        expected = [x if x is None else float(x) for x in values]
    elif type.startswith("int"):
        expected = [x if x is None else int(x) for x in values]
    assert_same(df.to_dict(), {"x": expected})

    pq = pytest.importorskip("pyarrow.parquet")
    if physical != "INT96" and "UTC" not in type:
        actual = pq.ParquetFile(tmp).read()["x"].to_pylist()
        if spec == "ENUM":
            actual = [x and x.decode() for x in actual]
        assert_same({"x": actual}, {"x": expected})


@pytest.mark.parametrize(
    "spec, values",
    [
        ("INT_8", [128]),
        ("UINT_8", [-1]),
        ("INT32", [2**31]),
        ("INT32", [1.5]),
        ("INT32", [math.nan]),
        ("INT32", ["a"]),
        ("INT32", [True]),
        ("INT32", [dt.date(2020, 1, 1)]),
        ("BOOLEAN", [1]),
        ("DATE", [NAIVE]),
        ("STRING", [b"a"]),
        ("STRING", [1]),
        ("UUID", [b"a"]),
        ({"type": FLBA, "type_length": 2}, [b"abc"]),
        ("TIMESTAMP_MICROS", [NAIVE]),
        (timestamp("MICROS"), [AWARE]),
        (timestamp("NANOS"), [dt.datetime(1, 1, 1)]),
        (decimal(3, 2, "INT32"), [Decimal("10.00")]),
        (decimal(5, 2, "INT32"), [Decimal("1.001")]),
        (decimal(5, 2, "INT32"), [math.inf]),
        (decimal(5, 2, "INT32"), ["1.00"]),
        ({"type": "LIST", "element": "INT32"}, [1]),
        ("INT32", [[1]]),
        ({"type": "INT32", "repetition_type": "REQUIRED"}, [1, None]),
    ],
)
def test_impossible_conversions(tmp, spec, values):
    with pytest.raises(nano.ParquetError, match="Cannot write column 'x'"):
        nano.write_parquet({"x": values}, tmp, schema={"x": spec})
    assert not tmp.exists()


@pytest.mark.parametrize(
    "spec",
    [
        "NOPE",
        "MAP",
        FLBA,
        "DECIMAL",
        "INT",
        "LIST",
        decimal(10, 2, "INT32"),
        decimal(5, 6, "INT32"),
        decimal(5, 2, FLBA, type_length=2),
        timestamp("SECONDS"),
        {"type": "INT32", "precision": 2},
        {"type": "INT32", "repetition_type": "REPEATED"},
        {"type": "INT", "bit_width": 7, "is_signed": True},
        {"type": "LIST", "element": {"type": "LIST", "element": "INT32"}},
    ],
)
def test_invalid_types(spec):
    with pytest.raises(ValueError, match="column 'x'"):
        nano.parquet_schema(x=spec)


def test_uuid_from_strings(tmp):
    id = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
    nano.write_parquet({"x": [id, None]}, tmp, schema={"x": "UUID"})
    assert nano.read_parquet(tmp)["x"].to_list() == [uuid.UUID(id), None]


@pytest.mark.parametrize("spec, values, physical, type", CASES)
def test_no_values(tmp, spec, values, physical, type):
    for data in ([], [None, None]):
        nano.write_parquet({"x": data}, tmp, schema={"x": spec})
        df = nano.read_parquet(tmp)
        assert df["x"].type == type
        assert df["x"].to_list() == data


def test_parquet_schema():
    schema = nano.parquet_schema(
        {"a b": "DATE"},
        c={"type": "STRING", "repetition_type": "REQUIRED"},
        d={"type": "LIST", "element": "DOUBLE"},
        e="AUTO",
    )
    assert schema["name"].to_list() == ["a b", "c", "d", "list", "element", "e"]
    assert schema["column"].to_list() == [0, 1, 2, 2, 2, 3]
    assert schema["converted_type"].to_list() == ["DATE", "UTF8", "LIST", None, None, None]
    assert schema["repetition_type"].to_list() == [
        None, "REQUIRED", "OPTIONAL", "REPEATED", "OPTIONAL", None,
    ]  # fmt: skip


def test_infer_schema():
    schema = nano.infer_parquet_schema({"a": [1, None], "b": ["x", "y"]})
    assert schema["type"].to_list() == ["INT64", "BYTE_ARRAY"]
    assert schema["repetition_type"].to_list() == ["OPTIONAL", "REQUIRED"]
    assert schema["logical_type"].to_list() == ["INT(64, signed)", "STRING"]


def test_copy_schema(tmp, tmp_path):
    data = {"a": [1, 2], "b": [[1.5], None]}
    nano.write_parquet(
        data, tmp, schema={"a": "INT_8", "b": {"type": "LIST", "element": "FLOAT"}}
    )
    schema = nano.read_parquet_schema(tmp)
    copy = tmp_path / "copy.parquet"
    nano.write_parquet(data, copy, schema=schema)
    assert nano.read_parquet_schema(copy).to_dict() == schema.to_dict()
