import subprocess
import sys
from decimal import Decimal, localcontext

import pytest

import nanoparquet as nano

DATA = {"a": [1, 2, 3, None], "b": ["x", None, "zz", ""], "c": [[1], [], None, [2, 3]]}


def test_basics():
    df = nano.DataFrame(DATA)
    assert df.columns == ["a", "b", "c"]
    assert df.shape == (4, 3)
    assert len(df) == 4
    assert df.to_dict() == DATA
    assert nano.DataFrame(df).to_dict() == DATA
    assert nano.DataFrame().shape == (0, 0)


def test_column():
    col = nano.DataFrame(DATA)["a"]
    assert list(col) == DATA["a"]
    assert (col[0], col[-2], col[-1]) == (1, 3, None)
    assert (col.name, col.type, col.null_count, len(col)) == ("a", "int64", 1, 4)
    assert col[1:].to_list() == [2, 3, None]
    assert 2 in col
    assert col.categories is None
    with pytest.raises(IndexError):
        col[4]


def test_slice(tmp):
    df = nano.DataFrame(DATA)
    for index in (slice(1, 3), slice(None), slice(-1, None), slice(3, 1), slice(2, 99)):
        expected = {k: v[index] for k, v in DATA.items()}
        part = df[index]
        assert part.to_dict() == expected
        assert len(part) == len(expected["a"])
        nano.write_parquet(part, tmp)
        assert nano.read_parquet(tmp).to_dict() == expected
    assert df[1:][1:][1:].to_dict() == {"a": [None], "b": [""], "c": [[2, 3]]}


def test_errors():
    df = nano.DataFrame(DATA)
    with pytest.raises(KeyError):
        df["nope"]
    with pytest.raises(TypeError):
        df[1]
    with pytest.raises(ValueError):
        df[::2]
    with pytest.raises(ValueError, match="same length"):
        nano.DataFrame({"a": [1], "b": []})


def test_repr():
    text = repr(nano.DataFrame({"x": range(20), "long": ["a\n" * 50] * 20}))
    assert text.splitlines()[:5] == [
        "DataFrame: 20 rows x 2 columns",
        "x      long",
        "int64  string",
        "-----  ------------------------",
        "0      a\\na\\na\\na\\na\\na\\na\\n...",
    ]
    assert text.splitlines()[-1] == "... 10 more rows"
    assert "more columns: c8, c9" in repr(nano.DataFrame({f"c{i}": [1] for i in range(10)}))
    assert repr(nano.DataFrame()) == "DataFrame: 0 rows x 0 columns"
    assert "'a': int64, 4 values" in repr(nano.DataFrame(DATA)["a"])


def test_decimal_context():
    value = Decimal("12345678901234567890.123456789")
    with localcontext() as ctx:
        ctx.prec = 5
        assert nano.DataFrame({"x": [value]})["x"][0] == value


def test_arrow_stream_is_used_once():
    from nanoparquet import _native

    capsule = nano.DataFrame(DATA).__arrow_c_stream__()
    pairs, num_rows = _native.from_arrow(capsule)
    assert [name for name, _ in pairs] == ["a", "b", "c"]
    assert num_rows == 4


def test_no_dependencies():
    code = """
import sys, io
import nanoparquet
out = io.BytesIO()
nanoparquet.write_parquet({"x": [1, 2]}, out)
out.seek(0)
assert nanoparquet.read_parquet(out).to_dict() == {"x": [1, 2]}
assert not {"numpy", "pandas", "pyarrow", "polars"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
