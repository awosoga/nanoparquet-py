import datetime as dt
import subprocess
import sys

import pytest
from conftest import DATA, assert_same
from test_write import ALL, read_pyarrow

import nanoparquet as nano


def twice(data):
    return {k: v + v for k, v in data.items()}


@pytest.mark.parametrize("compression", ["uncompressed", "snappy", "zstd"])
def test_append(tmp, compression):
    nano.append_parquet(ALL, tmp)  # creates the file
    nano.append_parquet(
        dict(reversed(ALL.items())), tmp, compression=compression, row_groups=[0, 50]
    )
    assert_same(nano.read_parquet(tmp).to_dict(), twice(ALL))
    assert_same(read_pyarrow(tmp), twice(ALL))
    rows = nano.read_parquet_metadata(tmp)["row_groups"]["num_rows"]
    assert rows.to_list() == [200, 50, 150]


def test_append_to_pyarrow_file(tmp):
    # `total_byte_size` is the uncompressed size in these files
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = {"x": ["abc"] * 10000, "y": list(range(10000)), "z": [[1, 2], None] * 5000}
    pq.write_table(pa.table(data), tmp, row_group_size=3000, use_dictionary=False)
    nano.append_parquet({"x": ["new", None], "y": [None, -1], "z": [[], [3]]}, tmp)
    expected = {
        "x": data["x"] + ["new", None],
        "y": data["y"] + [None, -1],
        "z": data["z"] + [[], [3]],
    }
    assert nano.read_parquet(tmp).to_dict() == expected
    assert read_pyarrow(tmp) == expected


def test_append_to_r_files(tmp):
    for file in ("factor.parquet", "v2-missing.parquet", "gzip.parquet"):
        tmp.write_bytes((DATA / file).read_bytes())
        df = nano.read_parquet(tmp)
        nano.append_parquet(df, tmp)
        assert_same(nano.read_parquet(tmp).to_dict(), twice(df.to_dict()))
        assert_same(read_pyarrow(tmp), twice(df.to_dict()))


def test_append_nothing(tmp):
    nano.write_parquet({"x": [1]}, tmp)
    nano.append_parquet({"x": []}, tmp, options=nano.parquet_options())
    assert nano.read_parquet(tmp).to_dict() == {"x": [1]}


def test_errors_restore_the_file(tmp, monkeypatch):
    nano.write_parquet({"x": [1, 2], "s": ["a", "b"]}, tmp)
    before = tmp.read_bytes()
    for data, error in [
        ({"x": [1]}, ValueError),
        ({"x": [1], "s": ["a"], "y": [1]}, ValueError),
        ({"x": ["a"], "s": ["a"]}, nano.ParquetError),
        ({"x": [None], "s": ["a"]}, nano.ParquetError),
    ]:
        with pytest.raises(error):
            nano.append_parquet(data, tmp)
        assert tmp.read_bytes() == before

    # Fail after some of the data is written
    write = nano._native.write_table

    def interrupted(*args):
        write(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(nano._native, "write_table", interrupted)
    with pytest.raises(KeyboardInterrupt):
        nano.append_parquet({"x": [3], "s": ["c"]}, tmp)
    assert tmp.read_bytes() == before


def test_unsupported_list_layout(tmp):
    tmp.write_bytes((DATA / "list-req-req.parquet").read_bytes())
    before = tmp.read_bytes()
    df = nano.read_parquet(tmp)
    with pytest.raises(nano.ParquetError, match="OPTIONAL"):
        nano.append_parquet(df, tmp)
    assert tmp.read_bytes() == before


def test_naive_to_utc(tmp):
    nano.write_parquet({"t": [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)]}, tmp)
    with pytest.raises(nano.ParquetError, match="no time zone"):
        nano.append_parquet({"t": [dt.datetime(2024, 1, 1)]}, tmp)


@pytest.mark.parametrize("compression", ["uncompressed", "snappy"])
def test_disk_full(tmp, compression):
    # A limit on the file size gives the same kind of error as a full disk
    pytest.importorskip("resource")
    nano.write_parquet({"x": [0.5]}, tmp)
    before = tmp.read_bytes()
    code = f"""
import resource, signal, random
import nanoparquet as nano
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, 100_000))
data = {{"x": [random.random() for _ in range(100_000)]}}
for fun, path in (
    (nano.append_parquet, {str(tmp)!r}),
    (nano.write_parquet, {str(tmp) + ".new"!r}),
):
    try:
        fun(data, path, compression={compression!r})
    except (OSError, nano.ParquetError) as e:
        print(type(e).__name__, e)
    else:
        raise SystemExit("no error")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert tmp.read_bytes() == before
