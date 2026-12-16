"""Corrupt files must give an error, or wrong data, but never a crash."""

import random
import struct

import pytest
from conftest import DATA
from test_read import FILES, NESTED
from test_write import ALL

import nanoparquet as nano

ERRORS = (nano.ParquetError, UnicodeDecodeError, MemoryError, OverflowError)


def read(path):
    try:
        df = nano.read_parquet(path)
    except ERRORS:
        return
    # dates might be out of range for Python
    for name in df.columns:
        try:
            df[name].to_list()
        except (OverflowError, ValueError, KeyError):
            pass


@pytest.mark.filterwarnings("ignore:Cannot parse the Arrow schema")
@pytest.mark.parametrize("file", sorted(set(FILES) - NESTED))
def test_random_changes(tmp, file):
    content = (DATA / file).read_bytes()
    rng = random.Random(file)
    (footer,) = struct.unpack("<I", content[-8:-4])
    data_end = len(content) - 8 - footer
    for i in range(200):
        bad = bytearray(content)
        for _ in range(rng.choice([1, 1, 3, 10])):
            # both the data and the footer
            start, end = rng.choice([(4, data_end), (data_end, len(bad) - 4)])
            bad[rng.randrange(start, end)] = rng.choice([0, 1, 0x7F, 0x80, 0xFF, rng.randrange(256)])
        tmp.write_bytes(bad)
        read(tmp)


@pytest.mark.filterwarnings("ignore:Cannot parse the Arrow schema")
@pytest.mark.parametrize("compression", ["uncompressed", "snappy", "gzip", "zstd"])
@pytest.mark.parametrize("version", [1, 2])
def test_random_changes_all_types(tmp, compression, version):
    options = nano.parquet_options(write_data_page_version=version)
    nano.write_parquet(ALL, tmp, compression=compression, options=options)
    content = tmp.read_bytes()
    rng = random.Random(version)
    for i in range(500):
        bad = bytearray(content)
        bad[rng.randrange(4, len(bad) - 4)] = rng.randrange(256)
        tmp.write_bytes(bad)
        read(tmp)


def test_truncated(tmp):
    content = (DATA / "alltypes_plain.snappy.parquet").read_bytes()
    for size in range(0, len(content), 7):
        tmp.write_bytes(content[:size])
        with pytest.raises(nano.ParquetError):
            nano.read_parquet(tmp)
        # cut from the middle, with a valid footer
        tmp.write_bytes(content[:4] + content[4 + size :])
        read(tmp)


def test_invalid_utf8(tmp):
    nano.write_parquet({"x": ["abcdef"], "y": [1]}, tmp, compression="uncompressed")
    tmp.write_bytes(tmp.read_bytes().replace(b"abcdef", b"ab\xffdef"))
    with pytest.raises(nano.ParquetError, match="'x': string is not valid UTF-8"):
        nano.read_parquet(tmp)
    assert nano.read_parquet(tmp, columns=["y"]).to_dict() == {"y": [1]}
