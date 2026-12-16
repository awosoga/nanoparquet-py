import datetime as dt
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
# shared with the tests of the R package
DATA = ROOT / "tests" / "testthat" / "data"


def same(a, b):
    """Equality for nested lists, where NaN is equal to itself."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dt.datetime) and isinstance(b, dt.datetime):
        return a == b and a.utcoffset() == b.utcoffset()
    return type(a) is type(b) and a == b


def assert_same(actual: dict, expected: dict):
    assert list(actual) == list(expected)
    for name in expected:
        assert len(actual[name]) == len(expected[name]), name
        for i, (x, y) in enumerate(zip(actual[name], expected[name])):
            assert same(x, y), f"{name}[{i}]: {x!r} != {y!r}"


@pytest.fixture
def tmp(tmp_path):
    return tmp_path / "test.parquet"
