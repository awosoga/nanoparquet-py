"""Conversion from and to NumPy and Pandas.

This module is only imported if the user works with NumPy or Pandas objects.
"""

import re

from . import _native
from ._dataframe import DataFrame, from_python, to_python

_FORMATS = {
    "bool": "b",
    "int8": "c",
    "uint8": "C",
    "int16": "s",
    "uint16": "S",
    "int32": "i",
    "uint32": "I",
    "int64": "l",
    "uint64": "L",
    "float32": "f",
    "float64": "g",
}


def _from_numpy(array, valid=None) -> _native.NativeColumn:
    import numpy as np

    if array.ndim != 1:
        raise ValueError("arrays must have one dimension")
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    kind = array.dtype.kind
    if kind in "Mm":
        unit, count = np.datetime_data(array.dtype)
        if unit == "D" and kind == "M" and count == 1:
            days = array.astype("int64")
            return _native.column_from_buffer(
                "tdD", days.astype("int32"), _combine(valid, ~np.isnat(array))
            )
        if unit not in ("s", "ms", "us", "ns") or count != 1:
            raise TypeError(f"cannot store values of type {array.dtype}")
        format = ("ts" if kind == "M" else "tD") + unit[0]
        return _native.column_from_buffer(
            format + (":" if kind == "M" else ""),
            np.ascontiguousarray(array.astype("int64")),
            _combine(valid, ~np.isnat(array)),
        )
    if array.dtype.name == "float16":
        array = array.astype("float32")
    if array.dtype.name in _FORMATS:
        return _native.column_from_buffer(
            _FORMATS[array.dtype.name],
            np.ascontiguousarray(array),
            None if valid is None or valid.all() else np.ascontiguousarray(valid),
        )
    values = array.tolist()
    if valid is not None:
        values = [x if ok else None for x, ok in zip(values, valid)]
    return from_python(values)


def _combine(valid, not_nat):
    import numpy as np

    if valid is not None:
        not_nat = not_nat & valid
    return None if not_nat.all() else np.ascontiguousarray(not_nat)


def from_array(values) -> _native.NativeColumn:
    """Convert a NumPy array or a Pandas series to a column."""
    import numpy as np

    if isinstance(values, np.ndarray):
        return _from_numpy(values)

    import pandas as pd

    series = pd.Series(values)
    dtype = series.dtype
    valid = series.notna().to_numpy(dtype=bool)

    if isinstance(dtype, pd.CategoricalDtype):
        categories = from_python(dtype.categories.tolist())
        if categories.format != "U":
            return from_array(series.astype(dtype.categories.dtype))
        codes = np.ascontiguousarray(series.cat.codes.to_numpy().astype("int32"))
        return _native.make_categorical(codes, categories, dtype.ordered)

    if isinstance(dtype, pd.DatetimeTZDtype):
        utc = series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
        col = _from_numpy(utc)
        return _native.column_from_buffer(
            # fixed offsets are "UTC+01:00" in Pandas, and "+01:00" in Arrow
            col.format + re.sub("^UTC(?=[+-])", "", str(dtype.tz)),
            np.ascontiguousarray(utc.astype("int64")),
            None if valid.all() else valid,
        )

    if isinstance(dtype, np.dtype) and dtype.kind != "O":
        # like everywhere in Pandas, NaN is a missing value
        return _from_numpy(series.to_numpy(), valid)

    name = str(dtype).lower()
    if name in ("boolean", *_FORMATS):  # nullable types
        target = "bool" if name == "boolean" else name
        zero = False if target == "bool" else 0
        return _from_numpy(series.to_numpy(dtype=target, na_value=zero), valid)

    # strings, objects and everything else
    return from_python([x if ok else None for x, ok in zip(series.tolist(), valid)])


def to_pandas(df: DataFrame):
    import pandas as pd

    # Create it with integer names first, column names might be duplicated
    res = pd.DataFrame(
        {i: _to_series(col) for i, (_, col) in enumerate(df._pairs())},
        index=pd.RangeIndex(len(df)),
    )
    res.columns = df.columns
    return res


def _to_series(col: _native.NativeColumn):
    import numpy as np
    import pandas as pd

    format = col.format
    missing = np.frombuffer(col.valid_bytes(), dtype="bool") == False  # noqa: E712
    any_missing = bool(missing.any())

    if col.dictionary is not None:
        codes = np.array(col).copy()
        codes[missing] = -1
        return pd.Series(
            pd.Categorical.from_codes(
                codes, categories=col.dictionary.to_list(), ordered=col.ordered
            )
        )
    if format == "b":
        values = np.frombuffer(col.bool_bytes(), dtype="bool").copy()
        if any_missing:
            return pd.Series(pd.arrays.BooleanArray(values, missing))
        return pd.Series(values)
    if format in _FORMATS.values():
        values = np.array(col)
        if not any_missing:
            return pd.Series(values)
        if values.dtype.kind == "f":
            values[missing] = np.nan
            return pd.Series(values)
        return pd.Series(pd.arrays.IntegerArray(values, missing))
    if format[:2] in ("ts", "tD"):
        unit = {"s": "s", "m": "ms", "u": "us", "n": "ns"}[format[2]]
        values = np.array(col)
        values[missing] = np.iinfo("int64").min  # NaT
        kind = "datetime64" if format[:2] == "ts" else "timedelta64"
        series = pd.Series(values.view(f"{kind}[{unit}]"))
        if len(format) > 4:
            series = series.dt.tz_localize("UTC").dt.tz_convert(format[4:])
        return series
    if format == "U":
        return pd.Series(col.to_list(), dtype="str")
    return pd.Series(to_python(col), dtype="object")
