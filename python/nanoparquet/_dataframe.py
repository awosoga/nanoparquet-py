"""A minimal data frame, and the conversion between columns and Python values."""

import datetime as dt
import decimal
import uuid
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import _native

_EPOCH = dt.datetime(1970, 1, 1)
_EPOCH_DATE = dt.date(1970, 1, 1)
_MICROSECOND = dt.timedelta(microseconds=1)
# number of units in a microsecond, or the other way
_TO_MICROS = {
    "s": lambda x: x * 1_000_000,
    "m": lambda x: x * 1000,
    "u": lambda x: x,
    "n": lambda x: x // 1000,
}
_TYPE_NAMES = {
    "b": "bool",
    "c": "int8",
    "C": "uint8",
    "s": "int16",
    "S": "uint16",
    "i": "int32",
    "I": "uint32",
    "l": "int64",
    "L": "uint64",
    "f": "float32",
    "g": "float64",
    "U": "string",
    "Z": "binary",
    "tdD": "date",
}
_UNIT_NAMES = {"s": "s", "m": "ms", "u": "us", "n": "ns"}


def type_name(format: str, ext: str = "") -> str:
    """Readable name of an Arrow format string."""
    if format in _TYPE_NAMES:
        return _TYPE_NAMES[format]
    if ext == "uuid":
        return "uuid"
    if format.startswith("w:"):
        return f"fixed_size_binary[{format[2:]}]"
    if format.startswith("d:"):
        precision, scale = format[2:].split(",")[:2]
        return f"decimal({precision}, {scale})"
    unit = _UNIT_NAMES[format[2]]
    if format.startswith("tt"):
        return f"time[{unit}]"
    if format.startswith("tD"):
        return f"duration[{unit}]"
    tz = format[4:]
    return f"timestamp[{unit}, {tz}]" if tz else f"timestamp[{unit}]"


def _timezone(name: str) -> dt.tzinfo:
    if name.upper() in ("UTC", "Z", "ETC/UTC"):
        return dt.timezone.utc
    if name[0] in "+-":  # +HH:MM
        hours, minutes = int(name[1:3]), int(name[-2:])
        offset = dt.timedelta(hours=hours, minutes=minutes)
        return dt.timezone(-offset if name[0] == "-" else offset)
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as e:
        raise ZoneInfoNotFoundError(
            f"time zone {name!r} not found, you might need to `pip install tzdata`"
        ) from e


def to_python(col: _native.NativeColumn) -> list:
    """Convert a column to a list of Python objects."""
    format = col.format
    if format == "+L":
        elements = to_python(col.list_elements())
        res, pos = [], 0
        for size in col.list_sizes():
            if size is None:
                res.append(None)
            else:
                res.append(elements[pos : pos + size])
                pos += size
        return res

    values = col.to_list()
    if format[0] == "t":
        if format == "tdD":
            convert = lambda x: _EPOCH_DATE + dt.timedelta(days=x)
        else:
            micros = _TO_MICROS[format[2]]
            if format.startswith("tt"):
                convert = lambda x: (_EPOCH + dt.timedelta(microseconds=micros(x))).time()
            elif format.startswith("tD"):
                convert = lambda x: dt.timedelta(microseconds=micros(x))
            elif len(format) == 4:
                convert = lambda x: _EPOCH + dt.timedelta(microseconds=micros(x))
            else:
                tz = _timezone(format[4:])
                epoch = _EPOCH.replace(tzinfo=dt.timezone.utc)
                convert = lambda x: (
                    epoch + dt.timedelta(microseconds=micros(x))
                ).astimezone(tz)
    elif format[0] == "d":
        scale = int(format[2:].split(",")[1])
        # this is exact, it does not depend on the decimal context
        convert = lambda x: _decimal(int.from_bytes(x, "little", signed=True), scale)
    elif col.ext == "uuid":
        convert = lambda x: uuid.UUID(bytes=x)
    else:
        return values
    return [None if x is None else convert(x) for x in values]


def _decimal(value: int, scale: int) -> decimal.Decimal:
    digits = tuple(int(x) for x in str(abs(value)))
    return decimal.Decimal((int(value < 0), digits, -scale))


# ---------------------------------------------------------------------------
# Python values to columns


def _infer(values: list) -> tuple[str, str, object]:
    """Find the type for some values that are not None.

    Returns the format string, the extension, and a function that converts a
    value to what the native code needs, or None if that's not needed.
    """
    types = {type(x) for x in values}

    def all_are(cls):
        return all(issubclass(t, cls) for t in types)

    if not types or types == {bool}:
        return "b", "", None
    if bool not in types:
        if all_are(int):
            low, high = min(values), max(values)
            if -(2**63) <= low and high < 2**63:
                return "l", "", None
            if low >= 0 and high < 2**64:
                return "L", "", None
            raise ValueError("integers do not fit into 64 bits")
        if all_are((int, float)):
            return "g", "", float
    if all_are(str):
        return "U", "", None
    if all_are((bytes, bytearray, memoryview)):
        return "Z", "", bytes
    if all_are(dt.datetime):
        zones = {x.tzinfo for x in values}
        if zones == {None}:
            return "tsu:", "", lambda x: (x - _EPOCH) // _MICROSECOND
        if None in zones:
            raise TypeError("cannot mix datetimes with and without a time zone")
        epoch = _EPOCH.replace(tzinfo=dt.timezone.utc)
        key = getattr(next(iter(zones)), "key", None) if len(zones) == 1 else None
        return f"tsu:{key or 'UTC'}", "", lambda x: (x - epoch) // _MICROSECOND
    if all_are(dt.date) and not any(issubclass(t, dt.datetime) for t in types):
        return "tdD", "", lambda x: (x - _EPOCH_DATE).days
    if all_are(dt.time):
        if any(x.tzinfo is not None for x in values):
            raise TypeError("times with a time zone are not supported")
        return "ttu", "", lambda x: (
            (x.hour * 3600 + x.minute * 60 + x.second) * 1_000_000 + x.microsecond
        )
    if all_are(dt.timedelta):
        return "tDu", "", lambda x: x // _MICROSECOND
    if all_are(uuid.UUID):
        return "w:16", "uuid", lambda x: x.bytes
    if all_are(decimal.Decimal):
        return _infer_decimal(values)
    names = ", ".join(sorted(t.__name__ for t in types))
    raise TypeError(f"cannot store values of type {names}")


def _infer_decimal(values):
    whole = scale = 0
    for x in values:
        _, digits, exponent = x.as_tuple()
        if not isinstance(exponent, int):
            raise ValueError(f"cannot store decimal {x}")
        scale = max(scale, -exponent)
        whole = max(whole, len(digits) + exponent)
    precision = max(whole + scale, 1)
    if precision > 38:
        raise ValueError("decimals with more than 38 digits are not supported")

    def convert(x):
        sign, digits, exponent = x.as_tuple()
        value = int("".join(map(str, digits)) or "0") * 10 ** (exponent + scale)
        return (-value if sign else value).to_bytes(16, "little", signed=True)

    return f"d:{precision},{scale}", "", convert


def _plain(x):
    # NumPy scalars
    return x.item() if hasattr(x, "dtype") and getattr(x, "ndim", 1) == 0 else x


def from_python(values) -> _native.NativeColumn:
    """Convert a sequence of Python objects to a column."""
    if hasattr(values, "dtype"):
        from ._pandas import from_array

        return from_array(values)

    values = [_plain(x) for x in values]
    present = [x for x in values if x is not None]
    if present and all(
        isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray, memoryview))
        or getattr(x, "ndim", None) == 1 and hasattr(x, "tolist")
        for x in present
    ):
        present = [x.tolist() if hasattr(x, "tolist") else x for x in present]
        elements = from_python(list(chain.from_iterable(present)))
        if elements.format == "+L":
            raise TypeError("nested lists are not supported")
        sizes = iter([len(x) for x in present])
        return _native.make_list(
            [None if x is None else next(sizes) for x in values], elements
        )

    format, ext, convert = _infer(present)
    if convert is not None:
        values = [None if x is None else convert(x) for x in values]
    return _native.column_from_list(format, values, ext)


# ---------------------------------------------------------------------------


class Column(Sequence):
    """A column of a `DataFrame`: a read-only sequence of Python values.

    Missing values are `None`.
    """

    def __init__(self, name: str, native: _native.NativeColumn):
        self.name = name
        self._native = native

    @property
    def type(self) -> str:
        """The type of the column, e.g. `"int64"` or `"list[string]"`."""
        native = self._native
        if native.dictionary is not None:
            return "categorical"
        if native.format == "+L":
            elements = native.list_elements()
            return f"list[{type_name(elements.format, elements.ext)}]"
        return type_name(native.format, native.ext)

    @property
    def null_count(self) -> int:
        """Number of missing values."""
        return self._native.null_count

    @property
    def categories(self) -> list[str] | None:
        """The categories of a categorical column, `None` for other columns."""
        dictionary = self._native.dictionary
        return None if dictionary is None else dictionary.to_list()

    def to_list(self) -> list:
        """Convert the column to a list."""
        return to_python(self._native)

    def __len__(self) -> int:
        return len(self._native)

    def __iter__(self) -> Iterator:
        return iter(self.to_list())

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Column(self.name, _slice(self._native, index))
        n = len(self)
        if not -n <= index < n:
            raise IndexError("column index out of range")
        return to_python(self._native.slice(index % n, 1))[0]

    def __repr__(self) -> str:
        values = ", ".join(map(repr, self[:10].to_list()))
        more = ", ..." if len(self) > 10 else ""
        return f"<Column {self.name!r}: {self.type}, {len(self)} values>\n[{values}{more}]"


def _slice(native: _native.NativeColumn, index: slice) -> _native.NativeColumn:
    start, stop, step = index.indices(len(native))
    if step != 1:
        raise ValueError("slices must have a step of 1")
    return native.slice(start, max(stop - start, 0))


class DataFrame:
    """A read-only table, with named and typed columns.

    It supports the Arrow PyCapsule interface, so packages like Polars, DuckDB
    and PyArrow can use it directly, e.g. `polars.DataFrame(df)`.

    Parameters
    ----------
    data
        A mapping from column names to sequences of values, a Pandas data
        frame, or any table that supports the Arrow PyCapsule interface.
    """

    def __init__(self, data=None):
        self._names: list[str] = []
        self._columns: list[_native.NativeColumn] = []
        self._num_rows = 0

        if data is None:
            data = {}
        if isinstance(data, DataFrame):
            pairs, self._num_rows = data._pairs(), data._num_rows
        elif type(data).__module__.partition(".")[0] == "pandas":
            # the Arrow interface of Pandas needs PyArrow
            pairs = [(str(name), _convert(name, col)) for name, col in data.items()]
            self._num_rows = len(data)
        elif hasattr(data, "__arrow_c_stream__"):
            pairs, self._num_rows = _native.from_arrow(data.__arrow_c_stream__())
        elif isinstance(data, Mapping):
            pairs = [(name, _convert(name, values)) for name, values in data.items()]
            if pairs:
                self._num_rows = len(pairs[0][1])
        else:
            raise TypeError(f"cannot create a DataFrame from {type(data).__name__}")

        for name, native in pairs:
            if not isinstance(name, str):
                raise TypeError("column names must be strings")
            if len(native) != self._num_rows:
                raise ValueError(
                    f"columns must have the same length, {name!r} has "
                    f"{len(native)} values instead of {self._num_rows}"
                )
            self._names.append(name)
            self._columns.append(native)

    @classmethod
    def _from_native(cls, pairs, num_rows: int) -> "DataFrame":
        self = cls()
        self._names = [name for name, _ in pairs]
        self._columns = [native for _, native in pairs]
        self._num_rows = num_rows
        return self

    def _pairs(self) -> list[tuple[str, _native.NativeColumn]]:
        return list(zip(self._names, self._columns))

    @property
    def columns(self) -> list[str]:
        """The names of the columns."""
        return list(self._names)

    @property
    def shape(self) -> tuple[int, int]:
        """Number of rows and columns."""
        return self._num_rows, len(self._names)

    def __len__(self) -> int:
        return self._num_rows

    def __getitem__(self, index):
        """Select a column by name, or some rows with a slice."""
        if isinstance(index, str):
            if index not in self._names:
                raise KeyError(index)
            return Column(index, self._columns[self._names.index(index)])
        if isinstance(index, slice):
            start, stop, _ = index.indices(self._num_rows)
            return DataFrame._from_native(
                [(name, _slice(col, index)) for name, col in self._pairs()],
                max(stop - start, 0),
            )
        raise TypeError("use a column name or a slice of rows")

    def to_dict(self) -> dict[str, list]:
        """Convert to a dictionary of lists."""
        return {name: to_python(col) for name, col in self._pairs()}

    def to_pandas(self):
        """Convert to a Pandas data frame. Needs Pandas, but not PyArrow."""
        from ._pandas import to_pandas

        return to_pandas(self)

    def to_polars(self):
        """Convert to a Polars data frame. Needs Polars."""
        import polars

        return polars.DataFrame(self)

    def __arrow_c_stream__(self, requested_schema=None):
        return _native.to_arrow(self._pairs(), self._num_rows)

    def __repr__(self) -> str:
        rows, cols = self.shape
        title = f"DataFrame: {rows:,} rows x {cols:,} columns"
        max_rows, max_cols = 10, 8
        cells = []
        for name, native in self._pairs()[:max_cols]:
            col = Column(name, native)
            values = ["" if x is None else str(x) for x in col[:max_rows]]
            cells.append([_shorten(x) for x in [name, col.type, *values]])
        if not cells:
            return title
        widths = [max(map(len, col)) for col in cells]
        lines = [
            "  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip()
            for row in zip(*cells)
        ]
        lines.insert(2, "  ".join("-" * w for w in widths))
        if rows > max_rows:
            lines.append(f"... {rows - max_rows:,} more rows")
        if cols > max_cols:
            lines.append(f"... more columns: {', '.join(self._names[max_cols:])}")
        return "\n".join([title, *lines])


def _shorten(text: str, width: int = 24) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= width else text[: width - 3] + "..."


def _convert(name, values) -> _native.NativeColumn:
    try:
        return from_python(values)
    except (TypeError, ValueError, OverflowError) as e:
        raise type(e)(f"column {name!r}: {e}") from e


def as_dataframe(data) -> DataFrame:
    return data if isinstance(data, DataFrame) else DataFrame(data)
