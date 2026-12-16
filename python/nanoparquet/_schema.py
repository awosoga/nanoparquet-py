"""Parquet schemas: creating them, and matching them to data."""

import uuid

from . import _native
from ._dataframe import DataFrame, as_dataframe, type_name

TYPES = [
    "BOOLEAN", "INT32", "INT64", "INT96", "FLOAT", "DOUBLE", "BYTE_ARRAY",
    "FIXED_LEN_BYTE_ARRAY",
]  # fmt: skip
CONVERTED_TYPES = [
    "UTF8", "MAP", "MAP_KEY_VALUE", "LIST", "ENUM", "DECIMAL", "DATE",
    "TIME_MILLIS", "TIME_MICROS", "TIMESTAMP_MILLIS", "TIMESTAMP_MICROS",
    "UINT_8", "UINT_16", "UINT_32", "UINT_64", "INT_8", "INT_16", "INT_32",
    "INT_64", "JSON", "BSON", "INTERVAL",
]  # fmt: skip
REPETITION_TYPES = ["REQUIRED", "OPTIONAL", "REPEATED"]
ENCODINGS = [
    "PLAIN", "GROUP_VAR_INT", "PLAIN_DICTIONARY", "RLE", "BIT_PACKED",
    "DELTA_BINARY_PACKED", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY",
    "RLE_DICTIONARY", "BYTE_STREAM_SPLIT",
]  # fmt: skip
CODECS = [
    "UNCOMPRESSED", "SNAPPY", "GZIP", "LZO", "BROTLI", "LZ4", "ZSTD", "LZ4_RAW",
]  # fmt: skip

_UNITS = ("MILLIS", "MICROS", "NANOS")

# Converted types are shortcuts for the logical types
_SHORTCUTS = {
    **{
        f"{'' if signed else 'U'}INT_{bits}": {
            "type": "INT",
            "bit_width": bits,
            "is_signed": signed,
        }
        for bits in (8, 16, 32, 64)
        for signed in (True, False)
    },
    **{
        f"{type}_{unit}": {"type": type, "is_adjusted_to_utc": True, "unit": unit}
        for type in ("TIME", "TIMESTAMP")
        for unit in ("MILLIS", "MICROS")
    },
}


def lookup(names: list[str], code: int | None) -> str | None:
    if code is None:
        return None
    # newer versions of Parquet might have more
    return names[code] if 0 <= code < len(names) else f"UNKNOWN ({code})"


class ParquetSchema(DataFrame):
    """A Parquet schema, a `DataFrame` with a row for each schema element."""

    # The elements of the top level columns, without the root element. An
    # empty list means that the type is detected from the data.
    _groups: list[tuple[str, list[dict]]]

    @classmethod
    def _from_groups(cls, groups, root=None, types=None) -> "ParquetSchema":
        rows = [(None, None, root)] if root else []
        for i, (name, elements) in enumerate(groups):
            for j, el in enumerate(elements or [{"name": name}]):
                column_type = None
                if j == 0 and elements:
                    column_type = types[i] if types else _column_type(elements)
                rows.append((i, column_type, el))

        def get(key, names=None):
            values = [el.get(key) for _, _, el in rows]
            return values if names is None else [lookup(names, x) for x in values]

        logical = [x and _format_logical_type(x) for x in get("logical_type")]
        self = cls(
            {
                "column": [i for i, _, _ in rows],
                "name": get("name"),
                "column_type": [type for _, type, _ in rows],
                "type": get("type", TYPES),
                "type_length": get("type_length"),
                "repetition_type": get("repetition_type", REPETITION_TYPES),
                "converted_type": get("converted_type", CONVERTED_TYPES),
                "logical_type": logical,
                "num_children": get("num_children"),
                "scale": get("scale"),
                "precision": get("precision"),
                "field_id": get("field_id"),
            }
        )
        self._groups = groups
        return self


def _format_logical_type(x: dict) -> str:
    params = {
        "INT": lambda: (x["bit_width"], "signed" if x["is_signed"] else "unsigned"),
        "DECIMAL": lambda: (x["precision"], x["scale"]),
        "TIME": lambda: (x["unit"], "UTC" if x["is_adjusted_to_utc"] else "local"),
    }
    params["TIMESTAMP"] = params["TIME"]
    if x["type"] not in params:
        return x["type"]
    return f"{x['type']}({', '.join(map(str, params[x['type']]()))})"


def _column_type(elements: list[dict]) -> str | None:
    leaf = elements[-1]
    if leaf.get("format") is None:
        return None
    name = type_name(leaf["format"], leaf["ext"])
    repeated = any(el["repetition_type"] == 2 for el in elements)
    return f"list[{name}]" if repeated else name


def parse_type(name: str, spec) -> list[dict]:
    """Schema elements for a type specification, see `parquet_schema()`."""
    params = {"type": spec} if isinstance(spec, str) else dict(spec)
    if not isinstance(params.get("type"), str):
        raise TypeError(f"column {name!r}: a type must be a string, or have a 'type'")
    if params["type"] in _SHORTCUTS:
        params = {**params, **_SHORTCUTS[params["type"]]}
    type = params.pop("type")

    def fail(message):
        raise ValueError(f"column {name!r}, type {type}: {message}")

    def need(key, ok):
        if key not in params:
            fail(f"needs a {key!r} parameter")
        value = params.pop(key)
        if not ok(value):
            fail(f"invalid {key!r} parameter: {value!r}")
        return value

    def is_count(x):
        return isinstance(x, int) and not isinstance(x, bool) and 0 < x < 2**31

    def is_bool(x):
        return isinstance(x, bool)

    repetition = params.pop("repetition_type", None)
    if repetition not in (None, "REQUIRED", "OPTIONAL"):
        fail(f"cannot write repetition type {repetition!r}")

    el = {"name": name}
    if type == "AUTO":
        elements = []
        if repetition:
            fail("cannot have a repetition type")
    elif type == "LIST":
        if repetition == "REQUIRED":
            fail("only OPTIONAL lists can be written")
        if "element" not in params:
            fail("needs an 'element' parameter")
        inner = parse_type("element", params.pop("element"))
        if len(inner) != 1:
            fail("unsupported 'element' type")
        if inner[0]["repetition_type"] == 0:
            fail("only OPTIONAL elements can be written")
        inner[0]["repetition_type"] = 1
        list_type = {"type": "LIST"}
        elements = [
            {**el, "repetition_type": 1, "num_children": 1, "logical_type": list_type},
            {"name": "list", "repetition_type": 2, "num_children": 1},
            inner[0],
        ]
    else:
        logical = None
        if type == "FIXED_LEN_BYTE_ARRAY":
            el["type_length"] = need("type_length", is_count)
            physical = type
        elif type in TYPES:
            physical = type
        elif type in ("STRING", "ENUM", "JSON", "BSON"):
            physical, logical = "BYTE_ARRAY", {"type": type}
        elif type == "DATE":
            physical, logical = "INT32", {"type": type}
        elif type in ("UUID", "FLOAT16"):
            physical, logical = "FIXED_LEN_BYTE_ARRAY", {"type": type}
            el["type_length"] = 16 if type == "UUID" else 2
        elif type in ("INT", "INTEGER"):
            bits = need("bit_width", lambda x: x in (8, 16, 32, 64))
            signed = need("is_signed", is_bool)
            physical = "INT64" if bits == 64 else "INT32"
            logical = {"type": "INT", "bit_width": bits, "is_signed": signed}
        elif type in ("TIME", "TIMESTAMP"):
            utc = need("is_adjusted_to_utc", is_bool)
            unit = need("unit", lambda x: x in _UNITS)
            int32 = type == "TIME" and unit == "MILLIS"
            physical = "INT32" if int32 else "INT64"
            logical = {"type": type, "is_adjusted_to_utc": utc, "unit": unit}
        elif type == "DECIMAL":
            precision = need("precision", lambda x: is_count(x) and x <= 76)
            params.setdefault("scale", 0)
            scale = need("scale", lambda x: x == 0 or is_count(x) and x <= precision)
            physical = need(
                "primitive_type",
                lambda x: x in ("INT32", "INT64", "BYTE_ARRAY", "FIXED_LEN_BYTE_ARRAY"),
            )
            if physical == "FIXED_LEN_BYTE_ARRAY":
                el["type_length"] = need("type_length", is_count)
            bytes = {"INT32": 4, "INT64": 8}.get(physical, el.get("type_length"))
            if bytes and 10**precision > 2 ** (8 * bytes - 1):
                fail(f"precision is too large for {physical}")
            logical = {"type": type, "precision": precision, "scale": scale}
        else:
            fail("not supported")
        el["type"] = TYPES.index(physical)
        el["logical_type"] = logical
        if repetition:
            el["repetition_type"] = REPETITION_TYPES.index(repetition)
        elements = [el]

    if params:
        fail(f"unused parameters: {', '.join(params)}")
    return [_native.normalize_element(x) for x in elements]


def parquet_schema(columns=None, /, **kwargs) -> ParquetSchema:
    """Create a Parquet schema, to specify how to write a data frame.

    Parameters
    ----------
    columns
        Optional mapping from column names to types.
    **kwargs
        More columns, if their names are Python identifiers.

    Each type is a string, or a dictionary with a `"type"`, its parameters, and
    optionally a `"repetition_type"`: `"REQUIRED"` or `"OPTIONAL"`.

    * `"AUTO"`: detect the type from the data.
    * Primitive types: `"BOOLEAN"`, `"INT32"`, `"INT64"`, `"INT96"`, `"FLOAT"`,
      `"DOUBLE"`, `"BYTE_ARRAY"`, `"FIXED_LEN_BYTE_ARRAY"` (`type_length`).
    * Logical types: `"STRING"`, `"ENUM"`, `"UUID"`, `"DATE"`, `"JSON"`,
      `"BSON"`, `"FLOAT16"`, `"INT"` (`bit_width`, `is_signed`), `"DECIMAL"`
      (`precision`, `scale`, `primitive_type`), `"TIME"` and `"TIMESTAMP"`
      (`is_adjusted_to_utc`, `unit`: `"MILLIS"`, `"MICROS"` or `"NANOS"`),
      `"LIST"` (`element`, another type).
    * Shortcuts: `"INT_8"`, `"UINT_8"`, etc., `"TIME_MILLIS"`,
      `"TIMESTAMP_MICROS"`, etc.

    Examples
    --------
    >>> schema = parquet_schema(
    ...     c1="INT32",
    ...     c2={"type": "DECIMAL", "precision": 5, "scale": 2, "primitive_type": "INT32"},
    ...     c3={"type": "LIST", "element": "DOUBLE"},
    ... )
    """
    types = {**(columns or {}), **kwargs}
    return ParquetSchema._from_groups(
        [(name, parse_type(name, spec)) for name, spec in types.items()]
    )


def _default_type(col: _native.NativeColumn):
    format = col.format
    if col.dictionary is not None:
        return "STRING"
    if format == "+L":
        return {"type": "LIST", "element": _default_type(col.list_elements())}
    if col.ext == "uuid":
        return "UUID"
    simple = {
        "b": "BOOLEAN", "c": "INT_8", "C": "UINT_8", "s": "INT_16", "S": "UINT_16",
        "i": "INT_32", "I": "UINT_32", "l": "INT_64", "L": "UINT_64", "f": "FLOAT",
        "g": "DOUBLE", "U": "STRING", "Z": "BYTE_ARRAY", "tdD": "DATE",
    }  # fmt: skip
    if format in simple:
        return simple[format]
    if format.startswith("w:"):
        return {"type": "FIXED_LEN_BYTE_ARRAY", "type_length": int(format[2:])}
    if format.startswith("d:"):
        precision, scale = map(int, format[2:].split(",")[:2])
        res = {"type": "DECIMAL", "precision": precision, "scale": scale}
        if precision <= 18:
            return {**res, "primitive_type": "INT32" if precision <= 9 else "INT64"}
        length = 32 if format.endswith(",256") else 16
        primitive = "FIXED_LEN_BYTE_ARRAY"
        return {**res, "primitive_type": primitive, "type_length": length}
    if format.startswith("tD"):
        return "INT64"  # the Arrow schema has the rest
    # Parquet does not have seconds
    unit = {"s": "MILLIS", "m": "MILLIS", "u": "MICROS", "n": "NANOS"}[format[2]]
    if format.startswith("tt"):
        return {"type": "TIME", "is_adjusted_to_utc": False, "unit": unit}
    return {"type": "TIMESTAMP", "is_adjusted_to_utc": len(format) > 4, "unit": unit}


def match_schema(df: DataFrame, schema) -> list[tuple]:
    """Name, native column and schema elements, for each column."""
    if schema is not None and not isinstance(schema, ParquetSchema):
        schema = parquet_schema(schema)
    groups = dict(schema._groups) if schema is not None else {}
    missing = [name for name in groups if name not in df.columns]
    if missing:
        raise ValueError(f"schema columns missing from the data: {', '.join(missing)}")

    res = []
    for name, col in df._pairs():
        elements = groups.get(name) or parse_type(name, _default_type(col))
        if elements[0]["repetition_type"] is None:
            optional = int(col.null_count > 0)
            elements = [{**elements[0], "repetition_type": optional}]
        logical = elements[0]["logical_type"]
        if col.format == "U" and logical == {"type": "UUID"}:
            values = [None if x is None else uuid.UUID(x).bytes for x in col.to_list()]
            col = _native.column_from_list("w:16", values, "uuid")
        res.append((name, col, elements))
    return res


def infer_parquet_schema(df) -> ParquetSchema:
    """The schema `write_parquet()` uses for a data frame by default."""
    columns = match_schema(as_dataframe(df), None)
    return ParquetSchema._from_groups([(name, els) for name, _, els in columns])
