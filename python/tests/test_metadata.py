import pytest
from conftest import DATA
from test_write import ALL, read_pyarrow

import nanoparquet as nano


def key_values(path):
    return nano.read_parquet_metadata(path)["file_meta_data"]["key_value_metadata"]


def test_info():
    path = DATA / "alltypes_plain.parquet"
    assert nano.read_parquet_info(path) == {
        "file_name": str(path),
        "num_cols": 11,
        "num_rows": 8,
        "num_row_groups": 1,
        "file_size": path.stat().st_size,
        "parquet_version": 1,
        "created_by": "impala version 1.3.0-INTERNAL "
        "(build 8a48ddb1eff84592b3fc06bc6f51ec120e1fffc9)",
    }


def test_metadata():
    res = nano.read_parquet_metadata(DATA / "alltypes_plain.parquet")
    assert list(res) == ["file_meta_data", "schema", "row_groups", "column_chunks"]
    assert res["schema"].shape == (12, 12)
    assert res["row_groups"]["num_rows"].to_list() == [8]
    chunks = res["column_chunks"]
    assert len(chunks) == 11
    assert chunks["codec"][0] == "UNCOMPRESSED"
    assert "PLAIN_DICTIONARY" in chunks["encodings"][0]
    assert chunks["path_in_schema"][1] == ["bool_col"]


def test_edit(tmp):
    nano.write_parquet(ALL, tmp, metadata={"a": "1", "b": "2"}, row_groups=[0, 9])
    before = nano.read_parquet_metadata(tmp)
    nano.edit_parquet_metadata(tmp, {"b": "new", "c": "x" * 10000, "a": None})
    kv = key_values(tmp)
    assert kv.pop("ARROW:schema")
    assert kv == {"b": "new", "c": "x" * 10000}
    assert nano.read_parquet(tmp).to_dict() == ALL
    assert read_pyarrow(tmp) == ALL
    after = nano.read_parquet_metadata(tmp)
    for part in ("schema", "row_groups", "column_chunks"):
        assert after[part].to_dict() == before[part].to_dict()

    nano.edit_parquet_metadata(tmp, {})
    assert set(key_values(tmp)) == {"b", "c", "ARROW:schema"}
    nano.edit_parquet_metadata(tmp, None)
    assert key_values(tmp) == {}
    assert read_pyarrow(tmp)["int"] == ALL["int"]


def test_edit_errors(tmp):
    with pytest.raises(FileNotFoundError):
        nano.edit_parquet_metadata(tmp, {"a": "1"})
    nano.write_parquet({"x": [1]}, tmp)
    before = tmp.read_bytes()
    for bad in ({1: "a"}, {"a": 1}):
        with pytest.raises(TypeError):
            nano.edit_parquet_metadata(tmp, bad)
    assert tmp.read_bytes() == before


def test_bad_arrow_schema(tmp):
    nano.write_parquet({"x": [1]}, tmp, metadata={"ARROW:schema": "Zm9vYmFy"})
    with pytest.warns(UserWarning, match="Arrow schema"):
        assert nano.read_parquet(tmp).to_dict() == {"x": [1]}


def test_options():
    with pytest.raises(ValueError):
        nano.parquet_options(write_data_page_version=3)
    with pytest.raises(ValueError):
        nano.parquet_options(num_rows_per_row_group=0)
    with pytest.raises(TypeError):
        nano.parquet_options(compression_level="high")
    with pytest.raises(TypeError):
        nano.parquet_options(nope=1)


def test_path_in_schema(tmp):
    nano.write_parquet({"x": [1], "l": [[1]]}, tmp)
    chunks = nano.read_parquet_metadata(tmp)["column_chunks"]
    assert chunks["path_in_schema"].to_list() == [["x"], ["l", "list", "element"]]
