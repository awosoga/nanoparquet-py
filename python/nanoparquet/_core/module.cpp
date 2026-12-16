#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "core.h"

namespace py = pybind11;
using std::string;
using std::vector;

// ------------------------------------------------------------------------
// Columns. Python only sees plain values here, e.g. an integer for a date.
// They are converted to Python types in _dataframe.py.

static py::object value_at(const Column &col, int64_t i) {
  if (!col.is_valid(i)) return py::none();
  const string &f = col.format;
  const int width = format_width(f);
  auto get = [&](auto v) {
    memcpy(&v, col.fixed_at(i, sizeof(v)), sizeof(v));
    return v;
  };
  switch (f[0]) {
  case 'b': return py::bool_(col.bool_at(i));
  case 'c': return py::int_(get(int8_t()));
  case 'C': return py::int_(get(uint8_t()));
  case 's': return py::int_(get(int16_t()));
  case 'S': return py::int_(get(uint16_t()));
  case 'I': return py::int_(get(uint32_t()));
  case 'L': return py::int_(get(uint64_t()));
  case 'f': return py::float_(get(float()));
  case 'g': return py::float_(get(double()));
  case 'i': case 'l': case 't':
    if (width == 4) return py::int_(get(int32_t()));
    return py::int_(get(int64_t()));
  case 'U': {
    auto s = col.bytes_at(i);
    return py::str(s.data(), s.size());
  }
  case 'Z': {
    auto s = col.bytes_at(i);
    return py::bytes(s.data(), s.size());
  }
  default:                                             // w, d
    return py::bytes((const char*) col.fixed_at(i, width), width);
  }
}

static py::list to_list(const Column &col) {
  py::list res(col.length);
  if (col.dictionary) {
    // the strings are shared
    py::list values = to_list(*col.dictionary);
    for (int64_t i = 0; i < col.length; i++) {
      int32_t code = 0;
      memcpy(&code, col.fixed_at(i, 4), 4);
      res[i] = col.is_valid(i) ? py::object(values[code]) : py::none();
    }
    return res;
  }
  for (int64_t i = 0; i < col.length; i++) res[i] = value_at(col, i);
  return res;
}

// Number of elements in each list, None for missing lists
static py::list list_sizes(const Column &col) {
  if (!col.child) throw py::type_error("Not a list column");
  py::list res(col.length);
  for (int64_t i = 0; i < col.length; i++) {
    if (col.is_valid(i)) {
      res[i] = py::int_((*col.offsets)[col.offset + i + 1] -
                        (*col.offsets)[col.offset + i]);
    } else {
      res[i] = py::none();
    }
  }
  return res;
}

// The elements of all lists
static std::shared_ptr<Column> list_elements(const Column &col) {
  if (!col.child) throw py::type_error("Not a list column");
  auto res = std::make_shared<Column>(*col.child);
  int64_t from = (*col.offsets)[col.offset];
  res->offset += from;
  res->length = (*col.offsets)[col.offset + col.length] - from;
  return res;
}

static std::shared_ptr<Column> slice(const Column &col, int64_t from,
                                     int64_t length) {
  if (from < 0 || length < 0 || from > col.length - length) {
    throw py::index_error("Slice is out of range");
  }
  auto res = std::make_shared<Column>(col);
  res->offset += from;
  res->length = length;
  return res;
}

template <typename T>
static void append_int(ColumnBuilder &b, py::handle x) {
  // throws if it does not fit
  T v;
  try {
    v = x.cast<T>();
  } catch (const py::cast_error &) {
    throw py::value_error(
      "Cannot store " + py::repr(x).cast<string>() + " in an integer column "
      "of this type"
    );
  }
  b.append_fixed(&v);
}

static ColumnPtr from_list(const string &format, const py::sequence &values,
                           const string &ext) {
  ColumnBuilder b(format);
  b.ext = ext;
  const int width = format_width(format);
  for (py::handle x : values) {
    if (x.is_none()) {
      b.append_null();
      continue;
    }
    switch (format[0]) {
    case 'b': b.append_bool(x.cast<bool>()); break;
    case 'c': append_int<int8_t>(b, x); break;
    case 'C': append_int<uint8_t>(b, x); break;
    case 's': append_int<int16_t>(b, x); break;
    case 'S': append_int<uint16_t>(b, x); break;
    case 'I': append_int<uint32_t>(b, x); break;
    case 'L': append_int<uint64_t>(b, x); break;
    case 'f': { float v = x.cast<float>(); b.append_fixed(&v); break; }
    case 'g': { double v = x.cast<double>(); b.append_fixed(&v); break; }
    case 'i': case 'l': case 't':
      if (width == 4) append_int<int32_t>(b, x); else append_int<int64_t>(b, x);
      break;
    case 'U': {
      Py_ssize_t size;
      const char *s = PyUnicode_AsUTF8AndSize(x.ptr(), &size);
      if (!s) throw py::error_already_set();
      b.append_bytes(s, size);
      break;
    }
    case 'Z': case 'w': case 'd': {
      char *s;
      Py_ssize_t size;
      if (PyBytes_AsStringAndSize(x.ptr(), &s, &size) != 0) {
        throw py::error_already_set();
      }
      if (format[0] == 'Z') {
        b.append_bytes(s, size);
      } else if (size != width) {
        throw py::value_error("Wrong length for a fixed size value");
      } else {
        b.append_fixed(s);
      }
      break;
    }
    default: throw py::type_error("Cannot create a column of type " + format);
    }
  }
  return b.finish();
}

// From contiguous memory, e.g. a NumPy array. `valid` has a byte for each
// value.
static ColumnPtr from_buffer(const string &format, const py::buffer &buffer,
                             const std::optional<py::buffer> &valid) {
  auto check = [](const py::buffer_info &info) {
    if (info.ndim != 1 ||
        (info.shape[0] > 1 && info.strides[0] != info.itemsize)) {
      throw py::value_error("The buffer must be contiguous");
    }
  };
  py::buffer_info info = buffer.request();
  check(info);
  ColumnBuilder b(format);
  const bool is_bool = format == "b";
  if (info.itemsize != (is_bool ? 1 : b.width)) {
    throw py::value_error("The buffer has the wrong type");
  }
  const uint8_t *data = (const uint8_t*) info.ptr, *ok = nullptr;
  py::buffer_info vinfo;
  if (valid) {
    vinfo = valid->request();
    check(vinfo);
    if (vinfo.itemsize != 1 || vinfo.shape[0] != info.shape[0]) {
      throw py::value_error("The validity buffer has the wrong size");
    }
    ok = (const uint8_t*) vinfo.ptr;
  }
  for (py::ssize_t i = 0; i < info.shape[0]; i++) {
    if (ok && !ok[i]) {
      b.append_null();
    } else if (is_bool) {
      b.append_bool(data[i]);
    } else {
      b.append_fixed(data + i * b.width);
    }
  }
  return b.finish();
}

// `codes` is an int32 buffer, -1 is a missing value
static ColumnPtr make_categorical(const py::buffer &codes,
                                  const ColumnPtr &categories, bool ordered) {
  if (categories->format != "U" || categories->null_count() > 0) {
    throw py::type_error("Categories must be strings, without missing values");
  }
  py::buffer_info info = codes.request();
  if (info.ndim != 1 || info.itemsize != 4 ||
      (info.shape[0] > 1 && info.strides[0] != 4)) {
    throw py::value_error("Codes must be 32 bit integers");
  }
  ColumnBuilder b("i", true);
  b.ordered = ordered;
  vector<int32_t> remap;
  for (int64_t i = 0; i < categories->length; i++) {
    remap.push_back(b.add_category(categories->bytes_at(i)));
  }
  const int32_t *c = (const int32_t*) info.ptr;
  for (py::ssize_t i = 0; i < info.shape[0]; i++) {
    if (c[i] < 0) {
      b.append_null();
    } else if ((size_t) c[i] >= remap.size()) {
      throw py::value_error("Invalid category code");
    } else {
      b.append_code(remap[c[i]]);
    }
  }
  return b.finish();
}

static ColumnPtr make_list(const py::sequence &sizes,
                           const ColumnPtr &elements) {
  if (elements->offset != 0 || elements->child || elements->dictionary) {
    throw py::type_error("Cannot create a list column from these elements");
  }
  ColumnBuilder b("+L");
  int64_t total = 0;
  for (py::handle x : sizes) {
    if (x.is_none()) {
      b.append_null();
    } else {
      int64_t n = x.cast<int64_t>();
      if (n < 0) throw py::value_error("Invalid list size");
      b.append_list(n);
      total += n;
    }
  }
  if (total != elements->length) {
    throw py::value_error("List sizes do not match the number of elements");
  }
  auto res = std::make_shared<Column>(*b.finish());
  res->child = elements;
  return res;
}

static py::buffer_info column_buffer(const Column &col) {
  const string &f = col.format;
  const int width = format_width(f);
  string fmt;
  if (strchr("cCsSiI", f[0])) {
    fmt = strchr("cCsS", f[0]) ? (f == "c" ? "b" : f == "C" ? "B"
                                  : f == "s" ? "h" : "H") : f;
  } else if (f == "l") {
    fmt = "q";
  } else if (f == "L") {
    fmt = "Q";
  } else if (f == "f") {
    fmt = "f";
  } else if (f == "g") {
    fmt = "d";
  } else if (f[0] == 't') {
    fmt = width == 4 ? "i" : "q";
  } else {
    throw py::type_error("This column does not have a numeric buffer");
  }
  return py::buffer_info(
    (void*) col.fixed_at(0, width), width, fmt, 1, { (py::ssize_t) col.length },
    { (py::ssize_t) width }, true
  );
}

// One byte for each value
static py::bytes valid_bytes(const Column &col) {
  string res(col.length, 1);
  for (int64_t i = 0; i < col.length; i++) res[i] = col.is_valid(i);
  return res;
}

static py::bytes bool_bytes(const Column &col) {
  if (col.format != "b") throw py::type_error("Not a boolean column");
  string res(col.length, 0);
  for (int64_t i = 0; i < col.length; i++) res[i] = col.bool_at(i);
  return res;
}

// ------------------------------------------------------------------------
// Arrow streams

typedef std::pair<string, ColumnPtr> NamedColumn;

static void release_capsule(PyObject *capsule) {
  auto stream =
    (ArrowArrayStream*) PyCapsule_GetPointer(capsule, "arrow_array_stream");
  if (stream->release) stream->release(stream);
  delete stream;
}

static py::object to_arrow(const vector<NamedColumn> &columns,
                           int64_t num_rows) {
  Table table;
  table.num_rows = num_rows;
  for (auto &c : columns) {
    table.names.push_back(c.first);
    table.columns.push_back(c.second);
  }
  auto stream = new ArrowArrayStream();
  export_stream(table, stream);
  PyObject *res = PyCapsule_New(stream, "arrow_array_stream", release_capsule);
  if (!res) {
    stream->release(stream);
    delete stream;
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(res);
}

static py::tuple table_to_python(Table &table) {
  py::list cols;
  for (size_t i = 0; i < table.names.size(); i++) {
    cols.append(py::make_tuple(
      table.names[i], std::const_pointer_cast<Column>(table.columns[i])
    ));
  }
  return py::make_tuple(cols, table.num_rows);
}

static py::tuple from_arrow(const py::capsule &capsule) {
  auto stream = (ArrowArrayStream*) PyCapsule_GetPointer(
    capsule.ptr(), "arrow_array_stream"
  );
  if (!stream) throw py::error_already_set();
  if (!stream->release) throw py::value_error("Arrow stream already used");
  // the capsule releases the stream
  Table table = import_stream(stream);
  return table_to_python(table);
}

// ------------------------------------------------------------------------
// Metadata

template <typename T>
static py::object opt(bool isset, const T &value) {
  if constexpr (std::is_base_of<py::object, T>::value) {
    return isset ? py::object(value) : py::none();
  } else {
    return isset ? py::cast(value) : py::none();
  }
}

static const char *unit_name(const parquet::TimeUnit &u) {
  return u.__isset.MILLIS ? "MILLIS" : u.__isset.MICROS ? "MICROS" : "NANOS";
}

static py::object logical_type_to_python(const parquet::SchemaElement &sel) {
  if (!sel.__isset.logicalType) return py::none();
  const parquet::LogicalType &lt = sel.logicalType;
  py::dict res;
  if (lt.__isset.INTEGER) {
    res["type"] = "INT";
    res["bit_width"] = (int) lt.INTEGER.bitWidth;
    res["is_signed"] = lt.INTEGER.isSigned;
  } else if (lt.__isset.DECIMAL) {
    res["type"] = "DECIMAL";
    res["scale"] = lt.DECIMAL.scale;
    res["precision"] = lt.DECIMAL.precision;
  } else if (lt.__isset.TIME) {
    res["type"] = "TIME";
    res["is_adjusted_to_utc"] = lt.TIME.isAdjustedToUTC;
    res["unit"] = unit_name(lt.TIME.unit);
  } else if (lt.__isset.TIMESTAMP) {
    res["type"] = "TIMESTAMP";
    res["is_adjusted_to_utc"] = lt.TIMESTAMP.isAdjustedToUTC;
    res["unit"] = unit_name(lt.TIMESTAMP.unit);
  } else {
    res["type"] =
      lt.__isset.STRING ? "STRING" : lt.__isset.ENUM ? "ENUM" :
      lt.__isset.UUID ? "UUID" : lt.__isset.DATE ? "DATE" :
      lt.__isset.JSON ? "JSON" : lt.__isset.BSON ? "BSON" :
      lt.__isset.LIST ? "LIST" : lt.__isset.MAP ? "MAP" :
      lt.__isset.FLOAT16 ? "FLOAT16" : "UNKNOWN";
  }
  return res;
}

static parquet::TimeUnit parse_unit(const string &unit) {
  parquet::TimeUnit res;
  if (unit == "MILLIS") {
    res.__set_MILLIS(parquet::MilliSeconds());
  } else if (unit == "MICROS") {
    res.__set_MICROS(parquet::MicroSeconds());
  } else {
    res.__set_NANOS(parquet::NanoSeconds());
  }
  return res;
}

static parquet::LogicalType logical_type_from_python(const py::dict &x) {
  parquet::LogicalType lt;
  string type = x["type"].cast<string>();
  if (type == "STRING") {
    lt.__set_STRING(parquet::StringType());
  } else if (type == "ENUM") {
    lt.__set_ENUM(parquet::EnumType());
  } else if (type == "UUID") {
    lt.__set_UUID(parquet::UUIDType());
  } else if (type == "DATE") {
    lt.__set_DATE(parquet::DateType());
  } else if (type == "JSON") {
    lt.__set_JSON(parquet::JsonType());
  } else if (type == "BSON") {
    lt.__set_BSON(parquet::BsonType());
  } else if (type == "FLOAT16") {
    lt.__set_FLOAT16(parquet::Float16Type());
  } else if (type == "LIST") {
    lt.__set_LIST(parquet::ListType());
  } else if (type == "INT") {
    parquet::IntType it;
    it.__set_bitWidth(x["bit_width"].cast<int>());
    it.__set_isSigned(x["is_signed"].cast<bool>());
    lt.__set_INTEGER(it);
  } else if (type == "DECIMAL") {
    parquet::DecimalType dt;
    dt.__set_precision(x["precision"].cast<int>());
    dt.__set_scale(x["scale"].cast<int>());
    lt.__set_DECIMAL(dt);
  } else if (type == "TIME") {
    parquet::TimeType tt;
    tt.__set_isAdjustedToUTC(x["is_adjusted_to_utc"].cast<bool>());
    tt.__set_unit(parse_unit(x["unit"].cast<string>()));
    lt.__set_TIME(tt);
  } else if (type == "TIMESTAMP") {
    parquet::TimestampType tt;
    tt.__set_isAdjustedToUTC(x["is_adjusted_to_utc"].cast<bool>());
    tt.__set_unit(parse_unit(x["unit"].cast<string>()));
    lt.__set_TIMESTAMP(tt);
  } else {
    throw py::value_error("Cannot write columns with logical type " + type);
  }
  return lt;
}

static parquet::SchemaElement element_from_python(const py::dict &x) {
  parquet::SchemaElement sel;
  auto has = [&](const char *key) {
    return x.contains(key) && !x[key].is_none();
  };
  sel.__set_name(x["name"].cast<string>());
  if (has("type")) {
    sel.__set_type((parquet::Type::type) x["type"].cast<int>());
  }
  if (has("repetition_type")) {
    sel.__set_repetition_type(
      (parquet::FieldRepetitionType::type) x["repetition_type"].cast<int>()
    );
  }
  if (has("type_length")) sel.__set_type_length(x["type_length"].cast<int>());
  if (has("num_children")) sel.__set_num_children(x["num_children"].cast<int>());
  if (has("scale")) sel.__set_scale(x["scale"].cast<int>());
  if (has("precision")) sel.__set_precision(x["precision"].cast<int>());
  if (has("field_id")) sel.__set_field_id(x["field_id"].cast<int>());
  if (has("converted_type")) {
    sel.__set_converted_type(
      (parquet::ConvertedType::type) x["converted_type"].cast<int>()
    );
  }
  if (has("logical_type")) {
    sel.__set_logicalType(
      logical_type_from_python(x["logical_type"].cast<py::dict>())
    );
    nanoparquet::fill_converted_type_for_logical_type(sel);
  }
  return sel;
}

static py::dict element_to_python(const parquet::SchemaElement &sel) {
  py::dict res;
  res["name"] = py::bytes(sel.name).attr("decode")("utf-8", "replace");
  res["type"] = opt(sel.__isset.type, (int) sel.type);
  res["type_length"] = opt(sel.__isset.type_length, sel.type_length);
  res["repetition_type"] =
    opt(sel.__isset.repetition_type, (int) sel.repetition_type);
  res["converted_type"] =
    opt(sel.__isset.converted_type, (int) sel.converted_type);
  res["logical_type"] = logical_type_to_python(sel);
  res["num_children"] = opt(sel.__isset.num_children, sel.num_children);
  res["scale"] = opt(sel.__isset.scale, sel.scale);
  res["precision"] = opt(sel.__isset.precision, sel.precision);
  res["field_id"] = opt(sel.__isset.field_id, sel.field_id);
  // the Arrow type we read this column to
  bool leaf = sel.__isset.type &&
    (!sel.__isset.num_children || sel.num_children == 0);
  try {
    res["format"] = leaf ? py::cast(arrow_type(sel).format) : py::none();
  } catch (const std::runtime_error &) {
    res["format"] = py::none();
  }
  res["ext"] = leaf && sel.__isset.logicalType && sel.logicalType.__isset.UUID ?
    "uuid" : "";
  return res;
}

static py::object decode(const string &s) {
  return py::bytes(s).attr("decode")("utf-8", "replace");
}

static py::dict read_metadata(const string &path) {
  MetadataReader reader(path);
  const parquet::FileMetaData &fmd = reader.file_meta_data_;
  py::dict res;
  res["version"] = fmd.version;
  res["num_rows"] = fmd.num_rows;
  res["created_by"] =
    fmd.__isset.created_by ? decode(fmd.created_by) : py::none();
  py::list kvs;
  for (auto &kv : fmd.key_value_metadata) {
    kvs.append(py::make_tuple(
      decode(kv.key), kv.__isset.value ? decode(kv.value) : py::none()
    ));
  }
  res["key_value_metadata"] = kvs;

  py::list schema;
  for (auto &sel : fmd.schema) schema.append(element_to_python(sel));
  res["schema"] = schema;

  py::list row_groups, chunks;
  for (size_t i = 0; i < fmd.row_groups.size(); i++) {
    const parquet::RowGroup &rg = fmd.row_groups[i];
    py::dict r;
    r["id"] = i;
    r["total_byte_size"] = rg.total_byte_size;
    r["num_rows"] = rg.num_rows;
    r["file_offset"] = opt(rg.__isset.file_offset, rg.file_offset);
    r["total_compressed_size"] =
      opt(rg.__isset.total_compressed_size, rg.total_compressed_size);
    r["ordinal"] = opt(rg.__isset.ordinal, (int) rg.ordinal);
    row_groups.append(r);

    for (size_t j = 0; j < rg.columns.size(); j++) {
      const parquet::ColumnChunk &cc = rg.columns[j];
      const parquet::ColumnMetaData &cmd = cc.meta_data;
      const parquet::Statistics &st = cmd.statistics;
      const bool has_st = cmd.__isset.statistics;
      py::dict c;
      c["row_group"] = i;
      c["column"] = j;
      c["file_path"] = cc.__isset.file_path ? decode(cc.file_path) : py::none();
      c["file_offset"] = cc.file_offset;
      c["offset_index_offset"] =
        opt(cc.__isset.offset_index_offset, cc.offset_index_offset);
      c["offset_index_length"] =
        opt(cc.__isset.offset_index_length, cc.offset_index_length);
      c["column_index_offset"] =
        opt(cc.__isset.column_index_offset, cc.column_index_offset);
      c["column_index_length"] =
        opt(cc.__isset.column_index_length, cc.column_index_length);
      c["type"] = (int) cmd.type;
      py::list encodings, path_in_schema;
      for (auto e : cmd.encodings) encodings.append((int) e);
      for (auto &p : cmd.path_in_schema) path_in_schema.append(decode(p));
      c["encodings"] = encodings;
      c["path_in_schema"] = path_in_schema;
      c["codec"] = (int) cmd.codec;
      c["num_values"] = cmd.num_values;
      c["total_uncompressed_size"] = cmd.total_uncompressed_size;
      c["total_compressed_size"] = cmd.total_compressed_size;
      c["data_page_offset"] = cmd.data_page_offset;
      c["index_page_offset"] =
        opt(cmd.__isset.index_page_offset, cmd.index_page_offset);
      c["dictionary_page_offset"] =
        opt(cmd.__isset.dictionary_page_offset, cmd.dictionary_page_offset);
      c["null_count"] = opt(has_st && st.__isset.null_count, st.null_count);
      c["min_value"] =
        opt(has_st && st.__isset.min_value, py::bytes(st.min_value));
      c["max_value"] =
        opt(has_st && st.__isset.max_value, py::bytes(st.max_value));
      c["is_min_value_exact"] =
        opt(has_st && st.__isset.is_min_value_exact, st.is_min_value_exact);
      c["is_max_value_exact"] =
        opt(has_st && st.__isset.is_max_value_exact, st.is_max_value_exact);
      chunks.append(c);
    }
  }
  res["row_groups"] = row_groups;
  res["column_chunks"] = chunks;
  return res;
}

// ------------------------------------------------------------------------
// Reading and writing

// format, dictionary, ordered
typedef std::tuple<string, bool, bool> PyHint;

static vector<PyHint> py_parse_arrow_schema(const py::bytes &buf) {
  vector<PyHint> res;
  for (auto &h : parse_arrow_schema(buf)) {
    res.emplace_back(h.format, h.dictionary, h.ordered);
  }
  return res;
}

static vector<ArrowHint> to_hints(const vector<PyHint> &hints) {
  vector<ArrowHint> res;
  for (auto &h : hints) {
    res.push_back({ std::get<0>(h), std::get<1>(h), std::get<2>(h) });
  }
  return res;
}

static py::bytes py_encode_arrow_schema(const vector<string> &names,
                                        const vector<PyHint> &types,
                                        const vector<bool> &nullable) {
  return encode_arrow_schema(names, to_hints(types), nullable);
}

static py::tuple py_read_table(const string &path,
                               const std::optional<vector<int>> &columns,
                               const vector<PyHint> &hints) {
  Table table;
  {
    py::gil_scoped_release release;
    table = read_table(path, columns, to_hints(hints));
  }
  return table_to_python(table);
}

static vector<parquet::KeyValue> to_key_values(
  const vector<std::pair<string, std::optional<string>>> &metadata) {
  vector<parquet::KeyValue> res;
  for (auto &m : metadata) {
    parquet::KeyValue kv;
    kv.__set_key(m.first);
    if (m.second) kv.__set_value(*m.second);
    res.push_back(kv);
  }
  return res;
}

// name, column, schema elements, encoding
typedef std::tuple<string, ColumnPtr, vector<py::dict>, std::optional<int>>
  PyWriteColumn;

static py::object py_write_table(
  const std::optional<string> &path, bool append,
  const vector<PyWriteColumn> &columns, int64_t num_rows, int codec,
  int compression_level, int data_page_version, bool write_minmax_values,
  const vector<int64_t> &row_group_starts,
  const vector<std::pair<string, std::optional<string>>> &metadata) {

  vector<WriteColumn> cols;
  for (auto &c : columns) {
    WriteColumn wc;
    wc.name = std::get<0>(c);
    wc.column = std::get<1>(c);
    for (auto &e : std::get<2>(c)) wc.elements.push_back(element_from_python(e));
    if (std::get<3>(c)) {
      wc.encoding = (parquet::Encoding::type) *std::get<3>(c);
    }
    cols.push_back(std::move(wc));
  }
  WriteOptions options;
  options.codec = (parquet::CompressionCodec::type) codec;
  options.compression_level = compression_level;
  options.data_page_version = data_page_version;
  options.write_minmax_values = write_minmax_values;
  options.row_group_starts = row_group_starts;
  options.metadata = to_key_values(metadata);

  string res;
  {
    py::gil_scoped_release release;
    if (append) {
      append_table(*path, cols, num_rows, options);
    } else {
      res = write_table(path, cols, num_rows, options);
    }
  }
  if (path) return py::none();
  return py::bytes(res);
}

PYBIND11_MODULE(_native, m) {
  static py::exception<std::runtime_error> parquet_error(
    m, "ParquetError", PyExc_ValueError
  );
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const py::builtin_exception &) {
      throw;                      // also a runtime_error, but it has a type
    } catch (const std::runtime_error &e) {
      PyErr_SetString(parquet_error.ptr(), e.what());
    }
  });

  py::class_<Column, std::shared_ptr<Column>>(
    m, "NativeColumn", py::buffer_protocol()
  )
    .def_buffer([](Column &col) { return column_buffer(col); })
    .def_readonly("format", &Column::format)
    .def_readonly("ext", &Column::ext)
    .def_readonly("ordered", &Column::ordered)
    .def_property_readonly("dictionary", [](const Column &col) {
      return std::const_pointer_cast<Column>(col.dictionary);
    })
    .def_property_readonly("null_count", &Column::null_count)
    .def("__len__", [](const Column &col) { return col.length; })
    .def("to_list", &to_list)
    .def("list_sizes", &list_sizes)
    .def("list_elements", &list_elements)
    .def("slice", &slice)
    .def("valid_bytes", &valid_bytes)
    .def("bool_bytes", &bool_bytes);

  auto as_column = [](const ColumnPtr &col) {
    return std::const_pointer_cast<Column>(col);
  };
  m.def("column_from_list", [=](const string &format,
                                const py::sequence &values, const string &ext) {
    return as_column(from_list(format, values, ext));
  }, py::arg("format"), py::arg("values"), py::arg("ext") = "");
  m.def("column_from_buffer", [=](const string &format,
                                  const py::buffer &buffer,
                                  const std::optional<py::buffer> &valid) {
    return as_column(from_buffer(format, buffer, valid));
  }, py::arg("format"), py::arg("buffer"), py::arg("valid") = py::none());
  m.def("make_categorical", [=](const py::buffer &codes,
                                const std::shared_ptr<Column> &categories,
                                bool ordered) {
    return as_column(make_categorical(codes, categories, ordered));
  });
  m.def("make_list", [=](const py::sequence &sizes,
                         const std::shared_ptr<Column> &elements) {
    return as_column(make_list(sizes, elements));
  });

  typedef vector<std::pair<string, std::shared_ptr<Column>>> PyColumns;
  m.def("to_arrow", [](const PyColumns &columns, int64_t num_rows) {
    vector<NamedColumn> cols(columns.begin(), columns.end());
    return to_arrow(cols, num_rows);
  });
  m.def("from_arrow", &from_arrow);

  m.def("normalize_element", [](const py::dict &x) {
    return element_to_python(element_from_python(x));
  });
  m.def("read_metadata", &read_metadata);
  m.def("read_table", &py_read_table);
  m.def("parse_arrow_schema", &py_parse_arrow_schema);
  m.def("encode_arrow_schema", &py_encode_arrow_schema);
  typedef std::tuple<string, std::shared_ptr<Column>, vector<py::dict>,
                     std::optional<int>> PyWriteColumnMut;
  m.def("write_table", [](
    const std::optional<string> &path, bool append,
    const vector<PyWriteColumnMut> &columns, int64_t num_rows, int codec,
    int compression_level, int data_page_version, bool write_minmax_values,
    const vector<int64_t> &row_group_starts,
    const vector<std::pair<string, std::optional<string>>> &metadata) {
    vector<PyWriteColumn> cols(columns.begin(), columns.end());
    return py_write_table(
      path, append, cols, num_rows, codec, compression_level,
      data_page_version, write_minmax_values, row_group_starts, metadata
    );
  });
  m.def("write_key_value_metadata", [](
    const string &path,
    const vector<std::pair<string, std::optional<string>>> &metadata) {
    write_key_value_metadata(path, to_key_values(metadata));
  });
}
