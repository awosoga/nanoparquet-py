#include "core.h"
#include "int128.h"

#include <algorithm>

using std::string;
using std::vector;

// ------------------------------------------------------------------------
// Types

static string decimal_format(int precision, int scale, int width) {
  return "d:" + std::to_string(precision) + "," + std::to_string(scale) +
    (width == 32 ? ",256" : "");
}

static const char *int_format(int bits, bool is_signed) {
  switch (bits) {
  case 8: return is_signed ? "c" : "C";
  case 16: return is_signed ? "s" : "S";
  case 64: return is_signed ? "l" : "L";
  default: return is_signed ? "i" : "I";
  }
}

static char unit_code(const parquet::TimeUnit &unit) {
  return unit.__isset.MILLIS ? 'm' : unit.__isset.MICROS ? 'u' : 'n';
}

// Columns might have a logical type, or a (deprecated) converted type, or
// both. The logical type has priority.
ArrowType arrow_type(const parquet::SchemaElement &sel) {
  using parquet::ConvertedType;
  using parquet::Type;
  const bool has_lt = sel.__isset.logicalType;
  const parquet::LogicalType &lt = sel.logicalType;
  const int ct = !has_lt && sel.__isset.converted_type ?
    (int) sel.converted_type : -1;

  bool is_decimal = (has_lt && lt.__isset.DECIMAL) ||
    ct == ConvertedType::DECIMAL;
  int precision = has_lt ? lt.DECIMAL.precision : sel.precision;
  int scale = has_lt ? lt.DECIMAL.scale : sel.scale;
  if (is_decimal && (precision < 1 || precision > 76 || scale < 0 ||
                     scale > precision)) {
    throw std::runtime_error("Unsupported decimal precision or scale");
  }

  switch (sel.type) {
  case Type::BOOLEAN:
    return { "b", "", Conv::BOOL };

  case Type::INT32: {
    string f = "i";
    if (is_decimal) {
      return { decimal_format(precision, scale, 16), "", Conv::DECIMAL_INT };
    } else if (has_lt && lt.__isset.INTEGER) {
      f = int_format(std::min((int) lt.INTEGER.bitWidth, 32), lt.INTEGER.isSigned);
    } else if ((has_lt && lt.__isset.DATE) || ct == ConvertedType::DATE) {
      f = "tdD";
    } else if ((has_lt && lt.__isset.TIME) ||
               ct == ConvertedType::TIME_MILLIS) {
      f = "ttm";
    } else if (ct == ConvertedType::INT_8) {
      f = "c";
    } else if (ct == ConvertedType::INT_16) {
      f = "s";
    } else if (ct == ConvertedType::UINT_8) {
      f = "C";
    } else if (ct == ConvertedType::UINT_16) {
      f = "S";
    } else if (ct == ConvertedType::UINT_32) {
      f = "I";
    }
    return { f, "", format_width(f) < 4 ? Conv::NARROW : Conv::COPY };
  }

  case Type::INT64: {
    string f = "l";
    if (is_decimal) {
      return { decimal_format(precision, scale, 16), "", Conv::DECIMAL_INT };
    } else if (has_lt && lt.__isset.INTEGER) {
      f = int_format(64, lt.INTEGER.isSigned);
    } else if (has_lt && lt.__isset.TIMESTAMP) {
      f = string("ts") + unit_code(lt.TIMESTAMP.unit) + ":" +
        (lt.TIMESTAMP.isAdjustedToUTC ? "UTC" : "");
    } else if (has_lt && lt.__isset.TIME) {
      f = unit_code(lt.TIME.unit) == 'n' ? "ttn" : "ttu";
    } else if (ct == ConvertedType::TIMESTAMP_MILLIS) {
      f = "tsm:UTC";
    } else if (ct == ConvertedType::TIMESTAMP_MICROS) {
      f = "tsu:UTC";
    } else if (ct == ConvertedType::TIME_MICROS) {
      f = "ttu";
    } else if (ct == ConvertedType::UINT_64) {
      f = "L";
    }
    return { f, "", Conv::COPY };
  }

  case Type::INT96:
    return { "tsu:", "", Conv::INT96 };
  case Type::FLOAT:
    return { "f", "", Conv::COPY };
  case Type::DOUBLE:
    return { "g", "", Conv::COPY };

  case Type::BYTE_ARRAY:
  case Type::FIXED_LEN_BYTE_ARRAY: {
    bool fixed = sel.type == Type::FIXED_LEN_BYTE_ARRAY;
    if (is_decimal) {
      return {
        decimal_format(precision, scale, precision > 38 ? 32 : 16), "",
        Conv::DECIMAL_BYTES
      };
    } else if ((has_lt && (lt.__isset.STRING || lt.__isset.ENUM ||
                           lt.__isset.JSON)) ||
               ct == ConvertedType::UTF8 || ct == ConvertedType::ENUM ||
               ct == ConvertedType::JSON) {
      return { "U", "", Conv::BYTES };
    } else if (!fixed) {
      return { "Z", "", Conv::BYTES };
    } else if (has_lt && lt.__isset.FLOAT16) {
      if (sel.type_length != 2) {
        throw std::runtime_error("Invalid FLOAT16 column");
      }
      return { "f", "", Conv::FLOAT16 };
    }
    if (sel.type_length < 1) {
      throw std::runtime_error("Invalid FIXED_LEN_BYTE_ARRAY length");
    }
    bool uuid = has_lt && lt.__isset.UUID && sel.type_length == 16;
    return {
      "w:" + std::to_string(sel.type_length), uuid ? "uuid" : "", Conv::COPY
    };
  }

  default:
    throw std::runtime_error("Unknown Parquet type");
  }
}

static int physical_width(const parquet::SchemaElement &sel) {
  switch (sel.type) {
  case parquet::Type::INT64:
  case parquet::Type::DOUBLE:
    return 8;
  case parquet::Type::INT96:
    return 12;
  default:
    return 4;           // includes BOOLEAN, which is decoded to uint32_t
  }
}

// ------------------------------------------------------------------------
// Conversions

static void int96_to_micros(const uint8_t *src, uint8_t *dst) {
  int64_t nanos;
  uint32_t julian;
  memcpy(&nanos, src, 8);
  memcpy(&julian, src + 8, 4);
  // cannot overflow: at most 2^32 days
  int64_t days = (int64_t) julian - 2440588;
  int128 micros = (int128) days * 86400000000LL + nanos / 1000;
  if (micros > INT64_MAX || micros < INT64_MIN) {
    throw std::runtime_error("INT96 timestamp is out of range");
  }
  int64_t res = (int64_t) micros;
  memcpy(dst, &res, 8);
}

// Big endian, two's complement, variable length
static void decimal_from_bytes(const uint8_t *src, size_t len, uint8_t *dst,
                               size_t width) {
  uint8_t fill = len > 0 && (src[0] & 0x80) ? 0xff : 0;
  for (; len > width; src++, len--) {
    if (src[0] != fill) {
      throw std::runtime_error("Decimal value is too large");
    }
  }
  for (size_t i = 0; i < width; i++) {
    dst[i] = i < len ? src[len - 1 - i] : fill;
  }
}

static bool is_utf8(const uint8_t *s, size_t len) {
  const uint8_t *end = s + len;
  while (s < end) {
    if (*s < 0x80) {
      s++;
      continue;
    }
    int n = (*s & 0xe0) == 0xc0 ? 1 : (*s & 0xf0) == 0xe0 ? 2
      : (*s & 0xf8) == 0xf0 ? 3 : 0;
    if (n == 0 || end - s <= n) return false;
    uint32_t cp = *s & (0x3f >> n);
    for (int i = 1; i <= n; i++) {
      if ((s[i] & 0xc0) != 0x80) return false;
      cp = (cp << 6) | (s[i] & 0x3f);
    }
    // overlong, surrogate, too large
    static const uint32_t min_cp[] = { 0, 0x80, 0x800, 0x10000 };
    if (cp < min_cp[n] || (cp >= 0xd800 && cp < 0xe000) || cp > 0x10ffff) {
      return false;
    }
    s += n + 1;
  }
  return true;
}

// ------------------------------------------------------------------------
// Reader

// The base class calls the alloc_*() methods to get memory for a page, and
// then decodes the page into that memory. There is no callback when a page
// is ready, so we add it to the column when the next page or column chunk
// starts, in flush_page().

class TableReader : public nanoparquet::ParquetReader {
public:
  TableReader(const string &path) : ParquetReader(path) { }

  Table read(const std::optional<vector<int>> &columns,
             const vector<ArrowHint> &hints);

  void alloc_column_chunk(nanoparquet::ColumnChunk &cc) override;
  void alloc_dict_page(nanoparquet::DictPage &dict) override;
  void alloc_data_page(nanoparquet::DataPage &page) override;

private:
  // Values of a data or dictionary page
  struct Values {
    vector<uint8_t> data;              // fixed width values or strings
    vector<uint32_t> offsets, lengths; // only for strings
    const char *str(uint32_t i) const {
      return (const char*) data.data() + offsets[i];
    }
  };

  void alloc_values(nanoparquet::StringSet &strs, uint32_t n, Values &vals,
                    uint8_t *&ptr);
  void convert_values(Values &vals, uint32_t n);
  ColumnPtr read_leaf(uint32_t schema_idx, const ArrowHint *hint);
  void flush_page();
  void flush_chunk();
  void append_value(uint32_t i);

  // current column
  const parquet::SchemaElement *sel;
  ArrowType type;
  bool byte_array;
  bool list;
  std::unique_ptr<ColumnBuilder> builder;
  ColumnBuilder *leaf;                 // builder, or its child for lists

  // current column chunk
  bool in_chunk = false;
  int64_t chunk_rows, chunk_rows_read;
  uint32_t max_def;
  Values dict;
  uint32_t dict_len;
  bool dict_ready;
  vector<int32_t> dict_codes;          // for categorical columns

  // current page
  bool in_page = false;
  bool page_is_dict;
  uint32_t num_values, num_present;
  Values page;
  vector<uint32_t> indices;
  vector<uint8_t> def_levels, rep_levels;
};

Table TableReader::read(const std::optional<vector<int>> &columns,
                        const vector<ArrowHint> &hints) {
  check_meta_data();
  const vector<parquet::SchemaElement> &schema = file_meta_data_.schema;

  // check_meta_data() makes sure that top level columns have a single leaf
  vector<uint32_t> tops, leaves;
  for (uint32_t i = 1; i < schema.size(); i++) {
    if (parent_column[i] == 0) tops.push_back(i);
    if (is_leaf[i]) leaves.push_back(i);
  }
  if (tops.size() != leaves.size()) {
    throw std::runtime_error("Invalid Parquet schema");
  }

  vector<int> selected;
  if (columns) {
    selected = *columns;
  } else {
    for (size_t i = 0; i < tops.size(); i++) selected.push_back(i);
  }

  Table table;
  table.num_rows = file_meta_data_.num_rows;
  for (int i : selected) {
    if (i < 0 || (size_t) i >= tops.size()) {
      throw std::runtime_error("Column index is out of range");
    }
    const string &name = schema[tops[i]].name;
    try {
      table.columns.push_back(
        read_leaf(leaves[i], hints.size() == tops.size() ? &hints[i] : nullptr)
      );
    } catch (const std::runtime_error &e) {
      throw std::runtime_error("Cannot read column '" + name + "': " + e.what());
    }
    table.names.push_back(name);
  }
  return table;
}

ColumnPtr TableReader::read_leaf(uint32_t idx, const ArrowHint *hint) {
  sel = &file_meta_data_.schema[idx];
  if (!sel->__isset.type) {
    throw std::runtime_error("column type is not set");
  }
  if (max_repetition_level[idx] > 1) {
    throw std::runtime_error("nested lists are not supported");
  }
  type = arrow_type(*sel);
  byte_array = sel->type == parquet::Type::BYTE_ARRAY ||
    sel->type == parquet::Type::FIXED_LEN_BYTE_ARRAY;
  list = max_repetition_level[idx] == 1;

  bool dictionary = false;
  if (hint && !list) {
    dictionary = hint->dictionary && type.format == "U";
    const string &hf = hint->format;
    if (type.format == "l" && hf.compare(0, 2, "tD") == 0) {
      type.format = hf;
    } else if (type.format.compare(0, 2, "ts") == 0 &&
               type.format.size() > 4 && hf.compare(0, 2, "ts") == 0 &&
               hf.size() > 4) {
      // the values are in UTC, we only need the time zone
      type.format = type.format.substr(0, 4) + hf.substr(4);
    }
  }

  if (list) {
    builder.reset(new ColumnBuilder("+L"));
    builder->child.reset(new ColumnBuilder(type.format));
    leaf = builder->child.get();
  } else {
    builder.reset(new ColumnBuilder(type.format, dictionary));
    builder->ordered = dictionary && hint->ordered;
    leaf = builder.get();
  }
  leaf->ext = type.ext;

  read_column(idx);
  flush_chunk();

  ColumnPtr col = builder->finish();
  if (type.format == "U") {
    // Arrow requires valid UTF-8, and other packages rely on this
    const Column *c = col.get();
    if (c->child) c = c->child.get();
    if (c->dictionary) c = c->dictionary.get();
    for (int64_t i = 0; i < c->length; i++) {
      std::string_view s = c->bytes_at(i);
      if (!is_utf8((const uint8_t*) s.data(), s.size())) {
        throw std::runtime_error("string is not valid UTF-8");
      }
    }
  }
  return col;
}

void TableReader::alloc_column_chunk(nanoparquet::ColumnChunk &cc) {
  flush_chunk();
  in_chunk = true;
  chunk_rows = cc.num_rows;
  chunk_rows_read = 0;
  max_def = cc.max_def_level;
  dict_len = 0;
  dict_ready = false;
  dict_codes.clear();
}

void TableReader::alloc_values(nanoparquet::StringSet &strs, uint32_t n,
                               Values &vals, uint8_t *&ptr) {
  if (byte_array) {
    vals.data.resize(strs.total_len);
    vals.offsets.resize(n);
    vals.lengths.resize(n);
    strs.buf = (char*) vals.data.data();
    strs.offsets = vals.offsets.data();
    strs.lengths = vals.lengths.data();
  } else {
    vals.data.resize((size_t) n * physical_width(*sel));
    ptr = vals.data.data();
  }
}

void TableReader::alloc_dict_page(nanoparquet::DictPage &dp) {
  dict_len = dp.dict_len;
  alloc_values(dp.strs, dict_len, dict, dp.dict);
}

void TableReader::alloc_data_page(nanoparquet::DataPage &dp) {
  flush_page();
  in_page = true;
  num_values = dp.num_values;
  num_present = dp.num_present;
  page_is_dict = dp.encoding == parquet::Encoding::RLE_DICTIONARY ||
    dp.encoding == parquet::Encoding::PLAIN_DICTIONARY;
  if (page_is_dict) {
    indices.resize(num_present);
    dp.data = (uint8_t*) indices.data();
  } else {
    alloc_values(dp.strs, num_present, page, dp.data);
  }
  // The base class needs a pointer, even if the page is empty
  if (dp.cc.max_def_level > 0) {
    def_levels.resize((size_t) num_values + 1);
    dp.present = def_levels.data();
  }
  if (dp.cc.max_rep_level > 0) {
    rep_levels.resize((size_t) num_values + 1);
    dp.repeat = rep_levels.data();
  }
}

// Convert the decoded values to the final type. Not needed for strings.
void TableReader::convert_values(Values &vals, uint32_t n) {
  if (type.conv == Conv::BOOL || type.conv == Conv::BYTES) return;

  const int width = leaf->width;
  if (sel->type == parquet::Type::FIXED_LEN_BYTE_ARRAY) {
    // only DELTA_BYTE_ARRAY pages can have other lengths, these are corrupt
    for (uint32_t i = 0; i < n; i++) {
      if (vals.lengths[i] != (uint32_t) sel->type_length) {
        throw std::runtime_error("invalid fixed length value");
      }
    }
  }
  if (type.conv == Conv::COPY) return;

  vector<uint8_t> out((size_t) n * width);
  const uint8_t *src = vals.data.data();
  uint8_t *dst = out.data();
  const int pw = physical_width(*sel);
  for (uint32_t i = 0; i < n; i++, dst += width) {
    switch (type.conv) {
    case Conv::NARROW:
      memcpy(dst, src + i * (size_t) pw, width);          // little endian
      break;
    case Conv::INT96:
      int96_to_micros(src + i * (size_t) pw, dst);
      break;
    case Conv::FLOAT16: {
      uint16_t half;
      memcpy(&half, vals.str(i), 2);
      float f = half_to_float(half);
      memcpy(dst, &f, 4);
      break;
    }
    case Conv::DECIMAL_INT: {
      int64_t v[2];
      int32_t v32;
      if (pw == 4) {
        memcpy(&v32, src + i * (size_t) pw, 4);
        v[0] = v32;
      } else {
        memcpy(v, src + i * (size_t) pw, 8);
      }
      v[1] = v[0] < 0 ? -1 : 0;
      memcpy(dst, v, 16);
      break;
    }
    case Conv::DECIMAL_BYTES:
      decimal_from_bytes(
        (const uint8_t*) vals.str(i), vals.lengths[i], dst, width
      );
      break;
    default:
      break;
    }
  }
  vals.data.swap(out);
}

// Append the ith present value of the current page
inline void TableReader::append_value(uint32_t i) {
  const Values &vals = page_is_dict ? dict : page;
  if (page_is_dict) i = indices[i];
  if (type.conv == Conv::BYTES) {
    if (page_is_dict && leaf->dict) {
      leaf->append_code(dict_codes[i]);
    } else {
      leaf->append_bytes(vals.str(i), vals.lengths[i]);
    }
  } else if (type.conv == Conv::BOOL) {
    uint32_t v;
    memcpy(&v, vals.data.data() + i * (size_t) 4, 4);
    leaf->append_bool(v != 0);
  } else {
    leaf->append_fixed(vals.data.data() + i * (size_t) leaf->width);
  }
}

void TableReader::flush_page() {
  if (!in_page) return;
  in_page = false;

  if (!page_is_dict) {
    if (num_present > 0) convert_values(page, num_present);
  } else if (!dict_ready) {
    dict_ready = true;
    convert_values(dict, dict_len);
    if (leaf->dict) {
      for (uint32_t i = 0; i < dict_len; i++) {
        dict_codes.push_back(
          leaf->add_category(std::string_view(dict.str(i), dict.lengths[i]))
        );
      }
    }
  }

  uint32_t next = 0;
  if (!list) {
    for (uint32_t i = 0; i < num_values; i++) {
      if (max_def == 0 || def_levels[i] == max_def) {
        append_value(next++);
      } else {
        leaf->append_null();
      }
    }
    chunk_rows_read += num_values;
    return;
  }

  // Definition levels of a list column, from the top:
  // * max_def: value is present,
  // * one less: value is missing, only if the elements are OPTIONAL,
  // * one less: the list is empty,
  // * anything less: the list itself is missing, only if it is OPTIONAL.
  const uint32_t elt_level =
    max_def - (sel->repetition_type == parquet::FieldRepetitionType::OPTIONAL);
  for (uint32_t i = 0; i < num_values; i++) {
    const uint32_t def = def_levels[i];
    if (rep_levels[i] == 0) {
      chunk_rows_read++;
      if (def + 1 < elt_level) {
        builder->append_null();
        continue;
      }
      builder->append_list(0);
    } else if (chunk_rows_read == 0 || def < elt_level) {
      throw std::runtime_error("invalid repetition levels");
    }
    if (def < elt_level) continue;
    builder->extend_list();
    if (def == max_def) {
      append_value(next++);
    } else {
      leaf->append_null();
    }
  }
}

void TableReader::flush_chunk() {
  flush_page();
  if (in_chunk && chunk_rows_read != chunk_rows) {
    throw std::runtime_error("wrong number of rows in column chunk");
  }
  in_chunk = false;
}

Table read_table(const string &path, const std::optional<vector<int>> &columns,
                 const vector<ArrowHint> &hints) {
  return TableReader(path).read(columns, hints);
}
