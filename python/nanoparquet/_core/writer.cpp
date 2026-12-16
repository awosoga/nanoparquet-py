#include "core.h"
#include "int128.h"
#include "lib/native-path.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <sstream>

#include <protocol/TCompactProtocol.h>
#include <transport/TBufferTransports.h>

using parquet::Type;
using std::string;
using std::string_view;
using std::vector;

// ------------------------------------------------------------------------
// Conversion to Parquet's physical types. This is done before opening the
// output file, so a bad value does not destroy an existing file.

struct Leaf {
  Type::type type;
  int width = 0;                       // zero for BYTE_ARRAY
  int64_t length = 0;
  vector<uint8_t> valid;               // empty if there are no missing values
  vector<uint8_t> data;                // fixed width values
  ColumnPtr strings;                   // BYTE_ARRAY without conversion
  vector<string> owned;                // BYTE_ARRAY with conversion
  // categorical columns: codes, `strings` are the categories
  bool categorical = false;
  vector<int32_t> codes;
  // lists: the elements of list i are offsets[i] .. offsets[i + 1]
  bool list = false;
  vector<int64_t> offsets;
  vector<uint8_t> list_valid;

  bool is_valid(int64_t i) const { return valid.empty() || valid[i]; }
  string_view category(int64_t i) const { return strings->bytes_at(i); }
  string_view value(int64_t i) const {
    if (width > 0) {
      return string_view((const char*) data.data() + i * width, width);
    }
    if (categorical) return strings->bytes_at(codes[i]);
    return strings ? strings->bytes_at(i) : string_view(owned[i]);
  }
};

[[noreturn]] static void bad_type(const Column &col,
                                  const parquet::SchemaElement &sel) {
  std::ostringstream ss;
  ss << "cannot convert Arrow type '" << col.format << "' to Parquet type "
     << sel.type;
  if (sel.__isset.logicalType) {
    const auto &is = sel.logicalType.__isset;
    ss << " ("
       << (is.STRING ? "STRING" : is.ENUM ? "ENUM" : is.DECIMAL ? "DECIMAL" :
           is.DATE ? "DATE" : is.TIME ? "TIME" : is.TIMESTAMP ? "TIMESTAMP" :
           is.INTEGER ? "INT" : is.JSON ? "JSON" : is.BSON ? "BSON" :
           is.UUID ? "UUID" : is.FLOAT16 ? "FLOAT16" : "unsupported type")
       << ")";
  }
  throw std::runtime_error(ss.str());
}

[[noreturn]] static void bad_value(const char *what) {
  throw std::runtime_error(
    string("value is out of range for the Parquet type: ") + what
  );
}

static int128 power_of_10(int n) {
  int128 res = 1;
  while (n-- > 0) res = res * 10;
  return res;
}

// Integers, also the ones behind dates, times, and 16 byte decimals
static int128 int_at(const Column &col, int64_t i) {
  const int width = format_width(col.format);
  const uint8_t *p = col.fixed_at(i, width);
  switch (col.format[0]) {
  case 'C': return *p;
  case 'S': { uint16_t v; memcpy(&v, p, 2); return v; }
  case 'I': { uint32_t v; memcpy(&v, p, 4); return v; }
  case 'L': { uint64_t v; memcpy(&v, p, 8); return v; }
  default: break;
  }
  switch (width) {
  case 1: return (int8_t) *p;
  case 2: { int16_t v; memcpy(&v, p, 2); return v; }
  case 4: { int32_t v; memcpy(&v, p, 4); return v; }
  case 8: { int64_t v; memcpy(&v, p, 8); return v; }
  default: { int128 v; memcpy(&v, p, 16); return v; }
  }
}

static double float_at(const Column &col, int64_t i) {
  if (col.format == "f") {
    float v;
    memcpy(&v, col.fixed_at(i, 4), 4);
    return v;
  }
  double v;
  memcpy(&v, col.fixed_at(i, 8), 8);
  return v;
}

static uint16_t to_half(double value) {
  uint16_t sign = std::signbit(value) ? 0x8000 : 0;
  double a = std::fabs(value);
  if (std::isnan(value)) return 0x7e00;
  if (a >= 65520) return sign | 0x7c00;             // rounds to infinity
  if (a < std::ldexp(1.0, -14)) {                   // subnormal or zero
    // rounding up to 1024 gives the smallest normal number, as it should
    return sign | (uint16_t) std::nearbyint(std::ldexp(a, 24));
  }
  int exp;
  double man = std::frexp(a, &exp);                 // 0.5 <= man < 1
  uint32_t m = (uint32_t) std::nearbyint(std::ldexp(man, 11)); // 1024..2048
  // carries over to the exponent if m == 2048
  return sign | (uint16_t) (((exp + 13) << 10) + m);
}

static int unit_digits(char c) {
  return c == 's' ? 0 : c == 'm' ? 3 : c == 'u' ? 6 : 9;
}

static int unit_digits(const parquet::TimeUnit &unit) {
  return unit.__isset.MILLIS ? 3 : unit.__isset.MICROS ? 6 : 9;
}

static int128 floor_div(int128 a, int128 b) {
  return a / b - (a % b < 0 ? 1 : 0);
}

static int128 rescale(int128 v, int from, int to) {
  return to >= from ? v * power_of_10(to - from) : floor_div(v, power_of_10(from - to));
}

template <typename T> static void put(vector<uint8_t> &data, const T &value) {
  const uint8_t *p = (const uint8_t*) &value;
  data.insert(data.end(), p, p + sizeof(T));
}

static void put_int(Leaf &leaf, int128 v, int128 min, int128 max) {
  if (v < min || v > max) bad_value("integer");
  // unsigned values are stored as the signed value with the same bits
  if (leaf.width == 4) {
    put(leaf.data, (int32_t) (uint32_t) v);
  } else {
    put(leaf.data, (int64_t) (uint64_t) v);
  }
}

// The unscaled value of a decimal
static int128 decimal_at(const Column &col, int64_t i, int precision,
                         int scale, const parquet::SchemaElement &sel) {
  int128 v;
  int add = 0;                         // number of digits to add
  const char c = col.format[0];
  if (c == 'f' || c == 'g') {
    double d = float_at(col, i) * std::pow(10.0, scale);
    if (!(std::fabs(d) < 1e38)) bad_value("decimal");
    v = int128_from_double(std::round(d));
  } else if (c == 'd') {
    int from = std::stoi(col.format.substr(col.format.find(',') + 1));
    v = int_at(col, i);
    if (scale >= from) {
      add = scale - from;
    } else {
      int128 div = power_of_10(from - scale);
      if (v % div != 0) bad_value("decimal has too many fractional digits");
      v = v / div;
    }
  } else if (strchr("cCsSiIlL", c)) {
    v = int_at(col, i);
    add = scale;
  } else {
    bad_type(col, sel);
  }
  // This makes sure that the multiplication does not overflow
  const int128 limit = power_of_10(precision - add);
  if (v <= -limit || v >= limit) bad_value("decimal");
  return v == 0 ? v : v * power_of_10(add);
}

// Converts a single value of a column
class Converter {
public:
  Converter(const Column &col, const parquet::SchemaElement &sel, Leaf &leaf)
    : col(col), sel(sel), leaf(leaf), c(col.format[0]) {

    const bool has_lt = sel.__isset.logicalType;
    const parquet::LogicalType &lt = sel.logicalType;
    const int ct = !has_lt && sel.__isset.converted_type ?
      (int) sel.converted_type : -1;
    using parquet::ConvertedType;

    const bool is_int = strchr("cCsSiIlL", c) != nullptr;
    const bool is_float = c == 'f' || c == 'g';
    const string prefix = col.format.substr(0, 2);

    if ((has_lt && lt.__isset.DECIMAL) || ct == ConvertedType::DECIMAL) {
      precision = has_lt ? lt.DECIMAL.precision : sel.precision;
      scale = has_lt ? lt.DECIMAL.scale : sel.scale;
      if (format_width(col.format) == 32) {
        // not possible to calculate with these, so only a plain copy
        if (leaf.width != 32 ||
            col.format != "d:" + std::to_string(precision) + "," +
              std::to_string(scale) + ",256") {
          bad_type(col, sel);
        }
        how = REVERSE;
        return;
      }
      if (precision > 38) bad_type(col, sel);
      if (!is_int && !is_float && c != 'd') bad_type(col, sel);
      how = DECIMAL;
      return;
    }

    switch (sel.type) {
    case Type::BOOLEAN:
      if (c != 'b') bad_type(col, sel);
      how = BOOL;
      return;

    case Type::INT32:
    case Type::INT64: {
      const int bits = leaf.width * 8;
      min = -((int128) 1 << (bits - 1));
      max = -min - 1;
      to = -1;
      if ((has_lt && lt.__isset.TIMESTAMP)) {
        to = unit_digits(lt.TIMESTAMP.unit);
      } else if (has_lt && lt.__isset.TIME) {
        to = unit_digits(lt.TIME.unit);
      } else if (ct == ConvertedType::TIMESTAMP_MILLIS ||
                 ct == ConvertedType::TIME_MILLIS) {
        to = 3;
      } else if (ct == ConvertedType::TIMESTAMP_MICROS ||
                 ct == ConvertedType::TIME_MICROS) {
        to = 6;
      }
      if (to >= 0) {
        bool ts = (has_lt && lt.__isset.TIMESTAMP) ||
          ct == ConvertedType::TIMESTAMP_MILLIS ||
          ct == ConvertedType::TIMESTAMP_MICROS;
        if (prefix != (ts ? "ts" : "tt")) bad_type(col, sel);
        bool utc = has_lt ? lt.TIMESTAMP.isAdjustedToUTC : true;
        if (ts && utc != (col.format.size() > 4)) {
          throw std::runtime_error(
            utc ? "the Parquet type is in UTC, but the data has no time zone"
                : "the data has a time zone, but the Parquet type does not"
          );
        }
        from = unit_digits(col.format[2]);
        how = from == to && same_width() ? COPY : RESCALE;
        return;
      }
      if ((has_lt && lt.__isset.DATE) || ct == ConvertedType::DATE) {
        if (col.format != "tdD") bad_type(col, sel);
        how = COPY;
        return;
      }
      // integer, or no logical type
      int lbits = bits;
      bool is_signed = true;
      if (has_lt && lt.__isset.INTEGER) {
        lbits = lt.INTEGER.bitWidth;
        is_signed = lt.INTEGER.isSigned;
      } else if (ct >= ConvertedType::UINT_8 && ct <= ConvertedType::UINT_64) {
        lbits = 8 << (ct - ConvertedType::UINT_8);
        is_signed = false;
      } else if (ct >= ConvertedType::INT_8 && ct <= ConvertedType::INT_64) {
        lbits = 8 << (ct - ConvertedType::INT_8);
      } else if (has_lt) {
        bad_type(col, sel);
      }
      min = is_signed ? -((int128) 1 << (lbits - 1)) : (int128) 0;
      max = ((int128) 1 << (is_signed ? lbits - 1 : lbits)) - 1;
      if (is_int || (prefix == "tD" && !has_lt && ct < 0)) {
        bool same = lbits == bits && same_width() &&
          (strchr("CSIL", c) == nullptr) == is_signed;
        how = same ? COPY : INT;
      } else if (is_float) {
        how = FLOAT_TO_INT;
      } else {
        bad_type(col, sel);
      }
      return;
    }

    case Type::INT96:
      if (prefix != "ts") bad_type(col, sel);
      from = unit_digits(col.format[2]);
      how = INT96;
      return;

    case Type::FLOAT:
    case Type::DOUBLE:
      if (!is_int && !is_float) bad_type(col, sel);
      how = is_float && same_width() ? COPY : is_int ? INT_TO_FLOAT : FLOAT;
      return;

    case Type::FIXED_LEN_BYTE_ARRAY:
      if (has_lt && lt.__isset.FLOAT16) {
        if (!is_float || leaf.width != 2) bad_type(col, sel);
        how = HALF;
      } else if (c == 'w' && same_width()) {
        how = COPY;
      } else if ((c == 'Z' || c == 'U') && !has_lt) {
        how = FIXED;
      } else {
        bad_type(col, sel);
      }
      return;

    default:
      bad_type(col, sel);
    }
  }

  void convert(int64_t i) {
    switch (how) {
    case COPY: {
      const uint8_t *p = col.fixed_at(i, leaf.width);
      leaf.data.insert(leaf.data.end(), p, p + leaf.width);
      break;
    }
    case BOOL:
      leaf.data.push_back(col.bool_at(i));
      break;
    case INT:
      put_int(leaf, int_at(col, i), min, max);
      break;
    case RESCALE:
      put_int(leaf, rescale(int_at(col, i), from, to), min, max);
      break;
    case FLOAT_TO_INT: {
      double d = float_at(col, i);
      if (!(std::fabs(d) < 1e30) || d != std::trunc(d)) {
        bad_value("number is not an integer");
      }
      put_int(leaf, int128_from_double(d), min, max);
      break;
    }
    case INT_TO_FLOAT: {
      int128 v = int_at(col, i);       // it is at most 64 bits
      put_float(v < 0 ? (double) (int64_t) v : (double) (uint64_t) v);
      break;
    }
    case FLOAT:
      put_float(float_at(col, i));
      break;
    case HALF:
      put(leaf.data, to_half(float_at(col, i)));
      break;
    case INT96: {
      const int128 day = (int128) 86400 * 1000000000;
      int128 nanos = rescale(int_at(col, i), from, 9);
      int128 days = floor_div(nanos, day);
      int128 julian = days + 2440588;
      if (julian < 0 || julian > UINT32_MAX) bad_value("timestamp");
      put(leaf.data, (int64_t) (nanos - days * day));
      put(leaf.data, (uint32_t) julian);
      break;
    }
    case FIXED: {
      string_view s = col.bytes_at(i);
      if (s.size() != (size_t) leaf.width) bad_value("wrong length");
      leaf.data.insert(leaf.data.end(), s.begin(), s.end());
      break;
    }
    case REVERSE: {
      const uint8_t *p = col.fixed_at(i, 32);
      for (int k = 31; k >= 0; k--) leaf.data.push_back(p[k]);
      break;
    }
    case DECIMAL: {
      int128 v = decimal_at(col, i, precision, scale, sel);
      if (sel.type == Type::INT32 || sel.type == Type::INT64) {
        int128 lim = (int128) 1 << (leaf.width * 8 - 1);
        put_int(leaf, v, -lim, lim - 1);
        break;
      }
      // big endian
      int width = leaf.width > 0 ? leaf.width : 16;
      if (width < 16) {
        int128 lim = (int128) 1 << (width * 8 - 1);
        if (v < -lim || v >= lim) bad_value("decimal");
      }
      string out(width, v < 0 ? '\xff' : '\0');
      for (int k = 0; k < std::min(width, 16); k++) {
        out[width - 1 - k] = (char) (v >> (8 * k));
      }
      if (leaf.width > 0) {
        leaf.data.insert(leaf.data.end(), out.begin(), out.end());
      } else {
        leaf.owned.push_back(out);
      }
      break;
    }
    }
  }

private:
  bool same_width() const { return format_width(col.format) == leaf.width; }
  void put_float(double v) {
    if (leaf.width == 4) {
      put(leaf.data, (float) v);
    } else {
      put(leaf.data, v);
    }
  }

  const Column &col;
  const parquet::SchemaElement &sel;
  Leaf &leaf;
  char c;
  enum { COPY, BOOL, INT, RESCALE, FLOAT_TO_INT, INT_TO_FLOAT, FLOAT, HALF,
         INT96, FIXED, REVERSE, DECIMAL } how;
  int128 min = 0, max = 0;
  int from = 0, to = 0, precision = 0, scale = 0;
};

static int leaf_width(const parquet::SchemaElement &sel) {
  switch (sel.type) {
  case Type::BOOLEAN: return 1;
  case Type::INT32: case Type::FLOAT: return 4;
  case Type::INT64: case Type::DOUBLE: return 8;
  case Type::INT96: return 12;
  case Type::FIXED_LEN_BYTE_ARRAY:
    if (sel.type_length < 1) {
      throw std::runtime_error("invalid type length in schema");
    }
    return sel.type_length;
  default: return 0;
  }
}

static bool is_string_type(const parquet::SchemaElement &sel) {
  return arrow_type(sel).format == "U";
}

static void convert_leaf(const ColumnPtr &col,
                         const parquet::SchemaElement &sel, Leaf &leaf) {
  leaf.type = sel.type;
  leaf.width = leaf_width(sel);
  leaf.length = col->length;
  if (col->null_count() > 0) {
    leaf.valid.resize(col->length);
    for (int64_t i = 0; i < col->length; i++) leaf.valid[i] = col->is_valid(i);
  }

  if (!col->dictionary && col->null_count() == col->length) {
    // Without any values we do not know the real type, so anything is fine
    leaf.data.resize((size_t) col->length * leaf.width);
    leaf.owned.resize(leaf.width > 0 ? 0 : col->length);
    return;
  }

  const char c = col->format[0];
  if (col->dictionary) {
    if (sel.type != Type::BYTE_ARRAY || !is_string_type(sel)) {
      bad_type(*col->dictionary, sel);
    }
    leaf.categorical = true;
    leaf.strings = col->dictionary;
    leaf.codes.resize(col->length);
    for (int64_t i = 0; i < col->length; i++) {
      memcpy(&leaf.codes[i], col->fixed_at(i, 4), 4);
    }
    return;
  }
  if (sel.type == Type::BYTE_ARRAY && (c == 'U' || c == 'Z')) {
    // strings can be written as binary, but not the other way
    if (arrow_type(sel).conv != Conv::BYTES ||
        (c == 'Z' && is_string_type(sel))) {
      bad_type(*col, sel);
    }
    leaf.strings = col;
    return;
  }

  Converter conv(*col, sel, leaf);
  leaf.data.reserve((size_t) col->length * leaf.width);
  for (int64_t i = 0; i < col->length; i++) {
    if (leaf.is_valid(i)) {
      conv.convert(i);
    } else if (leaf.width > 0) {
      leaf.data.resize(leaf.data.size() + leaf.width);
    } else {
      leaf.owned.emplace_back();
    }
  }
}

static Leaf convert_column(const WriteColumn &wc) {
  ColumnPtr ptr = wc.column;
  if (wc.elements.size() == 3 && ptr->format != "+L" &&
      ptr->null_count() == ptr->length) {
    // no values, so this can be a list column as well
    ColumnBuilder lists("+L");
    lists.child.reset(new ColumnBuilder("b"));
    for (int64_t i = 0; i < ptr->length; i++) lists.append_null();
    ptr = lists.finish();
  }
  const Column &col = *ptr;
  const bool list = col.format == "+L";
  Leaf leaf;
  try {
    if (list != (wc.elements.size() == 3)) {
      throw std::runtime_error(
        list ? "a list column needs a LIST type"
             : "only list columns can be written as LIST"
      );
    }
    if (!list) {
      convert_leaf(ptr, wc.elements[0], leaf);
      if (wc.elements[0].repetition_type ==
            parquet::FieldRepetitionType::REQUIRED && !leaf.valid.empty()) {
        throw std::runtime_error("the column is REQUIRED, but it has "
                                 "missing values");
      }
      return leaf;
    }
    using parquet::FieldRepetitionType;
    if (wc.elements[0].repetition_type != FieldRepetitionType::OPTIONAL ||
        wc.elements[1].repetition_type != FieldRepetitionType::REPEATED ||
        wc.elements[2].repetition_type != FieldRepetitionType::OPTIONAL) {
      throw std::runtime_error(
        "only OPTIONAL lists with OPTIONAL elements can be written"
      );
    }
    leaf.list = true;
    leaf.offsets.push_back(0);
    Column elts = *col.child;
    for (int64_t i = 0; i < col.length; i++) {
      int64_t a = (*col.offsets)[col.offset + i];
      int64_t b = (*col.offsets)[col.offset + i + 1];
      // ColumnBuilder makes sure that missing lists do not have elements
      leaf.list_valid.push_back(col.is_valid(i));
      leaf.offsets.push_back(leaf.offsets.back() + b - a);
    }
    if (col.length > 0) {
      elts.offset += (*col.offsets)[col.offset];
    }
    elts.length = leaf.offsets.back();
    convert_leaf(std::make_shared<Column>(elts), wc.elements[2], leaf);
    return leaf;
  } catch (const std::runtime_error &e) {
    throw std::runtime_error(
      "Cannot write column '" + wc.name + "': " + e.what()
    );
  }
}

// ------------------------------------------------------------------------
// Writer

class TableWriter : public nanoparquet::ParquetOutFile {
public:
  TableWriter(const string &path, const vector<Leaf> &leaves,
              int64_t num_rows, const WriteOptions &options,
              vector<int64_t> &starts)
    : ParquetOutFile(path, options.codec, options.compression_level, starts),
      leaves(leaves), num_rows(num_rows), options(options), dicts(leaves.size()) {
    data_page_version = options.data_page_version;
  }
  TableWriter(std::ostream &stream, const vector<Leaf> &leaves,
              int64_t num_rows, const WriteOptions &options,
              vector<int64_t> &starts)
    : ParquetOutFile(stream, options.codec, options.compression_level, starts),
      leaves(leaves), num_rows(num_rows), options(options), dicts(leaves.size()) {
    data_page_version = options.data_page_version;
  }

  void add_columns(const vector<WriteColumn> &columns);

  void write_row_group(uint32_t) override { }

#define WRITE_FIXED(name)                                                    \
  void name(std::ostream &file, uint32_t idx, uint32_t, uint32_t,            \
            uint64_t from, uint64_t until, parquet::SchemaElement &)         \
    override {                                                               \
    write_fixed(file, idx, from, until);                                     \
  }
  WRITE_FIXED(write_int32)
  WRITE_FIXED(write_int64)
  WRITE_FIXED(write_int96)
  WRITE_FIXED(write_float)
  WRITE_FIXED(write_double)
  WRITE_FIXED(write_fixed_len_byte_array)
#undef WRITE_FIXED

  void write_byte_array(std::ostream &file, uint32_t idx, uint32_t, uint32_t,
                        uint64_t from, uint64_t until,
                        parquet::SchemaElement &) override;

  void write_boolean_as_bitpacked(std::ostream &file, uint32_t idx, uint32_t,
                                  uint32_t, uint64_t from,
                                  uint64_t until) override {
    write_bits(file, idx, from, until);
  }
  void write_present_boolean_as_bitpacked(std::ostream &file, uint32_t idx,
                                          uint32_t, uint64_t from,
                                          uint64_t until) override {
    write_bits(file, idx, from, until);
  }
  void write_boolean_as_int(std::ostream &file, uint32_t idx, uint32_t,
                            uint32_t, uint64_t from,
                            uint64_t until) override {
    write_bools_as_int(file, idx, from, until);
  }
  void write_present_boolean_as_int(std::ostream &file, uint32_t idx,
                                    uint32_t, uint64_t from,
                                    uint64_t until) override {
    write_bools_as_int(file, idx, from, until);
  }

  uint32_t get_num_levels(uint32_t idx, uint64_t from, uint64_t until,
                          nanoparquet::SchemaElementEx &) override;
  nanoparquet::DefLevelsResult write_definition_levels(
    std::ostream &def_file, std::ostream &rep_file, uint32_t idx,
    uint64_t from, uint64_t until, nanoparquet::SchemaElementEx &) override;

  uint32_t get_size_byte_array(uint32_t idx, uint32_t, uint64_t from,
                               uint64_t until) override;
  uint32_t get_num_values_dictionary(uint32_t idx, parquet::SchemaElement &,
                                     int64_t from, int64_t until) override;
  uint32_t get_size_dictionary(uint32_t idx, parquet::SchemaElement &,
                               int64_t from, int64_t until) override;
  void write_dictionary(std::ostream &file, uint32_t idx,
                        parquet::SchemaElement &, int64_t from,
                        int64_t until) override;
  void write_dictionary_indices(std::ostream &file, uint32_t idx,
                                int64_t rg_from, int64_t rg_until,
                                uint64_t page_from,
                                uint64_t page_until) override;

  bool get_group_minmax_values(uint32_t idx, uint32_t group,
                               parquet::SchemaElement &sel,
                               string &min_value, string &max_value) override;

private:
  // Dictionary of a row group
  struct Dict {
    int64_t from = -1;
    vector<string_view> values;
    vector<uint32_t> indices;          // for all elements of the row group
  };

  // Positions of the elements of some rows
  std::pair<int64_t, int64_t> range(uint32_t idx, int64_t from,
                                    int64_t until) const {
    const Leaf &leaf = leaves[idx];
    if (!leaf.list) return { from, until };
    return { leaf.offsets[from], leaf.offsets[until] };
  }
  template <typename F>
  void each(uint32_t idx, int64_t from, int64_t until, F fun) const {
    const Leaf &leaf = leaves[idx];
    auto r = range(idx, from, until);
    for (int64_t i = r.first; i < r.second; i++) {
      if (leaf.is_valid(i)) fun(i);
    }
  }
  void write_fixed(std::ostream &file, uint32_t idx, int64_t from,
                   int64_t until);
  void write_bits(std::ostream &file, uint32_t idx, int64_t from,
                  int64_t until);
  void write_bools_as_int(std::ostream &file, uint32_t idx, int64_t from,
                          int64_t until);
  const Dict &get_dict(uint32_t idx, int64_t from, int64_t until);

  const vector<Leaf> &leaves;
  int64_t num_rows;
  const WriteOptions &options;
  vector<Dict> dicts;
};

void TableWriter::write_fixed(std::ostream &file, uint32_t idx, int64_t from,
                              int64_t until) {
  const Leaf &leaf = leaves[idx];
  if (leaf.valid.empty()) {
    auto r = range(idx, from, until);
    file.write(
      (const char*) leaf.data.data() + r.first * leaf.width,
      (r.second - r.first) * leaf.width
    );
  } else {
    each(idx, from, until, [&](int64_t i) {
      file.write((const char*) leaf.data.data() + i * leaf.width, leaf.width);
    });
  }
}

static void write_string(std::ostream &file, string_view s) {
  uint32_t size = s.size();
  file.write((const char*) &size, 4);
  file.write(s.data(), size);
}

void TableWriter::write_byte_array(std::ostream &file, uint32_t idx, uint32_t,
                                   uint32_t, uint64_t from, uint64_t until,
                                   parquet::SchemaElement &) {
  const Leaf &leaf = leaves[idx];
  each(idx, from, until, [&](int64_t i) { write_string(file, leaf.value(i)); });
}

void TableWriter::write_bits(std::ostream &file, uint32_t idx, int64_t from,
                             int64_t until) {
  BitBuilder bits;
  const Leaf &leaf = leaves[idx];
  each(idx, from, until, [&](int64_t i) { bits.push(leaf.data[i]); });
  file.write((const char*) bits.bytes.data(), bits.bytes.size());
}

void TableWriter::write_bools_as_int(std::ostream &file, uint32_t idx,
                                     int64_t from, int64_t until) {
  const Leaf &leaf = leaves[idx];
  each(idx, from, until, [&](int64_t i) {
    int32_t v = leaf.data[i];
    file.write((const char*) &v, 4);
  });
}

uint32_t TableWriter::get_num_levels(uint32_t idx, uint64_t from,
                                     uint64_t until,
                                     nanoparquet::SchemaElementEx &) {
  const Leaf &leaf = leaves[idx];
  if (!leaf.list) return until - from;
  // empty and missing lists also have a level
  int64_t n = 0;
  for (uint64_t i = from; i < until; i++) {
    n += std::max(leaf.offsets[i + 1] - leaf.offsets[i], (int64_t) 1);
  }
  return n;
}

nanoparquet::DefLevelsResult TableWriter::write_definition_levels(
  std::ostream &def_file, std::ostream &rep_file, uint32_t idx, uint64_t from,
  uint64_t until, nanoparquet::SchemaElementEx &) {

  const Leaf &leaf = leaves[idx];
  vector<int32_t> def, rep;
  uint32_t present = 0;
  if (!leaf.list) {
    for (uint64_t i = from; i < until; i++) {
      def.push_back(leaf.is_valid(i));
      present += def.back();
    }
  } else {
    // 0: missing list, 1: empty list, 2: missing element, 3: element
    for (uint64_t i = from; i < until; i++) {
      int64_t a = leaf.offsets[i], b = leaf.offsets[i + 1];
      if (a == b) {
        def.push_back(leaf.list_valid[i] ? 1 : 0);
        rep.push_back(0);
      }
      for (int64_t j = a; j < b; j++) {
        bool ok = leaf.is_valid(j);
        def.push_back(ok ? 3 : 2);
        rep.push_back(j > a);
        present += ok;
      }
    }
    rep_file.write((const char*) rep.data(), rep.size() * 4);
  }
  def_file.write((const char*) def.data(), def.size() * 4);
  return { present, (uint32_t) def.size() };
}

uint32_t TableWriter::get_size_byte_array(uint32_t idx, uint32_t,
                                          uint64_t from, uint64_t until) {
  // check_sizes() makes sure that this does not overflow
  const Leaf &leaf = leaves[idx];
  uint32_t size = 0;
  each(idx, from, until, [&](int64_t i) { size += 4 + leaf.value(i).size(); });
  return size;
}

const TableWriter::Dict &TableWriter::get_dict(uint32_t idx, int64_t from,
                                               int64_t until) {
  Dict &dict = dicts[idx];
  if (dict.from == from) return dict;
  const Leaf &leaf = leaves[idx];
  auto r = range(idx, from, until);
  dict.from = from;
  dict.values.clear();
  dict.indices.assign(r.second - r.first, 0);
  std::unordered_map<string_view, uint32_t> map;
  each(idx, from, until, [&](int64_t i) {
    auto res = map.emplace(leaf.value(i), (uint32_t) map.size());
    if (res.second) dict.values.push_back(res.first->first);
    dict.indices[i - r.first] = res.first->second;
  });
  return dict;
}

uint32_t TableWriter::get_num_values_dictionary(uint32_t idx,
                                                parquet::SchemaElement &,
                                                int64_t from, int64_t until) {
  const Leaf &leaf = leaves[idx];
  if (leaf.type == Type::BOOLEAN) return 2;    // RLE, only to estimate the size
  // for categorical columns write all categories, to keep their order
  if (leaf.categorical) return leaf.strings->length;
  return get_dict(idx, from, until).values.size();
}

uint32_t TableWriter::get_size_dictionary(uint32_t idx,
                                          parquet::SchemaElement &,
                                          int64_t from, int64_t until) {
  const Leaf &leaf = leaves[idx];
  uint32_t size = 0;
  if (leaf.categorical) {
    for (int64_t i = 0; i < leaf.strings->length; i++) {
      size += 4 + leaf.category(i).size();
    }
  } else {
    for (auto &v : get_dict(idx, from, until).values) {
      size += (leaf.width > 0 ? 0 : 4) + v.size();
    }
  }
  return size;
}

void TableWriter::write_dictionary(std::ostream &file, uint32_t idx,
                                   parquet::SchemaElement &, int64_t from,
                                   int64_t until) {
  const Leaf &leaf = leaves[idx];
  if (leaf.categorical) {
    for (int64_t i = 0; i < leaf.strings->length; i++) {
      write_string(file, leaf.category(i));
    }
    return;
  }
  for (auto &v : get_dict(idx, from, until).values) {
    if (leaf.width > 0) {
      file.write(v.data(), v.size());
    } else {
      write_string(file, v);
    }
  }
}

void TableWriter::write_dictionary_indices(std::ostream &file, uint32_t idx,
                                           int64_t rg_from, int64_t rg_until,
                                           uint64_t page_from,
                                           uint64_t page_until) {
  const Leaf &leaf = leaves[idx];
  if (leaf.categorical) {
    each(idx, page_from, page_until, [&](int64_t i) {
      file.write((const char*) &leaf.codes[i], 4);
    });
  } else {
    const Dict &dict = get_dict(idx, rg_from, rg_until);
    int64_t first = range(idx, rg_from, rg_until).first;
    each(idx, page_from, page_until, [&](int64_t i) {
      file.write((const char*) &dict.indices[i - first], 4);
    });
  }
}

// ------------------------------------------------------------------------
// Statistics

template <typename T>
static bool minmax_fixed(const Leaf &leaf, int64_t from, int64_t until,
                         string &min_value, string &max_value) {
  bool any = false;
  T min{}, max{};
  for (int64_t i = from; i < until; i++) {
    if (!leaf.is_valid(i)) continue;
    T v;
    memcpy(&v, leaf.data.data() + i * sizeof(T), sizeof(T));
    if (v != v) continue;                                   // NaN
    if (!any || v < min) min = v;
    if (!any || v > max) max = v;
    any = true;
  }
  if (!any) return false;
  if (std::is_floating_point<T>::value) {
    // required by the Parquet specification
    if (min == 0) min = (T) -0.0;
    if (max == 0) max = (T) 0.0;
  }
  min_value.assign((const char*) &min, sizeof(T));
  max_value.assign((const char*) &max, sizeof(T));
  return true;
}

bool TableWriter::get_group_minmax_values(uint32_t idx, uint32_t group,
                                          parquet::SchemaElement &sel,
                                          string &min_value,
                                          string &max_value) {
  const Leaf &leaf = leaves[idx];
  if (!options.write_minmax_values || leaf.list) return false;
  const vector<int64_t> &starts = options.row_group_starts;
  int64_t from = starts[group];
  int64_t until = group + 1 < starts.size() ? starts[group + 1] : num_rows;
  ArrowType type = arrow_type(sel);
  if (type.conv != Conv::COPY && type.conv != Conv::NARROW &&
      type.conv != Conv::BOOL && type.format != "U") {
    return false;
  }
  const bool is_unsigned = strchr("CSIL", type.format[0]) != nullptr;

  switch (leaf.type) {
  case Type::BOOLEAN:
    return minmax_fixed<uint8_t>(leaf, from, until, min_value, max_value);
  case Type::INT32:
    return is_unsigned ?
      minmax_fixed<uint32_t>(leaf, from, until, min_value, max_value) :
      minmax_fixed<int32_t>(leaf, from, until, min_value, max_value);
  case Type::INT64:
    return is_unsigned ?
      minmax_fixed<uint64_t>(leaf, from, until, min_value, max_value) :
      minmax_fixed<int64_t>(leaf, from, until, min_value, max_value);
  case Type::FLOAT:
    return minmax_fixed<float>(leaf, from, until, min_value, max_value);
  case Type::DOUBLE:
    return minmax_fixed<double>(leaf, from, until, min_value, max_value);
  case Type::BYTE_ARRAY: {
    bool any = false;
    string_view min, max;
    each(idx, from, until, [&](int64_t i) {
      string_view v = leaf.value(i);           // compares unsigned bytes
      if (!any || v < min) min = v;
      if (!any || v > max) max = v;
      any = true;
    });
    // do not put very long strings into the footer
    if (!any || min.size() > 1024 || max.size() > 1024) return false;
    min_value = string(min);
    max_value = string(max);
    return true;
  }
  default:
    return false;
  }
}

// ------------------------------------------------------------------------
// Encodings

// Same rules as in the R package: use a dictionary if less than a third of
// the first 10,000 values are unique, and RLE for booleans if they have
// long runs.
static parquet::Encoding::type default_encoding(const Leaf &leaf) {
  using parquet::Encoding;
  if (leaf.categorical) return Encoding::RLE_DICTIONARY;
  int64_t n = std::min(leaf.length, (int64_t) 10000);
  if (leaf.type == Type::BOOLEAN) {
    int64_t runs = 0;
    for (int64_t i = 0; i < n; i++) {
      runs += i == 0 || leaf.data[i] != leaf.data[i - 1] ||
        leaf.is_valid(i) != leaf.is_valid(i - 1);
    }
    return runs > 0 && n / runs >= 15 ? Encoding::RLE : Encoding::PLAIN;
  }
  std::unordered_map<string_view, bool> unique;
  int64_t present = 0;
  for (int64_t i = 0; i < n; i++) {
    if (!leaf.is_valid(i)) continue;
    present++;
    unique.emplace(leaf.value(i), true);
  }
  return (int64_t) unique.size() < present / 3 ? Encoding::RLE_DICTIONARY
                                               : Encoding::PLAIN;
}

static parquet::Encoding::type choose_encoding(const WriteColumn &wc,
                                               const Leaf &leaf) {
  using parquet::Encoding;
  if (!wc.encoding) return default_encoding(leaf);
  Encoding::type enc = *wc.encoding;
  if (enc == Encoding::PLAIN_DICTIONARY) enc = Encoding::RLE_DICTIONARY;
  bool ok = enc == Encoding::PLAIN ||
    enc == (leaf.type == Type::BOOLEAN ? Encoding::RLE
                                       : Encoding::RLE_DICTIONARY);
  if (!ok) {
    std::ostringstream ss;
    ss << "Cannot write column '" << wc.name << "': encoding " << enc
       << " is not supported for type " << leaf.type;
    throw std::runtime_error(ss.str());
  }
  return enc;
}

void TableWriter::add_columns(const vector<WriteColumn> &columns) {
  for (size_t i = 0; i < columns.size(); i++) {
    nanoparquet::SchemaElementEx sel;
    sel.elements = columns[i].elements;
    schema_add_column(sel, choose_encoding(columns[i], leaves[i]));
  }
}

// ------------------------------------------------------------------------

// Parquet pages are at most 2GB, and the shared code uses 32 bit sizes
// within a row group
static void check_sizes(const vector<WriteColumn> &columns,
                        const vector<Leaf> &leaves, int64_t num_rows,
                        const vector<int64_t> &starts) {
  if (num_rows > UINT32_MAX) {
    throw std::runtime_error("Cannot write more than 4,294,967,295 rows");
  }
  for (size_t g = 0; g < starts.size(); g++) {
    int64_t from = starts[g];
    int64_t until = g + 1 < starts.size() ? starts[g + 1] : num_rows;
    if (until - from > 100000000) {
      throw std::runtime_error(
        "Cannot write more than 100,000,000 rows in a row group, use more "
        "row groups"
      );
    }
    for (size_t c = 0; c < leaves.size(); c++) {
      const Leaf &leaf = leaves[c];
      if (leaf.list) {
        from = leaf.offsets[starts[g]];
        until = leaf.offsets[g + 1 < starts.size() ? starts[g + 1] : num_rows];
      }
      int64_t size = 0;
      if (leaf.width > 0) {
        size = (until - from) * std::max(leaf.width, 4);
      } else {
        for (int64_t i = from; i < until; i++) {
          size += 4 + (leaf.is_valid(i) ? leaf.value(i).size() : 0);
        }
        for (int64_t i = 0; leaf.categorical && i < leaf.strings->length; i++) {
          size += 4 + leaf.category(i).size();
        }
      }
      if (size > INT32_MAX) {
        throw std::runtime_error(
          "Cannot write column '" + columns[c].name + "': more than 2GB data "
          "in a row group, use more row groups"
        );
      }
      from = starts[g];
      until = g + 1 < starts.size() ? starts[g + 1] : num_rows;
    }
  }
}

static vector<Leaf> convert_columns(const vector<WriteColumn> &columns,
                                    int64_t num_rows,
                                    const WriteOptions &options) {
  vector<Leaf> leaves;
  for (auto &wc : columns) {
    if (wc.column->length != num_rows) {
      throw std::runtime_error("Columns must have the same length");
    }
    leaves.push_back(convert_column(wc));
    choose_encoding(wc, leaves.back());             // to check it early
  }
  check_sizes(columns, leaves, num_rows, options.row_group_starts);
  return leaves;
}

string write_table(const std::optional<string> &path,
                   const vector<WriteColumn> &columns, int64_t num_rows,
                   const WriteOptions &options) {
  vector<Leaf> leaves = convert_columns(columns, num_rows, options);
  vector<int64_t> starts = options.row_group_starts;
  vector<parquet::KeyValue> metadata = options.metadata;
  auto write = [&](TableWriter &writer) {
    writer.set_num_rows(num_rows);
    writer.add_columns(columns);
    writer.set_key_value_metadata(metadata);
    writer.write();
  };
  if (path) {
    TableWriter writer(*path, leaves, num_rows, options, starts);
    write(writer);
    return "";
  }
  std::ostringstream out;
  TableWriter writer(out, leaves, num_rows, options, starts);
  write(writer);
  return out.str();
}

static std::fstream open_at_end(const string &path) {
  std::fstream file(
    native_path(path), std::ios::in | std::ios::out | std::ios::binary | std::ios::ate
  );
  if (file.fail()) {
    throw std::runtime_error("Cannot open file for writing at '" + path + "'");
  }
  return file;
}

void append_table(const string &path, const vector<WriteColumn> &columns,
                  int64_t num_rows, const WriteOptions &options) {
  vector<Leaf> leaves = convert_columns(columns, num_rows, options);
  vector<int64_t> starts = options.row_group_starts;
  parquet::FileMetaData fmd = MetadataReader(path).file_meta_data_;
  int64_t total = fmd.num_rows + num_rows;
  if (fmd.num_rows < 0 || total > UINT32_MAX) {
    throw std::runtime_error("Cannot write more than 4,294,967,295 rows");
  }

  std::fstream file = open_at_end(path);
  TableWriter writer(file, leaves, num_rows, options, starts);
  writer.set_num_rows(num_rows, total);
  writer.add_columns(columns);
  writer.set_row_groups(fmd.row_groups);
  writer.set_key_value_metadata(fmd.key_value_metadata);
  writer.append();
}

void write_key_value_metadata(const string &path,
                              const vector<parquet::KeyValue> &metadata) {
  using namespace apache::thrift::transport;
  using namespace apache::thrift::protocol;
  parquet::FileMetaData fmd = MetadataReader(path).file_meta_data_;
  fmd.__set_key_value_metadata(metadata);

  std::shared_ptr<TMemoryBuffer> buffer(new TMemoryBuffer());
  TCompactProtocolFactoryT<TMemoryBuffer> factory;
  std::shared_ptr<TProtocol> proto = factory.getProtocol(buffer);
  fmd.write(proto.get());
  uint8_t *data;
  uint32_t size;
  buffer->getBuffer(&data, &size);

  std::fstream file = open_at_end(path);
  file.write((const char*) data, size);
  file.write((const char*) &size, 4);
  file.write("PAR1", 4);
  file.close();
  if (file.fail()) {
    throw std::runtime_error("Failed to write file at '" + path + "'");
  }
}
