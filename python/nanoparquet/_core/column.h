#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arrow_c.h"

// Columns are stored in the Arrow memory layout. `format` is the format
// string of the Arrow C data interface. To keep the rest of the code simple
// only these layouts are used, everything else is converted to them:
//
//   b                   boolean, bitmap
//   c C s S i I l L     (u)int8, 16, 32, 64
//   f g                 float32, float64
//   U Z                 string and binary, with 64 bit offsets
//   w:N                 fixed size binary
//   d:P,S  d:P,S,256    decimal, 16 or 32 bytes, little endian
//   tdD                 date, int32 days
//   ttm ttu ttn         time, int32 (ttm) or int64
//   ts[smun]:TZ         timestamp, int64
//   tD[smun]            duration, int64
//   +L                  list, with 64 bit offsets
//
// A column with a `dictionary` is a categorical column, with format "i" and
// string ("U") dictionary.

// Size of a value in bytes, zero for booleans, strings, binary and lists.
int format_width(const std::string &format);

float half_to_float(uint16_t h);

struct Column {
  std::string format;
  std::string ext;                   // "uuid" for w:16, if it is a UUID
  int64_t length = 0;
  int64_t offset = 0;
  std::shared_ptr<const std::vector<uint8_t>> validity; // null: no nulls
  std::shared_ptr<const std::vector<int64_t>> offsets;
  std::shared_ptr<const std::vector<uint8_t>> data;
  std::shared_ptr<const Column> child;
  std::shared_ptr<const Column> dictionary;
  bool ordered = false;

  static bool bit(const uint8_t *bits, int64_t i) {
    return (bits[i / 8] >> (i % 8)) & 1;
  }
  bool is_valid(int64_t i) const {
    return !validity || bit(validity->data(), offset + i);
  }
  bool bool_at(int64_t i) const { return bit(data->data(), offset + i); }
  std::string_view bytes_at(int64_t i) const {
    int64_t a = (*offsets)[offset + i], b = (*offsets)[offset + i + 1];
    return std::string_view((const char*) data->data() + a, b - a);
  }
  const uint8_t *fixed_at(int64_t i, int width) const {
    return data->data() + (offset + i) * width;
  }
  int64_t null_count() const;
};

typedef std::shared_ptr<const Column> ColumnPtr;

class BitBuilder {
public:
  std::vector<uint8_t> bytes;
  int64_t length = 0;
  void push(bool value) {
    if (length % 8 == 0) bytes.push_back(0);
    if (value) bytes[length / 8] |= (uint8_t) (1 << (length % 8));
    length++;
  }
};

class ColumnBuilder {
public:
  // With `dict` this builds a categorical column, and the values must be
  // added with append_bytes()
  ColumnBuilder(const std::string &format, bool dict = false);

  void append_null();
  void append_bool(bool value) { bits.push(value); valid(); }
  void append_fixed(const void *value) {
    const uint8_t *p = (const uint8_t*) value;
    data.insert(data.end(), p, p + width);
    valid();
  }
  void append_bytes(const char *value, size_t size);
  // For categorical columns, returns the code of a category
  int32_t add_category(std::string_view value);
  void append_code(int32_t code) {
    const uint8_t *p = (const uint8_t*) &code;
    data.insert(data.end(), p, p + 4);
    valid();
  }
  // Starts a new list, the elements must be added to `child`
  void append_list(int64_t size) {
    offsets.push_back(offsets.back() + size);
    valid();
  }
  void extend_list() { offsets.back()++; }

  ColumnPtr finish();

  std::string format;
  std::string ext;
  int width;
  bool ordered = false;
  std::unique_ptr<ColumnBuilder> child;
  std::unique_ptr<ColumnBuilder> dict;

private:
  void valid() { validity.push(true); }

  int64_t nulls = 0;
  BitBuilder validity;
  BitBuilder bits;
  std::vector<uint8_t> data;
  std::vector<int64_t> offsets;
  std::unordered_map<std::string, int32_t> codes;
};

struct Table {
  std::vector<std::string> names;
  std::vector<ColumnPtr> columns;
  int64_t num_rows = 0;
};

// Fills in `out`, the consumer has to call its release callback
void export_stream(const Table &table, ArrowArrayStream *out);
// Reads all batches, the caller has to release the stream
Table import_stream(ArrowArrayStream *stream);
