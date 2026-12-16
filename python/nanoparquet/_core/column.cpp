#include "column.h"

#include <algorithm>

using std::string;
using std::string_view;
using std::vector;

static bool starts_with(const string &s, const char *prefix) {
  return s.compare(0, strlen(prefix), prefix) == 0;
}

int format_width(const string &f) {
  switch (f[0]) {
  case 'c': case 'C': return 1;
  case 's': case 'S': return 2;
  case 'i': case 'I': case 'f': return 4;
  case 'l': case 'L': case 'g': return 8;
  case 'w': return std::stoi(f.substr(2));
  case 'd': return f.size() > 4 && f.compare(f.size() - 4, 4, ",256") == 0 ? 32 : 16;
  case 't': return f == "tdD" || f == "ttm" ? 4 : 8;
  default: return 0;
  }
}

int64_t Column::null_count() const {
  int64_t n = 0;
  if (validity) {
    for (int64_t i = 0; i < length; i++) n += !is_valid(i);
  }
  return n;
}

// ------------------------------------------------------------------------
// ColumnBuilder

ColumnBuilder::ColumnBuilder(const string &format, bool is_dict)
  : format(is_dict ? "i" : format), width(format_width(this->format)) {
  if (is_dict) {
    dict.reset(new ColumnBuilder("U"));
  } else if (format == "U" || format == "Z" || format == "+L") {
    offsets.push_back(0);
  }
}

void ColumnBuilder::append_null() {
  if (!offsets.empty()) {
    offsets.push_back(offsets.back());
  } else if (format == "b") {
    bits.push(false);
  } else {
    data.resize(data.size() + width);
  }
  validity.push(false);
  nulls++;
}

void ColumnBuilder::append_bytes(const char *value, size_t size) {
  if (dict) {
    append_code(add_category(string_view(value, size)));
    return;
  }
  data.insert(data.end(), value, value + size);
  offsets.push_back(data.size());
  valid();
}

int32_t ColumnBuilder::add_category(string_view value) {
  auto res = codes.emplace(string(value), (int32_t) codes.size());
  if (res.second) dict->append_bytes(value.data(), value.size());
  return res.first->second;
}

ColumnPtr ColumnBuilder::finish() {
  auto col = std::make_shared<Column>();
  col->format = format;
  col->ext = ext;
  col->length = validity.length;
  col->ordered = ordered;
  if (nulls > 0) {
    col->validity =
      std::make_shared<vector<uint8_t>>(std::move(validity.bytes));
  }
  if (!offsets.empty()) {
    col->offsets = std::make_shared<vector<int64_t>>(std::move(offsets));
  }
  col->data = std::make_shared<vector<uint8_t>>(
    std::move(format == "b" ? bits.bytes : data)
  );
  if (child) col->child = child->finish();
  if (dict) col->dictionary = dict->finish();
  return col;
}

// ------------------------------------------------------------------------
// Export

struct SchemaHolder {
  string format, name;
  vector<ArrowSchema> children;
  vector<ArrowSchema*> child_ptrs;
  ArrowSchema dictionary;
};

static void release_schema(ArrowSchema *schema) {
  SchemaHolder *h = (SchemaHolder*) schema->private_data;
  for (auto &c : h->children) {
    if (c.release) c.release(&c);
  }
  if (schema->dictionary && schema->dictionary->release) {
    schema->dictionary->release(schema->dictionary);
  }
  delete h;
  schema->release = nullptr;
}

static SchemaHolder *new_schema(const string &format, const string &name,
                                size_t num_children, ArrowSchema *out) {
  SchemaHolder *h = new SchemaHolder();
  h->format = format;
  h->name = name;
  h->children.resize(num_children);
  for (auto &c : h->children) {
    c.release = nullptr;
    h->child_ptrs.push_back(&c);
  }
  *out = ArrowSchema();
  out->format = h->format.c_str();
  out->name = h->name.c_str();
  out->flags = ARROW_FLAG_NULLABLE;
  out->n_children = num_children;
  out->children = h->child_ptrs.data();
  out->private_data = h;
  out->release = release_schema;
  return h;
}

static void export_schema(const Column &col, const string &name,
                          ArrowSchema *out) {
  SchemaHolder *h = new_schema(col.format, name, col.child ? 1 : 0, out);
  if (col.child) export_schema(*col.child, "item", &h->children[0]);
  if (col.dictionary) {
    export_schema(*col.dictionary, "", &h->dictionary);
    out->dictionary = &h->dictionary;
    if (col.ordered) out->flags |= ARROW_FLAG_DICTIONARY_ORDERED;
  }
}

struct ArrayHolder {
  vector<ColumnPtr> columns;       // keep the memory alive
  vector<const void*> buffers;
  vector<ArrowArray> children;
  vector<ArrowArray*> child_ptrs;
  ArrowArray dictionary;
};

static void release_array(ArrowArray *array) {
  ArrayHolder *h = (ArrayHolder*) array->private_data;
  for (auto &c : h->children) {
    if (c.release) c.release(&c);
  }
  if (array->dictionary && array->dictionary->release) {
    array->dictionary->release(array->dictionary);
  }
  delete h;
  array->release = nullptr;
}

static ArrayHolder *new_array(int64_t length, size_t num_children,
                              ArrowArray *out) {
  ArrayHolder *h = new ArrayHolder();
  h->children.resize(num_children);
  for (auto &c : h->children) {
    c.release = nullptr;
    h->child_ptrs.push_back(&c);
  }
  *out = ArrowArray();
  out->length = length;
  out->n_children = num_children;
  out->children = h->child_ptrs.data();
  out->private_data = h;
  out->release = release_array;
  return h;
}

static void export_array(const ColumnPtr &col, ArrowArray *out) {
  // some consumers do not like null pointers for empty buffers
  static const int64_t empty[2] = { 0, 0 };
  ArrayHolder *h = new_array(col->length, col->child ? 1 : 0, out);
  h->columns.push_back(col);
  out->offset = col->offset;
  out->null_count = col->null_count();
  h->buffers.push_back(col->validity ? col->validity->data() : nullptr);
  if (col->offsets) h->buffers.push_back(col->offsets->data());
  if (!col->child) {
    h->buffers.push_back(
      col->data->empty() ? (const void*) empty : col->data->data()
    );
  }
  out->buffers = h->buffers.data();
  out->n_buffers = h->buffers.size();
  if (col->child) export_array(col->child, &h->children[0]);
  if (col->dictionary) {
    export_array(col->dictionary, &h->dictionary);
    out->dictionary = &h->dictionary;
  }
}

struct StreamHolder {
  Table table;
  bool done = false;
};

static int stream_get_schema(ArrowArrayStream *stream, ArrowSchema *out) {
  const Table &table = ((StreamHolder*) stream->private_data)->table;
  SchemaHolder *h = new_schema("+s", "", table.columns.size(), out);
  for (size_t i = 0; i < table.columns.size(); i++) {
    export_schema(*table.columns[i], table.names[i], &h->children[i]);
  }
  return 0;
}

static int stream_get_next(ArrowArrayStream *stream, ArrowArray *out) {
  StreamHolder *sh = (StreamHolder*) stream->private_data;
  *out = ArrowArray();
  if (sh->done) return 0;
  sh->done = true;
  const Table &table = sh->table;
  ArrayHolder *h = new_array(table.num_rows, table.columns.size(), out);
  h->buffers.push_back(nullptr);
  out->buffers = h->buffers.data();
  out->n_buffers = 1;
  for (size_t i = 0; i < table.columns.size(); i++) {
    export_array(table.columns[i], &h->children[i]);
  }
  return 0;
}

static const char *stream_get_last_error(ArrowArrayStream *) {
  return nullptr;
}

static void stream_release(ArrowArrayStream *stream) {
  delete (StreamHolder*) stream->private_data;
  stream->release = nullptr;
}

void export_stream(const Table &table, ArrowArrayStream *out) {
  StreamHolder *h = new StreamHolder();
  h->table = table;
  out->get_schema = stream_get_schema;
  out->get_next = stream_get_next;
  out->get_last_error = stream_get_last_error;
  out->release = stream_release;
  out->private_data = h;
}

// ------------------------------------------------------------------------
// Import

// The layout we use for an Arrow type
static string canonical_format(const string &f) {
  static const char *same[] = {
    "b", "c", "C", "s", "S", "i", "I", "l", "L", "f", "g", "U", "Z",
    "tdD", "ttm", "ttu", "ttn", "tDs", "tDm", "tDu", "tDn"
  };
  for (auto s : same) {
    if (f == s) return f;
  }
  if (f == "n") return "b";                    // all missing
  if (f == "e") return "f";
  if (f == "u" || f == "vu") return "U";
  if (f == "z" || f == "vz") return "Z";
  if (f == "tdm") return "tdD";
  if (f == "tts") return "ttm";
  if (starts_with(f, "w:") || starts_with(f, "ts")) return f;
  if (starts_with(f, "d:")) {
    // d:P,S or d:P,S,BITS
    size_t c1 = f.find(','), c2 = f.find(',', c1 + 1);
    bool big = c2 != string::npos && f.substr(c2 + 1) == "256";
    return f.substr(0, c2) + (big ? ",256" : "");
  }
  if (f == "+l" || f == "+L" || f == "+vl" || f == "+vL" ||
      starts_with(f, "+w:")) {
    return "+L";
  }
  throw std::runtime_error(
    "Arrow type with format '" + f + "' is not supported"
  );
}

// Metadata is: int32 n, then n times: int32 size, key, int32 size, value
static bool is_uuid(const char *md) {
  if (!md) return false;
  int32_t n, size;
  memcpy(&n, md, 4); md += 4;
  for (int32_t i = 0; i < n; i++) {
    memcpy(&size, md, 4); md += 4;
    string key(md, size); md += size;
    memcpy(&size, md, 4); md += 4;
    string value(md, size); md += size;
    if (key == "ARROW:extension:name" && value == "arrow.uuid") return true;
  }
  return false;
}

static ColumnBuilder make_builder(const ArrowSchema *schema) {
  if (schema->dictionary) {
    string values = canonical_format(schema->dictionary->format);
    if (values != "U") return make_builder(schema->dictionary);
    ColumnBuilder b("i", true);
    b.ordered = schema->flags & ARROW_FLAG_DICTIONARY_ORDERED;
    return b;
  }
  ColumnBuilder b(canonical_format(schema->format));
  if (b.format == "+L") {
    if (schema->children[0]->dictionary) {
      // lists of categories are written as lists of their values
      b.child.reset(
        new ColumnBuilder(make_builder(schema->children[0]->dictionary))
      );
    } else {
      b.child.reset(new ColumnBuilder(make_builder(schema->children[0])));
    }
    if (b.child->format == "+L") {
      throw std::runtime_error("Nested lists are not supported");
    }
  }
  if (is_uuid(schema->metadata)) b.ext = "uuid";
  return b;
}

static bool array_valid(const ArrowArray *a, int64_t i) {
  const uint8_t *bits =
    a->n_buffers > 0 ? (const uint8_t*) a->buffers[0] : nullptr;
  return !bits || Column::bit(bits, i);
}

static int64_t read_index(const ArrowSchema *schema, const ArrowArray *a,
                          int64_t i) {
  const void *d = a->buffers[1];
  switch (schema->format[0]) {
  case 'c': return ((const int8_t*) d)[i];
  case 'C': return ((const uint8_t*) d)[i];
  case 's': return ((const int16_t*) d)[i];
  case 'S': return ((const uint16_t*) d)[i];
  case 'i': return ((const int32_t*) d)[i];
  case 'I': return ((const uint32_t*) d)[i];
  default: return ((const int64_t*) d)[i];
  }
}

// Append elements [from, from + n) of an array. `from` already includes the
// offset of the array.
static void append_array(ColumnBuilder &b, const ArrowSchema *schema,
                         const ArrowArray *a, int64_t from, int64_t n) {
  string f = schema->format;
  int64_t until = from + n;

  if (schema->dictionary) {
    const ArrowArray *d = a->dictionary;
    vector<int32_t> remap;
    if (b.dict) {
      // keep the order of the categories, and also the unused ones
      ColumnBuilder values("U");
      append_array(values, schema->dictionary, d, d->offset, d->length);
      ColumnPtr vals = values.finish();
      for (int64_t i = 0; i < vals->length; i++) {
        remap.push_back(
          vals->is_valid(i) ? b.add_category(vals->bytes_at(i)) : -1
        );
      }
    }
    for (int64_t i = from; i < until; i++) {
      int64_t idx = array_valid(a, i) ? read_index(schema, a, i) : -1;
      if (idx < 0 || (b.dict && remap[idx] < 0)) {
        b.append_null();
      } else if (b.dict) {
        b.append_code(remap[idx]);
      } else {
        append_array(b, schema->dictionary, d, d->offset + idx, 1);
      }
    }
    return;
  }

  if (f == "n") {
    for (int64_t i = from; i < until; i++) b.append_null();
    return;
  }

  const void *b1 = a->n_buffers > 1 ? a->buffers[1] : nullptr;
  const void *b2 = a->n_buffers > 2 ? a->buffers[2] : nullptr;
  int src_width = 0;            // if it needs widening, for decimals
  if (f[0] == 'd') {
    if (f.size() > 3 && f.compare(f.size() - 3, 3, ",32") == 0) src_width = 4;
    if (f.size() > 3 && f.compare(f.size() - 3, 3, ",64") == 0) src_width = 8;
  }
  int64_t fixed_list = starts_with(f, "+w:") ? std::stoll(f.substr(3)) : 0;

  // work out the layout before the loop, to keep the loop fast
  enum { BOOL, BYTES32, BYTES64, VIEW, LIST, HALF, DATE64, SECONDS, DECIMAL,
         FIXED } kind;
  if (f == "b") kind = BOOL;
  else if (f == "u" || f == "z") kind = BYTES32;
  else if (f == "U" || f == "Z") kind = BYTES64;
  else if (f == "vu" || f == "vz") kind = VIEW;
  else if (f[0] == '+') kind = LIST;
  else if (f == "e") kind = HALF;
  else if (f == "tdm") kind = DATE64;
  else if (f == "tts") kind = SECONDS;
  else if (src_width > 0) kind = DECIMAL;
  else kind = FIXED;

  for (int64_t i = from; i < until; i++) {
    if (!array_valid(a, i)) {
      b.append_null();
      continue;
    }
    switch (kind) {
    case BOOL:
      b.append_bool(Column::bit((const uint8_t*) b1, i));
      break;
    case BYTES32: {
      const int32_t *o = (const int32_t*) b1;
      b.append_bytes((const char*) b2 + o[i], o[i + 1] - o[i]);
      break;
    }
    case BYTES64: {
      const int64_t *o = (const int64_t*) b1;
      b.append_bytes((const char*) b2 + o[i], o[i + 1] - o[i]);
      break;
    }
    case VIEW: {
      // 4 byte size, then the string if it is at most 12 bytes, otherwise
      // 4 byte prefix, buffer index and buffer offset
      const char *view = (const char*) b1 + 16 * i;
      int32_t size, buf, off;
      memcpy(&size, view, 4);
      if (size <= 12) {
        b.append_bytes(view + 4, size);
      } else {
        memcpy(&buf, view + 8, 4);
        memcpy(&off, view + 12, 4);
        b.append_bytes((const char*) a->buffers[2 + buf] + off, size);
      }
      break;
    }
    case LIST: {
      int64_t start, size;
      if (f == "+l") {
        start = ((const int32_t*) b1)[i];
        size = ((const int32_t*) b1)[i + 1] - start;
      } else if (f == "+L") {
        start = ((const int64_t*) b1)[i];
        size = ((const int64_t*) b1)[i + 1] - start;
      } else if (f == "+vl") {
        start = ((const int32_t*) b1)[i];
        size = ((const int32_t*) b2)[i];
      } else if (f == "+vL") {
        start = ((const int64_t*) b1)[i];
        size = ((const int64_t*) b2)[i];
      } else {
        start = i * fixed_list;
        size = fixed_list;
      }
      const ArrowArray *ch = a->children[0];
      b.append_list(size);
      append_array(
        *b.child, schema->children[0], ch, ch->offset + start, size
      );
      break;
    }
    case HALF: {
      float v = half_to_float(((const uint16_t*) b1)[i]);
      b.append_fixed(&v);
      break;
    }
    case DATE64: {
      int64_t v = ((const int64_t*) b1)[i], day = 86400000;
      int32_t d = (int32_t) (v / day - (v % day < 0));
      b.append_fixed(&d);
      break;
    }
    case SECONDS: {
      int32_t v = ((const int32_t*) b1)[i] * 1000;
      b.append_fixed(&v);
      break;
    }
    case DECIMAL: {
      int64_t v[2];
      v[0] = src_width == 4 ? ((const int32_t*) b1)[i]
                            : ((const int64_t*) b1)[i];
      v[1] = v[0] < 0 ? -1 : 0;
      b.append_fixed(v);
      break;
    }
    case FIXED:
      b.append_fixed((const uint8_t*) b1 + i * b.width);
      break;
    }
  }
}

float half_to_float(uint16_t h) {
  uint32_t sign = (uint32_t) (h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t man = h & 0x3ff;
  float res;
  if (exp == 0) {                              // zero or subnormal
    res = man / 16777216.0f;                   // man * 2^-24
    return sign ? -res : res;
  }
  uint32_t bits = exp == 31 ? sign | 0x7f800000 | (man << 13)
                            : sign | ((exp + 112) << 23) | (man << 13);
  memcpy(&res, &bits, 4);
  return res;
}

// Releases an Arrow struct at the end of the scope
template <typename T> struct Releaser {
  T value = T();
  ~Releaser() {
    if (value.release) value.release(&value);
  }
};

Table import_stream(ArrowArrayStream *stream) {
  auto check = [&](int status) {
    if (status != 0) {
      const char *msg = stream->get_last_error(stream);
      throw std::runtime_error(
        string("Cannot read Arrow data: ") + (msg ? msg : "unknown error")
      );
    }
  };

  Releaser<ArrowSchema> schema;
  check(stream->get_schema(stream, &schema.value));
  if (string(schema.value.format) != "+s") {
    throw std::runtime_error("Arrow data is not a table");
  }

  Table table;
  vector<ColumnBuilder> builders;
  for (int64_t i = 0; i < schema.value.n_children; i++) {
    const ArrowSchema *cs = schema.value.children[i];
    table.names.push_back(cs->name ? cs->name : "");
    try {
      builders.push_back(make_builder(cs));
    } catch (const std::runtime_error &e) {
      throw std::runtime_error(
        "Column '" + table.names.back() + "': " + e.what()
      );
    }
  }

  while (true) {
    Releaser<ArrowArray> batch;
    check(stream->get_next(stream, &batch.value));
    if (!batch.value.release) break;
    table.num_rows += batch.value.length;
    for (size_t i = 0; i < builders.size(); i++) {
      const ArrowArray *ca = batch.value.children[i];
      append_array(
        builders[i], schema.value.children[i], ca,
        ca->offset + batch.value.offset, batch.value.length
      );
    }
  }

  for (auto &b : builders) table.columns.push_back(b.finish());
  return table;
}
