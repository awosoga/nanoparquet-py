#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "lib/nanoparquet.h"
#include "lib/ParquetReader.h"

#include "column.h"

// How to convert the values of a Parquet column to the Arrow layout
enum class Conv {
  BOOL,               // decoded to uint32_t
  COPY,
  NARROW,             // INT32 -> 8 or 16 bits
  INT96,              // -> timestamp, microseconds
  FLOAT16,            // -> float
  DECIMAL_INT,        // INT32 or INT64 -> 16 bytes
  DECIMAL_BYTES,      // big endian bytes -> 16 or 32 bytes
  BYTES               // strings and binary
};

struct ArrowType {
  std::string format;
  std::string ext;
  Conv conv;
};

// The Arrow type we read a Parquet (leaf) column into
ArrowType arrow_type(const parquet::SchemaElement &sel);

// What we use from the `ARROW:schema` metadata
struct ArrowHint {
  std::string format;                // format string, empty if not supported
  bool dictionary = false;           // string column with a dictionary
  bool ordered = false;
};

// One for each top level column
std::vector<ArrowHint> parse_arrow_schema(const std::string &buf);
std::string encode_arrow_schema(const std::vector<std::string> &names,
                                const std::vector<ArrowHint> &types,
                                const std::vector<bool> &nullable);

// `columns` are indices of top level columns
Table read_table(const std::string &path,
                 const std::optional<std::vector<int>> &columns,
                 const std::vector<ArrowHint> &hints);

// A reader that only parses the footer
class MetadataReader : public nanoparquet::ParquetReader {
public:
  MetadataReader(const std::string &path) : ParquetReader(path) { }
  void alloc_column_chunk(nanoparquet::ColumnChunk &) override { }
  void alloc_dict_page(nanoparquet::DictPage &) override { }
  void alloc_data_page(nanoparquet::DataPage &) override { }
};

struct WriteColumn {
  std::string name;
  ColumnPtr column;
  std::vector<parquet::SchemaElement> elements;   // 1, or 3 for lists
  std::optional<parquet::Encoding::type> encoding;
};

struct WriteOptions {
  parquet::CompressionCodec::type codec;
  int compression_level;
  int data_page_version;
  bool write_minmax_values;
  std::vector<int64_t> row_group_starts;
  std::vector<parquet::KeyValue> metadata;
};

// Writes to a file, or returns the contents if `path` is not set
std::string write_table(const std::optional<std::string> &path,
                        const std::vector<WriteColumn> &columns,
                        int64_t num_rows, const WriteOptions &options);
// These only write after the current end of the file
void append_table(const std::string &path,
                  const std::vector<WriteColumn> &columns, int64_t num_rows,
                  const WriteOptions &options);
void write_key_value_metadata(const std::string &path,
                              const std::vector<parquet::KeyValue> &metadata);
