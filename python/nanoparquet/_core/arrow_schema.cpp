// The `ARROW:schema` entry of the key-value metadata is an Arrow IPC schema
// message. It has the information that Parquet cannot represent. We use it
// for categorical columns, durations and time zones.

#include "core.h"

#include "flatbuffers/Message_generated.h"

using namespace org::apache::arrow::flatbuf;
using std::string;
using std::vector;

static const char *units = "smun";                 // the order of TimeUnit

vector<ArrowHint> parse_arrow_schema(const string &buf) {
  // Optional continuation token (-1), then the size of the message
  size_t start = 4;
  if (buf.size() >= 8 && buf.compare(0, 4, "\xff\xff\xff\xff") == 0) start = 8;
  if (buf.size() < start) throw std::runtime_error("Invalid Arrow schema");
  // flatbuffers need an aligned buffer
  vector<uint64_t> aligned((buf.size() - start + 7) / 8 + 1);
  memcpy(aligned.data(), buf.data() + start, buf.size() - start);
  const uint8_t *msg = (const uint8_t*) aligned.data();

  flatbuffers::Verifier verifier(msg, buf.size() - start, 128);
  if (!verifier.VerifyBuffer<Message>(nullptr)) {
    throw std::runtime_error("Invalid Arrow schema");
  }
  const Schema *schema =
    flatbuffers::GetRoot<Message>(msg)->header_as_Schema();
  if (!schema || !schema->fields()) {
    throw std::runtime_error("Invalid Arrow schema");
  }

  vector<ArrowHint> res;
  for (const Field *field : *schema->fields()) {
    ArrowHint hint;
    if (const Timestamp *ts = field->type_as_Timestamp()) {
      hint.format = string("ts") + units[(int) ts->unit() & 3] + ":" +
        (ts->timezone() ? ts->timezone()->str() : "");
    } else if (const Duration *dur = field->type_as_Duration()) {
      hint.format = string("tD") + units[(int) dur->unit() & 3];
    } else if (field->dictionary()) {
      hint.dictionary = true;
      hint.ordered = field->dictionary()->isOrdered();
    }
    res.push_back(hint);
  }
  return res;
}

static flatbuffers::Offset<Field> encode_field(
  flatbuffers::FlatBufferBuilder &fb, const string &name,
  const ArrowHint &hint, bool nullable) {

  const string &f = hint.format;
  Type type;
  flatbuffers::Offset<void> data;
  vector<flatbuffers::Offset<Field>> children;
  auto set_int = [&](int bits, bool is_signed) {
    type = Type_Int;
    data = CreateInt(fb, bits, is_signed).Union();
  };
  auto unit = [&](char c) {
    return (TimeUnit) (strchr(units, c) - units);
  };

  switch (f[0]) {
  case 'b': type = Type_Bool; data = CreateBool(fb).Union(); break;
  case 'c': set_int(8, true); break;
  case 'C': set_int(8, false); break;
  case 's': set_int(16, true); break;
  case 'S': set_int(16, false); break;
  case 'i': set_int(32, true); break;
  case 'I': set_int(32, false); break;
  case 'l': set_int(64, true); break;
  case 'L': set_int(64, false); break;
  case 'f':
  case 'g':
    type = Type_FloatingPoint;
    data = CreateFloatingPoint(
      fb, f[0] == 'f' ? Precision_SINGLE : Precision_DOUBLE
    ).Union();
    break;
  case 'U': type = Type_Utf8; data = CreateUtf8(fb).Union(); break;
  case 'Z': type = Type_Binary; data = CreateBinary(fb).Union(); break;
  case 'w':
    type = Type_FixedSizeBinary;
    data = CreateFixedSizeBinary(fb, format_width(f)).Union();
    break;
  case 'd': {
    size_t comma = f.find(',');
    type = Type_Decimal;
    data = CreateDecimal(
      fb, std::stoi(f.substr(2)), std::stoi(f.substr(comma + 1)),
      format_width(f) * 8
    ).Union();
    break;
  }
  case '+':
    type = Type_List;
    data = CreateList(fb).Union();
    children.push_back(encode_field(fb, "element", { f.substr(2) }, true));
    break;
  default:
    if (f == "tdD") {
      type = Type_Date;
      data = CreateDate(fb, DateUnit_DAY).Union();
    } else if (f[1] == 't') {
      type = Type_Time;
      data = CreateTime(fb, unit(f[2]), format_width(f) * 8).Union();
    } else if (f[1] == 's') {
      type = Type_Timestamp;
      flatbuffers::Offset<flatbuffers::String> tz;
      if (f.size() > 4) tz = fb.CreateString(f.substr(4));
      data = CreateTimestamp(fb, unit(f[2]), tz).Union();
    } else {
      type = Type_Duration;
      data = CreateDuration(fb, unit(f[2])).Union();
    }
    break;
  }

  flatbuffers::Offset<DictionaryEncoding> dict;
  if (hint.dictionary) {
    dict = CreateDictionaryEncoding(
      fb, 0, CreateInt(fb, 32, true), hint.ordered
    );
  }
  auto fname = fb.CreateString(name);
  auto fchildren = fb.CreateVector(children);
  return CreateField(fb, fname, nullable, type, data, dict, fchildren);
}

string encode_arrow_schema(const vector<string> &names,
                           const vector<ArrowHint> &types,
                           const vector<bool> &nullable) {
  flatbuffers::FlatBufferBuilder fb;
  vector<flatbuffers::Offset<Field>> fields;
  for (size_t i = 0; i < names.size(); i++) {
    fields.push_back(encode_field(fb, names[i], types[i], nullable[i]));
  }
  auto schema = CreateSchema(fb, Endianness_Little, fb.CreateVector(fields));
  fb.Finish(CreateMessage(
    fb, MetadataVersion_V5, MessageHeader_Schema, schema.Union()
  ));
  int32_t header[2] = { -1, (int32_t) fb.GetSize() };
  string res((const char*) header, 8);
  res.append((const char*) fb.GetBufferPointer(), fb.GetSize());
  return res;
}
