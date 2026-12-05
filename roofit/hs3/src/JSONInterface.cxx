/*
 * Project: RooFit
 * Authors:
 *   Carsten D. Burgard, DESY/ATLAS, Dec 2021
 *
 * Copyright (c) 2022, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include <RooFit/Detail/JSONInterface.h>

#include "JSONReadRecorder.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <istream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <type_traits>
#include <variant>

// This translation unit implements the JSON values behind a RooFit::Detail::JSONTree, and reads and writes them as
// text. They behave like the values of the nlohmann::json library, which was used before.

namespace RooFit {
namespace Detail {

namespace {

// A JSON value. It owns its children, and is never copied. A map keeps its keys in sorted order, and its children stay
// where they are when keys are added. The children of a sequence move when it grows.
//
// An integer is unsigned if it is a non-negative integer of a parsed document, and signed otherwise.
struct Value {
   using Seq = std::vector<Value>;
   using Map = std::map<std::string, Value>;

   // The alternatives of the variant, in order. The map is behind a pointer, because only std::vector, std::list and
   // std::forward_list may be declared with an element type that is still incomplete.
   enum class Type {
      Null,
      Boolean,
      Integer,
      Unsigned,
      Float,
      String,
      Seq,
      Map
   };
   std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double, std::string, Seq, std::unique_ptr<Map>> data;

   Type type() const { return static_cast<Type>(data.index()); }
   bool is(Type t) const { return type() == t; }
   Seq &seq() { return std::get<Seq>(data); }
   Seq const &seq() const { return std::get<Seq>(data); }
   Map &map() { return *std::get<std::unique_ptr<Map>>(data); }
   Map const &map() const { return *std::get<std::unique_ptr<Map>>(data); }
};

using Type = Value::Type;

Value &valueOf(void *value)
{
   return *static_cast<Value *>(value);
}

const char *typeName(Value const &value)
{
   switch (value.type()) {
   case Type::Null: return "null";
   case Type::Boolean: return "boolean";
   case Type::String: return "string";
   case Type::Seq: return "array";
   case Type::Map: return "object";
   default: return "number";
   }
}

// Reading a value with the wrong type throws an std::runtime_error.
[[noreturn]] void throwTypeError(std::string const &key, const char *expected, Value const &value)
{
   throw std::runtime_error("node \"" + key + "\": expected " + expected + ", but the value is of type " +
                            typeName(value));
}

// The value of a number, converted to T. A boolean can be read as an integer, but not as a floating-point number.
template <class T>
T arithmeticValue(Value const &value, std::string const &key)
{
   return std::visit(
      [&](auto const &x) -> T {
         using U = std::decay_t<decltype(x)>;
         if constexpr (std::is_arithmetic_v<U> && !(std::is_same_v<U, bool> && std::is_floating_point_v<T>)) {
            return static_cast<T>(x);
         } else {
            throwTypeError(key, "a number", value);
         }
      },
      value.data);
}

// Makes a value a map or a sequence. Only a value that has no type yet or is an empty string, which is what
// append_child() creates, can change its type.
void setContainerType(Value &value, Type type, std::string const &key)
{
   if (value.is(type)) {
      return;
   }
   auto const *str = std::get_if<std::string>(&value.data);
   if (!value.is(Type::Null) && !(str && str->empty())) {
      throw std::runtime_error("cannot declare \"" + key + "\" to be of " + (type == Type::Map ? "map" : "seq") +
                               " - type, already of type " + typeName(value));
   }
   if (type == Type::Map) {
      value.data = std::make_unique<Value::Map>();
   } else {
      value.data = Value::Seq{};
   }
}

// The component `key` of a map, which is added as null if it doesn't exist. A null value becomes a map first.
Value &component(Value &value, std::string const &key, std::string const &nodeKey)
{
   if (value.is(Type::Null)) {
      setContainerType(value, Type::Map, nodeKey);
   }
   if (!value.is(Type::Map)) {
      throwTypeError(nodeKey, "a map", value);
   }
   return value.map()[key];
}

Value &element(Value &value, std::size_t pos, std::string const &key)
{
   if (!value.is(Type::Seq)) {
      throwTypeError(key, "a sequence", value);
   }
   if (pos >= value.seq().size()) {
      throw std::runtime_error("node \"" + key + "\": no element " + std::to_string(pos) + " in a sequence of " +
                               std::to_string(value.seq().size()));
   }
   return value.seq()[pos];
}

// The length of the well-formed UTF-8 sequence at the beginning of [pos, end), or zero if there is none.
std::size_t utf8Length(const char *pos, const char *end)
{
   auto byte = [&](std::size_t i) { return static_cast<unsigned char>(pos[i]); };
   std::size_t length = 0;
   unsigned char min = 0x80; // The range of the second byte, which excludes the surrogates and too long encodings.
   unsigned char max = 0xBF;
   if (byte(0) < 0x80) {
      return 1;
   } else if (byte(0) >= 0xC2 && byte(0) <= 0xDF) {
      length = 2;
   } else if (byte(0) >= 0xE0 && byte(0) <= 0xEF) {
      length = 3;
      min = byte(0) == 0xE0 ? 0xA0 : min;
      max = byte(0) == 0xED ? 0x9F : max;
   } else if (byte(0) >= 0xF0 && byte(0) <= 0xF4) {
      length = 4;
      min = byte(0) == 0xF0 ? 0x90 : min;
      max = byte(0) == 0xF4 ? 0x8F : max;
   } else {
      return 0;
   }
   if (static_cast<std::size_t>(end - pos) < length || byte(1) < min || byte(1) > max) {
      return 0;
   }
   for (std::size_t i = 2; i < length; ++i) {
      if (byte(i) < 0x80 || byte(i) > 0xBF) {
         return 0;
      }
   }
   return length;
}

void appendUtf8(std::string &out, std::uint32_t codePoint)
{
   auto append = [&](std::uint32_t byte) { out += static_cast<char>(byte); };
   if (codePoint < 0x80) {
      append(codePoint);
   } else if (codePoint < 0x800) {
      append(0xC0 | (codePoint >> 6));
      append(0x80 | (codePoint & 0x3F));
   } else if (codePoint < 0x10000) {
      append(0xE0 | (codePoint >> 12));
      append(0x80 | ((codePoint >> 6) & 0x3F));
      append(0x80 | (codePoint & 0x3F));
   } else {
      append(0xF0 | (codePoint >> 18));
      append(0x80 | ((codePoint >> 12) & 0x3F));
      append(0x80 | ((codePoint >> 6) & 0x3F));
      append(0x80 | (codePoint & 0x3F));
   }
}

// Reads a JSON document as RFC 8259 defines it: no comments, no trailing commas, nothing but whitespace after the
// value, only valid UTF-8 in strings, and no number too large for a double. A byte order mark at the beginning is
// skipped, and a null character ends the input. Of duplicate keys in a map, the last one counts.
class Parser {
public:
   explicit Parser(std::string const &text) : _begin{text.data()}, _pos{_begin}, _end{_begin + text.size()} {}

   Value parseDocument()
   {
      if (_end - _pos >= 3 && std::memcmp(_pos, "\xEF\xBB\xBF", 3) == 0) {
         _pos += 3;
      }
      Value out = parseValue(0);
      skipWhitespace();
      if (_pos != _end && *_pos != '\0') {
         fail("expected the end of the input, but found " + found());
      }
      return out;
   }

private:
   // Real documents are nested a few levels deep. The limit keeps the recursions of the parser, the writer and the
   // destructor from overflowing the stack, also of a thread with a small stack in a debug build.
   static constexpr int maxDepth = 128;

   Value parseValue(int depth)
   {
      skipWhitespace();
      if (_pos == _end) {
         fail("expected a value, but found " + found());
      }
      switch (*_pos) {
      case '{': return parseMap(depth + 1);
      case '[': return parseSeq(depth + 1);
      case '"': return Value{parseString()};
      case 't': return parseLiteral("true", Value{true});
      case 'f': return parseLiteral("false", Value{false});
      case 'n': return parseLiteral("null", Value{});
      default:
         if (*_pos == '-' || isDigit()) {
            return parseNumber();
         }
         fail("expected a value, but found " + found());
      }
   }

   Value parseMap(int depth)
   {
      checkDepth(depth);
      ++_pos;
      Value out{std::make_unique<Value::Map>()};
      skipWhitespace();
      if (consume('}')) {
         return out;
      }
      do {
         skipWhitespace();
         if (_pos == _end || *_pos != '"') {
            fail("expected a string as key, but found " + found());
         }
         std::string key = parseString();
         skipWhitespace();
         if (!consume(':')) {
            fail("expected ':', but found " + found());
         }
         out.map().insert_or_assign(std::move(key), parseValue(depth));
         skipWhitespace();
      } while (consume(','));
      if (!consume('}')) {
         fail("expected ',' or '}', but found " + found());
      }
      return out;
   }

   Value parseSeq(int depth)
   {
      checkDepth(depth);
      ++_pos;
      Value out{Value::Seq{}};
      skipWhitespace();
      if (consume(']')) {
         return out;
      }
      do {
         out.seq().push_back(parseValue(depth));
         skipWhitespace();
      } while (consume(','));
      if (!consume(']')) {
         fail("expected ',' or ']', but found " + found());
      }
      return out;
   }

   std::string parseString()
   {
      ++_pos;
      std::string out;
      while (true) {
         const char *run = _pos;
         while (_pos != _end && *_pos != '"' && *_pos != '\\' && static_cast<unsigned char>(*_pos) >= 0x20 &&
                static_cast<unsigned char>(*_pos) < 0x80) {
            ++_pos;
         }
         out.append(run, _pos);
         if (_pos == _end) {
            fail("expected '\"' at the end of a string, but found " + found());
         }
         if (*_pos == '"') {
            ++_pos;
            return out;
         }
         if (*_pos == '\\') {
            ++_pos;
            parseEscape(out);
         } else if (static_cast<unsigned char>(*_pos) < 0x20) {
            fail("control character " + found() + " in a string, which must be escaped");
         } else {
            const std::size_t length = utf8Length(_pos, _end);
            if (length == 0) {
               fail("invalid UTF-8 " + found() + " in a string");
            }
            out.append(_pos, length);
            _pos += length;
         }
      }
   }

   void parseEscape(std::string &out)
   {
      const char c = _pos == _end ? '\0' : *_pos++;
      switch (c) {
      case '"':
      case '\\':
      case '/': out += c; return;
      case 'b': out += '\b'; return;
      case 'f': out += '\f'; return;
      case 'n': out += '\n'; return;
      case 'r': out += '\r'; return;
      case 't': out += '\t'; return;
      case 'u': break;
      default: fail("invalid escape sequence in a string");
      }
      std::uint32_t codePoint = parseHex4();
      // A code point above U+FFFF is written as a pair of surrogates.
      if (codePoint >= 0xD800 && codePoint <= 0xDBFF) {
         const std::uint32_t low = consume('\\') && consume('u') ? parseHex4() : 0;
         if (low < 0xDC00 || low > 0xDFFF) {
            fail("high surrogate without a low surrogate after it");
         }
         codePoint = 0x10000 + ((codePoint - 0xD800) << 10) + (low - 0xDC00);
      } else if (codePoint >= 0xDC00 && codePoint <= 0xDFFF) {
         fail("low surrogate without a high surrogate before it");
      }
      appendUtf8(out, codePoint);
   }

   std::uint32_t parseHex4()
   {
      std::uint32_t out = 0;
      for (int i = 0; i < 4; ++i, ++_pos) {
         const char c = _pos == _end ? '\0' : *_pos;
         const int digit = c >= '0' && c <= '9'   ? c - '0'
                           : c >= 'a' && c <= 'f' ? c - 'a' + 10
                           : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                  : -1;
         if (digit < 0) {
            fail("expected four hexadecimal digits after \\u, but found " + found());
         }
         out = 16 * out + digit;
      }
      return out;
   }

   Value parseLiteral(const char *literal, Value value)
   {
      const std::size_t length = std::strlen(literal);
      if (static_cast<std::size_t>(_end - _pos) < length || std::memcmp(_pos, literal, length) != 0) {
         fail("invalid literal");
      }
      _pos += length;
      return value;
   }

   Value parseNumber()
   {
      const char *start = _pos;
      consume('-');
      if (!consume('0')) {
         skipDigits();
      }
      bool isInteger = true;
      if (consume('.')) {
         isInteger = false;
         skipDigits();
      }
      if (consume('e') || consume('E')) {
         isInteger = false;
         if (!consume('+')) {
            consume('-');
         }
         skipDigits();
      }
      std::string text{start, _pos};
      errno = 0;
      if (isInteger && text[0] == '-') {
         const long long number = std::strtoll(text.c_str(), nullptr, 10);
         if (errno == 0) {
            return Value{static_cast<std::int64_t>(number)};
         }
      } else if (isInteger) {
         const unsigned long long number = std::strtoull(text.c_str(), nullptr, 10);
         if (errno == 0) {
            return Value{static_cast<std::uint64_t>(number)};
         }
      }
      // Also an integer that doesn't fit into 64 bits is read as a floating-point number. std::strtod() expects the
      // decimal point of the locale.
      std::replace(text.begin(), text.end(), '.', *std::localeconv()->decimal_point);
      const double number = std::strtod(text.c_str(), nullptr);
      if (!std::isfinite(number)) {
         fail("number " + std::string{start, _pos} + " is too large for a double");
      }
      return Value{number};
   }

   void skipDigits()
   {
      if (!isDigit()) {
         fail("expected a digit, but found " + found());
      }
      while (isDigit()) {
         ++_pos;
      }
   }

   void skipWhitespace()
   {
      while (_pos != _end && (*_pos == ' ' || *_pos == '\t' || *_pos == '\n' || *_pos == '\r')) {
         ++_pos;
      }
   }

   bool consume(char c)
   {
      if (_pos == _end || *_pos != c) {
         return false;
      }
      ++_pos;
      return true;
   }

   bool isDigit() const { return _pos != _end && *_pos >= '0' && *_pos <= '9'; }

   void checkDepth(int depth) const
   {
      if (depth > maxDepth) {
         fail("nested deeper than " + std::to_string(maxDepth) + " levels");
      }
   }

   // What is at the current position, for messages.
   std::string found() const
   {
      if (_pos == _end) {
         return "the end of the input";
      }
      const auto c = static_cast<unsigned char>(*_pos);
      char buffer[16];
      std::snprintf(buffer, sizeof(buffer), c >= 0x20 && c < 0x7F ? "'%c'" : "byte 0x%02X", c);
      return buffer;
   }

   [[noreturn]] void fail(std::string const &what) const
   {
      const char *lineBegin = _pos;
      while (lineBegin != _begin && lineBegin[-1] != '\n') {
         --lineBegin;
      }
      throw std::runtime_error("parse error at line " + std::to_string(1 + std::count(_begin, _pos, '\n')) +
                               ", column " + std::to_string(1 + (_pos - lineBegin)) + ": " + what);
   }

   const char *_begin;
   const char *_pos;
   const char *_end;
};

// Writes a string in quotes, with the characters escaped that JSON requires to be escaped. A string that is not valid
// UTF-8 can't be written.
void writeString(std::string &out, std::string const &str)
{
   out += '"';
   for (std::size_t i = 0; i < str.size();) {
      const auto c = static_cast<unsigned char>(str[i]);
      if (c >= 0x80) {
         const std::size_t length = utf8Length(str.data() + i, str.data() + str.size());
         if (length == 0) {
            char hex[8];
            std::snprintf(hex, sizeof(hex), "%02X", c);
            throw std::runtime_error("cannot write a string as JSON: invalid UTF-8 byte at index " + std::to_string(i) +
                                     ": 0x" + hex);
         }
         out.append(str, i, length);
         i += length;
         continue;
      }
      switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
         if (c < 0x20) {
            char escaped[8];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
            out += escaped;
         } else {
            out += static_cast<char>(c);
         }
      }
      ++i;
   }
   out += '"';
}

// Writes a floating-point number with the shortest digits that read back as the same number, in positional notation
// with at least one decimal (1.0, 0.25) from 1e-4 to below 1e15, and in exponential notation otherwise
// (1e-05, 2.5e+15). NaN and infinity become null. This is the layout of nlohmann::json.
void writeFloat(std::string &out, double number)
{
   if (!std::isfinite(number)) {
      out += "null";
      return;
   }
   if (std::signbit(number)) {
      out += '-';
      number = -number;
   }
   if (number == 0.) {
      out += "0.0";
      return;
   }

   char buffer[32];
#ifdef R__HS3_HAS_DOUBLE_TO_CHARS
   *std::to_chars(buffer, buffer + sizeof(buffer) - 1, number, std::chars_format::scientific).ptr = '\0';
#else
   // Without std::to_chars, take the first of 15, 16 or 17 significant digits that reads back as the same number, which
   // can be a digit more than needed. If less than 15 digits suffice, "%.14e" writes them with trailing zeros, but not
   // for a subnormal number, which has less precision: try all precisions for those.
   for (int precision = number < std::numeric_limits<double>::min() ? 0 : 14; precision <= 16; ++precision) {
      std::snprintf(buffer, sizeof(buffer), "%.*e", precision, number);
      if (std::strtod(buffer, nullptr) == number) {
         break;
      }
   }
#endif
   // Take the digits and the exponent apart. Whatever is between the digits is a decimal point.
   const char *exponent = std::strchr(buffer, 'e');
   std::string digits;
   for (const char *c = buffer; c != exponent; ++c) {
      if (*c >= '0' && *c <= '9') {
         digits += *c;
      }
   }
   digits.erase(digits.find_last_not_of('0') + 1);
   const int nDigits = static_cast<int>(digits.size());
   const int point = std::atoi(exponent + 1) + 1; // The position of the decimal point after the first digit.

   if (point >= nDigits && point <= 15) {
      out += digits;
      out.append(point - nDigits, '0');
      out += ".0";
   } else if (point > 0 && point <= 15) {
      out.append(digits, 0, point);
      out += '.';
      out.append(digits, point);
   } else if (point > -4 && point <= 0) {
      out += "0.";
      out.append(-point, '0');
      out += digits;
   } else {
      out += digits[0];
      if (nDigits > 1) {
         out += '.';
         out.append(digits, 1);
      }
      char suffix[16]; // fits any int, or GCC warns about truncation
      std::snprintf(suffix, sizeof(suffix), "e%+03d", point - 1);
      out += suffix;
   }
}

// Writes a value without any whitespace.
void writeValue(std::string &out, Value const &value)
{
   switch (value.type()) {
   case Type::Null: out += "null"; break;
   case Type::Boolean: out += std::get<bool>(value.data) ? "true" : "false"; break;
   case Type::Integer: out += std::to_string(std::get<std::int64_t>(value.data)); break;
   case Type::Unsigned: out += std::to_string(std::get<std::uint64_t>(value.data)); break;
   case Type::Float: writeFloat(out, std::get<double>(value.data)); break;
   case Type::String: writeString(out, std::get<std::string>(value.data)); break;
   case Type::Seq: {
      out += '[';
      bool first = true;
      for (Value const &item : value.seq()) {
         out += first ? "" : ",";
         first = false;
         writeValue(out, item);
      }
      out += ']';
      break;
   }
   case Type::Map: {
      out += '{';
      bool first = true;
      for (auto const &item : value.map()) {
         out += first ? "" : ",";
         first = false;
         writeString(out, item.first);
         out += ':';
         writeValue(out, item.second);
      }
      out += '}';
      break;
   }
   }
}

} // namespace

// The nodes live as long as the tree, because the interface hands out references to them.
class JSONNode::Storage {
public:
   explicit Storage(Value value) : root(std::move(value)), rootNode{*this, &root, ""} {}

   JSONNode &makeNode(Value &value, std::string key)
   {
      nodes.push_back(std::unique_ptr<JSONNode>{new JSONNode{*this, &value, std::move(key)}});
      return *nodes.back();
   }

   // The children are created up front, such that the iterators can be pointers into this list.
   std::vector<JSONNode *> const &makeChildren(Value &value)
   {
      childLists.emplace_back();
      std::vector<JSONNode *> &list = childLists.back();
      if (value.is(Type::Seq)) {
         list.reserve(value.seq().size());
         for (Value &item : value.seq()) {
            list.push_back(&makeNode(item, ""));
         }
      } else if (value.is(Type::Map)) {
         list.reserve(value.map().size());
         for (auto &item : value.map()) {
            list.push_back(&makeNode(item.second, item.first));
         }
      }
      return list;
   }

   // Tells the recorders that the component `key` of `value` is read, where nullptr means all components.
   void recordRead(void const *value, std::string const *key)
   {
      for (JSONReadRecorder *recorder : recorders) {
         recorder->record(value, key);
      }
   }

   Value root;
   JSONNode rootNode;
   std::vector<std::unique_ptr<JSONNode>> nodes;
   std::deque<std::vector<JSONNode *>> childLists;
   std::vector<JSONReadRecorder *> recorders;
};

// JSONNode

JSONNode::JSONNode(Storage &storage, void *value, std::string key)
   : _storage{&storage}, _value{value}, _key{std::move(key)}
{
}

void JSONNode::writeJSON(std::ostream &os) const
{
   _storage->recordRead(_value, nullptr);
   std::string out;
   writeValue(out, valueOf(_value));
   os.width(0); // A width set on the stream doesn't pad the JSON.
   os << out;
}

JSONNode &JSONNode::operator<<(std::string const &s)
{
   valueOf(_value).data = s;
   return *this;
}

JSONNode &JSONNode::operator<<(int i)
{
   valueOf(_value).data = std::int64_t{i};
   return *this;
}

JSONNode &JSONNode::operator<<(double d)
{
   valueOf(_value).data = d;
   return *this;
}

JSONNode &JSONNode::operator<<(bool b)
{
   valueOf(_value).data = b;
   return *this;
}

JSONNode &JSONNode::operator[](std::string const &k)
{
   return _storage->makeNode(component(valueOf(_value), k, _key), k);
}

// Like the non-const version, it adds a missing component as null.
const JSONNode &JSONNode::operator[](std::string const &k) const
{
   _storage->recordRead(_value, &k);
   return _storage->makeNode(component(valueOf(_value), k, _key), k);
}

bool JSONNode::is_container() const
{
   return is_map() || is_seq();
}

bool JSONNode::is_map() const
{
   return valueOf(_value).is(Type::Map);
}

bool JSONNode::is_seq() const
{
   return valueOf(_value).is(Type::Seq);
}

bool JSONNode::is_null() const
{
   return valueOf(_value).is(Type::Null);
}

bool JSONNode::is_number() const
{
   const Type type = valueOf(_value).type();
   return type == Type::Integer || type == Type::Unsigned || type == Type::Float;
}

JSONNode &JSONNode::set_map()
{
   setContainerType(valueOf(_value), Type::Map, _key);
   return *this;
}

JSONNode &JSONNode::set_seq()
{
   setContainerType(valueOf(_value), Type::Seq, _key);
   return *this;
}

JSONNode &JSONNode::set_null()
{
   valueOf(_value) = Value{};
   return *this;
}

// A container becomes empty, any other value the default value of its type.
void JSONNode::clear()
{
   std::visit(
      [](auto &x) {
         using T = std::decay_t<decltype(x)>;
         if constexpr (std::is_same_v<T, std::unique_ptr<Value::Map>>) {
            x->clear();
         } else {
            x = T{};
         }
      },
      valueOf(_value).data);
}

void JSONNode::erase(std::string const &key)
{
   Value &value = valueOf(_value);
   if (!value.is(Type::Map)) {
      throwTypeError(_key, "a map", value);
   }
   value.map().erase(key);
}

std::string JSONNode::key() const
{
   return _key;
}

std::string JSONNode::val() const
{
   Value const &value = valueOf(_value);
   switch (value.type()) {
   case Type::String: return std::get<std::string>(value.data);
   case Type::Boolean: return std::get<bool>(value.data) ? "true" : "false";
   case Type::Integer: return std::to_string(std::get<std::int64_t>(value.data));
   case Type::Unsigned: return std::to_string(std::get<std::uint64_t>(value.data));
   case Type::Float: {
      // The string has to read back as the same number. Start with the default precision of the streams, so that the
      // numbers that six digits spell exactly keep their short spelling, and add digits as long as it takes.
      const double number = std::get<double>(value.data);
      std::stringstream ss;
      for (int precision = 6; precision <= std::numeric_limits<double>::max_digits10; ++precision) {
         ss.str("");
         ss << std::setprecision(precision) << number;
         if (std::strtod(ss.str().c_str(), nullptr) == number) {
            break;
         }
      }
      return ss.str();
   }
   default:
      throw std::runtime_error("node \"" + _key + "\": implicit string conversion for type " + typeName(value) +
                               " not supported!");
   }
}

int JSONNode::val_int() const
{
   return arithmeticValue<int>(valueOf(_value), _key);
}

double JSONNode::val_double() const
{
   return arithmeticValue<double>(valueOf(_value), _key);
}

bool JSONNode::val_bool() const
{
   std::optional<bool> out = try_val_bool();
   if (!out) {
      throwTypeError(_key, "a boolean", valueOf(_value));
   }
   return *out;
}

std::optional<bool> JSONNode::try_val_bool() const
{
   Value const &value = valueOf(_value);
   if (auto const *b = std::get_if<bool>(&value.data)) {
      return *b;
   }
   // Attempting to convert zeroes and ones to bools.
   if (auto const *u = std::get_if<std::uint64_t>(&value.data); u && *u <= 1) {
      return *u == 1;
   }
   return std::nullopt;
}

bool JSONNode::has_val() const
{
   return !is_container();
}

bool JSONNode::has_child(std::string const &c) const
{
   _storage->recordRead(_value, &c);
   Value const &value = valueOf(_value);
   return value.is(Type::Map) && value.map().count(c) > 0;
}

// A null value becomes a sequence first.
JSONNode &JSONNode::append_child()
{
   Value &value = valueOf(_value);
   if (value.is(Type::Null)) {
      setContainerType(value, Type::Seq, _key);
   }
   if (!value.is(Type::Seq)) {
      throwTypeError(_key, "a sequence", value);
   }
   value.seq().push_back(Value{std::string{}});
   return _storage->makeNode(value.seq().back(), "");
}

// A value that is not a container counts as one child, and null as none.
size_t JSONNode::num_children() const
{
   Value const &value = valueOf(_value);
   switch (value.type()) {
   case Type::Null: return 0;
   case Type::Seq: return value.seq().size();
   case Type::Map: return value.map().size();
   default: return 1;
   }
}

JSONNode &JSONNode::child(size_t pos)
{
   return _storage->makeNode(element(valueOf(_value), pos, _key), "");
}

const JSONNode &JSONNode::child(size_t pos) const
{
   _storage->recordRead(_value, nullptr);
   return _storage->makeNode(element(valueOf(_value), pos, _key), "");
}

JSONNode::children_view JSONNode::children()
{
   std::vector<JSONNode *> const &list = _storage->makeChildren(valueOf(_value));
   return {child_iterator{list.data()}, child_iterator{list.data() + list.size()}};
}

JSONNode::const_children_view JSONNode::children() const
{
   _storage->recordRead(_value, nullptr);
   std::vector<JSONNode *> const &list = _storage->makeChildren(valueOf(_value));
   return {const_child_iterator{list.data()}, const_child_iterator{list.data() + list.size()}};
}

// JSONTree

JSONTree::JSONTree(std::unique_ptr<JSONNode::Storage> storage) : _storage{std::move(storage)} {}

JSONTree::~JSONTree() = default;

JSONNode &JSONTree::rootnode()
{
   return _storage->rootNode;
}

std::unique_ptr<JSONTree> JSONTree::create()
{
   return std::unique_ptr<JSONTree>{new JSONTree{std::make_unique<JSONNode::Storage>(Value{})}};
}

std::unique_ptr<JSONTree> JSONTree::create(std::istream &is)
{
   return JSONTree::create(std::string{std::istreambuf_iterator<char>{is}, std::istreambuf_iterator<char>{}});
}

std::unique_ptr<JSONTree> JSONTree::create(std::string const &str)
{
   return std::unique_ptr<JSONTree>{new JSONTree{std::make_unique<JSONNode::Storage>(Parser{str}.parseDocument())}};
}

// JSONReadRecorder

JSONReadRecorder::JSONReadRecorder(JSONNode const &node) : _node{node}
{
   _node._storage->recorders.push_back(this);
}

JSONReadRecorder::~JSONReadRecorder()
{
   auto &recorders = _node._storage->recorders;
   recorders.erase(std::find(recorders.begin(), recorders.end(), this));
}

void JSONReadRecorder::record(void const *value, std::string const *key)
{
   if (value != _node._value) {
      return;
   }
   if (key) {
      _read.insert(*key);
   } else {
      _readAll = true;
   }
}

std::vector<std::string> JSONReadRecorder::unreadComponents() const
{
   std::vector<std::string> out;
   Value const &value = valueOf(_node._value);
   if (!value.is(Type::Map) || _readAll) {
      return out;
   }
   for (auto const &item : value.map()) {
      if (_read.count(item.first) == 0) {
         out.push_back(item.first);
      }
   }
   return out;
}

} // namespace Detail
} // namespace RooFit
