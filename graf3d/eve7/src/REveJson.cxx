// @(#)root/eve7:$Id$
// Author: Matevz Tadel, 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveJson.hxx>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

using namespace ROOT::Experimental;

/** \class REveJson
\ingroup REve
A JSON value, built by REve elements for the messages sent to the clients.

A value is null, a bool, an integer, a float, a double, a string, an array
or an object. An integer is stored signed or unsigned, in 64 bits, so unsigned
values keep their full range. The JavaScript client reads every number as a
double: an integer above 2^53 arrives rounded, so a value that must stay exact,
such as a 64-bit hash or bit mask, has to be sent as a string. The member names
follow nlohmann::json for the operations REve uses, so code that builds a
message reads the same with either type: `j["key"] = value`, `push_back()`,
`array()`, `dump()`.

A value is a kind and a union, with a string, an array or an object on the
heap, as in nlohmann::json; it takes 16 bytes. A std::variant holding them
through unique_ptrs was tried: it has the same size, but streamed scenes about
three times slower in a Debug build and built trees up to 30% slower at -O2.

An object is a list of key and value pairs in insertion order. operator[]
finds a key by linear search, which suits the few keys of an element, and
assigning to an existing key overwrites its value in place.

dump() writes a float as the shortest text that reads back as the same float
and a double as the shortest text that reads back as the same double. It uses
std::to_chars where the standard library has it for floating-point types, and
otherwise the shortest of printf's `%g` precisions that reads back the same.
NaN and infinity are written as null. Strings are written with `"`, `\` and
the control characters escaped; invalid UTF-8 is replaced by U+FFFD.
*/

////////////////////////////////////////////////////////////////////////////////

REveJson::REveJson(const char *s) : fKind(kString)
{
   fValue.fString = new std::string(s);
}

REveJson::REveJson(std::string_view s) : fKind(kString)
{
   fValue.fString = new std::string(s);
}

REveJson::REveJson(const std::string &s) : fKind(kString)
{
   fValue.fString = new std::string(s);
}

REveJson::REveJson(std::string &&s) : fKind(kString)
{
   fValue.fString = new std::string(std::move(s));
}

REveJson::REveJson(std::initializer_list<REveJson> init)
{
   bool is_object = true;
   for (auto &e : init) {
      if (e.fKind != kArray || e.fValue.fArray->size() != 2 || e.fValue.fArray->front().fKind != kString) {
         is_object = false;
         break;
      }
   }

   // Filled through a unique_ptr and owned by the union only when complete:
   // a throw while filling would not run the destructor.
   if (is_object) {
      auto obj = std::make_unique<Object_t>();
      obj->reserve(init.size());
      for (auto &e : init) {
         const std::string &key = *e.fValue.fArray->front().fValue.fString;
         auto it = std::find_if(obj->begin(), obj->end(), [&](const auto &kv) { return kv.first == key; });
         if (it != obj->end())
            it->second = e.fValue.fArray->back();
         else
            obj->emplace_back(key, e.fValue.fArray->back());
      }
      fKind = kObject;
      fValue.fObject = obj.release();
   } else {
      auto arr = std::make_unique<Array_t>(init);
      fKind = kArray;
      fValue.fArray = arr.release();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// An empty array.

REveJson REveJson::array()
{
   REveJson j;
   j.fValue.fArray = new Array_t;
   j.fKind = kArray;
   return j;
}

////////////////////////////////////////////////////////////////////////////////
/// An empty object.

REveJson REveJson::object()
{
   REveJson j;
   j.fValue.fObject = new Object_t;
   j.fKind = kObject;
   return j;
}

////////////////////////////////////////////////////////////////////////////////
/// Copy the string, array or object of o; the kind is already copied.

void REveJson::CopyFrom(const REveJson &o)
{
   switch (o.fKind) {
   case kString: fValue.fString = new std::string(*o.fValue.fString); break;
   case kArray: fValue.fArray = new Array_t(*o.fValue.fArray); break;
   case kObject: fValue.fObject = new Object_t(*o.fValue.fObject); break;
   default: break;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Delete the string, array or object.

void REveJson::Release()
{
   switch (fKind) {
   case kString: delete fValue.fString; break;
   case kArray: delete fValue.fArray; break;
   case kObject: delete fValue.fObject; break;
   default: break;
   }
   fKind = kNull;
}

////////////////////////////////////////////////////////////////////////////////

REveJson &REveJson::operator[](std::string_view key)
{
   if (fKind == kNull)
      *this = object();
   if (fKind != kObject)
      throw std::logic_error("REveJson::operator[] with a key on a value that is not an object");

   for (auto &kv : *fValue.fObject)
      if (kv.first == key)
         return kv.second;

   return fValue.fObject->emplace_back(std::string(key), REveJson()).second;
}

////////////////////////////////////////////////////////////////////////////////

void REveJson::push_back(const REveJson &v)
{
   push_back(REveJson(v));
}

void REveJson::push_back(REveJson &&v)
{
   if (fKind == kNull)
      *this = array();
   if (fKind != kArray)
      throw std::logic_error("REveJson::push_back on a value that is not an array");

   fValue.fArray->push_back(std::move(v));
}

////////////////////////////////////////////////////////////////////////////////

std::size_t REveJson::size() const
{
   switch (fKind) {
   case kNull: return 0;
   case kArray: return fValue.fArray->size();
   case kObject: return fValue.fObject->size();
   default: return 1;
   }
}

////////////////////////////////////////////////////////////////////////////////

REveJson &REveJson::front()
{
   if (fKind == kArray && !fValue.fArray->empty())
      return fValue.fArray->front();
   if (fKind == kObject && !fValue.fObject->empty())
      return fValue.fObject->front().second;
   throw std::logic_error("REveJson::front on a value that is not a non-empty array or object");
}

REveJson &REveJson::back()
{
   if (fKind == kArray && !fValue.fArray->empty())
      return fValue.fArray->back();
   if (fKind == kObject && !fValue.fObject->empty())
      return fValue.fObject->back().second;
   throw std::logic_error("REveJson::back on a value that is not a non-empty array or object");
}

////////////////////////////////////////////////////////////////////////////////

std::string REveJson::dump(int indent) const
{
   std::string out;
   DumpTo(out, indent);
   return out;
}

void REveJson::DumpTo(std::string &out, int indent) const
{
   DumpImpl(out, indent, 0);
}

namespace {

////////////////////////////////////////////////////////////////////////////////
/// Append a number with std::to_chars, or null for NaN and infinity.

template <typename T>
void DumpNumber(std::string &out, T v)
{
   if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(v)) {
         out += "null";
         return;
      }
   }

   // Floating-point std::to_chars needs GCC 11, or macOS 13.3 with libc++.
#ifdef R__REVE_HAS_FLOAT_TO_CHARS
   constexpr bool kToChars = true;
#else
   constexpr bool kToChars = std::is_integral_v<T>;
#endif

   char buf[32];
   if constexpr (kToChars) {
      auto res = std::to_chars(buf, buf + sizeof(buf), v);
      out.append(buf, res.ptr);
   } else {
      // The shortest %g precision that reads back as v: 6 to 9 digits for a
      // float, 15 to 17 for a double; the last always does.
      constexpr bool kFloat = std::is_same_v<T, float>;
      int n = 0;
      for (int prec = kFloat ? 6 : 15; prec <= (kFloat ? 9 : 17); ++prec) {
         n = std::snprintf(buf, sizeof(buf), "%.*g", prec, static_cast<double>(v));
         if ((kFloat ? std::strtof(buf, nullptr) : std::strtod(buf, nullptr)) == v)
            break;
      }
      // A program may have set a locale with a decimal comma.
      for (int i = 0; i < n; ++i)
         if (buf[i] == ',')
            buf[i] = '.';
      out.append(buf, n);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Append s as a JSON string: quoted, with `"`, `\` and the control characters
/// escaped. Valid UTF-8 is copied; each maximal invalid subsequence, as the
/// Unicode standard defines it, becomes U+FFFD.

void DumpString(std::string &out, std::string_view s)
{
   static const char hex[] = "0123456789abcdef";

   out += '"';
   const auto *p = reinterpret_cast<const unsigned char *>(s.data());
   const auto *end = p + s.size();
   while (p < end) {
      // Copy a run of bytes that need no attention in one go.
      const auto *run = p;
      while (p < end && *p >= 0x20 && *p < 0x80 && *p != '"' && *p != '\\')
         ++p;
      out.append(reinterpret_cast<const char *>(run), p - run);
      if (p == end)
         break;

      const unsigned char c = *p;
      if (c < 0x80) {
         switch (c) {
         case '"': out += "\\\""; break;
         case '\\': out += "\\\\"; break;
         case '\b': out += "\\b"; break;
         case '\f': out += "\\f"; break;
         case '\n': out += "\\n"; break;
         case '\r': out += "\\r"; break;
         case '\t': out += "\\t"; break;
         default:
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 0xf];
         }
         ++p;
         continue;
      }

      // A multi-byte sequence: its length and the range of its second byte
      // follow from the first byte, Unicode table 3-7.
      int len = 0;
      unsigned char lo = 0x80, hi = 0xbf;
      if (c >= 0xc2 && c <= 0xdf) {
         len = 2;
      } else if (c >= 0xe0 && c <= 0xef) {
         len = 3;
         if (c == 0xe0)
            lo = 0xa0;
         else if (c == 0xed)
            hi = 0x9f;
      } else if (c >= 0xf0 && c <= 0xf4) {
         len = 4;
         if (c == 0xf0)
            lo = 0x90;
         else if (c == 0xf4)
            hi = 0x8f;
      }

      int n = 1;
      if (len > 0) {
         while (n < len && p + n < end) {
            const unsigned char b = p[n];
            if (b < lo || b > hi)
               break;
            lo = 0x80;
            hi = 0xbf;
            ++n;
         }
      }

      if (len > 0 && n == len)
         out.append(reinterpret_cast<const char *>(p), len);
      else
         out += "\xef\xbf\xbd";
      p += n;
   }
   out += '"';
}

void NewLine(std::string &out, int indent, int level)
{
   out += '\n';
   out.append(static_cast<std::size_t>(indent) * level, ' ');
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Append the JSON text at nesting depth level. With a non-negative indent,
/// the elements of a non-empty array or object go one per line, indented by
/// indent spaces per level, as nlohmann::json::dump(indent) writes them.

void REveJson::DumpImpl(std::string &out, int indent, int level) const
{
   switch (fKind) {
   case kNull: out += "null"; break;
   case kBool: out += fValue.fBool ? "true" : "false"; break;
   case kInt: DumpNumber(out, fValue.fInt); break;
   case kUInt: DumpNumber(out, fValue.fUInt); break;
   case kFloat: DumpNumber(out, fValue.fFloat); break;
   case kDouble: DumpNumber(out, fValue.fDouble); break;
   case kString: DumpString(out, *fValue.fString); break;
   case kArray: {
      const auto &arr = *fValue.fArray;
      out += '[';
      bool first = true;
      for (auto &e : arr) {
         if (!first)
            out += ',';
         first = false;
         if (indent >= 0)
            NewLine(out, indent, level + 1);
         e.DumpImpl(out, indent, level + 1);
      }
      if (indent >= 0 && !arr.empty())
         NewLine(out, indent, level);
      out += ']';
      break;
   }
   case kObject: {
      const auto &obj = *fValue.fObject;
      out += '{';
      bool first = true;
      for (auto &kv : obj) {
         if (!first)
            out += ',';
         first = false;
         if (indent >= 0)
            NewLine(out, indent, level + 1);
         DumpString(out, kv.first);
         out += indent >= 0 ? ": " : ":";
         kv.second.DumpImpl(out, indent, level + 1);
      }
      if (indent >= 0 && !obj.empty())
         NewLine(out, indent, level);
      out += '}';
      break;
   }
   }
}
