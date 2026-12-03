// @(#)root/eve7:$Id$
// Author: Matevz Tadel, 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveJson
#define ROOT7_REveJson

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ROOT {
namespace Experimental {

////////////////////////////////////////////////////////////////////////////////
/// A JSON value, built by REve elements for the messages sent to the clients.
/// The member names follow nlohmann::json for the operations REve uses. An
/// object keeps its keys in insertion order. A reference returned by
/// operator[], front() or back() is invalidated by the next insertion into the same
/// object or array.
////////////////////////////////////////////////////////////////////////////////

class REveJson {
public:
   enum EKind : unsigned char {
      kNull,
      kBool,
      kInt,
      kUInt,
      kFloat,
      kDouble,
      kString,
      kArray,
      kObject
   };

   using Array_t = std::vector<REveJson>;
   using Object_t = std::vector<std::pair<std::string, REveJson>>;
   using value_type = REveJson; // for std::back_inserter

   REveJson() noexcept { fValue.fInt = 0; }
   REveJson(std::nullptr_t) noexcept : REveJson() {}

   // Each scalar constructor is a template that matches its type exactly, so
   // that no pointer converts to a bool and no integer to a double unnoticed.
   template <typename T, std::enable_if_t<std::is_same_v<T, bool>, int> = 0>
   REveJson(T v) noexcept : fKind(kBool)
   {
      fValue.fInt = 0;
      fValue.fBool = v;
   }

   /// A signed integral type is kInt, an unsigned one kUInt, each in 64 bits.
   template <typename T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> = 0>
   REveJson(T v) noexcept
   {
      if constexpr (std::is_signed_v<T>) {
         fKind = kInt;
         fValue.fInt = v;
      } else {
         fKind = kUInt;
         fValue.fUInt = v;
      }
   }

   /// An enum is written as its underlying integer, as nlohmann::json does.
   template <typename T, std::enable_if_t<std::is_enum_v<T>, int> = 0>
   REveJson(T v) noexcept : REveJson(static_cast<std::underlying_type_t<T>>(v))
   {
   }

   template <typename T, std::enable_if_t<std::is_same_v<T, float>, int> = 0>
   REveJson(T v) noexcept : fKind(kFloat)
   {
      fValue.fInt = 0;
      fValue.fFloat = v;
   }

   template <typename T, std::enable_if_t<std::is_same_v<T, double> || std::is_same_v<T, long double>, int> = 0>
   REveJson(T v) noexcept : fKind(kDouble)
   {
      fValue.fDouble = static_cast<double>(v);
   }

   REveJson(const char *s);
   REveJson(std::string_view s);
   REveJson(const std::string &s);
   REveJson(std::string &&s);

   template <typename T>
   REveJson(const std::vector<T> &v) : REveJson(array())
   {
      fValue.fArray->reserve(v.size());
      for (const T &x : v)
         fValue.fArray->emplace_back(x);
   }

   /// An object when every element is an array of two with a string first,
   /// `{{"key", value}, ...}`; an array otherwise. nlohmann::json decides the same way.
   REveJson(std::initializer_list<REveJson> init);

   REveJson(const REveJson &o) : fKind(o.fKind), fValue(o.fValue)
   {
      if (fKind >= kString)
         CopyFrom(o);
   }
   REveJson(REveJson &&o) noexcept : fKind(o.fKind), fValue(o.fValue) { o.fKind = kNull; }

   REveJson &operator=(REveJson o) noexcept
   {
      std::swap(fKind, o.fKind);
      std::swap(fValue, o.fValue);
      return *this;
   }

   ~REveJson()
   {
      if (fKind >= kString)
         Release();
   }

   static REveJson array();
   static REveJson object();

   EKind GetKind() const { return fKind; }

   /// The value under key, appended as null if absent. A null value becomes an object.
   REveJson &operator[](std::string_view key);
   /// An integer index would convert to a string_view through a null const char*.
   template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
   REveJson &operator[](T) = delete;

   /// Append to an array. A null value becomes an array.
   void push_back(const REveJson &v);
   void push_back(REveJson &&v);
   template <typename... Args>
   REveJson &emplace_back(Args &&...args)
   {
      push_back(REveJson(std::forward<Args>(args)...));
      return back();
   }

   /// Elements of an array or an object, 0 for null and 1 for any other value.
   std::size_t size() const;
   bool empty() const { return size() == 0; }

   /// First and last element of an array or value of an object.
   REveJson &front();
   REveJson &back();

   /// JSON text, compact when indent is negative.
   std::string dump(int indent = -1) const;
   /// Append the JSON text to out.
   void DumpTo(std::string &out, int indent = -1) const;

private:
   union Value_t {
      bool fBool;
      std::int64_t fInt;
      std::uint64_t fUInt;
      float fFloat;
      double fDouble;
      std::string *fString;
      Array_t *fArray;
      Object_t *fObject;
   };

   EKind fKind = kNull;
   Value_t fValue;

   void CopyFrom(const REveJson &o);
   void Release();
   void DumpImpl(std::string &out, int indent, int level) const;
};

} // namespace Experimental
} // namespace ROOT

#endif
