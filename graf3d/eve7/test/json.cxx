/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REveJson: building values and the text dump() writes.

#include "gtest/gtest.h"

#include <ROOT/REveJson.hxx>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using ROOT::Experimental::REveJson;

TEST(REveJson, Scalars)
{
   EXPECT_EQ(REveJson().dump(), "null");
   EXPECT_EQ(REveJson(nullptr).dump(), "null");
   EXPECT_EQ(REveJson(true).dump(), "true");
   EXPECT_EQ(REveJson(false).dump(), "false");
   EXPECT_EQ(REveJson("text").dump(), "\"text\"");
   EXPECT_EQ(REveJson(std::string("text")).dump(), "\"text\"");
   EXPECT_EQ(REveJson(std::string_view("text")).dump(), "\"text\"");
}

namespace {
enum EPlain {
   kZero,
   kOne
};
enum class EScoped : unsigned char {
   kA = 7
};
} // namespace

TEST(REveJson, Integers)
{
   // A signed integral type is kInt, an unsigned one kUInt; char is an integer
   // too, bool stays a bool.
   EXPECT_EQ(REveJson('A').GetKind(), REveJson::kInt);
   EXPECT_EQ(REveJson('A').dump(), "65");
   EXPECT_EQ(REveJson(static_cast<signed char>(-5)).dump(), "-5");
   EXPECT_EQ(REveJson(static_cast<unsigned char>(200)).GetKind(), REveJson::kUInt);
   EXPECT_EQ(REveJson(static_cast<unsigned char>(200)).dump(), "200");
   EXPECT_EQ(REveJson(static_cast<short>(-32768)).dump(), "-32768");
   EXPECT_EQ(REveJson(static_cast<unsigned short>(65535)).dump(), "65535");
   EXPECT_EQ(REveJson(-7).GetKind(), REveJson::kInt);
   EXPECT_EQ(REveJson(7u).GetKind(), REveJson::kUInt);
   EXPECT_EQ(REveJson(std::numeric_limits<std::int64_t>::min()).dump(), "-9223372036854775808");
   EXPECT_EQ(REveJson(std::uint64_t(std::numeric_limits<std::int64_t>::max())).dump(), "9223372036854775807");
   EXPECT_EQ(REveJson(std::size_t(3)).dump(), "3");
   EXPECT_EQ(REveJson(true).GetKind(), REveJson::kBool);

   // An enum is its underlying integer.
   EXPECT_EQ(REveJson(kOne).dump(), "1");
   EXPECT_EQ(REveJson(EScoped::kA).GetKind(), REveJson::kUInt);
   EXPECT_EQ(REveJson(EScoped::kA).dump(), "7");
}

TEST(REveJson, UnsignedFullRange)
{
   // An unsigned value keeps its full range; a signed one stays negative.
   const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
   const REveJson u = umax;
   EXPECT_EQ(u.GetKind(), REveJson::kUInt);
   EXPECT_EQ(u.dump(), "18446744073709551615");
   EXPECT_EQ(REveJson(std::int64_t(-1)).GetKind(), REveJson::kInt);
   EXPECT_EQ(REveJson(std::int64_t(-1)).dump(), "-1");
   EXPECT_EQ(REveJson(std::vector<std::uint64_t>{umax, 1}).dump(), "[18446744073709551615,1]");

   // The unsigned value goes through copy, move and copy assignment.
   REveJson copy(u);
   EXPECT_EQ(copy.dump(), "18446744073709551615");
   REveJson moved(std::move(copy));
   EXPECT_EQ(moved.dump(), "18446744073709551615");
   EXPECT_EQ(copy.dump(), "null");
   REveJson assigned;
   assigned = u;
   EXPECT_EQ(assigned.dump(), "18446744073709551615");

   // Overwritten by any other value, signed integers included.
   assigned = -1;
   EXPECT_EQ(assigned.dump(), "-1");
   REveJson j;
   j["k"] = umax;
   j["k"] = -3;
   EXPECT_EQ(j.dump(), R"({"k":-3})");
   j["k"] = umax;
   j["k"] = REveJson::array();
   j["k"].push_back(-4);
   EXPECT_EQ(j.dump(), R"({"k":[-4]})");
}

TEST(REveJson, Size)
{
   // A kind and a union; a string, an array or an object is held through a pointer.
   if (sizeof(void *) == 8) {
      EXPECT_EQ(sizeof(REveJson), 16u);
   }
}

TEST(REveJson, FloatAndDouble)
{
   // A float prints as the shortest text that reads back as the same float,
   // a double as the shortest that reads back as the same double.
   EXPECT_EQ(REveJson(0.1f).GetKind(), REveJson::kFloat);
   EXPECT_EQ(REveJson(0.1f).dump(), "0.1");
   EXPECT_EQ(REveJson(static_cast<double>(0.1f)).dump(), "0.10000000149011612");
   EXPECT_EQ(REveJson(0.1).GetKind(), REveJson::kDouble);
   EXPECT_EQ(REveJson(0.1).dump(), "0.1");
   EXPECT_EQ(REveJson(1.f / 3.f).dump(), "0.33333334");
   EXPECT_EQ(REveJson(1. / 3.).dump(), "0.3333333333333333");
   EXPECT_EQ(REveJson(2.f).dump(), "2");
   EXPECT_EQ(REveJson(-1.5).dump(), "-1.5");
   EXPECT_EQ(REveJson(1e20).dump(), "1e+20");
   EXPECT_EQ(REveJson(1.5e-7f).dump(), "1.5e-07");

   for (float f : {0.1f, 1.f / 3.f, 3.14159265f, 1e-30f, 123456.789f, -2.5e10f}) {
      auto s = REveJson(f).dump();
      EXPECT_EQ(std::strtof(s.c_str(), nullptr), f) << s;
   }
}

TEST(REveJson, NanAndInfinity)
{
   EXPECT_EQ(REveJson(std::numeric_limits<double>::quiet_NaN()).dump(), "null");
   EXPECT_EQ(REveJson(std::numeric_limits<double>::infinity()).dump(), "null");
   EXPECT_EQ(REveJson(-std::numeric_limits<float>::infinity()).dump(), "null");
   EXPECT_EQ(REveJson(std::numeric_limits<float>::quiet_NaN()).dump(), "null");
}

TEST(REveJson, StringEscapes)
{
   EXPECT_EQ(REveJson("a\"b\\c").dump(), R"("a\"b\\c")");
   EXPECT_EQ(REveJson("\n\t\r\b\f").dump(), R"("\n\t\r\b\f")");
   EXPECT_EQ(REveJson(std::string("\x01\x1f\x00", 3)).dump(), R"("\u0001\u001f\u0000")");
   EXPECT_EQ(REveJson("/\x7f").dump(), "\"/\x7f\"");
}

TEST(REveJson, Utf8)
{
   // Valid UTF-8 passes through: two, three and four byte sequences.
   const std::string valid = "\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80";
   EXPECT_EQ(REveJson(valid).dump(), "\"" + valid + "\"");

   const std::string fffd = "\xef\xbf\xbd";
   // A lone continuation byte, a byte that never starts a sequence.
   EXPECT_EQ(REveJson("a\x80z").dump(), "\"a" + fffd + "z\"");
   EXPECT_EQ(REveJson("a\xffz").dump(), "\"a" + fffd + "z\"");
   // An overlong encoding of '/': two invalid bytes, two replacements.
   EXPECT_EQ(REveJson("\xc0\xaf").dump(), "\"" + fffd + fffd + "\"");
   // A truncated three-byte sequence is one maximal subpart.
   EXPECT_EQ(REveJson("a\xe2\x82z").dump(), "\"a" + fffd + "z\"");
   // A truncated sequence at the end of the string.
   EXPECT_EQ(REveJson("a\xf0\x9f\x98").dump(), "\"a" + fffd + "\"");
   // A UTF-16 surrogate encoded in UTF-8 is invalid.
   EXPECT_EQ(REveJson("\xed\xa0\x80").dump(), "\"" + fffd + fffd + fffd + "\"");
   // Above U+10FFFF.
   EXPECT_EQ(REveJson("\xf4\x90\x80\x80").dump(), "\"" + fffd + fffd + fffd + fffd + "\"");
}

TEST(REveJson, ObjectOrderAndOverwrite)
{
   REveJson j;
   j["z"] = 1;
   j["a"] = 2;
   j["m"] = 3;
   EXPECT_EQ(j.dump(), R"({"z":1,"a":2,"m":3})");

   // Overwriting a key keeps its position.
   j["a"] = "two";
   EXPECT_EQ(j.dump(), R"({"z":1,"a":"two","m":3})");
   EXPECT_EQ(j.size(), 3u);

   // A key named by std::string and by const char* is the same key.
   j[std::string("z")] = false;
   EXPECT_EQ(j.dump(), R"({"z":false,"a":"two","m":3})");
}

TEST(REveJson, NullBecomesObjectOrArray)
{
   // As in nlohmann::json, operator[] on a null value makes an object and
   // push_back makes an array.
   REveJson o;
   EXPECT_TRUE(o.empty());
   o["k"];
   EXPECT_EQ(o.GetKind(), REveJson::kObject);
   EXPECT_EQ(o.dump(), R"({"k":null})");

   REveJson a = {};
   EXPECT_EQ(a.GetKind(), REveJson::kNull);
   a.push_back(1);
   EXPECT_EQ(a.GetKind(), REveJson::kArray);
   a.emplace_back("x");
   a.emplace_back().push_back(2.5f);
   a.back().push_back(nullptr);
   EXPECT_EQ(a.dump(), R"([1,"x",[2.5,null]])");
   EXPECT_EQ(a.size(), 3u);
   EXPECT_EQ(a.back().dump(), R"([2.5,null])");
   EXPECT_EQ(a.front().dump(), "1");

   EXPECT_EQ(REveJson::array().dump(), "[]");
   EXPECT_EQ(REveJson::object().dump(), "{}");
   EXPECT_TRUE(REveJson::array().empty());
   EXPECT_EQ(REveJson(5).size(), 1u);
}

TEST(REveJson, Nesting)
{
   REveJson j;
   j["header"]["content"] = "scene";
   j["header"]["id"] = 7u;
   j["arr"] = REveJson::array();
   for (int i = 0; i < 2; ++i) {
      REveJson e;
      e["i"] = i;
      e["v"] = std::vector<float>{0.5f, 1.f};
      j["arr"].push_back(e);
   }
   j["arr"].push_back(REveJson::object());
   EXPECT_EQ(j.dump(), R"({"header":{"content":"scene","id":7},"arr":[{"i":0,"v":[0.5,1]},{"i":1,"v":[0.5,1]},{}]})");

   // Copies are deep.
   REveJson c = j;
   c["header"]["id"] = 8;
   EXPECT_EQ(j["header"].dump(), R"({"content":"scene","id":7})");
   EXPECT_EQ(c["header"].dump(), R"({"content":"scene","id":8})");

   // A move leaves null behind, which can be assigned again.
   REveJson m = std::move(c);
   EXPECT_EQ(c.GetKind(), REveJson::kNull);
   EXPECT_EQ(m["header"]["id"].dump(), "8");
   c = "again";
   EXPECT_EQ(c.dump(), R"("again")");
}

TEST(REveJson, CopyMoveDestroy)
{
   // Every kind that owns memory, nested; run under a leak checker, a missed
   // release or a double free shows here.
   REveJson tree;
   tree["s"] = std::string(100, 'x');
   tree["a"] = {1, "two", 3.f, {4, {"five", 6.}}};
   tree["o"]["p"]["q"] = std::vector<std::string>{"a", "b"};
   const std::string text = tree.dump();

   REveJson copy(tree);
   EXPECT_EQ(copy.dump(), text);
   copy["a"].push_back("more");
   EXPECT_EQ(tree.dump(), text);

   REveJson assigned = REveJson::array();
   assigned = tree;
   EXPECT_EQ(assigned.dump(), text);
   assigned = assigned; // self-assignment
   EXPECT_EQ(assigned.dump(), text);

   REveJson moved(std::move(copy));
   EXPECT_EQ(copy.GetKind(), REveJson::kNull);
   REveJson move_assigned = 5;
   move_assigned = std::move(moved);
   EXPECT_EQ(moved.GetKind(), REveJson::kNull);
   EXPECT_EQ(move_assigned["s"].dump(), tree["s"].dump());

   // A value moved out of a part of itself.
   REveJson self = tree;
   self = std::move(self["o"]);
   EXPECT_EQ(self.dump(), R"({"p":{"q":["a","b"]}})");

   // Overwrite every kind with every other kind.
   const auto u64max = std::numeric_limits<std::uint64_t>::max();
   std::vector<REveJson> kinds = {REveJson(), true, 1, u64max, 2.f, 3., "s", REveJson::array(), tree};
   for (auto &x : kinds)
      for (auto &y : kinds) {
         REveJson z = x;
         z = y;
         EXPECT_EQ(z.dump(), y.dump());
      }
}

TEST(REveJson, Vectors)
{
   EXPECT_EQ(REveJson(std::vector<int>{1, -2, 3}).dump(), "[1,-2,3]");
   EXPECT_EQ(REveJson(std::vector<bool>{true, false}).dump(), "[true,false]");
   EXPECT_EQ(REveJson(std::vector<std::string>{"a", "b"}).dump(), R"(["a","b"])");
   EXPECT_EQ(REveJson(std::vector<double>{}).dump(), "[]");
   EXPECT_EQ(REveJson(std::vector<std::vector<int>>{{1}, {2, 3}}).dump(), "[[1],[2,3]]");
}

TEST(REveJson, InitializerList)
{
   // An initializer list is an array ...
   REveJson j;
   j["bbox"] = {-1.f, -2.f, -3.f, 1.f, 2.f, 3.5f};
   EXPECT_EQ(j.dump(), R"({"bbox":[-1,-2,-3,1,2,3.5]})");

   REveJson mixed = {1, "two", 3.0, nullptr, true};
   EXPECT_EQ(mixed.dump(), R"([1,"two",3,null,true])");

   // ... unless every element is a pair with a string first, as in nlohmann::json.
   REveJson o = {{"w", 4}, {"h", 2}, {"format", "rgba32f"}, {"v", {1, 2}}};
   EXPECT_EQ(o.GetKind(), REveJson::kObject);
   EXPECT_EQ(o.dump(), R"({"w":4,"h":2,"format":"rgba32f","v":[1,2]})");

   REveJson not_obj = {{"w", 4}, {1, 2}};
   EXPECT_EQ(not_obj.dump(), R"([["w",4],[1,2]])");
}

TEST(REveJson, Indent)
{
   REveJson j;
   j["a"] = 1;
   j["b"] = {1, 2};
   j["c"] = REveJson::array();
   j["d"] = REveJson::object();
   j["e"]["f"] = "g";
   EXPECT_EQ(j.dump(2), "{\n"
                        "  \"a\": 1,\n"
                        "  \"b\": [\n"
                        "    1,\n"
                        "    2\n"
                        "  ],\n"
                        "  \"c\": [],\n"
                        "  \"d\": {},\n"
                        "  \"e\": {\n"
                        "    \"f\": \"g\"\n"
                        "  }\n"
                        "}");
   EXPECT_EQ(j["b"].dump(0), "[\n1,\n2\n]");
}

TEST(REveJson, DumpTo)
{
   REveJson j = {1, 2};
   std::string out = "prefix ";
   j.DumpTo(out);
   EXPECT_EQ(out, "prefix [1,2]");
}
