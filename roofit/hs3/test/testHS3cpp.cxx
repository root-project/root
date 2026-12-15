// Tests for the part of RooFitHS3 that is independent of ROOT (the "hs3cpp" object library): the typed representation
// of HS3 documents, the upgrade of documents that older versions of RooFit wrote, the parser and the validator.
//
// This test must not depend on RooFit. It only reads documents from JSON strings and checks the typed documents and
// the diagnostics.

#include "HS3Document.h"

#include <RooFit/Detail/JSONInterface.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using RooFit::Detail::JSONTree;
namespace HS3 = RooFit::HS3;

namespace {

/// A document read like RooJSONFactoryWSTool reads it: upgraded, parsed and, if there are no errors, validated. The
/// validation is strict for documents that follow HS3 0.3 or later.
struct ReadDocument {
   explicit ReadDocument(std::string const &json) : tree{JSONTree::create(json)}
   {
      HS3::upgradeDocument(tree->rootnode(), diagnostics);
      RooFit::HS3Document parsed = HS3::parseDocument(tree->rootnode(), diagnostics);
      if (!HS3::hasErrors(diagnostics)) {
         HS3::ValidateOptions options;
         options.strict = !(parsed.metadata.version < HS3::Version{0, 3});
         options.isExternal = [](std::string const &) { return false; };
         validated = HS3::validate(std::move(parsed), diagnostics, options);
      }
   }

   /// The number of diagnostics of the severity whose message contains `text`.
   std::size_t count(HS3::Diagnostic::Severity severity, std::string const &text) const
   {
      return std::count_if(diagnostics.begin(), diagnostics.end(), [&](HS3::Diagnostic const &d) {
         return d.severity == severity && d.message.find(text) != std::string::npos;
      });
   }

   std::string messages() const
   {
      std::string out;
      for (auto const &d : diagnostics) {
         out += (d.severity == HS3::Diagnostic::Severity::Error ? "error: " : "warning: ") + d.path + ": " + d.message +
                "\n";
      }
      return out;
   }

   /// The normsys modifiers of all samples of the HistFactory distribution, by name.
   std::map<std::string, HS3::NormSys> normsys(std::string const &distribution) const
   {
      std::map<std::string, HS3::NormSys> out;
      for (auto const &dist : validated->doc().distributions) {
         if (dist.name != distribution) {
            continue;
         }
         for (auto const &sample : std::get<HS3::HistFactoryDist>(dist.body).samples) {
            for (auto const &modifier : sample.modifiers) {
               if (auto const *m = std::get_if<HS3::NormSys>(&modifier)) {
                  out.emplace(m->name, *m);
               }
            }
         }
      }
      return out;
   }

   std::unique_ptr<JSONTree> tree;
   HS3::Diagnostics diagnostics;
   std::optional<RooFit::ValidatedHS3Document> validated;
};

/// A document with a HistFactory distribution "model" of one sample with the given modifiers.
std::string histFactoryDocument(std::string const &version, std::string const &modifiers)
{
   return R"({"metadata": {"hs3_version": ")" + version + R"("},
      "distributions": [{"name": "model", "type": "histfactory_dist",
         "axes": [{"name": "x", "min": 0.0, "max": 2.0, "nbins": 2}],
         "samples": [{"name": "sig", "data": {"contents": [10.0, 20.0]}, "modifiers": [)" +
          modifiers + "]}]}]}";
}

/// A normsys modifier as older versions of RooFit wrote it. Without a code, it has the implicit default code 4.
std::string legacyNormSys(std::string const &name, double lo, double hi, std::optional<int> code = 1)
{
   return R"({"name": ")" + name + R"(", "parameter": "alpha_)" + name + R"(", "type": "normsys", )" +
          (code ? R"("interpolation": )" + std::to_string(*code) + ", " : std::string{}) + R"("data": {"lo": )" +
          std::to_string(lo) + R"(, "hi": )" + std::to_string(hi) + "}}";
}

constexpr auto Warning = HS3::Diagnostic::Severity::Warning;
constexpr auto Error = HS3::Diagnostic::Severity::Error;

} // namespace

// Documents before HS3 0.3 have normsys modifiers with a multiplicative interpolation whose "hi" and "lo" are relative
// deviations from 1, which RooFit took as factors and so evaluated to NaN if one of them was negative. If the midpoint
// of "hi" and "lo" is closer to 0 than to 1, they are read as the factors 1 + hi and 1 + lo.
TEST(HS3Upgrade, LegacyRelativeMultiplicativeAnchors)
{
   const std::string modifiers = legacyNormSys("relative", 0.03, -0.03) + "," + legacyNormSys("positive", 0.0001, 0.1) +
                                 "," + legacyNormSys("factors", 0.9, 1.1) + "," +
                                 legacyNormSys("doubtful_relative", 0.1, 0.5) + "," +
                                 legacyNormSys("doubtful_factors", 0.4, 0.6) + "," +
                                 // The polynomial interpolation with exponential extrapolation is multiplicative too.
                                 legacyNormSys("poly6", -0.05, 0.05, 4) + "," +
                                 legacyNormSys("implicit_default", 0.0001, 0.1, std::nullopt) + "," +
                                 // The additive interpolation is not affected.
                                 legacyNormSys("additive", -0.05, 0.05, 0);
   ReadDocument doc{histFactoryDocument("0.2", modifiers)};
   ASSERT_TRUE(doc.validated) << doc.messages();
   EXPECT_EQ(doc.count(Warning, "closer to 0 than to 1"), 1u) << doc.messages();
   EXPECT_EQ(doc.count(Warning, "it is unclear whether they are factors"), 2u) << doc.messages();

   // The factors (lo, hi) by modifier.
   const std::map<std::string, std::pair<double, double>> expected{
      {"relative", {1.03, 0.97}},          {"positive", {1.0001, 1.1}},      {"factors", {0.9, 1.1}},
      {"doubtful_relative", {1.1, 1.5}},   {"doubtful_factors", {0.4, 0.6}}, {"poly6", {0.95, 1.05}},
      {"implicit_default", {1.0001, 1.1}}, {"additive", {-0.05, 0.05}}};
   const auto normsys = doc.normsys("model");
   ASSERT_EQ(normsys.size(), expected.size());
   for (auto const &[name, factors] : expected) {
      SCOPED_TRACE(name);
      ASSERT_EQ(normsys.count(name), 1u);
      EXPECT_DOUBLE_EQ(normsys.at(name).lo, factors.first);
      EXPECT_DOUBLE_EQ(normsys.at(name).hi, factors.second);
   }
}

// An exponential response can't pass through a factor <= 0. Documents that follow HS3 0.3 are rejected, older ones are
// read with a warning.
TEST(HS3Validate, ExponentialInterpolationOfNonPositiveFactors)
{
   ReadDocument v03{histFactoryDocument("0.3", R"(
      {"name": "relative", "parameters": ["alpha_relative"], "type": "normsys", "constraints": [null],
       "interpolation": {"type": "mult", "in": "exp", "out": null}, "data": {"lo": 0.03, "hi": -0.03}})")};
   EXPECT_FALSE(v03.validated);
   EXPECT_EQ(v03.count(Error, "normsys modifier 'relative' has an exponential interpolation, which is not defined"), 1u)
      << v03.messages();

   // In older documents, a midpoint closer to 1 keeps the factors, so a factor of 0 remains.
   ReadDocument v02{histFactoryDocument("0.2", legacyNormSys("zero", 0.0, 1.5))};
   ASSERT_TRUE(v02.validated) << v02.messages();
   EXPECT_EQ(v02.count(Warning, "normsys modifier 'zero' has an exponential interpolation, which is not defined"), 1u)
      << v02.messages();
}
