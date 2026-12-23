// Tests for the FlexibleInterpVar

#include <RooArgList.h>
#include <RooRealVar.h>
#include <RooStats/HistFactory/FlexibleInterpVar.h>

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

/// Interpolation code 5 must stay finite inside the interpolation region
/// (|alpha| < 1) also for a negative low variation, where std::log(low) is NaN.
TEST(FlexibleInterpVar, Code5NegativeLowVariation)
{
   RooRealVar alpha{"alpha", "alpha", 0.0, -5.0, 5.0};

   for (double lo : {0.0, -0.2}) {
      RooStats::HistFactory::FlexibleInterpVar f{
         "f", "f", RooArgList{alpha}, 1.0, std::vector<double>{lo}, std::vector<double>{1.2}, std::vector<int>{5}};

      for (double x : {-0.5, 0.0, 0.5}) {
         alpha.setVal(x);
         EXPECT_TRUE(std::isfinite(f.getVal())) << "lo=" << lo << " alpha=" << x;
      }
      alpha.setVal(0.0);
      EXPECT_DOUBLE_EQ(f.getVal(), 1.0) << "lo=" << lo;
   }

   // Reference values from an independent implementation of the HS3 specification
   RooStats::HistFactory::FlexibleInterpVar f{
      "f", "f", RooArgList{alpha}, 1.0, std::vector<double>{-0.2}, std::vector<double>{1.2}, std::vector<int>{5}};
   const double refs[] = {0.167687294984308, 1.0, 1.215148483692586};
   const double xs[] = {-0.5, 0.0, 0.5};
   for (int i = 0; i < 3; ++i) {
      alpha.setVal(xs[i]);
      EXPECT_NEAR(f.getVal(), refs[i], 1e-12) << "alpha=" << xs[i];
   }
}

/// The same for a negative high variation: the interpolation is symmetric under the exchange of the low and the
/// high variation together with alpha -> -alpha.
TEST(FlexibleInterpVar, Code5NegativeHighVariation)
{
   RooRealVar alpha{"alpha", "alpha", 0.0, -5.0, 5.0};

   RooStats::HistFactory::FlexibleInterpVar f{
      "f", "f", RooArgList{alpha}, 1.0, std::vector<double>{1.2}, std::vector<double>{-0.2}, std::vector<int>{5}};
   const double refs[] = {1.215148483692586, 1.0, 0.167687294984308};
   const double xs[] = {-0.5, 0.0, 0.5};
   for (int i = 0; i < 3; ++i) {
      alpha.setVal(xs[i]);
      EXPECT_NEAR(f.getVal(), refs[i], 1e-12) << "alpha=" << xs[i];
   }
}
