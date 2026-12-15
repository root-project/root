#include "TMath.h"
#include "Math/ProbFuncMathCore.h"

#include "gtest/gtest.h"

// TMath::ChisquareQuantile must invert the chi-square cdf also deep in the lower
// tail, where the starting approximation is poor and several iterations are needed.
TEST(TMath, ChisquareQuantileInvertsCdf)
{
   for (double ndf : {1., 2., 5., 10., 20., 25., 30., 40., 100.}) {
      for (double p : {1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.5, 0.99}) {
         const double x = TMath::ChisquareQuantile(p, ndf);
         EXPECT_NEAR(ROOT::Math::chisquared_cdf(x, ndf) / p, 1., 1e-6) << "p = " << p << ", ndf = " << ndf;
      }
   }
}
