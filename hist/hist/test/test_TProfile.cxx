#include "gtest/gtest.h"

#include "TProfile.h"
#include "TProfile2D.h"
#include "TProfile3D.h"
#include "TRandom.h"
#include "TMath.h"
#include "Math/DistFuncMathCore.h"
#include "ROOT/TestSupport.hxx"

#include <cmath>

template <typename T>
void runTest(T const &reference, T const &sameDistr, T const &differentDistr, T const &scaledDistr)
{
   EXPECT_EQ(reference.Chi2Test(&sameDistr), reference.Chi2Test(&sameDistr, "P WW"));
   EXPECT_EQ(reference.Chi2Test(&sameDistr),
             reference.Chi2Test(&sameDistr, "WW UW")); // Need more than just the default option
   EXPECT_EQ(reference.Chi2Test(&sameDistr), reference.Chi2Test(&sameDistr, "UW"));
   EXPECT_EQ(reference.Chi2Test(&sameDistr), reference.Chi2Test(&sameDistr, "UU"));
   EXPECT_EQ(reference.Chi2Test(&sameDistr), reference.Chi2Test(&sameDistr, "UU"));

   const double probSuccess = reference.Chi2Test(&sameDistr, "P");
   EXPECT_GT(probSuccess, 0.1);
   EXPECT_LE(probSuccess, 1.);
   const double probFail = reference.Chi2Test(&differentDistr, "P");
   EXPECT_LT(probFail, 0.01);
   const double probScaled = reference.Chi2Test(&scaledDistr, "P");
   EXPECT_LT(probScaled, 0.01);
}

TEST(TProfile, Chi2Test)
{
   TProfile reference("reference", "reference", 10, 0, 10);
   TProfile sameDistr("sameDistr", "sameDistr", 10, 0, 10);
   TProfile differentDistr("differentDistr", "differentDistr", 10, 0, 10);
   TProfile scaledDistr("scaledDistr", "scaledDistr", 10, 0, 10);

   gRandom->SetSeed(1);
   for (unsigned int i = 0; i < 500; i++) {
      const double x = gRandom->Uniform(10.);
      reference.Fill(x, gRandom->Gaus(5 + x / 2, 5.));
      sameDistr.Fill(x, gRandom->Gaus(5 + x / 2, 5.));
      differentDistr.Fill(x, gRandom->Gaus(20, 1.));
      scaledDistr.Fill(x, 2. * gRandom->Gaus(5 + x / 2, 5.));
   }

   runTest(reference, sameDistr, differentDistr, scaledDistr);
}

TEST(TProfile, Chi2TestWithWrongErrors)
{
   TProfile reference("reference", "reference", 10, 0, 10);
   reference.Fill(1, 2);
   reference.Fill(1, 3);

   for (auto err : {"s", "i", "g"}) {
      ROOT::TestSupport::CheckDiagsRAII checkDiag(kError, "TProfile::Chi2TestX", "error of mean", false);

      TProfile sameDistr("sameDistr", "sameDistr", 10, 0, 10, err);
      sameDistr.Fill(1, 2);
      sameDistr.Fill(1, 3);

      reference.Chi2Test(&sameDistr);
   }
}

TEST(TProfile3D, BufferEmptyFindsAutomaticZLimits)
{
   TProfile3D profile("profile", "", 4, 0, 4, 5, 0, 10, 3, 0, 0);
   for (double z : {101., 115., 139.})
      profile.Fill(0.5, 1., z, 2.);
   profile.BufferEmpty();

   EXPECT_EQ(4, profile.GetNbinsX());
   EXPECT_DOUBLE_EQ(0., profile.GetXaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(4., profile.GetXaxis()->GetXmax());
   EXPECT_EQ(5, profile.GetNbinsY());
   EXPECT_DOUBLE_EQ(0., profile.GetYaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(10., profile.GetYaxis()->GetXmax());

   const auto *zaxis = profile.GetZaxis();
   EXPECT_LT(zaxis->GetXmin(), zaxis->GetXmax());
   for (double z : {101., 139.}) {
      EXPECT_GE(zaxis->FindFixBin(z), 1);
      EXPECT_LE(zaxis->FindFixBin(z), zaxis->GetNbins());
   }
   for (int zbin : {0, zaxis->GetNbins() + 1})
      for (int xbin = 0; xbin <= profile.GetNbinsX() + 1; ++xbin)
         for (int ybin = 0; ybin <= profile.GetNbinsY() + 1; ++ybin)
            EXPECT_DOUBLE_EQ(0., profile.GetBinEntries(profile.GetBin(xbin, ybin, zbin)));
   EXPECT_NEAR((101. + 115. + 139.) / 3., profile.GetMean(3), 1e-9);
}

TEST(TProfile3D, BufferEmptyPreservesFixedYAndZLimits)
{
   TProfile3D profile("profile", "", 4, 0, 0, 5, 0, 10, 3, 0, 30);
   for (double x : {101., 115., 139.})
      profile.Fill(x, 1., 5., 2.);
   profile.BufferEmpty();

   EXPECT_LT(profile.GetXaxis()->GetXmin(), profile.GetXaxis()->GetXmax());
   EXPECT_EQ(5, profile.GetNbinsY());
   EXPECT_DOUBLE_EQ(0., profile.GetYaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(10., profile.GetYaxis()->GetXmax());
   EXPECT_EQ(3, profile.GetNbinsZ());
   EXPECT_DOUBLE_EQ(0., profile.GetZaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(30., profile.GetZaxis()->GetXmax());
}

TEST(TProfile3D, BufferEmptyKeepsFixedLimitsWhenExtending)
{
   TProfile3D profile("profile", "", 4, 0, 4, 5, 0, 10, 3, 0, 0);
   profile.SetCanExtend(TH1::kAllAxes);
   for (double z : {101., 115., 139.})
      profile.Fill(0.5, 1., z, 2.);
   profile.BufferEmpty();

   EXPECT_EQ(4, profile.GetNbinsX());
   EXPECT_DOUBLE_EQ(0., profile.GetXaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(4., profile.GetXaxis()->GetXmax());
   EXPECT_EQ(5, profile.GetNbinsY());
   EXPECT_DOUBLE_EQ(0., profile.GetYaxis()->GetXmin());
   EXPECT_DOUBLE_EQ(10., profile.GetYaxis()->GetXmax());
   EXPECT_LT(profile.GetZaxis()->GetXmin(), profile.GetZaxis()->GetXmax());

   double inRange = 0.;
   for (int xbin = 1; xbin <= profile.GetNbinsX(); ++xbin)
      for (int ybin = 1; ybin <= profile.GetNbinsY(); ++ybin)
         for (int zbin = 1; zbin <= profile.GetNbinsZ(); ++zbin)
            inRange += profile.GetBinEntries(profile.GetBin(xbin, ybin, zbin));
   EXPECT_DOUBLE_EQ(3., inRange);
   EXPECT_NEAR(0.5, profile.GetMean(1), 1e-9);
   EXPECT_NEAR((101. + 115. + 139.) / 3., profile.GetMean(3), 1e-9);
}

TEST(TProfile, ScaleScalesMeanAndStdDevOfY)
{
   TProfile p("p", "p", 10, 0, 10);
   p.Fill(1, 2);
   p.Fill(2, 4);
   p.Scale(3);
   EXPECT_DOUBLE_EQ(p.GetBinContent(3), 12);
   EXPECT_DOUBLE_EQ(p.GetMean(2), 9);
   EXPECT_DOUBLE_EQ(p.GetStdDev(2), 3);
}

TEST(TProfile, ScaleScalesBufferedEntries)
{
   TProfile p("p", "p", 10, 0, 10);
   p.SetBuffer(100);
   p.Fill(1, 2);
   p.Fill(2, 4);
   p.Scale(3);
   EXPECT_DOUBLE_EQ(p.GetBinContent(2), 6);
   EXPECT_DOUBLE_EQ(p.GetBinContent(3), 12);
   EXPECT_DOUBLE_EQ(p.GetMean(2), 9);
}

TEST(TProfile2D, ScaleScalesMeanAndStdDevOfZ)
{
   TProfile2D p("p", "p", 10, 0, 10, 10, 0, 10);
   p.Fill(1, 1, 2);
   p.Fill(2, 2, 4);
   p.Scale(3);
   EXPECT_DOUBLE_EQ(p.GetMean(3), 9);
   EXPECT_DOUBLE_EQ(p.GetStdDev(3), 3);
}

TEST(TProfile3D, ScaleScalesSumsOfT)
{
   TProfile3D p("p", "p", 10, 0, 10, 10, 0, 10, 10, 0, 10);
   p.Fill(1, 1, 1, 2);
   p.Fill(2, 2, 2, 4);
   p.Scale(3);
   Double_t stats[TH1::kNstat];
   p.GetStats(stats);
   EXPECT_DOUBLE_EQ(stats[11], 18);  // 3 * (2 + 4)
   EXPECT_DOUBLE_EQ(stats[12], 180); // 9 * (4 + 16)
}

TEST(TProfile2D, Chi2Test)
{
   TProfile2D reference("reference", "reference", 10, 0, 10, 10, 0, 10);
   TProfile2D sameDistr("sameDistr", "sameDistr", 10, 0, 10, 10, 0, 10);
   TProfile2D differentDistr("differentDistr", "differentDistr", 10, 0, 10, 10, 0, 10);
   TProfile2D scaledDistr("scaledDistr", "scaledDistr", 10, 0, 10, 10, 0, 10);

   gRandom->SetSeed(2);
   for (unsigned int i = 0; i < 1000; i++) {
      const double x = gRandom->Uniform(10.);
      reference.Fill(x, x + 1., gRandom->Gaus(5 + x / 2, 5.));
      sameDistr.Fill(x, x + 1., gRandom->Gaus(5 + x / 2, 5.));
      differentDistr.Fill(x, x + 1., gRandom->Gaus(20, 1.));
      scaledDistr.Fill(x, x + 1., 2. * gRandom->Gaus(5 + x / 2, 5.));
   }

   runTest(reference, sameDistr, differentDistr, scaledDistr);
}

TEST(TProfile3D, GetStatsHonoursZRange)
{
   TProfile3D profile("profile", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
   profile.Fill(0.5, 1., 5., 1.);
   profile.Fill(3.5, 9., 25., 1.);
   profile.GetZaxis()->SetRange(1, 1);

   EXPECT_DOUBLE_EQ(0.5, profile.GetMean(1));
   EXPECT_DOUBLE_EQ(1., profile.GetMean(2));
   EXPECT_DOUBLE_EQ(5., profile.GetMean(3));
}

TEST(TProfile3D, GetStatsHonoursStatOverflowsWithZRange)
{
   TProfile3D profile("profile", "", 2, 0, 4, 3, 0, 12, 4, 0, 40);
   profile.SetStatOverflows(TH1::kConsider);
   profile.Fill(-1., 2., 5., 4.);
   profile.Fill(1., 2., 5., 8.);
   profile.GetZaxis()->SetRange(1, 1);

   double stats[13] = {};
   profile.GetStats(stats);
   EXPECT_DOUBLE_EQ(2., stats[0]);
   EXPECT_DOUBLE_EQ(0., profile.GetMean(1));
}

TEST(TProfile3D, Chi2Test)
{
   TProfile3D reference("reference", "reference", 10, 0, 10, 11, 0, 11, 12, 0, 12);
   TProfile3D sameDistr("sameDistr", "sameDistr", 10, 0, 10, 11, 0, 11, 12, 0, 12);
   TProfile3D differentDistr("differentDistr", "differentDistr", 10, 0, 10, 11, 0, 11, 12, 0, 12);
   TProfile3D scaledDistr("scaledDistr", "scaledDistr", 10, 0, 10, 11, 0, 11, 12, 0, 12);

   gRandom->SetSeed(1);
   for (unsigned int i = 0; i < 1000; i++) {
      const double x = gRandom->Uniform(10.);
      reference.Fill(x, x + 1., x + 2., gRandom->Gaus(5 + x / 2, 5.));
      sameDistr.Fill(x, x + 1., x + 2., gRandom->Gaus(5 + x / 2, 5.));
      differentDistr.Fill(x, x + 1., x + 2., gRandom->Gaus(20, 1.));
      scaledDistr.Fill(x, x + 1., x + 2., 2. * gRandom->Gaus(5 + x / 2, 5.));
   }

   runTest(reference, sameDistr, differentDistr, scaledDistr);
}

TEST(TProfile2D, DivideStatistics)
{
   TProfile2D target("target", "", 4, 0, 4, 5, 0, 10);
   TProfile2D denominator("denominator", "", 4, 0, 4, 5, 0, 10);
   target.Fill(0.5, 1., 2.);
   target.Fill(3.5, 9., 1.);
   denominator.Fill(0.5, 1., 1.);

   ASSERT_TRUE(target.Divide(&denominator));
   EXPECT_DOUBLE_EQ(0.5, target.GetMean(1));
   EXPECT_DOUBLE_EQ(1., target.GetMean(2));
}

TEST(TProfile2D, DivideTwoProfilesStatistics)
{
   TProfile2D numerator("numerator", "", 4, 0, 4, 5, 0, 10);
   TProfile2D denominator("denominator", "", 4, 0, 4, 5, 0, 10);
   TProfile2D target("target", "", 4, 0, 4, 5, 0, 10);
   numerator.Fill(0.5, 1., 2.);
   denominator.Fill(0.5, 1., 1.);
   target.Fill(3.5, 9., 1.);

   ASSERT_TRUE(target.Divide(&numerator, &denominator));
   EXPECT_DOUBLE_EQ(0.5, target.GetMean(1));
   EXPECT_DOUBLE_EQ(1., target.GetMean(2));
}

TEST(TProfile3D, DivideStatistics)
{
   TProfile3D target("target", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
   TProfile3D denominator("denominator", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
   target.Fill(0.5, 1., 25., 2.);
   target.Fill(0.5, 1., 5., 2.);
   target.Fill(3.5, 9., 5., 1.);
   denominator.Fill(0.5, 1., 25., 1.);
   denominator.Fill(0.5, 1., 5., 1.);

   ASSERT_TRUE(target.Divide(&denominator));
   EXPECT_DOUBLE_EQ(0.5, target.GetMean(1));
   EXPECT_DOUBLE_EQ(1., target.GetMean(2));
   EXPECT_DOUBLE_EQ(15., target.GetMean(3));
   EXPECT_DOUBLE_EQ(10., target.GetStdDev(3));
}

TEST(TProfile3D, DivideTwoProfilesStatistics)
{
   for (bool prefill : {false, true}) {
      SCOPED_TRACE(prefill);
      TProfile3D numerator("numerator", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
      TProfile3D denominator("denominator", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
      TProfile3D target("target", "", 4, 0, 4, 5, 0, 10, 3, 0, 30);
      numerator.Fill(0.5, 1., 25., 2.);
      denominator.Fill(0.5, 1., 25., 1.);
      if (prefill)
         target.Fill(3.5, 9., 5., 1.);

      ASSERT_TRUE(target.Divide(&numerator, &denominator));
      EXPECT_DOUBLE_EQ(0.5, target.GetMean(1));
      EXPECT_DOUBLE_EQ(1., target.GetMean(2));
      EXPECT_DOUBLE_EQ(25., target.GetMean(3));
   }
}

namespace {
/// Welch-calibrated z for one bin, computed independently from the implementation.
/// Takes unbiased sample variances s1sq, s2sq and the numbers of entries.
double expectedZ(double m1, double s1sq, double n1, double m2, double s2sq, double n2)
{
   const double e1sq = n1 > 1 ? s1sq / n1 : 0.;
   const double e2sq = n2 > 1 ? s2sq / n2 : 0.;
   const double ssq = e1sq + e2sq;
   const double t = (m1 - m2) / std::sqrt(ssq);
   double denom = 0.;
   if (e1sq > 0)
      denom += e1sq * e1sq / (n1 - 1);
   if (e2sq > 0)
      denom += e2sq * e2sq / (n2 - 1);
   const double nu = ssq * ssq / denom;
   // Precise in the far tails, unlike tdistribution_cdf_c()
   const double q = 0.5 * ROOT::Math::inc_beta(nu / (nu + t * t), 0.5 * nu, 0.5);
   const double z = ROOT::Math::normal_quantile_c(q, 1.);
   return t > 0 ? z : -z;
}
} // namespace

// Example from https://root-forum.cern.ch/t/tprofile-chi2test-is-scale-invariant/64987
// p2 = 2 * p1 must be incompatible. The histogram test would claim perfect compatibility.
TEST(TProfile, Chi2TestNotScaleInvariant)
{
   TProfile p1("p1", "p1", 3, 0, 3);
   TProfile p2("p2", "p2", 3, 0, 3);
   for (int bin = 0; bin < 3; ++bin) {
      const double mean = 10. * (bin + 1);
      for (int i = 0; i < 100; ++i) {
         const double y = mean + (i % 2 ? 1. : -1.);
         p1.Fill(bin + 0.5, y);
         p2.Fill(bin + 0.5, 2. * y);
      }
   }

   Double_t chi2 = 0;
   Int_t ndf = 0, igood = -1;
   const double prob = p1.Chi2TestX(&p2, chi2, ndf, igood, "");
   EXPECT_EQ(ndf, 3);
   EXPECT_EQ(igood, 0);
   EXPECT_LT(prob, 1.E-200);
   EXPECT_GT(chi2, 1000.);

   double expectedChi2 = 0.;
   for (int bin = 1; bin <= 3; ++bin) {
      // Unbiased sample variances: 100/99 * 1 and 100/99 * 4
      const double z = expectedZ(p1.GetBinContent(bin), 100. / 99., 100, p2.GetBinContent(bin), 400. / 99., 100);
      expectedChi2 += z * z;
   }
   EXPECT_NEAR(chi2, expectedChi2, 1.E-6 * expectedChi2);
   EXPECT_DOUBLE_EQ(p1.Chi2Test(&p2, "CHI2"), chi2);
   EXPECT_DOUBLE_EQ(p1.Chi2Test(&p2, "CHI2/NDF"), chi2 / 3.);

   // If the profiles are converted to histograms, they should be identical (up to a scale difference):
   std::unique_ptr<TH1D> h1{p1.ProjectionX("h1")};
   std::unique_ptr<TH1D> h2{p2.ProjectionX("h2")};
   EXPECT_NEAR(h1->Chi2Test(h2.get(), "WW CHI2"), 0., 1.E-9);
}

TEST(TProfile, Chi2TestMeansAroundZero)
{
   // Means around zero should be compatible
   TProfile p1("p1", "p1", 10, 0, 10);
   TProfile p2("p2", "p2", 10, 0, 10);
   gRandom->SetSeed(2);
   for (int i = 0; i < 100000; ++i) {
      p1.Fill(gRandom->Uniform(10.), gRandom->Gaus(0., 1.));
      p2.Fill(gRandom->Uniform(10.), gRandom->Gaus(0., 1.));
   }
   EXPECT_GT(p1.Chi2Test(&p2), 0.05);

   // With a slightly higher mean, expect rejection
   TProfile p3("p3", "p3", 10, 0, 10);
   for (int i = 0; i < 100000; ++i)
      p3.Fill(gRandom->Uniform(10.), gRandom->Gaus(0.1, 1.));
   EXPECT_LT(p1.Chi2Test(&p3), 1.E-6);
}

// With few entries per bin, the rate of false rejections must match the significance level.
TEST(TProfile, Chi2TestCalibrationLowStatistics)
{
   constexpr int nTrials = 4000;
   constexpr int nBins = 5;
   constexpr int nEntries = 4;
   constexpr double pValue = 0.05;
   int rejected = 0;
   int rejectedNaive = 0;

   gRandom->SetSeed(3);
   // Low effective entry warnings are expected:
   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.optionalDiag(kInfo, "TProfile::Chi2TestX", "effective entries", false);

   for (int trial = 0; trial < nTrials; ++trial) {
      TProfile p1("p1", "p1", nBins, 0, nBins);
      TProfile p2("p2", "p2", nBins, 0, nBins);
      for (int bin = 0; bin < nBins; ++bin) {
         for (int i = 0; i < nEntries; ++i) {
            p1.Fill(bin + 0.5, gRandom->Gaus(3., 1.));
            p2.Fill(bin + 0.5, gRandom->Gaus(3., 2.));
         }
      }
      Double_t chi2;
      Int_t ndf, igood;
      if (p1.Chi2TestX(&p2, chi2, ndf, igood, "") < pValue)
         ++rejected;
      EXPECT_EQ(igood, 3) << "Both profiles should signal low stats";

      double naive = 0.;
      for (int bin = 1; bin <= nBins; ++bin) {
         const double d = p1.GetBinContent(bin) - p2.GetBinContent(bin);
         naive += d * d / (std::pow(p1.GetBinError(bin), 2) + std::pow(p2.GetBinError(bin), 2));
      }
      if (TMath::Prob(naive, nBins) < pValue)
         ++rejectedNaive;
   }

   const double rejectionRate = static_cast<double>(rejected) / nTrials;
   const double rejectionRateNaive = static_cast<double>(rejectedNaive) / nTrials;
   EXPECT_NEAR(rejectionRate, pValue, 0.01);
   EXPECT_GT(rejectionRateNaive, 2. * pValue); // The uncalibrated sum is expected to reject much more
}

TEST(TProfile, Chi2TestExactValue)
{
   TProfile p1("p1", "p1", 1, 0, 1);
   TProfile p2("p2", "p2", 1, 0, 1);
   for (double y : {1., 2., 3.})
      p1.Fill(0.5, y);
   for (double y : {4., 6.})
      p2.Fill(0.5, y);

   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kInfo, "TProfile::Chi2TestX", "There is a bin in the first profile", false);
   diags.requiredDiag(kInfo, "TProfile::Chi2TestX", "There is a bin in the second profile", false);

   Double_t chi2;
   Int_t ndf, igood;
   Double_t res[1];
   const double prob = p1.Chi2TestX(&p2, chi2, ndf, igood, "", res);
   const double z = expectedZ(2., 1., 3, 5., 2., 2);
   EXPECT_EQ(ndf, 1);
   EXPECT_EQ(igood, 3);
   EXPECT_NEAR(res[0], z, 1.E-9);
   EXPECT_LT(res[0], 0.);
   EXPECT_NEAR(chi2, z * z, 1.E-9);
   EXPECT_NEAR(prob, TMath::Prob(z * z, 1), 1.E-9);
   // The two-sided p-value of the Welch test
   EXPECT_NEAR(prob, 2. * ROOT::Math::tdistribution_cdf_c(3. / std::sqrt(1. / 3. + 1.), (16. / 9.) / (1. / 18. + 1.)),
               1.E-9);
}

TEST(TProfile, Chi2TestOneSidedAndZeroErrorBins)
{
   TProfile p1("p1", "p1", 4, 0, 4);
   TProfile p2("p2", "p2", 4, 0, 4);
   gRandom->SetSeed(4);
   for (int i = 0; i < 1000; ++i) {
      p1.Fill(0.5, gRandom->Gaus(1., 1.));
      p2.Fill(0.5, gRandom->Gaus(1., 1.));
   }
   // Bin 2: only in p1
   p1.Fill(1.5, 3.);
   p1.Fill(1.5, 4.);
   // Bin 3: single entry (zero error) in p1, three entries in p2
   p1.Fill(2.5, 5.);
   for (double y : {1., 2., 3.})
      p2.Fill(2.5, y);
   // Bin 4: empty in both

   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kInfo, "TProfile::Chi2TestX", "1 bin(s) with entries in only one of the two profiles", false);
   diags.optionalDiag(kInfo, "TProfile::Chi2TestX", "effective entries", false);

   Double_t chi2;
   Int_t ndf, igood;
   Double_t res[4] = {-1., -1., -1., -1.};
   p1.Chi2TestX(&p2, chi2, ndf, igood, "", res);
   EXPECT_EQ(ndf, 2);
   EXPECT_EQ(res[1], 0.);
   EXPECT_EQ(res[3], 0.);
   // Bin 3: Welch with nu from p2 only (nu = 2)
   const double t = 3. / std::sqrt(1. / 3.);
   const double z = ROOT::Math::normal_quantile_c(ROOT::Math::tdistribution_cdf_c(t, 2.), 1.);
   EXPECT_NEAR(res[2], z, 1.E-9);
   EXPECT_NE(res[0], 0.);
   EXPECT_NEAR(chi2, res[0] * res[0] + res[2] * res[2], 1.E-9);
}

TEST(TProfile, Chi2TestBothErrorsZero)
{
   TProfile p1("p1", "p1", 1, 0, 1);
   TProfile p2("p2", "p2", 1, 0, 1);
   p1.Fill(0.5, 1.);
   p2.Fill(0.5, 2.);

   ROOT::TestSupport::CheckDiagsRAII diags(kError, "TProfile::Chi2TestX", "zero errors", false);
   EXPECT_EQ(p1.Chi2Test(&p2), 0.);
}
