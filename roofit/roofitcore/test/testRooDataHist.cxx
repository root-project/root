// Tests for the RooDataHist
// Authors: Stephan Hageboeck, CERN  01/2019
//          Jonas Rembser, CERN 02/2021

#include "RooAbsBinning.h"
#include "RooDataHist.h"
#include "RooGlobalFunc.h"
#include "RooRealVar.h"
#include "RooHelpers.h"
#include "RooCategory.h"
#include "RooHistFunc.h"
#include "RooHistPdf.h"
#include "RooAbsArg.h"
#include "RooDataSet.h"
#include "RooRandom.h"
#include "RooUniformBinning.h"
#include "RooFit/Detail/MathFuncs.h"
#include "RooFit/Detail/NormalizationHelpers.h"
#include "RooFit/Evaluator.h"

#include "TH1D.h"
#include "TH2D.h"
#include "TH3D.h"
#include "TMath.h"
#include "TFile.h"

#include "gtest_wrapper.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

/// ROOT-8163
/// The RooDataHist warns that it has to adjust the binning of x to the next bin boundary
/// although the boundaries match perfectly.
TEST(RooDataHist, BinningRangeCheck_8163)
{
   RooHelpers::HijackMessageStream hijack(RooFit::INFO, RooFit::DataHandling, "dataHist");

   RooRealVar x("x", "x", 0., 1.);
   TH1D hist("hist", "", 10, 0., 1.);

   RooDataHist dataHist("dataHist", "", RooArgList(x), &hist);
   EXPECT_TRUE(hijack.str().empty()) << "Messages issued were: " << hijack.str();
}

double computePoissonUpper(double weight)
{
   double upperLimit = weight;
   double CL;
   do {
      upperLimit += 0.001;
      CL = 0.;
      for (unsigned int i = 0; i <= (unsigned int)weight; ++i) {
         CL += TMath::PoissonI(i, upperLimit);
      }
      //    std::cout << "Upper=" << upperLimit << "\tCL=" << CL << std::endl;
   } while (CL > 0.16);

   return upperLimit;
}

double computePoissonLower(double weight)
{
   double lowerLimit = weight;
   double CL;
   do {
      CL = 0.;
      lowerLimit -= 0.001;
      for (unsigned int i = 0; i < (unsigned int)weight; ++i) {
         CL += TMath::PoissonI(i, lowerLimit);
      }
   } while (CL < 1. - 0.16);

   return lowerLimit;
}

TEST(RooDataHist, UnWeightedEntries)
{
   RooRealVar x("x", "x", -10., 10.);
   x.setBins(20);
   RooRealVar w("w", "w", 0., 10.);
   RooArgSet coordinates(x);

   constexpr double targetBinContent = 10.;
   RooDataHist dataHist("dataHist", "", RooArgList(x));
   for (unsigned int i = 0; i < 200; ++i) {
      x.setVal(-10. + 20. / 200. * i);
      dataHist.add(coordinates);
   }

   EXPECT_EQ(dataHist.numEntries(), 20);
   ASSERT_EQ(dataHist.sumEntries(), 20 * targetBinContent);

   x.setVal(0.);
   RooArgSet coordsAtZero;
   dataHist.get(coordinates)->snapshot(coordsAtZero);
   x.setVal(0.9);
   RooArgSet coordsAtPoint9;
   dataHist.get(coordinates)->snapshot(coordsAtPoint9);
   EXPECT_EQ(static_cast<RooRealVar *>(coordsAtZero.find(x))->getVal(),
             static_cast<RooRealVar *>(coordsAtPoint9.find(x))->getVal());

   const double weight = dataHist.weight(dataHist.getIndex(coordinates));
   EXPECT_EQ(weight, targetBinContent);

   EXPECT_NEAR(dataHist.weightError(RooAbsData::Poisson), sqrt(targetBinContent),
               0.7); // TODO What is the actual value?

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::Poisson);
      EXPECT_LT(lo, hi);
      EXPECT_NEAR(lo, weight - computePoissonLower(weight), 3.E-2);
      EXPECT_NEAR(hi, computePoissonUpper(weight) - weight, 3.E-2);
   }

   EXPECT_NEAR(dataHist.weightError(RooAbsData::SumW2), sqrt(targetBinContent), 1.E-14);

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::SumW2);
      EXPECT_NEAR(lo, sqrt(targetBinContent), 1.E-14);
      EXPECT_NEAR(lo, sqrt(targetBinContent), 1.E-14);
      EXPECT_EQ(lo, hi);
   }

   RooArgSet coordsAt10;
   dataHist.get(10)->snapshot(coordsAt10);
   const double weightBin10 = dataHist.weight(10);

   EXPECT_NEAR(static_cast<RooRealVar *>(coordsAt10.find(x))->getVal(), 0.5, 1.E-1);
   EXPECT_EQ(weight, weightBin10);
}

TEST(RooDataHist, WeightedEntries)
{
   RooRealVar x("x", "x", -10., 10.);
   x.setBins(20);
   RooRealVar w("w", "w", 0., 10.);
   RooArgSet coordinates(x);

   constexpr double targetBinContent = 20.;
   RooDataHist dataHist("dataHist", "", RooArgList(x));
   for (unsigned int i = 0; i < 200; ++i) {
      x.setVal(-10. + 20. / 200. * i);
      dataHist.add(coordinates, 2.);
   }

   EXPECT_EQ(dataHist.numEntries(), 20);
   EXPECT_EQ(dataHist.sumEntries(), 20 * targetBinContent);

   x.setVal(0.);
   dataHist.get(coordinates);
   const double weight = dataHist.weight(dataHist.getIndex(coordinates));
   ASSERT_EQ(weight, targetBinContent);

   const double targetError = sqrt(10 * 4.);

   EXPECT_NEAR(dataHist.weightError(RooAbsData::Poisson), targetError, 1.5); // TODO What is the actual value?

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::Poisson);
      EXPECT_LT(lo, hi);
      EXPECT_NEAR(lo, weight - computePoissonLower(weight), 3.E-2);
      EXPECT_NEAR(hi, computePoissonUpper(weight) - weight, 3.E-2);
   }

   EXPECT_NEAR(dataHist.weightError(RooAbsData::SumW2), targetError, 1.E-14);

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::SumW2);
      EXPECT_NEAR(lo, targetError, 1.E-14);
      EXPECT_NEAR(lo, targetError, 1.E-14);
      EXPECT_EQ(lo, hi);
   }

   RooArgSet coordsAt10;
   dataHist.get(10)->snapshot(coordsAt10);
   const double weightBin10 = dataHist.weight(10);

   EXPECT_NEAR(static_cast<RooRealVar *>(coordsAt10.find(x))->getVal(), 0.5, 1.E-1);
   EXPECT_EQ(weight, weightBin10);
}

class RooDataHistIO : public testing::TestWithParam<const char *> {
public:
   void SetUp() override
   {
      TFile file(GetParam(), "READ");
      ASSERT_TRUE(file.IsOpen());

      legacy = std::unique_ptr<RooDataHist>{file.Get<RooDataHist>("dataHist")};
      ASSERT_NE(legacy, nullptr);
   }

   void TearDown() override { legacy.reset(); }

protected:
   std::unique_ptr<RooDataHist> legacy;
};

TEST_P(RooDataHistIO, ReadLegacy)
{

   RooDataHist &dataHist = *legacy;

   constexpr double targetBinContent = 20.;

   RooArgSet legacyVals;
   dataHist.get(10)->snapshot(legacyVals);
   EXPECT_EQ(static_cast<RooAbsReal *>(legacyVals.find("x"))->getVal(),
             static_cast<RooAbsReal *>(dataHist.get(10)->find("x"))->getVal());

   EXPECT_EQ(dataHist.numEntries(), 20);
   EXPECT_EQ(dataHist.sumEntries(), 20 * targetBinContent);

   static_cast<RooRealVar *>(legacyVals.find("x"))->setVal(0.);
   const double weight = dataHist.weight(dataHist.getIndex(legacyVals));
   ASSERT_EQ(weight, targetBinContent);

   const double targetError = sqrt(10 * 4.);

   EXPECT_NEAR(dataHist.weightError(RooAbsData::Poisson), targetError, 1.5); // TODO What is the actual value?

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::Poisson);
      EXPECT_LT(lo, hi);
      EXPECT_NEAR(lo, weight - computePoissonLower(weight), 3.E-2);
      EXPECT_NEAR(hi, computePoissonUpper(weight) - weight, 3.E-2);
   }

   EXPECT_NEAR(dataHist.weightError(RooAbsData::SumW2), targetError, 1.E-14);

   {
      double lo;
      double hi;
      dataHist.weightError(lo, hi, RooAbsData::SumW2);
      EXPECT_NEAR(lo, targetError, 1.E-14);
      EXPECT_NEAR(lo, targetError, 1.E-14);
      EXPECT_EQ(lo, hi);
   }

   RooArgSet coordsAt10;
   dataHist.get(10)->snapshot(coordsAt10);
   const double weightBin10 = dataHist.weight(10);

   EXPECT_NEAR(static_cast<RooRealVar *>(coordsAt10.find("x"))->getVal(), 0.5, 1.E-1);
   EXPECT_EQ(weight, weightBin10);
}

INSTANTIATE_TEST_SUITE_P(IO_SchemaEvol, RooDataHistIO,
                         testing::Values("dataHistv4_ref.root", "dataHistv5_ref.root", "dataHistv6_ref.root"));

void fillHist(TH2D *histo, double content)
{
   for (int i = 0; i < histo->GetNbinsX() + 2; ++i) {
      for (int j = 0; j < histo->GetNbinsY() + 2; ++j) {
         histo->SetBinContent(i, j, content + (i - 1) * 100 + (j - 1));
      }
   }
}

TEST(RooDataHist, BatchDataAccess)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, -10, 10);
   RooRealVar y("y", "y", 1, 0, 20);

   auto histo = std::make_unique<TH2D>("xyHist", "xyHist", 20, -10, 10, 10, 0, 10);
   fillHist(histo.get(), 0.1);

   RooDataHist dataHist("dataHist", "Data histogram with batch access", RooArgSet(x, y), RooFit::Import(*histo));

   const std::size_t numEntries = static_cast<std::size_t>(dataHist.numEntries());
   ASSERT_EQ(numEntries, 200ul);

   const RooArgSet &vars = *dataHist.get();
   auto xp = dynamic_cast<RooRealVar *>(vars[0ul]);
   auto yp = dynamic_cast<RooRealVar *>(vars[1]);
   ASSERT_STREQ(xp->GetName(), "x");
   ASSERT_STREQ(yp->GetName(), "y");

   auto evalData = dataHist.getBatches(0, numEntries);

   auto xBatchShort = dataHist.getBatches(0, 100)[xp];
   auto xBatch = evalData[xp];
   auto yBatch = evalData[yp];

   ASSERT_FALSE(xBatchShort.empty());
   ASSERT_FALSE(xBatch.empty());
   ASSERT_FALSE(yBatch.empty());

   EXPECT_EQ(xBatchShort.size(), 100ul);
   EXPECT_EQ(xBatch.size(), numEntries);
   EXPECT_EQ(yBatch.size(), numEntries);

   EXPECT_EQ(xBatch[5 * 10], histo->GetXaxis()->GetBinCenter(5 + 1));
   EXPECT_EQ(yBatch[5], histo->GetYaxis()->GetBinCenter(5 + 1));

   auto weights = dataHist.getWeightBatch(0, numEntries);
   ASSERT_FALSE(weights.empty());
   ASSERT_EQ(weights.size(), numEntries);
   EXPECT_EQ(weights[2], 0.1 + 2.);
   EXPECT_EQ(weights[4 * 10 + 7], 0.1 + 400. + 7.);
}

void fillHist(TH1D *histo, double content)
{
   for (int i = 0; i < histo->GetNbinsX() + 2; ++i) {
      histo->SetBinContent(i, content + i - 1);
   }
}

TEST(RooDataHist, BatchDataAccessWithCategories)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, -10, 10);
   RooCategory cat("cat", "category");
   cat.defineType("catX");
   cat.defineType("catY");

   auto histoX = std::make_unique<TH1D>("xHist", "xHist", 20, -10., 10.);
   auto histoY = std::make_unique<TH1D>("yHist", "yHist", 20, -10., 10.);
   fillHist(histoX.get(), 0.2);
   fillHist(histoY.get(), 0.3);

   RooDataHist dataHist("dataHist", "Data histogram with batch access", RooArgSet(x), RooFit::Index(cat),
                        RooFit::Import("catX", *histoX), RooFit::Import("catY", *histoY));

   const std::size_t numEntries = (std::size_t)dataHist.numEntries();
   ASSERT_EQ(numEntries, 40ul);

   const RooArgSet &vars = *dataHist.get();
   auto catp = dynamic_cast<RooCategory *>(vars[0ul]);
   auto xp = dynamic_cast<RooRealVar *>(vars[1]);
   ASSERT_NE(catp, nullptr);
   ASSERT_NE(xp, nullptr);
   ASSERT_STREQ(catp->GetName(), "cat");
   ASSERT_STREQ(xp->GetName(), "x");

   auto xBatchShort = dataHist.getBatches(0, 10)[xp];
   auto xBatch = dataHist.getBatches(0, numEntries)[xp];

   ASSERT_FALSE(xBatchShort.empty());
   ASSERT_FALSE(xBatch.empty());

   EXPECT_EQ(xBatchShort.size(), 10ul);
   EXPECT_EQ(xBatch.size(), numEntries);

   EXPECT_EQ(xBatch[15], histoX->GetXaxis()->GetBinCenter(15 + 1));
   EXPECT_EQ(xBatch[35], histoX->GetXaxis()->GetBinCenter(15 + 1));

   auto weights = dataHist.getWeightBatch(0, numEntries);
   ASSERT_FALSE(weights.empty());
   ASSERT_EQ(weights.size(), numEntries);
   EXPECT_EQ(weights[2], 0.2 + 2.);
   EXPECT_EQ(weights[23], 0.3 + 3.);
}

TEST(RooDataHist, BatchDataAccessWithCategoriesAndFitRange)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, -10, 10);
   x.setRange(-8., 5);

   RooCategory cat("cat", "category");
   cat.defineType("catX");
   cat.defineType("catY");

   auto histoX = std::make_unique<TH1D>("xHist", "xHist", 20, -10., 10.);
   auto histoY = std::make_unique<TH1D>("yHist", "yHist", 20, -10., 10.);
   fillHist(histoX.get(), 0.2);
   fillHist(histoY.get(), 0.3);

   RooDataHist dataHist("dataHist", "Data histogram with batch access", RooArgSet(x), RooFit::Index(cat),
                        RooFit::Import("catX", *histoX), RooFit::Import("catY", *histoY));

   const std::size_t numEntries = (std::size_t)dataHist.numEntries();
   ASSERT_EQ(numEntries, 26ul);

   const RooArgSet &vars = *dataHist.get();
   auto catp = dynamic_cast<RooCategory *>(vars[0ul]);
   auto xp = dynamic_cast<RooRealVar *>(vars[1]);
   ASSERT_NE(catp, nullptr);
   ASSERT_NE(xp, nullptr);
   ASSERT_STREQ(catp->GetName(), "cat");
   ASSERT_STREQ(xp->GetName(), "x");

   auto xBatchShort = dataHist.getBatches(0, 10)[xp];
   auto xBatch = dataHist.getBatches(0, numEntries)[xp];

   ASSERT_FALSE(xBatchShort.empty());
   ASSERT_FALSE(xBatch.empty());

   EXPECT_EQ(xBatchShort.size(), 10ul);
   EXPECT_EQ(xBatch.size(), numEntries);

   EXPECT_TRUE(std::all_of(xBatch.begin(), xBatch.end(), [](double arg) { return -8. < arg && arg < 5.; }));

   EXPECT_EQ(xBatch[0], -7.5);
   EXPECT_EQ(xBatch[12], 4.5);
   EXPECT_EQ(xBatch[13], -7.5);
   EXPECT_EQ(xBatch[25], 4.5);

   auto weights = dataHist.getWeightBatch(0, numEntries);
   ASSERT_FALSE(weights.empty());
   ASSERT_EQ(weights.size(), numEntries);
   EXPECT_TRUE(std::none_of(weights.begin(), weights.end(), [](double arg) { return arg == 0.; }));
}

double integrate(RooAbsReal &absReal, const RooArgSet &iset, const RooArgSet &nset, const char *rangeName = nullptr)
{
   return std::unique_ptr<RooAbsReal>
   {
      absReal.createIntegral(iset, nset, rangeName)
      } -> getVal();
}

double integrate(RooAbsReal &absReal, const RooArgSet &iset, const char *rangeName = nullptr)
{
   return std::unique_ptr<RooAbsReal>
   {
      absReal.createIntegral(iset, rangeName)
      } -> getVal();
}

double integrateTH1DAsFunction(TH1D &hist)
{
   double result = 0;
   for (int i = 1; i < hist.GetNbinsX() + 1; ++i) {
      result += hist.GetBinContent(i) * hist.GetBinWidth(i);
   }
   return result;
}

TEST(RooDataHist, AnalyticalIntegration)
{
   // The RooDataHit can be analytically integrated with the RooDataHist::sum()
   // member functions.  This functionality is used in the analytical
   // integration capabilities of RooHistPdf and RooHistFunc.  Therefore, to
   // test these two classes at the same time, this tests validated
   // RooDataHist::sum() via the RooHistPdf and RooHistFunc interfaces.

   // The histograms for this example are kept simple such that one can easily
   // calculate the expected values with a calculator.

   // We first create an easy non-uniform histogram for the x variable so we
   // can know what we expect as test results analytically.  The histogram will
   // have the following bins with contents:

   //  - bin1 [0.0, 1.0]: 3 counts (bin volume x counts = 3)
   //  - bin2 [1.0, 3.0]: 1 count  (bin volume x counts = 2)
   //  - bin3 [3.0, 3.5]: 8 counts (bin volume x counts = 4)

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, 3.5);
   x.setRange("R1", 1.0, 3.0);  // subrange that respects the bin edges
   x.setRange("R2", 0.5, 3.25); // subrange that slices through the bins

   RooRealVar y("y", "y", 0.5, 0, 3.5);
   y.setRange("R1", 0, 2.5); // subrange that respects the bin edges
   y.setRange("R2", 0, 3.3); // subrange that slices through the bins

   RooArgSet bothXandY{x, y};

   // histogram bin and content information
   std::vector<double> xEdges{0.0, 1.0, 3.0, 3.5};
   std::vector<double> yEdges{0.0, 2.5, 3.5};
   std::vector<double> yEdgesTrivial{0.0, 3.5};

   std::vector<double> xVals{0.5, 2.0, 3.1};
   std::vector<double> xWeights{3, 1, 8};
   std::vector<double> xValsInSecondYBin{0.5, 2.0, 3.1};
   std::vector<double> xWeightsInSecondYBin{1, 2, 1};

   TH1D h1{"h1", "h1", 3, xEdges.data()};
   for (size_t i = 0; i < xVals.size(); ++i) {
      h1.Fill(xVals[i], xWeights[i]);
   }

   RooDataHist dh1("dh1", "dh1", x, &h1);

   // test the RooHistFunc

   RooHistFunc hf1("hf1", "hf1", x, dh1);

   // RooHistFunc integrals are unnormalized, so no need to pass normalization sets
   EXPECT_FLOAT_EQ(integrate(hf1, x), integrateTH1DAsFunction(h1));
   EXPECT_FLOAT_EQ(integrate(hf1, x, "R1"), 2.0);
   EXPECT_FLOAT_EQ(integrate(hf1, x, "R2"), 5.5);

   // test the RooHistPdf
   RooHistPdf hpdf1("hpdf1", "hpdf1", x, dh1);

   EXPECT_FLOAT_EQ(integrate(hpdf1, x, x), 1.0);
   EXPECT_FLOAT_EQ(integrate(hpdf1, x, x, "R1"), h1.Integral(2, 2) / h1.Integral());
   EXPECT_FLOAT_EQ(integrate(hpdf1, x, x, "R2"), 6.5 / 12);

   {

      // Now test the simple 2D case where there just an additional dummy variable y that is always in the first bin
      // This should consistently give the same results as the 1D case.

      TH2D h2trivial{"h2trivial", "h2trivial", 3, xEdges.data(), 1, yEdgesTrivial.data()};
      for (size_t i = 0; i < xVals.size(); ++i) {
         h2trivial.Fill(xVals[i], 0.5, xWeights[i]);
      }

      RooDataHist dh2trivial("dh2trivial", "dh2trivial", bothXandY, &h2trivial);

      // test RooHistFunc
      RooHistFunc hf2trivial("hf2trivial", "hf2trivial", bothXandY, dh2trivial);

      EXPECT_FLOAT_EQ(integrate(hf2trivial, x), integrate(hf1, x));
      EXPECT_FLOAT_EQ(integrate(hf2trivial, x, "R1"), integrate(hf1, x, "R1"));
      EXPECT_FLOAT_EQ(integrate(hf2trivial, x, "R2"), integrate(hf1, x, "R2"));

      // test RooHistPdf
      RooHistPdf hpdf2trivial("hpdf2trivial", "hpdf2trivial", bothXandY, dh2trivial);

      EXPECT_FLOAT_EQ(integrate(hpdf2trivial, x, x), integrate(hpdf1, x, x));
      EXPECT_FLOAT_EQ(integrate(hpdf2trivial, x, x, "R1"), integrate(hpdf1, x, x, "R1"));
      EXPECT_FLOAT_EQ(integrate(hpdf2trivial, x, x, "R2"), integrate(hpdf1, x, x, "R2"));
   }

   // Now test the complete 2D case where the y variable is also distributed
   // with non-uniform binning.  To make things simple, the histogram has only
   // 2 bins.
   //
   // The x-histogram will have the following content for the entries where y
   // is in the [0, 2.5] bin (12 entries):
   //
   //  - bin1 [0.0, 1.0]: 3 counts (bin volume x counts = 3)
   //  - bin2 [1.0, 3.0]: 1 count  (bin volume x counts = 2)
   //  - bin3 [3.0, 3.5]: 8 counts (bin volume x counts = 4)
   //
   // Then, there are some more entries with y in the [2.5, 3.5] bin (4 entries);
   //
   //  - bin6 [0.0, 1.0]: 1 counts (bin volume x counts = 1)
   //  - bin7 [1.0, 3.0]: 2 counts  (bin volume x counts = 4)
   //  - bin8 [3.0, 3.5]: 1 counts (bin volume x counts = 0.5)

   TH2D h2{"h2", "h2", 3, xEdges.data(), 2, yEdges.data()};
   for (size_t i = 0; i < xVals.size(); ++i) {
      h2.Fill(xVals[i], 0.5, xWeights[i]);
      h2.Fill(xValsInSecondYBin[i], 3.0, xWeightsInSecondYBin[i]);
   }

   RooDataHist dh2("dh2", "dh2", bothXandY, &h2);

   // test RooHistFunc
   RooHistFunc hf2("hf2", "hf2", bothXandY, dh2);

   y.setVal(2.0);
   EXPECT_FLOAT_EQ(integrate(hf2, bothXandY), 28);
   EXPECT_FLOAT_EQ(integrate(hf2, bothXandY, "R1"), 5.);
   EXPECT_FLOAT_EQ(integrate(hf2, bothXandY, "R2"), 17.55);

   y.setVal(0.5);
   EXPECT_FLOAT_EQ(integrate(hf2, x), integrate(hf1, x));
   EXPECT_FLOAT_EQ(integrate(hf2, x, "R1"), integrate(hf1, x, "R1"));
   EXPECT_FLOAT_EQ(integrate(hf2, x, "R2"), integrate(hf1, x, "R2"));

   x.setVal(0.5);
   EXPECT_FLOAT_EQ(integrate(hf2, y), 8.5);
   EXPECT_FLOAT_EQ(integrate(hf2, y, "R1"), 7.5);
   EXPECT_FLOAT_EQ(integrate(hf2, y, "R2"), 8.3);

   // test RooHistPdf
   RooHistPdf hpdf2("hpdf2", "hpdf2", bothXandY, dh2);

   EXPECT_FLOAT_EQ(integrate(hpdf2, x, x), 1.);
   EXPECT_FLOAT_EQ(integrate(hpdf2, x, x, "R1"), 1. / 12.);
   EXPECT_FLOAT_EQ(integrate(hpdf2, x, x, "R2"), 6.5 / 12.);

   // Here one should not forget to divide by the bin volume of the slice set,
   // which is y = 0.5 in the first bin with width 2.5
   const double normXoverXY = h2.Integral(1, 3, 1, 1) / (2.5 * h2.Integral());
   EXPECT_FLOAT_EQ(integrate(hpdf2, x, bothXandY), normXoverXY);
   EXPECT_FLOAT_EQ(integrate(hpdf2, x, bothXandY, "R1"), 1. / 12. * normXoverXY);
   EXPECT_FLOAT_EQ(integrate(hpdf2, x, bothXandY, "R2"), 6.5 / 12. * normXoverXY);

   EXPECT_FLOAT_EQ(integrate(hpdf2, y, y), 1.);
   EXPECT_FLOAT_EQ(integrate(hpdf2, y, y, "R1"), 3.0 / 4.);
   EXPECT_FLOAT_EQ(integrate(hpdf2, y, y, "R2"), 3.8 / 4.);

   // Here one should not forget to divide by the bin volume of the slice set,
   // which is x = 0.5 in the first bin with width 1.0
   const double normYoverXY = h2.Integral(1, 1, 1, 2) / (1.0 * h2.Integral());
   EXPECT_FLOAT_EQ(integrate(hpdf2, y, bothXandY), 1 * normYoverXY);
   EXPECT_FLOAT_EQ(integrate(hpdf2, y, bothXandY, "R1"), 3.0 / 4. * normYoverXY);
   EXPECT_FLOAT_EQ(integrate(hpdf2, y, bothXandY, "R2"), 3.8 / 4. * normYoverXY);
}

TEST(RooDataHist, Interpolation2DSimple)
{
   TH2D hist{"hist", "hist", 2, 0, 2, 2, 0, 2};

   double a0 = 1;
   double b0 = 2;
   double a1 = 3;
   double b1 = 4;

   for (int i = 0; i < a0; ++i) {
      hist.Fill(0.5, 0.5);
   }
   for (int i = 0; i < b0; ++i) {
      hist.Fill(1.5, 0.5);
   }
   for (int i = 0; i < a1; ++i) {
      hist.Fill(0.5, 1.5);
   }
   for (int i = 0; i < b1; ++i) {
      hist.Fill(1.5, 1.5);
   }

   RooRealVar x("x", "x", 0, 2);
   RooRealVar y("y", "y", 0, 2);

   RooDataHist dataHist("data", "dataset with (x,y)", RooArgList(x, y), &hist);

   std::vector<double> values;
   int n = 5;
   for (int i = 0; i <= n; ++i) {
      values.push_back((i * 2.0) / n);
   }

   auto clamp = [](double v, double a, double b) { return std::min(std::max(v, a), b); };

   auto getTrueWeight = [&]() {
      double xVal = x.getVal();
      double yVal = y.getVal();

      double mix0 = (clamp(xVal, 0.5, 1.5) - 0.5) * (b0 - a0) + a0;
      double mix1 = (clamp(xVal, 0.5, 1.5) - 0.5) * (b1 - a1) + a1;
      return (clamp(yVal, 0.5, 1.5) - 0.5) * (mix1 - mix0) + mix0;
   };

   for (auto xVal : values) {
      for (auto yVal : values) {
         x.setVal(xVal);
         y.setVal(yVal);

         EXPECT_FLOAT_EQ(dataHist.weight({x, y}, 1), getTrueWeight());
      }
   }
}

/// GitHub issue #8015
/// Take binning from input RooDataHists when building a combined RooDataHist.
TEST(RooDataHist, CombinedRooDataHistBinning)
{
   using namespace RooFit;

   TH1D hh1{"h1", "h1", 40, -3, 3};
   hh1.FillRandom("gaus");
   TH1D hh2{"h2", "h2", 40, -3, 3};
   hh2.FillRandom("gaus");

   // Declare observable x
   RooRealVar x("x", "x", -3, 3);

   // Create category observable c that serves as index for the ROOT histograms
   RooCategory c("c", "c", {{"SampleA", 0}, {"SampleB", 1}});

   RooDataHist dh1("dh1", "dh1", x, &hh1);
   RooDataHist dh2("dh2", "dh1", x, &hh2);

   // Create combined RooDataHist via intermediate RooDataHists
   RooDataHist dhComb1("dhComb1", "dhComb1", x, Index(c), Import("SampleA", dh1), Import("SampleB", dh2));

   // Create combined RooDataHist directly from the TH1Ds
   RooDataHist dhComb2{"dhComb2", "dhComb2", x, Index(c), Import("SampleA", hh1), Import("SampleB", hh2)};

   // In both cases the number of bins should be 40 + 40 = 80
   EXPECT_EQ(dhComb1.numEntries(), 80);
   EXPECT_EQ(dhComb2.numEntries(), 80);
}

class WeightsTest : public testing::TestWithParam<std::tuple<int, bool, bool, bool>> {
   void SetUp() override
   {
      _interpolationOrder = std::get<0>(GetParam());
      _correctForBinSize = std::get<1>(GetParam());
      _cdfBoundaries = std::get<2>(GetParam());
      _isUniform = std::get<3>(GetParam());
   }

   void TearDown() override {}

protected:
   int _interpolationOrder = 0;
   bool _correctForBinSize = false;
   bool _cdfBoundaries = false;
   bool _isUniform = false;
};

TEST_P(WeightsTest, VectorizedWeights)
{
   // Change local message level to suppress unnecessary info
   RooHelpers::LocalChangeMsgLevel chmsglvl1{RooFit::WARNING, 0u, RooFit::DataHandling, true};
   RooHelpers::LocalChangeMsgLevel chmsglvl2{RooFit::WARNING, 0u, RooFit::Fitting, true};

   const double xMin = -1;
   const double xMax = 1;
   const std::size_t nBins = 100;

   TH1D h1;
   if (_isUniform) {
      h1 = TH1D("h1", "h1", nBins, xMin, xMax);
   } else {
      std::vector<double> boundaries(nBins + 1);
      for (std::size_t i = 0; i < boundaries.size(); ++i) {
         const double u = static_cast<double>(i) / nBins;
         boundaries[i] = xMin + (xMax - xMin) * u * (_interpolationOrder > 2 ? (0.65 + 0.35 * u) : 1.);
      }
      h1 = TH1D("h1", "h1", nBins, boundaries.data());
   }

   h1.FillRandom("gaus");

   RooRealVar x("x", "x", 0, xMin, xMax);
   RooDataHist dh{"dh", "dh", x, &h1};

   std::unique_ptr<RooAbsReal> absReal;
   if (_correctForBinSize) {
      auto histPdf = std::make_unique<RooHistPdf>("histPdf", "histPdf", x, dh, _interpolationOrder);
      histPdf->setCdfBoundaries(_cdfBoundaries);
      absReal = std::move(histPdf);
   } else {
      auto histFunc = std::make_unique<RooHistFunc>("histPdf", "histPdf", x, dh, _interpolationOrder);
      histFunc->setCdfBoundaries(_cdfBoundaries);
      absReal = std::move(histFunc);
   }

   // Fill 10 000 random x values
   std::size_t nVals = 10000;
   std::vector<double> xVals(nVals);
   RooDataSet data{"data", "data", x};

   if (_interpolationOrder > 2) {
      const std::array<double, 4> boundaryPoints{xMin, std::nextafter(xMin, xMax), std::nextafter(xMax, xMin), xMax};
      std::copy(boundaryPoints.begin(), boundaryPoints.end(), xVals.begin());
   }
   auto start = _interpolationOrder > 2 ? xVals.begin() + 4 : xVals.begin();
   std::generate(start, xVals.end(), [&] { return xMin + RooRandom::uniform() * (xMax - xMin); });
   for (double point : xVals) {
      x.setVal(point);
      data.add(x);
   }

   std::vector<double> weightsGetVal(nVals);
   RooArgSet normSet{x};
   RooHelpers::HijackMessageStream messages(RooFit::ERROR, RooFit::InputArguments, dh.GetName());
   for (std::size_t i = 0; i < nVals; ++i) {
      x.setVal(xVals[i]);
      weightsGetVal[i] = absReal->getVal(normSet);
   }
   x.setVal(0.0);

   std::unique_ptr<RooAbsReal> clone = RooFit::Detail::compileForNormSet<RooAbsReal>(*absReal, *data.get());
   RooFit::Evaluator evaluator(*clone);
   evaluator.setInput(x.GetName(), xVals, false);
   std::span<const double> weightsGetValues = evaluator.run();

   EXPECT_TRUE(messages.str().empty()) << messages.str();
   for (std::size_t i = 0; i < nVals; ++i) {
      EXPECT_NEAR(weightsGetVal[i], weightsGetValues[i], 1e-6);
   }
}

INSTANTIATE_TEST_SUITE_P(RooDataHist, WeightsTest,
                         testing::Combine(testing::Values(0, 1, 2, 3, 6, 12, 18), // interpolation order
                                          testing::Values(false, true),           // RooHistPdf or RooHistFunc?
                                          testing::Values(false, true),           // CDF boundary mode
                                          testing::Values(false, true)            // uniform bins or not
                                          ),
                         [](testing::TestParamInfo<WeightsTest::ParamType> const &paramInfo) {
                            std::stringstream ss;
                            ss << (std::get<1>(paramInfo.param) ? "RooHistPdf" : "RooHistFunc");
                            ss << "IntOrder" << std::get<0>(paramInfo.param);
                            ss << (std::get<2>(paramInfo.param) ? "CDF" : "");
                            ss << (std::get<3>(paramInfo.param) ? "UniformBins" : "");
                            return ss.str();
                         });

// Test that splitting a RooDataSet by index category does preserve the sum of
// weights squared and weight errors.
TEST(RooDataHist, SplitDataHistWithSumW2)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0, 0, 10};
   RooCategory cat{"cat", "cat", {{"sample_0", 0}}};
   RooRealVar weight{"weight", "weight", 1.0};

   RooDataHist data1{"data", "data", {x, cat}};

   data1.add({x, cat}, 2.0, 0.3);

   std::vector<std::unique_ptr<RooAbsData>> dataList{data1.split(cat, true)};
   RooAbsData &data2 = *dataList[0];

   data1.get(0);
   data2.get(0);
   EXPECT_DOUBLE_EQ(data2.weightSquared(), data1.weightSquared(0));
   EXPECT_DOUBLE_EQ(data2.weightError(), data1.weightError());

   data1.get(1);
   data2.get(1);
   EXPECT_DOUBLE_EQ(data2.weightSquared(), data1.weightSquared(1));
   EXPECT_DOUBLE_EQ(data2.weightError(), data1.weightError());
}

TEST(RooDataHist, HigherOrderBatchInterpolation)
{
   const double edges[] = {0., 1., 2., 3., 4., 5., 6., 8., 10., 12.};
   TH1D hist("hist", "", 9, edges);
   for (int i = 1; i <= hist.GetNbinsX(); ++i) {
      const double center = hist.GetBinCenter(i);
      hist.SetBinContent(i, 1. + center * center * center);
   }
   RooRealVar x("x", "", 0., 12.);
   RooArgSet obs(x);
   RooDataHist data("data", "", RooArgList(x), &hist);
   std::vector<double> points{0.25, 3.75, 7.25, 11.75, 0., 12., 0.5, 1., 5.5};
   for (int i = 0; i < 91; ++i)
      points.push_back(((i * 37) % 97) * 0.125);
   std::vector<double> batch(points.size());
   for (int order : {3, 4, 5, 8}) {
      for (bool density : {false, true}) {
         for (bool cdf : {false, true}) {
            data.weights(batch.data(), points, order, density, cdf);
            if (!density && order <= 4) {
               EXPECT_DOUBLE_EQ(batch[1], 1. + 3.75 * 3.75 * 3.75);
            }
            for (std::size_t i = 0; i < points.size(); ++i) {
               x.setVal(points[i]);
               EXPECT_DOUBLE_EQ(batch[i], data.weight(obs, order, density, cdf))
                  << "x=" << points[i] << ", order=" << order << ", density=" << density << ", cdf=" << cdf;
            }
         }
      }
   }
}

TEST(RooDataHist, HigherOrderBatchMatchesScalar)
{
   constexpr int nBins = 29;
   std::array<double, nBins + 1> edges{};
   edges[0] = -3.125;
   for (int i = 0; i < nBins; ++i)
      edges[i + 1] = edges[i] + (1 + (i * 7) % 11) * 0.125;

   for (bool uniform : {true, false}) {
      TH1D hist("h", "", nBins, edges.front(), edges.back());
      if (!uniform)
         hist.SetBins(nBins, edges.data());
      for (int i = 1; i <= nBins; ++i)
         hist.SetBinContent(i, ((i * i * 17) % 43 - 21) * (i % 3 == 0 ? 0.03125 : 2.75));

      // Also exercise a histogram imported over a strict subrange of its axis.
      RooRealVar x("x", "", hist.GetXaxis()->GetBinLowEdge(3), hist.GetXaxis()->GetBinUpEdge(nBins - 1));
      RooDataHist data("data", "", RooArgList(x), &hist);
      RooArgSet obs(x);
      const auto &binning = *data.getBinnings().front();
      const double lo = binning.lowBound(), hi = binning.highBound();
      std::vector<double> points{lo, hi};
      for (int i = 0; i < binning.numBins(); ++i) {
         const double center = binning.binCenter(i);
         for (double pivot : {binning.binLow(i), center}) {
            points.push_back(std::nextafter(pivot, lo));
            points.push_back(pivot);
            points.push_back(std::nextafter(pivot, hi));
         }
         if (i > 0)
            points.push_back(0.5 * (binning.binCenter(i - 1) + center));
      }
      for (int i = 0; i < 257; ++i)
         points.push_back(lo + (hi - lo) * ((113 * i) % 257) / 257.0);

      std::vector<double> batch(points.size());
      for (int order = 3; order <= 18; ++order) {
         for (bool density : {false, true}) {
            for (bool cdf : {false, true}) {
               data.weights(batch.data(), points, order, density, cdf);
               for (std::size_t i = 0; i < points.size(); ++i) {
                  x.setVal(points[i]);
                  const double expected = data.weight(obs, order, density, cdf);
                  ASSERT_TRUE(std::isfinite(expected));
                  ASSERT_EQ(batch[i], expected) << "x=" << points[i] << " order=" << order << " uniform=" << uniform
                                                << " density=" << density << " cdf=" << cdf;
               }
            }
         }
      }
   }
}

TEST(RooDataHist, HigherOrderBatchUniformUpperEdge)
{
   TH1D hist("hist", "", 8, -3.125, 0.9375);
   for (int i = 1; i <= hist.GetNbinsX(); ++i)
      hist.SetBinContent(i, 2. * i + i % 3);
   RooRealVar x("x", "", -3.125, 0.9375);
   RooArgSet obs(x);
   RooDataHist data("data", "", RooArgList(x), &hist);
   const auto &binning = *data.getBinnings().front();
   const std::array<double, 2> points{std::nextafter(binning.highBound(), binning.lowBound()), binning.highBound()};
   std::array<double, 2> batch{};
   EXPECT_EQ(binning.binNumber(points.front()), binning.numBins() - 1);
   for (int order : {3, 5}) {
      data.weights(batch.data(), {points.data(), points.size()}, order, true, false);
      for (std::size_t i = 0; i < points.size(); ++i) {
         x.setVal(points[i]);
         EXPECT_DOUBLE_EQ(batch[i], data.weight(obs, order, true, false));
      }
   }
}

TEST(RooDataHist, BinLookupAtUpperEdge)
{
   RooUniformBinning uniform(-3.125, 0.9375, 8);
   EXPECT_EQ(uniform.binNumber(std::nextafter(uniform.highBound(), uniform.lowBound())), 7);
   EXPECT_EQ(uniform.binNumber(uniform.highBound()), 7);
   EXPECT_EQ(uniform.binNumber(std::numeric_limits<double>::quiet_NaN()), 7);
}

// The bin lookup of the generated code has to agree with RooUniformBinning also
// if the index is multiplied with a coefficient, as done for the second and
// further dimensions of a histogram.
TEST(RooDataHist, CodegenUniformBinNumberWithCoefficient)
{
   RooUniformBinning uniform(0., 4., 4);
   for (int coef : {1, 5, 10}) {
      for (double x : {0., 0.25, 0.5, 1.5, 2.75, 3.5, 4.}) {
         int expected = 0;
         uniform.binNumbers(&x, &expected, 1, coef);
         EXPECT_EQ(static_cast<int>(RooFit::Detail::MathFuncs::uniformBinNumber(0., 4., x, 4, coef)), expected)
            << "x=" << x << " coef=" << coef;
      }
   }
}

TEST(RooDataHist, InvalidBatchInterpolationRejectedBeforeEvaluation)
{
   TH1D hist("hist", "", 2, 0., 2.);
   hist.SetBinContent(1, 0.25);
   hist.SetBinContent(2, 1.);
   RooRealVar x("x", "", 1., 0., 2.);
   RooArgSet obs(x);
   RooDataHist data("data", "", RooArgList(x), &hist);
   constexpr int huge = std::numeric_limits<int>::max();
   std::array<double, 65> points, batch;
   points.fill(1.);
   batch.fill(-1.);

   const auto expectUnchanged = [&]() {
      EXPECT_TRUE(std::all_of(batch.begin(), batch.end(), [](double v) { return v == -1.; }));
   };
   for (bool cdf : {false, true}) {
      for (int order : {19, 20, huge}) {
         EXPECT_THROW(data.weights(batch.data(), {points.data(), points.size()}, order, true, cdf),
                      std::invalid_argument);
         expectUnchanged();
      }
   }
   EXPECT_NO_THROW(data.weights(nullptr, {}, 18, true, true));
   EXPECT_THROW(data.weights(nullptr, {}, 19, true, true), std::invalid_argument);
   EXPECT_THROW(data.weights(nullptr, {}, 5, true, false), std::invalid_argument);

   // Two bins can mirror at most two ghost bins on each side (up to order 3),
   // so orders 4 and 5 are rejected regardless of the event coordinates.
   for (int order : {4, 5}) {
      EXPECT_THROW(data.weights(batch.data(), {points.data(), points.size()}, order, true, false),
                   std::invalid_argument);
      expectUnchanged();
   }

   points.front() = 0.;
   data.weights(batch.data(), {points.data(), points.size()}, 3, true, false);
   for (std::size_t i : {std::size_t{0}, batch.size() - 1}) {
      x.setVal(points[i]);
      EXPECT_DOUBLE_EQ(batch[i], data.weight(obs, 3, true, false));
   }
}

TEST(RooDataHist, TwoDimensionalInterpolationChecksBothStencils)
{
   auto evalOrder5 = [](int nx, int ny) {
      TH2D hist("hist", "", nx, 0., nx, ny, 0., ny);
      for (int i = 1; i <= nx; ++i)
         for (int j = 1; j <= ny; ++j)
            hist.SetBinContent(i, j, 3.);
      RooRealVar vx("x", "", 0.5 * nx, 0., nx);
      RooRealVar vy("y", "", 0.5 * ny, 0., ny);
      RooArgSet xy(vx, vy);
      RooDataHist data("data", "", RooArgList(vx, vy), &hist);
      return data.weight(xy, 5);
   };

   EXPECT_DOUBLE_EQ(evalOrder5(3, 3), 3.);
   EXPECT_THROW(evalOrder5(2, 3), std::invalid_argument);
   EXPECT_THROW(evalOrder5(3, 2), std::invalid_argument);
}

TEST(RooDataHist, UnsupportedDimensionsRetainNoInterpolationFallback)
{
   RooCategory category("category", "", {{"first", 0}, {"second", 1}});
   RooArgSet categoryObs(category);
   RooDataHist categoryData("categoryData", "", categoryObs);
   categoryData.add(categoryObs, 5.);

   TH3D hist("hist", "", 2, 0., 2., 2, 0., 2., 2, 0., 2.);
   hist.Fill(1., 1., 1., 2.);
   RooRealVar x("x", "", 1., 0., 2.);
   RooRealVar y("y", "", 1., 0., 2.);
   RooRealVar z("z", "", 1., 0., 2.);
   RooArgSet xyz(x, y, z);
   RooDataHist data("data", "", RooArgList(x, y, z), &hist);

   RooHelpers::HijackMessageStream messages(RooFit::ERROR, RooFit::InputArguments);
   const int order = 19;
   EXPECT_EQ(categoryData.weight(categoryObs, order), 5.);
   EXPECT_EQ(data.weight(xyz, order), 2.);
   EXPECT_EQ(data.weightFast(xyz, order, false, false), 2.);
   EXPECT_FALSE(messages.str().empty());
}

TEST(RooDataHist, InvalidScalarInterpolationRejectedBeforeEvaluation)
{
   TH1D hist("hist", "", 2, 0., 2.);
   hist.SetBinContent(1, 0.25);
   hist.SetBinContent(2, 1.);
   RooRealVar x("x", "", 1., 0., 2.);
   RooArgSet obs(x);
   RooDataHist data("data", "", RooArgList(x), &hist);
   constexpr int huge = std::numeric_limits<int>::max();

   for (bool cdf : {false, true}) {
      for (int order : {19, 20, huge}) {
         EXPECT_THROW(data.weight(obs, order, true, cdf), std::invalid_argument);
         EXPECT_THROW(data.weightFast(obs, order, true, cdf), std::invalid_argument);
      }
   }

   for (int order : {4, 5}) {
      EXPECT_THROW(data.weight(obs, order, true, false), std::invalid_argument);
      EXPECT_THROW(data.weightFast(obs, order, true, false), std::invalid_argument);
   }
   EXPECT_NO_THROW(data.weight(obs, 3, true, false));
   EXPECT_NO_THROW(data.weight(obs, 5, true, true));
}
