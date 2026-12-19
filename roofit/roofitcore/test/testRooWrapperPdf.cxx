// Tests for the RooWrapperPdf
// Author: Stephan Hageboeck, CERN  09/2019

#include "RooConstVar.h"
#include "RooDataSet.h"
#include "RooFitResult.h"
#include "RooHelpers.h"
#include "RooPlot.h"
#include "RooPolyVar.h"
#include "RooProduct.h"
#include "RooRealIntegral.h"
#include "RooRealSumFunc.h"
#include "RooRealVar.h"
#include "RooWrapperPdf.h"

#include "TCanvas.h"

#include "gtest/gtest.h"

#include <memory>

TEST(RooWrapperPdf, Basics)
{
  RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

  RooRealVar x("x", "x", -5., 5.);

  // Implement a poor-man's polynomial. Value ranges are chosen to keep it positive.
  RooRealVar a0("a0", "a0", 0.1, 0.1, 10.);
  RooRealVar a1("a1", "a1", -0.01, -2.1, 0.);
  RooRealVar a2("a2", "a2", 0.01, 0.01, 5.);
  RooProduct xId("xId", "x", RooArgList(x));
  RooProduct xSq("xSq", "x^2", RooArgList(x, x));
  RooConstVar one("one", "one", 1.);
  RooRealSumFunc pol("pol", "pol", RooArgList(one, xId, xSq), RooArgList(a0, a1, a2));

  RooWrapperPdf polPdf("polPdf", "polynomial PDF", pol);

  RooArgSet normSet{x};
  EXPECT_GT(pol.getVal(normSet)*1.05, polPdf.getVal(normSet)) << "Wrapper pdf normalises.";

  RooArgSet intSet(x);
  RooArgSet numSet;

  EXPECT_NE(polPdf.getAnalyticalIntegralWN(intSet, numSet, &intSet, nullptr), 0)
        << "Test that PDF claims to have analytic integral with norm.";

//  auto frame = x.frame();
//  pol.plotOn(frame);
//  polPdf.plotOn(frame);
//  TCanvas canv;
//  frame->Draw();
//  canv.SaveAs("/tmp/testWrapperPdf.png");
}


TEST(RooWrapperPdf, GenerateAndFit)
{
  RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

  RooRealVar x("x", "x", -5., 5.);

  // Implement a poor-man's polynomial. Value ranges are chosen to keep it positive.
  RooRealVar a0("a0", "a0", 0.1);
  RooRealVar a1("a1", "a1", -0.01);
  RooRealVar a2("a2", "a2", 0.01, 0.001, 5.);
  RooProduct xId("xId", "x", RooArgList(x));
  RooProduct xSq("xSq", "x^2", RooArgList(x, x));
  RooConstVar one("one", "one", 1.);
  RooRealSumFunc pol("pol", "pol", RooArgList(one, xId, xSq), RooArgList(a0, a1, a2));

  RooWrapperPdf polPdf("polPdf", "polynomial PDF", pol);

  auto data = polPdf.generate(x, 50000);
  a2.setVal(0.02);
  auto result = polPdf.fitTo(*data, RooFit::Save(), RooFit::PrintLevel(-1));

  EXPECT_EQ(result->status(), 0) << "Fit converged.";
  EXPECT_LT(std::abs(a2.getVal() - 0.01), 2 * a2.getError());

//  auto frame = x.frame();
//  data->plotOn(frame);
//  polPdf.plotOn(frame);
//  TCanvas canv;
//  frame->Draw();
//  canv.SaveAs("/tmp/testWrapperPdf2.png");
}

TEST(RooWrapperPdf, FullAnalyticInt)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 4., 0., 10.);
   RooRealVar slope("slope", "slope", 2., 0.1, 5.);
   RooPolyVar linear("linear", "slope * x", x, RooArgList{slope}, 1);
   RooWrapperPdf pdf("pdf", "", linear);
   RooArgSet obs{x};
   RooArgSet integrated;
   const int code = pdf.getAnalyticalIntegral(obs, integrated, nullptr);
   ASSERT_NE(code, 0);
   EXPECT_TRUE(integrated.contains(x));

   x.setRange("sub", 2., 6.);

   // The integrals that RooFit itself creates, e.g. to normalize the pdf, have
   // to be analytical too. This also relies on forceAnalyticalInt().
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs)};
   std::unique_ptr<RooAbsReal> sub{pdf.createIntegral(obs, "sub")};
   for (RooAbsReal *integral : {full.get(), sub.get()}) {
      auto &realIntegral = dynamic_cast<RooRealIntegral &>(*integral);
      EXPECT_TRUE(realIntegral.anaIntVars().contains(x));
      EXPECT_TRUE(realIntegral.numIntRealVars().empty());
   }

   for (double a : {2., 3.}) {
      slope.setVal(a);
      EXPECT_DOUBLE_EQ(pdf.getVal(), 4. * a);
      EXPECT_DOUBLE_EQ(pdf.analyticalIntegral(code), 50. * a);
      EXPECT_DOUBLE_EQ(pdf.analyticalIntegral(code, "sub"), 16. * a);
      EXPECT_DOUBLE_EQ(full->getVal(), 50. * a);
      EXPECT_DOUBLE_EQ(sub->getVal(), 16. * a);
      EXPECT_DOUBLE_EQ(pdf.getVal(obs), 4. / 50.);
   }
}
