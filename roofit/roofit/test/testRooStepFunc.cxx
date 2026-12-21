// Tests for the RooStepFunc
// Authors: Jonas Rembser, CERN 2025

#include <RooAddPdf.h>
#include <RooConstVar.h>
#include <RooDataSet.h>
#include <RooLinearVar.h>
#include <RooStepFunction.h>
#include <RooUniform.h>
#include <RooWrapperPdf.h>
#include <RooRealVar.h>
#include <RooRealIntegral.h>

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

// Test that RooStepFunction can be wrapped into a pdf object, where it is
// normalized without any analytical integrals.
TEST(RooStepFunc, InPdfWrapper)
{
   RooRealVar x{"x", "x", 5.0, 0.0, 10.0};
   RooRealVar a{"a", "a", 3.0, 0.0, 10.0};
   RooRealVar b{"b", "b", 7.0, 0.0, 10.0};

   RooStepFunction stepFunc{"step", "", x, RooArgList{1.0}, {a, b}};
   RooWrapperPdf stepPdf{"pdf", "", stepFunc};

   RooArgSet normSet{x};

   RooRealIntegral integ{"integ", "", stepPdf, x};

   // Make sure that the normalization integral for the pdf is analytical
   EXPECT_EQ(integ.anaIntVars().size(), 1);
   EXPECT_DOUBLE_EQ(integ.getVal(), 4.0);

   // Check that the pdf in correctly normalized
   EXPECT_DOUBLE_EQ(stepPdf.getVal(normSet), 0.25);
}

// A same-name copy of x must be replaced by y, not integrated in addition to y (GitHub #24764).
TEST(RooStepFunc, LinearTransformWithCopiedObservable)
{
   RooRealVar x{"x", "x", -5., 5.};
   RooRealVar copy{x};
   RooLinearVar y{"y", "", x, RooFit::RooConst(2.), RooFit::RooConst(1.)};
   RooStepFunction step{"step", "", y, RooArgList{1.}, RooArgList{-1., 3.}};
   RooWrapperPdf pdf{"pdf", "", step};

   RooRealIntegral integral{"integral", "", pdf, copy};
   EXPECT_TRUE(integral.numIntRealVars().empty());
   EXPECT_DOUBLE_EQ(integral.getVal(), 2.); // Width 4 in y, slope 2.
}

TEST(RooStepFunc, LinearTransformInMixture)
{
   RooRealVar x{"x", "x", -5., 5.};
   RooLinearVar y{"y", "", x, RooFit::RooConst(1.), RooFit::RooConst(0.)};
   RooStepFunction step{"step", "", y, RooArgList{1.}, RooArgList{-1., 1.}};
   RooWrapperPdf signal{"signal", "", step};
   RooUniform background{"background", "", x};
   RooRealVar fraction{"fraction", "", 0.5, 0., 1.};
   RooAddPdf model{"model", "", {signal, background}, fraction};

   RooDataSet data{"data", "", x};
   for (double value : {0.5, 3.}) {
      x.setVal(value);
      data.add(x);
   }
   std::unique_ptr<RooAbsReal> nll{model.createNLL(data, RooFit::EvalBackend("cpu"))};
   // One event inside the signal window, one outside. Check the absolute
   // likelihood at two fractions to catch shifts that depend on the mixture.
   for (double f : {0.25, 0.75}) {
      fraction.setVal(f);
      const double bkg = (1. - f) / 10.;
      EXPECT_NEAR(nll->getVal(), -std::log(f / 2. + bkg) - std::log(bkg), 1.e-12);
   }
}
