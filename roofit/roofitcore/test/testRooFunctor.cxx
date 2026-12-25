// Tests for RooFunctor
// Authors: Jonas Rembser, CERN 11/2026

#include <RooCategory.h>
#include <RooFunctor.h>
#include <RooGenericPdf.h>
#include <RooHelpers.h>
#include <RooRealVar.h>

#include "gtest_wrapper.h"

// Like RooAbsReal::getVal(), the functor only normalizes over the variables
// in the normalization set that the function depends on.
TEST(RooFunctor, NormSetWithOtherVariables)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar s{"s", "s", 1.0, 0.0, 15.0};
   RooRealVar b{"b", "b", 1.0, 0.0, 2.0};
   RooGenericPdf prior{"prior", "x[0] - x[0] + 1.0", {s}};

   RooFunctor functor{prior, {s, b}, {}};
   const double x[] = {3.0, 0.5};
   EXPECT_NEAR(functor(x), 1.0 / 15.0, 1e-12);
}

// The functor must follow the state of categories the function depends on.
TEST(RooFunctor, CategoryChanges)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0.0, 10.0};
   RooCategory cat{"cat", "cat", {{"a", 0}, {"b", 1}}};
   RooGenericPdf pdf{"pdf", "x[0] * (1.0 + x[1])", {x, cat}};

   RooArgSet normSet{x};
   RooFunctor functor{pdf, {x}, {}};
   for (int index : {0, 1, 0}) {
      cat.setIndex(index);
      x.setVal(2.0);
      const double ref = pdf.getVal(normSet);
      EXPECT_NEAR(functor(2.0), ref, 1e-12 * ref) << "category index " << index;
   }
}

// The functor must give the same results as getVal() for parameters that are
// changed between calls, also with a normalization integral.
TEST(RooFunctor, ChangedParameters)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0.0, 10.0};
   RooRealVar mu{"mu", "mu", 4.0, 0.0, 10.0};
   RooRealVar sigma{"sigma", "sigma", 2.0, 0.1, 10.0};
   RooGenericPdf gauss{"gauss", "std::exp(-0.5 * std::pow((x[0] - x[1]) / x[2], 2))", {x, mu, sigma}};

   RooArgSet normSet{x};
   RooFunctor functor{gauss, {x}, {mu}};
   for (double muVal : {4.0, 7.0}) {
      const double xVal = 6.0;
      x.setVal(xVal);
      mu.setVal(muVal);
      const double ref = gauss.getVal(normSet);
      EXPECT_NEAR(functor(&xVal, &muVal), ref, 1e-12 * ref) << "mu = " << muVal;
   }
}
