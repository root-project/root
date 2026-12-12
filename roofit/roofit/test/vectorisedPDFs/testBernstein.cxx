// Author: Stephan Hageboeck, CERN  26 Apr 2019

/*****************************************************************************
 * RooFit
 * Authors:                                                                  *
 *   WV, Wouter Verkerke, UC Santa Barbara, verkerke@slac.stanford.edu       *
 *   DK, David Kirkby,    UC Irvine,         dkirkby@uci.edu                 *
 *                                                                           *
 * Copyright (c) 2000-2019, Regents of the University of California          *
 *                          and Stanford University. All rights reserved.    *
 *                                                                           *
 * Redistribution and use in source and binary forms,                        *
 * with or without modification, are permitted according to the terms        *
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)             *
 *****************************************************************************/

#include "VectorisedPDFTests.h"
#include "RooBernstein.h"

#include <cmath>
#include <string>

class TestBernstein2 : public PDFTest {
protected:
   TestBernstein2() : PDFTest("Bernstein2")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -10, 10);
      auto a1 = std::make_unique<RooRealVar>("a1", "a1", 1, 0.8, 1.2);
      auto a2 = new RooRealVar("a2", "a2", 1.5, 1.2, 1.8);
      a2->setConstant(true);

      _pdf = std::make_unique<RooBernstein>("bernstein2", "bernstein PDF 2 coefficients", *x, RooArgSet(*a1, *a2));

      _variables.addOwned(std::move(x));

      //_variablesToPlot.add(*x);

      _parameters.addOwned(std::move(a1));

      _toleranceParameter = 1.5e-6;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestBernstein2, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestBernstein2, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestBernstein2, CompareFixedNormLog)
FIT_TEST_SCALAR(TestBernstein2, RunScalar)
FIT_TEST_BATCH(TestBernstein2, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestBernstein2, CompareBatchScalar)

class TestBernstein5 : public PDFTest {
protected:
   TestBernstein5() : PDFTest("Bernstein5")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -100, 50);
      auto a1 = std::make_unique<RooRealVar>("a1", "a1", 0.8, 0.6, 1.2);
      auto a2 = new RooRealVar("a2", "a2", 0.0, -1.0, 1.0);
      auto a3 = new RooRealVar("a3", "a3", 0.09, 0.05, 0.4);
      auto a4 = new RooRealVar("a4", "a4", 0.0, 0.2, 0.8);
      auto a5 = std::make_unique<RooRealVar>("a5", "a5", 0.09, 0.05, 0.5);
      a4->setConstant(true);
      a3->setConstant(true);
      a2->setConstant(true);

      _pdf = std::make_unique<RooBernstein>("bernstein5", "bernstein PDF 5 coefficients", *x,
                                            RooArgSet(*a1, *a2, *a3, *a4, *a5));

      _variables.addOwned(std::move(x));

      //_variablesToPlot.add(*x);

      _parameters.addOwned(std::move(a1));
      _parameters.addOwned(std::move(a5));
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestBernstein5, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestBernstein5, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestBernstein5, CompareFixedNormLog)
FIT_TEST_SCALAR(TestBernstein5, RunScalar)
FIT_TEST_BATCH(TestBernstein5, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestBernstein5, CompareBatchScalar)

namespace {

// Compares the batched with the scalar evaluation of a RooBernstein with the given coefficients at the range limits
// and in between. Each call uses a fresh observable.
void compareBernsteinBatchedWithScalar(RooArgList const &coefs, bool normalise)
{
   RooRealVar x("x", "x", -2, 3);
   RooDataSet data("data", "data", x);
   for (double val : {-2.0, -1.3, 0.0, 0.7, 2.9, 3.0}) {
      x.setVal(val);
      data.add(x);
   }

   RooBernstein pdf("pdf", "pdf", x, coefs);
   const RooArgSet normSet = normalise ? RooArgSet{x} : RooArgSet{};
   std::vector<double> batched = getValues(pdf, data, &normSet);
   for (int i = 0; i < data.numEntries(); ++i) {
      x.setVal(data.get(i)->getRealValue("x"));
      EXPECT_NEAR(batched[i], pdf.getVal(normSet), 1e-12)
         << "degree = " << coefs.size() - 1 << ", normalise = " << normalise << ", x = " << x.getVal();
   }
}

} // namespace

// At x == xmax the batched code must not divide by 1 - x, which is zero there.
TEST(Bernstein, BatchedAtRangeEdges)
{
   const std::vector<double> coefVals{1.0, 0.5, 2.0, 0.3, 1.7, 0.8};
   RooArgList coefs;
   for (std::size_t degree = 0; degree < coefVals.size(); ++degree) {
      const std::string name = "c" + std::to_string(degree);
      coefs.addOwned(std::make_unique<RooRealVar>(name.c_str(), name.c_str(), coefVals[degree]));
      compareBernsteinBatchedWithScalar(coefs, /*normalise=*/false);
      compareBernsteinBatchedWithScalar(coefs, /*normalise=*/true);
   }

   // One event at xmax must not make the NLL NaN.
   RooRealVar x("x", "x", -2, 3);
   const RooArgSet normSet{x};
   RooDataSet data("data", "data", x);
   for (double val : {-1.0, 0.5, 3.0}) {
      x.setVal(val);
      data.add(x);
   }
   RooBernstein pdf("pdf", "pdf", x, RooArgList{coefs[0], coefs[1]});
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, RooFit::EvalBackend::Cpu())};
   double expected = 0.0;
   for (int i = 0; i < data.numEntries(); ++i) {
      x.setVal(data.get(i)->getRealValue("x"));
      expected -= std::log(pdf.getVal(normSet));
   }
   EXPECT_NEAR(nll->getVal(), expected, 1e-12);
}

// Without coefficients, the batched code must not read outside the coefficient list. It returns NaN like
// RooFit::Detail::MathFuncs::bernstein().
TEST(Bernstein, BatchedNoCoefficients)
{
   RooRealVar x("x", "x", -2, 3);
   RooDataSet data("data", "data", x);
   for (double val : {-2.0, 0.0, 3.0}) {
      x.setVal(val);
      data.add(x);
   }
   RooBernstein pdf("pdf", "pdf", x, RooArgList{});
   const RooArgSet noNormSet{};
   for (double val : getValues(pdf, data, &noNormSet)) {
      EXPECT_TRUE(std::isnan(val)) << "batched value is " << val;
   }
}
