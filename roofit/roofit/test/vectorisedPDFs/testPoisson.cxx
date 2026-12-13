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

#include "RooPoisson.h"

#include "RooFit/Detail/MathFuncs.h"

#include <cmath>

class TestPoisson : public PDFTest {
protected:
   TestPoisson() : PDFTest("Poisson")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -10, 100);
      auto mean = std::make_unique<RooRealVar>("mean", "Mean of Poisson", 2., 0., 50);
      _pdf = std::make_unique<RooPoisson>("Pois", "Poisson PDF", *x, *mean);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(mean));
   }
};

FIT_TEST_BATCH(TestPoisson, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestPoisson, CompareBatchScalar)

class TestPoissonOddMean : public PDFTest {
protected:
   TestPoissonOddMean() : PDFTest("PoissonOddMean")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -10, 50);
      auto mean = std::make_unique<RooRealVar>("mean", "Mean of Poisson", 7.5, 0., 50);
      _pdf = std::make_unique<RooPoisson>("Pois", "Poisson PDF", *x, *mean);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(mean));
   }
};

FIT_TEST_BATCH(TestPoissonOddMean, DISABLED_RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestPoissonOddMean, CompareBatchScalar)

class TestPoissonOddMeanNoRounding : public PDFTest {
protected:
   TestPoissonOddMeanNoRounding() : PDFTest("PoissonOddMeanNoRounding")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 0., 100);
      auto mean = std::make_unique<RooRealVar>("mean", "Mean of Poisson", 7.8529298854862928, 0., 10);
      _pdf = std::make_unique<RooPoisson>("Pois", "Poisson PDF", *x, *mean, true);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(mean));

      _toleranceParameter = 1.2E-5;
      // For i686, this needs to be a bit less strict:
      _toleranceCompareBatches = 1.5E-13;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestPoissonOddMeanNoRounding, CompareFixedValuesUnnorm);
COMPARE_FIXED_VALUES_NORM(TestPoissonOddMeanNoRounding, CompareFixedValuesNorm);
COMPARE_FIXED_VALUES_NORM_LOG(TestPoissonOddMeanNoRounding, CompareFixedValuesNormLog);

// Fit tests have a small bias. Unclear why.
FIT_TEST_SCALAR(TestPoissonOddMeanNoRounding, DISABLED_RunScalar)
FIT_TEST_BATCH(TestPoissonOddMeanNoRounding, DISABLED_RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestPoissonOddMeanNoRounding, CompareBatchScalar)

// Without protection, a negative mean must give NaN in the batched code for every x, like
// RooPoisson::evaluate(). For x = 0, the batched code returned exp(-mean) > 1 instead.
TEST(Poisson, BatchedNegativeMeanUnprotected)
{
   RooRealVar x("x", "x", 0, 0, 100);
   RooRealVar mean("mean", "mean", -0.5, -10, 10);
   RooPoisson pdf("pdf", "pdf", x, mean);
   pdf.protectNegativeMean(false);

   RooDataSet data("data", "data", x);
   for (double val : {0.0, 1.0, 3.0}) {
      x.setVal(val);
      data.add(x);
   }

   const RooArgSet noNormSet{};
   std::vector<double> batched = getValues(pdf, data, &noNormSet);
   for (int i = 0; i < data.numEntries(); ++i) {
      const double xVal = data.get(i)->getRealValue("x");
      EXPECT_TRUE(std::isnan(RooFit::Detail::MathFuncs::poisson(xVal, mean.getVal()))) << "x = " << xVal;
      EXPECT_TRUE(std::isnan(batched[i])) << "x = " << xVal << ", batched = " << batched[i];
   }

   // An NLL with one observed zero must be NaN for a negative mean, not the finite value -log(exp(-mean)) = mean.
   RooDataSet dataZero("dataZero", "dataZero", x);
   x.setVal(0);
   dataZero.add(x);
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(dataZero, RooFit::EvalBackend::Cpu())};
   EXPECT_TRUE(std::isnan(nll->getVal())) << "nll = " << nll->getVal();

   // With protection (the default), the batched code still returns 1e-3 for a negative mean.
   pdf.protectNegativeMean(true);
   RooDataSet dataProtected("dataProtected", "dataProtected", x);
   for (double val : {0.0, 1.0}) {
      x.setVal(val);
      dataProtected.add(x);
   }
   for (double val : getValues(pdf, dataProtected, &noNormSet)) {
      EXPECT_EQ(val, 1.E-3);
   }
}
