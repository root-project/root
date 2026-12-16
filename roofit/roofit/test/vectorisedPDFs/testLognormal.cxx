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

#include "RooFit/Evaluator.h"
#include "RooHelpers.h"
#include "RooLognormal.h"

#include <vector>

class TestLognormal : public PDFTest {
protected:
   TestLognormal() : PDFTest("Lognormal")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 1, 0.1, 10);
      auto m0 = std::make_unique<RooRealVar>("m0", "m0", 5, 0.1, 10);
      auto k = std::make_unique<RooRealVar>("k", "k", 0.6, 0.1, 0.9);

      _pdf = std::make_unique<RooLognormal>("Lognormal", "Lognormal PDF", *x, *m0, *k);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(m0));
      _parameters.addOwned(std::move(k));

      // Standard of 1.E-14 is too strong.
      _toleranceCompareBatches = 8.E-14;
      _toleranceParameter = 2e-6;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestLognormal, CompareFixedUnnorm)
COMPARE_FIXED_VALUES_NORM(TestLognormal, CompareFixedNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestLognormal, CompareFixedNormLog)
FIT_TEST_SCALAR(TestLognormal, RunScalar)
FIT_TEST_BATCH(TestLognormal, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestLognormal, CompareBatchScalar)

class TestLognormalInMeanAndX : public PDFTest {
protected:
   TestLognormalInMeanAndX() : PDFTest("Lognormal(x, mean)")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 1, 0.1, 10);
      auto m0 = std::make_unique<RooRealVar>("m0", "m0", 1, 0.1, 10);
      auto k = std::make_unique<RooRealVar>("k", "k", 2, 1.1, 10);

      _pdf = std::make_unique<RooLognormal>("Lognormal", "Lognormal PDF", *x, *m0, *k);

      //_variablesToPlot.add(*x);

      _variables.addOwned(std::move(x));
      _variables.addOwned(std::move(m0));

      _parameters.addOwned(std::move(k));

      // Standard of 1.E-14 is slightly too strong.
      _toleranceCompareBatches = 2.E-14;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestLognormalInMeanAndX, CompareFixedUnnorm)
COMPARE_FIXED_VALUES_NORM(TestLognormalInMeanAndX, CompareFixedNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestLognormalInMeanAndX, CompareFixedNormLog)
FIT_TEST_SCALAR(TestLognormalInMeanAndX, RunScalar)
FIT_TEST_BATCH(TestLognormalInMeanAndX, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestLognormalInMeanAndX, CompareBatchScalar)

// The batched evaluation used to return NaN for x <= 0, while the scalar one returns zero.
TEST(RooLognormal, BatchedEvaluationNonPositiveX)
{
   // The observable range intentionally includes non-positive values, which triggers a warning in the constructor.
   RooHelpers::LocalChangeMsgLevel changeMsgLvl{RooFit::ERROR};

   const std::vector<double> xValues{-1., 0., 0.5, 1., 3.};

   for (bool useStandardParametrization : {false, true}) {
      // The unsafe k value is 1 in the default parametrization and 0 in the standard one.
      RooRealVar x{"x", "x", -5., 5.};
      RooRealVar m0{"m0", "m0", useStandardParametrization ? 0.5 : 2., 0.1, 10.};
      RooRealVar k{"k", "k", useStandardParametrization ? 0.7 : 1.5, useStandardParametrization ? 0.1 : 1.1,
                   useStandardParametrization ? 0.9 : 2.};
      RooLognormal pdf{"pdf", "pdf", x, m0, k, useStandardParametrization};

      RooFit::Evaluator evaluator{pdf};
      evaluator.setInput("x", xValues, false);
      const auto results = evaluator.run();
      ASSERT_EQ(results.size(), xValues.size());

      for (std::size_t i = 0; i < xValues.size(); ++i) {
         x.setVal(xValues[i]);
         EXPECT_NEAR(results[i], pdf.getVal(), 1e-12)
            << "x = " << xValues[i] << ", standard = " << useStandardParametrization;
         if (xValues[i] <= 0.) {
            EXPECT_DOUBLE_EQ(results[i], 0.) << "x = " << xValues[i] << ", standard = " << useStandardParametrization;
         }
      }
   }
}
