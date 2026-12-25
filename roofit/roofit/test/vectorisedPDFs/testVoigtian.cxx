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
#include "RooVoigtian.h"
#include "RooFit/Evaluator.h"

#include <cmath>
#include <vector>

class TestVoigtian : public PDFTest {
protected:
   TestVoigtian() : PDFTest("Voigtian")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 1, 0.1, 10);
      auto mean = std::make_unique<RooRealVar>("mean", "mean", 1, 0.1, 10);
      auto width = std::make_unique<RooRealVar>("width", "width", 0.8, 0.1, 0.9);
      auto sigma = std::make_unique<RooRealVar>("sigma", "sigma", 0.7, 0.1, 0.9);

      _pdf = std::make_unique<RooVoigtian>("Voigtian", "Voigtian PDF", *x, *mean, *width, *sigma);

      //      _variablesToPlot.add(*x);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(mean));
      _parameters.addOwned(std::move(width));
      _parameters.addOwned(std::move(sigma));

      _toleranceParameter = 2.E-5;
      _toleranceCorrelation = 4.E-4;
      _toleranceCompareLogs = 5.E-12;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestVoigtian, CompareFixedUnnorm)
COMPARE_FIXED_VALUES_NORM(TestVoigtian, CompareFixedNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestVoigtian, CompareFixedNormLog)
FIT_TEST_BATCH(TestVoigtian, RunBatch)
class TestVoigtianInXandMean : public PDFTest {
protected:
   TestVoigtianInXandMean() : PDFTest("Voigtian(x,m)")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 1, 0.1, 10);
      auto mean = std::make_unique<RooRealVar>("mean", "mean", 1, 0.1, 10);
      auto width = std::make_unique<RooRealVar>("width", "width", 0.5, 0.1, 0.9);
      auto sigma = std::make_unique<RooRealVar>("sigma", "sigma", 0.5, 0.1, 0.9);

      _pdf = std::make_unique<RooVoigtian>("Voigtian", "Voigtian PDF", *x, *mean, *width, *sigma);

      //_variablesToPlot.add(*x);

      _variables.addOwned(std::move(x));
      _variables.addOwned(std::move(mean));

      _parameters.addOwned(std::move(width));
      _parameters.addOwned(std::move(sigma));

      // The normalization integral over x and mean is a 2D numeric integral,
      // which is computed again for every event in the scalar evaluation.
      _scalarNormStride = 100;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestVoigtianInXandMean, CompareFixedUnnorm)
COMPARE_FIXED_VALUES_NORM(TestVoigtianInXandMean, CompareFixedNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestVoigtianInXandMean, CompareFixedNormLog)
FIT_TEST_BATCH(TestVoigtianInXandMean, RunBatch)
class TestVoigtianFast : public TestVoigtian {
protected:
   TestVoigtianFast() { static_cast<RooVoigtian &>(*_pdf).selectFastAlgorithm(); }
};

COMPARE_FIXED_VALUES_UNNORM(TestVoigtianFast, CompareFixedUnnorm)

TEST_F(TestVoigtianFast, CompareFixedUnnormMultithreaded)
{
   constexpr std::size_t nEvents = 200001;
   auto *x = static_cast<RooRealVar *>(_variables.find("x"));
   ASSERT_NE(x, nullptr);

   std::vector<double> xValues(nEvents);
   std::vector<double> scalarValues(nEvents);
   const double xMin = x->getMin();
   const double xMax = x->getMax();

   for (std::size_t i = 0; i < nEvents; ++i) {
      xValues[i] = xMin + (xMax - xMin) * i / (nEvents - 1);
      x->setVal(xValues[i]);
      scalarValues[i] = _pdf->getVal(nullptr);
   }

   RooFit::Evaluator evaluator(*_pdf);
   evaluator.setInput("x", xValues, false);
   evaluator.setNThreads(4);
   const auto batchValues = evaluator.run();

   ASSERT_EQ(batchValues.size(), nEvents);

   double maximalRelativeError = 0.0;
   std::size_t maximalErrorEvent = 0;
   for (std::size_t i = 0; i < nEvents; ++i) {
      const double relativeError = std::abs(scalarValues[i] - batchValues[i]) / std::abs(scalarValues[i]);
      if (relativeError > maximalRelativeError) {
         maximalRelativeError = relativeError;
         maximalErrorEvent = i;
      }
   }

   EXPECT_LE(maximalRelativeError, _toleranceCompareBatches) << "Maximum relative error at event " << maximalErrorEvent;
}
