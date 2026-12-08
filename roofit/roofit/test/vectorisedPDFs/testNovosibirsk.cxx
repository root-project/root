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
#include "RooNovosibirsk.h"

#include <cmath>

class TestNovosibirsk : public PDFTest {
protected:
   TestNovosibirsk() : PDFTest("Novosibirsk")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 0, -5, 1.1);
      auto peak = std::make_unique<RooRealVar>("peak", "peak", 0.5, 0, 1);
      auto width = std::make_unique<RooRealVar>("width", "width", 1.1, 0.5, 3.);
      auto tail = std::make_unique<RooRealVar>("tail", "tail", 1.0, 0.5, 1.1);

      _pdf = std::make_unique<RooNovosibirsk>("Novosibirsk", "Novosibirsk", *x, *peak, *width, *tail);

      //      for (auto var : {x}) {
      //        _variablesToPlot.add(*var);
      //      }

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(peak));
      _parameters.addOwned(std::move(width));
      _parameters.addOwned(std::move(tail));

      _toleranceParameter = 1e-4;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestNovosibirsk, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestNovosibirsk, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestNovosibirsk, CompareFixedNormLog)
FIT_TEST_SCALAR(TestNovosibirsk, RunScalar)
FIT_TEST_BATCH(TestNovosibirsk, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestNovosibirsk, CompareBatchScalar)

// The batched code must handle the special cases of RooNovosibirsk::evaluate(): a Gaussian for tail = 0, and zero
// where the argument of the logarithm is not positive.
TEST(Novosibirsk, BatchedBoundaryCases)
{
   RooRealVar x("x", "x", 0, -5, 5);
   RooRealVar peak("peak", "peak", 0.5);
   RooRealVar width("width", "width", 1.1);
   RooRealVar tail("tail", "tail", 0.0);
   RooNovosibirsk pdf("pdf", "pdf", x, peak, width, tail);

   RooDataSet data("data", "data", x);
   for (double val : {-2.0, 0.5, 1.0, 3.0}) {
      x.setVal(val);
      data.add(x);
   }

   const RooArgSet noNormSet;
   for (double tailVal : {0.0, 1.0}) {
      tail.setVal(tailVal);
      std::vector<double> batched = getValues(pdf, data, &noNormSet);
      for (int i = 0; i < data.numEntries(); ++i) {
         x.setVal(data.get(i)->getRealValue("x"));
         EXPECT_NEAR(batched[i], pdf.getVal(), 1e-12) << "tail = " << tailVal << ", x = " << x.getVal();
      }
   }

   // With tail = 0, the likelihood must be finite and match the one from getVal().
   tail.setVal(0.0);
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data)};
   const RooArgSet normSet{x};
   double expectedNll = 0.0;
   for (int i = 0; i < data.numEntries(); ++i) {
      x.setVal(data.get(i)->getRealValue("x"));
      expectedNll -= std::log(pdf.getVal(normSet));
   }
   EXPECT_TRUE(std::isfinite(nll->getVal()));
   EXPECT_NEAR(nll->getVal(), expectedNll, 1e-9);
}
