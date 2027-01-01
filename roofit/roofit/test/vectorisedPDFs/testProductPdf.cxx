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

#include "RooProdPdf.h"
#include "RooGaussian.h"

class TestProdPdf : public PDFTest {
protected:
   TestProdPdf() : PDFTest("Gauss(x) * Gauss(y)")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 1, -7, 7);
      auto m1 = std::make_unique<RooRealVar>("m1", "m1", -0.3, -5., 5.);
      auto s1 = std::make_unique<RooRealVar>("s1", "s1", 1.5, 0.7, 5.);
      auto y = std::make_unique<RooRealVar>("y", "y", 1, -5., 5.);
      auto m2 = std::make_unique<RooRealVar>("m2", "m2", 0.4, -5., 5.);
      auto s2 = std::make_unique<RooRealVar>("s2", "s2", 2., 0.7, 10.);

      // Make a 2D PDF
      auto g1 = std::make_unique<RooGaussian>("gaus1", "gaus1", *x, *m1, *s1);
      auto g2 = std::make_unique<RooGaussian>("gaus2", "gaus2", *y, *m2, *s2);
      _pdf = std::make_unique<RooProdPdf>("prod", "prod", RooArgSet(*g1, *g2));

      _variables.addOwned(std::move(x));
      _variables.addOwned(std::move(y));

      _parameters.addOwned(std::move(m1));
      _parameters.addOwned(std::move(s1));
      _parameters.addOwned(std::move(m2));
      _parameters.addOwned(std::move(s2));

      _otherObjects.addOwned(std::move(g1));
      _otherObjects.addOwned(std::move(g2));

      //      _variablesToPlot.add(*x);
      //      _variablesToPlot.add(*y);
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestProdPdf, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestProdPdf, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestProdPdf, CompareFixedValuesNormLog)

FIT_TEST_BATCH(TestProdPdf, FitBatch)

TEST(RooProdPdf, NestedConditionalProduct)
{
   RooRealVar x{"x", "x", -3., 3.};
   RooRealVar y{"y", "y", -3., 3.};
   RooRealVar z{"z", "z", -3., 3.};
   RooGaussian gx{"gx", "gx", x, y, 1.};
   RooGaussian gy{"gy", "gy", y, 0., 1.};
   RooGaussian gz{"gz", "gz", z, 0., 2.};
   RooProdPdf inner{"inner", "inner", RooArgSet{gy, gz}};
   RooProdPdf model{"model", "model", RooArgSet{inner}, RooFit::Conditional(gx, x)};
   const RooArgSet xyz{x, y, z};
   const RooArgSet normX{x};
   const RooArgSet empty;
   RooDataSet data{"data", "data", xyz};
   std::vector<double> raw;
   std::vector<double> conditional;
   for (double value : {-1., 0., 2.}) {
      x.setVal(value);
      y.setVal(1. - value);
      z.setVal(0.5 * value);
      data.add(xyz);
      raw.push_back(gx.getVal() * gy.getVal() * gz.getVal());
      conditional.push_back(gx.getVal(normX));
      EXPECT_NEAR(model.getVal(), raw.back(), 1.e-12);
   }

   // An empty set keeps every factor. Normalising over x drops the y,z marginal.
   const auto unnormalised = getValues(model, data, &empty);
   const auto givenY = getValues(model, data, &normX);
   ASSERT_EQ(unnormalised.size(), raw.size());
   ASSERT_EQ(givenY.size(), conditional.size());
   for (std::size_t i = 0; i < raw.size(); ++i) {
      EXPECT_NEAR(unnormalised[i], raw[i], 1.e-12);
      EXPECT_NEAR(givenY[i], conditional[i], 1.e-12);
   }
}
