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
#include "RooBukinPdf.h"

#include "RooFit/Evaluator.h"
#include "RooNumIntConfig.h"

#include <cmath>
#include <vector>

class TestBukin : public PDFTest {
protected:
   TestBukin() : PDFTest("Bukin")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", 0.6, -15., 10.);
      auto Xp = std::make_unique<RooRealVar>("Xp", "Xp", 0.5, -3., 5.);
      auto sigp = std::make_unique<RooRealVar>("sigp", "sigp", 3., 1., 5.);
      auto xi = new RooRealVar("xi", "xi", -0.2, -0.3, 0.3);
      auto rho1 = new RooRealVar("rho1", "rho1", -0.1, -0.3, -0.05);
      auto rho2 = new RooRealVar("rho2", "rho2", 0.15, 0.05, 0.25);
      _pdf = std::make_unique<RooBukinPdf>("bukin", "bukin", *x, *Xp, *sigp, *xi, *rho1, *rho2);
      xi->setConstant(true);
      rho1->setConstant(true);
      rho2->setConstant(true);

      _variables.addOwned(std::move(x));

      // for (auto var : {x}) {
      //_variablesToPlot.add(*var);
      //}

      _parameters.addOwned(std::move(Xp));
      _parameters.addOwned(std::move(sigp));

      _toleranceParameter = 3e-5;
      _toleranceCompareBatches = 2.5e-14;
      //_toleranceCompareLogs{2.E-14};

      // make the integrator slightly more precise (1e-6 -> 1e-7) to reduce inaccuracy in fitting
      RooAbsReal::defaultIntegratorConfig()->setEpsAbs(1e-7);
      RooAbsReal::defaultIntegratorConfig()->setEpsRel(1e-7);
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestBukin, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestBukin, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestBukin, CompareFixedNormLog)
FIT_TEST_SCALAR(TestBukin, RunScalar)
FIT_TEST_BATCH(TestBukin, RunBatch)
FIT_TEST_BATCH_VS_SCALAR(TestBukin, CompareBatchScalar)

TEST(RooBukinPdf, SmallAsymmetry)
{
   RooRealVar x{"x", "x", -5., 5.};
   RooRealVar xi{"xi", "xi", -0.5, 0.5};
   RooRealVar peak{"peak", "peak", 0.};
   RooRealVar width{"width", "width", 1., 0.5, 2.};
   RooRealVar rhoL{"rhoL", "rhoL", -0.1, -0.5, -0.01};
   RooRealVar rhoR{"rhoR", "rhoR", 0.1, 0.01, 0.5};
   RooBukinPdf pdf{"pdf", "pdf", x, peak, width, xi, rhoL, rhoR};
   const double halfWidth = std::sqrt(2 * std::log(2.));
   const double oldThreshold = std::exp(-6.);
   const double eps = 1.e-10;

   for (double a : {0., 1.e-12, 0.002, oldThreshold - eps, oldThreshold, oldThreshold + eps, 0.2}) {
      for (double sign : {-1., 1.}) {
         xi.setVal(sign * a);
         const double r = std::hypot(1., a);
         const double shift = sign * a / r;
         const double left = halfWidth * (shift - 1.);
         const double right = halfWidth * (shift + 1.);
         // Halfway in the logarithmic core coordinate, the exponent is -log(2)/4.
         const double mid = halfWidth * (1. + sign * a / (r + 1.)) / (2 * r);
         const std::vector<double> points{left - eps, left + eps, 0., mid, right - eps, right + eps};
         const std::vector<double> expected{0.5, 0.5, 1., std::exp2(-0.25), 0.5, 0.5};
         RooFit::Evaluator evaluator{pdf};
         evaluator.setInput("x", points, false);
         const auto batch = evaluator.run();
         ASSERT_EQ(batch.size(), points.size());
         for (std::size_t i = 0; i < points.size(); ++i) {
            x.setVal(points[i]);
            EXPECT_NEAR(pdf.getVal(), expected[i], 2.e-10) << "xi=" << xi.getVal() << ", x=" << points[i];
            EXPECT_NEAR(batch[i], expected[i], 2.e-10) << "xi=" << xi.getVal() << ", x=" << points[i];
         }
      }
   }
}
