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
#include "RooPolynomial.h"
#include "RooPolyVar.h"

class TestPolynomial2 : public PDFTest {
protected:
   TestPolynomial2() : PDFTest("Polynomial2")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -10, 10);
      auto a1 = std::make_unique<RooRealVar>("a1", "a1", 0.3, 0.01, 0.5);
      auto a2 = std::make_unique<RooRealVar>("a2", "a2", 0.2, 0.01, 0.5);

      _pdf = std::make_unique<RooPolynomial>("polynomial2", "polynomial PDF 2 coefficients", *x, RooArgSet{*a1, *a2});

      //_variablesToPlot.add(*x);

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(a1));
      _parameters.addOwned(std::move(a2));
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestPolynomial2, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestPolynomial2, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestPolynomial2, CompareFixedNormLog)
FIT_TEST_SCALAR(TestPolynomial2, DISABLED_RunScalar) // Save time
FIT_TEST_BATCH(TestPolynomial2, DISABLED_RunBatch)   // Save time
FIT_TEST_BATCH_VS_SCALAR(TestPolynomial2, CompareBatchScalar)

class TestPolynomial5 : public PDFTest {
protected:
   TestPolynomial5() : PDFTest("Polynomial5")
   {
      auto x = std::make_unique<RooRealVar>("x", "x", -150, 40);
      auto a0 = new RooRealVar("a0", "a0", 1000.0);
      auto a1 = new RooRealVar("a1", "a1", 1.0, 0.0, 3.0);
      auto a2 = std::make_unique<RooRealVar>("a2", "a2", 10.0, 9.0, 12.0);
      auto a3 = new RooRealVar("a3", "a3", 0.09, 0.05, 0.1);
      auto a4 = std::make_unique<RooRealVar>("a4", "a4", 0.001, 0.0005, 0.002);
      auto a5 = std::make_unique<RooRealVar>("a5", "a5", 0.0000009, 0.0000005, 0.000005);
      a0->setConstant(true);
      a1->setConstant(true);
      a3->setConstant(true);
      a4->setConstant(true);

      _pdf = std::make_unique<RooPolynomial>("polynomial5", "polynomial PDF 5 coefficients", *x,
                                             RooArgSet{*a0, *a1, *a2, *a3, *a4, *a5}, 0);

      //      _variablesToPlot.add(*x);
      //      _printLevel = 2;

      _variables.addOwned(std::move(x));

      _parameters.addOwned(std::move(a2));
      _parameters.addOwned(std::move(a4));
      _parameters.addOwned(std::move(a5));

      _toleranceParameter = 2.E-5;
   }
};

COMPARE_FIXED_VALUES_UNNORM(TestPolynomial5, CompareFixedValuesUnnorm)
COMPARE_FIXED_VALUES_NORM(TestPolynomial5, CompareFixedValuesNorm)
COMPARE_FIXED_VALUES_NORM_LOG(TestPolynomial5, CompareFixedNormLog)
FIT_TEST_SCALAR(TestPolynomial5, DISABLED_RunScalar) // Save time
FIT_TEST_BATCH(TestPolynomial5, DISABLED_RunBatch)   // Save time
FIT_TEST_BATCH_VS_SCALAR(TestPolynomial5, CompareBatchScalar)

namespace {

// Compares the batched with the scalar evaluation of `makeFunc(x)` for several values of x, including zero and
// negative ones. Each call uses a fresh observable.
template <class MakeFunc>
void compareBatchedWithScalar(MakeFunc makeFunc, int lowestOrder, bool normalise = false)
{
   RooRealVar x("x", "x", 0, -10, 10);
   RooDataSet data("data", "data", x);
   for (double val : {-3.0, -1.0, 0.0, 0.5, 1.0, 5.0}) {
      x.setVal(val);
      data.add(x);
   }

   std::unique_ptr<RooAbsReal> func = makeFunc(x);
   const RooArgSet normSet = normalise ? RooArgSet{x} : RooArgSet{};
   std::vector<double> batched = getValues(*func, data, &normSet);
   for (int i = 0; i < data.numEntries(); ++i) {
      x.setVal(data.get(i)->getRealValue("x"));
      EXPECT_NEAR(batched[i], func->getVal(normSet), 1e-12)
         << func->GetName() << ", lowestOrder = " << lowestOrder << ", x = " << x.getVal();
   }
}

} // namespace

// The batched code must put the skipped orders below lowestOrder at the right powers of x, and only RooPolynomial
// (not RooPolyVar) has an implied constant term of one if lowestOrder > 0.
TEST(Polynomial, BatchedLowestOrder)
{
   RooRealVar a0("a0", "a0", -1.0);
   RooRealVar a1("a1", "a1", 0.0);
   RooRealVar a2("a2", "a2", 0.02);

   for (int lowestOrder : {0, 1, 2, 3}) {
      compareBatchedWithScalar(
         [&](RooRealVar &x) {
            return std::make_unique<RooPolynomial>("pdf", "pdf", x, RooArgList{a0, a1, a2}, lowestOrder);
         },
         lowestOrder);
      compareBatchedWithScalar(
         [&](RooRealVar &x) {
            return std::make_unique<RooPolynomial>("pdfNoCoefs", "pdfNoCoefs", x, RooArgList{}, lowestOrder);
         },
         lowestOrder);
   }

   // Normalised over x.
   RooRealVar b0("b0", "b0", 0.3);
   RooRealVar b1("b1", "b1", 0.01);
   compareBatchedWithScalar(
      [&](RooRealVar &x) { return std::make_unique<RooPolynomial>("pdfNorm", "pdfNorm", x, RooArgList{b0, b1}, 2); }, 2,
      /*normalise=*/true);
}

TEST(PolyVar, BatchedLowestOrder)
{
   RooRealVar a0("a0", "a0", 0.5);
   RooRealVar a1("a1", "a1", -0.1);
   RooRealVar a2("a2", "a2", 0.02);

   for (int lowestOrder : {0, 1, 2, 3}) {
      compareBatchedWithScalar(
         [&](RooRealVar &x) {
            return std::make_unique<RooPolyVar>("func", "func", x, RooArgList{a0, a1, a2}, lowestOrder);
         },
         lowestOrder);
      compareBatchedWithScalar(
         [&](RooRealVar &x) {
            return std::make_unique<RooPolyVar>("funcNoCoefs", "funcNoCoefs", x, RooArgList{}, lowestOrder);
         },
         lowestOrder);
   }
}
