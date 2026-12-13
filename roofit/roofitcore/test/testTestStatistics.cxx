// Tests for RooNLLVar and the other test statistics
// Authors: Stephan Hageboeck, CERN 10/2020
//          Jonas Rembser, CERN 10/2022

#include <RooBinWidthFunction.h>
#include <RooBinning.h>
#include <RooCachedPdf.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooExtendPdf.h>
#include <RooFitResult.h>
#include <RooGlobalFunc.h>
#include <RooHelpers.h>
#include <RooHistFunc.h>
#include <RooHistPdf.h>
#ifdef ROOFIT_LEGACY_EVAL_BACKEND
#include "../src/RooNLLVar.h"
#endif
#include <RooPlot.h>
#include <RooPolyVar.h>
#include <RooProdPdf.h>
#include <RooProduct.h>
#include <RooRandom.h>
#include <RooRealSumPdf.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooWorkspace.h>
#include <RooFormulaVar.h>
#include <RooGenericPdf.h>
#include <RooAddPdf.h>

#include <TH1D.h>
#include <TMath.h>

#include "gtest_wrapper.h"

#include <cmath>
#include <memory>
#include <numeric>

namespace {

double getVal(const char *name, const RooArgSet &set)
{
   return static_cast<const RooRealVar &>(set[name]).getVal();
}

double getErr(const char *name, const RooArgSet &set)
{
   return static_cast<const RooRealVar &>(set[name]).getError();
}

std::unique_ptr<RooDataHist> generateBinnedAsimov(RooAbsPdf const &pdf, RooRealVar &x, int nEvents)
{
   auto dataH = std::make_unique<RooDataHist>("dataH", "dataH", RooArgSet{x});
   RooAbsBinning &xBinning = x.getBinning();
   for (int iBin = 0; iBin < x.numBins(); ++iBin) {
      x.setRange("bin", xBinning.binLow(iBin), xBinning.binHigh(iBin));
      std::unique_ptr<RooAbsReal> integ{pdf.createIntegral(x, RooFit::NormSet(x), RooFit::Range("bin"))};
      integ->getVal();
      dataH->set(iBin, nEvents * integ->getVal(), -1);
   }
   return dataH;
}

} // namespace

using TestStatisticTest = RooFitEvalBackendTest;

TEST_P(TestStatisticTest, IntegrateBins)
{
   RooWorkspace ws;
   ws.factory("PowerSum::pow(x[0.1, 5.1], {1.0}, {a[-0.3, -5., 5.]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &a = *ws.var("a");
   RooAbsPdf &pdf = *ws.pdf("pow");

   x.setBins(10);

   RooArgSet targetValues;
   RooArgSet(a).snapshot(targetValues);

   using namespace RooFit;

   std::unique_ptr<RooDataHist> dataH(generateBinnedAsimov(pdf, x, 10000));
   auto dataS = std::make_unique<RooDataSet>("data", "data", x, Import(*dataH));

   std::unique_ptr<RooPlot> frame(x.frame());
   dataH->plotOn(frame.get(), MarkerColor(kRed));
   dataS->plotOn(frame.get(), Name("data"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit1(pdf.fitTo(*dataS, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false)));
   pdf.plotOn(frame.get(), LineColor(kRed), Name("standard"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit2(
      pdf.fitTo(*dataS, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false), IntegrateBins(1.E-3)));
   pdf.plotOn(frame.get(), LineColor(kBlue), Name("highRes"));

   EXPECT_GT(std::abs(getVal("a", targetValues) - getVal("a", fit1->floatParsFinal())),
             1. * getErr("a", fit1->floatParsFinal()))
      << "Expecting a bias when sampling PDF in bin centre.";

   EXPECT_NEAR(getVal("a", targetValues), getVal("a", fit2->floatParsFinal()), 1. * getErr("a", fit2->floatParsFinal()))
      << "Expect reduced bias with high-resolution sampling.";

   EXPECT_GT(frame->chiSquare("standard", "data", 1) * 0.9, frame->chiSquare("highRes", "data", 1))
      << "Expect chi2/ndf at least 10% better.";
}

/// Prepare a RooDataSet that looks like the one that HistFactory uses:
/// It pretends to be an unbinned dataset, but instead of single events,
/// events are aggregated in the bin centres using weights.
TEST_P(TestStatisticTest, IntegrateBins_SubRange)
{
   RooWorkspace ws;
   ws.factory("PowerSum::pow(x[0.1, 5.1], {1.0}, {a[-0.3, -5., 5.]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &a = *ws.var("a");
   RooAbsPdf &pdf = *ws.pdf("pow");

   x.setBins(10);
   x.setRange("range", 0.1, 4.1);
   x.setBins(8, "range"); // consistent binning

   RooArgSet targetValues;
   RooArgSet(a).snapshot(targetValues);

   using namespace RooFit;

   std::unique_ptr<RooDataHist> dataH(generateBinnedAsimov(pdf, x, 10000));
   auto dataS = std::make_unique<RooDataSet>("data", "data", x, Import(*dataH));

   std::unique_ptr<RooPlot> frame(x.frame());
   dataH->plotOn(frame.get(), MarkerColor(kRed));
   dataS->plotOn(frame.get(), Name("data"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit1(
      pdf.fitTo(*dataS, Save(), PrintLevel(-1), Range("range"), _evalBackend, SumW2Error(false)));
   pdf.plotOn(frame.get(), LineColor(kRed), Name("standard"), Range("range"), NormRange("range"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit2(
      pdf.fitTo(*dataS, Save(), PrintLevel(-1), Range("range"), _evalBackend, SumW2Error(false), IntegrateBins(1.E-3)));
   pdf.plotOn(frame.get(), LineColor(kBlue), Name("highRes"), Range("range"), NormRange("range"));

   EXPECT_GT(std::abs(getVal("a", targetValues) - getVal("a", fit1->floatParsFinal())),
             1. * getErr("a", fit1->floatParsFinal()))
      << "Expecting a bias when sampling PDF in bin centre.";

   EXPECT_NEAR(getVal("a", targetValues), getVal("a", fit2->floatParsFinal()), 1. * getErr("a", fit2->floatParsFinal()))
      << "Expect reduced bias with high-resolution sampling.";

   EXPECT_GT(frame->chiSquare("standard", "data", 1) * 0.9, frame->chiSquare("highRes", "data", 1))
      << "Expect chi2/ndf at least 10% better.";
}

/// Prepare a RooDataSet that looks like the one that HistFactory uses:
/// It pretends to be an unbinned dataset, but instead of single events,
/// events are aggregated in the bin centres using weights.
TEST_P(TestStatisticTest, IntegrateBins_CustomBinning)
{
   RooWorkspace ws;
   ws.factory("PowerSum::pow(x[1.0, 5.], {1.0}, {a[-0.3, -5., 5.]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &a = *ws.var("a");
   RooAbsPdf &pdf = *ws.pdf("pow");

   RooBinning binning(1., 5.);
   binning.addBoundary(1.5);
   binning.addBoundary(2.0);
   binning.addBoundary(3.);
   binning.addBoundary(4.);
   x.setBinning(binning);

   RooArgSet targetValues;
   RooArgSet(a).snapshot(targetValues);

   using namespace RooFit;

   std::unique_ptr<RooDataHist> dataH(generateBinnedAsimov(pdf, x, 50000));
   auto dataS = std::make_unique<RooDataSet>("data", "data", x, Import(*dataH));

   std::unique_ptr<RooPlot> frame(x.frame());
   dataH->plotOn(frame.get(), Name("dataHist"), MarkerColor(kRed));
   dataS->plotOn(frame.get(), Name("data"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit1(pdf.fitTo(*dataS, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false)));
   pdf.plotOn(frame.get(), LineColor(kRed), Name("standard"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit2(
      pdf.fitTo(*dataS, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false), IntegrateBins(1.E-3)));
   pdf.plotOn(frame.get(), LineColor(kBlue), Name("highRes"));

   EXPECT_GT(std::abs(getVal("a", targetValues) - getVal("a", fit1->floatParsFinal())),
             1. * getErr("a", fit1->floatParsFinal()))
      << "Expecting a bias when sampling PDF in bin centre.";

   EXPECT_NEAR(getVal("a", targetValues), getVal("a", fit2->floatParsFinal()), 1. * getErr("a", fit2->floatParsFinal()))
      << "Expect reduced bias with high-resolution sampling.";

   // Note: We cannot compare with the unbinned dataset here, because when it's plotted, it's filled into a
   // histogram with uniform binning. It therefore creates a jumpy distribution. When comparing with the original
   // data hist, we don't get those jumps.
   EXPECT_GT(frame->chiSquare("standard", "dataHist", 1) * 0.9, frame->chiSquare("highRes", "dataHist", 1))
      << "Expect chi2/ndf at least 10% better.";
}

/// Test the same, but now with RooDataHist. Here, the feature should switch on automatically.
TEST_P(TestStatisticTest, IntegrateBins_RooDataHist)
{
   RooWorkspace ws;
   ws.factory("PowerSum::pow(x[0.1, 5.0], {1.0}, {a[-0.3, -5., 5.]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &a = *ws.var("a");
   RooAbsPdf &pdf = *ws.pdf("pow");

   x.setBins(10);

   RooArgSet targetValues;
   RooArgSet(a).snapshot(targetValues);

   using namespace RooFit;

   std::unique_ptr<RooDataHist> data(generateBinnedAsimov(pdf, x, 10000));

   std::unique_ptr<RooPlot> frame(x.frame());
   data->plotOn(frame.get(), Name("data"));

   a.setVal(3.);
   // Disable IntegrateBins forcefully
   std::unique_ptr<RooFitResult> fit1(
      pdf.fitTo(*data, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false), IntegrateBins(-1.)));
   pdf.plotOn(frame.get(), LineColor(kRed), Name("standard"));

   a.setVal(3.);
   // Auto-enable IntegrateBins for all RooDataHists.
   std::unique_ptr<RooFitResult> fit2(
      pdf.fitTo(*data, Save(), PrintLevel(-1), _evalBackend, SumW2Error(false), IntegrateBins(0.)));
   pdf.plotOn(frame.get(), LineColor(kBlue), Name("highRes"));

   EXPECT_GT(std::abs(getVal("a", targetValues) - getVal("a", fit1->floatParsFinal())),
             1. * getErr("a", fit1->floatParsFinal()))
      << "Expecting a bias when sampling PDF in bin centre.";

   EXPECT_NEAR(getVal("a", targetValues), getVal("a", fit2->floatParsFinal()), 1. * getErr("a", fit2->floatParsFinal()))
      << "Expect reduced bias with high-resolution sampling.";

   EXPECT_GT(frame->chiSquare("standard", "data", 1) * 0.9, frame->chiSquare("highRes", "data", 1))
      << "Expect chi2/ndf at least 10% better.";
}

// Verify that fitting an empty RooDataSet or a RooDataHist with only empty
// bins does not do anything to the parameters. The point of this test is to
// validate that the new CPU backend behaves the same as the legacy evaluation
// backend for empty data objects.
TEST_P(TestStatisticTest, EmptyData)
{
   RooWorkspace ws;
   ws.factory("Gaussian::model(x[0, 10], mean[6, 0, 10], sigma[2.0, 0.01, 10.0])");

   RooRealVar &x = *ws.var("x");
   RooRealVar &mean = *ws.var("mean");
   RooRealVar &sigma = *ws.var("sigma");
   RooAbsPdf &model = *ws.pdf("model");

   const double meanOrigVal = mean.getVal();
   const double sigmaOrigVal = sigma.getVal();

   std::unique_ptr<RooDataSet> data{model.generate(x, 0)};
   std::unique_ptr<RooDataHist> dataHist{data->binnedClone()};

   model.fitTo(*data, _evalBackend, RooFit::PrintLevel(-1));

   EXPECT_EQ(mean.getVal(), meanOrigVal) << "Fitting an empty RooDataSet changed \"mean\" value!";
   EXPECT_EQ(sigma.getVal(), sigmaOrigVal) << "Fitting an empty RooDataSet changed \"sigma\" value!";

   // Reset the parameters for the check with the RooDataHist
   mean.setVal(meanOrigVal);
   sigma.setVal(sigmaOrigVal);
   mean.setError(0.0);
   sigma.setError(0.0);

   model.fitTo(*dataHist, _evalBackend, RooFit::PrintLevel(-1));

   EXPECT_EQ(mean.getVal(), meanOrigVal) << "Fitting an empty RooDataSet changed \"mean\" value!";
   EXPECT_EQ(sigma.getVal(), sigmaOrigVal) << "Fitting an empty RooDataSet changed \"sigma\" value!";
}

TEST(RooChi2Var, IntegrateBins)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(1337ul);

   RooWorkspace ws;
   ws.factory("PowerSum::pow(x[0.1, 5.1], {1.0}, {a[-0.3, -5., 5.]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &a = *ws.var("a");
   RooAbsPdf &pdf = *ws.pdf("pow");

   x.setBins(10);

   RooArgSet targetValues;
   RooArgSet(a).snapshot(targetValues);

   using namespace RooFit;

   std::unique_ptr<RooDataHist> dataH(generateBinnedAsimov(pdf, x, 10000));

   std::unique_ptr<RooPlot> frame(x.frame());
   dataH->plotOn(frame.get(), MarkerColor(kRed));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit1(pdf.chi2FitTo(*dataH, Save(), PrintLevel(-1)));
   pdf.plotOn(frame.get(), LineColor(kRed), Name("standard"));

   a.setVal(3.);
   std::unique_ptr<RooFitResult> fit2(pdf.chi2FitTo(*dataH, Save(), PrintLevel(-1), IntegrateBins(1.E-3)));
   pdf.plotOn(frame.get(), LineColor(kBlue), Name("highRes"));

   EXPECT_GT(std::abs(getVal("a", targetValues) - getVal("a", fit1->floatParsFinal())),
             1. * getErr("a", fit1->floatParsFinal()))
      << "Expecting a bias when sampling PDF in bin centre.";

   EXPECT_NEAR(getVal("a", targetValues), getVal("a", fit2->floatParsFinal()), 1. * getErr("a", fit2->floatParsFinal()))
      << "Expect reduced bias with high-resolution sampling.";

   EXPECT_GT(frame->chiSquare("standard", nullptr, 1) * 0.9, frame->chiSquare("highRes", nullptr, 1))
      << "Expect chi2/ndf at least 10% better.";
}

#ifdef ROOFIT_LEGACY_EVAL_BACKEND
static std::vector<RooFit::EvalBackend> chi2CrossCheckBackends()
{
   std::vector<RooFit::EvalBackend> backends;
   backends.push_back(RooFit::EvalBackend::Cpu());
#ifdef ROOFIT_CUDA
   backends.push_back(RooFit::EvalBackend::Cuda());
#endif
   backends.push_back(RooFit::EvalBackend::CodegenNoGrad());
#ifdef ROOFIT_CLAD
   // TODO: This should also work with Clad
   // backends.push_back(RooFit::EvalBackend::Codegen());
#endif
   return backends;
}

/// Cross-check that every chi2 backend reproduces the legacy RooChi2Var for
/// every supported DataError mode.
TEST(RooChi2Var, ErrorTypesCrossCheck)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(1337ul);

   // Use a wide PDF over a narrow range so every bin has substantial data.
   // This keeps the SumW2 and Poisson error modes well-defined in every bin.
   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[-3, 3], mean[0, -2, 2], sigma[2.0, 0.1, 5.0])");

   RooRealVar &x = *ws.var("x");
   x.setBins(12);
   RooAbsPdf &gauss = *ws.pdf("gauss");

   std::unique_ptr<RooDataSet> data{gauss.generate(x, 5000)};
   std::unique_ptr<RooDataHist> hist{data->binnedClone()};

   auto resetPars = [&]() {
      ws.var("mean")->setVal(0.3);
      ws.var("mean")->setError(0.0);
      ws.var("sigma")->setVal(1.5);
      ws.var("sigma")->setError(0.0);
   };

   for (auto const &backend : chi2CrossCheckBackends()) {
      for (auto etype : {RooAbsData::Expected, RooAbsData::SumW2, RooAbsData::Poisson}) {
         SCOPED_TRACE(std::string("backend = ") + backend.name() +
                      ", DataError = " + std::to_string(static_cast<int>(etype)));

         // Chi2 value at a fixed parameter point should match to full precision.
         resetPars();
         std::unique_ptr<RooAbsReal> chi2New{gauss.createChi2(*hist, DataError(etype), backend)};
         std::unique_ptr<RooAbsReal> chi2Legacy{gauss.createChi2(*hist, DataError(etype), EvalBackend(EvalBackend::Value::Legacy))};
         EXPECT_FLOAT_EQ(chi2New->getVal(), chi2Legacy->getVal());

         // Minimisation should converge to the same minimum and parameter values.
         resetPars();
         std::unique_ptr<RooFitResult> fitLegacy{
            gauss.chi2FitTo(*hist, DataError(etype), EvalBackend(EvalBackend::Value::Legacy), Save(), PrintLevel(-1))};
         resetPars();
         std::unique_ptr<RooFitResult> fitNew{
            gauss.chi2FitTo(*hist, DataError(etype), backend, Save(), PrintLevel(-1))};
         ASSERT_NE(fitLegacy, nullptr);
         ASSERT_NE(fitNew, nullptr);
         EXPECT_NEAR(fitNew->minNll(), fitLegacy->minNll(), 1e-6 * std::abs(fitLegacy->minNll()) + 1e-6);
         for (const char *parName : {"mean", "sigma"}) {
            const double legacyVal = getVal(parName, fitLegacy->floatParsFinal());
            const double newVal = getVal(parName, fitNew->floatParsFinal());
            const double legacyErr = getErr(parName, fitLegacy->floatParsFinal());
            const double newErr = getErr(parName, fitNew->floatParsFinal());
            EXPECT_NEAR(newVal, legacyVal, 1e-5 * std::abs(legacyVal) + 1e-6) << "parameter " << parName;
            EXPECT_NEAR(newErr, legacyErr, 1e-4 * std::abs(legacyErr) + 1e-6) << "error of " << parName;
         }
      }
   }

   // DataError(None) means "no errors" - legacy returns 0 for any non-empty
   // bin. The other backends accept the mode and return 0 as well.
   for (auto const &backend : chi2CrossCheckBackends()) {
      SCOPED_TRACE(std::string("None check, backend = ") + backend.name());
      std::unique_ptr<RooAbsReal> chi2{gauss.createChi2(*hist, DataError(RooAbsData::None), backend)};
      EXPECT_DOUBLE_EQ(chi2->getVal(), 0.0);
   }

   // Function mode: createChi2 on a RooAbsReal that is NOT a pdf. Here the
   // normalisation factor is unity: the function's value is the predicted
   // per-unit-observable yield. We use a trivial uniform constant function.
   {
      RooRealVar nbkg("nbkg_func", "", 200., 0., 10000.);
      RooFormulaVar flat("flat", "flat", "nbkg_func + 0*x", {nbkg, x});
      std::unique_ptr<RooAbsReal> chi2Legacy{
         flat.createChi2(*hist, DataError(RooAbsData::Expected), EvalBackend(EvalBackend::Value::Legacy))};
      for (auto const &backend : chi2CrossCheckBackends()) {
         SCOPED_TRACE(std::string("Function mode, backend = ") + backend.name());
         std::unique_ptr<RooAbsReal> chi2New{flat.createChi2(*hist, DataError(RooAbsData::Expected), backend)};
         EXPECT_FLOAT_EQ(chi2New->getVal(), chi2Legacy->getVal());
      }
   }
}

/// Cross-check that every backend reproduces the legacy RooChi2Var for
/// named-range fits (including the multi-range "low,high" case) of a plain
/// Gaussian model.
TEST(RooChi2Var, RangedCrossCheck)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(1337ul);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[-5, 5], mean[0, -3, 3], sigma[1.5, 0.1, 3.0])");

   RooRealVar &x = *ws.var("x");
   x.setBins(40);
   x.setRange("low", -5, -1);
   x.setRange("high", 1, 5);
   x.setRange("sig", -2, 2);

   RooAbsPdf &gauss = *ws.pdf("gauss");

   std::unique_ptr<RooDataSet> data{gauss.generate(x, 20000)};
   std::unique_ptr<RooDataHist> hist{data->binnedClone()};

   auto resetPars = [&]() {
      ws.var("mean")->setVal(0.2);
      ws.var("mean")->setError(0.0);
      ws.var("sigma")->setVal(1.3);
      ws.var("sigma")->setError(0.0);
   };

   for (auto const &backend : chi2CrossCheckBackends()) {
      for (const char *rangeName : {"sig", "low,high"}) {
         SCOPED_TRACE(std::string("backend = ") + backend.name() + ", rangeName = " + rangeName);

         // Chi2 value at a fixed parameter point.
         resetPars();
         std::unique_ptr<RooAbsReal> chi2New{gauss.createChi2(*hist, Range(rangeName), backend)};
         std::unique_ptr<RooAbsReal> chi2Legacy{gauss.createChi2(*hist, Range(rangeName), EvalBackend(EvalBackend::Value::Legacy))};
         EXPECT_FLOAT_EQ(chi2New->getVal(), chi2Legacy->getVal());

         // Fit comparison.
         resetPars();
         std::unique_ptr<RooFitResult> fitLegacy{
            gauss.chi2FitTo(*hist, Range(rangeName), EvalBackend(EvalBackend::Value::Legacy), Save(), PrintLevel(-1))};
         resetPars();
         std::unique_ptr<RooFitResult> fitNew{
            gauss.chi2FitTo(*hist, Range(rangeName), backend, Save(), PrintLevel(-1))};
         ASSERT_NE(fitLegacy, nullptr);
         ASSERT_NE(fitNew, nullptr);
         EXPECT_NEAR(fitNew->minNll(), fitLegacy->minNll(), 1e-5 * std::abs(fitLegacy->minNll()) + 1e-6);
         for (const char *parName : {"mean", "sigma"}) {
            const double legacyVal = getVal(parName, fitLegacy->floatParsFinal());
            const double newVal = getVal(parName, fitNew->floatParsFinal());
            const double legacyErr = getErr(parName, fitLegacy->floatParsFinal());
            const double newErr = getErr(parName, fitNew->floatParsFinal());
            EXPECT_NEAR(newVal, legacyVal, 1e-4 * std::abs(legacyVal) + 1e-5) << "parameter " << parName;
            EXPECT_NEAR(newErr, legacyErr, 1e-3 * std::abs(legacyErr) + 1e-5) << "error of " << parName;
         }
      }
   }
}

/// Cross-check that the evaluation backends for chi2 reproduce the legacy
/// RooChi2Var value, fit minimum and fitted errors for a simultaneous fit.
TEST(RooChi2Var, SimultaneousCrossCheck)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(1337ul);

   // Two-channel simultaneous model (Gaussian signal + linear background, with
   // shared mean). Each channel gets its own data.
   RooWorkspace ws;
   ws.factory("Gaussian::gaussA(x[-5, 5], mean[0, -3, 3], sigmaA[1.0, 0.1, 3.0])");
   ws.factory("Gaussian::gaussB(x, mean, sigmaB[1.5, 0.1, 3.0])");

   RooRealVar &x = *ws.var("x");
   x.setBins(20);
   auto &gaussA = *ws.pdf("gaussA");
   auto &gaussB = *ws.pdf("gaussB");

   RooCategory sample("sample", "sample");
   sample.defineType("A");
   sample.defineType("B");
   RooSimultaneous simPdf{"simPdf", "simPdf", {{"A", &gaussA}, {"B", &gaussB}}, sample};

   // Generate per-channel binned data at the "true" parameter values.
   std::unique_ptr<RooDataSet> dsA{gaussA.generate(x, 4000)};
   std::unique_ptr<RooDataSet> dsB{gaussB.generate(x, 6000)};
   std::unique_ptr<RooDataHist> histA{dsA->binnedClone("histA")};
   std::unique_ptr<RooDataHist> histB{dsB->binnedClone("histB")};
   RooDataHist combHist("combHist", "combHist", x, sample,
                        std::map<std::string, RooDataHist *>{{"A", histA.get()}, {"B", histB.get()}});

   // Helper that resets the parameters to a common starting point before each fit.
   auto resetPars = [&]() {
      ws.var("mean")->setVal(0.3);
      ws.var("mean")->setError(0.0);
      ws.var("sigmaA")->setVal(0.7);
      ws.var("sigmaA")->setError(0.0);
      ws.var("sigmaB")->setVal(2.0);
      ws.var("sigmaB")->setError(0.0);
   };

   // Legacy baseline, computed once.
   resetPars();
   std::unique_ptr<RooFitResult> fitLegacy{simPdf.chi2FitTo(combHist, EvalBackend(EvalBackend::Value::Legacy), Save(), PrintLevel(-1))};
   ASSERT_NE(fitLegacy, nullptr);

   for (auto const &backend : chi2CrossCheckBackends()) {
      SCOPED_TRACE(std::string("backend = ") + backend.name());

      // Chi2 value at a fixed parameter point.
      resetPars();
      std::unique_ptr<RooAbsReal> chi2New{simPdf.createChi2(combHist, backend)};
      std::unique_ptr<RooAbsReal> chi2Legacy{simPdf.createChi2(combHist, EvalBackend(EvalBackend::Value::Legacy))};
      EXPECT_FLOAT_EQ(chi2New->getVal(), chi2Legacy->getVal());

      // Fit with the current backend, compare to the legacy baseline.
      resetPars();
      std::unique_ptr<RooFitResult> fitNew{simPdf.chi2FitTo(combHist, backend, Save(), PrintLevel(-1))};
      ASSERT_NE(fitNew, nullptr);
      EXPECT_NEAR(fitNew->minNll(), fitLegacy->minNll(), 1e-6 * std::abs(fitLegacy->minNll()) + 1e-6);

      for (const char *parName : {"mean", "sigmaA", "sigmaB"}) {
         const double legacyVal = getVal(parName, fitLegacy->floatParsFinal());
         const double newVal = getVal(parName, fitNew->floatParsFinal());
         const double legacyErr = getErr(parName, fitLegacy->floatParsFinal());
         const double newErr = getErr(parName, fitNew->floatParsFinal());
         EXPECT_NEAR(newVal, legacyVal, 1e-5 * std::abs(legacyVal) + 1e-6) << "parameter " << parName;
         EXPECT_NEAR(newErr, legacyErr, 1e-4 * std::abs(legacyErr) + 1e-6) << "error of " << parName;
      }
   }
}

/// Verifies that a ranged RooNLLVar has still the correct value when copied,
/// as it happens when it is plotted Covers JIRA ticket ROOT-9752.
TEST(RooNLLVar, CopyRangedNLL)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::model(x[0, 10], mean[5, 0, 10], sigma[0.5, 0.01, 5.0])");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &model = *ws.pdf("model");

   x.setRange("fitrange", 0, 10);

   std::unique_ptr<RooDataSet> ds{model.generate(x, 20)};

   // This bug is related to the implementation details of the old test
   // statistics, so the EvalBackend is forced to be Legacy
   using namespace RooFit;
   std::unique_ptr<RooAbsReal> nll{model.createNLL(*ds, EvalBackend(EvalBackend::Value::Legacy))};
   std::unique_ptr<RooAbsReal> nllrange{model.createNLL(*ds, Range("fitrange"), EvalBackend(EvalBackend::Value::Legacy))};

   auto nllClone = std::make_unique<RooNLLVar>(static_cast<RooNLLVar &>(*nll));
   auto nllrangeClone = std::make_unique<RooNLLVar>(static_cast<RooNLLVar &>(*nllrange));

   EXPECT_FLOAT_EQ(nll->getVal(), nllClone->getVal());
   EXPECT_FLOAT_EQ(nll->getVal(), nllrange->getVal());
   EXPECT_FLOAT_EQ(nllrange->getVal(), nllrangeClone->getVal());
}
#endif

/// A deep clone of a likelihood, as made for plot projections, has to be
/// evaluated with its own parameters and with the offset of the original. It
/// used to keep the evaluator of the original, and with it the original
/// parameters.
TEST(CreateNLL, DeepCloneUsesOwnParameters)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   // Compare the values with the offsets subtracted
   const bool hideOffsetOrig = RooAbsReal::hideOffset();
   RooAbsReal::setHideOffset(false);

   for (std::string offsetMode : {"none", "initial", "bin"}) {
      SCOPED_TRACE("Offset(\"" + offsetMode + "\")");

      RooWorkspace ws;
      ws.factory("Gaussian::model(x[0, 10], mean[5, 0, 10], sigma[0.5, 0.01, 5.0])");
      RooRealVar &mean = *ws.var("mean");
      RooAbsPdf &model = *ws.pdf("model");

      std::unique_ptr<RooDataSet> data{model.generate(*ws.var("x"), 100)};
      std::unique_ptr<RooAbsReal> nll{model.createNLL(*data, RooFit::Offset(offsetMode))};

      // The first evaluation fixes the initial offset
      nll->getVal();
      mean.setVal(5.5);
      const double nllVal = nll->getVal();

      RooArgSet cloneSet;
      RooArgSet(*nll).snapshot(cloneSet, true);
      auto &nllClone = static_cast<RooAbsReal &>(*cloneSet.find(nll->GetName()));
      auto &meanClone = static_cast<RooRealVar &>(*cloneSet.find("mean"));

      EXPECT_DOUBLE_EQ(nllClone.getVal(), nllVal);

      // The clone follows its own parameter and leaves the original alone
      meanClone.setVal(6.0);
      const double nllCloneVal = nllClone.getVal();
      EXPECT_GT(std::abs(nllCloneVal - nllVal), 1.0);
      EXPECT_DOUBLE_EQ(nll->getVal(), nllVal);

      // The original gets the same value at the same parameter point, and the
      // clone doesn't follow the original parameter
      mean.setVal(6.0);
      EXPECT_DOUBLE_EQ(nll->getVal(), nllCloneVal);
      mean.setVal(4.0);
      EXPECT_DOUBLE_EQ(nllClone.getVal(), nllCloneVal);

      RooArgSet params;
      nllClone.getParameters(nullptr, params);
      EXPECT_TRUE(params.containsInstance(meanClone));
      EXPECT_FALSE(params.containsInstance(mean));

      // The clone can be evaluated without the original
      nll.reset();
      meanClone.setVal(5.5);
      EXPECT_DOUBLE_EQ(nllClone.getVal(), nllVal);
   }

   RooAbsReal::setHideOffset(hideOffsetOrig);
}

/// The deep clone of a likelihood with a RooAbsCachedPdf can be evaluated. The
/// cloned pdf used to lack the analytical integration code that its cloned
/// normalization integral refers to.
TEST(CreateNLL, DeepCloneWithCachedPdf)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[0, 10], mean[5, 0, 10], sigma[1.0, 0.1, 5.0])");
   RooRealVar &mean = *ws.var("mean");
   RooAbsPdf &gauss = *ws.pdf("gauss");
   RooCachedPdf model{"model", "model", gauss};

   std::unique_ptr<RooDataSet> data{gauss.generate(*ws.var("x"), 100)};
   std::unique_ptr<RooAbsReal> nll{model.createNLL(*data)};

   RooArgSet cloneSet;
   RooArgSet(*nll).snapshot(cloneSet, true);
   auto &nllClone = static_cast<RooAbsReal &>(*cloneSet.find(nll->GetName()));
   auto &meanClone = static_cast<RooRealVar &>(*cloneSet.find("mean"));

   mean.setVal(5.5);
   meanClone.setVal(5.5);
   const double nllVal = nll->getVal();
   EXPECT_TRUE(std::isfinite(nllVal));
   EXPECT_DOUBLE_EQ(nllClone.getVal(), nllVal);
}

class OffsetBinTest : public testing::TestWithParam<std::tuple<RooFit::EvalBackend, bool, bool, bool, bool, bool>> {
public:
   OffsetBinTest() : _evalBackend{RooFit::EvalBackend(RooFit::EvalBackend::Value::Legacy)} {}

private:
   void SetUp() override
   {
      _changeMsgLvl = std::make_unique<RooHelpers::LocalChangeMsgLevel>(RooFit::WARNING);
      _evalBackend = std::get<0>(GetParam());
      _binned = std::get<1>(GetParam());
      _ext = std::get<2>(GetParam());
      _sumw2 = std::get<3>(GetParam());
      _simPdf = std::get<4>(GetParam());
      _binnedL = std::get<5>(GetParam());
   }

   void TearDown() override { _changeMsgLvl.reset(); }

protected:
   RooFit::EvalBackend _evalBackend;
   bool _binned = false;
   bool _ext = false;
   bool _sumw2 = false;
   bool _simPdf = false;
   bool _binnedL = false;

private:
   std::unique_ptr<RooHelpers::LocalChangeMsgLevel> _changeMsgLvl;
};

// Test the `Offset("bin")` feature of RooAbsPdf::createNLL. Doing the
// bin-by-bin offset is equivalent to calculating the likelihood ratio with the
// NLL of a template histogram that is based of the dataset, so we use this
// relation to do a cross check: if we create a template pdf from the fit data
// and fit this template to the data with the `Offset("bin")` option, the
// resulting NLL should always be zero (within some numerical errors).
TEST_P(OffsetBinTest, CrossCheck)
{
   using namespace RooFit;
   using RealPtr = std::unique_ptr<RooAbsReal>;

   // Create extended PDF model
   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[-10, 10], mean[0, -10, 10], sigma[4, 0.1, 10])");
   ws.factory("AddPdf::extGauss({gauss}, {nEvents[10000, 100, 100000]})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &nEvents = *ws.var("nEvents");
   RooAbsPdf &extGauss = *ws.pdf("extGauss");

   // To make sure that the bin width is unity and we don't have to worry about
   // bin width corrections in the test model.
   x.setBins(20);

   // We have to generate double the number of events because in the next step
   // we will weight down each event by a factor of two.
   std::unique_ptr<RooDataSet> data{extGauss.generate(x, 2. * nEvents.getVal())};

   // Replace dataset with a clone where the weights are different from unity
   // such that the effect of the SumW2Error option is not trivial and we test
   // it correctly.
   {
      // Create weighted dataset and hist to test SumW2 feature
      auto dataW = std::make_unique<RooDataSet>("dataW", "dataW", x, RooFit::WeightVar());
      for (int i = 0; i < data->numEntries(); ++i) {
         dataW->add(*data->get(i), 0.5);
      }
      std::swap(dataW, data);
   }

   std::unique_ptr<RooDataHist> hist{data->binnedClone()};

   // Create template PDF based on data.
   // For the extended case, we use a RooExtendPdf, and for the non-extended
   // case a RooRealSumPdf so we can also test the binned likelihood code path.
   RooHistPdf histPdf{"histPdf", "histPdf", x, *hist};
   RooHistFunc histFunc{"histFunc", "histFunc", x, *hist};
   RooExtendPdf extHistPdf("extHistPdf", "extHistPdf", histPdf, nEvents);
   RooArgList coefs{RooFit::RooConst(1.0)};
   RooRealSumPdf realSumPdf("realSumPdf", "realSumPdf", {histFunc}, coefs);
   RooAbsPdf &channelPdf = _ext ? static_cast<RooAbsPdf &>(extHistPdf) : static_cast<RooAbsPdf &>(realSumPdf);

   if (_binnedL)
      channelPdf.setAttribute("BinnedLikelihood");

   // Create a RooSimultaneous that wraps this pdf
   RooCategory sample("sample", "sample");
   sample.defineType("physics");
   RooSimultaneous simPdf{"simPdf", "simPdf", {{"physics", &channelPdf}}, sample};

   RooAbsData *absData = _binned ? static_cast<RooAbsData *>(hist.get()) : static_cast<RooAbsData *>(data.get());

   // The dataset used for simultaneous fits
   RooDataSet combData("combData", "combined data", *absData->get(), Index(sample), Import("physics", *absData));

   RooAbsData *fitData = _simPdf ? &combData : absData;
   RooAbsPdf *fitPdf = _simPdf ? static_cast<RooAbsPdf *>(&simPdf) : static_cast<RooAbsPdf *>(&channelPdf);

   RealPtr nll0{fitPdf->createNLL(*fitData, _evalBackend, Extended(_ext))};
   RealPtr nll1{fitPdf->createNLL(*fitData, Offset("bin"), _evalBackend, Extended(_ext))};

   if (_sumw2) {
      nll0->applyWeightSquared(true);
      nll1->applyWeightSquared(true);
   }

   double nllVal0 = nll0->getVal();
   double nllVal1 = nll1->getVal();

   // For all configurations, the bin offset should have the effect of bringing
   // the NLL to zero, modulo some numerical imprecisions:
   EXPECT_NEAR(nllVal1, 0.0, 1e-8) << "NLL with bin offsetting is " << nllVal1 << ", and " << nllVal0 << " without it.";
}

// Verify that the binned likelihood optimization works also when fitting a
// single-channel RooRealSumPdf or RooProdPdf.
TEST_P(TestStatisticTest, BinnedLikelihood)
{
   using namespace RooFit;

   int nEvents = 1000;
   int numBins = 5;

   RooWorkspace ws;

   ws.factory("x[0, 0, " + std::to_string(numBins) + "]");

   auto &x = *ws.var("x");
   x.setBins(numBins);

   {
      // Uniform RooDataHist, but with some empty bins to validate that empty
      // bins are treated correctly.
      RooDataHist dataHist{"data_hist", "data_hist", x};
      for (int iBin = 2; iBin < numBins; ++iBin) {
         dataHist.set(iBin, nEvents / numBins, -1);
      }

      RooHistFunc histFunc{"hist_func", "hist_func", x, dataHist};
      RooRealSumPdf pdf{"pdf", "pdf", histFunc, RooArgList{1.0}};

      // Enable the binned likelihood optimization to avoid integrals
      // (like in HistFactory).
      pdf.setAttribute("BinnedLikelihood");

      // Wrap the channel pdf in a RooProdPdf to mimic HistFactory
      RooProdPdf prodPdf{"prod_pdf", "prod_pdf", pdf};

      ws.import(prodPdf);
   }

   ws.factory("SIMUL::simPdf( cat[A=0], A=pdf)");
   auto &realSumPdf = *ws.pdf("pdf");
   auto &prodPdf = *ws.pdf("prod_pdf");
   auto &simPdf = *ws.pdf("simPdf");
   auto &cat = *ws.cat("cat");

   std::unique_ptr<RooDataHist> data{simPdf.generateBinned({x, cat}, nEvents)};

   std::unique_ptr<RooAbsReal> realSumNll{realSumPdf.createNLL(*data, _evalBackend)};
   std::unique_ptr<RooAbsReal> prodNll{prodPdf.createNLL(*data, _evalBackend)};
   std::unique_ptr<RooAbsReal> simNll{simPdf.createNLL(*data, _evalBackend)};

   double realSumNllVal = realSumNll->getVal();
   double prodNllVal = prodNll->getVal();
   double simNllVal = simNll->getVal();

   // If using the RooRealSumPdf or RooProdPdf directly is successfully hitting
   // the binned likelihood code path, the likelihood values will be identical
   // with the one of the RooSimultaneous.
   EXPECT_DOUBLE_EQ(realSumNllVal, simNllVal);
   EXPECT_DOUBLE_EQ(prodNllVal, simNllVal);
}

// The binned likelihood optimization takes each data entry as a bin, so the
// likelihood creation must fail for data that is not binned like the pdf.
// Covers GitHub issue #24106.
TEST(CreateNLL, BinnedLikelihoodWithUnbinnedData)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::FATAL);

   RooRealVar x{"x", "x", 0.0, 2.0};
   x.setBins(2);

   // Binned template with 10 and 20 expected events, scaled by mu
   RooDataHist hist{"hist", "hist", x};
   hist.set(0, 10.0, -1);
   hist.set(1, 20.0, -1);
   RooHistFunc shape{"shape", "shape", x, hist};
   RooBinWidthFunction width{"width", "width", shape, true};
   RooProduct sample{"sample", "sample", {shape, width}};
   RooRealVar mu{"mu", "mu", 1.0, 0.1, 3.0};
   RooRealSumPdf model{"model", "model", RooArgList{sample}, RooArgList{mu}, true};

   // Unbinned data: three events, two of them in the second bin
   RooDataSet data{"data", "data", x};
   for (double value : {0.5, 1.5, 1.7}) {
      x.setVal(value);
      data.add(x);
   }

   model.setAttribute("BinnedLikelihood");
   try {
      std::unique_ptr<RooAbsReal> nll{model.createNLL(data)};
      FAIL() << "createNLL() should have thrown";
   } catch (std::invalid_argument const &e) {
      // The error tells how to disable the optimization
      EXPECT_NE(std::string(e.what()).find("setAttribute(\"BinnedLikelihood\", false)"), std::string::npos);
   }

   model.setAttribute("BinnedLikelihood", false);
   EXPECT_NO_THROW(std::unique_ptr<RooAbsReal>{model.createNLL(data)});
}

// Make sure that the offset is correctly hidden for the likelihoods, even if
// we evaluated the same likelihood without hiding before. This is tested
// because it was fragile before: a change in offset hiding was not considered
// in the dirty state propagation in the new CPU backend.
TEST_P(TestStatisticTest, HideOffset)
{
   RooWorkspace ws;
   ws.factory("Gaussian::model(x[0, 10], mean[6, 0, 10], sigma[2.0, 0.01, 10.0])");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &model = *ws.pdf("model");

   std::unique_ptr<RooDataSet> data{model.generate(x, 1000)};
   std::unique_ptr<RooAbsReal> nllNoOffset{model.createNLL(*data, _evalBackend)};
   std::unique_ptr<RooAbsReal> nll{model.createNLL(*data, RooFit::Offset("initial"), _evalBackend)};

   bool hideOffsetOrig = RooAbsReal::hideOffset();
   RooAbsReal::setHideOffset(false);
   EXPECT_FLOAT_EQ(nll->getVal(), 0.);
   RooAbsReal::setHideOffset(true);
   EXPECT_FLOAT_EQ(nll->getVal(), nllNoOffset->getVal());

   RooAbsReal::setHideOffset(hideOffsetOrig);
}

// Test case where we have a constant pdf object that doesn't depend on any
// observables or parameters.
TEST_P(TestStatisticTest, ConstantPdf)
{
   std::vector<int> obsCounts{2, 3};
   std::vector<double> predProbas{0.5, 0.5};
   std::vector<double> binWidths{1., 1.};
   double nPred = 2;
   int obsCountTotal = std::accumulate(obsCounts.begin(), obsCounts.end(), 0);
   double normInteg = std::accumulate(predProbas.begin(), predProbas.end(), 0.);

   // calculate reference value
   auto calcExtTerm = [](double n, double pred) { return n * std::log(pred) - pred; };
   double nllRef = 0.;
   for (std::size_t i = 0; i < obsCounts.size(); ++i) {
      nllRef -= obsCounts[i] * std::log(predProbas[i] / normInteg / binWidths[i]);
   }
   nllRef -= calcExtTerm(obsCountTotal, nPred);

   RooWorkspace ws{"w"};
   ws.factory("x[1,3]");

   ws.factory("p0[2.0, 0.0, 10.0]");
   // Flat PDF: value is 0.5 so it integrates to 1 over [1, 3]
   ws.factory("GenericPdf::bkg(0.5, {})");

   // Extended model
   ws.factory("ExtendPdf::bkg_ext(bkg, p0)");
   RooRealVar &x = *ws.var("x");
   RooAbsPdf &model = *ws.pdf("bkg_ext");

   // RooDataHist case
   TH1D histMin("hist_min", "hist_min", 2, 1, 3);
   for (std::size_t i = 0; i < obsCounts.size(); ++i) {
      histMin.SetBinContent(i + 1, obsCounts[i]);
   }
   RooDataHist dh{"dh", "dh", {x}, &histMin};
   std::unique_ptr<RooAbsReal> nllDh{model.createNLL(dh, _evalBackend)};
   EXPECT_FLOAT_EQ(nllDh->getVal(), nllRef);

   // RooDataSet case
   RooArgSet dataVars{x};
   RooDataSet ds{"ds", "ds", dataVars};
   for (std::size_t i = 0; i < obsCounts.size(); ++i) {
      x.setBin(i);
      // We have to fill the dataset explicitly in a loop, so we avoid having a
      // weighted dataset, which would go through the same code path as the
      // RooDataHist.
      for (int j = 0; j < obsCounts[i]; ++j) {
         ds.add(dataVars);
      }
   }
   std::unique_ptr<RooAbsReal> nllDs{model.createNLL(dh, _evalBackend)};
   EXPECT_FLOAT_EQ(nllDs->getVal(), nllRef);
}

INSTANTIATE_TEST_SUITE_P(RooNLLVar, TestStatisticTest, testing::Values(ROOFIT_EVAL_BACKENDS), EvalBackendParamName{});

std::string offsetBinTestName(testing::TestParamInfo<OffsetBinTest::ParamType> const &paramInfo)
{
   std::stringstream ss;
   ss << EvalBackendParamName{}(paramInfo);
   ss << (std::get<1>(paramInfo.param) ? "Binned" : "Unbinned");
   ss << (std::get<2>(paramInfo.param) ? "Extended" : "");
   ss << (std::get<3>(paramInfo.param) ? "SumW2" : "");
   ss << (std::get<4>(paramInfo.param) ? "SimPdf" : "");
   ss << (std::get<5>(paramInfo.param) ? "BinnedL" : "");
   return ss.str();
}

INSTANTIATE_TEST_SUITE_P(RooNLLVar, OffsetBinTest,
                         testing::Combine(testing::Values(ROOFIT_EVAL_BACKENDS), // EvalBackend
                                          testing::Values(false, true),          // unbinned or binned
                                          testing::Values(false, true),          // extended fit
                                          testing::Values(false, true),          // use sumW2
                                          testing::Values(false, true),          // wrap in a RooSimultaneous
                                          testing::Values(false)                 // binned likelihood code path
                                          ),
                         offsetBinTestName);

INSTANTIATE_TEST_SUITE_P(RooNLLVarBinnedL, OffsetBinTest,
                         testing::Combine(testing::Values(ROOFIT_EVAL_BACKENDS), // EvalBackend
                                          testing::Values(true),                 // unbinned or binned
                                          testing::Values(false),                // extended fit
                                          testing::Values(false),                // use sumW2
                                          testing::Values(false, true),          // wrap in a RooSimultaneous
                                          testing::Values(true)                  // binned likelihood code path
                                          ),
                         offsetBinTestName);

// Test if the data can be correctly reset for both individual and simultaneous
// pdfs.
TEST(NLL, SetData)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace workspace;
   workspace.factory("Gaussian::pdf_1(x[-10, 10], mu[0, -10, 10], sigma[1, 0.1, 10])");
   workspace.factory("SIMUL::pdf(index_cat[A=0], A=pdf_1)");

   RooAbsPdf &pdf1 = *workspace.pdf("pdf_1");
   RooAbsPdf &pdf = *workspace.pdf("pdf");
   RooRealVar &x = *workspace.var("x");
   RooAbsCategory &cat = *workspace.cat("index_cat");

   {
      // Build simple single-entry datasets so that it's easy to know the
      // reference result.
      const double xa = 0.0;
      const double xb = 1.0;

      RooDataSet data1a{"data_1_a", "data_1_a", {x, cat}};
      x.setVal(xa);
      data1a.add({x, cat});
      workspace.import(data1a);

      RooDataSet data1b{"data_1_b", "data_1_b", {x, cat}};
      x.setVal(xb);
      data1b.add({x, cat});
      workspace.import(data1b);
   }
   RooAbsData &data1a = *workspace.data("data_1_a");
   RooAbsData &data1b = *workspace.data("data_1_b");

   std::unique_ptr<RooAbsReal> nll1{pdf1.createNLL(data1a)};
   std::unique_ptr<RooAbsReal> nllSim{pdf.createNLL(data1a)};

   double val1A = nll1->getVal();
   double valSimA = nllSim->getVal();

   nll1->setData(data1b);
   nllSim->setData(data1b);

   double val1B = nll1->getVal();
   double valSimB = nllSim->getVal();

   // Make sure the combined and single channel pdfs give consistent results.
   EXPECT_DOUBLE_EQ(val1A, valSimA);
   EXPECT_DOUBLE_EQ(val1B, valSimB);

   // The dataset was built in such a way that the updated NLL is shifted by
   // 0.5, so this is what we analytically expect.
   EXPECT_DOUBLE_EQ(valSimB, valSimA + 0.5);
}

// In some frameworks like CMS combine, all constraints are contained in a
// single RooProdPdf, even if the constrained parameters are not used in this
// pdf. The RooFit logic to figure out constrained parameters should however
// now be confused by this, and not strip away these parameters from the list
// of constrained parameters.
#ifdef ROOFIT_LEGACY_EVAL_BACKEND
/// Check that selecting the deprecated legacy evaluation backend emits a
/// deprecation warning when the test statistic object is created.
TEST(CreateNLL, LegacyBackendDeprecationWarning)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[-10, 10], mean[0, -10, 10], sigma[2, 0.1, 10])");
   RooAbsPdf &gauss = *ws.pdf("gauss");
   std::unique_ptr<RooDataSet> data{gauss.generate(*ws.var("x"), 100)};
   std::unique_ptr<RooDataHist> hist{data->binnedClone()};

   const std::string expectedSubstr = "deprecated and will be removed in ROOT 6.44";

   {
      RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::InputArguments);
      std::unique_ptr<RooAbsReal> nll{
         gauss.createNLL(*data, RooFit::EvalBackend(RooFit::EvalBackend::Value::Legacy))};
      EXPECT_NE(hijack.str().find(expectedSubstr), std::string::npos) << hijack.str();
   }

   {
      RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::InputArguments);
      std::unique_ptr<RooAbsReal> chi2{
         gauss.createChi2(*hist, RooFit::EvalBackend(RooFit::EvalBackend::Value::Legacy))};
      EXPECT_NE(hijack.str().find(expectedSubstr), std::string::npos) << hijack.str();
   }

   // No warning must be emitted for the default backend.
   {
      RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::InputArguments);
      std::unique_ptr<RooAbsReal> nll{gauss.createNLL(*data)};
      EXPECT_EQ(hijack.str().find(expectedSubstr), std::string::npos) << hijack.str();
   }
}
#endif // ROOFIT_LEGACY_EVAL_BACKEND

/// The deprecated BatchMode() command argument must still map to the right
/// evaluation backends and emit a deprecation warning. This also guards
/// against the C++ declarations going missing again, like they accidentally
/// did between ROOT 6.30 and 6.40.
TEST(CreateNLL, BatchModeDeprecationWarning)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
   RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::InputArguments);
   EXPECT_EQ(RooFit::BatchMode("cpu").getInt(0), static_cast<int>(RooFit::EvalBackend::Value::Cpu));
   EXPECT_EQ(RooFit::BatchMode("off").getInt(0), static_cast<int>(RooFit::EvalBackend::Value::Legacy));
   EXPECT_EQ(RooFit::BatchMode(true).getInt(0), static_cast<int>(RooFit::EvalBackend::Value::Cpu));
   EXPECT_NE(hijack.str().find("deprecated and will be removed in ROOT 6.44"), std::string::npos) << hijack.str();
#pragma GCC diagnostic pop
}

TEST(CreateNLL, CombineStyleConstraints)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::g_main_1(x_1[0., -10, 10], mu_1[0., -10, 10], 1.0)");
   ws.factory("Gaussian::g_main_2(x_2[0., -10, 10], mu_2[0., -10, 10], 1.0)");
   ws.factory("Gaussian::g_constr_1(mu_1, 0.0, 1.0)");
   ws.factory("Gaussian::g_constr_2(mu_2, 0.0, 1.0)");

   // The RooProdPdf model_1 will contain all the constraints, also the one
   // that applies to g_main_1. This is the corner case that this test is
   // covering.
   ws.factory("PROD::model_1(g_main_1, g_constr_1, g_constr_2)");
   ws.factory("PROD::model_2(g_main_2)");
   ws.factory("SIMUL::model(cat[A=0, B=1], A=model_1, B=model_2)");

   auto &x1 = *ws.var("x_1");
   auto &x2 = *ws.var("x_2");
   auto &cat = *ws.cat("cat");
   auto &model = static_cast<RooSimultaneous &>(*ws.pdf("model"));

   RooArgSet vars{x1, x2, cat};
   RooDataSet data{"data", "data", vars};
   cat.setIndex(0);
   data.add(vars);
   cat.setIndex(1);
   data.add(vars);

   RooArgSet parameters;
   model.getParameters(data.get(), parameters);

   model.getAllConstraints(*data.get(), parameters, true);

   EXPECT_EQ(parameters.size(), 2);
   EXPECT_EQ(parameters.find("mu_1"), ws.var("mu_1"));
   EXPECT_EQ(parameters.find("mu_2"), ws.var("mu_2"));

   // Now, try it out in the context of createNLL
   std::unique_ptr<RooAbsReal> nll{model.createNLL(data)};
   const double proba = TMath::Gaus(0, 0, 1, true);
   const double nChannels = model.indexCat().size();
   //                                     main Gaussians                one constraint per channel
   const double refNllVal = -nChannels * (std::log(proba / nChannels) + std::log(proba));
   EXPECT_FLOAT_EQ(nll->getVal(), refNllVal);
}

// Check that RooAbsArg::setData() works for codegen likelihoods.
TEST(CreateNLL, ResetDataCodegen)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[0., -10, 10], mean[1., -10, 10], sigma[3., 0.1, 10.])");

   auto &x = *ws.var("x");
   auto &gauss = *ws.pdf("gauss");

   int nEvents = 1000;

   RooArgSet obs{x};

   std::unique_ptr<RooDataSet> data{gauss.generate(obs, nEvents)};

   // Use the "codegen_no_grad" backend, so that the generated code is used
   // also for the nominal function.
   std::unique_ptr<RooAbsReal> nll{gauss.createNLL(*data, RooFit::EvalBackend("codegen_no_grad"))};

   double nll1Val = nll->getVal();

   // Duplicate all events, so we can make an easy check: the NLL value after
   // resetting the data should just be twice the original NLL value.
   for (int i = 0; i < nEvents; ++i) {
      obs.assign(*data->get(i));
      data->add(obs);
   }

   nll->setData(*data);

   double nll2Val = nll->getVal();

   EXPECT_FLOAT_EQ(nll2Val, 2 * nll1Val);
}

TEST(RooChi2Var, BinnedRangeAdditivityAndNormalization)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   RooRealVar x("x", "x", 0., 1.);
   x.setRange("lo", 0., 0.5);
   x.setRange("hi", 0.5, 1.);
   x.setRange("full", 0., 1.);

   RooRealVar nbkg("nbkg", "", 11.);

   // Flat function that evaluates to the expected number of events per unit x.
   RooFormulaVar flat("flat", "nbkg + x - x", {nbkg, x});

   RooGenericPdf uniform("uniform", "1 + x - x", x);
   RooExtendPdf pdf("pdf", "", uniform, nbkg);

   constexpr int nBins = 10;
   TH1D h("h", "h", nBins, 0., 1.);

   for (int i = 1; i <= nBins; ++i) {
      h.SetBinContent(i, 1.);
   }

   // Histogram integral is 10, while nbkg = 11, so extended/function chi2 should be > 0.
   RooDataHist dh("dh", "dh", x, &h);

   auto makeChi2 = [&](RooAbsReal &func, const char *rangeName = nullptr, bool extended = false) {
      std::unique_ptr<RooAbsReal> chi2{
         rangeName ? func.createChi2(dh, DataError(RooAbsData::Poisson), Extended(extended), Range(rangeName))
                   : func.createChi2(dh, DataError(RooAbsData::Poisson), Extended(extended))};
      return chi2->getVal();
   };

   // Extended PDF
   const double chi2ExtDefault = makeChi2(pdf, nullptr, true);
   const double chi2ExtFull = makeChi2(pdf, "full", true);
   const double chi2ExtLo = makeChi2(pdf, "lo", true);
   const double chi2ExtHi = makeChi2(pdf, "hi", true);
   const double chi2ExtLoHi = makeChi2(pdf, "lo,hi", true);

   // Non-extended PDF
   const double chi2NonExtDefault = makeChi2(uniform);
   const double chi2NonExtFull = makeChi2(uniform, "full");
   const double chi2NonExtLo = makeChi2(uniform, "lo");
   const double chi2NonExtHi = makeChi2(uniform, "hi");
   const double chi2NonExtLoHi = makeChi2(uniform, "lo,hi");

   // Function
   const double chi2FuncDefault = makeChi2(flat);
   const double chi2FuncFull = makeChi2(flat, "full");
   const double chi2FuncLo = makeChi2(flat, "lo");
   const double chi2FuncHi = makeChi2(flat, "hi");
   const double chi2FuncLoHi = makeChi2(flat, "lo,hi");

   constexpr double tol = 1e-10;

   // Extended PDF: range decomposition should be additive and positive.
   EXPECT_GT(chi2ExtDefault, 0.);
   EXPECT_NEAR(chi2ExtDefault, chi2ExtFull, tol);
   EXPECT_NEAR(chi2ExtDefault, chi2ExtLoHi, tol);
   EXPECT_NEAR(chi2ExtFull, chi2ExtLo + chi2ExtHi, tol);

   // Non-extended uniform PDF against uniform data should be exactly compatible.
   EXPECT_NEAR(chi2NonExtDefault, 0., tol);
   EXPECT_NEAR(chi2NonExtFull, 0., tol);
   EXPECT_NEAR(chi2NonExtLo, 0., tol);
   EXPECT_NEAR(chi2NonExtHi, 0., tol);
   EXPECT_NEAR(chi2NonExtLoHi, 0., tol);

   // Flat function normalized to 11 should behave like the extended PDF.
   EXPECT_GT(chi2FuncDefault, 0.);
   EXPECT_NEAR(chi2FuncDefault, chi2FuncFull, tol);
   EXPECT_NEAR(chi2FuncDefault, chi2FuncLoHi, tol);
   EXPECT_NEAR(chi2FuncFull, chi2FuncLo + chi2FuncHi, tol);

   // Function and extended PDF should give the same chi2 values.
   EXPECT_NEAR(chi2ExtDefault, chi2FuncDefault, tol);
   EXPECT_NEAR(chi2ExtFull, chi2FuncFull, tol);
   EXPECT_NEAR(chi2ExtLo, chi2FuncLo, tol);
   EXPECT_NEAR(chi2ExtHi, chi2FuncHi, tol);
   EXPECT_NEAR(chi2ExtLoHi, chi2FuncLoHi, tol);
}

// Extended likelihood fit of a RooExtendPdf in a sub-range. This is the
// scenario of the rf204b_extendedLikelihood_rangedFit tutorial. When the
// RooExtendPdf is constructed with a range name, the fitted yield must be
// reinterpreted to that range (here the full range) instead of collapsing to
// the number of events observed in the fit range, and the shape parameters must
// not be biased. Both must agree with the equivalent RooAddPdf model, whose
// coefficients are automatically reinterpreted to the full range. Regression
// test for GitHub issue #22959.
TEST(RooNLLVar, RooExtendPdfRangedFit)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(42);

   RooRealVar x("x", "x", 10, 100);
   x.setRange("LEFT", 10, 20);
   x.setRange("RIGHT", 60, 100);
   x.setRange("FULL", 10, 100);

   RooRealVar alphaGen("alpha", "alpha", -0.04, -0.1, -0.0);
   RooGenericPdf modelGen("model", "exp(alpha*x)", {x, alphaGen});
   std::unique_ptr<RooDataSet> data{modelGen.generate(x, 10000)};

   const double nFull = data->sumEntries();
   const double nFitRange = std::unique_ptr<RooAbsData>{data->reduce(CutRange("LEFT,RIGHT"))}->sumEntries();
   // The fit range only contains a fraction of the events, so this test is only
   // meaningful if the two counts are clearly different.
   ASSERT_LT(nFitRange, 0.8 * nFull);

   // Extended fit with RooExtendPdf, yield N interpreted over the FULL range.
   RooRealVar alpha1("alpha", "alpha", -0.04, -0.1, -0.0);
   RooGenericPdf model1("model", "exp(alpha*x)", {x, alpha1});
   RooRealVar nExpected("N", "Extended term", 5000, 0, 20000);
   RooExtendPdf extmodel("extmodel", "Extended model", model1, nExpected, "FULL");
   std::unique_ptr<RooFitResult> resExt{extmodel.fitTo(*data, Range("LEFT,RIGHT"), PrintLevel(-1), Save())};

   // Equivalent extended fit with a single-component RooAddPdf, whose
   // coefficient is automatically reinterpreted to the full range in a ranged
   // fit.
   RooRealVar alpha2("alpha", "alpha", -0.04, -0.1, -0.0);
   RooGenericPdf model2("model", "exp(alpha*x)", {x, alpha2});
   RooRealVar nBkg("Nbkg", "Number of background events", 5000, 0, 20000);
   RooAddPdf modelsum("modelsum", "", RooArgList{model2}, RooArgList{nBkg});
   std::unique_ptr<RooFitResult> resAdd{modelsum.fitTo(*data, Range("LEFT,RIGHT"), PrintLevel(-1), Save())};

   // The RooExtendPdf yield must match the RooAddPdf background yield...
   EXPECT_NEAR(nExpected.getVal(), nBkg.getVal(), 1e-3 * nBkg.getVal());
   // ...and both refer to the full range, not the (much smaller) fit-range count.
   EXPECT_NEAR(nExpected.getVal(), nFull, 0.05 * nFull);
   EXPECT_GT(nExpected.getVal(), 1.5 * nFitRange);

   // The shape parameter must be unbiased, i.e. agree with the RooAddPdf fit and
   // with the generated value.
   EXPECT_NEAR(alpha1.getVal(), alpha2.getVal(), 1e-4);
   EXPECT_NEAR(alpha1.getVal(), -0.04, 5. * alpha1.getError());
}
