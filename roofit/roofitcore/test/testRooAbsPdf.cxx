// Tests for RooAbsPdf
// Authors: Stephan Hageboeck, CERN 04/2020
//          Jonas Rembser, CERN 04/2021

#include <RooAddPdf.h>
#include <RooAddition.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooExponential.h>
#include <RooExtendPdf.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFitResult.h>
#include <RooFormulaVar.h>
#include <RooGaussian.h>
#include <RooGenericPdf.h>
#include <RooHelpers.h>
#include <RooLandau.h>
#include <RooNumIntConfig.h>
#include <RooParametricStepFunction.h>
#include <RooPoisson.h>
#include <RooProdPdf.h>
#include <RooProduct.h>
#include <RooRandom.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooUniform.h>
#include <RooWorkspace.h>

#include <TArrayD.h>
#include <TClass.h>
#include <TMath.h>
#include <TRandom.h>

#include "gtest_wrapper.h"

#include <cmath>
#include <memory>
#include <utility>
#include <vector>

using FitTest = RooFitEvalBackendTest;

// ROOT-10668: Asympt. correct errors don't work when title and name differ
TEST_P(FitTest, AsymptoticallyCorrectErrors)
{
   using namespace RooFit;

   RooRealVar x("x", "xxx", 0, 0, 10);
   RooRealVar a("a", "aaa", 2, 0, 10);
   // Cannot play with RooAbsPdf, since abstract.
   RooGenericPdf pdf("pdf", "std::pow(x,a)", RooArgSet(x, a));
   RooFormulaVar formula("w", "(x-5)*(x-5)*1.2", RooArgSet(x));

   std::unique_ptr<RooDataSet> data(pdf.generate(x, 5000));
   data->addColumn(formula);
   RooRealVar w("w", "weight", 1, 0, 20);
   RooDataSet weightedData("weightedData", "weightedData", {x, w}, Import(*data), WeightVar(w));

   ASSERT_TRUE(weightedData.isWeighted());
   weightedData.get(0);
   ASSERT_NE(weightedData.weight(), 1);

   a = 1.2;
   auto result = pdf.fitTo(weightedData, Save(), AsymptoticError(true), PrintLevel(-1), _evalBackend);
   a = 1.2;
   auto result2 = pdf.fitTo(weightedData, Save(), SumW2Error(false), PrintLevel(-1), _evalBackend);

   // Set relative tolerance for errors to large value to only check for values
   EXPECT_TRUE(result->isIdenticalNoCov(*result2, 1e-6, 10.0)) << "Fit results should be very similar.";
   // Set non-verbose because we expect the comparison to fail
   EXPECT_FALSE(result->isIdenticalNoCov(*result2, 1e-6, 1e-3, false))
      << "Asymptotically correct errors should be significantly larger.";
}

// The covariance correction must use the same events as the likelihood.
TEST_P(FitTest, AsymptoticErrorsRespectFitRange)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", -10., 10.};
   RooRealVar mean{"mean", "mean", 0., -1., 1.};
   RooGaussian pdf{"pdf", "pdf", x, mean, RooConst(1.)};
   x.setRange("central", -3., 3.);
   x.setRange("left", -3., -0.5);
   x.setRange("right", 0.5, 3.);

   // Use a separate observable so the named ranges exist only on the model.
   RooRealVar column{"x", "x", -10., 10.};
   RooRealVar w{"w", "w", 1., 0., 10.};
   RooDataSet data{"data", "data", {column, w}, WeightVar(w)};
   for (int i = 0; i < 50; ++i) {
      column.setVal(-1.);
      data.add(column, 2.);
      column.setVal(1.);
      data.add(column, 2.);
   }
   RooDataSet withOutlier{data, "withOutlier"};
   column.setVal(6.);
   withOutlier.add(column, 5.);

   auto fit = [&](RooAbsData &input, RooCmdArg const &range) {
      mean.setVal(0.);
      mean.setError(0.1);
      return std::unique_ptr<RooFitResult>{
         pdf.fitTo(input, range, AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   for (auto const &range : {Range("central"), Range(-3., 3.), Range("left,right")}) {
      std::unique_ptr<RooFitResult> reference = fit(data, range);
      std::unique_ptr<RooFitResult> result = fit(withOutlier, range);
      ASSERT_TRUE(reference);
      ASSERT_TRUE(result);
      ASSERT_EQ(reference->status(), 0);
      ASSERT_EQ(result->status(), 0);
      EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-10);
      EXPECT_NEAR(reference->covarianceMatrix()(0, 0), result->covarianceMatrix()(0, 0), 1e-10);
   }
}

// An asymmetric range makes the derivative of the normalization depend on the fit limits.
TEST_P(FitTest, AsymptoticErrorsUseFitNormalization)
{
   using namespace RooFit;

   auto fit = [&](bool useRange) {
      RooRealVar x{"x", "x", useRange ? -10. : 0., useRange ? 10. : 3.};
      RooRealVar mean{"mean", "mean", 0., -2., 2.};
      RooGaussian pdf{"pdf", "pdf", x, mean, RooConst(1.)};
      RooDataSet data{"data", "data", x, WeightVar()};
      for (int i = 0; i < 50; ++i) {
         for (double value : {0.3, 1.3}) {
            x.setVal(value);
            data.add(x, 2.);
         }
      }
      std::unique_ptr<RooFitResult> result{pdf.fitTo(data, useRange ? Range(0., 3.) : RooCmdArg::none(),
                                                     AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
      EXPECT_FALSE(pdf.normRange());
      return result;
   };

   auto reference = fit(false);
   auto ranged = fit(true);
   ASSERT_TRUE(reference);
   ASSERT_TRUE(ranged);
   ASSERT_EQ(reference->status(), 0);
   ASSERT_EQ(ranged->status(), 0);
   EXPECT_NEAR(reference->minNll(), ranged->minNll(), 1e-8);
   EXPECT_NEAR(reference->covarianceMatrix()(0, 0), ranged->covarianceMatrix()(0, 0), 1e-7);
}

// Products and extended PDFs delegate the shape normalization to their components.
TEST_P(FitTest, AsymptoticErrorsUseComponentFitRanges)
{
   using namespace RooFit;

   auto fit = [&](bool useRange, bool extended) {
      RooRealVar x{"x", "x", useRange ? -10. : 0., useRange ? 10. : 3.};
      RooRealVar y{"y", "y", -5., 5.};
      RooRealVar mean{"mean", "mean", 0., -2., 2.};
      RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
      RooGaussian other{"other", "other", y, RooConst(0.), RooConst(1.)};
      RooProdPdf product{"product", "product", RooArgSet{shape, other}};
      RooExtendPdf ext{"ext", "ext", shape, RooConst(200.)};
      RooAbsPdf &pdf = extended ? static_cast<RooAbsPdf &>(ext) : static_cast<RooAbsPdf &>(product);
      x.setRange("signal", 0., 3.);
      RooArgSet columns{x};
      if (!extended)
         columns.add(y);
      RooDataSet data{"data", "data", columns, WeightVar()};
      for (int i = 0; i < 50; ++i) {
         for (double value : {0.3, 1.3}) {
            x.setVal(value);
            data.add(columns, 2.);
         }
      }
      std::unique_ptr<RooFitResult> result{pdf.fitTo(data, useRange ? Range("signal") : RooCmdArg::none(),
                                                     AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
      EXPECT_FALSE(shape.normRange());
      EXPECT_FALSE(other.normRange());
      return result;
   };

   for (bool extended : {false, true}) {
      SCOPED_TRACE(extended);
      auto reference = fit(false, extended);
      auto ranged = fit(true, extended);
      ASSERT_TRUE(reference);
      ASSERT_TRUE(ranged);
      ASSERT_EQ(reference->status(), 0);
      ASSERT_EQ(ranged->status(), 0);
      EXPECT_NEAR(reference->minNll(), ranged->minNll(), 1e-8);
      EXPECT_NEAR(reference->covarianceMatrix()(0, 0), ranged->covarianceMatrix()(0, 0), 1e-7);
   }
}

// A parameter that occurs only in a constraint has no event derivative.
// Its covariance comes from the off-diagonal inverse Hessian elements.
TEST_P(FitTest, AsymptoticErrorsConstraintOnlyParameter)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -8., 8.};
   x.setRange("sel", -1., 2.);
   RooRealVar mean{"mean", "mean", 0., -3., 3.};
   RooRealVar nuisance{"nuisance", "nuisance", 0.5, -3., 3.};
   RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
   RooGaussian constraint{"constraint", "constraint", nuisance, mean, RooConst(0.7)};
   RooProdPdf product{"product", "product", RooArgSet{shape, constraint}};
   RooDataSet data{"data", "data", x, WeightVar()};
   for (int i = 0; i < 100; ++i) {
      x.setVal(i % 2 ? 0.3 : 1.3);
      data.add(x, 2.);
   }
   for (bool external : {false, true}) {
      RooAbsPdf &pdf = external ? static_cast<RooAbsPdf &>(shape) : product;
      auto option = external ? ExternalConstraints(constraint) : RooCmdArg::none();
      auto fit = [&](RooCmdArg const &errors) {
         mean.setVal(0.);
         nuisance.setVal(0.5);
         mean.setError(0.1);
         nuisance.setError(0.1);
         return std::unique_ptr<RooFitResult>{
            pdf.fitTo(data, Range("sel"), option, errors, _evalBackend, Save(), PrintLevel(-1))};
      };
      auto hesse = fit(SumW2Error(false));
      auto result = fit(AsymptoticError(true));
      ASSERT_TRUE(hesse);
      ASSERT_TRUE(result);
      ASSERT_EQ(hesse->status(), 0);
      ASSERT_EQ(result->status(), 0);
      ASSERT_EQ(result->floatParsFinal().size(), 2u);
      // For unit width, the score is x minus the truncated Gaussian mean.
      double mu = mean.getVal();
      double lo = -1. - mu, hi = 2. - mu;
      double avg =
         mu + (std::exp(-0.5 * lo * lo) - std::exp(-0.5 * hi * hi)) /
                 (std::sqrt(TMath::Pi() / 2.) * (std::erf(hi / std::sqrt(2.)) - std::erf(lo / std::sqrt(2.))));
      double scoreSum = 200. * (std::pow(0.3 - avg, 2) + std::pow(1.3 - avg, 2));
      const auto &v = hesse->covarianceMatrix();
      for (int i = 0; i < 2; ++i)
         for (int j = 0; j < 2; ++j)
            EXPECT_NEAR(result->covarianceMatrix()(i, j), v(i, 0) * scoreSum * v(0, j), 1e-6);
   }
}

// Each conditional mean gives a different signal acceptance in the fit range.
// Compare the batch likelihood with the normalized density for each row.
TEST_P(FitTest, ConditionalMixtureRangeProjection)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -8., 8.};
   RooRealVar y{"y", "y", -2., 2.};
   x.setRange("sel", -1., 2.);
   RooRealVar mean{"mean", "mean", 0.2};
   RooRealVar fraction{"fraction", "fraction", 0.7, 0., 1.};
   RooFormulaVar center{"center", "@0+@1", {mean, y}};
   RooGaussian signal{"signal", "signal", x, center, RooConst(0.65)};
   RooGaussian background{"background", "background", x, RooConst(1.55), RooConst(0.28)};
   RooAddPdf mixture{"mixture", "mixture", {signal, background}, fraction};
   RooArgSet obs{x, y}, norm{x};
   RooDataSet data{"data", "data", obs, WeightVar()};
   std::unique_ptr<RooAbsReal> sigIntegral{signal.createIntegral(norm, norm, "sel")};
   std::unique_ptr<RooAbsReal> bkgIntegral{background.createIntegral(norm, norm, "sel")};
   double fitRangeNll = 0., coefRangeNll = 0.;
   for (double value : {-0.6, 0.6}) {
      x.setVal(value < 0. ? -0.1 : 1.65);
      y.setVal(value);
      data.add(obs, 2.);
      double sig = signal.getVal(norm), bkg = background.getVal(norm);
      double a = sigIntegral->getVal(), b = bkgIntegral->getVal();
      fitRangeNll -= 2. * std::log((0.7 * sig + 0.3 * bkg) / (0.7 * a + 0.3 * b));
      coefRangeNll -= 2. * std::log((0.7 * sig / a + 0.3 * bkg / b) / (0.7 / a + 0.3 / b));
   }
   // For a floating fraction the score is the log derivative of the
   // mixture density minus that of its acceptance in the selected range.
   auto fit = [&](RooCmdArg const &errors) {
      fraction.setVal(0.7);
      fraction.setError(0.1);
      return std::unique_ptr<RooFitResult>{mixture.fitTo(data, Range("sel"), ConditionalObservables(y), errors,
                                                       _evalBackend, Save(), PrintLevel(-1))};
   };
   double firstVariance = 0.;
   for (double initial : {-0.6, 0.6}) {
      fraction.setVal(0.7);
      y.setVal(initial);
      auto check = [&](RooCmdArg const &option, double expected) {
         std::unique_ptr<RooAbsReal> nll{mixture.createNLL(data, option, ConditionalObservables(y), _evalBackend)};
         EXPECT_NEAR(nll->getVal(), expected, 1e-9);
      };
      check(Range("sel"), fitRangeNll);
      check(SumCoefRange("sel"), coefRangeNll);
      auto hesse = fit(SumW2Error(false));
      auto result = fit(AsymptoticError(true));
      ASSERT_TRUE(hesse);
      ASSERT_TRUE(result);
      ASSERT_EQ(hesse->status(), 0);
      ASSERT_EQ(result->status(), 0);
      double f = fraction.getVal();
      ASSERT_GT(f, 0.01);
      ASSERT_LT(f, 0.99);
      auto score = [f](double a, double b) { return (a - b) / (f * a + (1. - f) * b); };
      double sum = 0.;
      for (int i = 0; i < data.numEntries(); ++i) {
         obs.assign(*data.get(i));
         double diff = score(signal.getVal(norm), background.getVal(norm)) -
                       score(sigIntegral->getVal(), bkgIntegral->getVal());
         sum += data.weightSquared() * diff * diff;
      }
      double variance = result->covarianceMatrix()(0, 0);
      EXPECT_NEAR(variance, std::pow(hesse->covarianceMatrix()(0, 0), 2) * sum, 1e-6);
      if (initial < 0.)
         firstVariance = variance;
      else
         EXPECT_NEAR(variance, firstVariance, 1e-7);
   }
}

// Compare each likelihood option with an equivalent model that encodes it directly.
TEST_P(FitTest, AsymptoticErrorsRespectLikelihoodOptions)
{
   using namespace RooFit;

   enum Case {
      Conditional,
      Fractions,
      Yields,
      NonExtended
   };
   auto fit = [&](Case test, bool useOption) {
      RooRealVar x{"x", "x", -8., 8.};
      RooRealVar y{"y", "y", -2., 2.};
      RooRealVar mean{"mean", "mean", 0., -3., 3.};
      x.setRange("signal", 0., 3.);
      x.setRange("ref", -1., 2.);
      x.setRange("full", -8., 8.);
      RooArgSet columns{x};
      if (test == Conditional && useOption)
         columns.add(y);
      RooDataSet data{"data", "data", columns, WeightVar()};
      for (int i = 0; i < 50; ++i) {
         for (double value : {0.3, 1.3}) {
            x.setVal(value);
            y.setVal(0.);
            data.add(columns, 2.);
         }
      }

      auto run = [&](RooAbsPdf &pdf, RooCmdArg const &option = RooCmdArg::none()) {
         return std::unique_ptr<RooFitResult>{
            pdf.fitTo(data, Range("signal"), option, AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
      };
      RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
      if (test == Conditional) {
         RooFormulaVar center{"center", "@0+@1", {mean, y}};
         RooGaussian conditional{"conditional", "conditional", x, center, RooConst(1.)};
         return useOption ? run(conditional, ConditionalObservables(y)) : run(shape);
      }
      if (test == NonExtended) {
         RooExtendPdf extended{"extended", "extended", shape, RooConst(200.), "full"};
         return useOption ? run(extended, Extended(false)) : run(shape);
      }
      RooGaussian background{"background", "background", x, RooConst(1.9), RooConst(0.7)};
      RooArgList coeffs = test == Fractions ? RooArgList{RooConst(0.8)} : RooArgList{RooConst(160.), RooConst(40.)};
      RooAddPdf mixture{"mixture", "mixture", {shape, background}, coeffs};
      if (!useOption)
         mixture.fixCoefRange("ref");
      return run(mixture, useOption ? SumCoefRange("ref") : RooCmdArg::none());
   };

   for (auto test : {Conditional, Fractions, Yields, NonExtended}) {
      SCOPED_TRACE(test);
      auto reference = fit(test, false);
      auto result = fit(test, true);
      ASSERT_TRUE(reference);
      ASSERT_TRUE(result);
      ASSERT_EQ(reference->status(), 0);
      ASSERT_EQ(result->status(), 0);
      EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-7);
      EXPECT_NEAR(reference->covarianceMatrix()(0, 0), result->covarianceMatrix()(0, 0), 1e-7);
   }
}

// In p(y) * p(x|y), the background in the mixture depends only on x.
// Its value must not be divided by the width of y in scalar evaluation.
TEST(RooAbsPdf, CompiledConditionalMixture)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", 0.5, -5., 5.};
   RooRealVar y{"y", "y", 0.2, -2., 2.};
   RooGaussian marginal{"marginal", "marginal", y, RooConst(0.), RooConst(1.)};
   RooGaussian signal{"signal", "signal", x, y, RooConst(1.)};
   RooGaussian background{"background", "background", x, RooConst(1.), RooConst(1.)};
   RooAddPdf mixture{"mixture", "mixture", {signal, background}, RooConst(0.7)};
   RooProdPdf joint{"joint", "joint", RooArgSet{marginal}, Conditional(mixture, x)};
   RooArgSet obs{x, y};
   auto compiled = RooFit::Detail::compileForNormSet<RooAbsPdf>(joint, obs);
   compiled->fixAddCoefNormalization(obs, false);
   RooArgSet xSet{x}, ySet{y};
   double expected = marginal.getVal(ySet) * (0.7 * signal.getVal(xSet) + 0.3 * background.getVal(xSet));
   EXPECT_NEAR(compiled->getVal(obs), expected, 1e-10);
}

// Wrapping a mixture in a product, or setting its coefficient range directly,
// must preserve the complete covariance matrix, including the correlation.
TEST_P(FitTest, AsymptoticErrorsMixtureCovariance)
{
   using namespace RooFit;
   enum class Model {
      Direct,
      Product,
      FixedRange
   };
   auto fit = [&](bool extended, bool ranged, Model model) {
      RooRealVar x{"x", "x", -8., 8.};
      x.setRange("signal", -1., 2.);
      x.setRange("ref", -0.6, 1.6);
      RooRealVar mean{"mean", "mean", 0.4, -3., 3.};
      RooRealVar width{"width", "width", 1., 0.05, 4.};
      RooGaussian signal{"signal", "signal", x, mean, width};
      RooGaussian background{"background", "background", x, RooConst(1.6), RooConst(0.45)};
      RooArgList coeffs = extended ? RooArgList{RooConst(180.), RooConst(30.)} : RooArgList{RooConst(0.85)};
      RooAddPdf mixture{"mixture", "mixture", {signal, background}, coeffs};
      if (model == Model::FixedRange)
         mixture.fixCoefRange("ref");
      RooProdPdf product{"product", "product", RooArgSet{mixture}};
      RooAbsPdf &pdf = model == Model::Product ? static_cast<RooAbsPdf &>(product) : static_cast<RooAbsPdf &>(mixture);

      RooDataSet data{"data", "data", x, WeightVar()};
      int i = 0;
      for (double value : {-0.8, -0.35, 0.05, 0.45, 0.65, 0.85, 1.25, 1.65, 3.4, -3.6}) {
         x.setVal(value);
         double weight = i++ % 3 == 0 ? 1. : 2.;
         for (int j = 0; j < 12; ++j)
            data.add(x, weight);
      }
      return std::unique_ptr<RooFitResult>{
         pdf.fitTo(data, ranged ? Range("signal") : RooCmdArg::none(),
                   model == Model::FixedRange ? RooCmdArg::none() : SumCoefRange("ref"), AsymptoticError(true),
                   _evalBackend, Save(), PrintLevel(-1))};
   };

   for (bool extended : {false, true}) {
      for (bool ranged : {false, true}) {
         SCOPED_TRACE(extended);
         SCOPED_TRACE(ranged);
         auto reference = fit(extended, ranged, Model::Direct);
         auto result = fit(extended, ranged, ranged ? Model::Product : Model::FixedRange);
         ASSERT_TRUE(reference);
         ASSERT_TRUE(result);
         ASSERT_EQ(reference->status(), 0);
         ASSERT_EQ(result->status(), 0);
         EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-7);
         for (int i = 0; i < 2; ++i)
            for (int j = 0; j <= i; ++j)
               EXPECT_NEAR(reference->covarianceMatrix()(i, j), result->covarianceMatrix()(i, j), 1e-7);
      }
   }
}

// A coefficient range on the PDF must have the same effect as SumCoefRange,
// even when the fit itself covers the full domain of a conditional mixture.
TEST_P(FitTest, AsymptoticErrorsConditionalCoefRange)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -8., 8.};
   RooRealVar y{"y", "y", -2., 2.};
   x.setRange("ref", -0.6, 1.6);
   RooDataSet data{"data", "data", {x, y}, WeightVar()};
   int i = 0;
   for (double value : {-0.8, -0.35, 0.05, 0.45, 0.65, 0.85, 1.25, 1.65, 1.55, 1.45}) {
      x.setVal(value);
      y.setVal(i % 2 ? 0.6 : -0.6);
      double weight = i++ % 3 == 0 ? 1. : 2.;
      for (int j = 0; j < 12; ++j)
         data.add({x, y}, weight);
   }

   auto fit = [&](bool fixed) {
      RooRealVar mean{"mean", "mean", 0.2, -3., 3.};
      RooRealVar fraction{"fraction", "fraction", 0.7, 0., 1.};
      RooFormulaVar center{"center", "@0+@1", {mean, y}};
      RooGaussian signal{"signal", "signal", x, center, RooConst(0.65)};
      RooGaussian background{"background", "background", x, RooConst(1.55), RooConst(0.28)};
      RooAddPdf mixture{"mixture", "mixture", {signal, background}, fraction};
      if (fixed)
         mixture.fixCoefRange("ref");
      return std::unique_ptr<RooFitResult>{mixture.fitTo(data, ConditionalObservables(y),
                                                         fixed ? RooCmdArg::none() : SumCoefRange("ref"),
                                                         AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   auto reference = fit(false);
   auto result = fit(true);
   ASSERT_TRUE(reference);
   ASSERT_TRUE(result);
   ASSERT_EQ(reference->status(), 0);
   ASSERT_EQ(result->status(), 0);
   EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-7);
   for (int row = 0; row < 2; ++row)
      for (int col = 0; col <= row; ++col)
         EXPECT_NEAR(reference->covarianceMatrix()(row, col), result->covarianceMatrix()(row, col), 1e-7);
}

// Sharing a Gaussian between two equally populated channels must give the
// same uncertainty as pooling their events when both have the same limits.
TEST_P(FitTest, AsymptoticErrorsSharedObservable)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -10., 10.};
   RooRealVar mean{"mean", "mean", 0., -2., 2.};
   RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
   RooCategory channel{"channel", "channel", {{"A", 3}, {"B", 7}}};
   RooSimultaneous sim{"sim", "sim", {{"A", &shape}, {"B", &shape}}, channel};
   x.setRange("signal", 0., 3.);
   RooDataSet pooled{"pooled", "pooled", x, WeightVar()};
   RooDataSet split{"split", "split", {x, channel}, WeightVar()};
   for (int i = 0; i < 50; ++i) {
      channel.setLabel(i % 2 ? "A" : "B");
      for (double value : {0.3, 1.3}) {
         x.setVal(value);
         pooled.add(x, 2.);
         split.add({x, channel}, 2.);
      }
   }
   auto fit = [&](RooAbsPdf &pdf, RooDataSet &data) {
      mean.setVal(0.);
      mean.setError(0.1);
      return std::unique_ptr<RooFitResult>{
         pdf.fitTo(data, Range("signal"), AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   auto reference = fit(shape, pooled);
   auto result = fit(sim, split);
   ASSERT_TRUE(reference);
   ASSERT_TRUE(result);
   ASSERT_EQ(reference->status(), 0);
   ASSERT_EQ(result->status(), 0);
   EXPECT_NEAR(reference->covarianceMatrix()(0, 0), result->covarianceMatrix()(0, 0), 1e-6);
}

TEST_P(FitTest, AsymptoticErrorsRespectSimultaneousFitRange)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", -10., 10.};
   RooRealVar y{"y", "y", -10., 10.};
   RooRealVar mean{"mean", "mean", 0., -1., 1.};
   RooGaussian pdfA{"pdfA", "pdfA", x, mean, RooConst(1.)};
   RooGaussian pdfB{"pdfB", "pdfB", y, mean, RooConst(1.)};
   RooCategory channel{"channel", "channel", {{"A", 0}, {"B", 1}}};
   RooSimultaneous pdf{"pdf", "pdf", {{"A", &pdfA}, {"B", &pdfB}}, channel};

   x.setRange("central_A", -3., 3.);
   y.setRange("central_B", -2., 2.);
   x.setRange("onlyA", -3., 3.);
   channel.setRange("onlyA", "A");
   channel.setRange("central", "A,B");
   RooRealVar w{"w", "w", 1., 0., 10.};
   RooDataSet data{"data", "data", {x, y, channel, w}, WeightVar(w)};
   for (int i = 0; i < 50; ++i) {
      const double value = i % 2 ? 1. : -1.;
      channel.setLabel("A");
      x.setVal(value);
      y.setVal(6.);
      data.add({x, y, channel}, 2.);
      channel.setLabel("B");
      x.setVal(6.);
      y.setVal(value);
      data.add({x, y, channel}, 2.);
   }
   RooDataSet withOutlier{data, "withOutlier"};
   channel.setLabel("B");
   y.setVal(6.);
   withOutlier.add({x, y, channel}, 5.);

   auto fit = [&](RooAbsData &input, RooCmdArg const &range, bool splitRange) {
      mean.setVal(0.);
      mean.setError(0.1);
      return std::unique_ptr<RooFitResult>{
         pdf.fitTo(input, range, SplitRange(splitRange), AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   for (bool splitRange : {false, true}) {
      auto range = Range(splitRange ? "central" : "onlyA");
      std::unique_ptr<RooFitResult> reference = fit(data, range, splitRange);
      std::unique_ptr<RooFitResult> result = fit(withOutlier, range, splitRange);
      ASSERT_TRUE(reference);
      ASSERT_TRUE(result);
      ASSERT_EQ(reference->status(), 0);
      ASSERT_EQ(result->status(), 0);
      EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-10);
      EXPECT_NEAR(reference->covarianceMatrix()(0, 0), result->covarianceMatrix()(0, 0), 1e-10);
   }
}

// With extended fitting disabled, channel yields must not change the shape errors.
TEST_P(FitTest, AsymptoticErrorsIgnoreDisabledChannelYields)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -8., 8.};
   x.setRange("full", -8., 8.);
   x.setRange("signal_A", 0., 3.);
   x.setRange("signal_B", -3., 0.);
   RooRealVar mean{"mean", "mean", 0., -3., 3.};
   RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
   RooExtendPdf extended{"extended", "extended", shape, RooConst(200.), "full"};
   RooCategory channel{"channel", "channel", {{"A", 3}, {"B", 7}}};
   RooDataSet data{"data", "data", {x, channel}, WeightVar()};
   for (int i = 0; i < 50; ++i) {
      double value = i % 2 ? 0.3 : 1.3;
      channel.setLabel("A");
      x.setVal(value);
      data.add({x, channel}, 2.);
      channel.setLabel("B");
      x.setVal(-value);
      data.add({x, channel}, 1.);
   }
   auto fit = [&](RooAbsPdf &component) {
      mean.setVal(0.);
      mean.setError(0.1);
      RooSimultaneous sim{"sim", "sim", {{"A", &component}, {"B", &component}}, channel};
      return std::unique_ptr<RooFitResult>{sim.fitTo(data, Range("signal"), SplitRange(true), Extended(false),
                                                     AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   auto reference = fit(shape);
   auto result = fit(extended);
   ASSERT_TRUE(reference);
   ASSERT_TRUE(result);
   ASSERT_EQ(reference->status(), 0);
   ASSERT_EQ(result->status(), 0);
   EXPECT_NEAR(reference->minNll(), result->minNll(), 1e-7);
   EXPECT_NEAR(reference->covarianceMatrix()(0, 0), result->covarianceMatrix()(0, 0), 1e-7);
}

// Only events in the extended channel contribute to the variance of its yield.
TEST_P(FitTest, AsymptoticErrorsRespectMixedChannelYields)
{
   using namespace RooFit;
   RooRealVar x{"x", "x", -8., 8.};
   x.setRange("signal_A", 0., 3.);
   x.setRange("signal_B", -3., 0.);
   RooRealVar yield{"yield", "yield", 100., 1., 500.};
   RooRealVar mean{"mean", "mean", 0., -3., 3.};
   RooGaussian fixed{"fixed", "fixed", x, RooConst(0.), RooConst(1.)};
   RooExtendPdf extended{"extended", "extended", fixed, yield};
   RooGaussian shape{"shape", "shape", x, mean, RooConst(1.)};
   RooCategory channel{"channel", "channel", {{"A", 3}, {"B", 7}}};
   RooSimultaneous sim{"sim", "sim", {{"A", &extended}, {"B", &shape}}, channel};
   RooDataSet data{"data", "data", {x, channel}, WeightVar()};
   for (int i = 0; i < 50; ++i) {
      channel.setLabel("A");
      x.setVal(0.5);
      data.add({x, channel}, 2.);
      channel.setLabel("B");
      x.setVal(i % 2 ? -0.3 : -1.3);
      data.add({x, channel}, 1.);
   }
   x.setRange("full", x.getMin(), x.getMax());
   auto fit = [&](RooCmdArg const &range, bool split) {
      mean.setVal(0.);
      mean.setError(0.1);
      yield.setVal(100.);
      yield.setError(10.);
      return std::unique_ptr<RooFitResult>{
         sim.fitTo(data, range, SplitRange(split), AsymptoticError(true), _evalBackend, Save(), PrintLevel(-1))};
   };
   auto restricted = fit(Range("signal"), true);
   auto full = fit(Range("full"), false);
   auto unrestricted = fit(RooCmdArg::none(), false);
   for (auto *result : {restricted.get(), full.get(), unrestricted.get()}) {
      ASSERT_TRUE(result);
      ASSERT_EQ(result->status(), 0);
      auto *fittedYield = dynamic_cast<RooRealVar *>(result->floatParsFinal().find("yield"));
      ASSERT_TRUE(fittedYield);
      EXPECT_NEAR(fittedYield->getError(), std::sqrt(50. * 4.), 1e-2);
   }
   EXPECT_NEAR(full->minNll(), unrestricted->minNll(), 1e-7);
   for (int row = 0; row < 2; ++row)
      for (int col = 0; col <= row; ++col)
         EXPECT_NEAR(full->covarianceMatrix()(row, col), unrestricted->covarianceMatrix()(row, col), 1e-5);
}

// AsymptoticError() must not add the extended term for a non-extended
// RooAddPdf, even if its expectedEvents() returns the sum of the coefficients.
TEST_P(FitTest, AsymptoticErrorsNonExtendedAddPdf)
{
   using namespace RooFit;

   RooRealVar x("x", "x", 0, 10);
   RooRealVar f("f", "f", 0.5, 0, 1);
   RooGenericPdf lin("lin", "x", {x});
   RooGenericPdf flat("flat", "1.0", {x});
   RooAddPdf addPdf("addPdf", "addPdf", {lin, flat}, {f});
   // The same model as a single pdf, for which expectedEvents() is zero
   RooGenericPdf genPdf("genPdf", "f * x / 50. + (1. - f) / 10.", {x, f});

   std::unique_ptr<RooDataSet> data{addPdf.generate(x, 2000)};
   RooFormulaVar formula("w", "0.5 + 0.1 * x", {x});
   data->addColumn(formula);
   RooRealVar w("w", "weight", 1, 0, 20);
   RooDataSet weightedData("weightedData", "weightedData", {x, w}, Import(*data), WeightVar(w));

   auto asymptoticError = [&](RooAbsPdf &pdf) {
      f.setVal(0.5);
      pdf.fitTo(weightedData, AsymptoticError(true), PrintLevel(-1), _evalBackend);
      return f.getError();
   };
   const double errAddPdf = asymptoticError(addPdf);
   const double errGenPdf = asymptoticError(genPdf);
   EXPECT_NEAR(errAddPdf, errGenPdf, 1e-3 * errGenPdf);
}

TEST_P(FitTest, AsymptoticErrorsAtFitLimit)
{
   using namespace RooFit;

   RooRealVar x("x", "x", 0, 1);
   RooRealVar w("w", "w", 1, 0, 5);
   RooRealVar yield("yield", "yield", 20.01, 20, 25);
   RooUniform uniform("uniform", "uniform", {x});
   RooExtendPdf pdf("pdf", "pdf", uniform, yield);

   RooArgSet obs{x};
   RooDataSet data("data", "data", {x, w}, WeightVar(w));
   // The sum of weights is 12, so the yield is fitted at its lower limit.
   for (int i = 0; i < 4; ++i) {
      x.setVal(0.2 * (i + 1));
      data.add(obs, 2.0 + 2.0 * (i % 2));
   }

   auto result = pdf.fitTo(data, Save(), Extended(true), AsymptoticError(true), PrintLevel(-1), _evalBackend);
   ASSERT_TRUE(result);
   EXPECT_EQ(result->status(), 0);
   EXPECT_NEAR(yield.getVal(), yield.getMin(), 1e-5);
   EXPECT_TRUE(std::isfinite(yield.getError()));
   EXPECT_GT(yield.getError(), 0.0);
}

// Test a conditional fit with batch mode
//
// In a conditional fit, it happens that the value normalization integrals can
// be different for every event because a pdf is conditional on another
// observable. That's why the integral also has to be evaluated with the batch
// interface in general.
//
// This test checks if the results of a conditional fit are the same for batch
// and scalar mode.  It also verifies that for non-conditional fits, the batch
// mode recognizes that the integral only needs to be evaluated once.  This is
// checked by hijacking the FastEvaluations log. If a RooRealIntegral is
// evaluated in batch mode and data size is greater than one, the batch mode
// will inform that a batched evaluation function is missing.
//
TEST(RooAbsPdf, ConditionalFitBatchMode)
{
   using namespace RooFit;
   constexpr bool verbose = false;

   if (!verbose) {
      auto &msg = RooMsgService::instance();
      msg.getStream(1).removeTopic(RooFit::Minimization);
      msg.getStream(1).removeTopic(RooFit::Fitting);
   }

   auto makeFakeDataXY = []() {
      RooRealVar x("x", "x", 0, 10);
      RooRealVar y("y", "y", 1.0, 5);
      RooArgSet coord(x, y);

      auto d = std::make_unique<RooDataSet>("d", "d", RooArgSet(x, y));

      for (int i = 0; i < 10000; i++) {
         double tmpy = gRandom->Gaus(3, 2);
         double tmpx = gRandom->Poisson(tmpy);
         if (std::abs(tmpy) > 1 && std::abs(tmpy) < 5 && std::abs(tmpx) < 10) {
            x = tmpx;
            y = tmpy;
            d->add(coord);
         }
      }

      return d;
   };

   auto data = makeFakeDataXY();

   // The model x range is wider than the support of the data so that the
   // Poisson normalisation integral over x is unity to high precision for any
   // mean value encountered. With that simplification, the conditional MLE for
   // `factor` has a closed form (see below) and the legacy evaluation backend
   // is no longer needed as a reference.
   RooWorkspace ws;
   ws.factory("Product::mean1({factor[1.0, 0.0, 10.0], y[1.0, 5]})");
   ws.factory("Product::mean2({factor})");
   ws.factory("Poisson::model1(x[0, 30], mean1)");
   ws.factory("Poisson::model2(x, mean2)");

   RooRealVar &factor = *ws.var("factor");
   RooRealVar &y = *ws.var("y");

   double sumX = 0.0;
   double sumY = 0.0;
   for (int i = 0; i < data->numEntries(); ++i) {
      const RooArgSet *row = data->get(i);
      sumX += row->getRealValue("x");
      sumY += row->getRealValue("y");
   }
   const double nEntries = data->numEntries();

   // For each event, the conditional log-likelihood term is
   //    log Poisson(x_i; factor * y_i) = x_i log(factor*y_i) - factor*y_i + const
   // (the Poisson normalisation integral over x is unity by construction of
   // the wide x range). Setting d(NLL)/d(factor) = 0 gives:
   //    model1: factor_MLE = sum_i x_i / sum_i y_i           (mean depends on y)
   //    model2: factor_MLE = sum_i x_i / N                   (mean is just factor)
   // and the standard error from the inverse Hessian is in both cases
   //    sigma(factor) = sqrt(sum_i x_i) / (sum_i y_i  or  N).
   const std::vector<double> expectedFactor{sumX / sumY, sumX / nEntries};
   const std::vector<double> expectedFactorErr{std::sqrt(sumX) / sumY, std::sqrt(sumX) / nEntries};
   const std::vector<bool> expectFastEvaluationsWarnings{true, false};

   int iMean = 0;
   for (RooAbsPdf *model : {ws.pdf("model1"), ws.pdf("model2")}) {

      RooHelpers::HijackMessageStream hijack(RooFit::INFO, RooFit::FastEvaluations);

      factor.setVal(1.0);
      factor.setError(0.0);
      auto fitResult = std::unique_ptr<RooFitResult>{
         model->fitTo(*data, ConditionalObservables(y), Save(), PrintLevel(-1), EvalBackend::Cpu())};
      if (verbose) {
         fitResult->Print();
      }

      auto *factorFinal = static_cast<RooRealVar *>(fitResult->floatParsFinal().find("factor"));
      ASSERT_NE(factorFinal, nullptr);
      EXPECT_NEAR(factorFinal->getVal(), expectedFactor[iMean], 1e-4 * expectedFactor[iMean])
         << "value mismatch for " << model->GetName();
      EXPECT_NEAR(factorFinal->getError(), expectedFactorErr[iMean], 1e-3 * expectedFactorErr[iMean])
         << "error mismatch for " << model->GetName();

      EXPECT_EQ(hijack.str().find("does not implement the faster batch") != std::string::npos,
                expectFastEvaluationsWarnings[iMean])
         << "Stream contents: " << hijack.str();
      ++iMean;
   }
}

// GitHub issue #24610: a conditional observable kept the data token of a
// deleted likelihood. A second likelihood with the same conditional observable
// then threw, and one that used it as a parameter gave a wrong value.
TEST(RooAbsPdf, ConditionalObservableLaterUsedAsParameter)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(4321);

   RooRealVar x("x", "x", 0, 10);
   RooRealVar sx("sx", "sx", 0.8, 0.2, 2.0);
   RooRealVar m("m", "m", 5, 3, 7);
   RooRealVar c("c", "c", -0.2, -1, 0.5);
   RooRealVar f("f", "f", 0.5, 0, 1);
   RooGaussian sig("sig", "sig", x, m, sx);
   RooExponential bkg("bkg", "bkg", x, c);
   RooAddPdf model("model", "model", {bkg, sig}, {f});
   RooUniform psx("psx", "psx", sx);
   RooProdPdf joint("joint", "joint", psx, Conditional(model, x));

   std::unique_ptr<RooDataSet> data{joint.generate({x, sx}, 200)};
   std::unique_ptr<RooAbsData> dataX{data->reduce(SelectVars(x))};

   // Reference: sx is a constant parameter, before it is a conditional observable.
   sx.setConstant(true);
   const double ref = std::unique_ptr<RooAbsReal>{model.createNLL(*dataX)}->getVal();

   // Two pdfs with the same conditional observable, alive at the same time.
   EXPECT_NO_THROW({
      std::unique_ptr<RooAbsReal> nll1{sig.createNLL(*data, ConditionalObservables(sx))};
      std::unique_ptr<RooAbsReal> nll2{model.createNLL(*data, ConditionalObservables(sx))};
   });
   EXPECT_FALSE(sx.hasDataToken());

   EXPECT_DOUBLE_EQ(std::unique_ptr<RooAbsReal>{model.createNLL(*dataX)}->getVal(), ref);
}

// Follow-up of GitHub issue #24610: a global observable that took its value
// from the dataset kept the data token of a deleted likelihood. A later
// likelihood that used the same variable as a parameter gave a wrong value.
TEST(RooAbsPdf, GlobalObservableLaterUsedAsParameter)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(4321);

   RooRealVar x("x", "x", -10, 10);
   RooRealVar mu("mu", "mu", 0.5, -5, 5);
   RooRealVar gobs("gobs", "gobs", 1.0, -5, 5);
   RooGaussian mainPdf("mainPdf", "mainPdf", x, mu, 1.0);
   RooGaussian constr("constr", "constr", gobs, mu, 0.5);
   RooProdPdf model("model", "model", {mainPdf, constr});
   // In this pdf, gobs is a plain parameter
   RooGaussian other("other", "other", x, gobs, 2.0);

   std::unique_ptr<RooDataSet> data{mainPdf.generate(x, 200)};
   const double ref = std::unique_ptr<RooAbsReal>{other.createNLL(*data)}->getVal();

   // The same data, but with a value for the global observable
   RooDataSet dataGlobs{*data};
   RooDataHist histGlobs{"histGlobs", "histGlobs", x, *data};
   RooRealVar gobsInData("gobs", "gobs", 0.3);
   dataGlobs.setGlobalObservables(gobsInData);
   histGlobs.setGlobalObservables(gobsInData);

   // Two likelihoods that take gobs from the data, alive at the same time
   EXPECT_NO_THROW({
      std::unique_ptr<RooAbsReal> nll1{model.createNLL(dataGlobs, GlobalObservables(gobs))};
      std::unique_ptr<RooAbsReal> nll2{other.createNLL(dataGlobs)};
   });

   EXPECT_NO_THROW(std::unique_ptr<RooAbsReal>{other.createChi2(histGlobs)}->getVal());
   EXPECT_FALSE(gobs.hasDataToken());

   EXPECT_DOUBLE_EQ(std::unique_ptr<RooAbsReal>{other.createNLL(*data)}->getVal(), ref);

   // With the global observables from the model, the likelihood still follows the user's gobs
   std::unique_ptr<RooAbsReal> nllModel{
      model.createNLL(dataGlobs, GlobalObservables(gobs), GlobalObservablesSource("model"))};
   const double before = nllModel->getVal();
   gobs.setVal(gobs.getVal() + 1.0);
   EXPECT_NE(nllModel->getVal(), before);
}

// Follow-up of GitHub issue #24610: createNLL() for a RooSimultaneous left the
// "__conditional__" attribute on the conditional observables of the user. A
// later likelihood without ConditionalObservables() then still treated them as
// conditional observables and gave a wrong value.
TEST(RooAbsPdf, ConditionalObservableOfSimultaneousLaterNormalized)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(4321);

   RooRealVar x("x", "x", 0, 10);
   RooRealVar sx("sx", "sx", 0.8, 0.2, 2.0);
   RooRealVar m1("m1", "m1", 5, 3, 7);
   RooRealVar m2("m2", "m2", 5.2, 3, 7);
   RooGaussian g1("g1", "g1", x, m1, sx);
   RooGaussian g2("g2", "g2", x, m2, sx);
   RooCategory cat("cat", "cat", {{"A", 0}, {"B", 1}});
   RooSimultaneous sim("sim", "sim", {{"A", &g1}, {"B", &g2}}, cat);

   std::unique_ptr<RooDataSet> dataA{g1.generate({x, sx}, 100)};
   std::unique_ptr<RooDataSet> dataB{g2.generate({x, sx}, 100)};
   RooDataSet comb("comb", "comb", {x, sx}, Index(cat), Import({{"A", dataA.get()}, {"B", dataB.get()}}));

   // Reference: sx is a normal observable, before it is a conditional observable.
   const double ref = std::unique_ptr<RooAbsReal>{sim.createNLL(comb)}->getVal();

   // As a conditional observable, sx is not normalized over: the value is different.
   const double cond = std::unique_ptr<RooAbsReal>{sim.createNLL(comb, ConditionalObservables(sx))}->getVal();
   EXPECT_NE(cond, ref);
   EXPECT_FALSE(sx.getAttribute("__conditional__"));

   EXPECT_DOUBLE_EQ(std::unique_ptr<RooAbsReal>{sim.createNLL(comb)}->getVal(), ref);

   // The attribute is persistent, so it can also be set already, e.g. in a workspace from an older ROOT version
   sx.setAttribute("__conditional__");
   EXPECT_DOUBLE_EQ(std::unique_ptr<RooAbsReal>{sim.createNLL(comb)}->getVal(), ref);
}

// ROOT-9530: RooFit side-band fit inconsistent with fit to full range
TEST_P(FitTest, MultiRangeFit)
{
   using namespace RooFit;

   RooWorkspace ws;

   ws.factory("Gaussian::model_simple(x[-10., 10.], mean[-1, -10, 10], width[3, 0.1, 10])");
   // model for extended fit
   ws.factory("AddPdf::model_extended({model_simple}, {nsig[100, 0, 2000]})");

   auto &x = *ws.var("x");
   auto &mean = *ws.var("mean");
   auto &width = *ws.var("width");
   auto &nsig = *ws.var("nsig");

   RooAbsPdf &modelSimple = *ws.pdf("model_simple");
   RooAbsPdf &modelExtended = *ws.pdf("model_extended");

   const double cut = -5;
   x.setRange("full", -10, 10);
   x.setRange("low", -10, cut);
   x.setRange("high", cut, 10);

   const std::size_t nEvents = nsig.getVal();

   auto resetValues = [&]() {
      mean.setVal(-1);
      width.setVal(3);
      nsig.setVal(nEvents);
      mean.setError(0.0);
      width.setError(0.0);
      nsig.setError(0.0);
   };

   std::unique_ptr<RooAbsData> dataSet{modelSimple.generate(x, nEvents)};
   std::unique_ptr<RooAbsData> dataHist{static_cast<RooDataSet &>(*dataSet).binnedClone()};

   // loop over non-extended and extended fit
   for (auto *model : {&modelSimple, &modelExtended}) {

      // loop over binned fit and unbinned fit
      for (auto *data : {dataSet.get(), dataHist.get()}) {
         // full range
         resetValues();
         std::unique_ptr<RooFitResult> fitResultFull{
            model->fitTo(*data, Range("full"), Save(), PrintLevel(-1), _evalBackend)};

         // part (side band fit, but the union of the side bands is the full range)
         resetValues();
         std::unique_ptr<RooFitResult> fitResultPart{
            model->fitTo(*data, Range("low,high"), Save(), PrintLevel(-1), _evalBackend)};

         EXPECT_TRUE(fitResultPart->isIdentical(*fitResultFull))
            << "Results of fitting " << model->GetName() << " to a " << data->ClassName() << " should be very similar.";
      }
   }

   // Same cross-check, now for chi2FitTo on the RooDataHist.
   {
      auto &dh = static_cast<RooDataHist &>(*dataHist);

      // loop over non-extended and extended fit
      for (auto *model : {&modelSimple, &modelExtended}) {

         // full range
         resetValues();
         std::unique_ptr<RooFitResult> fitResultFull{
            model->chi2FitTo(dh, Range("full"), _evalBackend, Save(), PrintLevel(-1))};

         // part (side band fit, but the union of the side bands is the full range)
         resetValues();
         std::unique_ptr<RooFitResult> fitResultPart{
            model->chi2FitTo(dh, Range("low,high"), _evalBackend, Save(), PrintLevel(-1))};

         EXPECT_TRUE(fitResultPart->isIdentical(*fitResultFull))
            << "Results of fitting " << model->GetName()
            << " to a RooDataHist should be very similar also for chi2FitTo().";
      }
   }
}

// ROOT-9530: RooFit side-band fit inconsistent with fit to full range (2D case)
TEST_P(FitTest, MultiRangeFit2D)
{
   using namespace RooFit;

   // model taken from the rf312_multirangefit.C tutorial
   RooWorkspace ws;

   // Construct the signal pdf gauss(x)*gauss(y)
   ws.factory("Gaussian::gx(x[-10, 10], mx[1, -10, 10], 1.0)");
   ws.factory("Gaussian::gy(y[-10, 10], my[1, -10, 10], 1.0)");
   ws.factory("ProdPdf::sig(gx, gy)");

   // Construct the background pdf (flat in x,y)
   ws.factory("Polynomial::px(x)");
   ws.factory("Polynomial::py(y)");
   ws.factory("ProdPdf::bkg(px, py)");

   // Construct the composite model sig+bkg
   ws.factory("AddPdf::model({sig, bkg}, f[0.5, 0., 1.])");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");
   RooRealVar &mx = *ws.var("mx");
   RooRealVar &my = *ws.var("my");
   RooRealVar &f = *ws.var("f");

   RooAbsPdf &model = *ws.pdf("model");

   x.setRange("SB1", -10, +10);
   y.setRange("SB1", -10, 0);

   x.setRange("SB2", -10, 0);
   y.setRange("SB2", 0, +10);

   x.setRange("SIG", 0, +10);
   y.setRange("SIG", 0, +10);

   x.setRange("FULL", -10, +10);
   y.setRange("FULL", -10, +10);

   auto resetValues = [&]() {
      mx.setVal(1.0);
      my.setVal(1.0);
      f.setVal(0.5);
      mx.setError(0.0);
      my.setError(0.0);
      f.setError(0.0);
   };

   std::size_t nEvents = 100;

   // try out with both binned and unbinned data
   std::unique_ptr<RooDataSet> dataSet{model.generate({x, y}, nEvents)};
   std::unique_ptr<RooDataHist> dataHist{dataSet->binnedClone()};

   // loop over binned fit and unbinned fit
   for (auto *data : {static_cast<RooAbsData *>(dataSet.get()), static_cast<RooAbsData *>(dataHist.get())}) {
      // full range
      resetValues();
      std::unique_ptr<RooFitResult> fitResultFull{
         model.fitTo(*data, Range("FULL"), Save(), PrintLevel(-1), _evalBackend)};

      // part (side band fit, but the union of the side bands is the full range)
      resetValues();
      std::unique_ptr<RooFitResult> fitResultPart{
         model.fitTo(*data, Range("SB1,SB2,SIG"), Save(), PrintLevel(-1), _evalBackend)};

      EXPECT_TRUE(fitResultPart->isIdentical(*fitResultFull))
         << "Results of fitting " << model.GetName() << " to a " << data->ClassName() << " should be very similar.";
   }

}

// This test will crash if the cached normalization sets are not reset
// correctly after servers are redirected. This is a reduced version of a code
// provided in the ROOT forum that originally unveiled this problem:
// https://root-forum.cern.ch/t/problems-with-2d-simultaneous-fit/48249/4
TEST_P(FitTest, ProblemsWith2DSimultaneousFit)
{
   using namespace RooFit;

   RooWorkspace ws;
   ws.factory("Uniform::uniform1({x[1.0, 2.], y[1.0, 2.]})");
   ws.factory("Uniform::uniform2({x, y})");
   ws.factory("Gaussian::gauss1(x, mu1[2., 0., 5.], 0.1)");
   ws.factory("Gaussian::gauss2(x, mu1[2., 0., 5.], 0.1)");
   ws.factory("Gaussian::gauss3(x, mu1[2., 0., 5.], 0.1)");
   ws.factory("AddPdf::gauss12(gauss1, gauss2, 0.1)");
   ws.factory("AddPdf::sig_x(gauss3, gauss12, 0.1)");
   ws.factory("Uniform::sig_y(y)");
   ws.factory("ProdPdf::sig(sig_y, sig_x)");

   // Complete model
   ws.factory("AddPdf::model({sig, sig_y, uniform2, uniform1}, {yield[100], yield, yield, yield})");

   // Define category to distinguish d0 and d0bar samples events
   RooCategory sample("sample", "sample", {{"cat0", 0}, {"cat1", 1}});

   // Construct a simultaneous pdf using category sample as index
   RooSimultaneous simPdf("simPdf", "simultaneous pdf", sample);
   simPdf.addPdf(*ws.pdf("model"), "cat0");
   simPdf.addPdf(*ws.pdf("model"), "cat1");

   // Construct a dummy dataset
   std::unique_ptr<RooDataSet> data{simPdf.generate({sample, *ws.var("x"), *ws.var("y")})};

   simPdf.fitTo(*data, PrintLevel(-1), _evalBackend);
}

// This test covers a usecase by an ATLAS collaborator. The unnormalized shape
// of a RooFit pdf is used as a function inside a RooFormulaVar, which is used
// for the bins of a RooParametricStep function. This case is potentially
// fragile, because it requires that the top-level normalization set is ignored
// for the inner pdfs that don't depend on the observable, as normalizing over
// a non-dependent is a corner case where the variable should be dropped.
TEST_P(FitTest, PdfAsFunctionInFormulaVar)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0., 1.};

   const double arg = std::sqrt(-8 * std::log(0.5));
   RooGaussian gauss1{"gauss1", "", 10 - arg, 10, 2};

   RooFormulaVar func1{"func1", "x[0]", {gauss1}};

   // The parametric step function doesn't make any attempt at self
   // normalization, so the pdf value in the first bin is just the value of the
   // unnormalized Gaussian. And the first bin is the almost the whole domain.
   TArrayD limits(3);
   limits[0] = 0.;
   limits[1] = 1 - 1e-9;
   limits[2] = 1.;
   RooParametricStepFunction pdf("pdf", "pdf", x, {func1}, limits, limits.size() - 1);

   int nEvents = 10000;
   std::unique_ptr<RooAbsData> data{pdf.generateBinned(x, nEvents)};

   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(*data, _evalBackend)};

   // The test is designed to have an analytical reference value
   double ref = nEvents * -std::log(0.5);
   EXPECT_FLOAT_EQ(nll->getVal(), ref);
}

// If an observable's range is shrunk after a dataset was already filled, the
// dataset still contains entries that are now outside of the range over which
// the pdf is normalized. Evaluating the likelihood anyway would silently bias
// the fit. The vectorizing evaluation backends must detect this and throw a
// descriptive error, while the correct workaround (a named range) keeps
// working for all backends. Covers GitHub issue #22740.
TEST_P(FitTest, OutOfRangeDataThrows)
{
   using namespace RooFit;

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[0, 5], mean[0.5, -10, 10], sigma[1.0, 0.1, 10.0])");

   auto &x = *ws.var("x");
   auto &mean = *ws.var("mean");
   RooAbsPdf &gauss = *ws.pdf("gauss");

   // Fill a dataset with entries at 1, 2 and 3 while the range is still [0, 5].
   RooDataSet data{"data", "data", x};
   for (double val : {1.0, 2.0, 3.0}) {
      x.setVal(val);
      for (int i = 0; i < 50; ++i) {
         data.add(x);
      }
   }

   // Shrink the range so that the entries at 3 are now out of range, while the
   // dataset's internal clone of the observable still remembers [0, 5].
   x.setMax(2.5);

   {
      // Normalizing over [0, 2.5] while still evaluating the entries at 3 would
      // bias the fit, so the backends throw.
      RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::InputArguments);
      auto doFit = [&]() {
         std::unique_ptr<RooFitResult>{gauss.fitTo(data, _evalBackend, Save(), PrintLevel(-1))};
      };
      EXPECT_THROW(doFit(), std::runtime_error);
   }

   // Restricting the fit with a named range is the correct approach: the
   // out-of-range entries at 3 are dropped consistently for both normalization
   // and evaluation. This must work for every backend and recover a mean close
   // to the mean of the clipped data (50 entries at 1 and 50 at 2).
   mean.setVal(0.5);
   x.setRange("fitRange", 0, 2.5);
   std::unique_ptr<RooFitResult> result{gauss.fitTo(data, _evalBackend, Range("fitRange"), Save(), PrintLevel(-1))};
   ASSERT_NE(result, nullptr);
   EXPECT_EQ(result->status(), 0);
   EXPECT_NEAR(mean.getVal(), 1.5, 0.2);
}

// In a combined dataset, the row of a channel also carries a value for the
// observables of the other channels. That value means nothing and must not
// decide whether the row is in the fit range.
TEST_P(FitTest, FitRangeWithCountingChannel)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0., 10.};
   RooRealVar n{"n", "n", 0., 100.};
   x.setRange("low", 0., 4.);

   RooRealVar slope{"slope", "slope", 0., -1., 1.};
   RooExponential pdfSR{"pdfSR", "pdfSR", x, slope};
   RooRealVar mu{"mu", "mu", 20., 0., 100.};
   RooPoisson pdfCR{"pdfCR", "pdfCR", n, mu};

   RooCategory cat{"cat", "cat", {{"SR", 0}, {"CR", 1}}};
   RooSimultaneous simPdf{"simPdf", "simPdf", {{"SR", &pdfSR}, {"CR", &pdfCR}}, cat};

   RooDataSet dataSR{"dataSR", "dataSR", x};
   for (double value : {1.5, 5.5, 9.5}) {
      x.setVal(value);
      dataSR.add(x);
   }
   RooDataSet dataCR{"dataCR", "dataCR", n};
   n.setVal(25.);
   dataCR.add(n);

   // The row of the counting channel gets the value that x has at this point
   auto nllVal = [&](double xInCountingRow) {
      x.setVal(xInCountingRow);
      RooDataSet data{"data", "data", {x, n}, Index(cat), Import({{"SR", &dataSR}, {"CR", &dataCR}})};
      std::unique_ptr<RooAbsReal> nll{simPdf.createNLL(data, Range("low"), _evalBackend)};
      return nll->getVal();
   };

   EXPECT_DOUBLE_EQ(nllVal(5.), nllVal(2.));

   dataCR.add(n);
   EXPECT_DOUBLE_EQ(nllVal(5.), nllVal(2.));
}

using FitRangeTest = RooFitEvalBackendTest;
INSTANTIATE_TEST_SUITE_P(RooAbsPdf, FitRangeTest,
                         testing::Values(ROOFIT_EVAL_BACKENDS, RooFit::EvalBackend::CodegenNoGrad()),
                         EvalBackendParamName{});

// A dataset read separately from the model can have an observable with the
// same name but independent range definitions.
TEST_P(FitRangeTest, FitRangeWithIndependentDataObservable)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0., 10.};
   RooRealVar slope{"slope", "slope", 0., -1., 1.};
   RooExponential pdf{"pdf", "pdf", x, slope};
   x.setRange("left", 0., 4.);
   x.setRange("right", 6., 10.);

   RooRealVar column{"x", "x", 0., 10.};
   column.setBins(10);
   RooDataSet data{"data", "data", column};
   for (double value : {1.5, 5.5, 9.5}) {
      column.setVal(value);
      data.add(column);
   }
   RooDataHist hist{"hist", "hist", column, data};

   RooDataSet excluded{"excluded", "excluded", column};
   column.setVal(5.);
   excluded.add(column);

   // At zero slope each selected event contributes log(total range width).
   std::unique_ptr<RooAbsReal> sidebands{pdf.createNLL(data, Range("left,right"), _evalBackend)};
   EXPECT_NEAR(sidebands->getVal(), 2 * std::log(8.), 1e-12);
   std::unique_ptr<RooAbsReal> central{pdf.createNLL(hist, Range(4., 6.), _evalBackend)};
   EXPECT_NEAR(central->getVal(), std::log(2.), 1e-12);

   RooCategory cat{"cat", "cat", {{"A", 0}, {"B", 1}}};
   RooExponential other{"other", "other", x, slope};
   RooSimultaneous simPdf{"simPdf", "simPdf", {{"A", &pdf}, {"B", &other}}, cat};
   RooDataSet combined{"combined", "combined", column, Index(cat), Import({{"A", &data}, {"B", &data}})};
   std::unique_ptr<RooAbsReal> simNll{simPdf.createNLL(combined, Range("left,right"), _evalBackend)};
   // Two selected events per channel, each with channel probability 1/2.
   EXPECT_NEAR(simNll->getVal(), 4 * std::log(16.), 1e-12);

   ASSERT_TRUE(sidebands->setData(excluded));
   EXPECT_DOUBLE_EQ(sidebands->getVal(), 0.);
}

TEST_P(FitTest, FitRangeWithChi2Function)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0., 2.};
   x.setRange("low", 0., 1.);
   RooFormulaVar func{"func", "2*x", {x}};

   RooRealVar column{"x", "x", 0., 2.};
   column.setBins(2);
   RooDataHist hist{"hist", "hist", column};
   hist.add(*hist.get(0), 1.);
   hist.add(*hist.get(1), 1.);

   // Only the first bin agrees with the function.
   std::unique_ptr<RooAbsReal> chi2{func.createChi2(hist, Range("low"), _evalBackend)};
   EXPECT_DOUBLE_EQ(chi2->getVal(), 0.);
}

// Verifies that a server pdf gets correctly reevaluated when the normalization
// set is changed.
TEST(RooAbsPdf, NormSetChange)
{
   using namespace RooFit;

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[0, -10, 10], 0., 2.)");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &gauss = *ws.pdf("gauss");

   RooAddition add("add", "add", {gauss});

   RooArgSet normSet{x};

   double v1 = add.getVal();
   double v2 = add.getVal(normSet);

   // The change of normalization set should trigger a recomputation of the
   // value, so val2 should be different from val1. }
   EXPECT_NE(v1, v2);
}

namespace {

/// Integral of an unnormalized Gaussian exp(-0.5 ((x - mean) / sigma)^2) over [lo, hi].
double gaussInt(double lo, double hi, double mean, double sigma)
{
   const double sqrt2 = std::sqrt(2.0);
   return sigma * std::sqrt(TMath::Pi() / 2.) *
          (std::erf((hi - mean) / (sqrt2 * sigma)) - std::erf((lo - mean) / (sqrt2 * sigma)));
}

} // namespace

/// Normalization, integration and cdf of a pdf in one dimension, checked
/// against the analytically known Gaussian integrals. Replaces the former
/// stressRooFit test based on the rf110 tutorial, which compared against
/// stored reference values.
TEST(RooAbsPdf, Normalization1D)
{
   RooRealVar x("x", "x", -10, 10);
   RooGaussian gx("gx", "gx", x, -2.0, 3.0);

   const double rawVal = std::exp(-0.5 * std::pow((x.getVal() + 2.) / 3., 2));
   const double normInt = gaussInt(-10, 10, -2., 3.);

   // Raw unnormalized value and value normalized over x in [-10, 10]
   EXPECT_NEAR(gx.getVal(), rawVal, 1e-10);
   RooArgSet nset{x};
   EXPECT_NEAR(gx.getVal(&nset), rawVal / normInt, 1e-10);

   // Integral over the full range
   std::unique_ptr<RooAbsReal> igx{gx.createIntegral(x)};
   EXPECT_NEAR(igx->getVal(), normInt, 1e-6 * normInt);

   // Fraction of the normalized pdf contained in the "signal" sub range
   x.setRange("signal", -5, 5);
   std::unique_ptr<RooAbsReal> igxSig{gx.createIntegral(x, RooFit::NormSet(x), RooFit::Range("signal"))};
   const double sigFrac = gaussInt(-5, 5, -2., 3.) / normInt;
   EXPECT_NEAR(igxSig->getVal(), sigFrac, 1e-6);

   // Cumulative distribution function
   std::unique_ptr<RooAbsReal> cdf{gx.createCdf(x)};
   for (double xVal : {-10., -5., -2., 0., 3., 10.}) {
      x.setVal(xVal);
      EXPECT_NEAR(cdf->getVal(), gaussInt(-10, xVal, -2., 3.) / normInt, 1e-6) << "cdf at x = " << xVal;
   }
}

/// Normalization and integration of a product pdf in two dimensions, checked
/// against the analytically known Gaussian integrals. Replaces the former
/// stressRooFit test based on the rf308 tutorial, which compared against
/// stored reference values.
TEST(RooAbsPdf, Normalization2D)
{
   RooRealVar x("x", "x", -10, 10);
   RooRealVar y("y", "y", -10, 10);

   RooGaussian gx("gx", "gx", x, -2.0, 3.0);
   RooGaussian gy("gy", "gy", y, +2.0, 2.0);
   RooProdPdf gxy("gxy", "gxy", RooArgSet(gx, gy));

   const double rawX = std::exp(-0.5 * std::pow((x.getVal() + 2.) / 3., 2));
   const double rawY = std::exp(-0.5 * std::pow((y.getVal() - 2.) / 2., 2));
   const double intX = gaussInt(-10, 10, -2., 3.);
   const double intY = gaussInt(-10, 10, +2., 2.);

   EXPECT_NEAR(gxy.getVal(), rawX * rawY, 1e-10);

   // Normalized over both, or only one of the observables (the other one is
   // then treated as a parameter)
   RooArgSet nsetXY{x, y};
   RooArgSet nsetX{x};
   RooArgSet nsetY{y};
   EXPECT_NEAR(gxy.getVal(&nsetXY), rawX * rawY / (intX * intY), 1e-10);
   EXPECT_NEAR(gxy.getVal(&nsetX), rawX / intX, 1e-10);
   EXPECT_NEAR(gxy.getVal(&nsetY), rawY / intY, 1e-10);

   std::unique_ptr<RooAbsReal> igxy{gxy.createIntegral({x, y})};
   EXPECT_NEAR(igxy->getVal(), intX * intY, 1e-6 * intX * intY);

   // Fraction of the normalized pdf contained in the rectangular "signal" range
   x.setRange("signal", -5, 5);
   y.setRange("signal", -3, 3);
   std::unique_ptr<RooAbsReal> igxySig{gxy.createIntegral({x, y}, RooFit::NormSet(RooArgSet{x, y}), RooFit::Range("signal"))};
   const double sigFrac = gaussInt(-5, 5, -2., 3.) * gaussInt(-3, 3, 2., 2.) / (intX * intY);
   EXPECT_NEAR(igxySig->getVal(), sigFrac, 1e-6);

   // The cdf of the product of two independent pdfs factorizes into the
   // product of the marginal cdfs
   std::unique_ptr<RooAbsReal> cdf{gxy.createCdf({x, y})};
   const std::vector<std::pair<double, double>> cdfPoints{{-5., -2.}, {0., 0.}, {2.5, 4.}, {10., 10.}};
   for (auto const &[xVal, yVal] : cdfPoints) {
      x.setVal(xVal);
      y.setVal(yVal);
      const double ref = gaussInt(-10, xVal, -2., 3.) / intX * gaussInt(-10, yVal, 2., 2.) / intY;
      EXPECT_NEAR(cdf->getVal(), ref, 1e-6) << "cdf at (x, y) = (" << xVal << ", " << yVal << ")";
   }
}

/// Configuration of numeric integration, validated against the analytical
/// integral of the Landau pdf instead of stored reference values. Replaces the
/// former stressRooFit test based on the rf111 tutorial.
TEST(RooAbsPdf, NumIntConfig)
{
   RooRealVar x("x", "x", -10, 10);
   RooLandau landau("landau", "landau", x, 0.0, 0.1);

   // The analytical integral serves as the reference
   const double refVal = std::unique_ptr<RooAbsReal>{landau.createIntegral(x)}->getVal();

   // Disable analytic integration and integrate with the default numeric
   // integrator configuration
   landau.forceNumInt(true);
   const double val1 = std::unique_ptr<RooAbsReal>{landau.createIntegral(x)}->getVal();
   EXPECT_NEAR(val1, refVal, 1e-3 * refVal);

   // Use a custom configuration, once passed explicitly to createIntegral()
   // and once set as the default configuration of the pdf object
   RooNumIntConfig customConfig(*RooAbsReal::defaultIntegratorConfig());
   customConfig.setEpsAbs(1e-8);
   customConfig.setEpsRel(1e-8);

   const double val2 =
      std::unique_ptr<RooAbsReal>{landau.createIntegral(x, RooFit::NumIntConfig(customConfig))}->getVal();
   EXPECT_NEAR(val2, refVal, 1e-3 * refVal);

   landau.setIntegratorConfig(customConfig);
   const double val3 = std::unique_ptr<RooAbsReal>{landau.createIntegral(x)}->getVal();

   // Both ways of passing the custom configuration must give the identical result
   EXPECT_DOUBLE_EQ(val3, val2);
}

/// Unbinned fit with a per-event acceptance region, implemented via a range
/// that is parameterized by another observable in the dataset. The fit must
/// recover the generating decay constant without bias. Replaces the former
/// stressRooFit test based on the rf314 tutorial.
TEST_P(FitTest, ParameterizedRangeFit)
{
   using namespace RooFit;

   RooRealVar t("t", "t", 0, 5);
   RooRealVar tmin("tmin", "tmin", 0, 0, 5);

   // Parameterized range in t : [tmin, 5]
   t.setRange(tmin, RooConst(t.getMax()));

   RooRealVar tau("tau", "tau", -1.54, -10, -0.1);
   RooExponential model("model", "model", t, tau);

   // Prototype dataset with per-event acceptance limit values
   RooGaussian gmin("gmin", "gmin", tmin, 0.0, 0.5);
   std::unique_ptr<RooDataSet> proto{gmin.generate(tmin, 5000)};

   // Dataset with t values that observe t > tmin
   std::unique_ptr<RooDataSet> data{model.generate(t, ProtoData(*proto))};

   std::unique_ptr<RooFitResult> res{model.fitTo(*data, Save(), PrintLevel(-1), _evalBackend)};

   EXPECT_EQ(res->status(), 0);
   EXPECT_EQ(res->covQual(), 3);
   expectParamNear(*res, "tau", -1.54);
}

INSTANTIATE_TEST_SUITE_P(RooAbsPdf, FitTest, testing::Values(ROOFIT_EVAL_BACKENDS), EvalBackendParamName{});
