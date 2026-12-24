// Tests for the RooProdPdf
// Authors: Stephan Hageboeck, CERN  02/2019
//          Jonas Rembser, CERN, June 2021

#include <RooAddPdf.h>
#include <RooArgList.h>
#include <RooArgSet.h>
#include <RooCachedPdf.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooDataSet.h>
#include <RooFFTConvPdf.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFitResult.h>
#include <RooGenericPdf.h>
#include <RooProdPdf.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooWorkspace.h>
#include <RooHelpers.h>
#include <RooMinimizer.h>
#include <RooRandom.h>

#include <Math/PdfFuncMathCore.h>

#include "gtest_wrapper.h"

#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>

TEST(RooProdPdf, RebuildIntegralWithoutNormalization)
{
   RooWorkspace ws;
   ws.factory("PROD::prod(Gaussian(x[-5,5],0.,1.),Gaussian(y[-5,5],0.,1.))");
   auto &prod = *ws.pdf("prod");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   RooRealVar replacement{"y", "", 1., -5., 5.};
   const double area = std::sqrt(2. * std::acos(-1.)) * std::erf(5. / std::sqrt(2.));

   // Integrate over x, leaving the Gaussian in y as a non-constant factor.
   y.setVal(0.5);
   for (bool normalize : {false, true}) {
      RooArgSet normSet{x, y};
      std::unique_ptr<RooAbsReal> integral{prod.createIntegral(x, normalize ? &normSet : nullptr)};
      const double scale = normalize ? 1. / area : area;
      const double ref = scale * std::exp(-0.125);
      EXPECT_NEAR(integral->getVal(), ref, 1.e-12);

      std::unique_ptr<RooAbsReal> clone{static_cast<RooAbsReal *>(integral->cloneTree())};
      EXPECT_NEAR(clone->getVal(), ref, 1.e-12);
      auto compiled = RooFit::Detail::compileForNormSet(*integral, RooArgSet{});
      EXPECT_NEAR(compiled->getVal(), ref, 1.e-12);

      integral->recursiveRedirectServers(RooArgSet{replacement});
      EXPECT_NEAR(integral->getVal(), scale * std::exp(-0.5), 1.e-12);
      integral->recursiveRedirectServers(RooArgSet{y});
   }
}

TEST(RooProdPdf, TestGetPartIntList)
{
   RooHelpers::LocalChangeMsgLevel chmsglvl1{RooFit::ERROR, 0u, RooFit::InputArguments, true};
   RooHelpers::LocalChangeMsgLevel chmsglvl2{RooFit::WARNING, 0u, RooFit::NumericIntegration, true};

   // This test checks if RooProdPdf::getPartIntList factorizes the integrals
   // as expected, for the example of a three dimensional RooProdPdf.

   RooWorkspace ws;

   auto &x = static_cast<RooRealVar &>(*ws.factory("x[0, 0, 10.]"));
   auto &y = static_cast<RooRealVar &>(*ws.factory("y[0, 0, 4.]"));
   auto &z = static_cast<RooRealVar &>(*ws.factory("z[0, 0, 2.5]"));

   double a = x.getMax();
   double b = y.getMax();
   double c = z.getMax();

   // Factorize the product in one 1D and one 2D pdf to get a more complicated
   // and complete test case.
   ws.factory("Uniform::pdf1({x})");
   ws.factory("Uniform::pdf2({y, z})");

   // Product of all the pdfs.
   auto &prod = static_cast<RooProdPdf &>(*ws.factory("PROD::prod(pdf1, pdf2)"));

   RooArgSet normSetNada{};
   RooArgSet normSetX{x};
   RooArgSet normSetY{y};
   RooArgSet normSetZ{z};
   RooArgSet normSetXY{x, y};
   RooArgSet normSetXZ{x, z};
   RooArgSet normSetYZ{y, z};
   RooArgSet normSetXYZ{x, y, z};

   EXPECT_DOUBLE_EQ(prod.getVal(normSetNada), 1.0);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetX), 1. / a);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetY), 1. / b);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetZ), 1. / c);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetXY), 1. / a / b);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetXZ), 1. / a / c);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetYZ), 1. / b / c);
   EXPECT_DOUBLE_EQ(prod.getVal(normSetXYZ), 1. / a / b / c);
}

TEST(RooProdPdf, TestDepsAreCond)
{
   RooHelpers::LocalChangeMsgLevel chmsglvl{RooFit::WARNING, 0u, RooFit::Minimization, true};

   using namespace RooFit;

   RooWorkspace ws;

   ws.factory("GaussModel::gm(x[0, 1], 0.0, xErr[0.0001, 0.1])");
   ws.factory("Decay::decayPdf(x, tau[0.4, 0, 1], gm, RooDecay::SingleSided)");
   ws.factory("Gamma::errPdf(xErr, 4.0, 0.005, 0.0)");

   RooRealVar &x = *ws.var("x");
   RooRealVar &xErr = *ws.var("xErr");
   RooRealVar &tau = *ws.var("tau");
   RooAbsPdf &decayPdf = *ws.pdf("decayPdf");
   RooAbsPdf &errPdf = *ws.pdf("errPdf");

   // What we want: decayPdf(x|xErr)*errPdf(xErr):
   RooProdPdf pdf1("pdf1", "", {errPdf}, Conditional(decayPdf, x, false));

   // Should be the same as pdf1:
   RooProdPdf pdf2("pdf2", "", {errPdf}, Conditional(decayPdf, xErr, true));

   std::unique_ptr<RooDataSet> data{pdf1.generate({x, xErr}, NumEvents(10000))};

   auto resetParameters = [&]() {
      tau.setVal(0.4);
      tau.setError(0.0);
   };

   using ResultPtr = std::unique_ptr<RooFitResult>;

   resetParameters();
   ResultPtr result2{pdf1.fitTo(*data, Save(), EvalBackend::Cpu(), PrintLevel(-1))};
   resetParameters();
   ResultPtr result4{pdf2.fitTo(*data, Save(), EvalBackend::Cpu(), PrintLevel(-1))};

   EXPECT_TRUE(result4->isIdentical(*result2)) << "alternative model fit is inconsistent!";

}

// The RooGenProdProj that normalizes factors with overlapping normalization
// observables must integrate the unnormalized pdfs. Then, the cpu backend
// agrees with the scalar evaluation to high precision, also if the
// normalization of a factor depends on an observable. Covers the HS3 test
// suite model rf305_condcorrprod.
TEST(RooProdPdf, NonFactorizingProductLikelihood)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(1337);

   RooWorkspace ws;
   ws.factory("Gaussian::gaussy(y[-5, 5], 0.0, 3.0)");
   ws.factory("Gaussian::gaussx(x[-5, 5], PolyVar::fy(y, {a0[-1.5, -5, 5], a1[-0.5, -1, 1]}), sigma[0.5, 0.1, 3])");
   ws.factory("PROD::joint(gaussy, gaussx)");
   // Here, gaussx is normalized over y only, so its normalization depends on x.
   ws.factory("PROD::condOnX(gaussy, gaussx|x)");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");
   RooRealVar &a0 = *ws.var("a0");

   for (const char *name : {"joint", "condOnX"}) {
      RooAbsPdf &model = *ws.pdf(name);
      RooArgSet obs{x, y};

      std::unique_ptr<RooDataSet> data{model.generate(obs, 1000)};
      std::unique_ptr<RooAbsReal> nll{model.createNLL(*data, RooFit::EvalBackend::Cpu())};

      auto scalarNll = [&]() {
         double out = 0.0;
         for (int i = 0; i < data->numEntries(); ++i) {
            RooArgSet const *row = data->get(i);
            x.setVal(row->getRealValue("x"));
            y.setVal(row->getRealValue("y"));
            out -= std::log(model.getVal(obs));
         }
         return out;
      };

      for (double a0Val : {-1.5, 0.0, -1.5}) {
         a0.setVal(a0Val);
         const double ref = scalarNll();
         EXPECT_NEAR(nll->getVal(), ref, 1e-10 * std::abs(ref)) << name << ", a0 = " << a0Val;
      }
   }
}

namespace {

/// A product of many factors, like an HS3 array distribution, with data for
/// which the product underflows to zero for every event. Also at the minimum
/// of the likelihood, which is within the parameter limits. Covers factors
/// that can evaluate their logarithm directly ("Gaussian"), factors that can't
/// ("Exponential"), a mix of both ("Mixed"), and the product as a constraint
/// term ("Constraint"). Covers GitHub issue #24202.
class ManyFactorsModel {
public:
   explicit ManyFactorsModel(std::string const &kind) : _kind{kind}
   {
      constexpr int nFactors = 100;

      if (_kind == "Constraint") {
         _ws.factory("Gaussian::model(x[0, -10, 10], theta[-1, -2, 2], 1.0)");
         for (int i = 0; i < nFactors; ++i) {
            const std::string idx = std::to_string(i);
            const char *globVal = i % 2 == 0 ? "8" : "-7";
            _ws.factory("Gaussian::f" + idx + "(g" + idx + "[" + globVal + ", -10, 10], theta, 1.0)");
            _factors.add(*_ws.pdf("f" + idx));
            _obs.add(*_ws.var("g" + idx));
         }
         _obs.setAttribAll("Constant", true);
         RooRealVar &x = *_ws.var("x");
         _data = std::make_unique<RooDataSet>("data", "data", x);
         _data->add(x);
      } else {
         for (int i = 0; i < nFactors; ++i) {
            const std::string idx = std::to_string(i);
            if (isGaussian(i)) {
               _ws.factory("Gaussian::f" + idx + "(x" + idx + "[0, -10, 10], theta[-1, -2, 2], 1.0)");
            } else {
               // The wide range makes the exponential pdf values small.
               _ws.factory("Exponential::f" + idx + "(x" + idx + "[1, 0, 10000], c[-1e-4, -1e-2, -1e-5])");
            }
            _factors.add(*_ws.pdf("f" + idx));
            _obs.add(*_ws.var("x" + idx));
         }
         _ws.factory("w[1.0]");
         RooArgSet vars{_obs, *_ws.var("w")};
         _data = std::make_unique<RooDataSet>("data", "data", vars, RooFit::WeightVar("w"));
         // Values of the Gaussian and exponential observables, and weight.
         using Event = std::array<double, 3>;
         for (auto [gaussVal, expVal, weight] : {Event{-8., 100., 1.5}, Event{9., 6000., 1.}}) {
            for (int i = 0; i < nFactors; ++i) {
               static_cast<RooRealVar &>(*_obs[i]).setVal(isGaussian(i) ? gaussVal : expVal);
            }
            _data->add(_obs, weight);
         }
      }
      _prod = std::make_unique<RooProdPdf>("prod", "prod", _factors);
   }

   std::unique_ptr<RooAbsReal> createNLL(RooFit::EvalBackend backend) const
   {
      using namespace RooFit;
      if (_kind == "Constraint") {
         return std::unique_ptr<RooAbsReal>{
            _ws.pdf("model")->createNLL(*_data, backend, ExternalConstraints(*_prod), GlobalObservables(_obs))};
      }
      return std::unique_ptr<RooAbsReal>{_prod->createNLL(*_data, backend)};
   }

   /// The likelihood, computed from the logarithms of the factors.
   double referenceNLL()
   {
      double nll = 0.0;
      if (_kind == "Constraint") {
         nll = createNLLWithoutConstraint()->getVal();
         for (auto *factor : static_range_cast<RooAbsPdf *>(_factors)) {
            nll -= factor->getLogVal(&_obs);
         }
         return nll;
      }
      for (int i = 0; i < _data->numEntries(); ++i) {
         _obs.assign(*_data->get(i));
         for (auto *factor : static_range_cast<RooAbsPdf *>(_factors)) {
            nll -= _data->weight() * factor->getLogVal(&_obs);
         }
      }
      return nll;
   }

   /// The tests are only meaningful if the product underflows.
   void expectProductUnderflows()
   {
      if (_kind == "Constraint") {
         EXPECT_EQ(_prod->getVal(_obs), 0.0) << "constraint";
         return;
      }
      for (int i = 0; i < _data->numEntries(); ++i) {
         _obs.assign(*_data->get(i));
         EXPECT_EQ(_prod->getVal(_obs), 0.0) << "event " << i;
      }
   }

   RooArgSet allVars() const { return _ws.allVars(); }

private:
   bool isGaussian(int i) const { return _kind == "Gaussian" || (_kind == "Mixed" && i % 2 == 0); }

   std::unique_ptr<RooAbsReal> createNLLWithoutConstraint() const
   {
      return std::unique_ptr<RooAbsReal>{_ws.pdf("model")->createNLL(*_data, RooFit::EvalBackend::Cpu())};
   }

   std::string _kind;
   RooWorkspace _ws;
   RooArgList _factors;
   RooArgSet _obs; // the observables of the product, global observables for "Constraint"
   std::unique_ptr<RooDataSet> _data;
   std::unique_ptr<RooProdPdf> _prod;
};

const auto manyFactorsKinds = testing::Values("Gaussian", "Exponential", "Mixed", "Constraint");

} // namespace

class ManyFactorsTest : public testing::TestWithParam<std::tuple<std::string, RooFit::EvalBackend>> {
protected:
   void SetUp() override
   {
      _changeMsgLvl = std::make_unique<RooHelpers::LocalChangeMsgLevel>(RooFit::WARNING);
      _prevErrorLoggingMode = RooAbsReal::evalErrorLoggingMode();
      RooAbsReal::setEvalErrorLoggingMode(RooAbsReal::CollectErrors);
      RooAbsReal::clearEvalErrorLog();
   }

   void TearDown() override
   {
      RooAbsReal::clearEvalErrorLog();
      RooAbsReal::setEvalErrorLoggingMode(_prevErrorLoggingMode);
      _changeMsgLvl.reset();
   }

private:
   std::unique_ptr<RooHelpers::LocalChangeMsgLevel> _changeMsgLvl;
   RooAbsReal::ErrorLoggingMode _prevErrorLoggingMode = RooAbsReal::PrintErrors;
};

/// The likelihood of a product that underflows must still be finite, without
/// evaluation errors.
TEST_P(ManyFactorsTest, Likelihood)
{
   ManyFactorsModel model{std::get<0>(GetParam())};
   model.expectProductUnderflows();
   const double ref = model.referenceNLL();
   RooAbsReal::clearEvalErrorLog();

   std::unique_ptr<RooAbsReal> nll = model.createNLL(std::get<1>(GetParam()));
   EXPECT_NEAR(nll->getVal(), ref, 1e-10 * std::abs(ref));
   EXPECT_EQ(RooAbsReal::numEvalErrors(), 0);
}

INSTANTIATE_TEST_SUITE_P(RooProdPdf, ManyFactorsTest,
                         testing::Combine(manyFactorsKinds,
                                          testing::Values(ROOFIT_EVAL_BACKEND_CUDA RooFit::EvalBackend::Cpu(),
                                                          RooFit::EvalBackend::CodegenNoGrad())),
                         [](testing::TestParamInfo<ManyFactorsTest::ParamType> const &paramInfo) {
                            return std::get<0>(paramInfo.param) + "_EvalBackend" + std::get<1>(paramInfo.param).name();
                         });

#ifdef ROOFIT_CLAD
using ManyFactorsGradientTest = ManyFactorsTest;

/// The gradient of the codegen backend must be correct where the product
/// underflows: a fit that uses it must agree with a fit that uses numeric
/// derivatives.
TEST_P(ManyFactorsGradientTest, CodegenFit)
{
   ManyFactorsModel model{std::get<0>(GetParam())};
   std::unique_ptr<RooAbsReal> nllRef = model.createNLL(RooFit::EvalBackend::Cpu());
   std::unique_ptr<RooAbsReal> nll = model.createNLL(std::get<1>(GetParam()));
   ASSERT_TRUE(nll->hasGradient());

   RooArgSet vars = model.allVars();
   RooArgSet initialValues;
   vars.snapshot(initialValues);

   auto fit = [&](RooAbsReal &absReal) {
      vars.assign(initialValues);
      RooMinimizer minimizer{absReal};
      minimizer.setPrintLevel(-1);
      minimizer.setStrategy(0);
      minimizer.minimize("Minuit2");
      return std::unique_ptr<RooFitResult>{minimizer.save()};
   };
   std::unique_ptr<RooFitResult> resultRef = fit(*nllRef);
   std::unique_ptr<RooFitResult> result = fit(*nll);

   EXPECT_EQ(resultRef->status(), 0);
   EXPECT_EQ(result->status(), 0);
   EXPECT_TRUE(result->isIdenticalNoCov(*resultRef, 1e-4, 1e-3, /*verbose=*/true));
   model.expectProductUnderflows();
   EXPECT_EQ(RooAbsReal::numEvalErrors(), 0);
}

INSTANTIATE_TEST_SUITE_P(RooProdPdf, ManyFactorsGradientTest,
                         testing::Combine(manyFactorsKinds, testing::Values(RooFit::EvalBackend::Codegen())),
                         [](testing::TestParamInfo<ManyFactorsGradientTest::ParamType> const &paramInfo) {
                            return std::get<0>(paramInfo.param);
                         });
#endif

TEST(RooProdPdf, MultiRangeProductNormalization)
{
   RooWorkspace ws;
   ws.factory("PROD::flat(Uniform({x[0,4]}), Uniform({y[0,4]}))");
   ws.factory("PROD::linear(Polynomial(x, {1.0}), Polynomial(y, {1.0}))");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   RooArgSet obs{x, y};
   for (auto *var : {&x, &y}) {
      var->setRange("low", 0., 1.);
      var->setRange("high", 2., 4.);
   }

   auto &flat = *ws.pdf("flat");
   auto &linear = *ws.pdf("linear");
   flat.setNormRange("low,high");
   linear.setNormRange("low,high");

   // Sum the integrals over the two squares, not the product of the marginal sums.
   // The integral of 1 + x is 1.5 on [0, 1] and 8 on [2, 4].
   constexpr double area = 1. * 1. + 2. * 2.;
   constexpr double norm = 1.5 * 1.5 + 8. * 8.;
   for (double offset : {0., 2.}) {
      x.setVal(offset + 0.25);
      y.setVal(offset + 0.75);
      EXPECT_DOUBLE_EQ(flat.getVal(obs), 1. / area);
      EXPECT_DOUBLE_EQ(linear.getVal(obs), (1. + x.getVal()) * (1. + y.getVal()) / norm);
   }
}

/// This test covers a potential problem with the custom normalization ranges
/// of PDFs: the value of a RooProdPdf should not depend on the normalization
/// ranges of its clients. TODO: this is still a problem! It needs to be fixed,
/// and then the test can be enabled and this note should be removed.
TEST(RooProdPdf, DISABLED_ChangeServerNormSetForProdPdfInAddPdf)
{
   // Define the model
   RooWorkspace ws;
   ws.factory("PROD::sig(Gaussian(x[-10, 10], 1.0, 1.0), Gaussian(y[-10, 10], 1.0, 1.0))");
   ws.factory("PROD::bkg(Polynomial(x, {}), Polynomial(y, {}))");
   ws.factory("SUM::model(f[0.5, 0, 1] * sig, bkg)");
   ws.factory("SUM::modelFixed(f * sig, bkg)");
   ws.factory("EXPR::modelRef('f * 3.0/2000. * x * x + (1 - f) / 20.', {x, f})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");

   RooAddPdf &model = static_cast<RooAddPdf &>(*ws.pdf("model"));

   // Define signal and sideband regions
   x.setRange("SB1", -10, +10);
   y.setRange("SB1", -10, 0);

   x.setRange("SB2", -10, 0);
   y.setRange("SB2", 0, +10);

   x.setRange("SIG", 0, +10);
   y.setRange("SIG", 0, +10);

   x.setRange("FULL", -10, +10);
   y.setRange("FULL", -10, +10);

   // Try different normalization sets to check if there is a false cache hit
   // after changing the normalization range of the servers.
   RooArgSet normSet1{x, y};
   RooArgSet normSet2{x, y};

   // The fit range needs to be a multi-range to trigger the problem that is covered by this test
   const char *fitRange = "SB1,SB2";

   // Set the normalization range for the top-level model
   model.setNormRange(fitRange);

   const double val1 = model.getVal(normSet1);

   // Now set the normalization range for all other PDFs, which should not
   // change the value of the top-level PDF.
   for (auto *pdf : static_range_cast<RooAbsPdf *>(ws.allPdfs())) {
      pdf->setNormRange(fitRange);
   }

   const double val2 = model.getVal(normSet1);
   const double val3 = model.getVal(normSet2);

   EXPECT_FLOAT_EQ(val2, val1);
   EXPECT_FLOAT_EQ(val3, val1);
}

// A RooGenProdProj normalizes factors with overlapping normalization
// observables together, integrating them with an empty normalization set. The
// cpu backend must agree with the scalar evaluation also if these integrals
// reach normalized pdfs inside composite factors, like a nested RooProdPdf or
// a RooExtendPdf. A jointly normalized product nested in another one is
// compared to the equivalent flat product instead.
TEST(RooProdPdf, JointlyNormalizedCompositeFactors)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(1337);

   RooWorkspace ws;
   ws.factory("Gaussian::gaussy(y[-5, 5], 0.0, 3.0)");
   ws.factory("Gaussian::gaussx(x[-5, 5], PolyVar::fy(y, {a0[-1.5, -5, 5], a1[-0.5, -1, 1]}), sigma[0.5, 0.1, 3])");
   ws.factory("Gaussian::gaussz(z[-5, 5], 0.0, 1.0)");
   ws.factory("PROD::nested(gaussy, PROD::inner(gaussx, gaussz))");
   ws.factory("PROD::extended(gaussy, ExtendPdf::gaussxExt(gaussx, n[1000]))");
   ws.factory("Gaussian::gaussw(w[-5, 5], PolyVar::fw(y, {0.0, b[0.3, -1, 1]}), 1.0)");
   ws.factory("PROD::flat(gaussy, gaussx, gaussw)");
   ws.factory("PROD::nestedFirst(PROD::innerFirst(gaussy, gaussx), gaussw)");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");
   RooRealVar &z = *ws.var("z");
   RooRealVar &w = *ws.var("w");
   RooRealVar &a0 = *ws.var("a0");
   RooRealVar &sigma = *ws.var("sigma");

   auto check = [&](RooAbsPdf &model, RooArgSet const &obs) {
      std::unique_ptr<RooDataSet> data{model.generate(obs, 1000)};
      std::unique_ptr<RooAbsReal> nll{model.createNLL(*data, RooFit::EvalBackend::Cpu(), RooFit::Extended(false))};

      auto scalarNll = [&]() {
         double out = 0.0;
         for (int i = 0; i < data->numEntries(); ++i) {
            RooArgSet const *row = data->get(i);
            for (RooAbsArg *arg : obs) {
               static_cast<RooRealVar *>(arg)->setVal(row->getRealValue(arg->GetName()));
            }
            out -= std::log(model.getVal(obs));
         }
         return out;
      };

      for (double a0Val : {-1.5, 0.0, -1.5}) {
         a0.setVal(a0Val);
         const double ref = scalarNll();
         EXPECT_NEAR(nll->getVal(), ref, 1e-6 * std::abs(ref)) << model.GetName() << ", a0 = " << a0Val;
      }
   };

   check(*ws.pdf("nested"), {x, y, z});
   check(*ws.pdf("extended"), {x, y});

   // The nested product only agrees with the flat product to about 1e-3. This
   // tolerance still catches integrals of the inner product that are
   // inconsistent with its value, which double the NLL.
   std::unique_ptr<RooDataSet> data{ws.pdf("flat")->generate({x, y, w}, 1000)};
   std::unique_ptr<RooAbsReal> nllFlat{ws.pdf("flat")->createNLL(*data, RooFit::EvalBackend::Cpu())};
   std::unique_ptr<RooAbsReal> nllNested{ws.pdf("nestedFirst")->createNLL(*data, RooFit::EvalBackend::Cpu())};
   for (double sigmaVal : {0.5, 1.0}) {
      sigma.setVal(sigmaVal);
      const double ref = nllFlat->getVal();
      EXPECT_NEAR(nllNested->getVal(), ref, 1e-2 * std::abs(ref)) << "sigma = " << sigmaVal;
   }
}

// Make sure that the pdf that provides the expected number of events in a
// RooProdPdf is not considered as a constraint. Covers JIRA issue ROOT-7604.
TEST(RooProdPdf, RooProdPdfWithExtendedTerm)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::L_constraint(L_nom[10],L[10,0,20],0.2)");
   ws.factory("PROD::full_model( RooExtendedTerm::model( L ) , L_constraint )");

   ws.factory("weightVar[10,0,100]");
   ws.factory("dummy_obs[1,0,1]");
   ws.defineSet("obs", "dummy_obs,weightVar");
   RooDataSet data("data", "data", *ws.set("obs"), RooFit::WeightVar("weightVar"));
   data.add(*ws.set("obs"), 5);

   auto &model = *ws.pdf("full_model");
   std::unique_ptr<RooAbsReal> nll{model.createNLL(data, RooFit::EvalBackend::Cpu())};

   RooCategory channel{"channel", ""};
   channel.defineType("count");
   RooSimultaneous sim{"sim", "", channel};
   sim.addPdf(model, "count");
   RooArgSet obs{*ws.set("obs"), channel};
   RooDataSet combined{"combined", "", obs, RooFit::WeightVar("weightVar")};
   combined.add(obs, 5.);
   std::unique_ptr<RooAbsReal> simNll{sim.createNLL(combined, RooFit::EvalBackend::Cpu())};

   // Neither likelihood has an event observable in the product. Away from the
   // nominal value we can distinguish one constraint from one per event.
   for (double l : {10., 9.5, 10.1, 10.3}) {
      ws.var("L")->setVal(l);
      double ref = -std::log(ROOT::Math::gaussian_pdf(10., 0.2, l)) + l - 5 * std::log(l);
      EXPECT_FLOAT_EQ(nll->getVal(), ref) << "L = " << l;
      EXPECT_FLOAT_EQ(simNll->getVal(), ref) << "L = " << l;
   }
}

// A RooRealSumPdf uses the products as functions, so all their factors must
// survive compilation even though their local normalization sets are empty.
TEST(RooProdPdf, UnnormalizedProductInRealSumPdf)
{
   RooWorkspace ws;
   ws.factory("PROD::p1(Gaussian(x[-5, 5], -1.0, 1.5), Gaussian(y[-5, 5], 0.5, 2.0))");
   ws.factory("PROD::p2(Gaussian(x, 1.0, 2.5), Gaussian(y, -1.5, 1.0))");
   ws.factory("ASUM::model(c[0.3, 0, 1] * p1, p2)");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   auto &model = *ws.pdf("model");
   RooArgSet obs{x, y};
   RooDataSet data{"data", "", obs};
   double ref = 0.;
   for (double xVal : {-3., -0.5, 1., 4.}) {
      for (double yVal : {-4., -1., 0.5, 2.}) {
         x.setVal(xVal);
         y.setVal(yVal);
         data.add(obs);
         ref -= std::log(model.getVal(&obs));
      }
   }

   std::unique_ptr<RooAbsReal> nll{model.createNLL(data, RooFit::EvalBackend::Cpu())};
   EXPECT_NEAR(nll->getVal(), ref, 1.e-10 * ref);
}

namespace {

// Both wrappers compile their input without a normalization set. The product
// of these two Gaussians is a Gaussian with unit width after normalization.
class CachedProduct : public testing::Test {
protected:
   RooWorkspace ws;

   void SetUp() override
   {
      ws.import(RooConstVar{"width", "", std::sqrt(2.)});
      ASSERT_TRUE(ws.factory("PROD::product(Gaussian::g1(x[-12.5,12.5],mean[0,-2,2],width),"
                             "Gaussian::g2(x,mean,width))"));
      // Place all integer data points at bin centres.
      ws.var("x")->setBins(25 * 81, "cache");
   }

   void checkLikelihood(RooAbsPdf &model, double sigma)
   {
      auto &x = *ws.var("x");
      auto &mean = *ws.var("mean");
      RooArgSet obs{x};
      RooDataSet data{"data", "", obs};
      const std::array points{-2., -1., 0., 1., 3.};
      for (double value : points) {
         x.setVal(value);
         data.add(obs);
      }

      std::unique_ptr<RooAbsReal> nll{model.createNLL(data, RooFit::EvalBackend::Cpu())};
      auto evaluate = [&](double mu) {
         mean.setVal(mu);
         const double value = nll->getVal();
         double ref = 0.;
         for (double point : points) {
            x.setVal(point);
            ref -= std::log(model.getVal(&obs));
         }
         EXPECT_NEAR(value, ref, 1.e-8) << "mean = " << mu;
         return value;
      };

      // The Gaussian NLL curvature is independent of the FFT grid offset.
      const double left = evaluate(-1.);
      const double centre = evaluate(0.);
      const double right = evaluate(1.);
      EXPECT_NEAR(left - 2. * centre + right, points.size() / (sigma * sigma), 1.e-6);
   }
};

TEST_F(CachedProduct, RooCachedPdf)
{
   RooCachedPdf model{"model", "", *ws.pdf("product")};
   checkLikelihood(model, 1.);
}

TEST_F(CachedProduct, RooFFTConvPdf)
{
   ASSERT_TRUE(ws.factory("Gaussian::resolution(x,0.,1.)"));
   RooFFTConvPdf model{"model", "", *ws.var("x"), *ws.pdf("product"), *ws.pdf("resolution")};
   checkLikelihood(model, std::sqrt(2.));
}

} // namespace

// A RooProdPdf that just wraps a (extended) RooAddPdf must give the same result
// in a ranged fit as the bare RooAddPdf. In particular, the RooAddPdf yield must
// be reinterpreted with respect to the full range in both cases. This is the
// common workspace pattern of attaching constraint terms to a model via a
// RooProdPdf. Regression test for GitHub issue #16673.
TEST(RooProdPdf, RangedFitWrappingRooAddPdf)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(42);

   RooRealVar x("x", "x", 0, 100);
   x.setRange("LEFT", 0, 20);
   x.setRange("RIGHT", 60, 100);

   RooRealVar alphaGen("alpha", "alpha", -0.04, -0.1, -0.0);
   RooGenericPdf modelGen("model", "exp(alpha*x)", {x, alphaGen});
   std::unique_ptr<RooDataSet> data{modelGen.generate(x, 10000)};

   // A nuisance parameter with a Gaussian constraint. Its observable does not
   // know about the "LEFT"/"RIGHT" ranges, so the fit range must not be forced
   // onto the constraint pdf (otherwise the ranged normalization throws).
   RooRealVar theta("theta", "theta", 0, -5, 5);
   RooRealVar thetaGlob("thetaGlob", "thetaGlob", 0);
   RooRealVar thetaErr("thetaErr", "thetaErr", 1.0);
   RooGenericPdf constraint("constraint", "exp(-0.5*(theta-thetaGlob)^2/thetaErr^2)", {theta, thetaGlob, thetaErr});

   auto fitYield = [&](bool wrapInProd, bool withConstraint) {
      RooRealVar alpha("alpha", "alpha", -0.04, -0.1, -0.0);
      RooGenericPdf model("model", "exp(alpha*x)", {x, alpha});
      RooRealVar nBkg("Nbkg", "Nbkg", 10000, 0, 20000);
      RooAddPdf add("pdfadd", "", RooArgList{model}, RooArgList{nBkg});
      std::unique_ptr<RooAbsPdf> owned;
      RooAbsPdf *pdf = &add;
      if (wrapInProd) {
         RooArgList factors{add};
         if (withConstraint) {
            factors.add(constraint);
         }
         owned = std::make_unique<RooProdPdf>("pdfprod", "", factors);
         pdf = owned.get();
      }
      pdf->fitTo(*data, Range("LEFT,RIGHT"), PrintLevel(-1));
      return nBkg.getVal();
   };

   const double yieldAdd = fitYield(false, false);
   const double yieldProd = fitYield(true, false);
   const double yieldProdConstr = fitYield(true, true);

   // The yield must refer to the full range, i.e. be clearly larger than the
   // number of events actually inside the fit range.
   const double nInFitRange = std::unique_ptr<RooAbsData>{data->reduce(CutRange("LEFT,RIGHT"))}->sumEntries();
   EXPECT_GT(yieldAdd, 1.2 * nInFitRange);

   // Wrapping in a RooProdPdf (with or without a constraint term) must not
   // change the fitted yield.
   EXPECT_NEAR(yieldProd, yieldAdd, 1e-3 * yieldAdd);
   EXPECT_NEAR(yieldProdConstr, yieldAdd, 1e-3 * yieldAdd);
}
