// Tests for the RooProdPdf
// Authors: Stephan Hageboeck, CERN  02/2019
//          Jonas Rembser, CERN, June 2021

#include <RooAddPdf.h>
#include <RooArgList.h>
#include <RooArgSet.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooDataSet.h>
#include <RooExtendPdf.h>
#include <RooExponential.h>
#include <RooFormulaVar.h>
#include <RooFitResult.h>
#include <RooGenericPdf.h>
#include <RooPolynomial.h>
#include <RooProdPdf.h>
#include <RooRealVar.h>
#include <RooUniform.h>
#include <RooWorkspace.h>
#include <RooHelpers.h>
#include <RooMinimizer.h>
#include <RooRandom.h>
#include <TMemFile.h>

#include <Math/PdfFuncMathCore.h>

#include "gtest_wrapper.h"

#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>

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

TEST(RooProdPdf, BridgingFactor)
{
   RooWorkspace ws;
   ws.factory("Uniform::u({x[0,1]})");
   ws.factory("Uniform::v({y[0,1]})");
   ws.factory("EXPR::h('1+x+y',x,y)");
   ws.factory("PROD::first(h,u,v)");
   ws.factory("PROD::last(u,v,h)");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   for (auto *v : {&x, &y}) {
      v->setRange("A", 0., 0.5);
      v->setRange("B", 0.5, 1.);
      v->setVal(0.2);
   }
   RooArgSet obs{x, y};
   for (auto name : {"first", "last"}) {
      auto &pdf = *ws.pdf(name);
      // The integral of 1+x+y is two on the square, one on the diagonal boxes.
      EXPECT_NEAR(pdf.getVal(obs), 0.7, 1.e-7);
      pdf.setNormRange("A,B");
      EXPECT_NEAR(pdf.getVal(obs), 1.4, 1.e-7);
      std::unique_ptr<RooAbsReal> projection{pdf.createIntegral(x, RooFit::NormSet(obs), RooFit::Range("A"))};
      EXPECT_NEAR(projection->getVal(), 0.725, 1.e-7);
   }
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

TEST(RooProdPdf, ChangeExistingBounds)
{
   RooRealVar x("x", "", 0.1, 0., 1.);
   RooRealVar y("y", "", 0.3, 0., 1.);
   RooArgSet obs{x, y};
   RooUniform u("u", "", x), v("v", "", y);
   RooProdPdf pdf("pdf", "", {u, v});
   y.setRange("A", 0., 1.);
   x.setRange("A", 0., 0.5);
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, RooFit::NormSet(obs))};
   for (double width : {0.5, 0.25, 0.5}) {
      x.setRange("A", 0., width);
      EXPECT_DOUBLE_EQ(pdf.getVal(obs), 1. / width);
      EXPECT_DOUBLE_EQ(full->getVal(), 1. / width);
   }
}

TEST(RooProdPdf, ChangeProductNormRange)
{
   RooWorkspace ws;
   ws.factory("PROD::flat(Uniform({x[0,4]}), Uniform({y[0,4]}))");
   auto &pdf = *ws.pdf("flat");
   RooArgSet obs{*ws.var("x"), *ws.var("y")};
   for (auto *var : {ws.var("x"), ws.var("y")}) {
      var->setRange("low", 0., 1.);
      var->setRange("high", 2., 4.);
      var->setVal(0.5);
   }

   std::unique_ptr<RooAbsReal> low{pdf.createIntegral(obs, RooFit::NormSet(obs), RooFit::Range("low"))};
   EXPECT_DOUBLE_EQ(low->getVal(), 1. / 16.);
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 1. / 16.);
   pdf.setNormRange("low,high");
   EXPECT_DOUBLE_EQ(low->getVal(), 1. / 5.);
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 1. / 5.);
   RooArgSet otherObs{obs};
   EXPECT_DOUBLE_EQ(pdf.getVal(otherObs), 1. / 5.);
   pdf.setNormRange(nullptr);
   EXPECT_DOUBLE_EQ(low->getVal(), 1. / 16.);
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 1. / 16.);
}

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
   std::unique_ptr<RooAbsReal> full{flat.createIntegral(obs, obs)};
   EXPECT_DOUBLE_EQ(full->getVal(), 16. / area);
   for (double offset : {0., 2.}) {
      x.setVal(offset + 0.25);
      y.setVal(offset + 0.75);
      EXPECT_DOUBLE_EQ(flat.getVal(obs), 1. / area);
      EXPECT_DOUBLE_EQ(linear.getVal(obs), (1. + x.getVal()) * (1. + y.getVal()) / norm);
   }
}

TEST(RooProdPdf, ChangeConditionalReferenceRange)
{
   using namespace RooFit;
   RooWorkspace ws;
   ws.factory("Polynomial::fx(x[0,1],{expr::slope('k*y',k[0.4,0,1],y[0,1])})");
   ws.factory("Uniform::gy({y})");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   for (auto *v : {&x, &y}) {
      v->setRange("A", 0., 0.5);
      v->setRange("B", 0.5, 1.);
      v->setVal(0.2);
   }
   x.setRange("ref", 0., 0.3);
   RooArgSet obs{x, y};
   RooProdPdf pdf("pdf", "", {*ws.pdf("gy")}, Conditional(*ws.pdf("fx"), x));
   pdf.setNormRange("A,B");
   std::unique_ptr<RooAbsReal> projection{pdf.createIntegral(x, NormSet(obs), Range("A"))};
   const double original = pdf.getVal(obs);
   const double originalProjection = projection->getVal();
   pdf.fixRefRange("ref");
   RooProdPdf fresh("fresh", "", {*ws.pdf("gy")}, Conditional(*ws.pdf("fx"), x));
   fresh.setNormRange("A,B");
   fresh.fixRefRange("ref");
   std::unique_ptr<RooAbsReal> expected{fresh.createIntegral(x, NormSet(obs), Range("A"))};
   ASSERT_GT(std::abs(fresh.getVal(obs) - original), 0.01);
   EXPECT_NEAR(pdf.getVal(obs), fresh.getVal(obs), 1.e-8);
   EXPECT_NEAR(projection->getVal(), expected->getVal(), 1.e-8);
   pdf.fixRefRange(nullptr);
   EXPECT_NEAR(projection->getVal(), originalProjection, 1.e-8);
}

TEST(RooProdPdf, JointMixtureNormalization)
{
   RooRealVar x("x", "", 0.1, 0., 1.);
   RooArgSet obs{x};
   RooConstVar one("one", "", 1.), half("half", "", 0.5);
   RooUniform u("u", "", x);
   RooPolynomial p("p", "", x, {one});
   RooAddPdf mix("mix", "", {u, p}, {half});
   RooProdPdf pdf("pdf", "", {mix, u});
   x.setRange("A", 0., 0.5);
   RooDataSet data("data", "", obs);
   data.add(obs);
   // Each component of the mixture is normalized on [0,1] before selection.
   const double expected = (1. + 1.1 / 1.5) / (0.5 + 0.625 / 1.5);
   RooHelpers::HijackMessageStream warnings(RooFit::WARNING, RooFit::Eval);
   pdf.setNormRange("A");
   EXPECT_NEAR(pdf.getVal(obs), expected, 1.e-9);
   pdf.setNormRange(nullptr);
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, RooFit::Range("A"), RooFit::EvalBackend::Cpu())};
   EXPECT_NEAR(nll->getVal(), -std::log(expected), 1.e-9);
   EXPECT_EQ(warnings.str().find("without a defined normalization set"), std::string::npos) << warnings.str();
}

TEST(RooProdPdf, ConditionalMultiRange)
{
   using namespace RooFit;
   for (bool explicitReference : {false, true}) {
      SCOPED_TRACE(explicitReference);
      RooWorkspace ws;
      // After normalization on [0,4], p(x|y) = (1 + k*y*(x-2))/4.
      ws.factory("Polynomial::gx(x[0,4],{expr::slope('k*y/(1-2*k*y)',k[0.05,-0.1,0.1],y[0,4])})");
      ws.factory("Uniform::gy({y})");
      auto &x = *ws.var("x");
      auto &y = *ws.var("y");
      RooArgSet obs{x, y};
      for (auto v : {&x, &y}) {
         v->setRange("low", 0., 1.);
         v->setRange("high", 2., 4.);
         v->setRange("full", 0., 4.);
      }
      RooProdPdf pdf("pdf", "", {*ws.pdf("gy")}, Conditional(*ws.pdf("gx"), x));
      if (explicitReference)
         pdf.fixRefRange("full");

      RooDataSet data("data", "", obs);
      for (double v : {0.25, 0.75, 2.25, 3.75}) {
         x.setVal(v);
         y.setVal(v);
         data.add(obs);
      }
      std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, Range("low,high"), EvalBackend::Cpu())};
      pdf.setNormRange("low,high");
      std::unique_ptr<RooAbsReal> lowX{pdf.createIntegral(x, NormSet(obs), Range("low"))};
      for (double k : {0.05, -0.08, 0.}) {
         ws.var("k")->setVal(k);
         // Integrating 1 + k*y*(x-2) gives 1 - 3*k/4 and 4 + 12*k.
         double norm = 5. + 11.25 * k;
         double expectedNll = 0.;
         for (double v : {0.25, 0.75, 2.25, 3.75}) {
            x.setVal(v);
            y.setVal(v);
            double expected = (1. + k * v * (v - 2.)) / norm;
            EXPECT_NEAR(pdf.getVal(obs), expected, 1.e-7);
            EXPECT_NEAR(lowX->getVal(), (1. - 1.5 * k * v) / norm, 1.e-7);
            expectedNll -= std::log(expected);
         }
         EXPECT_NEAR(nll->getVal(), expectedNll, 1.e-6);
      }
   }
}

TEST(RooProdPdf, ChangeRangeWithFixedMixture)
{
   RooWorkspace ws;
   ws.factory("Polynomial::p(x[0,2], {1.0})");
   ws.factory("Uniform::q({x})");
   ws.factory("SUM::mix(0.5 * p, q)");
   ws.factory("PROD::pdf(mix, Uniform({y[0,2]}))");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   auto &pdf = *ws.pdf("pdf");
   static_cast<RooAddPdf &>(*ws.pdf("mix")).fixCoefNormalization({x});
   RooArgSet obs{x, y};
   x.setRange("A", 0., 2.);
   y.setRange("A", 0., 1.);
   x.setRange("B", 0., 1.);
   y.setRange("B", 1., 2.);
   x.setVal(0.5);
   y.setVal(0.5);

   // The equal mixture is proportional to 3+x. Its integrals over A and B
   // are 8 and 3.5 in these units, even though their x projections overlap.
   EXPECT_NEAR(pdf.getVal(obs), 3.5 / 16., 1.e-10);
   for (auto range : {"A,B", "B,A"}) {
      pdf.setNormRange(range);
      EXPECT_NEAR(pdf.getVal(obs), 3.5 / 11.5, 1.e-10);
      std::unique_ptr<RooAbsReal> partial{pdf.createIntegral(x, obs, "B")};
      EXPECT_NEAR(partial->getVal(), 3.5 / 11.5, 1.e-10);
   }
   pdf.setNormRange(nullptr);
   EXPECT_NEAR(pdf.getVal(obs), 3.5 / 16., 1.e-10);
}

TEST(RooProdPdf, RangeProjectionsWithFloatingSlope)
{
   RooWorkspace ws;
   ws.factory("Polynomial::px(x[0,2], {z[0,2]})");
   ws.factory("Uniform::py({y[0,2]})");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   auto &z = *ws.var("z");
   RooProdPdf pdf("pdf", "", RooArgSet{*ws.pdf("px"), *ws.pdf("py")});
   RooArgSet obs{x, y};
   x.setRange("A", 0., 2.);
   y.setRange("A", 0., 1.);
   x.setRange("B", 0., 1.);
   y.setRange("B", 1., 2.);
   pdf.setNormRange("A,B");
   x.setVal(0.5);
   y.setVal(1.5);
   for (double slope : {0.5, 1.5}) {
      z.setVal(slope);
      EXPECT_DOUBLE_EQ(pdf.getVal(obs), (1. + 0.5 * slope) / (3. + 2.5 * slope));
   }
}

TEST(RooProdPdf, ChangeServerNormSetForProdPdfInAddPdf)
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

   std::unique_ptr<RooAbsReal> nll1{ws.pdf("full_model")->createNLL(data)};
   double refVal = -std::log(ROOT::Math::gaussian_pdf(10, 0.2, 10)) + (10. - 5 * std::log(10.));
   double nll1Val = nll1->getVal();
   EXPECT_FLOAT_EQ(nll1Val, refVal);
}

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

TEST(RooProdPdf, ReviveRawIntegral)
{
   RooWorkspace ws;
   ws.factory("PROD::pdf(Polynomial(x[0,4],{a[1,0,3]}),Uniform({y[0,4]}))");
   auto &x = *ws.var("x");
   x.setRange("A", 0., 1.);
   x.setRange("B", 2., 4.);
   auto &pdf = *ws.pdf("pdf");
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(x)};
   // Integral of 1 + a*x over [0,4] is 4 + 8*a.
   EXPECT_DOUBLE_EQ(integral->getVal(), 12.);
   pdf.setNormRange("A,B");
   pdf.setNormRange(nullptr);
   ws.var("a")->setVal(2.);
   EXPECT_DOUBLE_EQ(integral->getVal(), 20.);
}

TEST(RooProdPdf, MovingConditionalProjection)
{
   using namespace RooFit;
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .25, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   RooUniform u("u", "", x);
   RooArgSet axes{x};
   x.setRange("T", zero, y);
   y.setRange("T", 0., .75);
   x.setRange("C", .5, 1.);
   for (double initial : {.25, .75}) {
      y.setVal(initial);
      y.setRange("C", .75, 1.);
      RooProdPdf touching("touching", "", RooArgSet{}, Conditional(u, y, true));
      touching.setNormRange("T,C");
      // Both boxes can be active at .75. Their moving intersection is unsupported.
      EXPECT_THROW(touching.getVal(axes), std::invalid_argument);
      y.setRange("C", .8, 1.);
      RooProdPdf gap("gap", "", RooArgSet{}, Conditional(u, y, true));
      gap.setNormRange("T,C");
      for (double v : {initial, .25, .75, .9}) {
         y.setVal(v);
         x.setVal(v > .75 ? .7 : .1);
         EXPECT_NEAR(gap.getVal(axes), v > .75 ? 2. : 1. / v, 1.e-10);
      }
   }
}

TEST(RooProdPdf, LiveConditionalReference)
{
   using namespace RooFit;
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .3, 0., 1.), k("k", "", .5, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   x.setRange("A", 0., .25);
   x.setRange("B", zero, k);
   RooPolynomial f("f", "", x, {y});
   RooUniform v("v", "", y);
   RooProdPdf pdf("pdf", "", {v}, Conditional(f, x));
   pdf.fixRefRange("B");
   pdf.setNormRange("A");
   RooArgSet obs{x, y};
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(y, NormSet(obs))};
   // Evaluate the density without refreshing the retained integral.
   for (double width : {.4, .8, .2}) {
      k.setVal(width);
      double i0 = std::log1p(width / 2.) * 2. / width, i1 = (1. - i0) * 2. / width;
      double density = 1.03 / ((1. + .15 * width) * (.25 * i0 + .03125 * i1));
      EXPECT_NEAR(pdf.getVal(obs), density, 1.e-7);
   }
   for (double width : {.5, .9, .2}) {
      k.setVal(width);
      // Integrals of 1 and y divided by 1 + width*y/2 on the unit interval.
      double i0 = std::log1p(width / 2.) * 2. / width, i1 = (1. - i0) * 2. / width;
      double expected = (i0 + .1 * i1) / (.25 * i0 + .03125 * i1);
      EXPECT_NEAR(part->getVal(), expected, 1.e-7);
   }
}

TEST(RooProdPdf, MovingBoxDisjointness)
{
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .25, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   x.setRange("T", zero, y);
   y.setRange("T", 0., 1.);
   x.setRange("C", .5, 1.);
   y.setRange("C", 0., 1.);
   RooUniform u("u", "", x), v("v", "", y);
   RooArgSet obs{x, y};
   for (double initial : {.25, .75}) {
      y.setVal(initial);
      RooProdPdf pdf("pdf", "", {u, v});
      pdf.setNormRange("T,C");
      EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
   }
   // A fixed separating y interval proves disjointness even though x moves.
   y.setRange("T", 0., .5);
   y.setRange("C", .5, 1.);
   RooProdPdf separated("separated", "", {u, v});
   separated.setNormRange("T,C");
   EXPECT_NEAR(separated.getVal(obs), 1. / (.125 + .25), 1.e-8);
}

TEST(RooProdPdf, ParameterRangeIsNotSelection)
{
   using namespace RooFit;
   RooRealVar x("x", "", .2, 0., 1.), slope("slope", "", .25, 0., 1.);
   RooArgSet axes{x};
   x.setRange("A", 0., .4);
   x.setRange("B", .6, 1.);
   slope.setRange("A", 0., .5);
   slope.setRange("B", .5, 1.);
   RooPolynomial f("f", "", x, {slope});
   RooProdPdf pdf("pdf", "", RooArgList{f});
   RooDataSet data("data", "", axes);
   data.add(axes);
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, Range("A,B"), EvalBackend::Cpu())};
   pdf.setNormRange("A,B");
   for (double s : {.25, .5, .75}) {
      slope.setVal(s);
      double density = (1. + .2 * s) / (.8 + .4 * s);
      EXPECT_NEAR(pdf.getVal(axes), density, 1.e-10);
      EXPECT_NEAR(nll->getVal(), -std::log(density), 1.e-10);
   }
}

TEST(RooProdPdf, ConditionalBoundDependsOnIntegrationAxis)
{
   using namespace RooFit;
   RooRealVar x("x", "", .4, 0., 1.), y("y", "", .25, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   x.setRange("C", 0., .5);
   x.setRange("D", .5, 1.);
   y.setRange("C", zero, x);
   y.setRange("D", .75, 1.);
   RooPolynomial f("f", "", x, {y});
   RooProdPdf pdf("pdf", "", RooArgSet{}, Conditional(f, x));
   pdf.setNormRange("C,D");
   RooArgSet obs{x, y};
   // At y=.25 only [.25,.5] contributes, not the entire first interval.
   EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
   pdf.setNormRange("C");
   EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
}

TEST(RooProdPdf, LateConditionalRanges)
{
   using namespace RooFit;
   RooRealVar x("x", "", .2, 0., 1.), y("y", "", .25, 0., 1.);
   RooArgSet axes{x};
   x.setRange("C", 0., .4);
   x.setRange("D", .6, 1.);
   RooPolynomial f("f", "", x, {y});
   RooProdPdf pdf("pdf", "", RooArgSet{}, Conditional(f, y, true));
   pdf.setNormRange("C,D");
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(axes, NormSet(axes), Range("C"))};
   EXPECT_NEAR(pdf.getVal(axes), 1.05 / .9, 1.e-10);
   EXPECT_NEAR(part->getVal(), .42 / .9, 1.e-10);
   y.setRange("C", 0., .5);
   y.setRange("D", .5, 1.);
   EXPECT_NEAR(pdf.getVal(axes), 2.5, 1.e-10);
   EXPECT_NEAR(part->getVal(), 1., 1.e-10);
   y.setVal(.75);
   EXPECT_NEAR(part->getVal(), 0., 1.e-10);
}

TEST(RooProdPdf, ConditionalRectangleUnion)
{
   using namespace RooFit;
   RooRealVar x("x", "", .5, 0., 1.), z("z", "", .5, 0., 1.), y("y", "", .5, 0., 1.);
   RooArgSet axes{x, z}, accepted;
   for (auto *axis : {&x, &z}) {
      axis->setRange("A", 0., .75);
      axis->setRange("B", .25, 1.);
   }
   y.setRange("A", 0., .5);
   y.setRange("B", .5, 1.);
   auto xRanges = x.getBinningNames();
   auto zRanges = z.getBinningNames();
   RooPolynomial f("f", "", x, {y});
   RooUniform u("u", "", z);
   RooProdPdf pdf("pdf", "", {u}, Conditional(f, y, true));
   pdf.setNormRange("A,B");
   // Integrate 1 + x/2 on two squares, subtracting the shared square.
   const double mass = .75 * (.890625 + .984375) - .5 * .625;
   EXPECT_NEAR(pdf.getVal(axes), 1.25 / mass, 1.e-10);
   int code = pdf.getAnalyticalIntegralWN(axes, accepted, &axes);
   ASSERT_NE(code, 0);
   EXPECT_TRUE(accepted.equals(axes));
   EXPECT_NEAR(pdf.analyticalIntegralWN(code, &axes), 1.25 / mass, 1.e-10);
   EXPECT_EQ(x.getBinningNames(), xRanges);
   EXPECT_EQ(z.getBinningNames(), zRanges);
}

TEST(RooProdPdf, ConditionalSelectionMutation)
{
   using namespace RooFit;
   RooRealVar x("x", "", .5, 0., 1.), y("y", "", .4, 0., 1.);
   RooArgSet axes{x};
   RooPolynomial f("f", "", x, {y});
   x.setRange("A", 0., .75);
   x.setRange("B", .25, 1.);
   y.setRange("A", 0., .5);
   y.setRange("B", .5, 1.);
   RooProdPdf pdf("pdf", "", RooArgSet{}, Conditional(f, y, true));
   pdf.setNormRange("A,B");
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(x, NormSet(axes), Range("A"))};
   EXPECT_NEAR(pdf.getVal(axes), 1.2 / .8625, 1.e-10);
   EXPECT_NEAR(part->getVal(), 1., 1.e-10);
   y.setRange("A", 0., .3);
   y.setRange("B", .3, 1.);
   EXPECT_NEAR(pdf.getVal(axes), 1.28, 1.e-10);
   EXPECT_NEAR(part->getVal(), 0., 1.e-10);
}

TEST(RooProdPdf, CategorySelectionMutation)
{
   RooRealVar x("x", "", .4, 0., 1.);
   RooCategory c("c", "");
   c.defineType("left", 0);
   c.defineType("right", 1);
   c.setIndex(0);
   c.setRange("A", "left");
   c.setRange("B", "right");
   x.setRange("A", 0., .5);
   x.setRange("B", .25, 1.);
   RooUniform u("u", "", x);
   RooGenericPdf w("w", "1+@0", {c});
   RooArgSet obs{x, c};
   RooProdPdf pdf("pdf", "", {u, w});
   pdf.setNormRange("A,B");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, RooFit::NormSet(obs))};
   EXPECT_NEAR(pdf.getVal(obs), .5, 1.e-10);
   EXPECT_NEAR(full->getVal(), 1.5, 1.e-10);
   c.setRange("A", "right");
   c.setRange("B", "left");
   EXPECT_NEAR(pdf.getVal(obs), 1. / 1.75, 1.e-10);
   EXPECT_NEAR(full->getVal(), 3. / 1.75, 1.e-10);
}

TEST(RooProdPdf, PartialIntegralNormalizationBounds)
{
   RooRealVar x("x", "", 0.1, 0., 1.), y("y", "", 0.4, 0., 1.), k("k", "", 0.5, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   RooUniform u("u", "", x), v("v", "", y);
   RooProdPdf pdf("pdf", "", {u, v});
   RooArgSet obs{x, y};
   x.setRange("A", 0., 0.5);
   y.setRange("A", 0., 0.5);
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(y, RooFit::NormSet(obs))};
   for (bool moving : {false, true}) {
      if (moving)
         x.setRange("A", zero, k);
      for (double upper : {0.5, 0.25, 0.75}) {
         if (moving)
            k.setVal(upper);
         else
            x.setRange("A", 0., upper);
         EXPECT_NEAR(part->getVal(), 2. / upper, 1.e-10);
      }
   }
}

TEST(RooProdPdf, MixedRangeParameters)
{
   RooWorkspace ws;
   ws.factory("PROD::pdf(Uniform({x[0.1,0,1]}),Uniform({y[0.4,0,1]}))");
   auto &bound = *ws.factory("expr::bound('k*y',k[0.8,0,1],y)");
   RooConstVar zero("zero", "", 0.);
   auto &pdf = *ws.pdf("pdf");
   RooArgSet obs{*ws.var("x"), *ws.var("y")};
   ws.var("x")->setRange("A", zero, static_cast<RooAbsReal &>(bound));
   ws.var("y")->setRange("A", 0., 1.);
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, RooFit::NormSet(obs))};
   std::unique_ptr<RooAbsReal> copy{static_cast<RooAbsReal *>(full->Clone())};
   for (double k : {0.8, 0.5, 0.25, 0.6}) {
      ws.var("k")->setVal(k);
      EXPECT_NEAR(full->getVal(), 2. / k, 1.e-8);
      EXPECT_NEAR(copy->getVal(), 2. / k, 1.e-8);
      EXPECT_NEAR(pdf.getVal(obs), 2. / k, 1.e-8);
   }
   // Restore the product, not an integration code from its transient cache.
   TMemFile file("range.root", "RECREATE");
   file.WriteObject(&ws, "ws");
   std::unique_ptr<RooWorkspace> restored{file.Get<RooWorkspace>("ws")};
   ASSERT_TRUE(restored);
   // RooRealVar's non-shared parameterized binnings are transient.
   restored->var("x")->setRange("A", zero, *restored->function("bound"));
   RooArgSet axes{*restored->var("x"), *restored->var("y")};
   std::unique_ptr<RooAbsReal> integral{restored->pdf("pdf")->createIntegral(axes, RooFit::NormSet(axes))};
   for (double k : {0.5, 0.8}) {
      restored->var("k")->setVal(k);
      EXPECT_NEAR(integral->getVal(), 2. / k, 1.e-8);
   }
}

TEST(RooProdPdf, SelectionAfterFactorRemoval)
{
   using namespace RooFit;
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .3, 0., 1.), z("z", "", .7, 0., 1.);
   RooUniform u("u", "", x), v("v", "", y), w("w", "", z);
   RooArgSet obs{x, y, z};
   y.setRange("A", 0., .5);
   y.setRange("B", .5, 1.);
   z.setRange("A", 0., .6);
   z.setRange("B", .6, 1.);
   RooProdPdf plain("plain", "", {w}, Conditional(u, y, true));
   RooProdPdf selected("selected", "", {v}, Conditional(w, y, true), Conditional(u, y, true));
   plain.removePdfs(RooArgSet{u});
   selected.removePdfs(RooArgSet{v, u});
   EXPECT_FALSE(plain.dependsOnValue(y));
   EXPECT_TRUE(selected.dependsOnValue(y));
   plain.setNormRange("A,B");
   selected.setNormRange("A,B");
   for (double value : {.3, .7}) {
      y.setVal(value);
      EXPECT_NEAR(plain.getVal(obs), 1., 1.e-12);
      EXPECT_NEAR(selected.getVal(obs), 1. / (value < .5 ? .6 : .4), 1.e-12);
   }
}

TEST(RooProdPdf, RetainedNamedIntegral)
{
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .3, 0., 1.), k("k", "", .5, 0., 1.), z("z", "", .7, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   RooUniform u("u", "", x), v("v", "", y);
   RooArgSet obs{x, y};
   RooProdPdf pdf("pdf", "", {u, v});
   x.setRange("A", zero, k);
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(obs, RooFit::NormSet(obs), RooFit::Range("A"))};
   EXPECT_DOUBLE_EQ(part->getVal(), .5);
   x.setRange("A", zero, z);
   EXPECT_DOUBLE_EQ(part->getVal(), .7);
   z.setVal(.8);
   EXPECT_DOUBLE_EQ(part->getVal(), .8);
   x.setRange("A", 0., .4);
   EXPECT_DOUBLE_EQ(part->getVal(), .4);
}

TEST(RooProdPdf, ReplaceBoundServer)
{
   RooRealVar x("x", "", 0.1, 0., 1.), y("y", "", 0.4, 0., 1.), k("k", "", 0.5, 0., 1.);
   auto old = std::make_unique<RooRealVar>("old", "", 0.8, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   RooArgSet obs{x, y};
   RooUniform u("u", "", x), v("v", "", y);
   x.setRange("A", zero, *old);
   y.setRange("A", 0., 1.);
   RooProdPdf pdf("pdf", "", {u, v});
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, RooFit::NormSet(obs))};
   EXPECT_DOUBLE_EQ(full->getVal(), 1.25);
   x.setRange("A", zero, k);
   EXPECT_DOUBLE_EQ(full->getVal(), 2.);
   EXPECT_FALSE(full->dependsOnValue(*old));
   EXPECT_TRUE(full->dependsOnValue(k));
   old.reset();
   EXPECT_FALSE(full->getAttribute("ServerDied"));
   k.setVal(0.25);
   EXPECT_DOUBLE_EQ(full->getVal(), 4.);
}

TEST(RooProdPdf, MovingNormalizationBounds)
{
   using namespace RooFit;
   RooRealVar x("x", "", 0.1, 0., 1.), y("y", "", 0.4, 0., 1.), z("z", "", 0.8, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   RooArgSet obs{x, y};
   RooUniform u("u", "", x), v("v", "", y);
   x.setRange("A", zero, z);
   y.setRange("A", 0., 1.);
   RooProdPdf pdf("pdf", "", {u, v});
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, NormSet(obs))};
   for (double width : {0.8, 0.5, 0.25}) {
      z.setVal(width);
      EXPECT_DOUBLE_EQ(pdf.getVal(obs), 1. / width);
      EXPECT_DOUBLE_EQ(full->getVal(), 1. / width);
   }
   x.setRange("B", 0., 0.25);
   y.setRange("B", 0., 1.);
   pdf.setNormRange("B");
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 4.);
   EXPECT_DOUBLE_EQ(full->getVal(), 4.);
   x.setRange("B", zero, y);
   EXPECT_NEAR(pdf.getVal(obs), 2., 1.e-9);
   EXPECT_NEAR(full->getVal(), 2., 1.e-9);

   RooRealVar limit("limit", "", 0.5, 0., 1.);
   x.setRange("C", zero, limit);
   y.setRange("C", 0., 1.);
   pdf.setNormRange("C");
   EXPECT_DOUBLE_EQ(full->getVal(), 2.);
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 2.);
   limit.setVal(0.25);
   EXPECT_DOUBLE_EQ(full->getVal(), 4.);
   EXPECT_DOUBLE_EQ(pdf.getVal(obs), 4.);
}

TEST(RooProdPdf, OverlapAfterRangeChange)
{
   RooRealVar x("x", "", 0.1, 0., 1.), y("y", "", 0.4, 0., 1.);
   RooArgSet obs{x, y};
   RooUniform u("u", "", x), v("v", "", y);
   x.setRange("A", 0., 0.5);
   x.setRange("B", 0.6, 1.);
   for (auto *range : {"A", "B"})
      y.setRange(range, 0., 1.);
   RooProdPdf pdf("pdf", "", {u, v});
   pdf.setNormRange("A,B");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(obs, RooFit::NormSet(obs))};
   EXPECT_NEAR(pdf.getVal(obs), 1. / 0.9, 1.e-10);
   EXPECT_NEAR(full->getVal(), 1. / 0.9, 1.e-10);
   x.setRange("A", 0., 0.8);
   EXPECT_THROW(full->getVal(), std::invalid_argument);
   EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
   x.setRange("A", 0., 0.2);
   EXPECT_NEAR(pdf.getVal(obs), 1. / 0.6, 1.e-10);
   EXPECT_NEAR(full->getVal(), 1. / 0.6, 1.e-10);
}

TEST(RooProdPdf, JointConditionalReferenceOrder)
{
   using namespace RooFit;
   RooWorkspace ws;
   ws.factory("Polynomial::f(x[0.25,0,1],{y[0.4,0,1]})");
   ws.factory("Polynomial::g(x,{expr::slope('2*@0',y)})");
   ws.factory("Uniform::marginal({y})");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   x.setRange("ref", 0., 0.5);
   for (auto *v : {&x, &y})
      v->setRange("full", 0., 1.);
   RooArgSet obs{x, y};
   auto &f = *ws.pdf("f");
   auto &g = *ws.pdf("g");
   // The reference integral is that of (1+x*y)(1+2*x*y), not of the first factor.
   double norm = 0.;
   for (int i = 0; i < 10000; ++i) {
      double t = (i + 0.5) / 10000.;
      norm += (1. + 1.5 * t + 2. * t * t / 3.) / (0.5 + 0.375 * t + t * t / 12.);
   }
   norm /= 10000.;
   for (bool reverse : {false, true}) {
      RooProdPdf pdf("pdf", "", {*ws.pdf("marginal")}, Conditional(reverse ? g : f, x),
                     Conditional(reverse ? f : g, x));
      pdf.fixRefRange("ref");
      for (bool named : {false, true}) {
         pdf.setNormRange(named ? "full" : nullptr);
         for (double t : {0.1, 0.4, 0.8}) {
            y.setVal(t);
            const double expected = (1. + 0.25 * t) * (1. + 0.5 * t) / (0.5 + 0.375 * t + t * t / 12.) / norm;
            EXPECT_NEAR(pdf.getVal(obs), expected, 1.e-7);
         }
      }
   }
}

TEST(RooProdPdf, ConditionalProjectionWithoutMarginal)
{
   using namespace RooFit;
   for (double start : {0.1, 0.5, 0.9}) {
      RooRealVar x("x", "", 0.25, 0., 1.);
      RooRealVar y("y", "", start, 0., 1.);
      x.setRange("A", 0., 1.);
      y.setRange("A", 0., 1.);
      RooPolynomial f("f", "", x, {y});
      RooProdPdf pdf("pdf", "", RooArgSet{}, Conditional(f, x));
      RooArgSet obs{x, y};
      pdf.setNormRange("A");
      // Integrate (1+y/4)/(1+y/2), not just its numerator.
      std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(y, NormSet(obs))};
      EXPECT_NEAR(integral->getVal(), 0.5 + std::log(1.5), 1.e-8);
   }
}

TEST(RooProdPdf, ParameterizedBox)
{
   RooRealVar x("x", "", 0.125, 0., 1.);
   RooRealVar y("y", "", 0.25, 0., 1.);
   RooConstVar zero("zero", "", 0.);
   x.setRange("A", zero, y);
   y.setRange("A", 0., 1.);
   RooUniform u("u", "", x);
   RooUniform v("v", "", y);
   RooProdPdf pdf("pdf", "", {u, v});
   RooArgSet obs{x, y};
   pdf.setNormRange("A");
   for (double value : {0.25, 0.75}) {
      y.setVal(value);
      EXPECT_NEAR(pdf.getVal(obs), 2., 1.e-9); // area of x < y is 1/2
   }
}

TEST(RooProdPdf, DisjointCategoryBoxes)
{
   RooRealVar x("x", "", 0.25, 0., 1.);
   RooCategory c("c", "");
   c.defineType("left", 0);
   c.defineType("right", 1);
   c.setRange("A", "left");
   c.setRange("B", "right");
   c.setRange("C", "left,right");
   for (auto name : {"A", "B", "C"})
      x.setRange(name, 0., 1.);
   RooUniform u("u", "", x);
   RooGenericPdf v("v", "1+@0", {c});
   RooProdPdf pdf("pdf", "", {u, v});
   RooArgSet obs{x, c};
   pdf.setNormRange("A,B");
   for (int state : {0, 1}) {
      c.setIndex(state);
      EXPECT_NEAR(pdf.getVal(obs), (1. + state) / 3., 1.e-9);
   }
   pdf.setNormRange("A,C");
   EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
   // A missing category range leaves all states selected.
   x.setRange("D", 0.25, 0.75);
   pdf.setNormRange("A,D");
   EXPECT_THROW(pdf.getVal(obs), std::invalid_argument);
}

TEST(RooProdPdf, NestedJointIntegral)
{
   using namespace RooFit;
   RooWorkspace ws;
   ws.factory("Polynomial::u(x[0,1],{1.0})");
   ws.factory("Polynomial::v(x,{s[0,0,3]})");
   ws.factory("Uniform::g({y[0,1]})");
   ws.factory("PROD::nested(PROD::inner(u,v),g)");
   ws.factory("PROD::flat(u,v,g)");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   for (auto *v : {&x, &y}) {
      v->setRange("A", 0., 0.5);
      v->setRange("B", 0.5, 1.);
      v->setVal(0.25);
   }
   RooArgSet obs{x, y};
   RooDataSet data("data", "", obs);
   data.add(obs);
   for (auto name : {"flat", "nested"}) {
      auto &pdf = *ws.pdf(name);
      std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, Range("A,B"), EvalBackend::Cpu())};
      pdf.setNormRange("A,B");
      for (double s : {0., 2., 0.5}) {
         ws.var("s")->setVal(s);
         // Half of y is accepted at every x. Integrate (1+x)(1+s*x) once.
         double norm = 0.5 * (1. + (1. + s) / 2. + s / 3.);
         double density = 1.25 * (1. + s / 4.) / norm;
         EXPECT_NEAR(pdf.getVal(obs), density, 1.e-7);
         EXPECT_NEAR(nll->getVal(), -std::log(density), 1.e-7);
      }
   }
}

TEST(RooProdPdf, SingleRangeJointIntegral)
{
   RooRealVar x("x", "", 0., 4.);
   x.setRange("A", 0., 1.);
   RooUniform u("u", "", x);
   RooUniform v("v", "", x);
   RooProdPdf pdf("pdf", "", {u, v});
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> full{pdf.createIntegral(x, RooFit::NormSet(x))};
   std::unique_ptr<RooAbsReal> selected{pdf.createIntegral(x, RooFit::NormSet(x), RooFit::Range("A"))};
   EXPECT_NEAR(full->getVal(), 4., 1.e-9);
   EXPECT_NEAR(selected->getVal(), 1., 1.e-9);
}

TEST(RooProdPdf, MovingLimitOutsideNormalizationSet)
{
   RooWorkspace w;
   w.factory("PROD::p(Gaussian::gx(x[0,10],4,2),Gaussian::gy(y[0,10],6,1.5))");
   auto &x = *w.var("x");
   auto &y = *w.var("y");
   RooRealVar hi{"hi", "", 5., 1., 10.};
   x.setRange("R", RooFit::RooConst(2.), hi);
   y.setVal(5.5);
   RooArgSet norm{y};
   std::unique_ptr<RooAbsReal> integral{w.pdf("p")->createIntegral(x, RooFit::NormSet(norm), RooFit::Range("R"))};
   // Only the y factor is normalized. Integration over x contributes the interval length.
   for (double limit : {5., 8., 4.}) {
      hi.setVal(limit);
      EXPECT_NEAR(integral->getVal(), (limit - 2.) * w.pdf("gy")->getVal(norm), 1.e-10);
   }
}

TEST(RooProdPdf, PartialConditionalUnion)
{
   using namespace RooFit;
   RooRealVar x("x", "", .45, 0., 1.), y("y", "", .2, 0., 1.), z("z", "", .5, 0., 1.);
   x.setRange("A", 0., .6);
   x.setRange("B", .3, 1.);
   z.setRange("A", 0., .5);
   z.setRange("B", .5, 1.);
   RooUniform u("u", "", x);
   RooConstVar two("two", "", 2.);
   RooPolynomial v("v", "", y, {two});
   RooProdPdf pdf("pdf", "", {v}, Conditional(u, z, true));
   pdf.setNormRange("A,B");
   RooArgSet obs{x, y}, requested{x}, accepted;
   EXPECT_NE(pdf.getAnalyticalIntegralWN(requested, accepted, &obs, "A,B"), 0);
   EXPECT_TRUE(accepted.equals(requested));
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(x, NormSet(obs), Range("A,B"))};
   std::unique_ptr<RooAbsReal> joint{pdf.createIntegral(obs, NormSet(obs), Range("A,B"))};
   for (double slice : {.25, .5, .75}) {
      z.setVal(slice);
      for (double value : {.2, .8}) {
         y.setVal(value);
         EXPECT_NEAR(part->getVal(), .5 + value, 1.e-10);
         EXPECT_NEAR(joint->getVal(), 1., 1.e-10);
      }
   }
}

TEST(RooProdPdf, PartialModeledUnion)
{
   using namespace RooFit;
   RooRealVar x("x", "", .45, 0., 1.), y("y", "", .2, 0., 1.);
   x.setRange("A", 0., .6);
   x.setRange("B", .3, 1.);
   y.setRange("A", 0., .5);
   y.setRange("B", .5, 1.);
   RooUniform u("u", "", x), v("v", "", y);
   RooProdPdf pdf("pdf", "", RooArgSet{u, v});
   RooArgSet obs{x, y};
   std::unique_ptr<RooAbsReal> part{pdf.createIntegral(x, NormSet(obs), Range("A,B"))};
   for (double value : {.2, .5, .7}) {
      y.setVal(value);
      EXPECT_NEAR(part->getVal(), value == .5 ? 1. : (value < .5 ? .6 : .7), 1.e-10);
   }
}

TEST(RooProdPdf, NumericalOuterRangeUnion)
{
   using namespace RooFit;
   RooRealVar x("x", "", .1, 0., 1.), y("y", "", .3, 0., 1.);
   RooPolynomial f("f", "", x, {y});
   RooProdPdf pdf("pdf", "", {f});
   y.setRange("L", 0., .2);
   y.setRange("R", .8, 1.);
   std::unique_ptr<RooAbsReal> both{pdf.createIntegral(y, NormSet(x), Range("L,R"))};
   for (double value : {.1, .6}) {
      x.setVal(value);
      // Integrate (1 + x*y)/(1 + y/2) over the two y intervals.
      auto primitive = [value](double t) { return 2 * value * t + 2 * (1 - 2 * value) * std::log1p(t / 2); };
      EXPECT_NEAR(both->getVal(), primitive(.2) + primitive(1.) - primitive(.8), 1.e-8);
   }
}

TEST(RooProdPdf, IndependentTailWithConditionalMarginal)
{
   using namespace RooFit;
   RooRealVar x("x", "", .901, 0., 1.), y("y", "", .901, 0., 1.), z("z", "", .2, 0., 1.);
   RooRealVar slope("slope", "", -450., -500., -1.);
   for (auto *axis : {&x, &y})
      axis->setRange("A", .9, .91);
   z.setRange("A", 0., 1.);
   RooExponential a("a", "", x, slope), b("b", "", y, slope);
   RooPolynomial f("f", "", z, {y});
   RooProdPdf pdf("pdf", "", {a, b}, Conditional(f, z));
   RooArgSet obs{x, y, z};
   RooDataSet data("data", "", obs);
   data.add(obs);
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, Range("A"), EvalBackend::Cpu())};
   pdf.setNormRange("A");
   std::unique_ptr<RooAbsReal> selected{pdf.createIntegral(obs, NormSet(obs), Range("A"))};
   for (double rate : {450., 20., 480.}) {
      slope.setVal(-rate);
      const double tail = rate * std::exp(-.001 * rate) / -std::expm1(-.01 * rate);
      const double expected = tail * tail * (1 + .2 * .901) / (1 + .5 * .901);
      EXPECT_NEAR(pdf.getVal(obs) / expected, 1., 1.e-7);
      EXPECT_NEAR(nll->getVal(), -std::log(expected), 1.e-7);
      EXPECT_NEAR(selected->getVal(), 1., 1.e-7);
   }
}

TEST(RooProdPdf, IndependentConditionalTailGroups)
{
   using namespace RooFit;
   RooRealVar x("x", "", .901, 0., 1.), y("y", "", .901, 0., 1.);
   RooRealVar u("u", "", .2, 0., 1.), v("v", "", .7, 0., 1.);
   RooConstVar slope("slope", "", -450.);
   for (auto *axis : {&x, &y})
      axis->setRange("A", .9, .91);
   for (auto *axis : {&u, &v})
      axis->setRange("A", 0., 1.);
   RooExponential a("a", "", x, slope), b("b", "", y, slope);
   RooPolynomial f("f", "", u, {x}), g("g", "", v, {y});
   RooProdPdf pdf("pdf", "", {a, b}, Conditional(f, u), Conditional(g, v));
   RooArgSet obs{x, y, u, v};
   pdf.setNormRange("A");
   // Each conditional integrates to one. The two remaining marginal
   // integrals are representable separately, but not as a product.
   const double tail = 450. * std::exp(-.45) / -std::expm1(-4.5);
   auto density = [tail](double t) { return tail * (1 + t * .901) / (1 + .5 * .901); };
   EXPECT_NEAR(pdf.getVal(obs) / (density(.2) * density(.7)), 1., 1.e-7);
   std::unique_ptr<RooAbsReal> projection{pdf.createIntegral(RooArgSet{u, v}, NormSet(obs), Range("A"))};
   EXPECT_NEAR(projection->getVal() / (tail * tail), 1., 1.e-7);
}

TEST(RooProdPdf, IntegrateOutsideNormSet)
{
   RooWorkspace ws;
   ws.factory("PROD::pdf(Polynomial::fx(x[0,1],{y[0,1]}))");
   auto &x = *ws.var("x");
   auto &y = *ws.var("y");
   x.setRange("A", 0., 0.25);
   x.setRange("B", 0.75, 1.);
   x.setVal(0.25);
   auto &pdf = *ws.pdf("pdf");
   std::unique_ptr<RooAbsReal> live{pdf.createIntegral(y, RooFit::NormSet(x))};
   EXPECT_NEAR(live->getVal(), 0.5 + std::log(1.5), 1.e-7);
   pdf.setNormRange("A,B");
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(y, RooFit::NormSet(x))};
   EXPECT_NEAR(live->getVal(), 1. + 2. * std::log(1.5), 1.e-7);
   // At x=1/4 the normalized density is 1 + 2/(2+y).
   EXPECT_NEAR(integral->getVal(), 1. + 2. * std::log(1.5), 1.e-7);
}
