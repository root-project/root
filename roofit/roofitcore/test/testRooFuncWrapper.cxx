/*
 * Project: RooFit
 * Authors:
 *   Garima Singh, CERN 2023
 *   Jonas Rembser, CERN 2023
 *
 * Copyright (c) 2023, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include <RooAddPdf.h>
#include <RooBinWidthFunction.h>
#include <RooCategory.h>
#include <RooClassFactory.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooEvaluatorWrapper.h>
#include <RooExponential.h>
#include <RooFitResult.h>
#include <RooFunctor1DBinding.h>
#include <RooFunctorBinding.h>
#include <RooGaussian.h>
#include <RooHelpers.h>
#include <RooHistFunc.h>
#include <RooHistPdf.h>
#include <RooMinimizer.h>
#include <RooMultiVarGaussian.h>
#include <RooPoisson.h>
#include <RooPolynomial.h>
#include <RooRealSumPdf.h>
#include <RooRandom.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooWorkspace.h>

#include "../src/RooFormulaUtils.h"

#include <Math/Functor.h>
#include <ROOT/StringUtils.hxx>
#include <TMath.h>
#include <TROOT.h>
#include <TRandom3.h>
#include <TSystem.h>

#include <cmath>
#include <cstdlib>
#include <functional>

#include "gtest_wrapper.h"

namespace {

// Function to get the derivative of pdf wrt var.
double getNumDerivative(const RooAbsReal &pdf, RooRealVar &var, const RooArgSet &normSet, double eps = 1e-8)
{
   double orig = var.getVal();
   if (!var.inRange(orig + eps, nullptr)) {
      throw std::runtime_error("getNumDerivative(): positive variation outside of range!");
   }
   if (!var.inRange(orig - eps, nullptr)) {
      throw std::runtime_error("getNumDerivative(): negative variation outside of range!");
   }
   var.setVal(orig + eps);
   double plus = pdf.getVal(normSet);
   var.setVal(orig - eps);
   double minus = pdf.getVal(normSet);
   var.setVal(orig);

   return (plus - minus) / (2 * eps);
}

void randomizeParameters(const RooArgSet &parameters)
{
   TRandom3 rng(1337);

   double lowerBound = -0.1;
   double upperBound = 0.1;

   for (auto *param : parameters) {
      double mul = rng.Uniform(lowerBound, upperBound);

      auto par = dynamic_cast<RooAbsRealLValue *>(param);
      // Constant parameters must not be varied. Note that they can also have
      // an infinite range, so the randomization logic below would break.
      if (!par || par->isConstant())
         continue;
      double val = par->getVal();
      val = val + mul * (mul > 0 ? (par->getMax() - val) : (val - par->getMin()));

      par->setVal(val);
   }
}

/// Set or unset ROOFIT_FORMULA_BACKEND for the lifetime of the object,
/// resetting the backend's read-once cache on both ends.
class ScopedFormulaBackendEnv {
public:
   ScopedFormulaBackendEnv(const char *value)
   {
      if (const char *old = std::getenv("ROOFIT_FORMULA_BACKEND"))
         _old = old;
      // gSystem instead of setenv()/unsetenv(), which MSVC does not have
      if (value)
         gSystem->Setenv("ROOFIT_FORMULA_BACKEND", value);
      else
         gSystem->Unsetenv("ROOFIT_FORMULA_BACKEND");
      RooFormulaInternal::resetFormulaBackendForTesting();
   }
   ~ScopedFormulaBackendEnv()
   {
      if (_old.empty())
         gSystem->Unsetenv("ROOFIT_FORMULA_BACKEND");
      else
         gSystem->Setenv("ROOFIT_FORMULA_BACKEND", _old.c_str());
      RooFormulaInternal::resetFormulaBackendForTesting();
   }

private:
   std::string _old;
};

} // namespace

using CreateNLLFunc =
   std::function<std::unique_ptr<RooAbsReal>(RooAbsPdf &, RooAbsData &, RooWorkspace &, RooFit::EvalBackend)>;
using WorkspaceSetupFunc = std::function<void(RooWorkspace &)>;

class FactoryTestParams {
public:
   FactoryTestParams() = default;
   FactoryTestParams(std::string const &name, WorkspaceSetupFunc setupWorkspace, CreateNLLFunc createNLL,
                     double fitResultTolerance, bool randomizeParameters, double hesseTolerance = -1.,
                     bool enableHessian = true, std::size_t nEvents = 100)
      : _name{name},
        _setupWorkspace{setupWorkspace},
        _createNLL{createNLL},
        _fitResultTolerance{fitResultTolerance},
        _hesseTolerance{hesseTolerance},
        _randomizeParameters{randomizeParameters},
        _enableHessian{enableHessian},
        _nEvents{nEvents}
   {
   }

   std::string _name;
   WorkspaceSetupFunc _setupWorkspace;
   CreateNLLFunc _createNLL;
   double _fitResultTolerance = 1e-4;
   // Tolerance for comparing parameter errors, which are less precise than
   // the values because Minuits numeric Hesse is only accurate to about the
   // percent level. If negative, _fitResultTolerance is used.
   double _hesseTolerance = -1.;
   bool _randomizeParameters = true;
   // Whether to test the minimization also with the analytic Hessian from
   // Clad. Disabled for models where the Hessian is known to come out wrong
   // or can't be generated at all (see comments at the test definitions).
   bool _enableHessian = true;
   std::size_t _nEvents = 100;
};

class FactoryTest : public testing::TestWithParam<FactoryTestParams> {
   void SetUp() override
   {
      _changeMsgLvl = std::make_unique<RooHelpers::LocalChangeMsgLevel>(RooFit::WARNING);
      _params = GetParam();
   }

   void TearDown() override { _changeMsgLvl.reset(); }

protected:
   FactoryTestParams _params;

private:
   std::unique_ptr<RooHelpers::LocalChangeMsgLevel> _changeMsgLvl;
};

std::unique_ptr<RooFitResult> runMinimizer(RooAbsReal &absReal, bool useAD = true, bool useHessian = true)
{
   RooMinimizer::Config cfg;
   cfg.useGradient = useAD;
   cfg.useHessian = useAD && useHessian;
   RooMinimizer m{absReal, cfg};
   m.setPrintLevel(-1);
   m.setStrategy(0);
   m.minimize("Minuit2");
   m.hesse(); // to use the analytical Hessian for error estimation
   return std::unique_ptr<RooFitResult>{m.save()};
}

TEST_P(FactoryTest, NLLFit)
{

   RooWorkspace ws;

   std::unique_ptr<RooAbsData> ownedData;
   _params._setupWorkspace(ws);
   RooArgSet const &observables = *ws.set("observables");
   RooAbsData *data = ws.data("data");
   RooAbsPdf &model = *ws.pdf("model");

   std::size_t nEvents = _params._nEvents;
   if (!data) {
      std::unique_ptr<RooDataSet> data0{model.generate(observables, nEvents)};
      ownedData = std::unique_ptr<RooAbsData>{data0->binnedClone()};
      data = ownedData.get();
   }

   std::unique_ptr<RooAbsReal> nllRef = _params._createNLL(model, *data, ws, RooFit::EvalBackend::Cpu());
   std::unique_ptr<RooAbsReal> nllFunc = _params._createNLL(model, *data, ws, RooFit::EvalBackend::Codegen());

   // We want to use the generated code also for the nominal likelihood. Like
   // this, we make sure to validate also the NLL values of the generated code.
   static_cast<RooFit::Experimental::RooEvaluatorWrapper &>(*nllFunc).setUseGeneratedFunctionCode(true);
   // Let's also validate the Hessian
   if (_params._enableHessian) {
      static_cast<RooFit::Experimental::RooEvaluatorWrapper &>(*nllFunc).generateHessian();
   }

   double tol = _params._fitResultTolerance;
   double hesseTol = _params._hesseTolerance < 0. ? tol : _params._hesseTolerance;

   EXPECT_NEAR(nllRef->getVal(observables), nllFunc->getVal(), tol);

   // Check if the parameter layout and size is the same.
   RooArgSet paramsRefNll;
   nllRef->getParameters(nullptr, paramsRefNll);
   RooArgSet paramsMyNLL;
   nllFunc->getParameters(&observables, paramsMyNLL);

   if (_params._randomizeParameters) {
      randomizeParameters(paramsMyNLL);
      // Check if functions results are the same even after changing parameters.
      EXPECT_NEAR(nllRef->getVal(observables), nllFunc->getVal(), tol);
   }

   EXPECT_TRUE(paramsMyNLL.hasSameLayout(paramsRefNll));
   EXPECT_EQ(paramsMyNLL.size(), paramsRefNll.size());

   // Get AD based derivative
   std::vector<double> dMyNLL(paramsMyNLL.size(), 0);
   nllFunc->gradient(dMyNLL);

   // Check if derivatives are equal
   for (std::size_t i = 0; i < paramsMyNLL.size(); ++i) {
      EXPECT_NEAR(getNumDerivative(*nllRef, static_cast<RooRealVar &>(*paramsMyNLL[i]), observables), dMyNLL[i], tol);
   }

   // Remember parameter state before minimization
   RooArgSet parametersOrig;
   paramsRefNll.snapshot(parametersOrig);

   // Minimize the RooFuncWrapper Implementation
   auto result = runMinimizer(*nllFunc, false);
   paramsRefNll.assign(parametersOrig);

   // Minimize the RooFuncWrapper Implementation with AD
   auto resultAd = runMinimizer(*nllFunc, true, _params._enableHessian);
   paramsRefNll.assign(parametersOrig);

   // Minimize the reference NLL
   auto resultRef = runMinimizer(*nllRef);
   paramsRefNll.assign(parametersOrig);

   // Compare minimization results
   // Same tolerance for parameter values and error, don't compare correlations
   // because for very small correlations it's usually not the same within the
   // relative tolerance because you would compare two small values that are
   // only different from zero because of noise.
   EXPECT_TRUE(result->isIdenticalNoCov(*resultRef, tol, hesseTol));
   EXPECT_TRUE(resultAd->isIdenticalNoCov(*resultRef, tol, hesseTol));
}

// Gradient agreement between the two RooFormula evaluation backends: for
// models containing RooFormulaVar/RooGenericPdf, the Clad gradient from the
// new codegen path that inlines the formula expression (AST backend) must
// agree with the gradient from the old path that calls the
// cling-JIT-compiled TFormula function by name (tformula backend), and with
// numerical differentiation of the reference NLL.
TEST(RooFuncWrapperFormula, GradientBackendAgreement)
{
   RooHelpers::LocalChangeMsgLevel chmsglvl{RooFit::WARNING};

   struct BackendResult {
      double nll = 0.0;
      std::vector<double> grad;
      std::vector<double> numGrad;
   };

   // Restore the shared RooRandom generator state afterwards, so that this
   // test does not perturb the data generated by the other tests in this
   // binary (their fit-result comparisons are seed-sensitive).
   TRandom3 savedRngState{*static_cast<TRandom3 *>(RooRandom::randomGenerator())};

   auto run = [](std::vector<std::string> const &factoryExprs, const char *backend) {
      ScopedFormulaBackendEnv env{backend};

      RooWorkspace ws;
      for (std::string const &expr : factoryExprs) {
         ws.factory(expr);
      }

      RooAbsPdf &model = *ws.pdf("model");
      RooArgSet observables{*ws.var("x")};

      // Fixed seed: both backends must see bitwise-identical data.
      RooRandom::randomGenerator()->SetSeed(1337);
      std::unique_ptr<RooDataSet> data{model.generate(observables, 50)};

      std::unique_ptr<RooAbsReal> nllRef{model.createNLL(*data, RooFit::EvalBackend::Cpu())};
      std::unique_ptr<RooAbsReal> nllFunc{model.createNLL(*data, RooFit::EvalBackend::Codegen())};

      BackendResult res;
      res.nll = nllFunc->getVal();

      RooArgSet params;
      nllFunc->getParameters(&observables, params);
      res.grad.assign(params.size(), 0.0);
      nllFunc->gradient(res.grad.data());
      for (auto *param : params) {
         res.numGrad.push_back(getNumDerivative(*nllRef, static_cast<RooRealVar &>(*param), observables));
      }
      return res;
   };

   const std::vector<std::vector<std::string>> models{
      // Gaussian with RooFormulaVar parameters mixing operators and functions
      {"expr::mu_shifted('mu + 0.1*sin(mu) + shift^2', {mu[1.0, -10, 10], shift[0.5, -10, 10]})",
       "expr::sigma_scaled('sigma*(1 + 0.2*abs(alpha))', {sigma[2.0, 0.1, 10], alpha[0.3, -5, 5]})",
       "Gaussian::model(x[0, -10, 10], mu_shifted, sigma_scaled)"},
      // RooGenericPdf, normalized by numeric integration
      {"EXPR::model('exp(-0.5*((x - m)/s)^2) + 0.1*(1 + 0.05*x)', {x[0, -10, 10], m[1.0, -10, 10], s[2.0, 0.1, "
       "10]})"}};

   for (auto const &factoryExprs : models) {
      BackendResult ast = run(factoryExprs, "ast");
      BackendResult tformula = run(factoryExprs, "tformula");

      ASSERT_EQ(ast.grad.size(), tformula.grad.size());
      ASSERT_FALSE(ast.grad.empty());

      // Same data, same math: the two codegen paths must agree to near
      // machine precision, with a small margin for Clad emitting differently
      // associated derivative code across the JIT'd-function call boundary.
      EXPECT_NEAR(ast.nll, tformula.nll, 1e-12 * std::abs(tformula.nll));
      for (std::size_t i = 0; i < ast.grad.size(); ++i) {
         EXPECT_NEAR(ast.grad[i], tformula.grad[i], 1e-9 * std::max(1.0, std::abs(tformula.grad[i])))
            << "gradient component " << i;
         // ... and both must be consistent with numerical differentiation.
         EXPECT_NEAR(ast.grad[i], ast.numGrad[i], 1e-4 * std::max(1.0, std::abs(ast.numGrad[i])))
            << "gradient component " << i;
      }
   }

   *static_cast<TRandom3 *>(RooRandom::randomGenerator()) = savedRngState;
}

/// Initial minimization that was not based on any other tutorial/test.
FactoryTestParams param1{"Gaussian",
                         [](RooWorkspace &ws) {
                            constexpr double inf = std::numeric_limits<double>::infinity();
                            ws.import(RooRealVar{"mu", "mu", -inf, inf});
                            // The shift parameter needs to be constant, because otherwise the
                            // model would only depend on the sum "mu + shift": the Hessian at the
                            // minimum is singular and the parameter errors are meaningless.
                            ws.factory("sum::mu_shifted(mu, shift[1.0])");
                            ws.factory("prod::sigma_scaled(sigma[3.0, 0.01, 10], 1.5)");
                            ws.factory("Gaussian::model(x[0, -10, 10], mu_shifted, sigma_scaled)");

                            ws.defineSet("observables", "x");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            using namespace RooFit;
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/false,
                         /*hesseTolerance=*/1e-3};

/// Test based on the rf301 tutorial.
FactoryTestParams param2{"PolyVar",
                         [](RooWorkspace &ws) {
                            ws.factory("PolyVar::fy(y[-5, 5], {a0[-0.5, -5, 5], a1[-0.5, -1, 1], y})");
                            ws.factory("Gaussian::model(x[-5, 5], fy, sigma[0.5, 0.01, 10])");

                            ws.defineSet("observables", "x,y");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &ws, RooFit::EvalBackend backend) {
                            using namespace RooFit;
                            RooRealVar &y = *ws.var("y");
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, ConditionalObservables(y), backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/false};

/// Test based on the rf604 tutorial.
FactoryTestParams param4{"ConstraintSum",
                         [](RooWorkspace &ws) {
                            ws.factory("RealSumFunc::mu_func({mu[-1, -10, 10], 4.0, 5.0}, {1.1, 0.3, 0.2})");
                            ws.factory("Gaussian::gauss(x[-10, 10], mu_func, sigma[2, 0.1, 10])");
                            ws.factory("Polynomial::poly(x)");
                            ws.factory("SUM::model(f[0.5, 0.0, 1.0] * gauss, poly)");
                            ws.factory("Gaussian::fconstext(f, 0.2, 0.1)");

                            ws.defineSet("observables", "x");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &ws, RooFit::EvalBackend backend) {
                            using namespace RooFit;
                            return std::unique_ptr<RooAbsReal>{
                               pdf.createNLL(data, ExternalConstraints(*ws.pdf("fconstext")), backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/true,
                         /*hesseTolerance=*/1e-3};

namespace {

std::unique_ptr<RooAbsPdf> createSimPdfModel(RooRealVar &x, std::string const &channelName)
{
   auto prefix = [&](const char *name) { return name + std::string("_") + channelName; };

   RooRealVar c(prefix("c").c_str(), "c", -0.5, -0.8, 0.2);

   RooExponential expo(prefix("expo").c_str(), "expo", x, c);

   // Create two Gaussian PDFs g1(x,mean1,sigma) and g2(x,mean2,sigma) and their parameters
   RooRealVar mean1(prefix("mean1").c_str(), "mean of gaussians", 3, 0, 5);
   RooRealVar sigma1(prefix("sigma1").c_str(), "width of gaussians", 0.8, .01, 3.0);
   RooRealVar mean2(prefix("mean2").c_str(), "mean of gaussians", 6, 5, 10);
   RooRealVar sigma2(prefix("sigma2").c_str(), "width of gaussians", 1.0, .01, 3.0);

   RooGaussian sig1(prefix("sig1").c_str(), "Signal component 1", x, mean1, sigma1);
   RooGaussian sig2(prefix("sig2").c_str(), "Signal component 2", x, mean2, sigma2);

   // Sum the signal components
   RooRealVar sig1frac(prefix("sig1frac").c_str(), "fraction of signal 1", 0.5, 0.0, 1.0);
   RooAddPdf sig(prefix("sig").c_str(), "g1+g2", {sig1, sig2}, {sig1frac});

   // Sum the composite signal and background
   RooRealVar sigfrac(prefix("sigfrac").c_str(), "fraction of signal", 0.4, 0.0, 1.0);
   RooAddPdf model(prefix("model").c_str(), "g1+g2+a", {sig, expo}, {sigfrac});

   return std::unique_ptr<RooAbsPdf>{static_cast<RooAbsPdf *>(model.cloneTree())};
}

void getSimPdfModel(RooWorkspace &ws)
{
   using namespace RooFit;
   RooCategory channelCat{"channel_cat", ""};

   std::map<std::string, RooAbsPdf *> pdfMap;
   std::map<std::string, std::unique_ptr<RooAbsData>> dataMap;

   RooArgSet models;
   RooArgSet observables;

   auto nChannels = 2;
   auto nEvents = 1000;

   for (int i = 0; i < nChannels; ++i) {
      std::string suffix = "_" + std::to_string(i + 1);
      auto obsName = "x" + suffix;
      auto x = std::make_unique<RooRealVar>(obsName.c_str(), obsName.c_str(), 0, 10.);
      x->setBins(20);

      std::unique_ptr<RooAbsPdf> model{createSimPdfModel(*x, std::to_string(i + 1))};

      pdfMap.insert({"channel" + suffix, model.get()});
      channelCat.defineType("channel" + suffix, i);
      dataMap.insert({"channel" + suffix, std::unique_ptr<RooAbsData>{model->generateBinned(*x, nEvents)}});

      observables.addOwned(std::move(x));
      models.addOwned(std::move(model));
   }

   RooSimultaneous model{"model", "model", pdfMap, channelCat};

   ws.import(RooDataSet("data", "data", {observables, channelCat}, Index(channelCat), Import(dataMap)));

   ws.import(model);
   ws.defineSet("observables", observables);
}
} // namespace

/// Test based on the simultaneous fit shown in CHEP'23 results
FactoryTestParams param5{"SimPdf",
                         getSimPdfModel,
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         5e-3,
                         /*randomizeParameters=*/true,
                         /*hesseTolerance=*/5e-2};

FactoryTestParams param6{"GaussianExtended",
                         [](RooWorkspace &ws) {
                            ws.factory("Gaussian::gauss(x[0, -10, 10], mu[0, -10, 10], sigma[3.0, 0.01, 10])");
                            ws.factory("ExtendPdf::model(gauss, n[100, 0, 10000])");
                            ws.defineSet("observables", "x");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/false};
namespace {
void getDataHistModel(RooWorkspace &ws)
{
   RooRealVar x("x", "x", 6, 0, 20);
   RooPolynomial p("p", "p", x, RooArgList(0.01, -0.01, 0.0004));

   // Sample 500 events from p
   x.setBins(10);
   std::unique_ptr<RooDataSet> data1{p.generate(x, 500)};

   // Create a binned dataset with 10 bins and 500 events
   std::unique_ptr<RooDataHist> hist1{p.generateBinned(x, 500)};

   // Represent data in dh as pdf in x
   RooHistPdf histpdf("histpdf", "histpdf", x, *hist1, 0);

   RooRealVar mean("mean", "mean of gaussian", 6, 5, 10);
   RooRealVar sigma("sigma", "width of gaussian", 1.0, .01, 3.0);

   RooGaussian gauss("gauss", "gauss", x, mean, sigma);
   RooRealVar frac("frac", "faction of histpdf", 0.5, 0, 1);
   RooAddPdf model("model", "model", {histpdf, gauss}, frac);

   ws.import(model);
   ws.defineSet("observables", {x});
}
} // namespace

/// Test based on rf706 tutorial
FactoryTestParams param7{"HistPdf",
                         getDataHistModel,
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/true,
                         /*hesseTolerance=*/2e-3};

FactoryTestParams param8{"Lognormal",
                         [](RooWorkspace &ws) {
                            ws.factory("Lognormal::model(x[1.0, 1.1, 10], mu[2.0, 1.1, 10], k[2.0, 1.1, 5.0])");
                            ws.defineSet("observables", "x");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/true,
                         /*hesseTolerance=*/1e-2};

FactoryTestParams param8p1{"LognormalStandard",
                           [](RooWorkspace &ws) {
                              ws.factory(
                                 "Lognormal::model(x[1.0, 1.1, 10], mu[0.7, 0.1, 2.3], k[0.7, 0.1, 0.95], true)");
                              ws.defineSet("observables", "x");
                           },
                           [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                              return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                           },
                           3e-4,
                           /*randomizeParameters=*/true,
                           /*hesseTolerance=*/3e-2};

FactoryTestParams param9{"Poisson",
                         [](RooWorkspace &ws) {
                            ws.factory("Poisson::model(x[5, 0, 10], mu[5, 0, 10])");
                            ws.defineSet("observables", "x");
                         },
                         [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                            return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                         },
                         1e-4,
                         /*randomizeParameters=*/true,
                         /*hesseTolerance=*/1e-2};

// A RooPoisson where x is not rounded, like it is used in HistFactory.
FactoryTestParams param10{"PoissonNoRounding",
                          [](RooWorkspace &ws) {
                             constexpr double inf = std::numeric_limits<double>::infinity();
                             RooRealVar mu{"mu", "mu", 5., 0., inf};
                             ws.import(mu);
                             ws.factory("Poisson::model(x[5, 0, 10], mu)");
                             auto poisson = static_cast<RooPoisson *>(ws.pdf("model"));
                             poisson->setNoRounding(true);
                             ws.defineSet("observables", "x");
                          },
                          [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                             return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                          },
                          1e-4,
                          /*randomizeParameters=*/true,
                          /*hesseTolerance=*/1e-2};

FactoryTestParams param11{"ClassFactory1D",
                          [](RooWorkspace &ws) {
                             RooRealVar x{"x", "x", 4.0, 0, 10};
                             RooRealVar mu{"mu", "mu", 5, 0, 10};
                             RooRealVar sigma{"sigma", "sigma", 2.0, 0.1, 10};

                             std::unique_ptr<RooAbsPdf> pdf{RooClassFactory::makePdfInstance(
                                "model", "std::exp(-0.5 * (x - mu)*(x - mu) / (sigma * sigma))", {x, mu, sigma})};
                             ws.import(*pdf);
                             ws.defineSet("observables", "x");
                          },
                          [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                             return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                          },
                          5e-3, // increase tolerance because the numeric integration algos are still different
                          /*randomizeParameters=*/true};

FactoryTestParams param12{"RooMultiVarGaussian",
                          [](RooWorkspace &ws) {
                             RooRealVar x("x", "x variable", -5, 5);
                             RooRealVar y("y", "y variable", -5, 5);

                             RooArgList vars(x, y);

                             RooRealVar mean_x("mean_x", "mean of x", 1.0, -5, 5);
                             RooRealVar mean_y("mean_y", "mean of y", -1.0, -5, 5);
                             RooArgList means(mean_x, mean_y);

                             TMatrixDSym cov(2);
                             cov(0, 0) = 1.0; // Var(x)
                             cov(1, 1) = 1.5; // Var(y)
                             cov(0, 1) = 0.3; // Cov(x,y)
                             cov(1, 0) = 0.3;

                             RooMultiVarGaussian mvgauss("model", "Multivariate Gaussian", vars, means, cov);

                             ws.import(mvgauss);
                             ws.defineSet("observables", vars);
                          },
                          [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                             return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                          },
                          1e-4,
                          /*randomizeParameters=*/true};

namespace {

// Functions to be wrapped in ROOT::Math::Functors
double func_1(double const *x)
{
   return x[0] - x[1];
}
void func_1_grad(double const * /*x*/, double *grad_out)
{
   grad_out[0] = 1;
   grad_out[1] = -1;
}

auto &functor_1()
{
   static ROOT::Math::GradFunctor functor{func_1, 2, func_1_grad};
   return functor;
}

double func_gaussian(double const *x)
{
   const double arg = x[0] - x[1];
   const double sig = x[2];
   return std::exp(-0.5 * arg * arg / (sig * sig));
}

void func_gaussian_grad(double const *x, double *grad_out)
{
   const double arg = x[0] - x[1];
   const double sig = x[2];

   const double inv_sig2 = 1.0 / (sig * sig);
   const double f = std::exp(-0.5 * arg * arg * inv_sig2);

   grad_out[0] = -f * arg * inv_sig2;
   grad_out[1] = f * arg * inv_sig2;
   grad_out[2] = f * arg * arg * inv_sig2 / sig;
}

auto &functor_gaussian()
{
   static ROOT::Math::GradFunctor functor{func_gaussian, 3, func_gaussian_grad};
   return functor;
}

double func_1_1D(double x)
{
   return x - 1.0;
}
double func_1_1D_diff(double /*x*/)
{
   return 1.;
}

auto &functor_1_1D()
{
   static ROOT::Math::GradFunctor1D functor{func_1_1D, func_1_1D_diff};
   return functor;
}

} // namespace

FactoryTestParams param13{"RooFunctor",
                          [](RooWorkspace &ws) {
                             RooRealVar x("x", "", 0.0, -4, 4);
                             // The initial mu value is away from zero such that relative
                             // comparisons of the fitted values are meaningful.
                             RooRealVar mu("mu", "", 2.0, -4, 4);
                             RooRealVar shift("shift", "", 1.0, -4, 4);
                             shift.setConstant(true);
                             RooFunctorBinding mu_shifted("mu_shifted", "", functor_1(), {mu, shift});
                             RooFunctor1DBinding mu_shifted_1D("mu_shifted_1D", "", functor_1_1D(), {mu});
                             // The initial sigma value is small enough for the Gaussian to be
                             // well-contained in the observable range, such that the generated
                             // data constrains all parameters and the fits are well-defined.
                             RooRealVar sigma("sigma", "", 1.5, 0.01, 10.);

                             RooFunctorPdfBinding gauss_1("model_1", "", functor_gaussian(), {x, mu_shifted, sigma});
                             RooFunctorPdfBinding gauss_2("model_2", "", functor_gaussian(), {x, mu_shifted_1D, sigma});

                             RooAddPdf model{"model", "", {gauss_1, gauss_2}, RooArgList{0.5}};

                             RooArgSet vars{x};

                             ws.import(model);
                             ws.defineSet("observables", vars);

                             // The model is statistically very flat around the minimum, so with
                             // only the default 100 events, the fitted values with and without
                             // AD can differ at the percent level just because the minimizers
                             // stop at slightly different points in the flat valley. Generate
                             // more events to make the minimum well-defined.
                             std::unique_ptr<RooDataSet> data{ws.pdf("model")->generate(*ws.set("observables"), 1000)};
                             std::unique_ptr<RooAbsData> binned{data->binnedClone()};
                             binned->SetName("data");
                             ws.import(*binned);
                          },
                          [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
                             return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
                          },
                          1e-3,
                          /*randomizeParameters=*/true,
                          /*hesseTolerance=*/1e-2,
                          /*enableHessian=*/false};

FactoryTestParams makeTestParams(const char *name, std::vector<std::string> const &expressions,
                                 double fitResultTolerance, bool randomizeParameters = true,
                                 double hesseTolerance = -1., bool enableHessian = true, std::size_t nEvents = 100)
{
   return {name,
           [=](RooWorkspace &ws) {
              for (std::string const &expr : expressions) {
                 ws.factory(expr.c_str());
              }
              ws.defineSet("observables", "x");
           },
           [](RooAbsPdf &pdf, RooAbsData &data, RooWorkspace &, RooFit::EvalBackend backend) {
              using namespace RooFit;
              return std::unique_ptr<RooAbsReal>{pdf.createNLL(data, backend)};
           },
           fitResultTolerance,
           randomizeParameters,
           hesseTolerance,
           enableHessian,
           nEvents};
}

auto testValues = testing::Values(
   param1, param2, param4, param5, param6, param7, param8, param8p1, param9, param10, param11,
   makeTestParams(
      "BifurGauss",
      {"x[0, -10, 10]", "mu[0, -10, 10]", "BifurGauss::model(x, mu, sigmaL[3.0, 0.01, 10], sigmaR[2.0, 0.01, 10])"},
      1e-4, false, /*hesseTolerance=*/2e-2),
   // The shift parameter needs to be constant, because otherwise the model
   // would only depend on the sum "mu + shift": the Hessian at the minimum is
   // singular and the parameter errors are meaningless.
   makeTestParams("RooFormulaVar",
                  {"expr::mu_shifted('mu+shift',{mu[0, -10, 10], shift[1.0]})",
                   "expr::sigma_scaled('sigma*1.5',{sigma[3.0, 0.01, 10]})",
                   "Gaussian::model(x[0, -10, 10], mu_shifted, sigma_scaled)"},
                  1e-4, false, /*hesseTolerance=*/5e-3),
   // Test for the uniform pdf. Since it doesn't depend on any parameters, we need
   // to add it to some other model like a Gaussian to get a meaningful fit model.
   makeTestParams("Uniform",
                  {"Gaussian::sig(x[0, 10], mean[5, -10, 10], sigma1[0.50, .01, 10])", "Uniform::bkg(x)",
                   "SUM::model(bkgfrac[0.5, 0.0, 1.0] * bkg, sig)"},
                  5e-3, true),
   // Test for RooRecursiveFraction.
   makeTestParams("RecursiveFraction",
                  {"Gaussian::sig1(x[0, 10], 5.0, sigma1[0.50, .01, 10])",
                   "Gaussian::sig2(x, 2.0, sigma2[1.0, .01, 10])", "Gaussian::sig3(x, 7.0, sigma3[1.5, .01, 10])",
                   "Gaussian::sig4(x, 6.0, sigma4[2.0, .01, 10])",
                   "RecursiveFraction::recfrac({a1[0.25, 0.0, 1.0], a2[0.25, 0.0, 1.0]})",
                   "SUM::model(a1 * sig1, a2 * sig2, recfrac * sig3, sig4)"},
                  5e-3, true, /*hesseTolerance=*/3e-2),
   makeTestParams("RooCBShape",
                  {"x[0., -200., 200.]", "x0[100., -200., 200.]",
                   "CBShape::model(x, x0, sigma[2., 1.E-1, 100.], alpha[1., 1.E-1, 100.], n[1., 1.E-1, 100.])"},
                  6e-3, true),
   // The first Bernstein coefficient needs to be constant, because the pdf is
   // invariant under a common rescaling of all coefficients: the Hessian at
   // the minimum is singular and the parameter errors are meaningless.
   makeTestParams("RooBernstein", {"Bernstein::model(x[0., 100.], {c0[0.3], c1[0.7, 0., 10.], c2[0.2, 0., 10.]})"},
                  6e-3, true,
                  /*hesseTolerance=*/2e-2),
   // We're testing several Landau configurations, because the underlying
   // ROOT::Math::landau_cdf is defined piecewise. Like this, we're covering
   // all possible code paths in the pullback.
   makeTestParams("RooLandau1", {"Landau::model(x[5., 0., 30.], ml[6., 1., 30.], sl[1., 0.01, 50.])"}, 7e-3, false,
                  /*hesseTolerance=*/1e-2),
   makeTestParams("RooLandau2", {"Landau::model(x[5., 0., 30.], ml[6., 1., 30.], sl[2.1, 0.01, 50.])"}, 7e-3, false,
                  /*hesseTolerance=*/1e-2),
   // With sl = 10, the Landau is nearly uniform over the observable window,
   // so with only 100 events the fit is unidentifiable: the minimizers stop
   // at arbitrary points in an almost flat valley, and the fitted values
   // can't be meaningfully compared. Generate more events to make the
   // minimum well-defined.
   // The Hesse tolerance is wider than for the other Landau tests: with sl =
   // 10, the model is poorly conditioned and Minuits numeric Hesse in the
   // reference fit is less accurate (the Clad Hessian was validated against
   // finite differences of the exact gradient).
   makeTestParams("RooLandau3", {"Landau::model(x[5., 0., 30.], ml[6., 1., 30.], sl[10., 0.01, 50.])"}, 7e-3, false,
                  /*hesseTolerance=*/3e-2, /*enableHessian=*/true, /*nEvents=*/10000),
   makeTestParams("RooLandau4", {"Landau::model(x[5., 0., 30.], ml[6., 1., 30.], sl[0.3, 0.01, 50.])"}, 7e-3, false,
                  /*hesseTolerance=*/1e-2),
   makeTestParams("RooLandau5", {"Landau::model(x[5., 0., 30.], ml[6., 1., 30.], sl[0.07, 0.01, 50.])"}, 7e-3, false,
                  /*hesseTolerance=*/1e-2),
   makeTestParams(
      "RooRealSumPdf1",
      {"Gaussian::gx(x[-10,10],m[0],1.0)", "Chebychev::ch(x,{0.1,0.2,-0.3})", "RealSumPdf::model({gx, ch}, {f[0,1]})"},
      6e-3, false),
   // Extended RooRealSumPdf (one coefficient per function, like in HistFactory
   // models). The expected number of events is the integral of the sum, which
   // the NLL reads after the event loop. Here, the same integral is also the
   // normalization of the pdf inside the loop, so this checks that the
   // generated integral code is placed outside the loop.
   makeTestParams("RooRealSumPdfExtended",
                  {"Gaussian::gx(x[-10,10],m[0,-3,3],1.5)", "Exponential::ex(x,-0.1)",
                   "ASUM::model(n1[100,0,1000]*gx, n2[100,0,1000]*ex)"},
                  6e-3, true),
   // Express a Gaussian as a RooFormulaVar/expr and put in a RooWrapper pdf to
   // get test coverage for RooWrapperPdf.
   makeTestParams("RooWrapperPdf",
                  {"x[-10., 10.]", "mean[1., -10., 10.]", "sigma[1., 0.1, 10.]",
                   "expr::gauss_func('std::exp(-0.5*(x - mean) * (x - mean) / (sigma * sigma))', {x, mean, sigma})",
                   "WrapperPdf::model(gauss_func)"},
                  6e-3, true),
   param12, param13);

INSTANTIATE_TEST_SUITE_P(RooFuncWrapper, FactoryTest, testValues,
                         [](testing::TestParamInfo<FactoryTest::ParamType> const &paramInfo) {
                            return paramInfo.param._name;
                         });

// https://github.com/root-project/root/issues/23724: the slope derivative of
// the RooExponential normalization integral was inaccurate for small slopes
// and zero at exactly zero slope. References from 80-digit arithmetic: for
// uniform data, the NLL gradient is 50 * I'(c) / I(c) - sum(x) and the Hessian
// 50 * (I''(c) / I(c) - (I'(c) / I(c))^2), with I(c) the integral of exp(c * x)
// over the observable range.
TEST(RooFuncWrapper, ExponentialGradientNearZeroSlope)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl{RooFit::WARNING};

   RooRealVar x{"x", "x", 140., 100., 180.};
   RooRealVar slope{"slope", "slope", -0.01, -0.1, 0.1};
   RooExponential pdf{"exponential", "exponential", x, slope};

   RooArgSet observables{x};
   RooDataSet data{"uniform_data", "uniform_data", observables};
   for (int i = 0; i < 50; ++i) {
      x.setVal(100. + (i + 0.5) * 80. / 50);
      data.add(observables);
   }

   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, RooFit::EvalBackend::Codegen())};
   auto &nllWrapper = static_cast<RooFit::Experimental::RooEvaluatorWrapper &>(*nll);
   nllWrapper.generateGradient();
   nllWrapper.generateHessian();

   struct Reference {
      double slope;
      double gradient;
      double hessian;
   };

   const std::vector<Reference> refs{{-0.001, -26.663822655592037, 26658.135500043750},
                                     {-1.497412393733355e-11, -3.9930997166222800e-7, 26666.666666666667},
                                     {0.0, 0.0, 26666.666666666667}};

   for (auto const &ref : refs) {
      slope.setVal(ref.slope);
      nll->getVal();
      double gradient = 0.;
      nll->gradient(std::span<double>{&gradient, 1});
      EXPECT_NEAR(gradient, ref.gradient, 1e-9) << "gradient at slope " << ref.slope;
      double hessian = 0.;
      nll->hessian(std::span<double>{&hessian, 1});
      EXPECT_NEAR(hessian, ref.hessian, 1e-9 * ref.hessian) << "Hessian at slope " << ref.slope;
   }
}

// The derivatives of a likelihood that is evaluated with the default backend
// are generated with the functions in RooFit::Experimental.
TEST(RooFuncWrapper, GenerateGradientAndHessian)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl{RooFit::WARNING};

   RooRealVar x{"x", "x", 0., -10., 10.};
   RooRealVar mu{"mu", "mu", 1., -10., 10.};
   RooRealVar sigma{"sigma", "sigma", 2., 0.1, 10.};
   RooGaussian pdf{"gauss", "gauss", x, mu, sigma};

   // No random data, to not change the random numbers of the other tests
   RooArgSet observables{x};
   RooDataSet data{"data", "data", observables};
   for (int i = 0; i < 50; ++i) {
      x.setVal(-4. + 0.2 * i);
      data.add(observables);
   }

   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data)};
   RooArgSet params;
   nll->getParameters(nullptr, params, /*stripDisconnected=*/false);
   const std::size_t n = params.size();
   ASSERT_EQ(n, 2u);

   std::vector<double> gradient(n);
   std::vector<double> hessian(n * n);

   // Without generated code, there are no derivatives
   EXPECT_FALSE(nll->hasGradient());
   EXPECT_THROW(nll->gradient(gradient), std::runtime_error);
   EXPECT_THROW(nll->hessian(hessian), std::runtime_error);

   RooFit::Experimental::generateGradient(*nll);
   EXPECT_TRUE(nll->hasGradient());
   EXPECT_FALSE(nll->hasHessian());
   EXPECT_THROW(nll->hessian(hessian), std::runtime_error);

   RooFit::Experimental::generateHessian(*nll);
   EXPECT_TRUE(nll->hasHessian());

   // The output needs to have the right size
   EXPECT_THROW(nll->gradient(hessian), std::invalid_argument);
   EXPECT_THROW(nll->hessian(gradient), std::invalid_argument);

   // The derivatives are in the order of the parameters
   nll->gradient(gradient);
   nll->hessian(hessian);
   const double eps = 1e-5;
   std::vector<double> gradientUp(n);
   std::vector<double> gradientDown(n);
   for (std::size_t i = 0; i < n; ++i) {
      auto &param = static_cast<RooRealVar &>(*params[i]);
      EXPECT_NEAR(gradient[i], getNumDerivative(*nll, param, RooArgSet{}, eps), 1e-6) << param.GetName();

      const double orig = param.getVal();
      param.setVal(orig + eps);
      nll->gradient(gradientUp);
      param.setVal(orig - eps);
      nll->gradient(gradientDown);
      param.setVal(orig);
      for (std::size_t j = 0; j < n; ++j) {
         EXPECT_NEAR(hessian[i + n * j], (gradientUp[j] - gradientDown[j]) / (2 * eps), 1e-6)
            << param.GetName() << ", " << params[j]->GetName();
      }
   }

   // Only functions from createNLL() or createChi2() are supported
   EXPECT_THROW(RooFit::Experimental::generateGradient(mu), std::invalid_argument);
   EXPECT_THROW(RooFit::Experimental::generateHessian(mu), std::invalid_argument);
}
