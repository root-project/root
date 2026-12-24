// Tests for RooAddPdf
// Authors: Jonas Rembser, CERN 07/2022

#include <RooAddPdf.h>
#include <RooCategory.h>
#include <RooChebychev.h>
#include <RooConstVar.h>
#include <RooCurve.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooEfficiency.h>
#include <RooExponential.h>
#include <RooExtendPdf.h>
#include <RooFit/Evaluator.h>
#include <RooFitResult.h>
#include <RooFormulaVar.h>
#include <RooGaussian.h>
#include <RooGenericPdf.h>
#include <RooHelpers.h>
#include <RooHistPdf.h>
#include <RooMsgService.h>
#include <RooPlot.h>
#include <RooPolynomial.h>
#include <RooProdPdf.h>
#include <RooRandom.h>
#include <RooRealIntegral.h>
#include <RooRealSumPdf.h>
#include <RooRealVar.h>
#include <RooUniform.h>
#include <RooWorkspace.h>

#include <RooStats/SPlot.h>

#include "../src/RooAddHelpers.h"
#include "gtest_wrapper.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

/// A component independent of a normalized observable is uniform in it.
/// Its integral over a subrange still includes that observable's range fraction (#24805).
TEST(RooAddPdf, SupplementalRangeFractions)
{
   using namespace RooFit;
   RooRealVar x("x", "", 0., 4.);
   RooRealVar y("y", "", 0., 8.);
   x.setRange("A", 0., 1.);
   y.setRange("A", 0., 4.);
   x.setRange("B", 1., 4.);
   y.setRange("B", 4., 8.);
   RooUniform px("px", "", x);
   RooUniform py("py", "", y);
   RooRealVar f("f", "", 0.5, 0., 1.);
   RooAddPdf mix("mix", "", {px, py}, {f});
   RooArgSet xy{x, y};
   std::unique_ptr<RooAbsReal> full{mix.createIntegral(xy, NormSet(xy))};
   std::unique_ptr<RooAbsReal> box{mix.createIntegral(xy, NormSet(xy), Range("A"))};
   std::unique_ptr<RooAbsReal> other{mix.createIntegral(xy, NormSet(xy), Range("B"))};
   std::unique_ptr<RooAbsReal> dx{mix.createIntegral(x, NormSet(xy), Range("A"))};
   std::unique_ptr<RooAbsReal> dy{mix.createIntegral(y, NormSet(xy), Range("A"))};
   for (double fraction : {0.5, 0.8, 0., 1.}) {
      f.setVal(fraction);
      EXPECT_DOUBLE_EQ(mix.getVal(xy), 1. / 32.);
      EXPECT_DOUBLE_EQ(full->getVal(), 1.);
      EXPECT_DOUBLE_EQ(box->getVal(), 1. / 8.);
      EXPECT_DOUBLE_EQ(other->getVal(), 3. / 8.);
      EXPECT_DOUBLE_EQ(dx->getVal(), 1. / 32.);
      EXPECT_DOUBLE_EQ(dy->getVal(), 1. / 8.);
   }
}

/// Compiled components have shape dependencies on the other observables
/// through their normalization integrals, not event-value dependencies.
TEST(RooAddPdf, SupplementalCompiledIntegral)
{
   using namespace RooFit;
   RooRealVar x("x", "", 0., 4.);
   RooRealVar y("y", "", 0., 8.);
   x.setRange("A", 0., 1.);
   y.setRange("A", 0., 4.);
   RooUniform u("u", "", x);
   RooPolynomial p("p", "", y, {RooConst(0.5)});
   RooAddPdf mix("mix", "", {u, p}, {RooConst(0.4)});
   RooArgSet xy{x, y};
   std::unique_ptr<RooAbsReal> compiled{RooFit::Detail::compileForNormSet(mix, xy)};
   RooArgSet analytic;
   int code = compiled->getAnalyticalIntegralWN(xy, analytic, nullptr, "A");
   ASSERT_NE(code, 0);
   EXPECT_TRUE(analytic.equals(xy));
   // The polynomial integrates to 8 over [0,4], and to 24 over [0,8].
   EXPECT_NEAR(compiled->analyticalIntegralWN(code, nullptr, "A"), 0.4 / 8. + 0.6 / 12., 1.e-12);
}

TEST(RooAddPdf, SupplementalRangedLikelihood)
{
   using namespace RooFit;
   RooRealVar x{"x", "", 0., 4.}, y{"y", "", 0., 8.};
   x.setRange("A", 0., 1.);
   y.setRange("A", 0., 4.);
   x.setRange("B", 2., 4.);
   y.setRange("B", 5., 8.);
   RooUniform px{"px", "", x}, py{"py", "", y};
   RooRealVar f{"f", "", 0.5, 0., 1.};
   RooAddPdf mix{"mix", "", {px, py}, {f}};
   RooArgSet xy{x, y};
   RooDataSet data{"data", "", xy};
   for (double v : {0.25, 0.75, 3.}) {
      x.setVal(v);
      y.setVal(2. * v);
      data.add(xy);
   }

   // The union is not a Cartesian product. Both components are uniform
   // over the selected area, independently of the mixture fraction.
   for (auto range : {"A", "A,B"}) {
      const bool single = std::string{range} == "A";
      std::unique_ptr<RooAbsReal> nll{mix.createNLL(data, Range(range), EvalBackend::Cpu())};
      for (double fraction : {0.2, 0.5, 0.8}) {
         f.setVal(fraction);
         EXPECT_NEAR(nll->getVal(), single ? 2 * std::log(4.) : 3 * std::log(10.), 1.e-12);
      }
   }
}

TEST(RooAddPdf, SupplementalDataProjection)
{
   using namespace RooFit;
   RooWorkspace w;
   w.factory("PROD::p(Gaussian::px(x[0,10],3,1.5),Gaussian::pz(z[-5,5],-1,1))");
   w.factory("Exponential::q(x,-0.1)");
   w.factory("SUM::model(f[0.3,0,1]*p,q)");
   w.factory("SUM::reference(f*p,PROD::qe(q,Uniform::uz(z)))");
   auto &x = *w.var("x");
   auto &z = *w.var("z");
   RooArgSet obs{x, z};
   RooDataSet data{"data", "", obs};
   for (double v : {1., 3., 5., 8.}) {
      x.setVal(v);
      z.setVal(v - 4.);
      data.add(obs);
   }

   std::unique_ptr<RooPlot> frame{z.frame()};
   data.plotOn(frame.get());
   w.pdf("reference")->plotOn(frame.get(), ProjWData(x, data), Name("explicit"));
   w.pdf("model")->plotOn(frame.get(), ProjWData(x, data), Name("implicit"));
   auto *reference = frame->getCurve("explicit");
   auto *model = frame->getCurve("implicit");
   ASSERT_NE(reference, nullptr);
   ASSERT_NE(model, nullptr);
   for (double v : {-1., 0., 3.})
      EXPECT_NEAR(model->Eval(v), reference->Eval(v), 1.e-10);
}

/// q(x) is uniform in z. Its density needs exactly one factor of 1 / width(z),
/// both in the compiled density and in the CPU likelihood.
TEST(RooAddPdf, SupplementalCpuNormalization)
{
   RooRealVar x{"x", "", 0., 10.}, z{"z", "", -5., 5.};
   RooRealVar f{"f", "", 0.3, 0., 1.};
   RooGaussian px{"px", "", x, 3., 1.5}, pz{"pz", "", z, -1., 1.};
   RooProdPdf p{"p", "", {px, pz}};
   RooExponential q{"q", "", x, RooFit::RooConst(-0.1)};
   RooAddPdf mix{"mix", "", {p, q}, {f}};
   RooArgSet obs{x, z};
   std::vector<double> xs{3., 1., 5., 8.}, zs{0., 2., -3., 1.};
   RooDataSet data{"data", "", obs};
   for (std::size_t i = 0; i < xs.size(); ++i) {
      x.setVal(xs[i]);
      z.setVal(zs[i]);
      data.add(obs);
   }

   auto compiled = RooFit::Detail::compileForNormSet<RooAbsReal>(mix, obs);
   RooFit::Evaluator evaluator{*compiled};
   evaluator.setInput("x", xs, false);
   evaluator.setInput("z", zs, false);
   std::unique_ptr<RooAbsReal> nll{mix.createNLL(data, RooFit::EvalBackend::Cpu())};
   for (double fraction : {0.3, 0.8, 0.3}) {
      f.setVal(fraction);
      const auto values = evaluator.run();
      ASSERT_EQ(values.size(), xs.size());
      double expectedNll = 0.;
      for (std::size_t i = 0; i < xs.size(); ++i) {
         x.setVal(xs[i]);
         z.setVal(zs[i]);
         const double expected = fraction * p.getVal(obs) + (1. - fraction) * q.getVal(obs) / (z.getMax() - z.getMin());
         EXPECT_NEAR(values[i], expected, 1.e-12);
         expectedNll -= std::log(expected);
      }
      EXPECT_NEAR(nll->getVal(), expectedNll, 1.e-12);
   }
}

TEST(RooAddPdf, SupplementalCoefficientDependency)
{
   RooRealVar x{"x", "", 0., 4.}, y{"y", "", 0., 8.};
   RooUniform px{"px", "", x}, py{"py", "", y};
   RooFormulaVar f{"f", "0.1*@0", y};
   RooAddPdf mix{"mix", "", {px, py}, {f}};
   RooArgSet xy{x, y};
   // The coefficient depends on y: the first term isn't constant in y.
   AddCacheElem cache{mix, mix.pdfList(), mix.coefList(), &xy, &xy, {}, "", 0};
   EXPECT_DOUBLE_EQ(cache.supplementalVolume(0, nullptr), 1.);
   EXPECT_DOUBLE_EQ(cache.supplementalVolume(1, nullptr), 4.);
}

TEST(RooAddPdf, SupplementalProductNormalization)
{
   RooWorkspace w;
   w.factory("PROD::p(Gaussian::px(x[0,10],3,1.5),Gaussian::pz(z[-5,5],-1,1))");
   w.factory("Exponential::q(x,-0.1)");
   w.factory("SUM::model(f[0.3,0,1]*p,q)");
   w.factory("SUM::reference(f*p,PROD::qe(q,Uniform::uz(z)))");
   w.factory("Gaussian::weight(x,4,2)");
   auto *model = w.factory("PROD::prodModel(weight,model)");
   auto *reference = w.factory("PROD::prodReference(weight,reference)");
   ASSERT_TRUE(model && reference);
   auto &x = *w.var("x");
   auto &z = *w.var("z");
   RooArgSet obs{x, z};
   // The product integrates z with only x in the normalization set.
   // Its missing dimension must still contribute the full width.
   for (double v : {1., 3., 5., 8.}) {
      x.setVal(v);
      z.setVal(v - 4.);
      EXPECT_NEAR(w.pdf("prodModel")->getVal(obs), w.pdf("prodReference")->getVal(obs), 1.e-8);
   }
}

TEST(RooAddPdf, SupplementalCategoryIntegral)
{
   using namespace RooFit;
   RooRealVar x("x", "", 0., 4.);
   RooCategory cat("cat", "", {{"pass", 1}, {"fail", 0}, {"other", 2}});
   cat.setRange("A", "pass,fail");
   x.setRange("A", 0., 1.);
   RooUniform u("u", "", x);
   RooEfficiency tag("tag", "", RooConst(0.7), cat, "pass");
   // Select the component uniform in the category, independently of
   // how RooEfficiency itself integrates a subset of its states.
   RooAddPdf mix("mix", "", {u, tag}, {RooConst(1.)});
   RooArgSet obs{x, cat};
   std::unique_ptr<RooAbsReal> box{mix.createIntegral(obs, NormSet(obs), Range("A"))};
   EXPECT_NEAR(box->getVal(), 1. / 6., 1.e-12);
}

/// Compare implicit and explicit uniform factors as the shape and yields change.
TEST(RooAddPdf, SupplementalRangeYields)
{
   using namespace RooFit;
   RooRealVar x("x", "", 0., 4.);
   RooRealVar y("y", "", 0., 4.);
   for (auto *v : {&x, &y}) {
      v->setRange("A", 0., 1.);
      v->setRange("B", 2., 4.);
   }
   RooUniform u("u", "", x);
   RooUniform v("v", "", y);
   RooRealVar slope("slope", "", 0.5, 0., 4.);
   RooPolynomial p("p", "", y, {slope});
   RooRealVar a("a", "", 300., 0., 2000.);
   RooRealVar b("b", "", 500., 0., 2000.);
   RooAddPdf mix("mix", "", {u, p}, {a, b});
   RooProdPdf uv("uv", "", {u, v});
   RooProdPdf up("up", "", {u, p});
   RooAddPdf expanded("expanded", "", {uv, up}, {a, b});
   RooArgSet xy{x, y};
   mix.fixCoefNormalization(xy);
   std::unique_ptr<RooAbsReal> boxes{mix.createIntegral(xy, NormSet(xy), Range("A,B"))};
   std::unique_ptr<RooAbsReal> reference{expanded.createIntegral(xy, NormSet(xy), Range("A,B"))};
   for (double k : {0.5, 3., 0.}) {
      slope.setVal(k);
      for (double yield : {300., 900.}) {
         a.setVal(yield);
         // The uniform component accepts 5/16. Integrate 1+k*y in
         // each y window, weighted by the corresponding x width fraction.
         const double accepted = yield * 5. / 16. + 500. * ((1. + k / 2.) / 4. + (2. + 6. * k) / 2.) / (4. + 8. * k);
         EXPECT_NEAR((yield + 500.) * boxes->getVal(), accepted, 1.e-10);
         EXPECT_NEAR(boxes->getVal(), reference->getVal(), 1.e-12);
      }
   }
}

/// Verify that sPlot does work with a RooAddPdf. This reproduces GitHub issue
/// #10869, where creating an SPlot from a RooAdPdf unreasonably changed the
/// parameter values because of RooAddPdf normalization issue. The reproducer
/// is taken from the GitHub issue thread, with the plotting part removed.
TEST(RooAddPdf, TestSPlot)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;

   // mass model: linear combination of two Gaussians of different widths
   ws.factory("Gaussian::mZModel1(invMass[0., 200.], mZ[91.2, 0., 200.], sigmaZ[2, 0.1, 10])");
   ws.factory("Gaussian::mZModel2(invMass[0., 200.], mZ[91.2, 0., 200.], sigmaZ2[1.5, 0.01, 10])");
   ws.factory("SUM::mZModel(frac_1a[0.5] * mZModel1, mZModel2)");

   // isolation model for Z-boson.  Only used to generate toy MC.
   ws.factory("Exponential::zIsolationModel(isolation[0., 20.], zIsolDecayConst[-1])");

   // make the combined Z model
   ws.factory("PROD::zModel(mZModel, zIsolationModel)");

   // mass model for QCD.
   ws.factory("Exponential::qcdMassModel(invMass, qcdMassDecayConst[-0.01, -100, 100])");

   // isolation model for QCD.
   ws.factory("Exponential::qcdIsolationModel(isolation, qcdIsolDecayConst[-0.1])");

   // make the 2D QCD model
   ws.factory("PROD::qcdModel(qcdMassModel, qcdIsolationModel)");

   // now make the combined model
   // this is the 2D model for generation only
   ws.factory("SUM::model_gen(zYield[300, 0., 10000] * zModel, qcdYield[2700, 0., 10000] * qcdModel)");
   // this is the mass model for the fit only
   ws.factory("SUM::model(zYield[300, 0., 10000] * mZModel, qcdYield[2700, 0., 10000] * qcdMassModel)");

   RooRealVar &invMass = *ws.var("invMass");
   RooRealVar &isolation = *ws.var("isolation");
   RooRealVar &zYield = *ws.var("zYield");
   RooRealVar &qcdYield = *ws.var("qcdYield");
   RooAbsPdf &model_gen = *ws.pdf("model_gen");
   RooAbsPdf &model = *ws.pdf("model");

   // make the toy data
   std::unique_ptr<RooDataSet> data{model_gen.generate({invMass, isolation}, RooFit::Name("mygendataset"))};

   // fit the model to the data.
   model.fitTo(*data, RooFit::Extended(), RooFit::PrintLevel(-1));

   const double valYieldBefore = zYield.getVal();

   // fix the parameters that are not yields before doing the sPlot
   ws.var("qcdMassDecayConst")->setConstant(true);
   ws.var("sigmaZ")->setConstant(true);
   ws.var("sigmaZ2")->setConstant(true);
   ws.var("mZ")->setConstant(true);

   RooStats::SPlot("sData", "An SPlot", *data, &model, {zYield, qcdYield});

   const double valYieldAfter = zYield.getVal();

   EXPECT_NEAR(valYieldAfter, valYieldBefore, 1e-1)
      << "Doing the SPlot should not change parameter values by orders of magnitudes!";
}

/// Test with the reproducer from GitHub issue #10988 that reported a caching
/// issues of RooAddPdf integrals.
TEST(RooAddPdf, Issue10988)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   RooWorkspace w1;
   w1.factory("x[3., 0., 10.]");
   w1.var("x")->setRange("range_int", 0., 4.);
   w1.factory("AddPdf::sum(Gaussian(x, mean1[1.], sigma1[2., 0.1, 10.]),"
              "Gaussian(x, mean2[5.], sigma2[10., 0.1, 10.]), coef[0.3])");
   RooWorkspace w2(w1);

   auto &pdf1 = *static_cast<RooAddPdf *>(w1.pdf("sum"));
   auto &pdf2 = *static_cast<RooAddPdf *>(w2.pdf("sum"));
   auto &x1 = *w1.var("x");
   auto &x2 = *w2.var("x");

   // Call createIntegral on workspace w1 only. It's important that this
   // integral lives longer than "integral1" to reproduce the problem.
   std::unique_ptr<RooAbsReal> integral0{pdf1.createIntegral(x1, NormSet(x1), Range("range_int"))};
   double val0 = integral0->getVal();

   x1.setRange("fixCoefRange", 0., 1.);
   pdf1.fixCoefRange("fixCoefRange");
   x2.setRange("fixCoefRange", 0., 1.);
   pdf2.fixCoefRange("fixCoefRange");

   std::unique_ptr<RooAbsReal> integral1{pdf1.createIntegral(x1, NormSet(x1), Range("range_int"))};
   double val1 = integral1->getVal();
   std::unique_ptr<RooAbsReal> integral2{pdf2.createIntegral(x2, NormSet(x2), Range("range_int"))};
   double val2 = integral2->getVal();

   // Check that the integrals have different values, now that the coefficient
   // range was fixed to a different one.
   EXPECT_NE(val0, val1);
   EXPECT_EQ(val1, val2);
}

/// Check that the treatment of recursive coefficients works correctly.
TEST(RooAddPdf, RecursiveCoefficients)
{
   using namespace RooFit;

   RooWorkspace ws;
   ws.factory("Gaussian::g1(x[0, 0, 20], 3.0, 1.0)");
   ws.factory("Gaussian::g2(x, 9.0, 1.0)");
   ws.factory("Gaussian::g3(x, 15.0, 1.0)");

   RooRealVar &x = *ws.var("x");

   RooAbsPdf &g1 = *ws.pdf("g1");
   RooAbsPdf &g2 = *ws.pdf("g2");
   RooAbsPdf &g3 = *ws.pdf("g3");

   // A regular RooAddPdf
   RooAddPdf model1{"model1", "model1", {g1, g2, g3}, {RooConst(1. / 3), RooConst(1. / 3)}};

   // A RooAddPdf with recursive coefficients that should be mathematically equivalent
   RooAddPdf model2{"model2", "model2", {g1, g2, g3}, {RooConst(1. / 3), RooConst(0.5)}, true};

   std::unique_ptr<RooPlot> plot{x.frame()};

   model1.plotOn(plot.get(), LineColor(kBlue), Name("model1"));
   model2.plotOn(plot.get(), LineColor(kRed), LineStyle(kDashed), Name("model2"));

   auto curve1 = plot->getCurve("model1");
   auto curve2 = plot->getCurve("model2");

   EXPECT_TRUE(curve2->isIdentical(*curve1));
}

class ProjCacheTest : public testing::TestWithParam<std::tuple<bool>> {
   void SetUp() override
   {
      _fixCoefNormalization = std::get<0>(GetParam());
      _changeMsgLvl = std::make_unique<RooHelpers::LocalChangeMsgLevel>(RooFit::WARNING);
   }

   void TearDown() override { _changeMsgLvl.reset(); }

protected:
   bool _fixCoefNormalization = false;

private:
   std::unique_ptr<RooHelpers::LocalChangeMsgLevel> _changeMsgLvl;
};

/// Verify that the coefficient projection works for different configurations
/// of the RooAddPdf.
TEST_P(ProjCacheTest, Test)
{
   RooRealVar x{"x", "x", 0, 4};
   x.setBins(4);
   x.setRange("B1", 0, 2);
   x.setRange("B2", 2, 4);
   x.setRange("FULL", 0, 4);

   RooDataHist dataHist1{"dh1", "dh1", x};
   RooDataHist dataHist2{"dh2", "dh2", x};

   for (int i = 0; i < 4; ++i) {
      dataHist1.set(i, i + 1, 0.0);
      dataHist2.set(i, 4. - i, 0.0);
   }

   RooHistPdf pdf1{"pdf1", "pdf1", x, dataHist1};
   RooHistPdf pdf2{"pdf2", "pdf2", x, dataHist2};

   RooRealVar frac{"frac", "frac", 0.5, 0, 1};

   RooAddPdf pdf{"pdf", "pdf", {pdf1, pdf2}, frac};

   RooArgSet normSet{x};

   x.setRange(2, 4);
   pdf.fixCoefRange("FULL");
   if (_fixCoefNormalization) {
      pdf.fixCoefNormalization(normSet);
   }

   x.setVal(2.5);
   EXPECT_FLOAT_EQ(pdf.getVal(normSet), 0.5);
   x.setVal(3.5);
   EXPECT_FLOAT_EQ(pdf.getVal(normSet), 0.5);
}

INSTANTIATE_TEST_SUITE_P(RooAddPdf, ProjCacheTest,
                         testing::Values(ProjCacheTest::ParamType{false}, ProjCacheTest::ParamType{true}),
                         [](testing::TestParamInfo<ProjCacheTest::ParamType> const &paramInfo) {
                            std::stringstream ss;
                            ss << (std::get<0>(paramInfo.param) ? "fixCoefNorm" : "floatingCoefNorm");
                            return ss.str();
                         });

/// Verify that if we change the normalization set of a server to a RooAddPdf,
/// the projection caches in the RooAddPdf are cleared correctly.
TEST(RooAddPdf, ResetServerNormRange)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("PROD::sig(Polynomial(x[-10, 10], {0.0, 0.0, 1.0}, 0), Polynomial(y[-10, 10], {}))");
   ws.factory("PROD::bkg(Polynomial(x, {}), Polynomial(y, {}))");
   ws.factory("SUM::model(f[0.5, 0, 1] * sig, bkg)");
   ws.factory("SUM::modelFixed(f * sig, bkg)");
   ws.factory("EXPR::modelRef('f * 3.0/2000. * x * x + (1 - f) / 20.', {x, f})");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");

   RooAddPdf &model = static_cast<RooAddPdf &>(*ws.pdf("model"));
   RooAddPdf &modelFixed = static_cast<RooAddPdf &>(*ws.pdf("modelFixed"));
   RooAbsPdf &modelRef = *ws.pdf("modelRef");

   x.setRange("SIG", 0.0, +1.0);
   y.setRange("SIG", 0.0, +1.0);

   x.setRange("FULL", -10.0, +10.0);
   y.setRange("FULL", -10.0, +10.0);

   RooArgSet normSet1{x, y};
   RooArgSet normSet2{x, y};

   const char *fitRange = "SIG";

   // We do the comparison also for a model where the normalization is fixed
   modelFixed.fixCoefNormalization(normSet1);
   modelFixed.fixCoefRange("FULL");

   // First we set the normalization range only for the RooAddPdf...
   model.setNormRange(fitRange);
   modelFixed.setNormRange(fitRange);
   modelRef.setNormRange(fitRange);

   const double val1 = model.getVal(normSet1);
   const double val1fixed = modelFixed.getVal(normSet1);
   const double val1ref = modelRef.getVal(normSet1);

   // ... then also for its servers
   for (auto *pdf : static_range_cast<RooAbsPdf *>(ws.allPdfs())) {
      pdf->setNormRange(fitRange);
   }

   // We first use the same normalization set to re-evaluate, then a different
   // one to confuse to first trigger the cache and then have a another
   // reference.
   const double val2 = model.getVal(normSet1);
   const double val3 = model.getVal(normSet2);
   const double val2fixed = modelFixed.getVal(normSet1);
   const double val3fixed = modelFixed.getVal(normSet2);
   const double val2ref = modelRef.getVal(normSet1);
   const double val3ref = modelRef.getVal(normSet2);

   EXPECT_FLOAT_EQ(val1, val1ref);
   EXPECT_FLOAT_EQ(val1fixed, val1ref);
   EXPECT_FLOAT_EQ(val2, val2ref);
   EXPECT_FLOAT_EQ(val2fixed, val2ref);
   EXPECT_FLOAT_EQ(val3, val3ref);
   EXPECT_FLOAT_EQ(val3fixed, val3ref);
}

/// Reproduces the former issue where the ranged projection of a RooAddPdf with
/// binned PDFs got normalisation wrong:
/// https://sft.its.cern.ch/jira/browse/ROOT-10483.
TEST(RooAddPdf, ROOT10483)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;

   // Create model
   ws.factory("PROD::sig(Gaussian(x[-5,5], 0.0, 1.0), Gaussian(y[-5,5], 0.0, 1.0), Gaussian(z[-5,5], 0.0, 1.0))");
   ws.factory("PROD::bkg(Polynomial(x, {-0.1, 0.004}), Polynomial(y, {0.1, -0.004}), Polynomial(z, {}))");
   ws.factory("SUM::model(fsig[0.1, 0.0, 1.0] * sig, bkg)");

   RooAbsPdf &gz = *ws.pdf("sig_3");
   RooAbsPdf &sig = *ws.pdf("sig");
   RooAbsPdf &bkg = *ws.pdf("bkg");
   RooAbsPdf &model = *ws.pdf("model");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");
   RooRealVar &z = *ws.var("z");
   RooRealVar &fsig = *ws.var("fsig");

   const int nEvents = 20000;

   // Create RooHistPdf for signal shape
   std::unique_ptr<RooDataSet> signalData{sig.generate({x, y, z}, nEvents)};

   x.setBins(40);
   y.setBins(40);

   RooDataHist dh("dh", "binned version of d", {x, y}, *signalData);
   RooHistPdf sigXYhist("sig_xy_hist", "sig_xy_hist", {x, y}, dh);
   RooProdPdf sigHist("sig_hist", "sig_hist", {sigXYhist, gz});
   RooAddPdf modelHist("model_hist", "model_hist", {sigHist, bkg}, fsig);

   std::unique_ptr<RooDataSet> data{model.generate({x, y, z}, nEvents)};

   y.setRange("sigRegion", -1, 1);
   z.setRange("sigRegion", -1, 1);

   std::unique_ptr<RooPlot> frame{x.frame(RooFit::Bins(40))};

   data->plotOn(frame.get(), RooFit::CutRange("sigRegion"));
   modelHist.plotOn(frame.get(), RooFit::ProjectionRange("sigRegion"));

   // If the normalization in the plot is right, the reduced chi-square of the
   // the plot will be good (i.e. less than one) as the data was directly
   // sampled from the model.
   EXPECT_LE(frame->chiSquare(), 1.0);
}

/// If you add components where each component only depends on a subset of the
/// union set of the observables, the RooAddPdf should understand that the
/// component is uniform in the missing observables. This is validated in the
/// following test for both the getVal() interface and evaluation with the
/// RooFit::Evaluator.
TEST(RooAddPdf, ImplicitDimensions)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   RooRealVar x{"x", "x", 5, 0, 10};
   RooRealVar y{"y", "y", 5, 0, 10};

   // Define the PDFs such that they explicitly depend on only one of the
   // observables each. This means the RooAddPdf needs to figure out itself
   // that in the other dimensions (y for uniformX and x for uniformY), the
   // distribution is implicitly uniform.
   RooGenericPdf uniformX{"uniform_x", "x - x + 1.0", x};
   RooGenericPdf uniformY{"uniform_y", "y - y + 1.0", y};

   RooAddPdf pdf{"pdf", "pdf", {uniformX, uniformY}, {RooConst(0.5)}};

   RooArgSet normSet{x, y};

   std::unique_ptr<RooAbsReal> pdfCompiled{RooFit::Detail::compileForNormSet(pdf, normSet)};
   RooFit::Evaluator evaluator{*pdfCompiled};

   pdf.fixAddCoefNormalization(normSet);
   pdfCompiled->fixAddCoefNormalization(normSet);

   // A uniform distribution in x and y should have this value everywhere,
   // given our limits for x and y.
   const double refVal = 0.01;

   EXPECT_DOUBLE_EQ(pdf.getVal(normSet), refVal);
   EXPECT_DOUBLE_EQ(evaluator.run()[0], refVal);
}

// Make sure that there are no superfluous integrals when one does a ranged
// with equivalent coefficient reference range.
// Covers GitHub issue 12645.
TEST(RooAddPdf, IntegralsForRangedFitWithIdenticalCoefRange)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   RooRealVar x("x", "", 0, 1);

   RooGaussian g("g", "", x, 0.5, 0.2);
   RooUniform u("u", "", x);

   RooRealVar f("f", "", 0.5, 0, 1);
   RooAddPdf a("a", "", {g, u}, {f});

   std::unique_ptr<RooAbsData> dt{a.generate(x, 1000)};

   x.setRange("limited", 0.2, 0.8);

   std::unique_ptr<RooAbsReal> nll{a.createNLL(*dt, Range("limited"), SumCoefRange("limited"), EvalBackend("cpu"))};

   RooArgList nodes;
   nll->treeNodeServerList(&nodes);

   int iIntegrals = 0;

   for (auto *arg : nodes) {
      if (dynamic_cast<RooRealIntegral const *>(arg)) {
         ++iIntegrals;
      }
   }

   // We expect only two integral objects: one normalization integral for each
   // of the component pdfs.
   EXPECT_EQ(iIntegrals, 2);
}

// Verify that likelihoods for Pdfs with recursive fractions can be created.
// Covers GitHub issues #21635 and #2144.
TEST(RooAddPdf, NLLWithRecursiveFractions)
{
    // Create observables
    RooRealVar x("x", "x", -8, 8);

    // Construct signal pdf
    RooRealVar mean("mean", "mean", 0, -8, 8);
    RooRealVar sigma("sigma", "sigma", 0.3, 0.1, 10);
    RooGaussian gx("gx", "gx", x, mean, sigma);

    // Construct background pdf
    RooRealVar a0("a0", "a0", -0.1, -1, 1);
    RooRealVar a1("a1", "a1", 0.004, -1, 1);
    RooChebychev px("px", "px", x, RooArgList(a0, a1));

    // Construct composite pdf
    RooRealVar b("b", "b", 200, 0.0, 10000);
    RooRealVar s("s", "s", 800, 0.0, 10000);
    RooRealVar f("f", "f", 0.5, 0.0, 1.0);
    RooAddPdf model("model", "model", RooArgList(gx, px), RooArgList(f), true);

    std::unique_ptr<RooDataSet> data{model.generate(RooArgSet(x), 1000)};

    std::unique_ptr<RooAbsReal> nll{model.createNLL(*data)};
}

/// Extended fit over multiple disjoint 2D ranges with the new backend.
///
/// Regression test for a bug reported on the ROOT forum ("Possible bug in 2D
/// multi-range extended fit with EvalBackend(\"cpu\")"): the extended term
/// used the reciprocal of the full-range component integral, which is not
/// the fraction inside the fit ranges for components whose normalization
/// doesn't trivially factor over the observable union, like the RooProdPdf
/// of two Gaussians here (union of sideband boxes spans the full axes).
///
/// Reference NLL values and yields are computed with plain math from the
/// analytic model: fractions and shape normalization follow from erf() and
/// logarithms only, without RooFit likelihood machinery.
TEST(RooAddPdf, MultiRangeExtendedFit)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl{RooFit::WARNING};

   using namespace RooFit;

   RooRealVar x{"x", "x", -5.0, 5.0};
   RooRealVar y{"y", "y", -5.0, 5.0};
   RooArgSet obs{x, y};

   // Signal: product of two unit Gaussians, narrow compared to range.
   RooRealVar mu{"mu", "mu", 0.0};
   RooRealVar sigma{"sigma", "sigma", 1.0};
   RooGaussian gx{"gx", "gx", x, mu, sigma};
   RooGaussian gy{"gy", "gy", y, mu, sigma};
   RooProdPdf g{"g", "g", {gx, gy}};
   RooUniform u{"u", "u", obs};

   const double nGTrue = 12000.0;
   const double nUTrue = 3000.0;
   RooRealVar ng{"ng", "ng", nGTrue, 0.0, 30000.0};
   RooRealVar nu{"nu", "nu", nUTrue, 0.0, 30000.0};
   RooAddPdf model{"model", "model", {g, u}, {ng, nu}};

   // Eight "sideband" boxes of a 3x3 grid, excluding the central box.
   const double bounds[4] = {-5.0, -2.0, 2.0, 5.0};
   std::string rangeArg;
   for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
         if (i == 1 && j == 1)
            continue;
         std::string name = "sb" + std::to_string(i) + std::to_string(j);
         x.setRange(name.c_str(), bounds[i], bounds[i + 1]);
         y.setRange(name.c_str(), bounds[j], bounds[j + 1]);
         if (!rangeArg.empty())
            rangeArg += ",";
         rangeArg += name;
      }
   }

   RooRandom::randomGenerator()->SetSeed(12345);
   std::unique_ptr<RooDataSet> data{model.generate(obs, 15000)};

   // Closed-form reference values. Gaussian truncated to [-5, 5].
   const double truncation = std::erf(5.0 / std::sqrt(2.0));

   // Component fractions inside the union of sideband ranges. 1D central-box
   // probability for the Gaussian: erf(2/sqrt(2))/truncation; the uniform
   // fraction is the area ratio.
   const double probCentral1D = std::erf(2.0 / std::sqrt(2.0)) / truncation;
   const double fG = 1.0 - probCentral1D * probCentral1D;
   const double fU = 1.0 - (4.0 * 4.0) / (10.0 * 10.0);
   const double sqrtTwoPi = std::sqrt(8.0 * std::atan(1.0));
   auto gaussVal = [&](double v) { return std::exp(-0.5 * v * v) / (sqrtTwoPi * truncation); };
   const double uVal = 1.0 / (10.0 * 10.0);

   // Shape part of the reference NLL at the true parameter values.
   const double nExpTrue = nGTrue * fG + nUTrue * fU;
   double nSB = 0.0;
   double nllShapeRef = 0.0;
   for (int i = 0; i < data->numEntries(); ++i) {
      const RooArgSet *row = data->get(i);
      const double xv = row->getRealValue("x");
      const double yv = row->getRealValue("y");
      if (std::abs(xv) <= 2.0 && std::abs(yv) <= 2.0)
         continue;
      nSB += 1.0;
      const double modelVal = (nGTrue * gaussVal(xv) * gaussVal(yv) + nUTrue * uVal) / nExpTrue;
      nllShapeRef -= std::log(modelVal);
   }
   // Extended term without offsetting: nExpected - nObserved * ln(nExpected).
   const double nllExtendedRef = nllShapeRef + nExpTrue - nSB * std::log(nExpTrue);

   // With the bug, the extended term used fractions (1.0, 0.84) instead of
   // (fG, fU), shifting the NLL by ~2500 units.
   std::unique_ptr<RooAbsReal> nllExtended{
      model.createNLL(*data, Range(rangeArg.c_str()), Extended(true), EvalBackend("cpu"), Offset(false))};
   EXPECT_NEAR(nllExtended->getVal(), nllExtendedRef, 1e-8 * std::abs(nllExtendedRef));

   // Also verify the fitted yields: expected sideband events must match the
   // actual count, and yields must be close to the truth. With the bug, the
   // expected count was a factor ~4 too low.
   std::unique_ptr<RooFitResult> res{
      model.fitTo(*data, Range(rangeArg.c_str()), Extended(true), EvalBackend("cpu"), Save(), PrintLevel(-1))};
   const double nGFit = ng.getVal();
   const double nUFit = nu.getVal();
   const double expectedSB = nGFit * fG + nUFit * fU;

   // Tolerances far above the statistical fluctuation scale: the bug caused
   // a factor ~4 deviation, so these clearly discriminate.
   EXPECT_NEAR(expectedSB, nSB, 0.1 * nSB);
   EXPECT_NEAR(nGFit, nGTrue, 0.1 * nGTrue);
   EXPECT_NEAR(nUFit, nUTrue, 0.1 * nUTrue);
}

/// Test that we get the right expectedEvents() in conditional fits when
/// getting the expected number of events from the coefficients.
TEST(RooAddPdf, ConditionalExpectedEventsFromCoefs)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   const double yInterval = 5.0;

   // Create observables
   RooRealVar x("x", "x", 0, 5);
   RooRealVar y("y", "y", 0, yInterval);

   // Create uniform signal and background
   RooPolynomial gx("gx", "gx", x);
   RooPolynomial gy("gy", "gy", y);
   RooProdPdf sig("sig", "sig", RooArgSet(gx, gy));
   RooPolynomial ux("ux", "ux", x);
   RooPolynomial uy("uy", "uy", y);
   RooProdPdf bkg("bkg", "bkg", RooArgSet(ux, uy));

   // Create composite pdf sig+bkg
   RooRealVar nsig("nsig", "", 100, 0., 1000.);
   RooRealVar nbkg("nbkg", "", 1000, 0., 10000.);
   RooAddPdf model("model", "model", {sig, bkg}, {nsig, nbkg});

   RooArgSet nsetX{x};
   RooArgSet nsetXY{x, y};

   // As necessary for conditional fits, we need to fix the coefficient
   // normalization set to the union set of the observables and conditional
   // observables.
   model.fixAddCoefNormalization(nsetXY);

   // Test both the method to get expectedEvents directly, and the method that
   // returns a RooAbsReal representing the expected number of events.
   const double nExpected = model.expectedEvents(&nsetXY);
   std::unique_ptr<RooAbsReal> nExpectedArg = model.createExpectedEventsFunc(&nsetXY);

   // In conditional fits, the conditional observable is taken out of the
   // normalization set.
   const double nExpectedConditional = model.expectedEvents(&nsetX);
   std::unique_ptr<RooAbsReal> nExpectedConditionalArg = model.createExpectedEventsFunc(&nsetX);

   // Since we don't integrate the uniform expected events over the conditional
   // observable y, we expect there to be a factor ymax - ymin.
   EXPECT_DOUBLE_EQ(nExpectedConditional * yInterval, nExpected);

   EXPECT_DOUBLE_EQ(nExpectedArg->getVal(), nExpected);
   EXPECT_DOUBLE_EQ(nExpectedConditionalArg->getVal(), nExpectedConditional);
}

/// Test that we get the right expectedEvents() in conditional fits when
/// getting the expected number of events from the component pdfs.
TEST(RooAddPdf, ConditionalExpectedEventsFromPdfs)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   // Observables
   RooRealVar x("x", "x", 0, 5);
   RooRealVar y("y", "y", 0, 5);

   // Yield functions: uniform yield that artificially depends on x and y
   // because RooRealSumPdf::expectedEvents() uses the normalization integrals
   // as the expected events via getNorm(nset). As getNorm() strips away the
   // observables the pdf doesn't depend on (different from
   // createIntegral(nset)), we would not get the desired expected events of
   // xmax-xmin and ymax-ymin if we would not do this trick.
   RooFormulaVar yieldSig{"yield_sig", "1 + x - x + y - y", {x, y}};
   RooFormulaVar yieldBkg{"yield_bkg", "1 + x - x + y - y", {x, y}};

   RooRealSumPdf pdfSig{"pdf_sig", "", yieldSig, RooArgList{1.0}, true};
   RooRealSumPdf pdfBkg{"pdf_bkg", "", yieldBkg, RooArgList{1.0}, true};

   RooAddPdf pdf{"pdf", "", {pdfSig, pdfBkg}};

   RooArgSet nsetX{x};
   RooArgSet nsetXY{x, y};

   // As necessary for conditional fits, we need to fix the coefficient
   // normalization set to the union set of the observables and conditional
   // observables.
   pdf.fixAddCoefNormalization(nsetXY);

   // Test both the method to get expectedEvents directly, and the method that
   // returns a RooAbsReal representing the expected number of events.
   double nSig = pdfSig.expectedEvents(&nsetXY);
   double nBkg = pdfBkg.expectedEvents(&nsetXY);
   double nSum = pdf.expectedEvents(&nsetXY);
   std::unique_ptr<RooAbsReal> nSigArg = pdfSig.createExpectedEventsFunc(&nsetXY);
   std::unique_ptr<RooAbsReal> nBkgArg = pdfBkg.createExpectedEventsFunc(&nsetXY);
   std::unique_ptr<RooAbsReal> nSumArg = pdf.createExpectedEventsFunc(&nsetXY);

   // In conditional fits, the conditional observable is taken out of the
   // normalization set.
   double nSigCond = pdfSig.expectedEvents(&nsetX);
   double nBkgCond = pdfBkg.expectedEvents(&nsetX);
   double nSumCond = pdf.expectedEvents(&nsetX);
   std::unique_ptr<RooAbsReal> nSigCondArg = pdfSig.createExpectedEventsFunc(&nsetX);
   std::unique_ptr<RooAbsReal> nBkgCondArg = pdfBkg.createExpectedEventsFunc(&nsetX);
   std::unique_ptr<RooAbsReal> nSumCondArg = pdf.createExpectedEventsFunc(&nsetX);

   // We expect that the expected events of the AddPdf is the sum of the
   // components expectedEvents(), for both normalization sets.
   EXPECT_DOUBLE_EQ(nSum, nSig + nBkg);
   EXPECT_DOUBLE_EQ(nSumCond, nSigCond + nBkgCond);

   EXPECT_DOUBLE_EQ(nSigArg->getVal(), nSig);
   EXPECT_DOUBLE_EQ(nBkgArg->getVal(), nBkg);
   EXPECT_DOUBLE_EQ(nSumArg->getVal(), nSum);
   EXPECT_DOUBLE_EQ(nSigCondArg->getVal(), nSigCond);
   EXPECT_DOUBLE_EQ(nBkgCondArg->getVal(), nBkgCond);
   EXPECT_DOUBLE_EQ(nSumCondArg->getVal(), nSumCond);
}

/// Test that a model where some components are grouped in a nested extended
/// RooAddPdf gives the same conditional pdf and the same expected number of
/// events as the equivalent "flat" RooAddPdf. This only works if
/// RooAddPdf::expectedEvents() transforms the coefficients from the reference
/// normalization set to the requested one, because the outer RooAddPdf takes
/// its coefficients from the expectedEvents() of the inner one.
TEST(RooAddPdf, ConditionalExpectedEventsNestedVsFlat)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0, 10};
   RooRealVar y{"y", "y", 0, 1};

   RooArgSet nsetX{x};
   RooArgSet nsetXY{x, y};

   // Two signal components and one background component, each with a different
   // dependence on the conditional observable y.
   RooRealVar mean1{"mean1", "", 5.0};
   RooRealVar sigma1{"sigma1", "", 1.0};
   RooGaussian gx1{"gx1", "", x, mean1, sigma1};
   RooRealVar cy1{"cy1", "", -3.0};
   RooExponential ey1{"ey1", "", y, cy1};
   RooProdPdf sig1{"sig1", "", {gx1, ey1}};

   RooRealVar mean2{"mean2", "", 7.0};
   RooRealVar sigma2{"sigma2", "", 0.8};
   RooGaussian gx2{"gx2", "", x, mean2, sigma2};
   RooRealVar cy2{"cy2", "", -1.0};
   RooExponential ey2{"ey2", "", y, cy2};
   RooProdPdf sig2{"sig2", "", {gx2, ey2}};

   RooRealVar cx{"cx", "", -0.2};
   RooExponential ex{"ex", "", x, cx};
   RooPolynomial uy{"uy", "", y};
   RooProdPdf bkg{"bkg", "", {ex, uy}};

   RooRealVar nsig1{"nsig1", "", 300.0};
   RooRealVar nsig2{"nsig2", "", 200.0};
   RooRealVar nbkg{"nbkg", "", 700.0};

   // The model with all components in the same RooAddPdf.
   RooAddPdf flat{"flat", "", {sig1, sig2, bkg}, {nsig1, nsig2, nbkg}};
   flat.fixCoefNormalization(nsetXY);

   // The equivalent model, with the two signals grouped in an inner RooAddPdf.
   RooAddPdf inner{"inner", "", {sig1, sig2}, {nsig1, nsig2}};
   inner.fixCoefNormalization(nsetXY);
   RooExtendPdf ebkg{"ebkg", "", bkg, nbkg};
   RooAddPdf nested{"nested", "", {inner, ebkg}};

   // Reference values, computed from the component pdfs normalized over the
   // full set of observables: the intensity lambda(x, y) and its integral over
   // the observables that are not conditional.
   std::unique_ptr<RooAbsReal> sig1IntX{sig1.createIntegral(nsetX, nsetXY)};
   std::unique_ptr<RooAbsReal> sig2IntX{sig2.createIntegral(nsetX, nsetXY)};
   std::unique_ptr<RooAbsReal> bkgIntX{bkg.createIntegral(nsetX, nsetXY)};

   auto refExpectedEvents = [&]() {
      return nsig1.getVal() * sig1IntX->getVal() + nsig2.getVal() * sig2IntX->getVal() +
             nbkg.getVal() * bkgIntX->getVal();
   };
   auto refIntensity = [&]() {
      return nsig1.getVal() * sig1.getVal(nsetXY) + nsig2.getVal() * sig2.getVal(nsetXY) +
             nbkg.getVal() * bkg.getVal(nsetXY);
   };

   for (double yVal : {0.1, 0.5, 0.9}) {
      y.setVal(yVal);
      const double ref = refExpectedEvents();

      y.setVal(yVal);
      const double nExpFlat = flat.expectedEvents(&nsetX);
      y.setVal(yVal);
      const double nExpNested = nested.expectedEvents(&nsetX);

      EXPECT_FLOAT_EQ(nExpFlat, ref) << "for y = " << yVal;
      EXPECT_FLOAT_EQ(nExpNested, ref) << "for y = " << yVal;

      for (double xVal : {2.0, 5.0, 7.0}) {
         x.setVal(xVal);
         y.setVal(yVal);
         const double valFlat = flat.getVal(&nsetX);
         x.setVal(xVal);
         y.setVal(yVal);
         const double valNested = nested.getVal(&nsetX);
         x.setVal(xVal);
         y.setVal(yVal);
         const double intensity = refIntensity();

         // The two ways to build the model must agree...
         EXPECT_FLOAT_EQ(valNested, valFlat) << "for x = " << xVal << ", y = " << yVal;
         // ...and the pdf times the expected number of events must reproduce
         // the intensity of the model.
         EXPECT_FLOAT_EQ(valFlat * nExpFlat, intensity) << "for x = " << xVal << ", y = " << yVal;
      }
   }
}

/// Test that expectedEvents() and createExpectedEventsFunc() agree for a
/// conditional RooAddPdf of extended pdfs, and that they both reproduce the
/// integral of the model intensity over the non-conditional observables.
TEST(RooAddPdf, ConditionalExpectedEventsFromExtendPdfs)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0, 10};
   RooRealVar y{"y", "y", 0, 1};

   RooArgSet nsetX{x};
   RooArgSet nsetXY{x, y};

   RooRealVar mean{"mean", "", 5.0};
   RooRealVar sigma{"sigma", "", 1.0};
   RooGaussian gx{"gx", "", x, mean, sigma};
   RooRealVar cy{"cy", "", -3.0};
   RooExponential ey{"ey", "", y, cy};
   RooProdPdf sig{"sig", "", {gx, ey}};

   RooRealVar cx{"cx", "", -0.2};
   RooExponential ex{"ex", "", x, cx};
   RooPolynomial uy{"uy", "", y};
   RooProdPdf bkg{"bkg", "", {ex, uy}};

   RooRealVar nsig{"nsig", "", 300.0};
   RooRealVar nbkg{"nbkg", "", 700.0};

   RooExtendPdf esig{"esig", "", sig, nsig};
   RooExtendPdf ebkg{"ebkg", "", bkg, nbkg};
   RooAddPdf model{"model", "", {esig, ebkg}};
   model.fixCoefNormalization(nsetXY);

   std::unique_ptr<RooAbsReal> sigIntX{sig.createIntegral(nsetX, nsetXY)};
   std::unique_ptr<RooAbsReal> bkgIntX{bkg.createIntegral(nsetX, nsetXY)};

   std::unique_ptr<RooAbsReal> nExpArg{model.createExpectedEventsFunc(&nsetX)};

   for (double yVal : {0.1, 0.5, 0.9}) {
      y.setVal(yVal);
      const double ref = nsig.getVal() * sigIntX->getVal() + nbkg.getVal() * bkgIntX->getVal();
      y.setVal(yVal);
      const double nExp = model.expectedEvents(&nsetX);
      y.setVal(yVal);
      const double nExpFromArg = nExpArg->getVal();

      EXPECT_FLOAT_EQ(nExp, ref) << "for y = " << yVal;
      EXPECT_FLOAT_EQ(nExpFromArg, ref) << "for y = " << yVal;
   }

   // Without conditional observables, the expected number of events is simply
   // the sum of the component yields.
   EXPECT_FLOAT_EQ(model.expectedEvents(&nsetXY), nsig.getVal() + nbkg.getVal());
}

/// The projection cache of a RooAddPdf is also used when there is no reference
/// normalization set for the coefficients, but only a normalization range. In
/// that case, the expected number of events of the components has to be
/// evaluated in the given normalization set. Covers a regression where the
/// components were asked for their expected number of events in the empty
/// reference normalization set.
TEST(RooAddPdf, ExpectedEventsWithNormRange)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0, 10};
   x.setRange("sub", 2, 8);
   RooArgSet nsetX{x};

   // Two uniform extended RooRealSumPdfs, with yields of 300 and 700 events in
   // the full range. Their expectedEvents() depends on the normalization set,
   // as it is given by the integral of the sum of functions.
   RooPolynomial f1{"f1", "", x};
   RooPolynomial f2{"f2", "", x};
   RooRealVar c1{"c1", "", 30.0};
   RooRealVar c2{"c2", "", 70.0};
   RooRealSumPdf sum1{"sum1", "", f1, RooArgList{c1}, true};
   RooRealSumPdf sum2{"sum2", "", f2, RooArgList{c2}, true};

   RooAddPdf model{"model", "", {sum1, sum2}};

   ASSERT_FLOAT_EQ(sum1.expectedEvents(&nsetX), 300.0);
   ASSERT_FLOAT_EQ(sum2.expectedEvents(&nsetX), 700.0);

   EXPECT_FLOAT_EQ(model.expectedEvents(&nsetX), 1000.0);

   // With a normalization range, we expect only the events inside that range,
   // which is 60 % of the full range for these uniform pdfs.
   model.setNormRange("sub");
   EXPECT_FLOAT_EQ(model.expectedEvents(&nsetX), 600.0);
}

/// RooAddPdf::createExpectedEventsFunc() must agree with expectedEvents() also
/// if the normalization set contains variables that the pdf doesn't depend
/// on: they are no missing conditional observables, and integrating over them
/// would scale the expected number of events with their range.
TEST(RooAddPdf, ExpectedEventsFuncForAnyNormSet)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0, 10};
   RooRealVar y{"y", "y", 0, 1};
   RooRealVar z{"z", "z", 0, 7};

   RooArgSet nsetX{x};
   RooArgSet nsetXY{x, y};
   RooArgSet nsetXZ{x, z};
   RooArgSet nsetXYZ{x, y, z};

   RooRealVar mean{"mean", "", 5.0};
   RooRealVar sigma{"sigma", "", 1.0};
   RooGaussian gx{"gx", "", x, mean, sigma};
   RooRealVar cy{"cy", "", -3.0};
   RooExponential ey{"ey", "", y, cy};
   RooProdPdf sig{"sig", "", {gx, ey}};

   RooRealVar cx{"cx", "", -0.2};
   RooExponential ex{"ex", "", x, cx};
   RooPolynomial uy{"uy", "", y};
   RooProdPdf bkg{"bkg", "", {ex, uy}};

   RooRealVar nsig{"nsig", "", 300.0};
   RooRealVar nbkg{"nbkg", "", 700.0};

   // The expected events are taken from the coefficients...
   RooAddPdf coefModel{"coefModel", "", {sig, bkg}, {nsig, nbkg}};
   coefModel.fixCoefNormalization(nsetXY);

   // ...or from the component pdfs.
   RooExtendPdf esig{"esig", "", sig, nsig};
   RooExtendPdf ebkg{"ebkg", "", bkg, nbkg};
   RooAddPdf extModel{"extModel", "", {esig, ebkg}};
   extModel.fixCoefNormalization(nsetXY);

   y.setVal(0.3);

   for (RooAddPdf *model : {&coefModel, &extModel}) {
      // The variable z is not an observable of the model, so it doesn't change
      // the expected number of events.
      EXPECT_FLOAT_EQ(model->expectedEvents(&nsetXY), 1000.) << model->GetName();
      EXPECT_FLOAT_EQ(model->expectedEvents(&nsetXYZ), 1000.) << model->GetName();
      EXPECT_FLOAT_EQ(model->expectedEvents(&nsetXZ), model->expectedEvents(&nsetX)) << model->GetName();

      for (RooArgSet *nset : {&nsetXY, &nsetX, &nsetXYZ, &nsetXZ}) {
         std::unique_ptr<RooAbsReal> func{model->createExpectedEventsFunc(nset)};
         EXPECT_FLOAT_EQ(func->getVal(), model->expectedEvents(nset))
            << model->GetName() << " with normalization set " << *nset;
      }
   }
}
