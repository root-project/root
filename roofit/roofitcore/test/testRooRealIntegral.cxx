// Tests for RooRealIntegral
// Authors: Jonas Rembser, CERN 10/2022

#include <RooAddPdf.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooCurve.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFit/Evaluator.h>
#include <RooFormulaVar.h>
#include <RooGenericPdf.h>
#include <RooHelpers.h>
#include <RooHistPdf.h>
#include <RooPlot.h>
#include <RooPolyVar.h>
#include <RooProdPdf.h>
#include <RooProduct.h>
#include <RooProjectedPdf.h>
#include <RooRealIntegral.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooWorkspace.h>

#include <ROOT/StringUtils.hxx>

#include "../src/RooGenProdProj.h"

#include "gtest_wrapper.h"

#include <cmath>
#include <memory>
#include <stdexcept>

namespace {
RooArgList getSortedServers(RooAbsArg const &arg)
{
   // Sort alphabetically in case the two integrals didn't add the servers in
   // the same order:
   RooArgList servers{arg.servers().begin(), arg.servers().end()};
   servers.sort();
   return servers;
}
} // namespace

TEST(RooPolyVar, CoefficientDependence)
{
   RooRealVar x{"x", "", 0.2, -1., 1.};
   RooRealVar slope{"slope", "", 0.4, -1., 1.};
   RooArgSet vars{x};
   RooArgSet analytical;

   RooPolyVar square{"square", "", x, {x}, 1};
   EXPECT_EQ(square.getAnalyticalIntegral(vars, analytical), 0);
   EXPECT_TRUE(analytical.empty());

   // A floating coefficient independent of x still permits analytical integration.
   x.setRange("positive", 0., 1.);
   RooPolyVar linear{"linear", "", x, {slope}, 1};
   const int code = linear.getAnalyticalIntegral(vars, analytical, "positive");
   ASSERT_NE(code, 0);
   EXPECT_TRUE(analytical.contains(x));
   for (double value : {0.4, -0.7}) {
      slope.setVal(value);
      EXPECT_NEAR(linear.analyticalIntegral(code, "positive"), value / 2, 1.e-14);
   }
}

// Verify that the value servers of a RooRealIntegral are the direct
// mathematical value servers of the integral, and not the leaves in the
// computation graphs. For the Batch mode, it is important for the evaluation
// of the computation graph that no direct value servers are skipped. See also
// GitHub issue #11578.
TEST(RooRealIntegral, ClientServerInterface1)
{
   RooWorkspace ws;

   // This is the key in this test: the mathematically direct value server of
   // the integral is the derived "mu_mod", and not the leaf of the computation
   // graph "mu".
   ws.factory("Product::mu_mod({mu[-0.005, -5.0, 5.0], 10.0})");
   ws.factory("Gaussian::gauss(x[0, 1], mu_mod, 2.0)");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &gauss = *ws.pdf("gauss");
   RooGenericPdf pdf{"gaussWrapped", "gauss", gauss};

   std::unique_ptr<RooAbsReal> integ1{gauss.createIntegral(x, *pdf.getIntegratorConfig(), nullptr)};
   std::unique_ptr<RooAbsReal> integ2{pdf.createIntegral(x, *pdf.getIntegratorConfig(), nullptr)};

   RooArgList servers1{getSortedServers(*integ1)};
   RooArgList servers2{getSortedServers(*integ2)};

   // Check that the server structure of the Gaussian integral looks as
   // expected, which should be, if you use Print("v"):
   //
   //     (-S) RooRealVar::x ""
   //     (--) RooGenericPdf::pdf "gauss"
   //     (V-) RooProduct::mu_mod ""
   //     (V-) RooConstVar::2 "2"
   //
   // What is important is that the indirect value server "mu" doesn't appear
   // among the servers, and the direct value server "mu_mod" does.

   EXPECT_EQ(servers1.size(), 4);

   // Respect the alphabetical order here
   EXPECT_EQ(std::string(servers1[0].GetName()), "2");
   EXPECT_EQ(std::string(servers1[1].GetName()), "gauss");
   EXPECT_EQ(std::string(servers1[2].GetName()), "mu_mod");
   EXPECT_EQ(std::string(servers1[3].GetName()), "x");

   EXPECT_TRUE(servers1[0].isValueServer(*integ1));
   EXPECT_FALSE(servers1[1].isValueServer(*integ1));
   EXPECT_TRUE(servers1[2].isValueServer(*integ1));
   EXPECT_FALSE(servers1[3].isValueServer(*integ1));

   EXPECT_FALSE(servers1[0].isShapeServer(*integ1));
   EXPECT_FALSE(servers1[1].isShapeServer(*integ1));
   EXPECT_FALSE(servers1[2].isShapeServer(*integ1));
   EXPECT_TRUE(servers1[3].isShapeServer(*integ1));

   // The Gaussian PDF wrapped in a RooGenericPdf should have exactly the same
   // server structure, so let's check that:

   EXPECT_EQ(servers2.size(), servers1.size());

   for (std::size_t i = 0; i < servers1.size(); ++i) {
      RooAbsArg const &s1 = servers1[i];
      RooAbsArg const &s2 = servers2[i];

      // The 2nd server is the integrated function, which doesn't have the same
      // name (it's "gaussWrapped" for the second integral instead of "gauss")
      if (i != 1) {
         EXPECT_EQ(std::string(s1.GetName()), s2.GetName());
      }

      EXPECT_EQ(s1.isValueServer(*integ1), s2.isValueServer(*integ2));
      EXPECT_EQ(s1.isShapeServer(*integ1), s2.isShapeServer(*integ2));
   }
}

/// Here we are integrating a function that has shape servers to verify that
/// they are correctly propagated as shape servers to the integral.
TEST(RooRealIntegral, IntegrateFuncWithShapeServers)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel chmsglvl{RooFit::WARNING, 0u, RooFit::NumericIntegration, true};

   RooWorkspace ws;
   ws.factory("Product::mu_mod({mu[-0.005, -5.0, 5.0], 10.0})");
   ws.factory("Gaussian::gauss(x[0, 1], mu_mod, sigma[1, 0.5, 2.0])");

   RooRealVar &x = *ws.var("x");
   RooAbsReal &muMod = *ws.function("mu_mod");
   RooRealVar &sigma = *ws.var("sigma");
   RooAbsPdf &gauss = *ws.pdf("gauss");
   RooGenericPdf pdf("pdf", "gauss", gauss);

   // Project over sigma, meaning sigma should now become a shape server
   RooProjectedPdf gaussProj("gaussProj", "", gauss, sigma);

   EXPECT_TRUE(x.isValueServer(gaussProj));
   EXPECT_FALSE(x.isShapeServer(gaussProj));
   EXPECT_TRUE(muMod.isValueServer(gaussProj));
   EXPECT_FALSE(muMod.isShapeServer(gaussProj));
   EXPECT_FALSE(sigma.isValueServer(gaussProj));
   EXPECT_TRUE(sigma.isShapeServer(gaussProj));

   // Integrating also over x, so both x and sigma should now be shape servers of the integral
   std::unique_ptr<RooAbsReal> integ1{gaussProj.createIntegral(x, *pdf.getIntegratorConfig(), nullptr)};

   EXPECT_FALSE(x.isValueServer(*integ1)); // x is now not a value server anymore
   EXPECT_TRUE(x.isShapeServer(*integ1));
   EXPECT_TRUE(muMod.isValueServer(*integ1));
   EXPECT_FALSE(muMod.isShapeServer(*integ1));
   EXPECT_FALSE(sigma.isValueServer(*integ1));
   EXPECT_TRUE(sigma.isShapeServer(*integ1)); // sigma should still be shape server!

   // Also check that the number of servers is right (should be 3 for x,
   // mu, and sigma, and 1 more for the underlying PDF)
   EXPECT_EQ(gaussProj.servers().size(), 4);
   EXPECT_EQ(integ1->servers().size(), 4);
}

// Verify that using observable clones -- i.e., variables with the same names
// as the ones in the computation graph -- does not change the client-server
// structure of a RooRealIntegral. Covers GitHub issue #11637.
TEST(RooRealIntegral, UseCloneAsIntegrationVariable1)
{
   RooRealVar x1{"x", "x1", -10, 10};
   RooRealVar x2{"x", "x2", -10, 10};

   RooGenericPdf gauss{"gauss", "std::exp(-0.5 * (x*x))", x1};

   RooRealIntegral integ1{"integ1", "", gauss, x1};
   RooRealIntegral integ2{"integ2", "", gauss, x2};

   // Check that client-server structure is as expected.
   for (auto const &integ : {integ1, integ2}) {

      RooArgList servers{getSortedServers(integ)};

      EXPECT_EQ(std::string(servers[0].GetName()), "gauss");
      EXPECT_EQ(std::string(servers[1].GetName()), "x");

      EXPECT_FALSE(servers[0].isValueServer(integ));
      EXPECT_FALSE(servers[1].isValueServer(integ));

      EXPECT_FALSE(servers[0].isShapeServer(integ));
      EXPECT_TRUE(servers[1].isShapeServer(integ));

      EXPECT_EQ(servers.size(), 2);
   }
}

// More testing of observable clones as integration variables. This time
// hitting the more general case where the algorithm also needs to find clients
// of the original variable correctly ("xShifted" in this test).
TEST(RooRealIntegral, UseCloneAsIntegrationVariable2)
{
   RooRealVar x1{"x", "x1", 0.0, 10};
   RooRealVar x2{"x", "x2", 0.0, 10};

   RooRealVar shift("shift", "", 0, -10, 10);
   RooFormulaVar xShifted("x_shifted", "x + shift", {x1, shift});

   RooDataHist dataHist("dataHist", "", x1);
   RooHistPdf func("func", "", xShifted, x1, dataHist);

   RooRealIntegral integ1{"integ1", "", func, x1};
   RooRealIntegral integ2{"integ2", "", func, x2};

   // Check that client-server structure is as expected.
   for (auto const &integ : {integ1, integ2}) {

      RooArgList servers{getSortedServers(integ)};

      EXPECT_EQ(std::string(servers[0].GetName()), "func");
      EXPECT_EQ(std::string(servers[1].GetName()), "shift");
      EXPECT_EQ(std::string(servers[2].GetName()), "x");

      EXPECT_FALSE(servers[0].isValueServer(integ));
      EXPECT_TRUE(servers[1].isValueServer(integ));
      EXPECT_FALSE(servers[2].isValueServer(integ));

      EXPECT_FALSE(servers[0].isShapeServer(integ));
      EXPECT_FALSE(servers[1].isShapeServer(integ));
      EXPECT_TRUE(servers[2].isShapeServer(integ));

      EXPECT_EQ(servers.size(), 3);
   }
}

/// Make sure that the normalization set for a RooAddPdf is always defined when
/// numerically integrating a RooProdPdf where the RooAddPdf is one of the
/// factors. Covers GitHub #11476 and JIRA issue ROOT-9436.
///
/// An earlier fix was reverted because it introduced redundant numerical
/// integrations. ProjectConditional below checks the integration count for
/// ordinary factors (#11814), not the mixture normalization tested here.
TEST(RooRealIntegral, Issue11476)
{
   // Silence the info about numeric integration because we don't care about it
   RooHelpers::LocalChangeMsgLevel chmsglvl{RooFit::WARNING, 0u, RooFit::NumericIntegration, true};

   RooWorkspace ws{"ws"};
   ws.factory("Gaussian::gs(x[0,10], mu[2, 0, 10], sg[2, 0.1, 10])");
   ws.factory("Exponential::ex(x, lm[-0.1, -10, 0])");
   ws.factory("SUM::gs_ex(f[0.5, 0, 1] * gs, ex)");
   ws.factory("Gaussian::gs_1(x, mu_1[4, 0, 10], sg_1[2, 0.1, 10])");
   ws.factory("PROD::pdf(gs_1, gs_ex)");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &pdf = *ws.pdf("pdf");

   // Store the logged warnings for missing normalization sets
   RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::Eval);

   std::unique_ptr<RooDataSet> data{pdf.generate(x, 10000)};

   // Check that there were no warnings (covers GitHub issue #11476)
   EXPECT_TRUE(hijack.str().empty()) << hijack.str().substr(0, 500);

   // Verify that plot is correctly normalized
   std::unique_ptr<RooPlot> frame{x.frame()};
   data->plotOn(frame.get());
   pdf.plotOn(frame.get());

   // Independent quadrature on [0,10]: normalize gs and ex separately before
   // multiplying their equal mixture by gs_1 and normalizing the product.
   RooArgSet obs{x};
   ASSERT_NE(frame->getCurve(), nullptr);
   const double scale = data->sumEntries() * frame->getFitRangeBinW();
   for (auto [point, density] :
        {std::pair{1., 0.09811597324}, {3., 0.24706787476}, {5., 0.13088285918}, {8., 0.00855634068}}) {
      x.setVal(point);
      EXPECT_NEAR(pdf.getVal(obs), density, 1.e-7);
      EXPECT_NEAR(frame->getCurve()->Eval(point) / scale, density, 1.e-6);
   }

   // Fractions refer to the full observable range even for a ranged fit.
   RooDataSet points{"points", "", obs};
   for (int i = 0; i < 200; ++i) {
      x.setVal((i + 0.5) / 20.);
      points.add(obs);
   }
   x.setRange("r", 2., 7.);
   for (bool restricted : {false, true}) {
      auto range = restricted ? RooFit::Range("r") : RooCmdArg::none();
      std::unique_ptr<RooAbsReal> nll{pdf.createNLL(points, RooFit::EvalBackend::Cpu(), range)};
      const double cpu = nll->getVal();
      // Independent quadrature of the same full-range mixture as above,
      // normalizing only the final product over the selected interval.
      EXPECT_NEAR(cpu, restricted ? 180.27124508 : 627.95446362, 1.e-4);
      pdf.setNormRange(restricted ? "r" : nullptr);
      double expected = 0.;
      for (int i = 0; i < points.numEntries(); ++i) {
         x.setVal(points.get(i)->getRealValue("x"));
         if (!restricted || x.inRange("r"))
            expected -= std::log(pdf.getVal(obs));
      }
      EXPECT_NEAR(cpu, expected, 1.e-6 * std::abs(expected)) << "restricted = " << restricted;
   }
   EXPECT_EQ(hijack.str().find("without a defined normalization set"), std::string::npos);
}

namespace {
// Compiling even a single simultaneous channel prefixes its observables.
struct SingleChannel {
   RooCategory channel{"channel", "channel", {{"a", 0}}};
   RooSimultaneous sim;
   RooDataSet data;
   std::unique_ptr<RooAbsReal> nll;

   SingleChannel(RooAbsPdf &model, RooDataSet &points, RooCmdArg const &range = RooCmdArg::none())
      : sim{"sim", "sim", {{"a", &model}}, channel},
        data{"data", "", *points.get(), RooFit::Index(channel), RooFit::Import("a", points)},
        nll{sim.createNLL(data, RooFit::EvalBackend::Cpu(), range)}
   {
   }
};
} // namespace

TEST(RooRealIntegral, RangedDecayMixture)
{
   RooWorkspace w;
   w.factory("Decay::p(x[-5, 10], 2.0, GaussModel::gm(x, 0.0, 0.5), SingleSided)");
   w.factory("Gaussian::q(x, -0.5, 1.5)");
   w.factory("SUM::model(f[0.3, 0., 1.] * p, q)");
   auto &model = *w.pdf("model");
   auto &x = *w.var("x");
   x.setRange("fit", -1., 4.);
   RooArgSet obs{x};
   RooDataSet points{"points", "", obs};
   for (double value : {-0.8, 0.1, 0.5, 1.3, 3.5}) {
      x.setVal(value);
      points.add(obs);
   }

   auto range = RooFit::Range("fit");
   auto &p = *w.pdf("p");
   auto &q = *w.pdf("q");
   std::unique_ptr<RooAbsReal> pFit{p.createIntegral(obs, RooFit::NormSet(obs), range)};
   std::unique_ptr<RooAbsReal> qFit{q.createIntegral(obs, RooFit::NormSet(obs), range)};
   std::unique_ptr<RooAbsReal> nll{model.createNLL(points, RooFit::EvalBackend::Cpu(), range)};
   SingleChannel channel{model, points, range};
   for (double f : {0.3, 0.7, 0.1}) {
      w.var("f")->setVal(f);
      // The fraction refers to the full range. Restrict the sum, not its individual components.
      const double acceptance = f * pFit->getVal() + (1. - f) * qFit->getVal();
      double expected = 0.;
      for (int i = 0; i < points.numEntries(); ++i) {
         obs.assignValueOnly(*points.get(i));
         expected -= std::log((f * p.getVal(obs) + (1. - f) * q.getVal(obs)) / acceptance);
      }
      EXPECT_NEAR(nll->getVal(), expected, 1.e-6);
      EXPECT_NEAR(channel.nll->getVal(), expected, 1.e-6);
   }
}

TEST(RooRealIntegral, MixtureProjectionAnalyticObservable)
{
   RooHelpers::LocalChangeMsgLevel quiet{RooFit::ERROR};
   RooWorkspace w;
   w.factory("Gaussian::weight(x[0, 10], 4.0, 2.0)");
   w.factory("Gaussian::p(z[-5, 5], PolyVar::m1(x, {-2.0, 0.5}), 1.0)");
   w.factory("Gaussian::q(z, PolyVar::m2(x, {1.0, -0.2}), width[2.5, 1., 4.])");
   w.factory("SUM::mix(0.3 * p, q)");
   w.factory("SUM::fixed(0.3 * p, q)");
   w.factory("PROD::model(weight, mix)");
   w.factory("PROD::reference(weight, fixed)");
   auto &x = *w.var("x");
   auto &z = *w.var("z");
   RooArgSet obs{x, z};
   static_cast<RooAddPdf &>(*w.pdf("fixed")).fixCoefNormalization(obs);
   auto &model = *w.pdf("model");
   auto &reference = *w.pdf("reference");
   std::unique_ptr<RooAbsReal> proj{model.createIntegral(z, obs)};
   std::unique_ptr<RooAbsReal> projRef{reference.createIntegral(z, obs)};
   RooDataSet points{"points", "", obs};
   for (double xVal : {1., 5., 8.}) {
      x.setVal(xVal);
      for (double zVal : {-3., 0.5}) {
         z.setVal(zVal);
         points.add(obs);
      }
   }
   std::unique_ptr<RooAbsReal> nll{model.createNLL(points, RooFit::EvalBackend::Cpu())};
   std::unique_ptr<RooAbsReal> fixedNll{reference.createNLL(points, RooFit::EvalBackend::Cpu())};
   SingleChannel channel{model, points};
   SingleChannel fixedChannel{reference, points};
   for (double width : {2.5, 1.5}) {
      w.var("width")->setVal(width);
      double expected = 0.;
      for (int i = 0; i < points.numEntries(); ++i) {
         obs.assignValueOnly(*points.get(i));
         const double ref = reference.getVal(obs);
         EXPECT_NEAR(model.getVal(obs), ref, 1.e-6 * ref) << "x = " << x.getVal() << ", z = " << z.getVal();
         EXPECT_NEAR(proj->getVal(), projRef->getVal(), 1.e-6 * projRef->getVal());
         expected -= std::log(ref);
      }
      EXPECT_NEAR(nll->getVal(), expected, 1.e-6 * expected);
      EXPECT_NEAR(fixedNll->getVal(), expected, 1.e-6 * expected);
      EXPECT_NEAR(channel.nll->getVal(), expected, 1.e-6 * expected);
      EXPECT_NEAR(fixedChannel.nll->getVal(), expected, 1.e-6 * expected);
   }
   EXPECT_TRUE(static_cast<RooAddPdf &>(*w.pdf("mix")).getCoefNormalization().empty());
}

TEST(RooRealIntegral, MultiRangeMixtureProjection)
{
   RooRealVar x{"x", "", 0., 2.}, z{"z", "", 0., 2.};
   RooGenericPdf p{"p", "1+x*z", {x, z}}, q{"q", "1+x+z", {x, z}}, weight{"weight", "1+x", x};
   RooConstVar half{"half", "", 0.5};
   RooAddPdf mix{"mix", "", p, q, half};
   RooArgSet obs{x, z};
   x.setRange("A", 0., 2.);
   z.setRange("A", 0., 1.);
   x.setRange("B", 0., 1.);
   z.setRange("B", 1., 2.);
   x.setVal(0.5);
   z.setVal(0.25);

   // p and q integrate to 8 and 12 on the full square. Up to a common factor
   // the product is (1+x)(5+2x+2z+3xz). It is linear in z, so its integral
   // over each unit-height rectangle equals the x integral at the midpoint.
   auto integral = [](double t, double u) {
      return (5 + 2 * u) * t + (7 + 5 * u) * t * t / 2 + (2 + 3 * u) * t * t * t / 3;
   };
   const double norm = integral(2., 0.5) + integral(1., 1.5);
   for (auto range : {"A,B", "B,A"}) {
      RooProdPdf pdf{"pdf", "", weight, mix};
      pdf.setNormRange(range);
      EXPECT_NEAR(pdf.getVal(obs), 1.5 * 6.875 / norm, 1.e-6);
      std::unique_ptr<RooAbsReal> proj{pdf.createIntegral(z, obs, "A")};
      EXPECT_NEAR(proj->getVal(), 1.5 * 7.75 / norm, 1.e-6);
   }
   EXPECT_TRUE(mix.getCoefNormalization().empty());
}

TEST(RooRealIntegral, MultiRangeSingleMixtureFactor)
{
   RooRealVar x{"x", "", 0., 2.}, z{"z", "", 0., 2.};
   RooGenericPdf p{"p", "1+0*x", x}, q{"q", "1+x", x}, weight{"weight", "1+0*z", z};
   RooConstVar half{"half", "", 0.5};
   RooAddPdf mix{"mix", "", p, q, half};
   RooProdPdf pdf{"pdf", "", weight, mix};
   RooArgSet obs{x, z};
   x.setRange("A", 0., 1.);
   z.setRange("A", 0., 1.);
   x.setRange("B", 1., 2.);
   z.setRange("B", 1., 1.5);
   x.setVal(0.5);
   z.setVal(0.25);
   // Each factor is alone in its term. The x mixture is (3+x)/8,
   // with masses 7/16 and 9/16, weighted by heights 1 and 1/2.
   pdf.setNormRange("A,B");
   EXPECT_NEAR(pdf.getVal(obs), 14. / 23., 1.e-7);
   EXPECT_TRUE(mix.getCoefNormalization().empty());
}

TEST(RooRealIntegral, MixtureCoefficientRange)
{
   RooRealVar x{"x", "", 0., 2.};
   RooGenericPdf p{"p", "1+0*x", x}, q{"q", "1+x", x}, weight{"weight", "1+x", x};
   RooConstVar half{"half", "", 0.5};
   RooAddPdf mix{"mix", "", p, q, half};
   x.setRange("reference", 0., 1.);
   mix.fixCoefRange("reference");
   RooProdPdf pdf{"pdf", "", weight, mix};
   RooArgSet obs{x};
   RooDataSet data{"data", "", obs};
   double expected = 0.;
   // The component masses in the reference range are 1 and 3/2.
   // The product is proportional to (1+x)(5+2x), with integral 88/3.
   for (double value : {0.25, 0.75, 1.5}) {
      x.setVal(value);
      data.add(obs);
      double density = 3. * (1. + value) * (5. + 2. * value) / 88.;
      EXPECT_NEAR(pdf.getVal(obs), density, 1.e-6);
      expected -= std::log(density);
   }
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, RooFit::EvalBackend::Cpu())};
   EXPECT_NEAR(nll->getVal(), expected, 1.e-6);
}

// Components whose analytical integration code depends on the normalization
// set: products (RooProdPdf) and convolutions (RooAbsAnaConvPdf).
TEST(RooRealIntegral, MixtureProjectionCompositeComponents)
{
   RooHelpers::LocalChangeMsgLevel quiet{RooFit::ERROR};
   for (bool convolution : {false, true}) {
      RooWorkspace w;
      w.factory("Gaussian::weight(x[0, 10], 4.0, 2.0)");
      if (convolution) {
         w.factory("Decay::p(z[-5, 5], PolyVar::tau(x, {1.0, 0.1}), GaussModel::gm(z, 0.0, 1.0), SingleSided)");
         w.factory("Gaussian::q(z, PolyVar::m(x, {1.0, -0.2}), 2.5)");
      } else {
         w.factory("PROD::p(Gaussian::px(x, 3.0, 1.5), Gaussian::pz(z[-5, 5], -1.0, 1.0))");
         w.factory("PROD::q(Exponential::qx(x, -0.1), Gaussian::qz(z, 1.0, 2.5))");
      }
      w.factory("SUM::mix(0.3 * p, q)");
      w.factory("PROD::model(weight, mix)");
      auto &x = *w.var("x");
      auto &z = *w.var("z");
      auto &model = *w.pdf("model");
      RooArgSet obs{x, z};

      // Midpoint rule on a 200 x 200 grid. 25 of the points also make up a
      // dataset to compare with the likelihood of the cpu backend.
      const int n = 200;
      double integral = 0.;
      double expected = 0.;
      RooDataSet points{"points", "", obs};
      for (int i = 0; i < n; ++i) {
         x.setVal(10. * (i + 0.5) / n);
         for (int j = 0; j < n; ++j) {
            z.setVal(-5. + 10. * (j + 0.5) / n);
            const double val = model.getVal(obs);
            integral += val * 100. / (n * n);
            if (i % 40 == 20 && j % 40 == 20) {
               points.add(obs);
               expected -= std::log(val);
            }
         }
      }
      EXPECT_NEAR(integral, 1., 1.e-3) << "convolution = " << convolution;

      std::unique_ptr<RooAbsReal> nll{model.createNLL(points, RooFit::EvalBackend::Cpu())};
      EXPECT_NEAR(nll->getVal(), expected, 1.e-6 * std::abs(expected)) << "convolution = " << convolution;
      SingleChannel channel{model, points};
      EXPECT_NEAR(channel.nll->getVal(), expected, 1.e-6 * std::abs(expected)) << "convolution = " << convolution;
   }
}

TEST(RooRealIntegral, MixtureProjection)
{
   RooHelpers::LocalChangeMsgLevel quiet{RooFit::ERROR};
   RooRealVar x{"x", "", 0., 2.};
   RooRealVar z{"z", "", 0., 2.};
   RooGenericPdf p{"p", "1+x*z", {x, z}};
   RooGenericPdf q{"q", "1+x+z", {x, z}};
   RooGenericPdf weight{"weight", "1+x", x};
   RooConstVar half{"half", "", 0.5};
   RooAddPdf mix{"mix", "", p, q, half};
   RooAddPdf nested{"nested", "", mix, q, half};
   RooAddPdf fixed{"fixed", "", p, q, half};
   fixed.fixCoefNormalization({x, z});
   RooArgSet obs{x};

   for (double t : {0.25, 1.5}) {
      z.setVal(t);
      // The product is (1+x)(a+b*x). Its integral over x in [0,2]
      // is 4*a + 14*b/3. Only the fixed mixture normalizes p and q over z too.
      auto check = [&](RooAddPdf &sum, double f, double pNorm, double qNorm) {
         RooProdPdf product{"product", "", weight, sum};
         double a = f / pNorm + (1. - f) * (1. + t) / qNorm;
         double b = f * t / pNorm + (1. - f) / qNorm;
         for (double v : {0.25, 1.75}) {
            x.setVal(v);
            EXPECT_NEAR(product.getVal(obs), (1. + v) * (a + b * v) / (4. * a + 14. * b / 3.), 1.e-6) << sum.GetName();
         }
      };
      check(mix, 0.5, 2. + 2. * t, 4. + 2. * t);
      check(nested, 0.25, 2. + 2. * t, 4. + 2. * t);
      check(fixed, 0.5, 8., 12.);
   }
   EXPECT_TRUE(mix.getCoefNormalization().empty());
}

class LevelTest : public testing::TestWithParam<int> {
   void SetUp() override { _level = GetParam(); }

protected:
   int _level = 0;

private:
   std::unique_ptr<RooHelpers::LocalChangeMsgLevel> _changeMsgLvl;
};

/// Related to GitHub issue #11814.
TEST_P(LevelTest, ProjectConditional)
{
   RooHelpers::HijackMessageStream hijack(RooFit::INFO, RooFit::NumericIntegration);

   constexpr bool verbose = false;

   RooWorkspace w;
   w.factory("Poisson::px(x[150,0,500],sum::splusb(s[0,0,100],b[100,0,300]))");
   w.factory("Poisson::py(y[100,0,500],prod::taub(tau[1.],b))");
   w.factory("Uniform::prior_b(b)");

   RooRealVar &x = *w.var("x");
   RooRealVar &b = *w.var("b");

   std::unique_ptr<RooAbsReal> function;
   std::size_t expectedNumInts = 0;

   // The following three code blocks all cover the issue, but generate the
   // computation graph using different levels of interacting with RooFit, from low to high level.
   switch (_level) {

   case 1: {
      // Version 1) Manually reproducing the RooGenProdProj instance that the
      //            RooProdPdf would create under the hood:
      RooAbsPdf &px = *w.pdf("px");
      RooAbsPdf &py = *w.pdf("py");
      RooArgSet iset{b};
      RooArgSet eset{};
      std::unique_ptr<RooAbsReal> pxNormed{px.createIntegral({}, x)};
      auto genProdProj = std::make_unique<RooGenProdProj>("genProdProj", "", RooArgSet{py}, eset, iset, nullptr);
      auto prod = std::make_unique<RooProduct>("prod", "", RooArgList{*genProdProj, *pxNormed});
      function = std::unique_ptr<RooAbsReal>{prod->createIntegral(iset)};

      function->addOwnedComponents(std::move(pxNormed));
      function->addOwnedComponents(std::move(genProdProj));
      function->addOwnedComponents(std::move(prod));

      expectedNumInts = 2;
   } break;

   case 2: {
      // Version 2) Doing the final projection integral manually:
      w.factory("PROD::foo(px|b,py,prior_b)");
      function = std::unique_ptr<RooAbsReal>{w.pdf("foo")->createIntegral({b}, {b, x})};
      expectedNumInts = 3;
   } break;

   case 3: {
      // Version 3) High-level Projection in RooWorkspace factory language, as
      //            it originally appeared in the RooStats tutorials:
      w.factory("PROJ::averagedModel(PROD::foo(px|b,py,prior_b),b)");
      function = std::unique_ptr<RooAbsReal>{static_cast<RooAbsReal *>(w.pdf("averagedModel")->Clone())};
      expectedNumInts = 4;
   } break;

   default: break;
   }

   RooArgSet nset{b, x};

   for (int i = 0; i < 10; ++i) {
      x.setVal(i % 500);

      const double val = function->getVal(nset);
      if (verbose) {
         std::cout << val << std::endl;
      }
   }

   EXPECT_LE(ROOT::Split(hijack.str(), "\n", true).size(), expectedNumInts)
      << "More numeric integrals than expected! This might be okay, but could also point to a performance regression "
         "for the model covered in this unit test. Please investigate, and increase the number of expected numeric "
         "integrals in this test if they are not related to performance regressions.";
}

INSTANTIATE_TEST_SUITE_P(RooRealIntegral, LevelTest, testing::Values(1, 2, 3),
                         [](testing::TestParamInfo<LevelTest::ParamType> const &paramInfo) {
                            std::stringstream ss;
                            ss << "Level" << paramInfo.param;
                            return ss.str();
                         });

// If we integrate a model that uses RooLinearVar and should be able to get
// integrated analytically, this should also work if we integrate over variable
// clones because RooFit considers them identical. Covers GitHub issue #12646.
TEST(RooRealIntegral, RooLinearVarModelIntegratedOverVariableClones)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("LinearVar::x2(x[0, 1], 1, 0)");
   ws.factory("LinearVar::y2(y[0, 1], 1, 0)");

   // RooGaussian can integrate over x or mu, but not both still, the issue is
   // visible regardless
   ws.factory("Gaussian::gauss(x2, y2, 0.2)");

   RooRealVar &x = *ws.var("x");
   RooRealVar &y = *ws.var("y");
   RooAbsPdf &gauss = *ws.pdf("gauss");

   // There should be no numeric integration happening
   std::unique_ptr<RooAbsReal> integral{gauss.createIntegral({y}, {x, y})};
   EXPECT_TRUE(static_cast<RooRealIntegral &>(*integral).numIntRealVars().empty());

   RooRealVar xCopy{x};
   RooRealVar yCopy{y};

   // Also if we use clones of the observables, it should not make a difference
   std::unique_ptr<RooAbsReal> integral2{gauss.createIntegral({yCopy}, {xCopy, yCopy})};
   EXPECT_TRUE(static_cast<RooRealIntegral &>(*integral2).numIntRealVars().empty());
}

// Make sure the RooBinIntegrator gives correct results when the integration
// range boundaries lie inside the bins of the integrand, i.e. the range cuts
// through bins. Previously, the RooBinIntegrator only summed the bins that were
// fully contained in the range and dropped the partial bins at the edges,
// because the integration limits were not added as the outermost bin
// boundaries. Covers GitHub issue #22858.
TEST(RooRealIntegral, RooBinIntegratorPartialRange)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0., 10.};
   x.setBins(5); // five bins of width 2: edges at 0, 2, 4, 6, 8, 10

   const double heights[5] = {1.0, 3.0, 2.0, 4.0, 1.5};

   RooDataHist dh{"dh", "", x};
   for (int i = 0; i < 5; ++i) {
      dh.set(i, heights[i], 0.0);
   }

   // We compare the analytic RooHistPdf integral (which is known to be correct)
   // against the numeric one that uses the RooBinIntegrator, for various ranges
   // that cut through the bins in different ways.
   auto checkRange = [&](const char *name, double lo, double hi) {
      x.setRange(name, lo, hi);

      RooHistPdf analytic{"analytic", "", x, dh, 0};
      RooHistPdf numeric{"numeric", "", x, dh, 0};
      numeric.forceNumInt(true);

      std::unique_ptr<RooAbsReal> integAna{analytic.createIntegral(x, Range(name))};
      std::unique_ptr<RooAbsReal> integNum{numeric.createIntegral(x, Range(name))};

      EXPECT_NEAR(integNum->getVal(), integAna->getVal(), 1e-12)
         << "RooBinIntegrator disagrees with the analytic integral for range [" << lo << ", " << hi << "]";
   };

   checkRange("full", 0.0, 10.0);      // full range
   checkRange("partial", 3.0, 7.0);    // both boundaries cut through bins (the original report)
   checkRange("aligned", 2.0, 8.0);    // boundaries coincide with bin edges
   checkRange("singlebin", 3.0, 3.5);  // range entirely inside a single bin
   checkRange("leftpart", 3.0, 10.0);  // only the lower boundary cuts through a bin
   checkRange("rightpart", 0.0, 7.0);  // only the upper boundary cuts through a bin

   // Explicitly check the value from the original bug report as well.
   x.setRange("report", 3.0, 7.0);
   RooHistPdf numeric{"numeric", "", x, dh, 0};
   numeric.forceNumInt(true);
   std::unique_ptr<RooAbsReal> integNum{numeric.createIntegral(x, Range("report"))};
   const double binWidth = 2.0;
   const double expected = (heights[1] * 1.0 + heights[2] * 2.0 + heights[3] * 1.0) / binWidth; // = 5.5
   EXPECT_NEAR(integNum->getVal(), expected, 1e-12);
}

// Like RooBinIntegratorPartialRange, but for a two-dimensional integrand to
// make sure the fix for GitHub issue #22858 also holds for the N-dimensional
// recursive integration path, where the range cuts through bins in every
// dimension. This is the case most likely to regress silently.
TEST(RooRealIntegral, RooBinIntegratorPartialRange2D)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0., 10.};
   RooRealVar y{"y", "y", 0., 6.};
   x.setBins(5); // edges at 0, 2, 4, 6, 8, 10
   y.setBins(3); // edges at 0, 2, 4, 6

   RooDataHist dh{"dh", "", {x, y}};
   // Fill all 5x3 bins with distinct, non-trivial heights.
   for (int i = 0; i < dh.numEntries(); ++i) {
      dh.get(i);
      dh.set(i, 1.0 + 0.5 * i, 0.0);
   }

   // The sub-ranges cut through the bins in both dimensions.
   x.setRange("sub", 3.0, 7.0); // cuts the x bins [2,4] and [6,8]
   y.setRange("sub", 1.0, 5.0); // cuts the y bins [0,2] and [4,6]

   RooHistPdf analytic{"analytic", "", {x, y}, dh, 0};
   RooHistPdf numeric{"numeric", "", {x, y}, dh, 0};
   numeric.forceNumInt(true);

   std::unique_ptr<RooAbsReal> integAna{analytic.createIntegral({x, y}, Range("sub"))};
   std::unique_ptr<RooAbsReal> integNum{numeric.createIntegral({x, y}, Range("sub"))};

   EXPECT_NEAR(integNum->getVal(), integAna->getVal(), 1e-12)
      << "RooBinIntegrator disagrees with the analytic integral for the 2D sub-range";
}

// Make sure that RooFit realizes that Gaussian(x, mu, sigma(x)) needs to be
// integrated analytically.
// Covers GitHub issue #14320.
TEST(RooRealIntegral, GaussianWithSigmaDependingOnX)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("x[100., 1000.]");
   ws.factory("expr::res('0.07 * x + 2.0',x)");
   ws.factory("Gaussian::sig(x, 200., res)");

   auto &x = *ws.var("x");
   auto &model = *ws.pdf("sig");

   std::unique_ptr<RooAbsReal> integ1{model.createIntegral(x)};
   double val1 = integ1->getVal();

   // Force numerical integration for the reference value.
   model.forceNumInt(true);
   std::unique_ptr<RooAbsReal> integ2{model.createIntegral(x)};
   double val2 = integ2->getVal();

   EXPECT_EQ(val1, val2);
}

// The integral owns clones of the integration variables that the function
// doesn't depend on. A copy needs its own clones, because the RooGenProdProj
// keeps only copies of its partial integrals and deletes the originals.
TEST(RooRealIntegral, CopyOwnsFactorizedObservables)
{
   RooRealVar x{"x", "x", 0.0, 2.0};
   RooRealVar y{"y", "y", 0.0, 5.0};
   RooFormulaVar func{"func", "x[0]", {x}};

   std::unique_ptr<RooAbsReal> integral{func.createIntegral({x, y})};
   std::unique_ptr<RooAbsReal> copy{static_cast<RooAbsReal *>(integral->clone())};

   RooAbsArg *originalY = integral->findServer("y");
   RooAbsArg *copyY = copy->findServer("y");
   ASSERT_NE(originalY, nullptr);
   ASSERT_NE(copyY, nullptr);
   EXPECT_NE(copyY, originalY);

   const double ref = integral->getVal();
   EXPECT_NEAR(ref, 2.0 * 5.0, 1e-8);
   integral.reset();
   EXPECT_DOUBLE_EQ(copy->getVal(), ref);
}

// An integral without normalization set normalizes the integrand like
// getVal() does, only over the variables of the normalization set that it
// depends on. Otherwise, the compiled integral of a pdf over its observables,
// used for example as the yield of a RooAddPdf, depended on the range of the
// observables of the RooAddPdf.
TEST(RooRealIntegral, CompiledIntegralWithoutNormSet)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x{"x", "x", 0.0, 10.0};
   RooRealVar y{"y", "y", 0.0, 2.0};
   RooGenericPdf pdfY{"pdf_y", "1.0 + x[0]", {y}};

   std::unique_ptr<RooAbsReal> integral{pdfY.createIntegral(y)};

   RooArgSet normSet{x};
   std::unique_ptr<RooAbsReal> compiled{RooFit::Detail::compileForNormSet(*integral, normSet)};
   RooFit::Evaluator evaluator{*compiled};

   EXPECT_NEAR(integral->getVal(normSet), 4.0, 1e-8);
   EXPECT_NEAR(evaluator.run()[0], 4.0, 1e-8);
}

/// Covers GitHub issue #24813: failed numerical integration must restore the
/// integration coordinates and keep the integral dirty so a retry recomputes.
TEST(RooRealIntegral, ExceptionSafetyAndRetryGH24813)
{
   struct ThrowingIntegrand final : RooAbsReal {
      RooRealVar &x;
      bool fail = true;

      explicit ThrowingIntegrand(RooRealVar &v) : RooAbsReal("throwing_integrand", ""), x(v) { addServer(x); }
      TObject *clone(const char *) const override { return new ThrowingIntegrand(*this); }

      double evaluate() const override
      {
         if (fail && x.getVal() != 0.37) {
            throw std::runtime_error("quadrature failure");
         }
         return x.getVal();
      }
   };

   RooRealVar x("x", "x", 0.37, 0.0, 1.0);
   ThrowingIntegrand f(x);
   std::unique_ptr<RooAbsReal> integral{f.createIntegral(x)};

   EXPECT_THROW(integral->getVal(), std::runtime_error);
   EXPECT_DOUBLE_EQ(x.getVal(), 0.37);

   f.fail = false;
   EXPECT_NEAR(integral->getVal(), 0.5, 1e-6);
   EXPECT_DOUBLE_EQ(x.getVal(), 0.37);
}
