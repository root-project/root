// Tests for RooFit::Evaluator
// Author: Jonas Rembser, CERN 10/2026

#include <RooAddition.h>
#include <RooBDecay.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooConstraintSum.h>
#include <RooDecay.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFit/Evaluator.h>
#include <RooFormulaVar.h>
#include <RooGaussModel.h>
#include <RooGaussian.h>
#include <RooProduct.h>
#include <RooRealVar.h>
#include <RooThresholdCategory.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

namespace {

/// A product that counts how often it is evaluated.
struct CountingProduct : RooProduct {
   using RooProduct::RooProduct;
   void doEval(RooFit::EvalContext &ctx) const override
   {
      ++nEval;
      RooProduct::doEval(ctx);
   }
   mutable int nEval = 0;
};

} // namespace

TEST(RooEvaluator, NestedIntegralCacheCoordinates)
{
   RooRealVar t{"t", "", 0.1, 3.};
   RooRealVar s{"s", "", 0.1125, 0.01, 0.51};
   s.setBins(100, "cache");
   RooRealVar scale{"scale", "", 1., 0.5, 1.5};
   RooFormulaVar width{"width", "@0*@1", {s, scale}};
   RooConstVar zero{"zero", "", 0.}, one{"one", "", 1.}, tau{"tau", "", 1.5};
   RooGaussModel model{"model", "", t, zero, width};
   model.setParameterizeIntegral({s});
   RooBDecay pdf{"pdf", "", t, tau, zero, one, zero, zero, zero, one, model, RooBDecay::SingleSided};
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral({t})};

   // The convolution reads width, but its interpolated integral looks up s.
   // Use bin centres to exclude interpolation error from the comparison.
   double widths[] = {0.1125, 0.4125, 0.1125};
   for (double calibration : {1., 0.8}) {
      scale.setVal(calibration);
      std::vector<double> expected;
      for (double value : widths) {
         s.setVal(value);
         expected.push_back(integral->getVal());
      }
      ASSERT_GT(std::abs(expected[0] - expected[1]), 0.01);
      s.setVal(0.2125);
      RooFit::Evaluator evaluator{*integral};
      evaluator.setInput("s", widths, false);
      auto values = evaluator.run();
      ASSERT_EQ(values.size(), expected.size());
      for (std::size_t i = 0; i < expected.size(); ++i)
         EXPECT_NEAR(values[i], expected[i], 1.e-10);
   }
}

TEST(RooEvaluator, CompileRedirectsEquivalentServers)
{
   RooRealVar x{"x", "", 1., -5., 5.};
   RooConstVar two{"two", "", 2.};
   // Two independently built branches use distinct instances of the same factor.
   RooProduct a{"factor", "", {x}};
   RooProduct b{"factor", "", {x}};
   RooProduct left{"left", "", {a}};
   RooProduct right{"right", "", {two, b}};
   RooArgSet obs{x};

   for (bool reverse : {false, true}) {
      RooAddition sum{"sum", "", reverse ? RooArgList{right, left} : RooArgList{left, right}};
      auto compiled = RooFit::Detail::compileForNormSet(sum, obs);
      std::unique_ptr<RooArgSet> inputs{compiled->getVariables()};
      auto &compiledX = static_cast<RooRealVar &>((*inputs)["x"]);
      ASSERT_NE(&compiledX, &x);
      x.setVal(3.);
      for (double value : {-1., 0.5, 2.}) {
         compiledX.setVal(value);
         EXPECT_DOUBLE_EQ(compiled->getVal(), 3. * value);
         EXPECT_DOUBLE_EQ(sum.getVal(), 9.);
      }
   }
}

TEST(RooEvaluator, IntegralWithPerEventResolution)
{
   RooRealVar t{"time", "", 1., 0.3, 15.};
   RooRealVar sigma{"sigma", "", 0.3, 0.001, 1.};
   RooRealVar tau{"tau", "", 1.5, 1., 2.};
   RooConstVar zero{"zero", "", 0.};
   RooGaussModel resolution{"resolution", "", t, zero, sigma};
   RooDecay decay{"decay", "", t, tau, resolution, RooDecay::SingleSided};
   std::unique_ptr<RooAbsReal> integral{decay.createIntegral(RooArgSet{t})};

   // The finite time range makes the integral depend on the resolution.
   double widths[] = {0.1, 0.2, 0.4, 0.1};
   for (double lifetime : {1.5, 1.3}) {
      tau.setVal(lifetime);
      std::vector<double> expected;
      for (double width : widths) {
         sigma.setVal(width);
         expected.push_back(integral->getVal());
      }
      ASSERT_GT(std::abs(expected[0] - expected[2]), 1.e-3);
      sigma.setVal(0.3);
      const double before = integral->getVal();
      {
         RooFit::Evaluator evaluator{*integral};
         evaluator.setInput("sigma", widths, false);
         auto values = evaluator.run();
         ASSERT_EQ(values.size(), expected.size());
         for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(values[i], expected[i], 1.e-10) << "sigma = " << widths[i];
      }
      EXPECT_DOUBLE_EQ(sigma.getVal(), 0.3);
      EXPECT_NEAR(integral->getVal(), before, 1.e-10);
   }
}

/// Deleting nodes of the computation graph before the Evaluator must not
/// crash: the Evaluator used to reset the data tokens of its nodes in the
/// destructor without checking whether the nodes still exist (use after free
/// that was observed as a `free(): invalid pointer` abort at the exit of
/// Python scripts, where the garbage collector can delete the RooWorkspace
/// owning the model before the NLL object).
TEST(RooEvaluator, NodesDeletedBeforeEvaluator)
{
   auto x = std::make_unique<RooRealVar>("x", "x", 0.0, -5.0, 5.0);
   auto mu = std::make_unique<RooRealVar>("mu", "mu", 0.0, -1.0, 1.0);
   auto sigma = std::make_unique<RooRealVar>("sigma", "sigma", 1.0, 0.1, 10.0);
   auto gauss = std::make_unique<RooGaussian>("gauss", "gauss", *x, *mu, *sigma);

   auto evaluator = std::make_unique<RooFit::Evaluator>(*gauss);
   EXPECT_FLOAT_EQ(evaluator->run()[0], gauss->getVal());

   // Delete the pdf before the Evaluator that holds a data token for it.
   gauss.reset();
   evaluator.reset();

   // A new model with the same node name must get a fresh data token.
   auto gauss2 = std::make_unique<RooGaussian>("gauss", "gauss", *x, *mu, *sigma);
   {
      RooFit::Evaluator evaluator2{*gauss2};
      EXPECT_FLOAT_EQ(evaluator2.run()[0], gauss2->getVal());
   }

   // The other order: the node outlives the Evaluator. Its data token must
   // have been reset such that it can be used by a new Evaluator.
   RooFit::Evaluator evaluator3{*gauss2};
   EXPECT_FLOAT_EQ(evaluator3.run()[0], gauss2->getVal());
}

/// A node outputs its logarithm only if its single client can use it, and if
/// its values are not given as input.
TEST(RooEvaluator, LogEvaluation)
{
   RooRealVar x{"x", "x", 40.0, -50.0, 50.0};
   RooRealVar mu{"mu", "mu", 0.0, -1.0, 1.0};
   RooRealVar sigma{"sigma", "sigma", 1.0, 0.1, 10.0};
   RooGaussian gauss{"gauss", "gauss", x, mu, sigma};
   RooConstraintSum constraint{"constraint", "constraint", gauss, {}};

   // The Gaussian underflows, but not its logarithm.
   EXPECT_EQ(gauss.getVal(), 0.0);
   EXPECT_DOUBLE_EQ(RooFit::Evaluator{constraint}.run()[0], 800.0);

   // The sum is a second client, which needs the value of the Gaussian.
   x.setVal(1.0);
   RooAddition sum{"sum", "sum", {constraint, gauss}};
   EXPECT_DOUBLE_EQ(RooFit::Evaluator{sum}.run()[0], 0.5 + std::exp(-0.5));

   RooFit::Evaluator evaluator{constraint};
   std::vector<double> input{0.25};
   evaluator.setInput("gauss", input, false);
   EXPECT_DOUBLE_EQ(evaluator.run()[0], -std::log(0.25));
}

/// A variable can have a namesake in the computation graph that serves no
/// values: a RooRealIntegral owns copies of the integration variables that its
/// integrand doesn't depend on. The Evaluator must notice a changed value of
/// the variable, whichever of the two instances ends up in its list of nodes.
TEST(RooEvaluator, VariableWithNamesakeInIntegral)
{
   RooRealVar x{"x", "", 1., 0., 10.};
   RooConstVar two{"two", "", 2.};
   RooProduct func{"func", "", {two}};
   // The range of x times two
   std::unique_ptr<RooAbsReal> integral{func.createIntegral(x)};
   ASSERT_NE(integral->findServer("x"), nullptr);
   ASSERT_NE(integral->findServer("x"), &x);

   for (bool reverse : {false, true}) {
      RooProduct prod{"prod", "", reverse ? RooArgList{*integral, x} : RooArgList{x, *integral}};
      RooFit::Evaluator evaluator{prod};
      for (double value : {1., 3., 0.5}) {
         x.setVal(value);
         EXPECT_DOUBLE_EQ(evaluator.run()[0], 20. * value) << "reverse = " << reverse;
      }
   }
}

/// Only the nodes that depend on a changed variable are recomputed.
TEST(RooEvaluator, CleanNodesAreNotRecomputed)
{
   RooRealVar a{"a", "a", 1.0, -10.0, 10.0};
   RooRealVar b{"b", "b", 2.0, -10.0, 10.0};
   CountingProduct pa{"pa", "pa", {a}};
   CountingProduct pb{"pb", "pb", {b}};
   RooAddition sum{"sum", "sum", {pa, pb}};
   RooFit::Evaluator evaluator{sum};
   EXPECT_EQ(evaluator.run()[0], 3.0);
   EXPECT_EQ(evaluator.run()[0], 3.0);
   EXPECT_EQ(pa.nEval, 1);
   EXPECT_EQ(pb.nEval, 1);
   a.setVal(1.5);
   EXPECT_EQ(evaluator.run()[0], 3.5);
   EXPECT_EQ(pa.nEval, 2);
   EXPECT_EQ(pb.nEval, 1);
}

TEST(RooEvaluator, ProductWithCategoryInput)
{
   RooCategory tag{"tag", "", {{"minus", -1}, {"zero", 0}, {"plus", 1}}};
   RooRealVar coefficient{"coefficient", "", 0.25};
   RooProduct product{"product", "", {tag, coefficient}};
   double tags[] = {-1., 0., 1.};
   RooFit::Evaluator evaluator{product};
   evaluator.setInput("tag", tags, false);
   auto values = evaluator.run();
   ASSERT_EQ(values.size(), std::size(tags));
   for (std::size_t i = 0; i < values.size(); ++i)
      EXPECT_DOUBLE_EQ(values[i], tags[i] * coefficient.getVal());
}

TEST(RooEvaluator, ProductWithScalarAndBatchedCategories)
{
   RooCategory tag{"tag", "", {{"minus", -1}, {"plus", 1}}};
   RooCategory scale{"scale", "", {{"two", 2}, {"three", 3}}};
   RooRealVar x{"x", "", 0.};
   RooProduct product{"product", "", {tag, scale, x}};
   double tags[] = {1., -1., 1.};
   double xs[] = {0.5, 1., -2.};
   RooFit::Evaluator evaluator{product};
   evaluator.setInput("tag", tags, false);
   evaluator.setInput("x", xs, false);
   for (int index : {2, 3}) {
      scale.setIndex(index);
      auto values = evaluator.run();
      ASSERT_EQ(values.size(), std::size(tags));
      for (std::size_t i = 0; i < values.size(); ++i)
         EXPECT_DOUBLE_EQ(values[i], tags[i] * xs[i] * index);
   }
}

/// The clients of a category that is a function of a variable are only
/// recomputed if the index of the category changes.
TEST(RooEvaluator, FunctionCategoryWithUnchangedIndex)
{
   RooRealVar a{"a", "a", 1.5, -10.0, 10.0};
   RooRealVar regionVar{"region_var", "region_var", -1.0, -10.0, 10.0};
   RooThresholdCategory region{"region", "region", regionVar, "high", 2};
   region.addThreshold(0.0, "low", 1);
   CountingProduct prod{"prod", "prod", {a, region}};
   RooFit::Evaluator evaluator{prod};
   EXPECT_EQ(evaluator.run()[0], 1.5);
   regionVar.setVal(-2.0);
   EXPECT_EQ(evaluator.run()[0], 1.5);
   EXPECT_EQ(prod.nEval, 1);
   regionVar.setVal(2.0);
   EXPECT_EQ(evaluator.run()[0], 3.0);
   EXPECT_EQ(prod.nEval, 2);
}

/// An Evaluator that is used many times must agree with the scalar evaluation
/// after each change. Sum of Gaussians that share the width, plus a category.
TEST(RooEvaluator, RepeatedEvaluationsOfLargerGraph)
{
   RooCategory cat{"cat", "cat", {{"one", 1}, {"two", 2}}};
   RooArgList variables; // sigma, x_0, mu_0, x_1, mu_1, ...
   RooArgList terms;
   auto var = [&](int i) -> RooRealVar & { return static_cast<RooRealVar &>(variables[i]); };
   variables.addOwned(std::make_unique<RooRealVar>("sigma", "sigma", 1.5, 0.1, 10.0));
   for (int i = 0; i < 10; ++i) {
      variables.addOwned(std::make_unique<RooRealVar>(TString::Format("x_%d", i), "x", -3.0 + 0.05 * i, -10.0, 10.0));
      variables.addOwned(std::make_unique<RooRealVar>(TString::Format("mu_%d", i), "mu", 0.01 * i, -10.0, 10.0));
      terms.addOwned(
         std::make_unique<RooGaussian>(TString::Format("g_%d", i), "g", var(2 * i + 1), var(2 * i + 2), var(0)));
   }
   terms.addOwned(std::make_unique<RooProduct>("cat_term", "cat_term", RooArgList{var(0), cat}));
   RooAddition sum{"sum", "sum", terms};
   RooFit::Evaluator evaluator{sum};
   auto check = [&]() {
      const double val = evaluator.run()[0];
      EXPECT_NEAR(val, sum.getVal(), 1e-12 * std::abs(val));
      return val;
   };
   double lastVal = check();
   EXPECT_EQ(check(), lastVal);

   // One variable at a time: sigma affects all nodes, the others one Gaussian.
   for (std::size_t i = 0; i < variables.size(); ++i) {
      var(i).setVal(var(i).getVal() + 0.1);
      const double val = check();
      EXPECT_NE(val, lastVal) << "changing " << var(i).GetName() << " had no effect";
      lastVal = val;
   }
   cat.setIndex(2);
   EXPECT_NE(check(), lastVal);
   cat.setIndex(1);
   EXPECT_EQ(check(), lastVal);
}

/// An input can be set at any time and more than once, also for a variable
/// that the Evaluator has evaluated before. Its own value is not used anymore.
TEST(RooEvaluator, SetInputTwice)
{
   RooRealVar x{"x", "x", 0.0, -5.0, 5.0};
   RooRealVar mu{"mu", "mu", 0.0, -1.0, 1.0};
   RooRealVar sigma{"sigma", "sigma", 1.0, 0.1, 10.0};
   RooGaussian gauss{"gauss", "gauss", x, mu, sigma};
   RooFit::Evaluator evaluator{gauss};
   // Compare with the scalar evaluation for each entry of the input for x.
   auto check = [&](std::vector<double> const &xVals) {
      std::span<const double> out = evaluator.run();
      EXPECT_EQ(out.size(), xVals.size());
      for (std::size_t i = 0; i < std::min(out.size(), xVals.size()); ++i) {
         x.setVal(xVals[i]);
         EXPECT_NEAR(out[i], gauss.getVal(), 1e-12 * out[i]);
      }
      return std::vector<double>{out.begin(), out.end()};
   };
   const std::vector<double> xVals1{-2.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0};
   const std::vector<double> xVals2{-1.0, 0.25, 1.0};

   EXPECT_EQ(evaluator.run().size(), 1);
   evaluator.setInput("x", xVals1, false);
   const std::vector<double> vals = check(xVals1);
   // The value of x was changed in check(), the other variables were not.
   EXPECT_EQ(check(xVals1), vals);
   mu.setVal(0.5);
   EXPECT_NE(check(xVals1), vals);

   // Another size, and two inputs without an evaluation in between.
   evaluator.setInput("x", xVals2, false);
   check(xVals2);
   evaluator.setInput("x", xVals2, false);
   evaluator.setInput("x", xVals1, false);
   check(xVals1);
}
