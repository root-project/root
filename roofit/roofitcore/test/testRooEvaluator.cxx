// Tests for RooFit::Evaluator
// Author: Jonas Rembser, CERN 10/2026

#include <RooAddition.h>
#include <RooConstVar.h>
#include <RooConstraintSum.h>
#include <RooDecay.h>
#include <RooFit/Evaluator.h>
#include <RooGaussModel.h>
#include <RooGaussian.h>
#include <RooRealVar.h>

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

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
