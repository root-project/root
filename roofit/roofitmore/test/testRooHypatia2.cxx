// Author: Jonas Rembser, CERN  01/2025

#include <RooNumIntConfig.h>
#include <RooAbsPdf.h>
#include <RooRealVar.h>
#include <RooWorkspace.h>
#include <RooConstVar.h>
#include <RooHypatia2.h>
#include <RooRealIntegral.h>
#include <RooGlobalFunc.h>

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

TEST(RooHypatia2, AnalyticIntegration)
{
   RooWorkspace ws;

   // For analytical integration over x, zeta and beta need to be constant.
   ws.factory("Hypatia2::hypatia("
              "x[0.0, -10., 10.], "
              "lambda[-1.0, -100., -0.01], "
              "0.0," // zeta: constant
              "0.0," // beta: constant
              "sigma[1.0, 0.01, 10.], "
              "mu[0.0], "
              "a[50., 0.01, 1000.], "
              "n[1.5, 0.01, 10.], "
              "a2[1.0, 0.01, 1000.], "
              "n2[0.1, 0.01, 10.])");

   RooRealVar &x = *ws.var("x");

   RooAbsPdf *hypatia = ws.pdf("hypatia");

   // Numeric integrator config with sufficient precision for the reference
   // values
   RooNumIntConfig intConfig(*RooAbsReal::defaultIntegratorConfig());
   intConfig.setEpsAbs(1.E-15);
   intConfig.setEpsRel(1.E-12);

   intConfig.getConfigSection("RooIntegrator1D").setRealValue("maxSteps", 100);

   std::unique_ptr<RooAbsPdf> hypatiaNumInt{static_cast<RooAbsPdf *>(hypatia->clone())};
   hypatiaNumInt->setIntegratorConfig(intConfig);
   hypatiaNumInt->forceNumInt(true);

   // Integral objects
   std::unique_ptr<RooAbsReal> integral{hypatia->createIntegral(x)};
   std::unique_ptr<RooAbsReal> numInt{hypatiaNumInt->createIntegral(x)};

   const double integralVal = integral->getVal();
   const double integralRefVal = numInt->getVal();

   // TODO: extend test to cover all code branches of
   // RooHypatia2::analyticalIntegral().
   EXPECT_NEAR(integralVal, integralRefVal, 0.01 * integralRefVal);
}

namespace {

// Independent reference for the Hypatia2 shape with zeta = beta = 0 (not
// normalized): the core is (1 + d^2/sigma^2)^(lambda - 1/2), joined at
// d = -a*sigma and d = +a2*sigma to power-law tails with exponents n and n2 such
// that value and slope are continuous.
struct Hypatia2Reference {
   double lambda, sigma, a, n, a2, n2;

   double core(double d) const { return std::pow(1. + d * d / (sigma * sigma), lambda - 0.5); }
   double coreSlope(double d) const
   {
      return (lambda - 0.5) * std::pow(1. + d * d / (sigma * sigma), lambda - 1.5) * 2. * d / (sigma * sigma);
   }

   double operator()(double d) const
   {
      const double dl = -a * sigma;
      const double dr = a2 * sigma;
      if (d < dl) {
         const double f0 = core(dl);
         if (n == 0.)
            return f0;
         const double B = dl + n * f0 / coreSlope(dl);
         return f0 * std::pow((B - d) / (B - dl), -n);
      }
      if (d > dr) {
         const double f0 = core(dr);
         if (n2 == 0.)
            return f0;
         const double B = -dr - n2 * f0 / coreSlope(dr);
         return f0 * std::pow((B + d) / (B + dr), -n2);
      }
      return core(d);
   }

   // Composite Gauss-Legendre quadrature, with the interval split at the joins
   // of the core and the tails (where the integrand is only continuous).
   double integrate(double d0, double d1) const
   {
      std::vector<double> edges{d0};
      for (double j : {-a * sigma, a2 * sigma}) {
         if (j > d0 && j < d1)
            edges.push_back(j);
      }
      edges.push_back(d1);

      constexpr std::array<double, 5> nodes{0., 0.5384693101056831, -0.5384693101056831, 0.9061798459386640,
                                            -0.9061798459386640};
      constexpr std::array<double, 5> weights{0.5688888888888889, 0.4786286704993665, 0.4786286704993665,
                                              0.2369268850561891, 0.2369268850561891};
      constexpr int nPanels = 2000;

      double sum = 0.;
      for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
         const double h = (edges[i + 1] - edges[i]) / nPanels;
         for (int p = 0; p < nPanels; ++p) {
            const double mid = edges[i] + (p + 0.5) * h;
            for (std::size_t k = 0; k < nodes.size(); ++k)
               sum += 0.5 * h * weights[k] * (*this)(mid + 0.5 * h * nodes[k]);
         }
      }
      return sum;
   }
};

} // namespace

// The tail antiderivative contains 1/(1 - n), which used to give NaN for n = 1
// (or n2 = 1), and which is also delicate for n close to 1 and for the constant
// tail n = 0. Check these cases, with independent values for the left and right
// tail and with a != a2, against an independent quadrature of the shape.
TEST(RooHypatia2, AnalyticIntegrationTailExponents)
{
   constexpr double eps = 1e-14;

   const double lambda = -1.5;
   const double sigma = 1.3;
   const double mu = 0.3;
   const double a = 0.7;
   const double a2 = 1.9;

   // {n, n2}
   const std::vector<std::array<double, 2>> exponents{
      {1., 2.},  {2., 1.},  {1., 1.}, {1. + eps, 1. - eps}, {1. - eps, 1. + eps},
      {0., 0.5}, {0.5, 0.}, {0., 0.}, {3., 1. + eps}};

   // Ranges that hit every branch of the analytic integral: left tail only,
   // right tail only, core only, and the ranges spanning the core and one or
   // both tails.
   const std::vector<std::array<double, 2>> ranges{{-8., -2.}, {5., 12.},   {-0.5, 1.5},
                                                   {-8., 1.5}, {-0.5, 12.}, {-8., 12.}};

   for (auto const &ex : exponents) {
      RooRealVar x{"x", "x", 0., -20., 20.};
      RooRealVar lambdaVar{"lambda", "lambda", lambda, -3., -1.};
      RooConstVar zero{"zero", "zero", 0.};
      RooConstVar sigmaVar{"sigma", "sigma", sigma};
      RooConstVar muVar{"mu", "mu", mu};
      RooConstVar aVar{"a", "a", a};
      RooConstVar nVar{"n", "n", ex[0]};
      RooConstVar a2Var{"a2", "a2", a2};
      RooConstVar n2Var{"n2", "n2", ex[1]};

      RooHypatia2 pdf{"pdf", "pdf", x, lambdaVar, zero, zero, sigmaVar, muVar, aVar, nVar, a2Var, n2Var};

      const Hypatia2Reference ref{lambda, sigma, a, ex[0], a2, ex[1]};

      for (auto const &r : ranges) {
         const std::string msg = "n = " + std::to_string(ex[0]) + ", n2 = " + std::to_string(ex[1]) + ", range [" +
                                 std::to_string(r[0]) + ", " + std::to_string(r[1]) + "]";
         x.setRange("test", r[0], r[1]);
         std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(x, RooFit::Range("test"))};

         // Make sure that the analytic integral is really what is tested
         auto &realIntegral = dynamic_cast<RooRealIntegral &>(*integral);
         ASSERT_TRUE(realIntegral.numIntRealVars().empty()) << msg;

         const double val = integral->getVal();
         const double expected = ref.integrate(r[0] - mu, r[1] - mu);
         ASSERT_FALSE(std::isnan(val)) << msg;
         EXPECT_NEAR(val, expected, 1e-9 * expected) << msg;
      }
   }
}

// For lambda = -3/2, sigma = 1, a = a2 = 1 and the constant tails n = n2 = 0, the
// integral over [-2, 2] is known in closed form: the core (1 + x^2)^-2 on
// [-1, 1] integrates to 1/2 + pi/4, and the two constant tails of height 1/4
// on [-2, -1] and [1, 2] add 1/2.
TEST(RooHypatia2, AnalyticIntegrationConstantTails)
{
   RooRealVar x{"x", "x", -2., 2.};
   RooRealVar lambda{"lambda", "lambda", -1.5, -3., -1.};
   RooConstVar zero{"zero", "zero", 0.};
   RooConstVar one{"one", "one", 1.};

   RooHypatia2 pdf{"pdf", "pdf", x, lambda, zero, zero, one, zero, one, zero, one, zero};

   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(x)};
   ASSERT_TRUE(dynamic_cast<RooRealIntegral &>(*integral).numIntRealVars().empty());

   EXPECT_NEAR(integral->getVal(), 1. + M_PI / 4., 1e-12);
}
