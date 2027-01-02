// Tests for Minuit2, covering former bugs and regressions
//
// Author: Jonas Rembser, CERN 01/2026

#include <Minuit2/FCNBase.h>
#include <Minuit2/FumiliFCNBase.h>
#include <Minuit2/FumiliMinimizer.h>
#include <Minuit2/MnContours.h>
#include <Minuit2/ContoursError.h>
#include <Minuit2/MnHesse.h>
#include <Minuit2/MnMigrad.h>
#include <Minuit2/MnParameterTransformation.h>
#include <Minuit2/MnScan.h>
#include <Minuit2/MnSimplex.h>
#include <Minuit2/MnUserParameters.h>
#include <Minuit2/MnUserParameterState.h>
#include <Minuit2/MnUserTransformation.h>
#include <Minuit2/MnMinos.h>
#include <Minuit2/MinosError.h>
#include <Minuit2/Minuit2Minimizer.h>
#include <Math/Functor.h>
#include <Minuit2/AnalyticalGradientCalculator.h>
#include <Minuit2/MinimumParameters.h>
#include <Minuit2/FunctionGradient.h>
#include <Minuit2/MnMatrix.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnPrint.h>
#include <Minuit2/MnPosDef.h>
#include <Minuit2/MnMachinePrecision.h>
#include <Minuit2/MinimumError.h>
#include <Minuit2/SimplexMinimizer.h>
#include <Minuit2/VariableMetricMinimizer.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

class QuadraticFCNBase : public ROOT::Minuit2::FCNBase {
public:
   double operator()(const std::vector<double> &p) const override
   {
      const double x = p[0];
      const double y = p[1];
      const double z = p[2];
      // clang-format off
      return x*x + 10*y*y + 100*z*z + 2*x*y + 4*x*z + 8*y*z;
      // clang-format on
   }

   bool HasGradient() const override { return true; }
   bool HasG2() const override { return false; }

   std::vector<double> Gradient(const std::vector<double> &p) const override
   {
      // clang-format off
      return {
         2 * p[0] + 2 * p[1] + 4 * p[2],
         20 * p[1] + 2 * p[0] + 8 * p[2],
         200 * p[2] + 4 * p[0] + 8 * p[1]
      };
      // clang-format on
   }

   double Up() const override { return 1.0; }
};

class QuadraticFCNWithHessian : public QuadraticFCNBase {
public:
   bool HasHessian() const override { return true; }

   std::vector<double> Hessian(const std::vector<double> &) const override
   {
      // Row-major 3x3 Hessian in *external* parameter space
      // clang-format off
      return {
         2,   2,   4,
         2,  20,   8,
         4,   8, 200
      };
      // clang-format on
   }
};

class QuadraticFCNNoHessian : public QuadraticFCNBase {
public:
   bool HasHessian() const override { return false; }
};

// ----------------------------------------------------------------------
// Shared test helper
// ----------------------------------------------------------------------

template <typename FCN>
void RunHessianExternalIndexingTest(const FCN &fcn, double tolerance)
{
   using namespace ROOT::Minuit2;

   MnUserParameters upar;
   upar.Add("x", 1.0, 0.1);
   upar.Add("y", 2.0, 0.1);
   upar.Add("z", 3.0, 0.1);

   // Break internal/external identity mapping
   upar.Fix("x");

   MnMigrad migrad(fcn, upar);
   FunctionMinimum min = migrad();

   const auto &hessian = min.Error().Hessian();

   // Only floating parameters must appear in the Hessian
   ASSERT_EQ(hessian.Nrow(), 2);

   // Internal parameters are (y, z)
   //
   // Expected Hessian:
   // [20   8]
   // [ 8 200]

   EXPECT_NEAR(hessian(0, 0), 20.0, tolerance);
   EXPECT_NEAR(hessian(0, 1), 8.0, tolerance);
   EXPECT_NEAR(hessian(1, 1), 200.0, tolerance);
}

// ----------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------

// Check that for both the numeric an analytical case, Hessians are only
// computed for the floating parameters.

TEST(Minuit2, HessianExternalIndexing_Numeric)
{
   QuadraticFCNNoHessian fcn;

   // Numeric second derivatives are not exact: relax tolerance
   RunHessianExternalIndexingTest(fcn, /*tolerance=*/1e-6);
}

TEST(Minuit2, HessianExternalIndexing_Analytic)
{
   QuadraticFCNWithHessian fcn;

   // The tolerance is non-zero to account for floating point effects
   RunHessianExternalIndexingTest(fcn, /*tolerance=*/1e-12);
}

// If the FCN has a gradient but no Hessian, HESSE has to compute the Hessian
// numerically, also when it starts from a user state instead of a minimum.
TEST(Minuit2, HesseFromStateWithGradientOnly)
{
   using namespace ROOT::Minuit2;

   QuadraticFCNBase fcn;
   ASSERT_TRUE(fcn.HasGradient());
   ASSERT_FALSE(fcn.HasHessian());

   MnUserParameterState state;
   for (auto name : {"x", "y", "z"})
      state.Add(name, 0., 0.1);
   const auto result = MnHesse{}(fcn, state);
   EXPECT_EQ(result.CovarianceStatus(), 3);

   FunctionMinimum min = MnMigrad(fcn, state)();
   MnHesse{}(fcn, min);
   for (unsigned int i = 0; i < 3; i++)
      EXPECT_NEAR(result.Error(i), min.UserState().Error(i), 1.e-6);
}

TEST(Minuit2, HesseFromStateWithAnalyticalHessianCountsCalls)
{
   using namespace ROOT::Minuit2;
   struct CountingBowl : QuadraticFCNWithHessian {
      double operator()(const std::vector<double> &p) const override
      {
         ++fCalls;
         return QuadraticFCNWithHessian::operator()(p);
      }
      mutable unsigned int fCalls = 0;
   } fcn;

   MnUserParameterState state;
   for (auto name : {"x", "y", "z"})
      state.Add(name, 0., 0.1);
   for (unsigned int pass = 1; pass <= 2; ++pass) {
      state = MnHesse{}(fcn, state);
      EXPECT_EQ(state.CovarianceStatus(), 3);
      EXPECT_EQ(fcn.fCalls, pass);
      EXPECT_EQ(state.NFcn(), fcn.fCalls);
   }
}

// Minuit2Minimizer::Hesse has to use the current error definition, as GetMinosError and Contour do. It can change
// after the minimization: the user sets a new one, or computes a contour at another level and sets it back.
TEST(Minuit2, MinimizerHesseUsesCurrentErrorDef)
{
   // The errors are 1 and 2 for an error definition of 1, and scale with its square root.
   ROOT::Math::Functor fcn([](const double *x) { return x[0] * x[0] + 0.25 * x[1] * x[1]; }, 2);

   ROOT::Minuit2::Minuit2Minimizer minimizer;
   minimizer.SetFunction(fcn);
   minimizer.SetVariable(0, "x", 1., 0.1);
   minimizer.SetVariable(1, "y", 1., 0.1);
   ASSERT_TRUE(minimizer.Minimize());
   EXPECT_NEAR(minimizer.Errors()[0], 1., 1.e-3);
   EXPECT_NEAR(minimizer.Errors()[1], 2., 1.e-3);

   minimizer.SetErrorDef(4.);
   ASSERT_TRUE(minimizer.Hesse());
   EXPECT_NEAR(minimizer.Errors()[0], 2., 1.e-3);
   EXPECT_NEAR(minimizer.Errors()[1], 4., 1.e-3);

   // The contour stores its error definition in the function minimum.
   unsigned int npoints = 8;
   std::vector<double> x(npoints);
   std::vector<double> y(npoints);
   ASSERT_TRUE(minimizer.Contour(0, 1, npoints, x.data(), y.data()));
   minimizer.SetErrorDef(1.);
   ASSERT_TRUE(minimizer.Hesse());
   EXPECT_NEAR(minimizer.Errors()[0], 1., 1.e-3);
   EXPECT_NEAR(minimizer.Errors()[1], 2., 1.e-3);

   // Without a function minimum, Hesse takes the error definition from the FCN.
   ROOT::Minuit2::Minuit2Minimizer fresh;
   fresh.SetFunction(fcn);
   fresh.SetVariable(0, "x", 1., 0.1);
   fresh.SetVariable(1, "y", 1., 0.1);
   fresh.SetErrorDef(4.);
   ASSERT_TRUE(fresh.Hesse());
   EXPECT_NEAR(fresh.Errors()[0], 2., 1.e-3);
   EXPECT_NEAR(fresh.Errors()[1], 4., 1.e-3);
}

class RosenbrockFCNWithoutG2 : public ROOT::Minuit2::FCNBase {

public:
   static int &G2CallCounter()
   {
      static int counter = 0;
      return counter;
   }

   double Up() const override { return 1.0; }

   // Rosenbrock: (1-x)^2 + 100*(y-x^2)^2
   double operator()(std::vector<double> const &p) const override
   {
      const double x = p.at(0);
      const double y = p.at(1);
      const double a = (1.0 - x);
      const double b = (y - x * x);
      return a * a + 100.0 * b * b;
   }

   bool HasGradient() const override { return true; }
   bool HasHessian() const override { return true; }

   // we claim we do NOT provide G2
   bool HasG2() const override { return false; }

   std::vector<double> Gradient(std::vector<double> const &p) const override
   {
      const double x = p.at(0);
      const double y = p.at(1);

      // gradient[x] = 400*x*(x^2 - y) + 2*x - 2
      // gradient[y] = -200*x^2 + 200*y
      std::vector<double> g(2);
      g[0] = 400.0 * x * (x * x - y) + 2.0 * x - 2.0;
      g[1] = -200.0 * x * x + 200.0 * y;
      return g;
   }

   // hxx = 1200*x^2 - 400*y + 2
   // hxy = -400*x
   // hyy = 200
   std::vector<double> Hessian(std::vector<double> const &p) const override
   {
      const double x = p.at(0);
      const double y = p.at(1);

      const double hxx = 1200.0 * x * x - 400.0 * y + 2.0;
      const double hxy = -400.0 * x;
      const double hyy = 200.0;

      std::vector<double> h(2 * 2);
      h[0] = hxx; // (0,0)
      h[1] = hxy; // (0,1)
      h[2] = hyy; // (1,1)
      h[3] = hxy; // (1,0)
      return h;
   }

   std::vector<double> G2(std::vector<double> const &p) const override
   {
      ++G2CallCounter();
      std::vector<double> out(p.size());

      auto hessian = Hessian(p);
      for (std::size_t i = 0; i < p.size(); ++i) {
         out[i] = hessian[i * p.size() + i];
      }

      return out;
   }
};

TEST(Minuit2, InitialErrorsFromCovariance)
{
   using namespace ROOT::Minuit2;
   const std::vector<double> values{1., 2.};
   const std::vector<double> packed{4., -1., 9.};
   const MnUserCovariance cov(packed, 2);
   const MnUserParameterState fromPacked(values, packed, 2);
   const MnUserParameterState fromMatrix(values, cov);
   for (auto state : {&fromPacked, &fromMatrix}) {
      EXPECT_DOUBLE_EQ(state->Error(0), 2.);
      EXPECT_DOUBLE_EQ(state->Error(1), 3.);
      EXPECT_EQ(state->Covariance().Data(), packed);
      EXPECT_DOUBLE_EQ(state->IntCovariance()(0, 1), -0.5);
   }
}

// Verify that the G2() method is not called when we don't claim to implement
// it in the FCN (HasG2() returns false).
//
// The test needs to use the Rosenbrock function to create some setup where the
// initial Hessian estimate is not positive definite, which triggers Minuit to
// go into the negative G2 line search, where accidental G2() calls used to
// happen.
//
// This covers GitHub issue https://github.com/root-project/root/issues/20913
TEST(Minuit2, NoG2CallsWhenFCHasNoG2)
{
   RosenbrockFCNWithoutG2 fcn;

   ROOT::Minuit2::MnUserParameters upar;
   // initial values and step size
   upar.Add("x", 0.0, 0.1);
   upar.Add("y", 1.0, 0.1);

   ROOT::Minuit2::MnMigrad migrad(fcn, upar);
   ROOT::Minuit2::FunctionMinimum min = migrad();

   // The counter needs to be static, because Minuit2 will internally clone the
   // function.
   EXPECT_EQ(RosenbrockFCNWithoutG2::G2CallCounter(), 0)
      << "The G2() method was called, even though we claim to not implement it!";
}

// HESSE computes the errors at the current point. It must not turn a minimum that did not converge into a valid
// one. If HESSE itself fails, a later HESSE can still succeed.
TEST(Minuit2, HesseKeepsStatusOfMinimum)
{
   using namespace ROOT::Minuit2;

   struct Rosenbrock final : FCNBase {
      mutable int fNCalls = 0;
      int fNaNCall = 0; // number of the call that returns NaN, 0 for none
      double Up() const override { return 1.; }
      double operator()(const std::vector<double> &p) const override
      {
         if (++fNCalls == fNaNCall)
            return std::numeric_limits<double>::quiet_NaN();
         const double a = p[1] - p[0] * p[0];
         const double b = 1. - p[0];
         return 100. * a * a + b * b;
      }
   } fcn;

   MnUserParameterState state;
   state.Add("x", -1.2, 0.1);
   state.Add("y", 1., 0.1);

   // MIGRAD stops at the call limit, far from the minimum.
   FunctionMinimum limited = MnMigrad(fcn, state)(30);
   ASSERT_TRUE(limited.HasReachedCallLimit());
   ASSERT_FALSE(limited.IsValid());
   const auto nStates = limited.States().size();
   MnHesse{}(fcn, limited);
   EXPECT_EQ(limited.States().size(), nStates + 1);
   EXPECT_TRUE(limited.HasReachedCallLimit());
   EXPECT_FALSE(limited.IsValid());
   MnHesse{}(fcn, limited);
   EXPECT_TRUE(limited.HasReachedCallLimit());
   EXPECT_FALSE(limited.IsValid());

   // A valid minimum stays valid.
   FunctionMinimum converged = MnMigrad(fcn, state)();
   ASSERT_TRUE(converged.IsValid());
   MnHesse{}(fcn, converged);
   EXPECT_TRUE(converged.IsValid());
   EXPECT_FALSE(converged.HasReachedCallLimit());

   // The same states, marked as above the maximum EDM.
   FunctionMinimum aboveMaxEdm(converged.Seed(), converged.States(), converged.Up(), FunctionMinimum::MnAboveMaxEdm);
   ASSERT_FALSE(aboveMaxEdm.IsValid());
   fcn.fNCalls = 0;
   MnHesse{}(fcn, aboveMaxEdm);
   const int nCallsOfHesse = fcn.fNCalls;
   EXPECT_TRUE(aboveMaxEdm.IsAboveMaxEdm());
   EXPECT_FALSE(aboveMaxEdm.IsValid());

   // HESSE runs out of calls on a converged minimum: the limit counts the calls of MIGRAD too. The minimum is invalid
   // through its last state, and valid again after a HESSE with enough calls.
   FunctionMinimum retried = MnMigrad(fcn, state)();
   MnHesse{}(fcn, retried, retried.NFcn() + 3);
   EXPECT_TRUE(retried.Error().HasReachedCallLimit());
   EXPECT_FALSE(retried.HasReachedCallLimit());
   EXPECT_FALSE(retried.IsValid());
   MnHesse{}(fcn, retried, 100000);
   EXPECT_TRUE(retried.HasAccurateCovar());
   EXPECT_TRUE(retried.IsValid());

   // The same if HESSE gets an EDM of NaN, here because its last function call returns NaN. A minimum above the
   // maximum EDM stays so through both calls.
   for (auto status : {FunctionMinimum::MnValid, FunctionMinimum::MnAboveMaxEdm}) {
      FunctionMinimum min(converged.Seed(), converged.States(), converged.Up(), status);
      Rosenbrock nanAtLastCall;
      nanAtLastCall.fNaNCall = nCallsOfHesse;
      MnHesse{}(nanAtLastCall, min);
      EXPECT_TRUE(std::isnan(min.Edm()));
      EXPECT_FALSE(min.IsValid());
      MnHesse{}(fcn, min);
      EXPECT_TRUE(min.HasAccurateCovar());
      EXPECT_EQ(min.IsValid(), status == FunctionMinimum::MnValid);
   }
}

// Least-squares fit of a simplified, piecewise binding-kinetics model with an
// optional analytical Hessian. The model gradient and Hessian are exact. The
// two rate parameters (ka, kd) have a physical lower limit of zero and are
// started far below the solution.
//
// When parameters have limits, the internal<->external parameter transformation
// is non-linear, so converting the user-provided external Hessian (and G2) to
// internal coordinates requires an extra curvature term proportional to the
// external gradient. Without it, the seed covariance is corrupted and, for this
// configuration, Migrad silently diverges to a completely wrong minimum while
// still reporting validity.
class BindingKineticsFCN : public ROOT::Minuit2::FCNBase {
public:
   explicit BindingKineticsFCN(bool hasHessian) : fHasHessian(hasHessian) {}

   double Up() const override { return 1.0; }
   bool HasGradient() const override { return true; }
   bool HasHessian() const override { return fHasHessian; }

   double operator()(std::vector<double> const &p) const override
   {
      double chi2 = 0.0;
      for (std::size_t i = 0; i < fX.size(); ++i) {
         const double r = (fY[i] - Model(fX[i], p)) / fErr;
         chi2 += r * r;
      }
      return chi2;
   }

   std::vector<double> Gradient(std::vector<double> const &p) const override
   {
      std::vector<double> grad(2, 0.0);
      for (std::size_t i = 0; i < fX.size(); ++i) {
         const double r = (fY[i] - Model(fX[i], p)) / fErr;
         const auto g = ModelGradient(fX[i], p);
         for (int j = 0; j < 2; ++j)
            grad[j] -= 2.0 * r * g[j] / fErr;
      }
      return grad;
   }

   std::vector<double> Hessian(std::vector<double> const &p) const override
   {
      std::vector<double> hess(4, 0.0);
      for (std::size_t i = 0; i < fX.size(); ++i) {
         const double r = (fY[i] - Model(fX[i], p)) / fErr;
         const auto g = ModelGradient(fX[i], p);
         const auto h = ModelHessian(fX[i], p);
         for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k)
               hess[j * 2 + k] -= 2.0 / fErr * (r * h[j * 2 + k] - g[j] * g[k] / fErr);
      }
      return hess;
   }

private:
   static double Model(double x, std::vector<double> const &p)
   {
      const double ka = p[0];
      const double kd = p[1];
      return x < 100 ? 1.0 - std::exp(x * (-ka - kd))
                     : (1.0 - std::exp(-100.0 * ka - 100.0 * kd)) * std::exp(-kd * (x - 100.0));
   }

   static std::vector<double> ModelGradient(double x, std::vector<double> const &p)
   {
      const double ka = p[0];
      const double kd = p[1];
      const double g0 = x < 100 ? x * std::exp(-x * (ka + kd)) : 100.0 * std::exp(-100.0 * ka - kd * x);
      const double g1 = x < 100 ? x * std::exp(-x * (ka + kd))
                                : ((1.0 - std::exp(100.0 * ka + 100.0 * kd)) * (x - 100.0) + 100.0) *
                                     std::exp(-100.0 * ka - kd * (x - 100.0) - 100.0 * kd);
      return {g0, g1};
   }

   static std::vector<double> ModelHessian(double x, std::vector<double> const &p)
   {
      const double ka = p[0];
      const double kd = p[1];
      const double h00 = x < 100 ? -x * x * std::exp(-x * (ka + kd)) : -10000.0 * std::exp(-100.0 * ka - kd * x);
      const double h01 = x < 100 ? -x * x * std::exp(-x * (ka + kd)) : -100.0 * x * std::exp(-100.0 * ka - kd * x);
      const double h11 =
         x < 100 ? -x * x * std::exp(-x * (ka + kd))
                 : (-200.0 * x - (1.0 - std::exp(100.0 * ka + 100.0 * kd)) * (x - 100.0) * (x - 100.0) + 10000.0) *
                      std::exp(-100.0 * ka - kd * (x - 100.0) - 100.0 * kd);
      return {h00, h01, h01, h11};
   }

   bool fHasHessian;

   static constexpr double fErr = 0.001;

   // clang-format off
   inline static const std::vector<double> fX = {
      0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
      160, 170, 180, 190, 200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300};

   // Generated with Model(x, {0.01, 0.01}) plus normal noise of width fErr
   inline static const std::vector<double> fY = {
      0.0014677825891482553, 0.18188013378785522, 0.32992558356212337, 0.45041553188395367,
      0.54794601921519193,   0.63195112024476019, 0.69853633449106323, 0.75286490803859663,
      0.7981616977365642,    0.83331949155031482, 0.86616863624896234, 0.78174922906099609,
      0.70818268046233734,   0.64271424905745012, 0.57898830590860717, 0.52425958636511283,
      0.47459845673511991,   0.43080972773016701, 0.38834996655153947, 0.35178861510658521,
      0.31925150166578198,   0.28732404660033928, 0.26252634588235924, 0.23540772239857896,
      0.21266927896262663,   0.19394038874520433, 0.17446775399099632, 0.15841619132882989,
      0.14478862098494658,   0.13111385920544755, 0.1156468064187659};
   // clang-format on
};

// When a parameter has limits, the internal<->external parameter transformation
// q -> x(q) is non-linear, so the Hessian and G2 (second derivatives) in
// internal coordinates carry an extra diagonal term beyond (dx/dq)^2 H_ext:
//
//   H_int(i,i) = (dx/dq)^2 H_ext(i,i) + (d^2x/dq^2) g_ext(i)
//
// The analytical-gradient path used to drop the (d^2x/dq^2) g_ext term. At a
// point with a non-zero gradient (i.e. away from the minimum) and a parameter
// close to its limit, this term dominates, which corrupted the Migrad seed and
// could make the minimization silently diverge to a wrong but "valid" result.
//
// This is checked deterministically (no dependence on the chaotic convergence
// behaviour) by comparing the analytical internal Hessian/G2 against a central
// finite difference of the calculator's own internal gradient.
//
// Covers GitHub issue https://github.com/root-project/root/issues/22692
TEST(Minuit2, AnalyticalHessianLimitTransformation)
{
   using namespace ROOT::Minuit2;

   BindingKineticsFCN fcn(/*hasHessian=*/true);

   MnUserParameters upar;
   // Start far from the solution and close to the lower limit: here the external
   // gradient is large and dx/dq is tiny, so the missing curvature term matters.
   upar.Add("ka", 1e-7, 1e-8);
   upar.Add("kd", 1e-7, 1e-8);
   upar.SetLowerLimit(0, 0.0);
   upar.SetLowerLimit(1, 0.0);

   const MnUserParameterState state(upar);
   const MnUserTransformation &trafo = state.Trafo();
   AnalyticalGradientCalculator agc(fcn, trafo);

   const unsigned int n = 2;

   MnAlgebraicVector q(n);
   for (unsigned int i = 0; i < n; ++i)
      q(i) = state.IntParameters()[i];

   // Internal gradient computed by the calculator at an internal point.
   auto internalGradient = [&](const MnAlgebraicVector &qq) { return agc(MinimumParameters(qq, 0.0)).Grad(); };

   // Analytical internal Hessian.
   MnAlgebraicSymMatrix hAnalytic(n);
   ASSERT_TRUE(agc.Hessian(MinimumParameters(q, 0.0), hAnalytic));

   // Analytical internal G2 (diagonal of the Hessian) via the dedicated method.
   MnAlgebraicVector g2Analytic(n);
   ASSERT_TRUE(agc.G2(MinimumParameters(q, 0.0), g2Analytic));

   // Ground truth: H_int(i,j) = d g_int(i) / d q_j by central finite difference.
   const double h = 1e-6;
   for (unsigned int j = 0; j < n; ++j) {
      MnAlgebraicVector qp(q);
      MnAlgebraicVector qm(q);
      qp(j) += h;
      qm(j) -= h;
      const MnAlgebraicVector gp = internalGradient(qp);
      const MnAlgebraicVector gm = internalGradient(qm);
      for (unsigned int i = 0; i < n; ++i) {
         const double fd = (gp(i) - gm(i)) / (2.0 * h);
         // Relative tolerance: the second derivatives span several orders of
         // magnitude, and dropping the curvature term changes them by ~100%.
         const double tol = 1e-3 * std::max(std::abs(fd), 1.0);
         EXPECT_NEAR(hAnalytic(i, j), fd, tol) << "Hessian mismatch at (" << i << "," << j << ")";
         if (i == j) {
            EXPECT_NEAR(g2Analytic(i), fd, tol) << "G2 mismatch at " << i;
         }
      }
   }
}

// Changing the limits of a parameter that already has limits must not move its
// starting point. The internal value belongs to the previous transformation.
TEST(Minuit2, ChangeLimitsOfLimitedParameter)
{
   using namespace ROOT::Minuit2;
   MnUserParameterState state;
   // a fixed parameter first, so that internal and external indices differ
   state.Add("fixed", 1., 0.1);
   state.Fix("fixed");
   state.Add("x", 1.5, 0.1, 0., 4.);

   auto start = [&] { return state.Int2ext(0, state.IntParameters()[0]); };

   state.SetLimits("x", 0., 4.);
   EXPECT_NEAR(start(), 1.5, 1.e-12);
   state.SetUpperLimit("x", 3.);
   EXPECT_NEAR(start(), 1.5, 1.e-12);
   state.SetLowerLimit("x", 0.);
   EXPECT_NEAR(start(), 1.5, 1.e-12);
   // MinuitParameter accepts the limits in either order
   state.SetLimits("x", 5., -1.);
   EXPECT_NEAR(start(), 1.5, 1.e-12);
   EXPECT_DOUBLE_EQ(state.Value("x"), 1.5);

   // A value outside the new limits still starts 10% of the error inside
   state.SetLowerLimit("x", 2.);
   EXPECT_NEAR(start(), 2.01, 1.e-12);
   state.SetUpperLimit("x", 1.);
   EXPECT_NEAR(start(), 0.99, 1.e-12);

   // The same for SetLimits, and for a value exactly on a new limit
   state.SetLimits("x", 2., 3.);
   EXPECT_NEAR(start(), 2.01, 1.e-12);
   state.SetLimits("x", 0., 1.);
   EXPECT_NEAR(start(), 0.99, 1.e-12);
   state.SetLimits("x", 1.5, 3.);
   EXPECT_NEAR(start(), 1.51, 1.e-12);
   state.SetLimits("x", 0., 1.5);
   EXPECT_NEAR(start(), 1.49, 1.e-12);
   state.SetLowerLimit("x", 1.5);
   EXPECT_NEAR(start(), 1.51, 1.e-12);
   state.SetUpperLimit("x", 1.5);
   EXPECT_NEAR(start(), 1.49, 1.e-12);

   // The limit that a one-sided parameter does not have is stored as 0 and must not count
   state.SetValue("x", -1.5);
   state.SetUpperLimit("x", 1.);
   EXPECT_NEAR(start(), -1.5, 1.e-12);

   // A NaN value is replaced by a point inside the limits, by all three functions
   state.SetValue("x", std::numeric_limits<double>::quiet_NaN());
   state.SetLimits("x", 0., 4.);
   EXPECT_NEAR(start(), 3.99, 1.e-12);
   state.SetUpperLimit("x", 3.);
   EXPECT_NEAR(start(), 2.99, 1.e-12);
   state.SetLowerLimit("x", 0.);
   EXPECT_NEAR(start(), 0.01, 1.e-12);
}

TEST(Minuit2, OneSidedTransformationNearLimit)
{
   using namespace ROOT::Minuit2;

   const SqrtLowParameterTransformation low;
   const SqrtUpParameterTransformation up;
   const MnMachinePrecision prec;

   // At these small internal coordinates the external distance is x^2/2
   // to better than the tolerance below, independently of the inverse map.
   constexpr double tolerance = 1e-11;
   for (long double internal : {1e-6L, 3e-7L, -1e-6L}) {
      SCOPED_TRACE(internal);
      const long double distance = internal * internal / 2.;
      EXPECT_NEAR(low.Int2ext(internal, 0.) / distance, 1., tolerance);
      EXPECT_NEAR(up.Int2ext(internal, 0.) / distance, -1., tolerance);
      const long double lowInternal = low.Ext2int(distance, 0., prec);
      const long double upInternal = up.Ext2int(-distance, 0., prec);
      EXPECT_NEAR(lowInternal / std::abs(internal), 1., tolerance);
      EXPECT_NEAR(upInternal / std::abs(internal), 1., tolerance);
      EXPECT_NEAR(low.DExt2Int(distance, 0.) * low.DInt2Ext(lowInternal, 0.), 1., tolerance);
      EXPECT_NEAR(up.DExt2Int(-distance, 0.) * up.DInt2Ext(upInternal, 0.), 1., tolerance);
   }

   for (long double bound : {0.1, 3e-13}) {
      EXPECT_GE(low.Int2ext(0., bound), bound);
      EXPECT_LE(up.Int2ext(0., -bound), -bound);
   }

   EXPECT_EQ(low.Int2ext(0., 2.), 2.);
   EXPECT_EQ(up.Int2ext(0., -2.), -2.);
   EXPECT_EQ(low.Ext2int(2., 2., prec), 0.);
   EXPECT_EQ(up.Ext2int(-2., -2., prec), 0.);
   EXPECT_EQ(low.Ext2int(1.75, 2., prec), 0.);
   EXPECT_EQ(up.Ext2int(-1.75, -2., prec), 0.);

   const long double infinity = std::numeric_limits<long double>::infinity();
   EXPECT_EQ(low.DExt2Int(-0.L, 0.L), infinity);
   EXPECT_EQ(up.DExt2Int(0.L, -0.L), -infinity);
   EXPECT_EQ(low.DExt2Int(0., 2.), -infinity);
   EXPECT_EQ(up.DExt2Int(0., -2.), infinity);

   // An external distance of one has the internal coordinate sqrt(3).
   const long double internal = std::sqrt(3.L);
   EXPECT_NEAR(low.Ext2int(3., 2., prec), internal, tolerance);
   EXPECT_NEAR(up.Ext2int(-3., -2., prec), internal, tolerance);
   EXPECT_NEAR(low.Int2ext(internal, 2.), 3., tolerance);
   EXPECT_NEAR(up.Int2ext(internal, -2.), -3., tolerance);
}

namespace {

class TwoBinPoissonFCN final : public ROOT::Minuit2::FCNBase {
public:
   explicit TwoBinPoissonFCN(double scale) : fScale(scale) {}

   double operator()(const std::vector<double> &p) const override
   {
      const double amplitude = p[0] / fScale;
      return Deviance(3. + amplitude * std::pow(2., p[1] - 2.)) + Deviance(3. + amplitude * std::pow(0.5, p[1] - 2.));
   }

   double Up() const override { return 1.; }

private:
   static double Deviance(double mean) { return 2. * (mean - 7. - 7. * std::log(mean / 7.)); }

   double fScale;
};

} // namespace

TEST(Minuit2, ContourCountsBorderSearches)
{
   using namespace ROOT::Minuit2;
   struct Circle : FCNBase {
      mutable unsigned int calls = 0;
      double operator()(const std::vector<double> &p) const override
      {
         ++calls;
         return p[0] * p[0] + p[1] * p[1];
      }
      double Up() const override { return 1.; }
   } fcn;
   MnUserParameterState state;
   state.Add("x", 0., 0.1, -0.8, 0.8);
   state.Add("y", 0., 0.1);
   const auto minimum = MnMigrad(fcn, state)();
   ASSERT_TRUE(minimum.IsValid());
   fcn.calls = 0;
   const auto contour = MnContours(fcn, minimum).Contour(0, 1, 8);
   ASSERT_EQ(contour().size(), 8u);
   EXPECT_EQ(contour.NFcn(), fcn.calls);
}

TEST(Minuit2, MinosInSmallUnits)
{
   using namespace ROOT::Minuit2;
   struct Bowl final : FCNBase {
      double unit = 1.;
      double Up() const override { return 1.; }
      double operator()(const std::vector<double> &p) const override
      {
         const double dx = (p[0] / unit - 1.5) / 0.1;
         return dx * dx + p[1] * p[1];
      }
   } fcn;

   for (double unit : {1., 1.e-16, 1.e-24}) {
      SCOPED_TRACE(unit);
      fcn.unit = unit;
      for (double upper : {4., 1.55}) {
         SCOPED_TRACE(upper);
         MnUserParameterState state;
         state.Add("x", 1.5 * unit, 0.1 * unit, 0., upper * unit);
         state.Add("y", 0., 0.1);
         const auto minimum = MnMigrad(fcn, state)();
         ASSERT_TRUE(minimum.IsValid());
         ASSERT_NEAR(minimum.UserState().Value(0) / unit, 1.5, 1.e-6);
         const auto error = MnMinos(fcn, minimum).Minos(0);
         ASSERT_TRUE(error.IsValid());
         EXPECT_GT(error.NFcn(), 0u);
         EXPECT_FALSE(error.AtLowerLimit());
         EXPECT_EQ(error.AtUpperLimit(), upper < 1.6);
         EXPECT_NEAR(error.Lower() / unit, -0.1, 1.e-4);
         EXPECT_NEAR(error.Upper() / unit, std::min(upper, 1.6) - 1.5, 1.e-4);
      }
   }
}

TEST(Minuit2, MinosAtExactLimit)
{
   using namespace ROOT::Minuit2;
   struct Bowl final : FCNBase {
      mutable unsigned int calls = 0;
      double Up() const override { return 1.; }
      double operator()(const std::vector<double> &p) const override
      {
         ++calls;
         return p[0] * p[0] + p[1] * p[1];
      }
   } fcn;

   for (double limit : {1., -1.}) {
      SCOPED_TRACE(limit);
      MnUserParameterState state;
      state.Add("x", limit, 0.1);
      state.Add("y", 0., 0.1);
      if (limit > 0.)
         state.SetLowerLimit(0, limit);
      else
         state.SetUpperLimit(0, limit);

      const auto minimum = MnMigrad(fcn, state)();
      ASSERT_TRUE(minimum.IsValid());
      ASSERT_EQ(minimum.UserState().Value(0), limit);

      const MnMinos minos(fcn, minimum);
      const auto before = fcn.calls;
      const auto edge = limit > 0. ? minos.Loval(0) : minos.Upval(0);
      EXPECT_TRUE(edge.IsValid());
      EXPECT_TRUE(edge.AtLimit());
      EXPECT_TRUE(edge.State().Parameter(0).IsFixed());
      EXPECT_EQ(edge.NFcn(), 0u);
      EXPECT_EQ(fcn.calls, before);

      const auto error = minos.Minos(0);
      EXPECT_TRUE(error.IsValid());
      EXPECT_EQ(error.AtLowerLimit(), limit > 0.);
      EXPECT_EQ(error.AtUpperLimit(), limit < 0.);
      EXPECT_EQ(limit > 0. ? error.Lower() : error.Upper(), 0.);
      EXPECT_NEAR(limit > 0. ? error.Upper() : -error.Lower(), std::sqrt(2.) - 1., 1.e-3);
   }
}

// The precision set by the user must survive a fit, because MINOS, HESSE and
// further calls of the same MnApplication start from the resulting state.
TEST(Minuit2, KeepPrecisionAfterFit)
{
   using namespace ROOT::Minuit2;

   const double eps = 1.e-10;
   QuadraticFCNBase fcn;
   MnUserParameterState state;
   state.Add("x", 1., 0.1);
   state.Add("y", 1., 0.1, -2., 2.);
   state.Add("z", 1., 0.1);
   state.SetPrecision(eps);

   MnMigrad migrad(fcn, state);
   FunctionMinimum min = migrad();
   ASSERT_TRUE(min.IsValid());
   EXPECT_DOUBLE_EQ(min.UserState().Precision().Eps(), eps);
   EXPECT_DOUBLE_EQ(migrad.State().Precision().Eps(), eps);

   MnHesse{}(fcn, min);
   EXPECT_DOUBLE_EQ(min.UserState().Precision().Eps(), eps);
   struct NumericFCN : QuadraticFCNBase {
      bool HasGradient() const override { return false; }
   } numeric;
   EXPECT_DOUBLE_EQ(MnHesse{}(numeric, state).Precision().Eps(), eps);

   // the states that MINOS returns, and a state without a covariance
   EXPECT_DOUBLE_EQ(MnMinos(fcn, min).Loval(0).State().Precision().Eps(), eps);
   EXPECT_DOUBLE_EQ(MnSimplex(fcn, state)().UserState().Precision().Eps(), eps);
}

// SetValue clamps a limited parameter. A fixed parameter is read from the cache on each function call.
TEST(Minuit2, FixedParameterOutsideLimits)
{
   using namespace ROOT::Minuit2;
   struct Bowl : FCNBase {
      mutable double fixed = 0.;
      double operator()(const std::vector<double> &p) const override
      {
         fixed = p[0];
         return (p[1] - p[0]) * (p[1] - p[0]);
      }
      double Up() const override { return 1.; }
   } fcn;
   MnUserParameterState state;
   state.Add("fixed", 0., 0.1, -1., 1.);
   state.Add("free", 0., 0.1);
   state.Fix(0);
   for (double limit : {-1., 1.}) {
      state.SetValue(0, 2. * limit);
      const FunctionMinimum min = MnMigrad(fcn, state)();
      ASSERT_TRUE(min.IsValid());
      EXPECT_DOUBLE_EQ(state.Value(0), limit);
      EXPECT_DOUBLE_EQ(fcn.fixed, limit);
      EXPECT_NEAR(min.UserState().Value(1), limit, 1.e-5);
   }
}

// The state of a fit stores the point where the fit ended, also at a two-sided
// limit and with a coarse precision. HESSE on that state is computed there.
TEST(Minuit2, KeepPointAtLimitWithCoarsePrecision)
{
   using namespace ROOT::Minuit2;

   struct Fcn : FCNBase {
      double operator()(const std::vector<double> &p) const override
      {
         return (p[0] - 1) * (p[0] - 1) + (p[1] - 2) * (p[1] - 2);
      }
      double Up() const override { return 1.; }
   } fcn;
   MnUserParameterState state;
   state.Add("x", 0.5, 0.1);
   state.Add("y", 0.5, 0.1, 0., 1.); // the minimum is at y = 2, outside the limits
   state.SetPrecision(1.e-7);

   const FunctionMinimum min = MnMigrad(fcn, state)();
   const MnUserParameterState hesse = MnHesse{}(fcn, min.UserState());
   EXPECT_DOUBLE_EQ(hesse.Precision().Eps(), 1.e-7);
   EXPECT_NEAR(hesse.Value("y"), min.UserState().Value("y"), 1.e-6);
   EXPECT_NEAR(hesse.Fval(), min.Fval(), 1.e-6);
}

// A precision <= 0 leaves the choice to Minuit2, also after a fit of the same minimizer with a precision.
TEST(Minuit2, MinimizerPrecisionBackToDefault)
{
   ROOT::Math::Functor fcn([](const double *x) { return x[0] * x[0] + 0.25 * x[1] * x[1]; }, 2);

   ROOT::Minuit2::Minuit2Minimizer minimizer;
   minimizer.SetFunction(fcn);
   minimizer.SetVariable(0, "x", 1., 0.1);
   minimizer.SetVariable(1, "y", 1., 0.1);

   minimizer.SetPrecision(1.e-7);
   ASSERT_TRUE(minimizer.Minimize());
   EXPECT_DOUBLE_EQ(minimizer.State().Precision().Eps(), 1.e-7);

   minimizer.SetPrecision(-1.);
   ASSERT_TRUE(minimizer.Minimize());
   EXPECT_DOUBLE_EQ(minimizer.State().Precision().Eps(), ROOT::Minuit2::MnMachinePrecision().Eps());
}

TEST(Minuit2, MigradNearOneSidedLimit)
{
   using namespace ROOT::Minuit2;

   for (double scale : {1., 1e-12, 1e-13, -1., -1e-12, -1e-13}) {
      SCOPED_TRACE(scale);
      TwoBinPoissonFCN fcn(scale);
      MnUserParameters params;
      params.Add("x", 0.75 * scale, 0.5 * std::abs(scale));
      if (scale > 0.)
         params.SetLowerLimit(0, 0.);
      else
         params.SetUpperLimit(0, 0.);
      params.Add("y", 3.25, 0.15, 1.2, 4.);

      const FunctionMinimum min = MnMigrad(fcn, params, MnStrategy(1))(6000, 1e-4);
      ASSERT_TRUE(min.IsValid());
      const double x = min.UserState().Value(0);
      const double y = min.UserState().Value(1);
      const double observed = fcn({x, y});

      // Both Poisson terms vanish at x/scale = 4 and y = 2.
      EXPECT_EQ(fcn({4. * scale, 2.}), 0.);
      EXPECT_NEAR(min.Fval(), observed, 1e-12);
      EXPECT_NEAR(observed, 0., 1e-4);
      EXPECT_NEAR(x / scale, 4., 0.02);
      EXPECT_NEAR(y, 2., 0.02);

      // Compare two nearby feasible points that lower the cost of the old
      // spurious solution at the smaller parameter scales.
      EXPECT_GE(fcn({x + 0.01 * scale, y}), observed);
      ASSERT_GT(y, 1.21);
      EXPECT_GE(fcn({x, y - 0.01}), observed);
   }
}

TEST(Minuit2, TwoSidedTransformationNearLimit)
{
   using namespace ROOT::Minuit2;

   const SinParameterTransformation trafo;
   const MnMachinePrecision prec;
   constexpr double range = 1e9;

   // The internal value is an angle next to -pi/2 or pi/2, which limits the precision of small distances.
   constexpr double tolerance = 1e-8;
   for (double fraction : {1e-3, 1e-9, 1e-12}) {
      SCOPED_TRACE(fraction);
      const double distance = fraction * range;
      const long double lowInternal = trafo.Ext2int(distance, range, 0., prec);
      const long double upInternal = trafo.Ext2int(-distance, 0., -range, prec);
      EXPECT_NEAR(trafo.Int2ext(lowInternal, range, 0.) / distance, 1., tolerance);
      EXPECT_NEAR(trafo.Int2ext(upInternal, 0., -range) / distance, -1., tolerance);
      // At the fraction f of the range, the derivative of the external value is range * sqrt(f * (1 - f)).
      const double derivative = range * std::sqrt(fraction * (1. - fraction));
      EXPECT_NEAR(trafo.DInt2Ext(lowInternal, range, 0.) / derivative, 1., tolerance);
      EXPECT_NEAR(trafo.DInt2Ext(upInternal, 0., -range) / derivative, 1., tolerance);
   }

   // Use the double precision angle stored by MnUserParameterState.
   // At this distance the old guard did not trigger, but 1 - |sin(u)|
   // can already lose about six digits in double precision.
   constexpr double d = 1.e-6;
   const double low = trafo.Ext2int(d, 1., 0., prec);
   const double high = trafo.Ext2int(-d, 0., -1., prec);
   EXPECT_NEAR(trafo.Int2ext(low, 1., 0.) / d, 1., 1.e-12);
   EXPECT_NEAR(trafo.Int2ext(high, 0., -1.) / d, -1., 1.e-12);

   // The derivative vanishes at the limits, so values on or outside them map to a point slightly inside.
   const long double inside = 2. * std::atan(1.) - 8. * std::sqrt(prec.Eps2());
   for (double value : {0., -1.})
      EXPECT_NEAR(trafo.Ext2int(value, range, 0., prec), -inside, 1e-15);
   for (double value : {range, 2. * range})
      EXPECT_NEAR(trafo.Ext2int(value, range, 0., prec), inside, 1e-15);

   // Compare with the plain formula away from the limits. Use the same sine
   // overload as Int2ext since argument reduction can differ for large angles.
   for (long double internal : {-2e9, -7., -1.2, 0.3, 1.2, 4., 1e8, 1e12}) {
      SCOPED_TRACE(internal);
      EXPECT_NEAR(trafo.Int2ext(internal, 3., -1.), 1. + 2. * std::sin(internal), 1e-14);
   }
}

namespace {

// Parabola that records where it is evaluated first. Only Fumili uses the derivatives from EvaluateAll.
class ParabolaFCN final : public ROOT::Minuit2::FumiliFCNBase {
public:
   ParabolaFCN(double minimum, double sigma) : FumiliFCNBase(1), fMinimum(minimum), fSigma(sigma) {}

   double operator()(const std::vector<double> &p) const override
   {
      if (std::isnan(fFirst))
         fFirst = p[0];
      return (p[0] - fMinimum) * (p[0] - fMinimum) / (fSigma * fSigma);
   }

   double Up() const override { return 1.; }
   bool HasGradient() const override { return false; }

   void EvaluateAll(const std::vector<double> &p) override
   {
      SetFCNValue((*this)(p));
      Gradient()[0] = 2. * (p[0] - fMinimum) / (fSigma * fSigma);
      Hessian()[0] = 2. / (fSigma * fSigma);
   }

   double First() const { return fFirst; }

private:
   double fMinimum;
   double fSigma;
   mutable double fFirst = std::numeric_limits<double>::quiet_NaN();
};

} // namespace

TEST(Minuit2, HesseNearTwoSidedLimit)
{
   using namespace ROOT::Minuit2;

   // The minimum is 1e-9 of the range away from the lower limit.
   constexpr double minimum = 1.;
   constexpr double sigma = 0.1;
   ParabolaFCN fcn(minimum, sigma);
   MnUserParameters params;
   params.Add("x", minimum, 0.3 * sigma, 0., 1e9);

   const MnUserParameterState state = MnHesse{}(fcn, MnUserParameterState{params});
   ASSERT_TRUE(state.IsValid());
   EXPECT_NEAR(fcn.First(), minimum, 1e-8);
   EXPECT_NEAR(state.Value(0), minimum, 1e-8);
   EXPECT_NEAR(state.Error(0), sigma, 1e-3 * sigma);
}

TEST(Minuit2, MinimizersStartAwayFromTwoSidedLimit)
{
   using namespace ROOT::Minuit2;

   // The internal gradient vanishes at a two-sided limit. A start closer than Eps2 / 4 of the range to a limit
   // therefore moves to 16 * Eps2 of the range away from it.
   const double eps2 = MnMachinePrecision{}.Eps2();
   const VariableMetricMinimizer migrad;
   const SimplexMinimizer simplex;
   const FumiliMinimizer fumili;
   const std::vector<const ModularFunctionMinimizer *> minimizers{&migrad, &simplex, &fumili};
   for (const ModularFunctionMinimizer *minimizer : minimizers) {
      for (double start : {0., 1e-12, 0.2 * eps2, 0.3 * eps2}) {
         SCOPED_TRACE(start);
         const double expected = start < 0.25 * eps2 ? 16. * eps2 : start;
         for (bool upper : {false, true}) {
            ParabolaFCN fcn(0.5, 0.1);
            MnUserParameters params;
            params.Add("x", upper ? 1. - start : start, 0.1, 0., 1.);
            minimizer->Minimize(fcn, MnUserParameterState{params});
            EXPECT_NEAR((upper ? 1. - fcn.First() : fcn.First()) / expected, 1., 1e-5);
         }
      }
      // SetLimits keeps the internal value of a parameter on a limit 0.1 * error away from it, for example in the
      // state of a minimum. The minimizers start from that internal value.
      for (bool upper : {false, true}) {
         SCOPED_TRACE(upper);
         ParabolaFCN fcn(0.5, 0.1);
         MnUserParameterState state;
         state.Add("x", upper ? 1. : 0., 0.1);
         state.SetLimits("x", 0., 1.);
         minimizer->Minimize(fcn, state);
         EXPECT_NEAR(upper ? 1. - fcn.First() : fcn.First(), 0.01, 1e-12);
      }
   }
}

// ----------------------------------------------------------------------
// Tests for FCNBase::SecondDerivativeAlwaysVanishes()
// ----------------------------------------------------------------------

// Sum of two additive terms: the first couples parameters (0, 2) and the
// second couples (1, 2), so only the mixed second derivative with respect to
// the pair (0, 1) is identically zero. The full Hessian is:
//
//   [ 4  0 -2]
//   [ 0  4 -2]
//   [-2 -2  6]
class SparseQuadraticFCN : public ROOT::Minuit2::FCNBase {
public:
   double operator()(const std::vector<double> &p) const override
   {
      ++fNCalls;
      const double a = p[0];
      const double b = p[1];
      const double c = p[2];
      // clang-format off
      return (a-1)*(a-1) + (a-c)*(a-c) + (c-1)*(c-1) + (b-c)*(b-c) + (b-1)*(b-1);
      // clang-format on
   }

   double Up() const override { return 1.0; }

   mutable int fNCalls = 0;
};

// Same function, but advertising the identically-vanishing mixed second
// derivative with respect to the (external) parameter pair (0, 1).
class SparseQuadraticFCNWithInfo : public SparseQuadraticFCN {
public:
   bool SecondDerivativeAlwaysVanishes(unsigned int i, unsigned int j) const override
   {
      return (i == 0 && j == 1) || (i == 1 && j == 0);
   }
};

TEST(Minuit2, MigradCountsCallsBeforeNaN)
{
   using namespace ROOT::Minuit2;
   struct Bowl : FCNBase {
      mutable unsigned int calls = 0;
      double Up() const override { return 1.; }
      double operator()(const std::vector<double> &p) const override
      {
         ++calls;
         return p[0] * p[0];
      }
      bool HasGradient() const override { return true; }
      std::vector<double> Gradient(const std::vector<double> &) const override
      {
         return {std::numeric_limits<double>::quiet_NaN()};
      }
   } fcn;
   MnUserParameterState state;
   state.Add("x", 1., 0.1);
   MnMigrad migrad(fcn, state, MnStrategy{0});
   const auto min = migrad();
   EXPECT_FALSE(min.IsValid());
   EXPECT_EQ(static_cast<unsigned int>(min.NFcn()), fcn.calls);
   EXPECT_EQ(migrad.NumOfCalls(), fcn.calls);
}

// The calls of a last line search without improvement have to be counted.
TEST(Minuit2, MigradCountsLastLineSearch)
{
   using namespace ROOT::Minuit2;

   struct CountingFCN : FCNBase {
      mutable unsigned int calls = 0;
      double operator()(const std::vector<double> &p) const override
      {
         ++calls;
         return 1.e5 + p[0] * p[0];
      }
      double Up() const override { return 1.; }
   } fcn;

   MnUserParameterState state;
   state.Add("x", 0., 0.001);
   state.SetLowerLimit("x", 0.);
   MnMigrad migrad(fcn, state, MnStrategy{0});
   const auto min = migrad();
   EXPECT_EQ(static_cast<unsigned int>(min.NFcn()), fcn.calls);
   EXPECT_EQ(migrad.NumOfCalls(), fcn.calls);
}

TEST(Minuit2, MigradCountsCallsWithNoFreeParameters)
{
   using namespace ROOT::Minuit2;
   SparseQuadraticFCN fcn;
   MnUserParameterState state;
   state.Add("a", 0.1);
   state.Add("b", 0.3);
   state.Add("c", 0.5, 0.1);
   state.Fix("c");

   MnMigrad migrad(fcn, state);
   for (unsigned int pass = 1; pass <= 2; ++pass) {
      const auto min = migrad();
      ASSERT_TRUE(min.IsValid());
      EXPECT_EQ(min.NFcn(), 1);
      EXPECT_EQ(fcn.fNCalls, pass);
      EXPECT_EQ(migrad.NumOfCalls(), fcn.fNCalls);
   }
}

TEST(Minuit2, ParameterScanCountsFunctionCalls)
{
   using namespace ROOT::Minuit2;
   SparseQuadraticFCN fcn;
   MnUserParameters upar;
   upar.Add("a", 0.5, 0.1);
   upar.Add("b", 0.5, 0.1);
   upar.Add("c", 0.5, 0.1);
   MnScan scan(fcn, upar);
   for (unsigned int steps : {0u, 1u, 2u, 10u}) {
      scan.Scan(0, steps);
      EXPECT_EQ(scan.NumOfCalls(), static_cast<unsigned int>(fcn.fNCalls));
   }
   scan.Scan(0, 10, 1., -1.);
   EXPECT_EQ(scan.NumOfCalls(), static_cast<unsigned int>(fcn.fNCalls));
}

TEST(Minuit2, ScanCountsFunctionCalls)
{
   using namespace ROOT::Minuit2;

   SparseQuadraticFCN fcn;
   MnUserParameters upar;
   upar.Add("a", 0.5, 0.1);
   upar.Add("b", 0.5, 0.1, 0., 2.);
   upar.Add("c", 0.5, 0.1);
   upar.Fix("a");

   MnScan scan(fcn, upar);
   const FunctionMinimum min = scan();

   ASSERT_TRUE(min.IsValid());
   ASSERT_GT(fcn.fNCalls, 1);
   EXPECT_EQ(min.NFcn(), fcn.fNCalls);
   EXPECT_EQ(scan.NumOfCalls(), static_cast<unsigned int>(fcn.fNCalls));
   EXPECT_DOUBLE_EQ(min.UserState().Value("a"), 0.5);
   EXPECT_DOUBLE_EQ(min.Fval(), fcn(min.UserState().Params()));
}

namespace {

/// Minimize, run MnHesse explicitly, and report the number of FCN calls that
/// the MnHesse run needed in the output parameter.
template <typename FCN>
ROOT::Minuit2::FunctionMinimum RunMigradAndHesse(const FCN &fcn, int &nHesseCalls)
{
   using namespace ROOT::Minuit2;

   MnUserParameters upar;
   upar.Add("a", 0.5, 0.1);
   upar.Add("b", 0.5, 0.1);
   upar.Add("c", 0.5, 0.1);

   MnMigrad migrad(fcn, upar);
   FunctionMinimum min = migrad();

   fcn.fNCalls = 0;
   MnHesse hesse;
   hesse(fcn, min);
   nHesseCalls = fcn.fNCalls;
   return min;
}

} // namespace

// The Hessian from MnHesse must be correct whether or not the FCN advertises
// its identically-vanishing second derivative, and advertising it must save
// function calls.
TEST(Minuit2, SecondDerivativeAlwaysVanishes)
{
   using ROOT::Minuit2::FunctionMinimum;

   const double tol = 1e-5;

   SparseQuadraticFCN fcnDense;
   int nCallsDense = 0;
   const FunctionMinimum minDense = RunMigradAndHesse(fcnDense, nCallsDense);

   SparseQuadraticFCNWithInfo fcnSparse;
   int nCallsSparse = 0;
   const FunctionMinimum minSparse = RunMigradAndHesse(fcnSparse, nCallsSparse);

   for (FunctionMinimum const *min : {&minDense, &minSparse}) {
      const auto &hessian = min->Error().Hessian();
      ASSERT_EQ(hessian.Nrow(), 3);
      EXPECT_NEAR(hessian(0, 0), 4.0, tol);
      EXPECT_NEAR(hessian(1, 1), 4.0, tol);
      EXPECT_NEAR(hessian(2, 2), 6.0, tol);
      EXPECT_NEAR(hessian(0, 1), 0.0, tol);
      EXPECT_NEAR(hessian(0, 2), -2.0, tol);
      EXPECT_NEAR(hessian(1, 2), -2.0, tol);
   }

   // The advertised element must be skipped, not computed: zero up to the
   // round-off of the covariance inversion round-trip (much smaller than
   // finite-difference noise), and with fewer function calls.
   EXPECT_NEAR(minSparse.Error().Hessian()(0, 1), 0.0, 1e-12);
   EXPECT_LT(nCallsSparse, nCallsDense);
}

TEST(Minuit2, HessianStepWithFixedLimitedParameter)
{
   using namespace ROOT::Minuit2;

   // Rounding masks the curvature at the initial step. HESSE needs to
   // expand the step beyond the cap used for limited variables.
   struct Bowl : FCNBase {
      double Up() const override { return 1.; }
      double operator()(const std::vector<double> &p) const override
      {
         const double x = p[0] + p[1];
         return 1.e6 + 1.e-10 * x * x;
      }
   } fcn;
   for (bool fixedFirst : {false, true}) {
      MnUserParameterState state;
      if (fixedFirst)
         state.Add("fixed", 0., 0.1, -1., 1.);
      state.Add("x", 0., 0.01);
      if (!fixedFirst)
         state.Add("fixed", 0., 0.1, -1., 1.);
      state.Fix("fixed");
      const auto result = MnHesse{}(fcn, state);
      EXPECT_EQ(result.CovarianceStatus(), 3);
      EXPECT_NEAR(result.Error("x"), 1.e5, 10.);
   }
}

// With all parameters fixed, HESSE has nothing to compute. It used to read
// from an empty matrix. The result is an empty covariance that counts as
// accurate, so that the callers do not take it for a failed HESSE.
TEST(Minuit2, HessianWithoutFreeParameters)
{
   using namespace ROOT::Minuit2;

   struct NumericFCN : QuadraticFCNBase {
      bool HasGradient() const override { return false; }
   } numeric;
   struct AnalyticFCN : QuadraticFCNBase {
      bool HasHessian() const override { return true; }
      std::vector<double> Hessian(const std::vector<double> &) const override { return {2, 2, 20, 4, 8, 200}; }
   } analytic;

   MnUserParameterState state;
   for (auto name : {"x", "y", "z"}) {
      state.Add(name, 1., 0.1);
      state.Fix(name);
   }

   for (const FCNBase *fcn : {static_cast<const FCNBase *>(&numeric), static_cast<const FCNBase *>(&analytic)}) {
      const auto result = MnHesse{}(*fcn, state);
      EXPECT_TRUE(result.IsValid());
      EXPECT_EQ(result.CovarianceStatus(), 3);
      EXPECT_EQ(result.Covariance().Nrow(), 0u);
      EXPECT_EQ(result.Edm(), 0.);
      EXPECT_DOUBLE_EQ(result.Fval(), 125.);
      EXPECT_EQ(result.Params(), state.Params());

      // at strategy 2 the seed of the minimization runs HESSE as well
      for (unsigned int strategy : {1u, 2u}) {
         FunctionMinimum min = MnMigrad(*fcn, state, MnStrategy(strategy))();
         ASSERT_TRUE(min.IsValid());
         MnHesse{strategy}(*fcn, min);
         EXPECT_TRUE(min.IsValid());
         EXPECT_TRUE(min.HasAccurateCovar());
         EXPECT_EQ(min.Edm(), 0.);
         EXPECT_DOUBLE_EQ(min.Fval(), 125.);
         EXPECT_EQ(min.UserState().Params(), state.Params());
      }
   }

   // what the callers of Minuit2Minimizer::Hesse read, without and with a minimization before it
   ROOT::Math::Functor func([&](const double *p) { return numeric({p[0], p[1], p[2]}); }, 3);
   for (bool minimize : {false, true}) {
      for (int strategy : {1, 2}) {
         Minuit2Minimizer minimizer;
         minimizer.SetFunction(func);
         minimizer.SetStrategy(strategy);
         for (unsigned int i = 0; i < 3; i++)
            minimizer.SetFixedVariable(i, state.Name(i), 1.);
         if (minimize) {
            EXPECT_TRUE(minimizer.Minimize());
         }
         const int status = minimizer.Status();
         EXPECT_TRUE(minimizer.Hesse());
         EXPECT_EQ(minimizer.Status(), status);
         EXPECT_EQ(minimizer.CovMatrixStatus(), 3);
         double hessian[9];
         EXPECT_TRUE(minimizer.GetHessianMatrix(hessian));
      }
   }
}

// With parameter "a" fixed, Minuit's internal parameter indices no longer
// coincide with the external ones that the FCN advertises the vanishing
// second derivative in. If MnHesse did not translate the indices via
// MnUserTransformation::ExtOfInt(), the internal pair (0, 1) = (b, c) would
// be looked up as the advertised external pair (0, 1) = (a, b), wrongly
// zeroing the genuinely non-vanishing (b, c) Hessian element.
TEST(Minuit2, SecondDerivativeAlwaysVanishesFixedParameter)
{
   using namespace ROOT::Minuit2;

   const double tol = 1e-5;

   SparseQuadraticFCNWithInfo fcn;

   MnUserParameters upar;
   upar.Add("a", 1.0, 0.1);
   upar.Add("b", 0.5, 0.1);
   upar.Add("c", 0.5, 0.1);
   upar.Fix("a");

   MnMigrad migrad(fcn, upar);
   FunctionMinimum min = migrad();
   MnHesse hesse;
   hesse(fcn, min);

   // Reduced Hessian in the internal space (b, c)
   const auto &hessian = min.Error().Hessian();
   ASSERT_EQ(hessian.Nrow(), 2);
   EXPECT_NEAR(hessian(0, 0), 4.0, tol);
   EXPECT_NEAR(hessian(0, 1), -2.0, tol);
   EXPECT_NEAR(hessian(1, 1), 6.0, tol);
}

namespace {

// FCN with a gradient in internal coordinates, with the conventions of the multi-process gradient of RooFit: all
// arrays have one entry per parameter, in the order of the external parameters, also if Minuit2 fixed some of them.
// The function is the sum of ((x_i - i) / (i + 1))^2 over three parameters, and parameter 1 has limits.
class InternalGradientFCN final : public ROOT::Minuit2::FCNBase {
public:
   static constexpr unsigned int fNPar = 3;
   static constexpr double fLower = -5.;
   static constexpr double fUpper = 5.;

   double Up() const override { return 1.; }
   bool HasGradient() const override { return true; }
   ROOT::Minuit2::GradientParameterSpace gradParameterSpace() const override
   {
      return ROOT::Minuit2::GradientParameterSpace::Internal;
   }

   double operator()(std::vector<double> const &x) const override
   {
      double sum = 0.;
      for (unsigned int i = 0; i < fNPar; i++)
         sum += Pull(i, x[i]) * Pull(i, x[i]);
      return sum;
   }

   std::vector<double> Gradient(std::vector<double> const &internal) const override
   {
      std::vector<double> grad(fNPar);
      if (internal.size() != fNPar) {
         fWrongSize = true;
         return grad;
      }
      fExternal.resize(fNPar);
      for (unsigned int i = 0; i < fNPar; i++) {
         fExternal[i] = i == 1 ? fTrafo.Int2ext(internal[i], fUpper, fLower) : internal[i];
         grad[i] = 2. * Pull(i, fExternal[i]) / (i + 1.) * Derivative(i, internal[i]);
      }
      return grad;
   }

   using FCNBase::GradientWithPrevResult;
   std::vector<double> GradientWithPrevResult(std::vector<double> const &internal, double *previous_grad,
                                              double *previous_g2, double *previous_gstep, double) const override
   {
      std::vector<double> grad = Gradient(internal);
      if (internal.size() != fNPar)
         return grad;
      // Read and update the previous result of each parameter, as RooFit does.
      for (unsigned int i = 0; i < fNPar; i++) {
         if (!std::isfinite(previous_grad[i]) || !std::isfinite(previous_g2[i]) || !std::isfinite(previous_gstep[i]))
            fPreviousAreFinite = false;
         const double derivative = Derivative(i, internal[i]);
         previous_g2[i] = 2. / ((i + 1.) * (i + 1.)) * derivative * derivative;
         previous_gstep[i] = 0.01;
      }
      return grad;
   }

   // The external values that the last gradient call saw.
   const std::vector<double> &External() const { return fExternal; }
   bool WrongSize() const { return fWrongSize; }
   bool PreviousAreFinite() const { return fPreviousAreFinite; }

private:
   static double Pull(unsigned int i, double x) { return (x - i) / (i + 1.); }
   double Derivative(unsigned int i, double internal) const
   {
      return i == 1 ? fTrafo.DInt2Ext(internal, fUpper, fLower) : 1.;
   }

   ROOT::Minuit2::SinParameterTransformation fTrafo;
   mutable std::vector<double> fExternal;
   mutable bool fWrongSize = false;
   mutable bool fPreviousAreFinite = true;
};

ROOT::Minuit2::MnUserParameterState InternalGradientState()
{
   ROOT::Minuit2::MnUserParameterState state;
   state.Add("a", 0.5, 0.1);
   state.Add("b", 1.5, 0.1, InternalGradientFCN::fLower, InternalGradientFCN::fUpper);
   state.Add("c", 2.5, 0.1);
   return state;
}

} // namespace

// An FCN with a gradient in internal coordinates must get one entry per parameter, also for a fixed parameter,
// which then holds the internal value of that parameter. Minuit2 passed only the free parameters, but read the
// results with the external index, so that both sides read and wrote out of bounds.
TEST(Minuit2, InternalGradientWithFixedParameter)
{
   using namespace ROOT::Minuit2;

   for (unsigned int fixed : {0u, 1u, 2u}) {
      SCOPED_TRACE(fixed);
      InternalGradientFCN fcn;
      MnUserParameterState state = InternalGradientState();
      state.Fix(fixed);
      const FunctionMinimum min = MnMigrad(fcn, state)();
      EXPECT_FALSE(fcn.WrongSize());
      EXPECT_TRUE(fcn.PreviousAreFinite());
      ASSERT_TRUE(min.IsValid());
      ASSERT_EQ(fcn.External().size(), 3u);
      // The gradient was computed with the fixed parameter at its value.
      EXPECT_NEAR(fcn.External()[fixed], state.Value(fixed), 1.e-9);
      for (unsigned int i = 0; i < 3; i++) {
         const double expected = i == fixed ? state.Value(i) : i;
         EXPECT_NEAR(min.UserState().Value(i), expected, 1.e-2) << "parameter " << i;
      }
   }
}

// MINOS fixes the parameter that it scans, so it needs the same.
TEST(Minuit2, InternalGradientInMinos)
{
   using namespace ROOT::Minuit2;

   InternalGradientFCN fcn;
   const FunctionMinimum min = MnMigrad(fcn, InternalGradientState())();
   ASSERT_TRUE(min.IsValid());

   const MnMinos minos(fcn, min);
   for (unsigned int i = 0; i < 3; i++) {
      SCOPED_TRACE(i);
      const MinosError error = minos.Minos(i);
      EXPECT_TRUE(error.IsValid());
      EXPECT_NEAR(error.Lower(), -(i + 1.), 1.e-2);
      EXPECT_NEAR(error.Upper(), i + 1., 1.e-2);
   }
   EXPECT_FALSE(fcn.WrongSize());
   EXPECT_TRUE(fcn.PreviousAreFinite());
}

// ROOT::Fit::Fitter and RooMinimizer look at the bit for a new minimum after each call, also after a failed one.
TEST(Minuit2, MinimizerMinosStatusOfFailedCalls)
{
   // Two wells. MINOS from the one at x = -1 finds the lower one at x = 1.
   bool failAfterNewMinimum = false;
   bool fail = false;
   auto wells = [&](const double *x) {
      if (fail)
         return std::numeric_limits<double>::quiet_NaN();
      const double u = x[0] * x[0] - 1.;
      const double value = 2. * u * u - 0.5 * x[0];
      fail = failAfterNewMinimum && value < 0.;
      return value;
   };
   ROOT::Math::Functor fcn(wells, 1);
   double low, up;

   for (bool failing : {false, true}) {
      SCOPED_TRACE(failing);
      ROOT::Minuit2::Minuit2Minimizer minimizer;
      minimizer.SetPrintLevel(-1);
      minimizer.SetErrorDef(4.);
      minimizer.SetFunction(fcn);
      minimizer.SetVariable(0, "x", -1., 0.1);
      // No minimization yet.
      EXPECT_FALSE(minimizer.GetMinosError(0, low, up));
      EXPECT_EQ(minimizer.MinosStatus(), 0);

      ASSERT_TRUE(minimizer.Minimize());
      ASSERT_LT(minimizer.X()[0], 0.);
      failAfterNewMinimum = failing;
      EXPECT_EQ(minimizer.GetMinosError(0, low, up), !failing);
      EXPECT_NE(minimizer.MinosStatus() & 8, 0);

      // MINOS does not run for a fixed parameter.
      minimizer.FixVariable(0);
      EXPECT_FALSE(minimizer.GetMinosError(0, low, up));
      EXPECT_EQ(minimizer.MinosStatus(), 0);
   }
}

namespace {

// Covariance matrix with variances 4 and 9 and correlation coefficient r.
ROOT::Minuit2::MnAlgebraicSymMatrix Covariance2D(double r)
{
   ROOT::Minuit2::MnAlgebraicSymMatrix cov(2);
   cov(0, 0) = 4.;
   cov(1, 1) = 9.;
   cov(0, 1) = r * 2. * 3.;
   return cov;
}

bool SameMatrix(const ROOT::Minuit2::MnAlgebraicSymMatrix &a, const ROOT::Minuit2::MnAlgebraicSymMatrix &b)
{
   return a.size() == b.size() && std::equal(a.Data(), a.Data() + a.size(), b.Data());
}

} // namespace

// MnPosDef must leave a positive-definite matrix untouched, both when the cheap Cholesky test accepts it and when
// the matrix is so close to singular that only the eigenvalue computation can accept it, and it must still correct
// a matrix whose smallest eigenvalue is below the threshold or negative.
TEST(Minuit2, MnPosDef)
{
   using namespace ROOT::Minuit2;

   const MnMachinePrecision prec;

   // Correlation matrix eigenvalues are 1 - r and 1 + r. The threshold is about 8e-8 for the smallest one.
   for (double r : {0., 0.5, -0.9, 1. - 1e-6}) {
      const MnAlgebraicSymMatrix cov = Covariance2D(r);
      const MinimumError result = MnPosDef()(MinimumError(cov, 0.25), prec);
      EXPECT_TRUE(result.IsPosDef()) << "r = " << r;
      EXPECT_EQ(result.Dcovar(), 0.25) << "r = " << r;
      EXPECT_TRUE(SameMatrix(result.InvHessian(), cov)) << "r = " << r;
   }

   for (double r : {1. - 1e-9, 1., 1.5}) {
      const MnAlgebraicSymMatrix cov = Covariance2D(r);
      const MinimumError result = MnPosDef()(MinimumError(cov, 0.25), prec);
      EXPECT_TRUE(result.IsMadePosDef()) << "r = " << r;
      MnAlgebraicSymMatrix inv = result.InvHessian();
      EXPECT_EQ(Invert(inv), 0) << "r = " << r;
   }

   // Large, well-conditioned matrix: returned untouched.
   const unsigned int n = 300;
   MnAlgebraicSymMatrix cov(n);
   for (unsigned int i = 0; i < n; i++) {
      cov(i, i) = 1. + i;
      if (i + 1 < n)
         cov(i, i + 1) = 0.4 * std::sqrt((1. + i) * (2. + i));
   }
   const MinimumError result = MnPosDef()(MinimumError(cov, 0.), prec);
   EXPECT_TRUE(result.IsPosDef());
   EXPECT_TRUE(SameMatrix(result.InvHessian(), cov));

   // Same matrix with one negative eigenvalue: corrected.
   cov(0, 1) = 1.2 * std::sqrt(2.);
   EXPECT_TRUE(MnPosDef()(MinimumError(cov, 0.), prec).IsMadePosDef());
}

// The inverse of a random positive-definite matrix must satisfy A * A^-1 = 1.
// The covariance of the free parameters must be transformed with the values of
// these parameters, also if a fixed parameter comes first.
TEST(Minuit2, InitialCovarianceWithFixedParameter)
{
   using namespace ROOT::Minuit2;

   MnUserParameters par;
   par.Add("fixed", 0.5, 0.1);
   par.Add("x", 2., 0.1, 0., 4.);
   par.Fix("fixed");
   MnUserCovariance cov(1);
   cov(0, 0) = 4.;

   // At the center of [0, 4], x = 2 + 2 * sin(u) and du/dx = 1/2. The internal
   // covariance also has a factor of 1/2.
   MnUserParameterState state(par, cov);
   EXPECT_NEAR(state.IntCovariance()(0, 0), 0.5, 1.e-12);
}

TEST(Minuit2, ReuseMovedVector)
{
   using namespace ROOT::Minuit2;

   MnAlgebraicVector vector(1);
   vector(0) = 2.;
   MnAlgebraicVector movedVector(2);
   movedVector = std::move(vector);
   ASSERT_EQ(vector.size(), 0u);
   ASSERT_EQ(movedVector.size(), 1u);
   EXPECT_DOUBLE_EQ(movedVector(0), 2.);
   vector = movedVector;
   EXPECT_DOUBLE_EQ(vector(0), 2.);
   MnAlgebraicVector movedAgain(std::move(vector));
   ASSERT_EQ(vector.size(), 0u);
   vector = movedAgain;
   EXPECT_DOUBLE_EQ(vector(0), 2.);
}

TEST(Minuit2, ReuseMovedMatrix)
{
   using namespace ROOT::Minuit2;

   MnAlgebraicSymMatrix matrix(1);
   matrix(0, 0) = 3.;
   MnAlgebraicSymMatrix movedMatrix(2);
   movedMatrix = std::move(matrix);
   ASSERT_EQ(matrix.Nrow(), 0u);
   ASSERT_EQ(movedMatrix.Nrow(), 1u);
   EXPECT_DOUBLE_EQ(movedMatrix(0, 0), 3.);
   matrix = movedMatrix;
   EXPECT_DOUBLE_EQ(matrix(0, 0), 3.);
   MnAlgebraicSymMatrix movedMatrixAgain(std::move(matrix));
   ASSERT_EQ(matrix.Nrow(), 0u);
   matrix = movedMatrixAgain;
   EXPECT_DOUBLE_EQ(matrix(0, 0), 3.);
}

TEST(Minuit2, InvertSymMatrix)
{
   using namespace ROOT::Minuit2;

   const unsigned int n = 50;
   std::mt19937 rng{42};
   std::uniform_real_distribution<double> uniform{-1., 1.};
   std::vector<double> b(n * n);
   for (double &x : b)
      x = uniform(rng);
   // A = B * B^T + n * 1 is positive definite
   MnAlgebraicSymMatrix a(n);
   for (unsigned int i = 0; i < n; i++) {
      for (unsigned int j = 0; j <= i; j++) {
         double sum = (i == j) ? n : 0.;
         for (unsigned int k = 0; k < n; k++)
            sum += b[i * n + k] * b[j * n + k];
         a(i, j) = sum;
      }
   }

   MnAlgebraicSymMatrix inv = a;
   ASSERT_EQ(Invert(inv), 0);
   for (unsigned int i = 0; i < n; i++) {
      for (unsigned int j = 0; j < n; j++) {
         double sum = 0.;
         for (unsigned int k = 0; k < n; k++)
            sum += a(i, k) * inv(k, j);
         EXPECT_NEAR(sum, i == j ? 1. : 0., 1e-12) << "(" << i << ", " << j << ")";
      }
   }
}
