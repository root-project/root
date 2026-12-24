// Tests for the RooTruthModel
// Authors: Jonas Rembser, CERN 11/2023

#include <RooAbsAnaConvPdf.h>
#include <RooBCPGenDecay.h>
#include <RooBDecay.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooConvCoefVar.h>
#include <RooDataSet.h>
#include <RooDecay.h>
#include <RooFit/Evaluator.h>
#include <RooFormulaVar.h>
#include <RooLinearVar.h>
#include <RooPolyVar.h>
#include <RooRealIntegral.h>
#include <RooRealVar.h>
#include <RooTruthModel.h>
#include <RooWorkspace.h>

#include <TFile.h>

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

/// Exercise the default coefficient dependencies with a derived conditional input.
TEST(RooBCPGenDecay, DerivedConditionalMu)
{
   using namespace RooFit;
   const double pi = std::acos(-1.);
   const double expPi = std::exp(-pi);
   RooRealVar t{"t", "", 0.6, 0., pi};
   RooCategory tag{"tag", ""};
   tag.defineType("B0", 1);
   tag.defineType("B0bar", -1);
   RooRealVar s{"s", "", 0., 1.};
   RooFormulaVar mu{"mu", "0.5*@0", {s}};
   RooTruthModel model{"model", "", t};
   const double w = 0.2;
   const double C = 0.3;
   const double S = 0.6;
   const double dw = 0.02;
   RooBCPGenDecay pdf{"pdf",
                      "",
                      t,
                      tag,
                      RooConst(1),
                      RooConst(1),
                      RooConst(w),
                      RooConst(C),
                      RooConst(S),
                      RooConst(dw),
                      mu,
                      model,
                      RooBCPGenDecay::SingleSided};

   for (double first : {0.1, 0.9}) {
      RooArgSet obs{t, tag, s};
      RooDataSet data{"data", "", obs};
      double expected = 0.;
      for (double value : {first, 1. - first}) {
         s.setVal(value);
         tag.setIndex(1);
         data.add(obs);
         const double m = 0.5 * value;
         const double time = t.getVal();
         // Coefficients of exp(-t), exp(-t) * sin(t) and exp(-t) * cos(t) for tag = +1
         const double cExp = 1 - dw + m * (1 - 2 * w);
         const double cSin = ((1 - 2 * w) + m * (1 - dw)) * S;
         const double cCos = -((1 - 2 * w) + m * (1 - dw)) * C;
         // Summed over the tag they are 2, 2 * mu * S and -2 * mu * C, and the
         // integrals of the sin and cos terms are both (1 + exp(-pi)) / 2.
         const double norm = 2 * (1 - expPi) + m * (S - C) * (1 + expPi);
         expected += time + std::log(norm) - std::log(cExp + cSin * std::sin(time) + cCos * std::cos(time));
      }
      std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, ConditionalObservables(s), EvalBackend("cpu"))};
      EXPECT_NEAR(nll->getVal(), expected, 1.e-9) << "s of the first row: " << first;
   }
}

TEST(RooBDecay, DerivedConditionalCoefficient)
{
   using namespace RooFit;
   const double pi = std::acos(-1.);
   RooRealVar t{"t", "", 0.6, 0., pi};
   RooRealVar y{"y", "", 0., -1., 1.};
   RooRealVar s{"s", "", 0., 1.};
   RooFormulaVar dilution{"dilution", "0.5*@0", {s}};
   RooFormulaVar coeff{"coeff", "@0*(1+@1*@1)", {dilution, y}};
   RooTruthModel model{"model", "", t};
   RooRealVar tau{"tau", "", 1., 0.5, 2.};
   RooBDecay pdf{"pdf",       "",    t,           tau,         RooConst(0), RooConst(1),
                 RooConst(0), coeff, RooConst(0), RooConst(1), model,       RooBDecay::SingleSided};

   // Integral over y gives exp(-a*t) * (2 + 4/3*s*cos(t)), where a = 1/tau.
   for (double first : {0.1, 0.9}) {
      RooArgSet obs{t, y, s};
      RooDataSet data{"data", "", obs};
      for (double value : {first, 1. - first}) {
         s.setVal(value);
         data.add(obs);
      }
      std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, ConditionalObservables(s), EvalBackend("cpu"))};
      for (double lifetime : {1., 1.5, 1.}) {
         tau.setVal(lifetime);
         const double a = 1. / lifetime;
         const double end = std::exp(-a * pi);
         double expected = 0.;
         for (double value : {first, 1. - first}) {
            const double norm = 2 * (1 - end) / a + 4. / 3 * value * a * (1 + end) / (1 + a * a);
            expected += a * t.getVal() + std::log(norm) - std::log1p(0.5 * value * std::cos(t.getVal()));
         }
         EXPECT_NEAR(nll->getVal(), expected, 1.e-9);
      }
   }
}

/// The cached normalization must follow a plain coefficient when another term is integrated over y.
TEST(RooBDecay, PlainParameterCoefficient)
{
   using namespace RooFit;
   const double pi = std::acos(-1.);
   const double expPi = std::exp(-pi);
   RooRealVar t{"t", "", 0., pi};
   RooRealVar y{"y", "", -1., 1.};
   RooRealVar c{"c", "", 0.4, 0., 1.};
   RooFormulaVar f0{"f0", "1+0.5*@0*@0", {y}};
   RooTruthModel model{"model", "", t};
   // exp(-t) * (f0(y) + c * cos(t))
   RooBDecay pdf{"pdf",       "", t,           RooConst(1), RooConst(0), f0,
                 RooConst(0), c,  RooConst(0), RooConst(1), model,       RooBDecay::SingleSided};
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral({t, y})};
   for (double value : {0.4, 0.8, 0.1}) {
      c.setVal(value);
      // The integral of f0 over y is 7/3, the one of exp(-t) is 1 - exp(-pi),
      // and the one of exp(-t) * cos(t) is (1 + exp(-pi)) / 2.
      EXPECT_NEAR(integral->getVal(), 7. / 3 * (1 - expPi) + value * (1 + expPi), 1.e-9) << "c = " << value;
   }
}

/// Keep the analytical subrange integral even when the coefficient itself is the direct server.
TEST(RooBDecay, CompositeCoefficientSubrange)
{
   using namespace RooFit;
   RooRealVar t{"t", "", 0., 5.};
   RooRealVar y{"y", "", 0., 1.};
   y.setRange("half", 0., 0.5);
   RooRealVar scale{"scale", "", 2., 0., 5.};
   RooPolyVar coeff{"coeff", "", y, {scale}, 1};
   RooTruthModel model{"model", "", t};
   RooBDecay pdf{"pdf",       "",          t,           RooConst(1), RooConst(0), coeff,
                 RooConst(0), RooConst(0), RooConst(0), RooConst(1), model,       RooBDecay::SingleSided};
   std::unique_ptr<RooArgSet> vars{pdf.coefVars(0)};
   RooConvCoefVar proxy{"proxy", "", pdf, 0, vars.get()};
   std::unique_ptr<RooAbsReal> integral{proxy.createIntegral({y}, "half")};
   auto &realIntegral = dynamic_cast<RooRealIntegral &>(*integral);
   EXPECT_TRUE(realIntegral.numIntRealVars().empty());
   EXPECT_NEAR(integral->getVal(), 0.25, 1.e-12);
   scale.setVal(4.);
   EXPECT_NEAR(integral->getVal(), 0.5, 1.e-12);
}

/// A coefficient that is a polynomial in a linear transformation of an
/// integrated observable.
TEST(RooRealIntegral, LinearVarCoefficient)
{
   using namespace RooFit;
   const double pi = std::acos(-1.);
   const double expPi = std::exp(-pi);
   RooRealVar t{"t", "", 0.6, 0., pi};
   RooRealVar y{"y", "", 0.2, -0.5, 1.};
   RooLinearVar lin{"lin", "", y, RooConst(0.5), RooConst(0.1)};
   RooPolyVar coeff{"coeff", "", lin, {RooConst(0.2), RooConst(0.3), RooConst(0.4)}};
   RooTruthModel model{"model", "", t};
   // exp(-t) * (1 + coeff(y) * cos(t))
   RooBDecay pdf{"pdf",       "",    t,           RooConst(1), RooConst(0), RooConst(1),
                 RooConst(0), coeff, RooConst(0), RooConst(1), model,       RooBDecay::SingleSided};

   // The integral of coeff over y is 0.45975, and the range of y is 1.5 wide.
   const double norm = 1.5 * (1 - expPi) + 0.45975 * (1 + expPi) / 2;
   RooArgSet obs{t, y};
   RooDataSet data{"data", "", obs};
   double expected = 0.;
   for (double value : {-0.3, 0.2, 0.9}) {
      y.setVal(value);
      t.setVal(1. + value);
      data.add(obs);
      const double l = 0.5 * value + 0.1;
      expected += t.getVal() + std::log(norm) - std::log1p((0.2 + 0.3 * l + 0.4 * l * l) * std::cos(t.getVal()));
   }
   // If the PDF accepts t but not lin, we must still integrate over y.
   // The result cannot depend on the value left in the observable.
   for (double value : {-0.3, 0.2, 0.9}) {
      y.setVal(value);
      std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(obs)};
      EXPECT_NEAR(integral->getVal(), norm, 1.e-9);
   }

   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, EvalBackend("cpu"))};
   EXPECT_NEAR(nll->getVal(), expected, 1.e-9);
}

/// The batched evaluation of a basis-less RooTruthModel must match its scalar evaluation.
TEST(RooTruthModel, BatchedDeltaFunction)
{
   RooRealVar dt{"dt", "dt", 0., -1., 1.};
   RooTruthModel truth{"truth", "truth", dt};

   const std::vector<double> dtValues{-1., 0., 1.};
   std::vector<double> scalarValues;
   scalarValues.reserve(dtValues.size());

   for (double dtValue : dtValues) {
      dt.setVal(dtValue);
      scalarValues.push_back(truth.getVal());
   }

   RooFit::Evaluator evaluator{truth};
   evaluator.setInput("dt", dtValues, false);
   const auto batchValues = evaluator.run();

   ASSERT_EQ(batchValues.size(), scalarValues.size());

   for (std::size_t i = 0; i < dtValues.size(); ++i) {
      const double expected = dtValues[i] == 0. ? 1. : 0.;
      EXPECT_DOUBLE_EQ(scalarValues[i], expected) << "dt = " << dtValues[i];
      EXPECT_DOUBLE_EQ(batchValues[i], scalarValues[i]) << "dt = " << dtValues[i];
   }
}

TEST(RooPolyVar, DependentDecayCoefficient)
{
   // RooBDecay delegates coefficient integration to RooPolyVar. The integrand
   // is exp(-t) * (1 + 0.3*y^2*cos(t)), not a linear function of y.
   using namespace RooFit;
   const double pi = std::acos(-1.);
   RooRealVar t{"t", "", 0., pi};
   RooRealVar y{"y", "", 0.2, -1., 1.};
   RooFormulaVar slope{"slope", "0.3*@0", {y}};
   RooPolyVar coeff{"coeff", "", y, {slope}, 1};
   RooTruthModel model{"model", "", t};
   RooBDecay pdf{"pdf",       "",    t,           RooConst(1), RooConst(0), RooConst(1),
                 RooConst(0), coeff, RooConst(0), RooConst(1), model,       RooBDecay::SingleSided};
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral({t, y})};
   const double expected = 2 * (1 - std::exp(-pi)) + 0.1 * (1 + std::exp(-pi));
   EXPECT_NEAR(integral->getVal(), expected, 1.e-9);
}

/// A symmetric interval alone would hide errors in the odd sinh term.
TEST(RooTruthModel, HyperbolicDecayIntegral)
{
   using namespace RooFit;
   RooRealVar t{"t", "", -6., 6.};
   t.setRange("positive", 0.3, 6.);
   t.setRange("negative", -6., -0.3);
   t.setRange("asymmetric", -0.3, 6.);
   RooRealVar dg{"dg", "", 0.1, -1., 1.};
   RooTruthModel model{"model", "", t};

   for (auto type : {RooBDecay::SingleSided, RooBDecay::Flipped, RooBDecay::DoubleSided}) {
      RooBDecay pdf{"pdf",          "",          t,           RooConst(1.52), dg,    RooConst(1),
                    RooConst(0.17), RooConst(0), RooConst(0), RooConst(1),    model, type};
      const char *range = type == RooBDecay::SingleSided ? "positive"
                          : type == RooBDecay::Flipped   ? "negative"
                                                         : "asymmetric";
      std::unique_ptr<RooAbsReal> integral{pdf.createIntegral({t}, range)};
      for (double delta : {0.1, 0., -0.1}) {
         dg.setVal(delta);
         // Expand cosh + 0.17 sinh into two exponentials. Reflection exchanges their weights.
         auto area = [](double rate) { return (std::exp(-0.3 * rate) - std::exp(-6. * rate)) / rate; };
         const double slow = area(1. / 1.52 - delta / 2);
         const double fast = area(1. / 1.52 + delta / 2);
         double expected = type == RooBDecay::Flipped ? 0.415 * slow + 0.585 * fast : 0.585 * slow + 0.415 * fast;
         if (type == RooBDecay::DoubleSided) {
            // The central interval [-0.3, 0.3] contributes only the even part.
            for (double rate : {1. / 1.52 - delta / 2, 1. / 1.52 + delta / 2})
               expected += -std::expm1(-0.3 * rate) / rate;
         }
         EXPECT_NEAR(integral->getVal(), expected, 1.e-12) << range << ", dg = " << delta;
      }
   }
}

/// Check that the integration over a subrange works when using an analytical
/// convolution with the RooTruthModel.
TEST(RooTruthModel, IntegrateSubrange)
{
   using namespace RooFit;

   RooRealVar dt{"dt", "dt", 0, 10};

   RooTruthModel truthModel{"tm", "truth model", dt};

   RooBDecay bcpg{"bcpg0",
                  "bcpg0",
                  dt,
                  RooConst(1.547),
                  RooConst(0.323206),
                  RooConst(1),
                  RooConst(1),
                  RooConst(1.547),
                  RooConst(1.547),
                  RooConst(0.472),
                  truthModel,
                  RooBDecay::DecayType::SingleSided};
   dt.setRange("integral", 2, 2);

   std::unique_ptr<RooAbsReal> integ{bcpg.createIntegral({dt}, "integral")};
   EXPECT_NEAR(integ->getVal(), 0.0, 1e-16);
}

/// The original resolution model passed to a RooAbsAnaConvPdf is only used to
/// build the internal resModel-times-basis convolutions; it must not become a
/// (non-value, non-shape) server of the pdf itself. Otherwise it pollutes the
/// computation graph and gets dragged into RooWorkspace and JSON exports.
TEST(RooAbsAnaConvPdf, ResolutionModelIsNotASpuriousServer)
{
   RooRealVar dt{"dt", "dt", -10, 10};
   RooRealVar tau{"tau", "tau", 1.548};
   RooTruthModel tm{"tm", "truth model", dt};
   RooDecay decay{"decay_tm", "decay", dt, tau, tm, RooDecay::SingleSided};

   for (RooAbsArg *server : decay.servers()) {
      // The original resolution model should not appear in the graph at all.
      EXPECT_STRNE(server->GetName(), tm.GetName())
         << "The original resolution model should not be a server of the RooDecay!";
      // Every remaining server must be a genuine value or shape server.
      EXPECT_TRUE(server->isValueServer(decay) || server->isShapeServer(decay))
         << "Server '" << server->GetName() << "' is neither a value nor a shape server of the RooDecay!";
   }

   // The resolution model must still be reachable (e.g. for JSON serialization).
   EXPECT_STREQ(decay.getModel().GetName(), tm.GetName());
}

/// Schema evolution test for RooAbsAnaConvPdf from class version 3 to 4.
///
/// In version 3, the original resolution model was stored in a RooRealProxy and
/// was therefore a (non-value, non-shape) server of the pdf. In version 4 it is
/// an owned, non-server object. Reading back a RooDecay from a version-3
/// workspace must give the same clean server structure as a freshly constructed
/// one, while staying numerically identical.
///
/// The fixture file was created with ROOT 6.40 (RooAbsAnaConvPdf v3) via:
/// \code
///   RooRealVar dt{"dt", "dt", -10, 10};
///   RooRealVar tau{"tau", "tau", 1.548};
///   RooTruthModel tm{"tm", "truth model", dt};
///   RooDecay decay_tm{"decay_tm", "decay", dt, tau, tm, RooDecay::SingleSided};
///   RooRealVar bias{"bias", "bias", 0.2};
///   RooRealVar sigma{"sigma", "sigma", 0.9};
///   RooGaussModel gm{"gm", "gauss model", dt, bias, sigma};
///   RooDecay decay_gm{"decay_gm", "decay", dt, tau, gm, RooDecay::SingleSided};
///   RooWorkspace ws{"ws"};
///   ws.import(decay_tm);
///   ws.import(decay_gm);
///   ws.writeToFile("rooAbsAnaConvPdf_classV3.root");
/// \endcode
TEST(RooAbsAnaConvPdf, SchemaEvolutionV3)
{
   std::unique_ptr<TFile> file{TFile::Open("rooAbsAnaConvPdf_classV3.root", "READ")};
   ASSERT_TRUE(file && !file->IsZombie());

   auto *ws = file->Get<RooWorkspace>("ws");
   ASSERT_NE(ws, nullptr);

   RooRealVar &dt = *ws->var("dt");

   struct Reference {
      const char *pdfName;
      const char *modelName;
      double value; // unnormalized value at dt = 1.5
   };

   // Reference values were recorded with the version-3 code that wrote the file.
   for (auto const &ref :
        {Reference{"decay_tm", "tm", 0.37946525232591943}, Reference{"decay_gm", "gm", 0.824172112571901}}) {
      auto *decay = dynamic_cast<RooAbsAnaConvPdf *>(ws->pdf(ref.pdfName));
      ASSERT_NE(decay, nullptr) << ref.pdfName;

      // The original resolution model must not have survived as a spurious
      // (non-value, non-shape) server after the schema evolution.
      for (RooAbsArg *server : decay->servers()) {
         EXPECT_TRUE(server->isValueServer(*decay) || server->isShapeServer(*decay))
            << "Server '" << server->GetName() << "' of '" << ref.pdfName
            << "' is neither a value nor a shape server after schema evolution!";
         EXPECT_STRNE(server->GetName(), ref.modelName)
            << "The original resolution model must not be a server of '" << ref.pdfName << "'!";
      }

      // The model must still be reachable and identical to what was stored.
      EXPECT_STREQ(decay->getModel().GetName(), ref.modelName);

      // The pdf must evaluate to exactly the same value as before.
      dt.setVal(1.5);
      EXPECT_DOUBLE_EQ(decay->getVal(), ref.value) << ref.pdfName;
   }
}
