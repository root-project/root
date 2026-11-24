// Tests for RooJeffreysPrior.
// Authors: Jonas Rembser, CERN 11/2026

#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFit/Detail/RooNormalizedPdf.h>
#include <RooHelpers.h>
#include <RooJeffreysPrior.h>
#include <RooRealVar.h>
#include <RooWorkspace.h>

#include <gtest/gtest.h>

#include <memory>

// The nominal pdf of the prior is the model of which the Fisher information is
// computed. When the prior is compiled for a normalization set, e.g. for
// plotting or for using it in a likelihood, its model must not be normalized
// over the parameters.
TEST(RooJeffreysPrior, CompileForNormSet)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss(x[0, -5, 5], mu[0, -3, 3], sigma[1, 0.5, 2])");
   ws.factory("ExtendPdf::model(gauss, n[100])");
   RooRealVar &mu = *ws.var("mu");

   RooJeffreysPrior prior("prior", "prior", *ws.pdf("model"), {mu}, {*ws.var("x")});

   RooArgSet normSet{mu};
   std::unique_ptr<RooAbsReal> compiled{RooFit::Detail::compileForNormSet(prior, normSet)};
   auto &compiledPrior = static_cast<RooFit::Detail::RooNormalizedPdf &>(*compiled).pdf();
   // The compiled prior has its own copy of the parameter in the normalization set
   auto *compiledMu = dynamic_cast<RooRealVar *>(compiledPrior.findServer("mu"));
   ASSERT_NE(compiledMu, nullptr);

   for (double muVal : {0.0, 2.5}) {
      mu.setVal(muVal);
      compiledMu->setVal(muVal);
      EXPECT_NEAR(compiledPrior.getVal(), prior.getVal(), 1e-6 * prior.getVal()) << "mu = " << muVal;
   }
}
