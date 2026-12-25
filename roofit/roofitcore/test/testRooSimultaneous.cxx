// Tests for the RooSimultaneous
// Authors: Jonas Rembser, CERN  06/2021

#include <Roo1DTable.h>
#include <RooAddPdf.h>
#include <RooAddition.h>
#include <RooCachedReal.h>
#include <RooCategory.h>
#include <RooChebychev.h>
#include <RooConstVar.h>
#include <RooCurve.h>
#include <RooDataSet.h>
#include <RooExponential.h>
#include <RooExtendPdf.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFitResult.h>
#include <RooFormulaVar.h>
#include <RooGaussian.h>
#include <RooGenericPdf.h>
#include <RooHelpers.h>
#include <RooMinimizer.h>
#include <RooPlot.h>
#include <RooProdPdf.h>
#include <RooRandom.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>
#include <RooSuperCategory.h>
#include <RooThresholdCategory.h>
#include <RooUniform.h>
#include <RooWorkspace.h>

#include "gtest_wrapper.h"

#include <cmath>
#include <memory>
#include <string>

TEST(RooSimultaneous, IntegralCacheCoordinates)
{
   RooRealVar x{"x", "", 0., 1.}, s{"s", "", 0., 1.}, scale{"scale", "", 0.75, 0., 1.};
   s.setBins(10, "cache");
   scale.setBins(10, "cache");
   RooFormulaVar f{"f", "@0*@1*@2", {x, s, scale}};
   f.setParameterizeIntegral({s, scale});
   RooGenericPdf pdf{"pdf", "1+@0", {f}};
   RooCategory cat{"cat", ""};
   cat.defineType("A");
   cat.defineType("B");
   RooSimultaneous sim{"sim", "", cat};
   sim.addPdf(pdf, "A");
   sim.addPdf(pdf, "B");

   auto compiled = RooFit::Detail::compileForNormSet(sim, {x, s, cat});
   std::unique_ptr<RooArgSet> nodes{compiled->getComponents()};
   std::unique_ptr<RooArgSet> vars{compiled->getVariables()};
   for (std::string prefix : {"_A_", "_B_"}) {
      auto &factor = static_cast<RooAbsReal &>((*nodes)[(prefix + "f").c_str()]);
      auto &axis = static_cast<RooRealVar &>((*vars)[(prefix + "s").c_str()]);
      auto &observable = (*vars)[(prefix + "x").c_str()];
      // Only channel observables are renamed. The scale is shared.
      EXPECT_EQ(prefix + "s:scale", factor.getStringAttribute("CACHEPARAMINT"));
      std::unique_ptr<RooAbsReal> integral{factor.createIntegral({observable})};
      EXPECT_TRUE(dynamic_cast<RooCachedReal *>(integral.get()));
      for (double value : {0.25, 0.75}) {
         axis.setVal(value);
         EXPECT_NEAR(integral->getVal(), 0.5 * value * scale.getVal(), 1.e-10);
      }
   }
   EXPECT_STREQ(f.getStringAttribute("CACHEPARAMINT"), "s:scale");
}

/// Forum issue
/// https://root-forum.cern.ch/t/roofit-failed-to-create-nll-for-simultaneous-pdfs-with-multiple-range-names/49363.
/// Multi-range likelihoods should also work with RooSimultaneous, where one
/// of the observables is a category.
TEST(RooSimultaneous, MultiRangeNLL)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   RooWorkspace ws{};
   ws.factory("Gaussian::pdfCat1(x[0,10],mu1[4,0,10],sigma[1.0,0.1,10.0])");
   ws.factory("Gaussian::pdfCat2(x,mu2[6,0,10],sigma)");

   auto &x = *ws.var("x");
   auto &pdfCat1 = *ws.pdf("pdfCat1");
   auto &pdfCat2 = *ws.pdf("pdfCat2");

   // set the ranges
   x.setRange("range1", 0.0, 4.0);
   x.setRange("range2", 6.0, 10.0);

   // Create combined pdf
   RooCategory indexCat("cat", "cat");
   indexCat.defineType("cat1");
   indexCat.defineType("cat2");
   RooSimultaneous simPdf("simPdf", "", indexCat);
   simPdf.addPdf(pdfCat1, "cat1");
   simPdf.addPdf(pdfCat2, "cat2");

   // Generate datasets
   std::map<std::string, std::unique_ptr<RooDataSet>> datasetMap{};
   datasetMap["cat1"] = std::unique_ptr<RooDataSet>{pdfCat1.generate(RooArgSet(x), 11000)};
   datasetMap["cat2"] = std::unique_ptr<RooDataSet>{pdfCat2.generate(RooArgSet(x), 11000)};
   RooDataSet combData("combData", "", RooArgSet(x), Index(indexCat), Import(datasetMap));

   std::unique_ptr<RooAbsReal> nll{simPdf.createNLL(combData, Range("range1,range2"))};
}

/// GitHub issue #10473.
/// Crash when RooSimultaneous does not contain a pdf for each value of the index category.
TEST(RooSimultaneous, CategoriesWithNoPdf)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "", 0, 1);
   RooRealVar rnd("rnd", "", 0, 1);
   RooThresholdCategory catThreshold("cat", "", rnd, "v2", 2);
   catThreshold.addThreshold(1. / 3, "v0", 0);
   catThreshold.addThreshold(2. / 3, "v1", 1);

   RooRealVar m0("m0", "", 0.5, 0, 1);
   RooRealVar m1("m1", "", 0.5, 0, 1);
   RooGenericPdf g0("g0", "", "std::exp(-0.5*(x - m0)^2/0.01)", {x, m0});
   RooGenericPdf g1("g1", "", "std::exp(-0.5*(x - m1)^2/0.01)", {x, m1});
   RooGenericPdf rndPdf("rndPdf", "", "1", {});
   RooProdPdf pdf("pdf", "", RooArgSet(g0, rndPdf));

   std::unique_ptr<RooDataSet> ds{pdf.generate(RooArgSet(x, rnd), RooFit::Name("ds"), RooFit::NumEvents(100))};
   auto cat = dynamic_cast<RooCategory *>(ds->addColumn(catThreshold));

   RooSimultaneous sim("sim", "", *cat);
   sim.addPdf(g0, "v0");
   sim.addPdf(g1, "v1");

   // We don't care about the fit result, just that it doesn't crash.
   using namespace RooFit;
   sim.fitTo(*ds, EvalBackend::Cpu(), PrintLevel(-1));
}

/// GitHub issue #11396.
/// Test whether the RooFit::SplitRange() command argument for simultaneous
/// fits is correctly considered in multi-range fits.
TEST(RooSimultaneous, MultiRangeFitWithSplitRange)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   int nEventsInCat = 11000;

   RooWorkspace wsCat1{"wsCat1"};
   wsCat1.factory("Gaussian::pdf_cat1(x_cat1[0,10],mu_cat1[4,0,10],sigma_cat1[1.0,0.1,10.0])");
   RooAbsPdf &pdfCat1 = *wsCat1.pdf("pdf_cat1");
   RooRealVar &xCat1 = *wsCat1.var("x_cat1");
   xCat1.setRange("SideBandLo_cat1", 0, 2);
   xCat1.setRange("SideBandHi_cat1", 6, 10);
   std::unique_ptr<RooDataSet> dsCat1{pdfCat1.generate(xCat1, nEventsInCat)};

   RooWorkspace wsCat2{"wsCat2"};
   wsCat2.factory("Gaussian::pdf_cat2(x_cat2[0,10],mu_cat2[6,0,10],sigma_cat2[1.0,0.1,10.0])");
   RooAbsPdf &pdfCat2 = *wsCat2.pdf("pdf_cat2");
   RooRealVar &xCat2 = *wsCat2.var("x_cat2");
   xCat2.setRange("SideBandLo_cat2", 0, 4);
   xCat2.setRange("SideBandHi_cat2", 8, 10);
   std::unique_ptr<RooDataSet> dsCat2{pdfCat2.generate(xCat2, nEventsInCat)};

   RooCategory indexCat{"cat", "cat"};
   indexCat.defineType("cat1");
   indexCat.defineType("cat2");

   RooSimultaneous simPdf{"simPdf", "", indexCat};
   simPdf.addPdf(pdfCat1, "cat1");
   simPdf.addPdf(pdfCat2, "cat2");

   std::map<std::string, RooDataSet *> dsmap{{"cat1", dsCat1.get()}, {"cat2", dsCat2.get()}};

   RooDataSet combData{"combData", "", {xCat1, xCat2}, Index(indexCat), Import(dsmap)};

   const char *cutRange1 = "SideBandLo_cat1,SideBandHi_cat1";
   const char *cutRange2 = "SideBandLo_cat2,SideBandHi_cat2";
   using RealPtr = std::unique_ptr<RooAbsReal>;
   RealPtr nllSimBatch{simPdf.createNLL(combData, Range("SideBandLo,SideBandHi"), SplitRange(), EvalBackend::Cpu())};

   // In simultaneous PDFs, the probability is normalized over the categories,
   // so we have to do that as well when computing the reference value. Since
   // we do a ranged fit, we have to consider the ranges when calculating the
   // number of events in data.
   double n1 = std::unique_ptr<RooAbsData>(dsCat1->reduce(CutRange(cutRange1)))->sumEntries();
   double n2 = std::unique_ptr<RooAbsData>(dsCat2->reduce(CutRange(cutRange2)))->sumEntries();
   const double normTerm = (n1 + n2) * std::log(2);

   std::unique_ptr<RooAbsReal> nll1{pdfCat1.createNLL(*dsCat1, Range(cutRange1))};
   std::unique_ptr<RooAbsReal> nll2{pdfCat2.createNLL(*dsCat2, Range(cutRange2))};
   RooAddition nllSimRef{"nllSimRef", "nllSimRef", {*nll1, *nll2, RooConst(normTerm)}};

   const double nllSimRefVal = nllSimRef.getVal();
   const double nllSimBatchVal = nllSimBatch->getVal();
   EXPECT_FLOAT_EQ(nllSimBatchVal, nllSimRefVal);
}

using TestStatisticTest = RooFitEvalBackendTest;

/// GitHub issue #8307.
/// A likelihood with a model wrapped in a RooSimultaneous in one category
/// should give the same results as the likelihood with the model directly. We
/// also test that things go well if you wrap the simultaneous NLL again in
/// another class, which can happen in user frameworks.
TEST_P(TestStatisticTest, RooSimultaneousSingleChannelCrossCheck)
{
   using namespace RooFit;

   // silence log output
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::gauss1(x[0, 10], mean[1., 0., 10.], width[1, 0.1, 10])");
   ws.factory("AddPdf::model({gauss1}, {nsig[500, 100, 1000]})");
   ws.factory("Gaussian::fconstraint(2.0, mean, 0.2)");
   ws.factory("ProdPdf::modelConstrained({model, fconstraint})");

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &model = *ws.pdf("model");
   RooAbsPdf &modelConstrained = *ws.pdf("modelConstrained");

   RooCategory cat("cat", "cat");
   cat.defineType("physics");

   RooSimultaneous modelSim("modelSim", "modelSim", RooArgList{modelConstrained}, cat);

   std::unique_ptr<RooDataSet> data{model.generate(x)};

   RooArgSet params;
   RooArgSet initialParams;
   modelConstrained.getParameters(data->get(), params);
   params.snapshot(initialParams);

   RooDataSet combData("combData", "combData", x, Index(cat), Import("physics", *data));

   using AbsRealPtr = std::unique_ptr<RooAbsReal>;

   AbsRealPtr nllDirect{modelConstrained.createNLL(combData, _evalBackend)};
   AbsRealPtr nllSimWrapped{modelSim.createNLL(combData, _evalBackend)};
   RooAddition nllAdditionWrapped{"nll_wrapped_cpu", "nll_wrapped_cpu", {*nllSimWrapped}};

   auto minimize = [&](RooAbsReal &nll) {
      params.assign(initialParams);
      RooMinimizer minim{nll};
      minim.setPrintLevel(-1);
      minim.minimize("", "");
      return std::unique_ptr<RooFitResult>{minim.save()};
   };

   std::unique_ptr<RooFitResult> resDirect{minimize(*nllDirect)};
   std::unique_ptr<RooFitResult> resSimWrapped{minimize(*nllSimWrapped)};
   std::unique_ptr<RooFitResult> resAdditionWrapped{minimize(nllAdditionWrapped)};

   EXPECT_TRUE(resSimWrapped->isIdentical(*resDirect)) << "Inconsistency in RooSimultaneous wrapping";
   EXPECT_TRUE(resAdditionWrapped->isIdentical(*resDirect))
      << "Inconsistency in RooSimultaneous + RooAddition wrapping";
}

/// Checks that the Range() command argument for fitTo can be used to select
/// specific components from a RooSimultaneous. Covers GitHub issue #8231.
TEST_P(TestStatisticTest, RangedCategory)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   using namespace RooFit;

   // Create the model with the RooWorkspace to not explicitly depend on
   // non-RooFitCore classes like RooGaussian
   RooWorkspace ws;
   ws.factory("Gaussian::pdfA(x[-10, 10], mu[0, -10, 10], sigma[2.0, 0.1, 10.0])");
   ws.factory("Gaussian::pdfB(x,          mu[0, -10, 10], sigma[2.0, 0.1, 10.0])");
   ws.factory("SIMUL::simPdf( cat[A=0,B=1], A=pdfA, B=pdfB)");

   // Get the objects from the workspace
   RooRealVar &x = *ws.var("x");
   RooRealVar &mu = *ws.var("mu");
   RooRealVar &sigma = *ws.var("sigma");
   RooAbsPdf &pdfA = *ws.pdf("pdfA");
   RooAbsPdf &pdfB = *ws.pdf("pdfB");
   RooAbsPdf &simPdf = *ws.pdf("simPdf");
   RooCategory &cat = *ws.cat("cat");

   // Generate combined toy dataset. The toy dataset is designed such that we
   // can easily check in the fit result which category states were used in
   // the fit:
   //   * Only state A: mu has to be compatible with -1.0
   //   * Only state B: mu has to be compatible with +1.0
   //   * Both states: mu has to be compatible with 0.0, as merging both
   //                  states results roughly in a Gaussian with mean 0.0.
   mu.setVal(-1.0);
   std::unique_ptr<RooDataSet> dataA{pdfA.generate(x, 5000)};
   mu.setVal(+1.0);
   std::unique_ptr<RooDataSet> dataB{pdfB.generate(x, 5000)};
   mu.setVal(0.0);
   RooDataSet data{"data", "data", x, Index(cat), Import({{"A", dataA.get()}, {"B", dataB.get()}})};

   // Define the category ranges
   cat.setRange("rA", "A");
   cat.setRange("rB", "B");
   cat.setRange("rAB", "A,B");

   // Function to reset parameters after fitting
   auto resetParameters = [&]() {
      mu.setVal(0.0);
      mu.setError(0.0);
      sigma.setVal(2.0);
      sigma.setError(0.0);
   };

   // Function to do the fit
   auto doFit = [&](RooAbsPdf &pdf, RooAbsData &dataset, const char *range = nullptr) {
      resetParameters();
      std::unique_ptr<RooFitResult> res{pdf.fitTo(dataset, Range(range), Save(), PrintLevel(-1), _evalBackend)};
      resetParameters();
      return res;
   };

   // Do fits in different configurations
   auto res = doFit(simPdf, data);
   auto resA = doFit(simPdf, data, "rA");
   auto resB = doFit(simPdf, data, "rB");
   auto resAB = doFit(simPdf, data, "rAB");
   auto resAref = doFit(pdfA, *dataA);
   auto resBref = doFit(pdfB, *dataB);

   // Validate the results
   EXPECT_TRUE(resA->isIdentical(*resAref)) << "Selecting only state A didn't work!";
   EXPECT_TRUE(resB->isIdentical(*resBref)) << "Selecting only state B didn't work!";
   EXPECT_TRUE(resAB->isIdentical(*res)) << "Result when selecting all states inconsistent with default fit!";
}

INSTANTIATE_TEST_SUITE_P(RooSimultaneous, TestStatisticTest, testing::Values(ROOFIT_EVAL_BACKENDS),
                         EvalBackendParamName{});

/// Check that the dataset generation from a nested RooSimultaneous with
/// protodata containing the category values works.
/// Covers GitHub issue #12020.
TEST(RooSimultaneous, NestedSimPdfGenContext)
{
   RooHelpers::LocalChangeMsgLevel locmsg(RooFit::WARNING, 0u, RooFit::InputArguments, false);

   RooRealVar x{"x", "", 0, 1};

   // It's important that there are different values for the first (inner)
   // category such that we can test that the different values are correctly
   // picked up from the proto dataset.
   RooCategory c1{"c1", ""};
   c1.defineType("c11", 1);
   c1.defineType("c12", 2);

   RooCategory c2{"c2", ""};
   c2.defineType("c21", 1);

   RooGenericPdf u11{"u11", "1.0", {}};
   RooGenericPdf u12{"u12", "1.0", {}};

   RooSimultaneous s1("s1", "", {{"c11", &u11}, {"c12", &u12}}, c1);
   RooSimultaneous s2("s2", "", {{"c21", &s1}}, c2);

   RooArgSet categories{c1, c2};
   RooDataSet proto{"proto", "", categories};

   c1.setIndex(1);
   proto.add(categories);

   c1.setIndex(2);
   proto.add(categories);

   std::unique_ptr<RooDataSet> data2{s2.generate(x, RooFit::ProtoData(proto))};

   auto catIndex = [](RooArgSet const *vars, const char *name) {
      return static_cast<RooAbsCategory *>(vars->find(name))->getCurrentIndex();
   };

   // If all went well, the category values are taken from the proto dataset
   EXPECT_EQ(catIndex(data2->get(0), "c1"), catIndex(proto.get(0), "c1"));
   EXPECT_EQ(catIndex(data2->get(0), "c2"), catIndex(proto.get(0), "c2"));
   EXPECT_EQ(catIndex(data2->get(1), "c1"), catIndex(proto.get(1), "c1"));
   EXPECT_EQ(catIndex(data2->get(1), "c2"), catIndex(proto.get(1), "c2"));
}

/// Make sure that putting a conditional RooProdPdf in a RooSimultaneous
/// doesn't result in a messed up computation graph with unnecessary integrals.
/// Covers GitHub issue #15751.
TEST(RooSimultaneous, ConditionalProdPdf)
{
   RooRealVar x{"x", "x", 0, 1};
   RooRealVar y{"y", "y", 0, 1};

   RooGenericPdf pdfx{"pdfx", "1.0 + x - x", {x}};
   RooGenericPdf pdfxy{"pdfxy", "1.0 + x - x + y - y", {x, y}};

   RooProdPdf pdf{"pdf", "pdf", pdfx, RooFit::Conditional(pdfxy, y)};

   RooArgSet normSet{x, y};

   RooCategory cat{"cat", "cat", {{"0", 0}}};
   RooSimultaneous simPdf{"simPdf", "simPdf", {{"0", &pdf}}, cat};

   auto countGraphNodes = [](RooAbsArg &arg) {
      RooArgList nodes;
      arg.treeNodeServerList(&nodes);
      return nodes.size();
   };

   RooFit::Detail::CompileContext ctx{normSet};
   RooFit::Detail::CompileContext ctxSim{normSet};

   std::unique_ptr<RooAbsPdf> compiled{static_cast<RooAbsPdf *>(pdf.compileForNormSet(normSet, ctx).release())};
   std::unique_ptr<RooAbsPdf> compiledSim{
      static_cast<RooAbsPdf *>(simPdf.compileForNormSet(normSet, ctxSim).release())};

   // We expect only two more nodes in the computation graph: one for the
   // RooSimultaneous, and one for the RooCategory.
   EXPECT_EQ(countGraphNodes(*compiledSim), countGraphNodes(*compiled) + 2);
}

// Test that we can evaluate a RooSimultaneous also if only a fraction of the
// channels can be extended. Also check if the likelihood can be created.
TEST(RooSimultaneous, PartiallyExtendedPdfs)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Gaussian::pdfA(x_a[-10, 10], mu_a[0, -10, 10], sigma_a[2.0, 0.1, 10.0])");
   ws.factory("Gaussian::pdfB(x_b[-10, 10], mu_b[0, -10, 10], sigma_b[2.0, 0.1, 10.0])");
   ws.factory("PROD::pdfAprod(pdfA)");
   ws.factory("ExtendPdf::pdfBext(pdfB, n_b[1000., 100., 10000.])");
   ws.factory("SIMUL::simPdf( cat[A=0,B=1], A=pdfAprod, B=pdfBext)");

   RooArgSet observables{*ws.var("x_a"), *ws.var("x_b"), *ws.cat("cat")};

   auto &simPdf = *ws.pdf("simPdf");

   // A completely extended pdf, just to easily create a toy dataset
   ws.factory("ExtendPdf::pdfAext(pdfA, n_b[1000., 100., 10000.])");
   ws.factory("SIMUL::simPdfExtBoth( cat[A=0,B=1], A=pdfAext, B=pdfBext)");
   std::unique_ptr<RooDataSet> data{ws.pdf("simPdfExtBoth")->generate(observables)};

   // Check if likelihood can be instantiated
   std::unique_ptr<RooAbsReal> nll{simPdf.createNLL(*data)};
}

// Make sure that one can use the same extended pdf instance for different
// channels, and the RooSimultaneous will still evaluate correctly.
TEST(RooSimultaneous, DuplicateExtendedPdfs)
{
   RooWorkspace ws;

   ws.factory("Uniform::u_a(x[0, 10])");
   ws.factory("Uniform::u_b(x)");
   ws.factory("ExtendPdf::pdf_a(u_a, n[1000, 100, 10000])");
   ws.factory("ExtendPdf::pdf_b(u_b, n)");

   ws.factory("SIMUL::simPdf( c[A=0,B=1], A=pdf_a, B=pdf_a)");
   ws.factory("SIMUL::simPdfRef( c, A=pdf_a, B=pdf_b)");

   // The relative yields of the channels only enter if the index category is
   // in the normalization set.
   RooArgSet normSet{*ws.var("x"), *ws.cat("c")};

   RooAbsPdf &simPdf = *ws.pdf("simPdf");
   RooAbsPdf &simPdfRef = *ws.pdf("simPdfRef");
   double simPdfVal = simPdf.getVal(normSet);

   EXPECT_FLOAT_EQ(simPdfVal, 0.05);
   EXPECT_DOUBLE_EQ(simPdfVal, simPdfRef.getVal(normSet));
}

/// GitHub issue #19166.
/// RooSimultaneous::fitTo() should work well with ConditionalOvservables.
/// We test this by performing the similar test to a test case in
/// RooSimultaneousSingleChannelCrossCheck.
TEST_P(TestStatisticTest, RooSimultaneousSingleChannelCrossCheckWithCondVar)
{
   using namespace RooFit;

   // silence log output
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws;
   ws.factory("Uniform::uniform(width[1, 3])");
   ws.factory("expr::sigma(\"@0*@1\", width, width_scale[0.8, 0.5, 1.5])");
   ws.factory("Gaussian::model(x[-20, 20], mean[3, -20., 20.], sigma)");

   RooRealVar &width = *ws.var("width");
   RooAbsPdf &widthModel = *ws.pdf("uniform");
   std::unique_ptr<RooDataSet> protoData{widthModel.generate(width, 100)};

   RooRealVar &x = *ws.var("x");
   RooAbsPdf &model = *ws.pdf("model");

   std::unique_ptr<RooDataSet> data{model.generate(x, *protoData)};

   RooCategory cat("cat", "cat");
   cat.defineType("physics");

   RooArgSet params;
   RooArgSet initialParams;
   model.getParameters(data->get(), params);
   params.snapshot(initialParams);

   RooSimultaneous modelSim("modelSim", "modelSim", {{"physics", &model}}, cat);

   RooDataSet combData("combData", "combData", {x, width}, Index(cat), Import({{"physics", data.get()}}));

   using namespace RooFit;

   params.assign(initialParams);
   std::unique_ptr<RooFitResult> resDirect{
      model.fitTo(*data, ConditionalObservables(width), Save(), PrintLevel(-1), _evalBackend)};

   params.assign(initialParams);
   std::unique_ptr<RooFitResult> resSimWrapped{
      modelSim.fitTo(combData, ConditionalObservables(width), Save(), PrintLevel(-1), _evalBackend)};

   EXPECT_TRUE(resSimWrapped->isIdentical(*resDirect))
      << "Inconsistency in RooSimultaneous wrapping with ConditionalObservables";
}

/// GitHub issue #18718.
/// Make sure that we can do a ranged fit on an extended RooAddPdf in a
/// RooSimultaneous with the new CPU backend.
///
/// The reference value is computed analytically: each channel has a single
/// fixed-shape exponential, so the extended-MLE for the yield reduces to
/// `N_obs_in_range * I_full / I_range`, where the integrals run over the full
/// observable range and the fit range respectively.
TEST(RooSimultaneous, RangedExtendedRooAddPdf)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLevel{RooFit::WARNING};

   const double nBkgA_nom = 9000;
   const double nBkgB_nom = 10000;

   const double cA = -0.06;
   const double cB = -0.09;

   const double xMin = 100;
   const double xMax = 150;
   const double xFitMax = 130;

   RooRealVar x("x", "Observable", xMin, xMax);
   x.setRange("fitRange", xMin, xFitMax);

   RooRealVar nBkgA("nBkgA", "", nBkgA_nom, 0.8 * nBkgA_nom, 1.2 * nBkgA_nom);
   RooRealVar nBkgB("nBkgB", "", nBkgB_nom, 0.8 * nBkgB_nom, 1.2 * nBkgB_nom);

   RooExponential expA("expA", "", x, RooFit::RooConst(cA));
   RooAddPdf modelA("modelA", "", {expA}, {nBkgA});

   RooExponential expB("expB", "", x, RooFit::RooConst(cB));
   RooAddPdf modelB("modelB", "", {expB}, {nBkgB});

   RooCategory runCat("runCat", "", {{"RunA", 0}, {"RunB", 1}});

   RooSimultaneous simPdf("simPdf", "", {{"RunA", &modelA}, {"RunB", &modelB}}, runCat);

   using namespace RooFit;

   std::unique_ptr<RooDataSet> combData{simPdf.generate(RooArgSet(x, runCat), Extended())};

   std::unique_ptr<RooFitResult> fitResult{
      simPdf.fitTo(*combData, Save(), Range("fitRange"), EvalBackend(EvalBackend::Cpu()), PrintLevel(-1))};

   ASSERT_NE(fitResult, nullptr);
   EXPECT_EQ(fitResult->status(), 0);

   auto integ = [](double c, double a, double b) { return (std::exp(c * b) - std::exp(c * a)) / c; };

   const double ratioA = integ(cA, xMin, xMax) / integ(cA, xMin, xFitMax);
   const double ratioB = integ(cB, xMin, xMax) / integ(cB, xMin, xFitMax);

   const double nBkgA_ref = combData->sumEntries("runCat==0", "fitRange") * ratioA;
   const double nBkgB_ref = combData->sumEntries("runCat==1", "fitRange") * ratioB;

   auto getFinal = [&](const char *name) { return static_cast<RooRealVar *>(fitResult->floatParsFinal().find(name)); };

   // Tolerance accounts for MINUIT's default convergence precision. The
   // fit-vs-analytical mismatch caused by the bug in #18718 was several percent.
   EXPECT_NEAR(getFinal("nBkgA")->getVal(), nBkgA_ref, 1e-3 * nBkgA_ref);
   EXPECT_NEAR(getFinal("nBkgB")->getVal(), nBkgB_ref, 1e-3 * nBkgB_ref);
}

/// In a ranged fit, an extended RooAddPdf reinterprets its yield with respect
/// to the full range. This must also happen if the RooAddPdf is a component of
/// a RooSimultaneous, both directly and wrapped in a RooProdPdf (the common
/// way to attach constraint terms). Regression test for GitHub issue #23444,
/// which is the RooSimultaneous analogon of issue #16673.
TEST(RooSimultaneous, MultiRangeExtendedRooAddPdf)
{
   using namespace RooFit;
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRandom::randomGenerator()->SetSeed(42);

   RooRealVar x("x", "x", 105, 160);
   x.setRange("LEFT", 105, 120);
   x.setRange("RIGHT", 130, 160);

   RooRealVar alpha("alpha", "alpha", -0.04, -0.1, -0.0);
   RooExponential model("model", "", x, alpha);
   RooRealVar nBkg("nBkg", "", 10000, 0, 200000);
   RooAddPdf add("add", "", {model}, {nBkg});
   RooProdPdf prod("prod", "", RooArgSet{add});

   std::unique_ptr<RooDataSet> data{add.generate(x, 10000)};

   RooCategory cat("cat", "", {{"A", 0}});
   RooDataSet combData("combData", "", {x, cat}, Index(cat), Import("A", *data));

   auto fitYield = [&](RooAbsPdf &pdf, RooAbsData &fitData) {
      alpha.setVal(-0.04);
      nBkg.setVal(10000.);
      std::unique_ptr<RooFitResult> res{pdf.fitTo(fitData, Range("LEFT,RIGHT"), Save(), PrintLevel(-1))};
      EXPECT_NE(res, nullptr) << pdf.GetName();
      return nBkg.getVal();
   };

   // Reference: the yield of the bare RooAddPdf, which is extrapolated to the
   // full range and therefore well above the number of in-range events.
   const double refYield = fitYield(add, *data);
   ASSERT_GT(refYield, 1.05 * data->sumEntries(nullptr, "LEFT,RIGHT"));

   RooSimultaneous simAdd("simAdd", "", {{"A", &add}}, cat);
   EXPECT_NEAR(fitYield(simAdd, combData), refYield, 1e-3 * refYield);

   RooSimultaneous simProd("simProd", "", {{"A", &prod}}, cat);
   EXPECT_NEAR(fitYield(simProd, combData), refYield, 1e-3 * refYield);
}

/// GitHub issue #20383.
/// Check that the the simultaneous pdf is normalized correctly when plotting
/// with a projection dataset.
TEST(RooSimultaneous, PlotProjWData)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", -8, 8);
   x.setBins(1);

   RooUniform model{"model", "", x};
   RooUniform model_ctl{"model_ctl", "", x};

   RooCategory sample("sample", "sample", {{"physics", 0}, {"control", 1}});

   RooArgSet vars{x, sample};
   RooDataHist combData{"combData", "", vars};
   sample.setLabel("physics");
   combData.add(vars, 1000);
   sample.setLabel("control");
   combData.add(vars, 2000);

   RooSimultaneous simPdf("simPdf", "simultaneous pdf", {{"physics", &model}, {"control", &model_ctl}}, sample);

   RooPlot *frame = x.frame();
   combData.plotOn(frame);
   simPdf.plotOn(frame, RooFit::ProjWData(sample, combData));

   // The pdf should be normalized to match the data. In this test, we plot a
   // single bin and the model is uniform, to the curve should be equal to the
   // sum of data entries in the center.
   EXPECT_DOUBLE_EQ(frame->getCurve()->interpolate(0.), combData.sumEntries());
}

/// Second part of GitHub issue #20383.
/// Check that the the simultaneous pdf is normalized correctly to the data
/// when plotting with a projection dataset, in the extended and non-extended
/// case, based on the reproducer provided by the user who opened the issue.
TEST(RooSimultaneous, PlotProjWDataExtended)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLevel{RooFit::WARNING};

   RooRealVar xvar1("x1", "", 0.0, 10.0);
   RooRealVar xvar2("x2", "", 0.0, 10.0);

   RooRealVar mean1("mean1", "", 3.0, 1.0, 4.0);
   RooRealVar mean2("mean2", "", 5.0, 4.0, 6.0);
   RooRealVar sigma("sigma", "", 1.0, 0.01, 2.0);

   RooGaussian gauss1("gauss1", "", xvar1, mean1, sigma);
   RooGaussian gauss2("gauss2", "", xvar2, mean2, sigma);

   RooRealVar a0("a0", "a0", -0.1, -1.0, 1.0);
   RooChebychev bkg1("bkg1", "b1", xvar1, {a0});

   RooRealVar c0("c0", "c0", -0.1, -1.0, 1.0);
   RooChebychev bkg2("bkg2", "b2", xvar2, {c0});

   RooRealVar s1("s1", "s1", 75.0, 0.0, 100000.0);
   RooRealVar b1("b1", "b1", 25.0, 0.0, 100000.0);

   // Extended models
   RooAddPdf model1e("model1e", "", {gauss1, bkg1}, {s1, b1});

   RooRealVar s2("s2", "s2", 50.0, 0.0, 100000.0);
   RooRealVar b2("b2", "b2", 50.0, 0.0, 100000.0);

   RooAddPdf model2e("model2e", "model2e", {gauss2, bkg2}, {s2, b2});

   // Non-extended models
   RooRealVar f1("f1", "f1", 0.75, 0.0, 1.0);
   RooAddPdf model1n("model1n", "model1n", {gauss1, bkg1}, {f1});

   RooRealVar f2("f2", "f2", 0.50, 0.0, 1.0);
   RooAddPdf model2n("model2n", "model2n", RooArgList(gauss2, bkg2), RooArgList(f2));

   // Case handling
   enum class Case {
      Gaussian,
      NonExtended,
      Extended
   };

   auto caseName = [](Case c) {
      switch (c) {
      case Case::Gaussian: return "Gaussian";
      case Case::NonExtended: return "NonExtended";
      case Case::Extended: return "Extended";
      }
      return "Unknown";
   };

   const std::vector<Case> cases = {Case::Gaussian, Case::NonExtended, Case::Extended};

   // Helpers
   auto integrateLastCurve = [](RooPlot *plot) {
      const double xmin = plot->getPlotVar()->getMin();
      const double xmax = plot->getPlotVar()->getMax();
      // Multiply by the number of bins of the plot frame (not the plot
      // variable, which no longer carries a default binning) to turn the
      // average events-per-bin of the curve back into a total event count.
      return plot->getCurve()->average(xmin, xmax) * plot->GetNbinsX();
   };

   constexpr double tol = 0.01; // tolerate 1 % sampling error

   // Test body
   auto runCase = [&](Case c) {
      SCOPED_TRACE(std::string("Case = ") + caseName(c));

      RooAbsPdf *model1 = nullptr;
      RooAbsPdf *model2 = nullptr;

      switch (c) {
      case Case::Gaussian:
         model1 = &gauss1;
         model2 = &gauss2;
         break;
      case Case::NonExtended:
         model1 = &model1n;
         model2 = &model2n;
         break;
      case Case::Extended:
         model1 = &model1e;
         model2 = &model2e;
         break;
      }

      ASSERT_NE(model1, nullptr);
      ASSERT_NE(model2, nullptr);

      // Generate data
      std::unique_ptr<RooDataSet> data1{model1->generate(xvar1, 10000)};
      std::unique_ptr<RooDataSet> data2{model2->generate(xvar2, 1000)};

      // Category
      RooCategory sample("sample", "");
      sample.defineType("Fit1");
      sample.defineType("Fit2");

      RooDataSet data("combinedData", "", {xvar1, xvar2}, Index(sample),
                      Import({{"Fit1", data1.get()}, {"Fit2", data2.get()}}));

      // Simultaneous PDF
      RooSimultaneous sim_pdf("sim_pdf", "", sample);
      sim_pdf.addPdf(*model1, "Fit1");
      sim_pdf.addPdf(*model2, "Fit2");

      std::unique_ptr<RooFitResult> result{sim_pdf.fitTo(data, Save(true), PrintLevel(-1))};

      // Plot + checks
      RooPlot *frame1 = xvar1.frame();
      data.plotOn(frame1, Cut("sample==sample::Fit1"));
      sim_pdf.plotOn(frame1, Slice(sample, "Fit1"), ProjWData(sample, data));

      EXPECT_THAT(integrateLastCurve(frame1), RelativeNear(data1->sumEntries(), tol));

      RooPlot *frame2 = xvar2.frame();
      data.plotOn(frame2, Cut("sample==sample::Fit2"));
      sim_pdf.plotOn(frame2, Slice(sample, "Fit2"), ProjWData(sample, data));

      EXPECT_THAT(integrateLastCurve(frame2), RelativeNear(data2->sumEntries(), tol));
   };

   // Execute
   for (Case c : cases) {
      runCase(c);
   }
}

/// JIRA ticket https://its.cern.ch/jira/browse/ROOT-7499
/// Check that we can also generate Asimov datasets with non-integer weights
/// via RooSimultaneous.
TEST(RooSimultaneous, ExpectedDataWithNonIntegerWeights)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLevel{RooFit::WARNING};

   RooWorkspace ws{"ws"};
   ws.factory("dummy_obs_a[0,1]");
   ws.factory("dummy_obs_b[0,1]");
   ws.factory("Uniform::uniform_a(dummy_obs_a)");
   ws.factory("Uniform::uniform_b(dummy_obs_b)");
   ws.factory("SUM::model_a(coeff_a[3.5]*uniform_a)");
   ws.factory("SUM::model_b(coeff_b[6.5]*uniform_b)");

   RooRealVar &dummy_obs_a = *ws.var("dummy_obs_a");
   RooRealVar &dummy_obs_b = *ws.var("dummy_obs_b");

   ws.factory("dummy_cat[a]");
   ws.factory("SIMUL::sim_model(dummy_cat, a = model_a, b = model_b)");
   RooAbsCategory &dummy_cat = *ws.cat("dummy_cat");

   // std::cout << "simultaneous expected = " << ws.pdf("sim_model")->expectedEvents(dummy_obs) << std::endl;
   RooDataSet *data = ws.pdf("sim_model")->generate({dummy_obs_a, dummy_obs_b, dummy_cat}, RooFit::ExpectedData());

   std::unique_ptr<Roo1DTable> tab{data->table(dummy_cat)};

   // Check that the sum of entries for each category is as expected, matching
   // the coefficients from the RooAddPdf.
   EXPECT_FLOAT_EQ(tab->get("a"), ws.var("coeff_a")->getVal());
   EXPECT_FLOAT_EQ(tab->get("b"), ws.var("coeff_b")->getVal());
}

/// GitHub issue #14255.
/// Asymmetry plots with respect to the index category of a RooSimultaneous
/// should work. The asymmetry of two Gaussians in a shared observable, sitting
/// in the +1 and -1 states of the index category, has the analytic form
/// (G+ - G-) / (G+ + G-), which we compare the plotted curve against.
TEST(RooSimultaneous, AsymmetryPlot)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLevel{RooFit::WARNING};

   RooWorkspace ws;
   ws.factory("Gaussian::gauss_A(x[-10, 10], -1.0, 1.0)");
   ws.factory("Gaussian::gauss_B(x, +1.0, 1.0)");
   ws.factory("ExtendPdf::pdf_A(gauss_A, n_A[10000.])");
   ws.factory("ExtendPdf::pdf_B(gauss_B, n_B[10000.])");
   ws.factory("SIMUL::simPdf(sample[A=-1, B=+1], A=pdf_A, B=pdf_B)");

   RooRealVar &x = *ws.var("x");
   RooCategory &sample = *ws.cat("sample");

   std::unique_ptr<RooDataSet> data{ws.pdf("simPdf")->generate({x, sample}, 10000)};

   std::unique_ptr<RooPlot> frame{x.frame()};
   // Note: the projection dataset uses a composite data store, which the plot
   // must handle transparently.
   ws.pdf("simPdf")->plotOn(frame.get(), Asymmetry(sample), ProjWData(sample, *data));

   RooCurve *curve = frame->getCurve();
   ASSERT_NE(curve, nullptr);

   auto analytic = [](double xv) {
      double gp = std::exp(-0.5 * (xv - 1.0) * (xv - 1.0));
      double gn = std::exp(-0.5 * (xv + 1.0) * (xv + 1.0));
      return (gp - gn) / (gp + gn);
   };

   for (double xv : {-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0}) {
      EXPECT_NEAR(curve->interpolate(xv), analytic(xv), 1e-6) << "at x = " << xv;
   }
}

/// A RooSimultaneous whose index category is not among the observables acts
/// as a "switch" that evaluates to the component selected by the current
/// index state, analogous to RooMultiPdf (see the discussion in GitHub issue
/// #22916). The batch backends used to silently compute wrong values for such
/// a pdf nested inside another model, because the compilation for the
/// likelihood assumed that the dataset can be split by the index category.
TEST(RooSimultaneous, ParameterIndexSwitchMode)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(1337ul);

   RooRealVar x("x", "x", 0, 50);
   RooRealVar lam("lam", "lam", -0.04, -0.1, -0.01);
   RooExponential expo("expo", "expo", x, lam);
   RooRealVar c0("c0", "c0", -0.5, -1.0, 1.0);
   RooRealVar c1("c1", "c1", 0.2, -1.0, 1.0);
   RooChebychev cheb("cheb", "cheb", x, {c0, c1});

   RooRealVar mean("mean", "mean", 25, 20, 30);
   RooRealVar sigma("sigma", "sigma", 2, 0.5, 5);
   RooGaussian gauss("gauss", "gauss", x, mean, sigma);
   RooRealVar frac("frac", "frac", 0.8, 0.0, 1.0);

   RooCategory cat("cat", "cat", {{"expo", 0}, {"cheb", 1}});
   RooSimultaneous sim("sim", "sim", cat);
   sim.addPdf(expo, "expo");
   sim.addPdf(cheb, "cheb");
   RooAddPdf model("model", "model", {sim, gauss}, frac);

   // Reference models with the switch resolved by hand.
   RooAddPdf refModel0("refModel0", "refModel0", {expo, gauss}, frac);
   RooAddPdf refModel1("refModel1", "refModel1", {cheb, gauss}, frac);

   std::unique_ptr<RooDataSet> data{refModel0.generate(x, 500)};

   std::vector<RooFit::EvalBackend> backends;
   backends.push_back(RooFit::EvalBackend::Cpu());
   backends.push_back(RooFit::EvalBackend::CodegenNoGrad());

   for (auto &backend : backends) {
      cat.setIndex(0);
      std::unique_ptr<RooAbsReal> nll{model.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll0{refModel0.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll1{refModel1.createNLL(*data, backend)};

      cat.setIndex(0);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", index 0";
      cat.setIndex(1);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll1->getVal(), 1e-10)) << backend.name() << ", index 1";
   }
}

/// Regression test for a value-server link corruption: the index category is
/// a value server of the RooSimultaneous via the index category proxy, and
/// fixAddCoefNormalization() additionally stores it in the non-propagating
/// "!plotCoefNormSet" set proxy. Clearing that set on the second call used to
/// also remove the value-client entry owned by the index category proxy, so
/// the index category silently disappeared from getObservables(). This
/// happened in practice after two createChi2() calls with a non-legacy
/// backend, which call fixAddCoefNormalization() on the original pdf.
TEST(RooSimultaneous, RepeatedFixAddCoefNormalization)
{
   RooRealVar x("x", "x", 0, 1);
   RooGenericPdf gaussA("gaussA", "1 + x", x);
   RooGenericPdf gaussB("gaussB", "1 - x", x);

   RooCategory sample("sample", "sample", {{"A", 0}, {"B", 1}});
   RooSimultaneous simPdf("simPdf", "simPdf", {{"A", &gaussA}, {"B", &gaussB}}, sample);

   RooArgSet normSet{x, sample};

   for (int i = 0; i < 2; ++i) {
      simPdf.fixAddCoefNormalization(normSet, false);

      EXPECT_TRUE(sample.isValueServer(simPdf)) << "after fixAddCoefNormalization() call " << i + 1;

      RooArgSet observables;
      simPdf.getObservables(&normSet, observables);
      EXPECT_TRUE(observables.find(sample)) << "after fixAddCoefNormalization() call " << i + 1;
   }
}

/// A "switch"-mode RooSimultaneous (see the ParameterIndexSwitchMode test
/// above) must also work as the top-level pdf of a fit: creating the NLL used
/// to fail on all backends, because the fitting infrastructure unconditionally
/// tried to split the dataset by the index category. Now the index category is
/// treated as a parameter of the fit if it is not among the data columns,
/// making the RooSimultaneous usable in place of RooMultiPdf for the discrete
/// profiling method.
TEST(RooSimultaneous, ParameterIndexTopLevelNLL)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(1337ul);

   RooRealVar x("x", "x", 0, 50);
   RooRealVar lam("lam", "lam", -0.04, -0.1, -0.01);
   RooExponential expo("expo", "expo", x, lam);
   RooRealVar c0("c0", "c0", -0.5, -1.0, 1.0);
   RooRealVar c1("c1", "c1", 0.2, -1.0, 1.0);
   RooChebychev cheb("cheb", "cheb", x, {c0, c1});

   RooCategory cat("cat", "cat", {{"expo", 0}, {"cheb", 1}});
   RooSimultaneous sim("sim", "sim", cat);
   sim.addPdf(expo, "expo");
   sim.addPdf(cheb, "cheb");

   std::unique_ptr<RooDataSet> data{expo.generate(x, 500)};

   std::vector<RooFit::EvalBackend> backends;
   backends.push_back(RooFit::EvalBackend::Cpu());
   backends.push_back(RooFit::EvalBackend::CodegenNoGrad());

   for (auto &backend : backends) {
      cat.setIndex(0);
      std::unique_ptr<RooAbsReal> nll{sim.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll0{expo.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll1{cheb.createNLL(*data, backend)};

      cat.setIndex(0);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", index 0";
      cat.setIndex(1);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll1->getVal(), 1e-10)) << backend.name() << ", index 1";
   }
}

/// Like ParameterIndexSwitchMode, but with extended components. The value of
/// the RooSimultaneous in "switch mode" must not be weighted by the relative
/// yield of the selected component, and the extended term must use the
/// expected events of the selected component.
TEST(RooSimultaneous, ParameterIndexSwitchModeExtended)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, 10);
   RooRealVar mean("mean", "mean", 5, 0, 10);
   RooRealVar sigma("sigma", "sigma", 1, 0.1, 5);
   RooGaussian gauss("gauss", "gauss", x, mean, sigma);
   RooRealVar c0("c0", "c0", 0.3, -1.0, 1.0);
   RooChebychev cheb("cheb", "cheb", x, {c0});

   // Different yields, such that a relative yield weight would be noticed
   RooRealVar nGauss("nGauss", "nGauss", 500, 0, 1e5);
   RooRealVar nCheb("nCheb", "nCheb", 300, 0, 1e5);
   RooExtendPdf gaussExt("gaussExt", "gaussExt", gauss, nGauss);
   RooExtendPdf chebExt("chebExt", "chebExt", cheb, nCheb);

   RooCategory cat("cat", "cat", {{"gauss", 0}, {"cheb", 1}});
   RooSimultaneous sim("sim", "sim", {{"gauss", &gaussExt}, {"cheb", &chebExt}}, cat);
   // The same pdf in several states, and a component that can't be extended
   RooSimultaneous simDup("simDup", "simDup", {{"gauss", &gaussExt}, {"cheb", &gaussExt}}, cat);
   RooSimultaneous simMixed("simMixed", "simMixed", {{"gauss", &gaussExt}, {"cheb", &cheb}}, cat);

   std::unique_ptr<RooDataSet> data{gauss.generate(x, 500)};

   std::vector<RooFit::EvalBackend> backends;
   backends.push_back(RooFit::EvalBackend::Cpu());
   backends.push_back(RooFit::EvalBackend::CodegenNoGrad());

   for (auto &backend : backends) {
      std::unique_ptr<RooAbsReal> refNll0{gaussExt.createNLL(*data, backend, Extended(true))};
      std::unique_ptr<RooAbsReal> refNll1{chebExt.createNLL(*data, backend, Extended(true))};

      // The likelihoods are created one after the other, because the index
      // category can't be shared by several RooFit::Evaluator instances.
      {
         cat.setIndex(0);
         std::unique_ptr<RooAbsReal> nll{sim.createNLL(*data, backend, Extended(true))};
         EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", index 0";
         cat.setIndex(1);
         EXPECT_THAT(nll->getVal(), RelativeNear(refNll1->getVal(), 1e-10)) << backend.name() << ", index 1";
      }
      {
         std::unique_ptr<RooAbsReal> nll{simDup.createNLL(*data, backend, Extended(true))};
         EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", duplicate";
      }
      {
         cat.setIndex(0);
         std::unique_ptr<RooAbsReal> nll{simMixed.createNLL(*data, backend, Extended(true))};
         EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", mixed";
      }
   }
}

namespace {

/// Extended pdfs and categories for a combination where analysis A has a
/// signal and a control region, and analysis B has only one region. Taken from
/// GitHub issue #23342.
struct AnalysisCombination {
   RooRealVar x{"x", "x", -8, 8};
   RooGaussian shape{"shape", "shape", x, RooFit::RooConst(0.), RooFit::RooConst(2.)};
   RooRealVar nA_SR{"nA_SR", "nA_SR", 10, 0, 1e6};
   RooRealVar nA_CR{"nA_CR", "nA_CR", 50, 0, 1e6};
   RooRealVar nB{"nB", "nB", 40, 0, 1e6};
   RooExtendPdf pdf_A_SR{"pdf_A_SR", "pdf_A_SR", shape, nA_SR};
   RooExtendPdf pdf_A_CR{"pdf_A_CR", "pdf_A_CR", shape, nA_CR};
   RooExtendPdf pdf_B{"pdf_B", "pdf_B", shape, nB};
   RooCategory region{"region", "region", {{"SR", 0}, {"CR", 1}}};
   RooCategory analysis{"analysis", "analysis", {{"A", 0}, {"B", 1}}};
};

} // namespace

/// The expected events of a RooSimultaneous with a RooSuperCategory index are
/// the sum over all components if the input categories are in the
/// normalization set, like for the variables of a dataset.
TEST(RooSimultaneous, ExpectedEventsSuperCategory)
{
   AnalysisCombination m;

   RooSuperCategory sc{"sc", "sc", {m.analysis, m.region}};
   RooSimultaneous simPdf{
      "simPdf", "simPdf", {{"{A;SR}", &m.pdf_A_SR}, {"{A;CR}", &m.pdf_A_CR}, {"{B;SR}", &m.pdf_B}}, sc};

   RooArgSet nsetInputCats{m.x, m.analysis, m.region};
   EXPECT_DOUBLE_EQ(simPdf.expectedEvents(&nsetInputCats), 100.);

   // Without all input categories, only the selected component counts
   m.analysis.setLabel("A");
   m.region.setLabel("CR");
   RooArgSet nsetPartial{m.x, m.analysis};
   EXPECT_DOUBLE_EQ(simPdf.expectedEvents(&nsetPartial), 50.);
}

/// A RooSimultaneous whose index category is a parameter ("switch mode") can
/// be nested in another RooSimultaneous over the channels, for example to
/// select the shape in one channel.
TEST(RooSimultaneous, NestedSwitchMode)
{
   using namespace RooFit;

   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooRealVar x("x", "x", 0, 10);
   RooRealVar mean("mean", "mean", 5, 0, 10);
   RooRealVar sigma("sigma", "sigma", 1, 0.1, 5);
   RooGaussian gauss("gauss", "gauss", x, mean, sigma);
   RooRealVar c0("c0", "c0", 0.3, -1.0, 1.0);
   RooChebychev cheb("cheb", "cheb", x, {c0});

   RooRealVar nA("nA", "nA", 300, 0, 1e5);
   RooRealVar nB("nB", "nB", 700, 0, 1e5);
   RooExtendPdf gaussA("gaussA", "gaussA", gauss, nA);
   RooExtendPdf chebA("chebA", "chebA", cheb, nA);
   RooExtendPdf gaussB("gaussB", "gaussB", gauss, nB);

   RooCategory channel("channel", "channel", {{"A", 0}, {"B", 1}});
   RooCategory shape("shape", "shape", {{"gauss", 0}, {"cheb", 1}});

   RooSimultaneous shapeSwitch("shapeSwitch", "shapeSwitch", {{"gauss", &gaussA}, {"cheb", &chebA}}, shape);
   RooSimultaneous simPdf("simPdf", "simPdf", {{"A", &shapeSwitch}, {"B", &gaussB}}, channel);

   // Reference models with the switch resolved by hand
   RooSimultaneous refPdf0("refPdf0", "refPdf0", {{"A", &gaussA}, {"B", &gaussB}}, channel);
   RooSimultaneous refPdf1("refPdf1", "refPdf1", {{"A", &chebA}, {"B", &gaussB}}, channel);

   shape.setIndex(0);
   std::unique_ptr<RooDataSet> data{simPdf.generate({x, channel}, Extended())};
   ASSERT_NE(data, nullptr);

   std::vector<RooFit::EvalBackend> backends;
   backends.push_back(RooFit::EvalBackend::Cpu());
   backends.push_back(RooFit::EvalBackend::CodegenNoGrad());

   for (auto &backend : backends) {
      shape.setIndex(0);
      std::unique_ptr<RooAbsReal> nll{simPdf.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll0{refPdf0.createNLL(*data, backend)};
      std::unique_ptr<RooAbsReal> refNll1{refPdf1.createNLL(*data, backend)};

      shape.setIndex(0);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll0->getVal(), 1e-10)) << backend.name() << ", index 0";
      shape.setIndex(1);
      EXPECT_THAT(nll->getVal(), RelativeNear(refNll1->getVal(), 1e-10)) << backend.name() << ", index 1";
   }

   // Plotting a slice of the outer RooSimultaneous plots the selected component
   std::unique_ptr<RooPlot> frame{x.frame()};
   std::unique_ptr<RooPlot> refFrame{x.frame()};
   simPdf.plotOn(frame.get(), Slice(channel, "A"), ProjWData(channel, *data));
   refPdf1.plotOn(refFrame.get(), Slice(channel, "A"), ProjWData(channel, *data));
   ASSERT_EQ(frame->numItems(), 1);
   EXPECT_TRUE(frame->getCurve()->isIdentical(*refFrame->getCurve()));
}

/// Nested RooSimultaneous whose index category is an observable are not
/// supported, also below a RooSimultaneous in switch mode. Creating the
/// likelihood should fail with a clear error instead of silently giving wrong
/// results. Covers GitHub issue #23342.
TEST(RooSimultaneous, NestedObservableIndexThrows)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::FATAL);

   AnalysisCombination m;

   RooSimultaneous anaA{"anaA", "anaA", {{"SR", &m.pdf_A_SR}, {"CR", &m.pdf_A_CR}}, m.region};
   RooSimultaneous comb{"comb", "comb", {{"A", &anaA}, {"B", &m.pdf_B}}, m.analysis};

   RooCategory model{"model", "model", {{"nominal", 0}, {"alternative", 1}}};
   RooSimultaneous anaAlt{"anaAlt", "anaAlt", {{"SR", &m.pdf_A_CR}, {"CR", &m.pdf_A_SR}}, m.region};
   RooSimultaneous modelSwitch{"modelSwitch", "modelSwitch", {{"nominal", &anaA}, {"alternative", &anaAlt}}, model};

   RooDataSet data{"data", "data", {m.x, m.analysis, m.region}};
   data.add({m.x, m.analysis, m.region});

   for (RooAbsPdf *pdf : std::initializer_list<RooAbsPdf *>{&comb, &modelSwitch}) {
      EXPECT_THROW(std::unique_ptr<RooAbsReal>{pdf->createNLL(data)}, std::runtime_error) << pdf->GetName();
   }
}

namespace {

/// Workspace with one non-extended channel (A) and one extended channel (B),
/// combined once partially extended (simMixed) and once fully extended (simExt).
std::unique_ptr<RooWorkspace> makePartiallyExtendedWorkspace()
{
   auto ws = std::make_unique<RooWorkspace>("ws");
   ws->factory("Gaussian::pdfA(x_a[-10, 10], mu_a[0, -10, 10], sigma_a[2.0, 0.1, 10.0])");
   ws->factory("Gaussian::pdfB(x_b[-10, 10], mu_b[0, -10, 10], sigma_b[2.0, 0.1, 10.0])");
   ws->factory("ExtendPdf::pdfAext(pdfA, n_a[500., 100., 10000.])");
   ws->factory("ExtendPdf::pdfBext(pdfB, n_b[1000., 100., 10000.])");
   ws->factory("SIMUL::simMixed(cat[A=0,B=1], A=pdfA, B=pdfBext)");
   ws->factory("SIMUL::simExt(cat, A=pdfAext, B=pdfBext)");
   return ws;
}

/// Prototype dataset that only carries the index category: nA entries of
/// state "A" followed by nB entries of state "B".
std::unique_ptr<RooDataSet> makeIndexPrototype(RooCategory &cat, int nA, int nB)
{
   auto proto = std::make_unique<RooDataSet>("proto", "proto", RooArgSet{cat});
   for (int i = 0; i < nA + nB; ++i) {
      cat.setLabel(i < nA ? "A" : "B");
      proto->add(RooArgSet{cat});
   }
   return proto;
}

} // namespace

/// Generating from a partially extended RooSimultaneous without prototype
/// data cannot work, because the non-extended channel has no expected number
/// of events. This must be reported as an error and generate() must return
/// a nullptr instead of crashing. Covers GitHub issue #24114.
TEST(RooSimultaneous, PartiallyExtendedGenerateWithoutPrototype)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   auto ws = makePartiallyExtendedWorkspace();
   RooArgSet observables{*ws->var("x_a"), *ws->var("x_b"), *ws->cat("cat")};
   RooAbsPdf &simPdf = *ws->pdf("simMixed");

   ASSERT_TRUE(simPdf.canBeExtended()); // documented: true if any channel can be extended

   {
      RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::Generation);
      std::unique_ptr<RooDataSet> data{simPdf.generate(observables)};
      EXPECT_EQ(data, nullptr);
      EXPECT_NE(hijack.str().find("extend"), std::string::npos)
         << "error message should name the missing extension as the cause, got: " << hijack.str();
   }

   // Giving an explicit number of events does not help: the split of the
   // events among the channels is still undefined.
   {
      RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::Generation);
      std::unique_ptr<RooDataSet> data{simPdf.generate(observables, RooFit::NumEvents(300))};
      EXPECT_EQ(data, nullptr);
      EXPECT_NE(hijack.str().find("extend"), std::string::npos)
         << "error message should name the missing extension as the cause, got: " << hijack.str();
   }
}

/// With prototype data that carries the index category, the channel of each
/// event is taken from the prototype and the partially extended pdf can be
/// generated like any other RooSimultaneous. Covers GitHub issue #24114.
TEST(RooSimultaneous, PartiallyExtendedGenerateWithPrototype)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(10);

   auto ws = makePartiallyExtendedWorkspace();
   RooRealVar &xA = *ws->var("x_a");
   RooRealVar &xB = *ws->var("x_b");
   RooCategory &cat = *ws->cat("cat");
   RooAbsPdf &simPdf = *ws->pdf("simMixed");

   const int nA = 300;
   const int nB = 200;
   std::unique_ptr<RooDataSet> proto = makeIndexPrototype(cat, nA, nB);

   // The index category is supplied by the prototype, so only the
   // observables of the channels are requested from the generator.
   std::unique_ptr<RooDataSet> data{simPdf.generate({xA, xB}, RooFit::ProtoData(*proto))};
   ASSERT_NE(data, nullptr);
   EXPECT_EQ(data->numEntries(), nA + nB);

   std::unique_ptr<Roo1DTable> table{data->table(cat)};
   EXPECT_EQ(table->get("A"), nA);
   EXPECT_EQ(table->get("B"), nB);

   // Each channel observable must follow its channel pdf (a Gaussian with
   // sigma = 2), not the flat distribution used for non-dependents.
   EXPECT_NEAR(data->mean(xA, "cat==cat::A"), 0.0, 0.5);
   EXPECT_NEAR(data->sigma(xA, "cat==cat::A"), 2.0, 0.4);
   EXPECT_NEAR(data->mean(xB, "cat==cat::B"), 0.0, 0.5);
   EXPECT_NEAR(data->sigma(xB, "cat==cat::B"), 2.0, 0.4);
}

/// Reference: when all channels are extended, the expected number of events
/// per channel is known and no prototype is needed. Covers GitHub issue #24114.
TEST(RooSimultaneous, FullyExtendedGenerateWithoutPrototype)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(10);

   auto ws = makePartiallyExtendedWorkspace();
   RooArgSet observables{*ws->var("x_a"), *ws->var("x_b"), *ws->cat("cat")};
   RooAbsPdf &simPdf = *ws->pdf("simExt");

   std::unique_ptr<RooDataSet> data{simPdf.generate(observables)};
   ASSERT_NE(data, nullptr);

   // Non-extended generation: exactly expectedEvents() = n_a + n_b events,
   // split among the channels according to the expected yields.
   EXPECT_EQ(data->numEntries(), 1500);
   std::unique_ptr<Roo1DTable> table{data->table(*ws->cat("cat"))};
   EXPECT_NEAR(table->get("A"), 500., 100.);
   EXPECT_NEAR(table->get("B"), 1000., 100.);
}

/// The likelihood of a partially extended RooSimultaneous is the sum of the
/// per-channel likelihoods, non-extended for the non-extended channel and
/// extended for the extended one, up to the constant N * log(nChannels)
/// from the normalization of the index category. Covers GitHub issue #24114.
TEST(RooSimultaneous, PartiallyExtendedNLLValue)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);
   RooRandom::randomGenerator()->SetSeed(10);

   auto ws = makePartiallyExtendedWorkspace();
   RooArgSet observables{*ws->var("x_a"), *ws->var("x_b"), *ws->cat("cat")};

   // Toy data from the fully extended pdf, evaluated with the partially
   // extended one.
   std::unique_ptr<RooDataSet> data{ws->pdf("simExt")->generate(observables)};
   ASSERT_NE(data, nullptr);

   std::unique_ptr<RooAbsData> dataA{data->reduce("cat==cat::A")};
   std::unique_ptr<RooAbsData> dataB{data->reduce("cat==cat::B")};
   ASSERT_EQ(dataA->numEntries() + dataB->numEntries(), data->numEntries());

   std::unique_ptr<RooAbsReal> nllSim{ws->pdf("simMixed")->createNLL(*data)};
   std::unique_ptr<RooAbsReal> nllA{ws->pdf("pdfA")->createNLL(*dataA, RooFit::Extended(false))};
   std::unique_ptr<RooAbsReal> nllB{ws->pdf("pdfBext")->createNLL(*dataB, RooFit::Extended(true))};

   const double nChannels = 2.0;
   const double expected = nllA->getVal() + nllB->getVal() + data->numEntries() * std::log(nChannels);
   EXPECT_NEAR(nllSim->getVal(), expected, 1e-6 * std::abs(expected));
}
