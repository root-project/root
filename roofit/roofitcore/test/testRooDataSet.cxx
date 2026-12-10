// Tests for the RooDataSet
// Authors: Stephan Hageboeck, CERN  04/2020
//          Jonas Rembser, CERN  04/2022

#include <RooAbsPdf.h>
#include <RooCategory.h>
#include <RooCompositeDataStore.h>
#include <RooDataHist.h>
#include <RooDataSet.h>
#include <RooFormulaVar.h>
#include <RooHelpers.h>
#include <RooRealVar.h>
#include <RooStringVar.h>
#include <RooVectorDataStore.h>
#include <RooWorkspace.h>

#include <ROOT/TestSupport.hxx>

#include <TBufferFile.h>
#include <TChain.h>
#include <TCut.h>
#include <TFile.h>
#include <TH1F.h>
#include <TRandom3.h>
#include <TSystem.h>
#include <TTree.h>

#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#if !defined(_MSC_VER) || defined(R__ENABLE_BROKEN_WIN_TESTS)
/// ROOT-10676
/// The RooDataSet warns that it's not using all variables if the selection string doesn't
/// make use of all variables. Although true, the user has no way to suppress this.
TEST(RooDataSet, ImportFromTreeWithCut)
{
   RooHelpers::HijackMessageStream hijack(RooFit::INFO, RooFit::InputArguments);

   TTree tree("tree", "tree");
   double theXVal;
   double theYVal;
   tree.Branch("x", &theXVal);
   tree.Branch("y", &theYVal);
   tree.Branch("z", &theYVal);
   theXVal = -0.337;
   theYVal = 1.;
   tree.Fill();

   theXVal = 0.337;
   theYVal = 1.;
   tree.Fill();

   theXVal = 1.337;
   theYVal = 1.;
   tree.Fill();

   RooRealVar x("x", "x", 0);
   RooRealVar y("y", "y", 0);
   RooRealVar z("z", "z", 0);
   RooDataSet data("data", "data", {x, y, z}, RooFit::Import(tree), RooFit::Cut("x>y"));

   EXPECT_TRUE(hijack.str().empty()) << "Messages issued were: " << hijack.str();
   EXPECT_EQ(data.numEntries(), 1);

   RooRealVar *theX = dynamic_cast<RooRealVar *>(data.get(0)->find("x"));
   ASSERT_NE(theX, nullptr);
   EXPECT_FLOAT_EQ(theX->getVal(), 1.337);
}
#endif

/// ROOT-9528 Branch names are capped after a certain number of characters
TEST(RooDataSet, ImportLongBranchNames)
{

   TTree tree("theTree", "theTree");
   double myDouble = 0.;
   tree.Branch("HLT_mu6_mu4_bBmumux_BsmumuPhi_delayed_L1BPH_2M8_MU6MU4_BPH_0DR15_MU6MU4", &myDouble);
   myDouble = 2.;
   tree.Fill();
   myDouble = 4.;
   tree.Fill();

   RooRealVar *v =
      new RooRealVar("HLT_mu6_mu4_bBmumux_BsmumuPhi_delayed_L1BPH_2M8_MU6MU4_BPH_0DR15_MU6MU4",
                     "HLT_mu6_mu4_bBmumux_BsmumuPhi_delayed_L1BPH_2M8_MU6MU4_BPH_0DR15_MU6MU4", 0., -100000., 100000.);

   RooDataSet ds("ds", "ds", RooArgSet(*v), RooFit::Import(tree));
   EXPECT_EQ(static_cast<RooRealVar *>(ds.get(0)->find(*v))->getVal(), 2.);
   EXPECT_EQ(static_cast<RooRealVar *>(ds.get(1)->find(*v))->getVal(), 4.);
   EXPECT_EQ(ds.numEntries(), 2);
   EXPECT_DOUBLE_EQ(ds.sumEntries("HLT_mu6_mu4_bBmumux_BsmumuPhi_delayed_L1BPH_2M8_MU6MU4_BPH_0DR15_MU6MU4 > 3."), 1.);
}

/// ROOT-3579 Binned clone seemed to create problems with chains.
/// Code adapted from example in JIRA.
TEST(RooDataSet, BinnedClone)
{
   const char *filename[2] = {"RooDataSet_BinnedClone1.root", "RooDataSet_BinnedClone2.root"};
   double sumW = 0;

   for (unsigned int i = 0; i < 2; ++i) {
      TFile file(filename[i], "RECREATE");
      TTree tree("cand", "cand");
      double Mes;
      double weight;
      tree.Branch("Mes", &Mes);
      tree.Branch("weight", &weight);

      for (unsigned int j = 0; j < 20; ++j) {
         Mes = 5.24 + j * 0.05 / 20. + i * 0.0003;
         weight = 1.3 + j + i;
         sumW += weight;
         tree.Fill();
      }
      file.WriteObject(&tree, "cand");
      file.Close();
   }

   TChain chain("cand");
   chain.Add(filename[0]);
   chain.Add(filename[1]);
   RooRealVar mes("Mes", "Mes", 5.28, 5.24, 5.29);
   mes.setBin(40);
   RooRealVar weight("weight", "weight", 1, 0, 100);

   {
      RooDataSet data{"dataset", "dataset", {mes, weight}, RooFit::Import(chain), RooFit::WeightVar(weight.GetName())};
      std::unique_ptr<RooDataHist> hist{data.binnedClone()};

      EXPECT_DOUBLE_EQ(hist->sumEntries(), sumW);

      // the original crash happened when "hist" and "data" got destructed
   }

   gSystem->Unlink(filename[0]);
   gSystem->Unlink(filename[1]);
}

/// ROOT-4580, possibly solved by ROOT-10517
TEST(RooDataSet, ReducingData)
{
   // Test Data hist and such.
   TTree mytree("tree", "tree");
   double mass_x;
   double track0_chi2_x;
   double track1_chi2_x;

   mytree.Branch("track0_chi2", &track0_chi2_x, "track0_chi2/D");
   mytree.Branch("track1_chi2", &track1_chi2_x, "track1_chi2/D");
   mytree.Branch("mass", &mass_x, "mass/D");
   for (int i = 0; i < 50; i++) {
      track0_chi2_x = gRandom->Landau(1, 0.5);
      track1_chi2_x = gRandom->Landau(1, 0.5);
      mass_x = gRandom->Gaus(20, 0.5);
      mytree.Fill();
   }

   double chi2cutval = 1.0;
   constexpr double massmin = 0;
   constexpr double massmax = 40;

   // Now use roofit
   // observables from ttree
   RooRealVar mymass("mass", "mass", massmin, massmax);
   RooRealVar track0_chi2("track0_chi2", "track0_chi2", -10., 90);
   RooRealVar track1_chi2("track1_chi2", "track1_chi2", -10., 90);

   // get the datasets
   RooDataSet data_unbinned{"mass_example", "mass example", {mymass, track0_chi2, track1_chi2}, RooFit::Import(mytree)};
   std::unique_ptr<RooDataHist> data(data_unbinned.binnedClone("data"));

   for (int i = 0; i < 3; ++i) {
      // Check with root:
      TH1F test_hist(("h" + std::to_string(i)).c_str(), "histo", 10, massmin, massmax);
      test_hist.SetDirectory(gDirectory); // TTree::Draw needs to find the histogram
      chi2cutval += 0.5;

      std::stringstream cutString;
      cutString << "max(track0_chi2,track1_chi2)<" << chi2cutval;
      TCut chi2_test_cut = cutString.str().c_str();

      std::string drawString = std::string{"mass>>"} + test_hist.GetName();
      Long64_t drawnEvents = mytree.Draw(drawString.c_str(), chi2_test_cut /*&& mass_cut*/);
      ASSERT_NE(drawnEvents, 0l);
      ASSERT_EQ(test_hist.Integral(), drawnEvents);

      // For unbinned data, reducing should be equivalent to the tree.
      std::unique_ptr<RooAbsData> data_unbinned_reduced{data_unbinned.reduce(RooFit::Cut(chi2_test_cut))};
      EXPECT_DOUBLE_EQ(data_unbinned_reduced->sumEntries(), test_hist.Integral());
      EXPECT_EQ(data_unbinned_reduced->numEntries(), test_hist.Integral());

      // When using binned data, reducing and expecting the ame number of entries as in the unbinned case is not
      // possible, since information is lost if entries to the left and right of the cut end up in the same bin.
      // Therefore, can only test <=
      std::unique_ptr<RooAbsData> reduced_binned_data{data->reduce(RooFit::Cut(chi2_test_cut))};
      if (floor(chi2cutval) == chi2cutval) {
         EXPECT_FLOAT_EQ(reduced_binned_data->sumEntries(), test_hist.Integral());
      } else {
         EXPECT_LE(reduced_binned_data->sumEntries(), test_hist.Integral());
      }
   }
}

/// ROOT-10845 IsOnHeap() always returned false.
TEST(RooDataSet, IsOnHeap)
{
   auto setp = new RooDataSet();
   EXPECT_TRUE(setp->IsOnHeap());

   RooDataSet setStack;
   EXPECT_FALSE(setStack.IsOnHeap());
}

/// ROOT-10935. Cannot read a category from a text file if states are given as index instead of label.
TEST(RooDataSet, ReadCategory)
{
   RooCategory cat("cat", "cat", {{"One", 1}, {"Two", 2}, {"Three", 3}});
   cat.setRange("OneTwo", "One,Two");

   RooRealVar x("x", "x", 0., 10.);

   constexpr auto filename = "datasetWithCategory.txt";
   std::ofstream file(filename);
   file << "1. One\n"
        << "2. Two\n"
        << "3. 3" << std::endl;

   auto dataset = RooDataSet::read(filename, RooArgList(x, cat));
   EXPECT_EQ(dataset->numEntries(), 3);
   for (int i = 1; i < 4; ++i) {
      EXPECT_EQ(static_cast<RooRealVar *>(dataset->get(i - 1)->find("x"))->getVal(), i);
      EXPECT_EQ(static_cast<RooCategory *>(dataset->get(i - 1)->find("cat"))->getIndex(), i);
   }

   gSystem->Unlink(filename);
}

/// ROOT-8173. Reading negative exponents from file goes wrong.
TEST(RooDataSet, ReadNegativeExponent)
{
   RooRealVar x("x", "x", 0., 10.);

   constexpr auto filename = "datasetWithCategory.txt";
   std::ofstream file(filename);
   file << "2.E-1\n"
        << "2.E-2\n"
        << "2.E-3" << std::endl;

   auto dataset = RooDataSet::read(filename, RooArgList(x));
   ASSERT_EQ(dataset->numEntries(), 3);
   const double solutions[] = {2.E-1, 2.E-2, 2.E-3};
   for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(static_cast<RooRealVar *>(dataset->get(i)->find("x"))->getVal(), solutions[i]);
   }

   gSystem->Unlink(filename);
}

/// root-project/root#6408: Importing from tree deletes the TFile with the original
TEST(RooDataSet, CrashAfterImportFromTree)
{
   TTree *tree = new TTree("tree", "tree");
   double var = 1;
   tree->Branch("var", &var, "var/D");
   var = 1;
   tree->Fill();
   var = 2;
   tree->Fill();

   auto roovar = std::make_unique<RooRealVar>("var", "var", 0, 10);
   auto output_file = std::make_unique<TFile>("test.root", "RECREATE", "output_file");

   ASSERT_TRUE(output_file->IsOpen());
   RooDataSet dataset{"dataset", "dataset", {*roovar}, RooFit::Import(*tree)};

   // Would crash, since the TFile would be deleted by importing:
   ASSERT_TRUE(output_file->IsOpen());

   EXPECT_EQ(dataset.sumEntries(), 2.);
   EXPECT_EQ(dataset.numEntries(), 2);
   EXPECT_EQ(static_cast<RooRealVar *>(dataset.get(0)->find("var"))->getVal(), 1.);
   EXPECT_EQ(static_cast<RooRealVar *>(dataset.get(1)->find("var"))->getVal(), 2.);
}

// root-project/root#6951: Broken weights after reducing RooDataSet created with RooAbsPdf::generate()
TEST(RooDataSet, ReduceWithCompositeDataStore)
{
   RooHelpers::LocalChangeMsgLevel changeMsgLvl(RooFit::WARNING);

   RooWorkspace ws{};
   ws.factory("Gaussian::gauss(x[-10,10], mean[3,-10,10], sigma[1,0.1,10])");
   auto &gauss = *ws.pdf("gauss");
   auto &x = *ws.var("x");

   std::size_t nEvents = 10;

   // Generate toy dataset
   std::unique_ptr<RooDataSet> dataSetPtr{gauss.generate(x, nEvents)};
   auto &dataSet = *dataSetPtr;

   // Generate a new dataset with weight column
   RooDataSet dataSetWeighted("dataSetWeighted", "dataSetWeighted", x, RooFit::WeightVar());
   for (std::size_t i = 0; i < nEvents; ++i) {
      dataSetWeighted.add(*dataSet.get(), 0.5);
   }

   // Make a new dataset that uses the RooCompositeDataStore backend
   RooCategory sample("sample", "sample");
   sample.defineType("physics");
   RooDataSet dataSetComposite("hmaster", "hmaster", x, RooFit::Index(sample),
                               RooFit::Link({{"physics", &dataSetWeighted}}));

   // Reduce the dataset with the RooCompositeDataStore
   std::unique_ptr<RooAbsData> dataSetReducedPtr{dataSetComposite.reduce(RooFit::Cut("true"))};
   auto &dataSetReduced = static_cast<RooDataSet &>(*dataSetReducedPtr);

   // Get the first row of all datasets
   dataSet.get(0);
   dataSetWeighted.get(0);
   dataSetComposite.get(0);
   dataSetReduced.get(0);

   // Make sure weights didn't get lost after reducing the dataset
   EXPECT_EQ(dataSetWeighted.weight(), dataSetComposite.weight());
   EXPECT_EQ(dataSetComposite.weight(), dataSetReduced.weight());
}

// Make sure that CutRange() also considers the variables not selected by
// SelectVars() in RooAbsData::reduce().
//
// Covers JIRA issue ROOT-8040.
TEST(RooDataSet, ReduceWithSelectVarsAndCutRange)
{
   using namespace RooFit;

   RooWorkspace ws;
   ws.factory("a[5,0,100]");
   ws.factory("b[10,0,100]");
   ws.defineSet("obs", "a,b");

   RooDataSet d("data", "data", *ws.set("obs"));
   ws.var("a")->setVal(5);
   ws.var("b")->setVal(5);
   d.add(*ws.set("obs"));
   ws.var("a")->setVal(15);
   ws.var("b")->setVal(15);
   d.add(*ws.set("obs"));
   ws.var("a")->setVal(5);
   ws.var("b")->setVal(15);
   d.add(*ws.set("obs"));
   ws.var("a")->setVal(15);
   ws.var("b")->setVal(5);
   d.add(*ws.set("obs"));

   ws.var("a")->setRange("myRange", 0, 10);
   ws.var("b")->setRange("myRange", 0, 10);

   std::unique_ptr<RooAbsData> reduced{d.reduce(SelectVars(*ws.var("a")), CutRange("myRange"))};

   EXPECT_EQ(reduced->numEntries(), 1);
}

// Test that importing a RooDataHist to a RooDataSet works and that it gives
// the right weight() and weightSquared().
TEST(RooDataSet, ImportDataHist)
{
   RooRealVar x{"x", "x", 0, 3};
   x.setBins(3);

   RooDataHist dh{"dh", "dh", x};

   dh.set(0, 10, 5);
   dh.set(1, 20, 15);
   dh.set(2, 30, 20);

   RooDataSet ds{"ds", "ds", x, RooFit::Import(dh)};

   for (int i = 0; i < x.numBins(); ++i) {
      ds.get(i);
      EXPECT_FLOAT_EQ(ds.weight(), dh.weight(i)) << "weight() is off in bin " << i;
      EXPECT_FLOAT_EQ(ds.weightSquared(), dh.weightSquared(i)) << "weightSquared() is off in bin " << i;
   }
}

// Test that splitting a RooDataSet by index category does preserve the weight
// errors. Covers GitHub issue #12453.
TEST(RooDataSet, SplitDataSetWithWeightErrors)
{
   using namespace RooFit;

   RooRealVar x{"x", "x", 0, 10};
   RooCategory cat{"cat", "cat", {{"sample_0", 0}}};
   RooRealVar weight{"weight", "weight", 1.0};

   RooDataSet data1{"data", "data", {x, cat, weight}, WeightVar(weight), StoreError(weight)};

   data1.add({x, cat}, 2.0, 0.3);

   std::vector<std::unique_ptr<RooAbsData>> dataList{data1.split(cat, true)};
   RooAbsData &data2 = *dataList[0];

   data1.Print();

   data1.get(0);
   data2.get(0);
   EXPECT_DOUBLE_EQ(data2.weightError(), data1.weightError());
}

// The version number of the RooVectorDataStore::RealFullVector was increased
// in the 6.30 development cycle. The RealFullVector is used to store columns
// with errors, both symmetric and asymmetric.
//
// The reference file was created with the following code with ROOT 6.26.10:
//
// ```c++
// using namespace RooFit;
//
// RooRealVar x{"x", "x", 0, 10};
// RooRealVar y{"y", "y", 0, 10};
//
// RooDataSet data{"data", "data", {x, y}, StoreError(x), StoreAsymError(y)};
//
// x.setVal(5.0);
// x.setError(2.0);
// y.setVal(9.0);
// y.setAsymError(-4.0, 3.0);
//
// data.add({x, y});
//
// x.setVal(7.0);
// x.setError(3.0);
// y.setVal(4.0);
// y.setAsymError(-2.0, 1.0);
//
// data.add({x, y});
//
// std::unique_ptr<TFile> file{TFile::Open("dataSet_with_errors_6_26_10.root", "RECREATE")};
//
// file->WriteObject(&data, data.GetName());
// ```
TEST(RooDataSet, ReadDataSetWithErrors626)
{
   std::unique_ptr<TFile> file{TFile::Open("dataSet_with_errors_6_26_10.root", "READ")};
   ASSERT_TRUE(file && !file->IsZombie());

   auto data = file->Get<RooDataSet>("data");

   auto &x = static_cast<RooRealVar &>((*data->get())["x"]);
   auto &y = static_cast<RooRealVar &>((*data->get())["y"]);

   // Make sure the dataset is really using a RooVectorDataStore
   EXPECT_TRUE(dynamic_cast<RooVectorDataStore const *>(data->store()));

   data->get(0);

   EXPECT_DOUBLE_EQ(x.getVal(), 5.0);
   EXPECT_DOUBLE_EQ(x.getError(), 2.0);

   EXPECT_DOUBLE_EQ(y.getVal(), 9.0);
   EXPECT_DOUBLE_EQ(y.getAsymErrorLo(), -4.0);
   EXPECT_DOUBLE_EQ(y.getAsymErrorHi(), 3.0);

   data->get(1);

   EXPECT_DOUBLE_EQ(x.getVal(), 7.0);
   EXPECT_DOUBLE_EQ(x.getError(), 3.0);

   EXPECT_DOUBLE_EQ(y.getVal(), 4.0);
   EXPECT_DOUBLE_EQ(y.getAsymErrorLo(), -2.0);
   EXPECT_DOUBLE_EQ(y.getAsymErrorHi(), 1.0);
}

// Strings could only be stored with the TTree-based data store, which was removed.
TEST(RooDataSet, RooStringVarNotSupported)
{
   RooRealVar x("x", "x", 0, 10);
   RooStringVar str("str", "test string", "");
   EXPECT_THROW(RooDataSet("data", "data", {x, str}), std::invalid_argument);
}

// root-project/root#15744: Test that reducing a RooCompositeDataStore with a cut that depends on its index category
// works properly
TEST(RooDataSet, ReduceCompositeDataStoreByIndexCat)
{
   using namespace RooFit;

   RooWorkspace ws{};
   auto cat = static_cast<RooCategory *>(ws.factory("cat[c0=0,c1=1]"));
   ws.factory("Gaussian::gauss(x[0,1], mu[0.5, 0., 1.], sigma[0.2, 0.1, 0.3])");
   auto sim = static_cast<RooAbsPdf *>(ws.factory("SIMCLONE::sim(gauss, $SplitParam(mu, cat))"));

   // fill a small protodata
   // we expect only 1 entry with index 1
   RooArgSet row(*cat);
   RooDataSet cat_data("cat_data", "", *cat);
   for (int i = 0; i < 10; i++) {
      cat->setIndex(i == 0);
      cat_data.add(row);
   }

   std::unique_ptr<RooDataSet> data{sim->generate(*ws.var("x"), ProtoData(cat_data))};

   // the index category stored in the datastore
   auto dsCat = static_cast<RooCategory *>(data->store()->get()->find(*cat));
   dsCat->setIndex(0);

   auto initialIndexInDataStore = dsCat->getCurrentIndex();
   auto initialIndexInWorkspace = cat->getCurrentIndex();

   // reduce by string cut
   // also test that the cut works even if the index cat is not among the selected variables
   std::unique_ptr<RooAbsData> dataReducedByString{data->reduce(SelectVars(*ws.var("x")), Cut("cat==cat::c1"))};

   // reduce by RooFormulaVar to test server handling
   RooFormulaVar cutVar("cut", "cat==cat::c1", {*cat});
   std::unique_ptr<RooAbsData> dataReducedByDirectFormulaVar{data->reduce(Cut(cutVar))};

   // reduce by RooFormulaVar not directly depending on the index category to test server handling
   RooFormulaVar catIndex("catIndex", "cat", {*cat});
   RooFormulaVar cutVar2("cut2", "catIndex > 0.5", {catIndex});
   std::unique_ptr<RooAbsData> dataReducedByIndirectFormulaVar{data->reduce(Cut(cutVar2))};

   // Make sure the number of selected entries matches the number of events with index 1 (which is 1)
   EXPECT_EQ(dataReducedByString->numEntries(), 1);
   EXPECT_EQ(dataReducedByDirectFormulaVar->numEntries(), 1);
   EXPECT_EQ(dataReducedByIndirectFormulaVar->numEntries(), 1);

   // Test that the category state was correctly reset (both in workspace and datastore)
   EXPECT_EQ(dsCat->getCurrentIndex(), initialIndexInDataStore);
   EXPECT_EQ(cat->getCurrentIndex(), initialIndexInWorkspace);
}

/// Reducing, merging and appending of unbinned and binned datasets, checked
/// against event counts that are computed while deterministically filling the
/// inputs. Replaces the former stressRooFit test based on the rf402 tutorial,
/// which compared against stored reference values.
TEST(RooDataSet, ReduceMergeAppend)
{
   RooRealVar x("x", "x", -10, 10);
   RooRealVar y("y", "y", 0, 40);
   RooCategory c("c", "c", {{"Plus", +1}, {"Minus", -1}});

   RooDataSet d("d", "d", {x, y, c});

   // Fill the dataset with deterministic values and keep track of the entry
   // counts that the reduce operations below are expected to yield
   int nYCut = 0;    // entries with y > 5.17
   int nXBinCut = 0; // entries in x bins with positive bin center (10 bins in [-10, 10], so x >= 0)
   for (int i = 0; i < 1000; i++) {
      const int xVal = i / 50 - 10; // integer division: 50 entries per value
      x.setVal(xVal);
      y.setVal(std::sqrt(1.0 * i));
      c.setLabel((i % 2) ? "Plus" : "Minus");
      d.add({x, y, c});
      if (y.getVal() > 5.17)
         ++nYCut;
      if (x.getVal() >= 0)
         ++nXBinCut;
   }

   using namespace RooFit;

   std::unique_ptr<RooAbsData> d1{d.reduce(SelectVars({x, c}))};
   std::unique_ptr<RooAbsData> d2{d.reduce(SelectVars(y))};
   std::unique_ptr<RooAbsData> d3{d.reduce(Cut("y>5.17"))};
   std::unique_ptr<RooAbsData> d4{d.reduce(SelectVars({x, c}), Cut("y>5.17"))};

   EXPECT_EQ(d1->numEntries(), 1000);
   EXPECT_EQ(d1->get()->size(), 2u);
   EXPECT_EQ(d2->numEntries(), 1000);
   EXPECT_EQ(d2->get()->size(), 1u);
   EXPECT_EQ(d3->numEntries(), nYCut);
   EXPECT_EQ(d3->get()->size(), 3u);
   EXPECT_EQ(d4->numEntries(), nYCut);
   EXPECT_EQ(d4->get()->size(), 2u);

   // merge() adds datasets column-wise
   static_cast<RooDataSet &>(*d1).merge(static_cast<RooDataSet *>(d2.get()));
   EXPECT_EQ(d1->numEntries(), 1000);
   EXPECT_EQ(d1->get()->size(), 3u);

   // The merged column must contain the original y values
   EXPECT_DOUBLE_EQ(d1->get(999)->getRealValue("y"), std::sqrt(999.));

   // append() adds datasets row-wise
   static_cast<RooDataSet &>(*d1).append(static_cast<RooDataSet &>(*d3));
   EXPECT_EQ(d1->numEntries(), 1000 + nYCut);

   // Binned clone of the unbinned dataset: all entries are inside the variable
   // ranges, so no events may be lost
   x.setBins(10);
   y.setBins(10);
   RooDataHist dh("dh", "binned version of d", {x, y}, d);
   EXPECT_DOUBLE_EQ(dh.sumEntries(), 1000.);

   // Reduction of the binned dataset. The cut is evaluated on the bin
   // centers, so the reduced histogram contains the full content of all bins
   // with positive center.
   std::unique_ptr<RooAbsData> dh2{dh.reduce(SelectVars(y), Cut("x>0"))};
   EXPECT_EQ(dh2->numEntries(), 10);
   EXPECT_DOUBLE_EQ(dh2->sumEntries(), nXBinCut);
}

namespace {

// Check a copy of the dataset "data" in treeDataStore_classV2.root (see below).
void checkTreeDataStoreFixture(RooAbsData &data, bool checkErrors)
{
   ASSERT_TRUE(dynamic_cast<RooVectorDataStore const *>(data.store()));
   ASSERT_EQ(data.numEntries(), 10);
   EXPECT_TRUE(data.isWeighted());
   EXPECT_DOUBLE_EQ(data.sumEntries(), 32.5);

   for (int i = 0; i < 10; ++i) {
      const RooArgSet &row = *data.get(i);
      auto &x = static_cast<RooRealVar &>(row["x"]);
      auto &y = static_cast<RooRealVar &>(row["y"]);
      auto &c = static_cast<RooCategory &>(row["c"]);
      EXPECT_DOUBLE_EQ(x.getVal(), i);
      EXPECT_DOUBLE_EQ(y.getVal(), i - 5);
      EXPECT_STREQ(c.getCurrentLabel(), i % 2 ? "B" : "A");
      EXPECT_DOUBLE_EQ(data.weight(), 1. + 0.5 * i);
      if (checkErrors) {
         EXPECT_DOUBLE_EQ(x.getError(), 0.1 * i);
         EXPECT_DOUBLE_EQ(y.getAsymErrorLo(), -0.2 * i);
         EXPECT_DOUBLE_EQ(y.getAsymErrorHi(), 0.3 * i);
      }
   }
}

} // namespace

// The TTree-based RooTreeDataStore was removed in ROOT 6.44. Datasets that used
// it are converted to the RooVectorDataStore when they are read from a file.
//
// The file treeDataStore_classV2.root was written by ROOT 6.42 with this code:
//
// ```c++
// RooAbsData::setDefaultStorageType(RooAbsData::Tree);
//
// RooRealVar x("x", "x", 0, 100);
// RooRealVar y("y", "y", -10, 10);
// RooRealVar w("w", "w", 0, 100);
// RooCategory c("c", "c", {{"A", 0}, {"B", 1}});
//
// RooDataSet data("data", "data title", {x, y, c, w}, WeightVar(w), StoreError(x), StoreAsymError(y));
// for (int i = 0; i < 10; ++i) {
//    x.setVal(i);
//    x.setError(0.1 * i);
//    y.setVal(i - 5);
//    y.setAsymError(-0.2 * i, 0.3 * i);
//    c.setIndex(i % 2);
//    data.add({x, y, c}, 1. + 0.5 * i);
// }
//
// x.setBins(10);
// RooDataHist hist("hist", "hist", x);
// for (int i = 0; i < 10; ++i) {
//    x.setVal(10. * i + 5.);
//    hist.add(x, 2. * i);
// }
//
// auto makeComponent = [&](std::string const &name, double offset, double weight) {
//    auto comp = std::make_unique<RooDataSet>(name, name, RooArgSet{x, w}, WeightVar(w));
//    for (int i = 0; i < 5; ++i) {
//       x.setVal(offset + i);
//       comp->add(x, weight + i);
//    }
//    return comp;
// };
// auto a1 = makeComponent("a1", 0., 1.);
// auto b1 = makeComponent("b1", 50., 2.);
// RooDataSet linked("linked", "linked", {x, w}, Index(c), Link({{"A", a1.get()}, {"B", b1.get()}}), WeightVar(w));
// auto a2 = makeComponent("a2", 0., 1.);
// auto b2 = makeComponent("b2", 50., 2.);
// RooDataSet owned("owned", "owned", {x, w}, Index(c), Link({{"A", a2.release()}, {"B", b2.release()}}),
//                  OwnLinked(), WeightVar(w));
// auto a3 = makeComponent("a3", 0., 1.);
// auto b3 = makeComponent("b3", 50., 2.);
// RooDataSet wsLinked("wsLinked", "wsLinked", {x, w}, Index(c), Link({{"A", a3.get()}, {"B", b3.get()}}),
//                     WeightVar(w));
//
// RooStringVar str("str", "str", "");
// RooDataSet strings("strings", "strings", {x, str});
// for (int i = 0; i < 3; ++i) {
//    x.setVal(i);
//    str.setVal(("str" + std::to_string(i)).c_str());
//    strings.add({x, str});
// }
//
// // The import clones the dataset, and the clone of a RooTreeDataStore had the errors of the last row in all rows.
// RooWorkspace ws("ws");
// ws.import(data, Rename("wsData"));
// ws.import(hist);
// ws.import(wsLinked);
//
// // Without a file, the TTree is part of the streamed RooTreeDataStore, like in files written before ROOT 6.20.
// TBufferFile buffer{TBuffer::kWrite};
// buffer.WriteObjectAny(&data, RooDataSet::Class());
// std::vector<char> embedded(buffer.Buffer(), buffer.Buffer() + buffer.Length());
//
// std::unique_ptr<TFile> file{TFile::Open("treeDataStore_classV2.root", "RECREATE")};
// ws.Write();
// data.Write();
// linked.Write();
// owned.Write();
// strings.Write();
// file->WriteObject(&embedded, "embedded");
// ```
TEST(RooDataSet, ReadTreeDataStore)
{
   std::unique_ptr<TFile> file{TFile::Open("treeDataStore_classV2.root", "READ")};
   ASSERT_TRUE(file && !file->IsZombie());

   // The TTree is a separate object in the file
   std::unique_ptr<RooDataSet> data{file->Get<RooDataSet>("data")};
   ASSERT_TRUE(data);
   checkTreeDataStoreFixture(*data, true);

   // The TTree is part of the data store
   std::unique_ptr<std::vector<char>> bytes{file->Get<std::vector<char>>("embedded")};
   ASSERT_TRUE(bytes);
   TBufferFile buffer{TBuffer::kRead, static_cast<Int_t>(bytes->size()), bytes->data(), false};
   std::unique_ptr<RooDataSet> embedded{static_cast<RooDataSet *>(buffer.ReadObjectAny(RooDataSet::Class()))};
   ASSERT_TRUE(embedded);
   checkTreeDataStoreFixture(*embedded, true);

   // Datasets in a workspace
   std::unique_ptr<RooWorkspace> ws{file->Get<RooWorkspace>("ws")};
   ASSERT_TRUE(ws);
   ASSERT_TRUE(ws->data("wsData"));
   checkTreeDataStoreFixture(*ws->data("wsData"), false);

   auto hist = dynamic_cast<RooDataHist *>(ws->data("hist"));
   ASSERT_TRUE(hist);
   EXPECT_TRUE(dynamic_cast<RooVectorDataStore const *>(hist->store()));
   ASSERT_EQ(hist->numEntries(), 10);
   for (int i = 0; i < 10; ++i) {
      EXPECT_DOUBLE_EQ(hist->get(i)->getRealValue("x"), 10. * i + 5.);
      EXPECT_DOUBLE_EQ(hist->weight(i), 2. * i);
   }
}

// The components of a composite dataset must be converted too, whether they
// are owned by the dataset or not.
TEST(RooDataSet, ReadTreeDataStoreComposite)
{
   std::unique_ptr<TFile> file{TFile::Open("treeDataStore_classV2.root", "READ")};
   ASSERT_TRUE(file && !file->IsZombie());
   std::unique_ptr<RooWorkspace> ws{file->Get<RooWorkspace>("ws")};
   ASSERT_TRUE(ws);

   std::unique_ptr<RooDataSet> linked{file->Get<RooDataSet>("linked")};
   std::unique_ptr<RooDataSet> owned{file->Get<RooDataSet>("owned")};

   for (RooAbsData *data :
        {static_cast<RooAbsData *>(linked.get()), static_cast<RooAbsData *>(owned.get()), ws->data("wsLinked")}) {
      ASSERT_TRUE(data);
      SCOPED_TRACE(data->GetName());
      EXPECT_TRUE(dynamic_cast<RooCompositeDataStore const *>(data->store()));
      ASSERT_EQ(data->numEntries(), 10);
      EXPECT_DOUBLE_EQ(data->sumEntries(), 35.);

      for (int i = 0; i < 10; ++i) {
         const RooArgSet &row = *data->get(i);
         EXPECT_DOUBLE_EQ(row.getRealValue("x"), i < 5 ? i : 45 + i);
         EXPECT_STREQ(row.getCatLabel("c"), i < 5 ? "A" : "B");
         EXPECT_DOUBLE_EQ(data->weight(), i < 5 ? 1 + i : i - 3);
      }

      // The stores must be functional for more than reading
      std::unique_ptr<RooAbsData> reduced{data->reduce("x > 2.5")};
      EXPECT_EQ(reduced->numEntries(), 7);
      EXPECT_DOUBLE_EQ(reduced->sumEntries(), 29.);
   }
}

// A string column is dropped: its content could never be read back from a file anyway.
TEST(RooDataSet, ReadTreeDataStoreWithStringColumn)
{
   std::unique_ptr<TFile> file{TFile::Open("treeDataStore_classV2.root", "READ")};
   ASSERT_TRUE(file && !file->IsZombie());

   RooHelpers::HijackMessageStream hijack(RooFit::WARNING, RooFit::DataHandling);
   std::unique_ptr<RooDataSet> data{file->Get<RooDataSet>("strings")};
   ASSERT_TRUE(data);
   EXPECT_NE(hijack.str().find("dropping the variables str:"), std::string::npos) << hijack.str();

   EXPECT_EQ(data->get()->size(), 1u);
   ASSERT_EQ(data->numEntries(), 3);
   for (int i = 0; i < 3; ++i) {
      EXPECT_DOUBLE_EQ(data->get(i)->getRealValue("x"), i);
   }

   std::unique_ptr<RooAbsData> reduced{data->reduce("x > 0.5")};
   EXPECT_EQ(reduced->numEntries(), 2);
}

// If the TTree of a RooTreeDataStore is not in the file, there must be an error message.
TEST(RooDataSet, ReadTreeDataStoreWithoutTree)
{
   const char *filename = "treeDataStore_classV2_noTree.root";
   ASSERT_EQ(gSystem->CopyFile("treeDataStore_classV2.root", filename, true), 0);

   std::unique_ptr<TFile> file{TFile::Open(filename, "UPDATE")};
   ASSERT_TRUE(file && !file->IsZombie());
   ASSERT_TRUE(file->GetKey("RooTreeDataStore_data_data_title"));
   file->Delete("RooTreeDataStore_data_data_title;*");

   RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::DataHandling);
   std::unique_ptr<RooDataSet> data{file->Get<RooDataSet>("data")};
   ASSERT_TRUE(data);
   EXPECT_NE(hijack.str().find("the TTree with the data was not found"), std::string::npos) << hijack.str();
   EXPECT_EQ(data->numEntries(), 0);

   file.reset();
   gSystem->Unlink(filename);
}

// The export to a TTree must contain the weights and the errors.
TEST(RooDataSet, GetClonedTree)
{
   RooRealVar x("x", "x", 0, 10);
   RooRealVar y("y", "y", -10, 10);
   RooRealVar w("w", "w", 0, 10);
   RooCategory c("c", "c", {{"A", 0}, {"B", 1}});

   using namespace RooFit;

   RooDataSet data("data", "my data-set", {x, y, c, w}, WeightVar(w), StoreError(x), StoreAsymError(y));
   for (int i = 0; i < 5; ++i) {
      x.setVal(i);
      x.setError(0.1 * i);
      y.setVal(i - 2);
      y.setAsymError(-0.2 * i, 0.3 * i);
      c.setIndex(i % 2);
      data.add({x, y, c}, 1. + i);
   }

   std::unique_ptr<TTree> tree{data.GetClonedTree()};
   ASSERT_TRUE(tree);
   EXPECT_STREQ(tree->GetName(), "RooTreeDataStore_data_my_data_set");
   ASSERT_EQ(tree->GetEntries(), 5);

   double xVal = 0.;
   double xErr = 0.;
   double yVal = 0.;
   double yErrLo = 0.;
   double yErrHi = 0.;
   double wVal = 0.;
   int cIdx = 0;
   tree->SetBranchAddress("x", &xVal);
   tree->SetBranchAddress("x_err", &xErr);
   tree->SetBranchAddress("y", &yVal);
   tree->SetBranchAddress("y_aerr_lo", &yErrLo);
   tree->SetBranchAddress("y_aerr_hi", &yErrHi);
   tree->SetBranchAddress("w", &wVal);
   tree->SetBranchAddress("c_idx", &cIdx);
   for (int i = 0; i < 5; ++i) {
      tree->GetEntry(i);
      EXPECT_DOUBLE_EQ(xVal, i);
      EXPECT_DOUBLE_EQ(xErr, 0.1 * i);
      EXPECT_DOUBLE_EQ(yVal, i - 2);
      EXPECT_DOUBLE_EQ(yErrLo, -0.2 * i);
      EXPECT_DOUBLE_EQ(yErrHi, 0.3 * i);
      EXPECT_DOUBLE_EQ(wVal, 1. + i);
      EXPECT_EQ(cIdx, i % 2);
   }
   tree->ResetBranchAddresses();

   // The dataset can be created again from the tree
   RooDataSet imported("imported", "imported", {x, y, c, w}, Import(*tree), WeightVar(w), StoreError(x),
                       StoreAsymError(y));
   ASSERT_EQ(imported.numEntries(), 5);
   for (int i = 0; i < 5; ++i) {
      const RooArgSet &row = *imported.get(i);
      auto &xRow = static_cast<RooRealVar &>(row["x"]);
      auto &yRow = static_cast<RooRealVar &>(row["y"]);
      EXPECT_DOUBLE_EQ(xRow.getVal(), i);
      EXPECT_DOUBLE_EQ(xRow.getError(), 0.1 * i);
      EXPECT_DOUBLE_EQ(yRow.getVal(), i - 2);
      EXPECT_DOUBLE_EQ(yRow.getAsymErrorLo(), -0.2 * i);
      EXPECT_DOUBLE_EQ(yRow.getAsymErrorHi(), 0.3 * i);
      EXPECT_EQ(row.getCatIndex("c"), i % 2);
      EXPECT_DOUBLE_EQ(imported.weight(), 1. + i);
   }

   // The tree must be independent of the dataset
   tree.reset();
   EXPECT_DOUBLE_EQ(data.get(3)->getRealValue("x"), 3.);
}

// ROOT I/O can't read back an object that is larger than 1 GB, so writing such a dataset is a fatal error.
TEST(RooDataSet, WriteLargerThan1GB)
{
   if (sizeof(void *) < 8) {
      GTEST_SKIP() << "Not enough address space for the 1 GB buffer that this test needs.";
   }

   RooRealVar x("x", "x", 0, 1000);
   RooDataSet data("data", "data", x);
   for (int i = 0; i < 1000; ++i) {
      x.setVal(i);
      data.add(x);
   }

   // Count the diagnostics instead of aborting on the fatal error
   static int nFatal = 0;
   static int nOther = 0;
   ROOT::TestSupport::FilterDiagsRAII filter{[](int level, Bool_t, const char *location, const char *) {
      if (level == kFatal && std::string(location) == "RooVectorDataStore::Streamer") {
         ++nFatal;
      } else if (level >= kWarning) {
         ++nOther;
      }
   }};

   // The dataset is small, but there is not enough space left for it in the buffer. Only the memory that is
   // written to is actually used.
   const Int_t limit = 0x3FFFFFFE;
   TBufferFile buffer{TBuffer::kWrite, limit + 1024};

   buffer.SetBufferOffset(limit - 64 * 1024);
   buffer.WriteObjectAny(&data, RooDataSet::Class());
   EXPECT_EQ(nFatal, 0);

   buffer.ResetMap();
   buffer.SetBufferOffset(limit - 4 * 1024);
   buffer.WriteObjectAny(&data, RooDataSet::Class());
   EXPECT_EQ(nFatal, 1);
   EXPECT_EQ(nOther, 0);
}
