#include "TEventList.h"
#include "TEntryListArray.h"

#include "TChain.h"
#include "TFile.h"
#include "TLeaf.h"
#include "TROOT.h"
#include "TTree.h"
#include "TTreePerfStats.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"
#include "TTreeReaderArray.h"
#include "TSystem.h"
#include "TStatistic.h"
#include "TBranchProxy.h"

#include "gtest/gtest.h"
#include "ROOT/TestSupport.hxx"
#include "ROOT/InternalTreeUtils.hxx" // GetFileNamesFromTree
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>

#include "RErrorIgnoreRAII.hxx"

static_assert(std::is_same_v<decltype(std::declval<ROOT::Detail::TBranchProxy&>().GetOffset()), Longptr_t>,
              "TBranchProxy::GetOffset must preserve the pointer-sized offset type");

std::unique_ptr<TTree> MakeTree() {
   double x[3]{};
   float z = 0.;
   struct {
      unsigned int ny = 100;
      int y[100];
   } yData;
   std::string str;
   Double32_t Double32 = 12.;
   Float16_t Float16 = -12.;

   auto tree = std::make_unique<TTree>("T", "test tree");
   tree->Branch("one", &x, "x[3]/D");
   tree->Branch("two", &yData, "ny/i:y[ny]/I");
   tree->Branch("three", &z, "z");
   tree->Branch("str", &str);
   tree->Branch("d32", &Double32);
   tree->Branch("f16", &Float16);
   tree->Branch("0.2.0.energy", &z);

   x[1] = 42.;
   yData.ny = 42;
   yData.y[0] = 17;
   str = "first";
   tree->Fill();

   x[2] = 43.;
   yData.ny = 5;
   yData.y[4] = 7;
   str = "";
   tree->Fill();

   for (int entry = 2; entry < 20; ++entry) {
      z = entry * (1 - 2 * (entry % 2)); // +entry for even, -entry for odd
      str = std::string(entry, '*');
      tree->Fill();
   }

   tree->ResetBranchAddresses();

   return tree;
}

TEST(TTreeReaderBasic, Interfaces) {
   auto tree = MakeTree();

   TTreeReader tr(tree.get());
   TTreeReaderArray<double> x(tr, "one.x");
   TTreeReaderArray<int> y(tr, "two.y");
   TTreeReaderValue<unsigned int> ny(tr, "two.ny");
   TTreeReaderValue<std::string> nstr(tr, "str");

   // Before reading data:
   EXPECT_NE(tr.begin(), tr.end());
   //MISSING: EXPECT_EQ(2, tr.end() - tr.begin());
   EXPECT_EQ(-1, tr.GetCurrentEntry());
   EXPECT_EQ(20, tr.GetEntries(false));
   EXPECT_EQ(TTreeReader::kEntryNotLoaded, tr.GetEntryStatus());
   EXPECT_EQ(tree.get(), tr.GetTree());
   EXPECT_FALSE(tr.IsChain());

   EXPECT_EQ(nullptr, ny.GetAddress());
   EXPECT_FALSE(ny.IsValid());
   EXPECT_STREQ("two.ny", ny.GetBranchName());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kReadNothingYet, ny.GetReadStatus());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kSetupNotSetup, ny.GetSetupStatus());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kReadNothingYet, ny.ProxyRead());

   // Skip to second entry:
   EXPECT_TRUE(tr.Next());
   EXPECT_TRUE(tr.Next());

   EXPECT_NE(tr.begin(), tr.end());
   //MISSING: EXPECT_EQ(2, tr.end() - tr.begin());
   EXPECT_EQ(1, tr.GetCurrentEntry());
   EXPECT_EQ(20, tr.GetEntries(false));


   EXPECT_EQ(5u, *ny);
   EXPECT_NE(nullptr, ny.GetAddress());
   EXPECT_TRUE(ny.IsValid());
   EXPECT_EQ(ny.GetAddress(), ny.Get());
   EXPECT_STREQ("two", ny.GetBranchName());
   EXPECT_STREQ("ny", ny.GetLeaf()->GetName());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kReadSuccess, ny.GetReadStatus());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kSetupMatch, ny.GetSetupStatus());
   EXPECT_EQ(ROOT::Internal::TTreeReaderValueBase::kReadSuccess, ny.ProxyRead());

   EXPECT_EQ(3u, x.GetSize());
   EXPECT_EQ(5u, y.GetSize());
   EXPECT_DOUBLE_EQ(43., x[2]);
   EXPECT_EQ(7, y[4]);

   for (int entry = 2; entry < 20; ++entry)
      EXPECT_TRUE(tr.Next());

   EXPECT_FALSE(tr.Next());
   //FAILS: EXPECT_FALSE(ny.IsValid());
}


TEST(TTreeReaderBasic, ErrorProbing) {
   ROOT::TestSupport::CheckDiagsRAII diags{ kError, "TTreeReader::TTreeReader", "No TTree called doesNotExist was found in the selected TDirectory." };

   TTreeReader tr("doesNotExist", gROOT);
   EXPECT_EQ(TTreeReader::kEntryNoTree, tr.GetEntryStatus());
   EXPECT_EQ(nullptr, tr.GetTree());

   tr.SetTree((TTree*)nullptr);
   EXPECT_EQ(TTreeReader::kEntryNoTree, tr.GetEntryStatus());
   EXPECT_EQ(nullptr, tr.GetTree());

   TTreeReaderValue<double> val(tr, "branchDoesNotExist");
   EXPECT_FALSE(val.IsValid());
}


TEST(TTreeReaderBasic, Range) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());

   EXPECT_EQ(TTreeReader::kEntryValid, tr.SetEntriesRange(5, 8));

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(5, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(6, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(7, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   // Reached end:
   EXPECT_FALSE(tr.Next());
   EXPECT_EQ(8, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());

   // Read beyond end:
   EXPECT_FALSE(tr.Next());
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());
   EXPECT_EQ(9, tr.GetCurrentEntry());


   // Restart, now with different entries.
   tr.Restart();
   EXPECT_EQ(TTreeReader::kEntryValid, tr.SetEntriesRange(0, 2));

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(0, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(1, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   // Reached end:
   EXPECT_FALSE(tr.Next());
   EXPECT_EQ(2, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());

}

TEST(TTreeReaderBasic, InvalidRange) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());

   {
      RErrorIgnoreRAII errIgnRAAII;
      EXPECT_EQ(TTreeReader::kEntryNotFound, tr.SetEntriesRange(tree->GetEntries(), 0));
   }

   // Is SetEntriesRange() simply ignored as it should be?
   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(0, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());
}


TEST(TTreeReaderBasic, OneEntryRange) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());

   EXPECT_EQ(TTreeReader::kEntryValid, tr.SetEntriesRange(1, 2));

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(1, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   // Read beyond end:
   EXPECT_FALSE(tr.Next());
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());
   EXPECT_EQ(2, tr.GetCurrentEntry());

   for (int entry = 2; entry < tree->GetEntries(); ++entry)
      EXPECT_FALSE(tr.Next());
}


TEST(TTreeReaderBasic, ZeroEntryRange) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());

   // end is ignored:
   EXPECT_EQ(TTreeReader::kEntryValid, tr.SetEntriesRange(18, 18));

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(18, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(19, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   // Read beyond end:
   EXPECT_FALSE(tr.Next());
   // As the TTree only has up to entry 19, 20 is kEntryNotFound:
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());
   EXPECT_EQ(20, tr.GetCurrentEntry());
}


TEST(TTreeReaderBasic, InvertedEntryRange) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());

   EXPECT_EQ(TTreeReader::kEntryValid, tr.SetEntriesRange(18, 3));

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(18, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   EXPECT_TRUE(tr.Next());
   EXPECT_EQ(19, tr.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, tr.GetEntryStatus());

   // Read beyond end:
   EXPECT_FALSE(tr.Next());
   // As the TTree only has up to entry 19, 20 is kEntryNotFound:
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, tr.GetEntryStatus());
   EXPECT_EQ(20, tr.GetCurrentEntry());
}


TEST(TTreeReaderBasic, EntryList) {
   // See https://root.cern/phpBB3/viewtopic.php?f=3&t=22850&p=100796
   auto tree = MakeTree();
   EXPECT_EQ(9, tree->Draw(">>negZ","three.z<0", "entrylistarray"));
   TEntryListArray* selected = (TEntryListArray*)gDirectory->Get("negZ");
   ASSERT_NE(selected, nullptr);
   TTreeReader aReader(tree.get(), selected);

   EXPECT_EQ(9, aReader.GetEntries(false));

   TTreeReaderValue<float> z(aReader, "three.z");

   int count = 0;
   while (aReader.Next()) {
      // Make sure all Next()-ed entries have z<0 as selected by the entry list.
      EXPECT_LT(*z, 0);
      ++count;
   }
   EXPECT_EQ(9, count);

   aReader.Restart();
   EXPECT_EQ(TTreeReader::kEntryValid, aReader.SetEntriesRange(0, 2));

   EXPECT_TRUE(aReader.Next());
   EXPECT_EQ(0, aReader.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, aReader.GetEntryStatus());

   EXPECT_EQ(9, aReader.GetEntries(false));
}

TEST(TTreeReaderBasic, EntryListBeyondEnd) {
   auto tree = MakeTree();
   TEntryList selected;
   // Add the last valid entry; a subsequent Next() must return false.
   selected.Enter(tree->GetEntries() - 1);

   TTreeReader aReader(tree.get(), &selected);

   EXPECT_EQ(1, aReader.GetEntries(false));

   EXPECT_TRUE(aReader.Next());
   EXPECT_EQ(0, aReader.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryValid, aReader.GetEntryStatus());

   EXPECT_FALSE(aReader.Next());
   EXPECT_EQ(1, aReader.GetCurrentEntry());
   EXPECT_EQ(TTreeReader::kEntryBeyondEnd, aReader.GetEntryStatus());
}

// two files treereader_entrylists{1,2}.root with branch "x" and values {0,1} and {2,3}
struct InputFilesRAII {
   const char *fNames[2] = {"treereader_entrylists1.root", "treereader_entrylists2.root"};

   InputFilesRAII()
   {
      int x = 0;
      for (const auto fName : fNames) {
         TFile f(fName, "recreate");
         TTree t("t", "t");
         t.Branch("x", &x);
         t.Fill();
         ++x;
         t.Fill();
         ++x;
         t.Write();
      }
   }

   ~InputFilesRAII()
   {
      gSystem->Unlink(fNames[0]);
      gSystem->Unlink(fNames[1]);
   }
};

void TestWithEntryList(TEntryList &l, const InputFilesRAII &files)
{
   TChain c("t");
   c.Add(files.fNames[0]);
   c.Add(files.fNames[1]);
   if (l.GetLists()) // must associate with TChain if there are sub-entrylists
      c.SetEntryList(&l);

   TTreeReader r(&c, &l);
   TTreeReaderValue<int> xv(r, "x");
   const std::vector<int> values({0, 2});
   int i = 0;
   while (r.Next())
      EXPECT_EQ(*xv, values.at(i++));
}

TEST(TTreeReaderBasic, TChainWithGlobalEntryList)
{
   InputFilesRAII files;

   // if using a global list with a TChain, no need to specify treename and filename to the TEntryList (but harmless)
   TEntryList l;
   l.Enter(0);
   l.Enter(2);

   TestWithEntryList(l, files);
}

TEST(TTreeReaderBasic, TChainWithSubEntryLists)
{
   InputFilesRAII files;

   TEntryList l1("l1", "l1", "t", files.fNames[0]);
   l1.Enter(0);
   TEntryList l2("l2", "l2", "t", files.fNames[1]);
   l2.Enter(0);

   TEntryList l;
   l.Add(&l1);
   l.Add(&l2);

   TestWithEntryList(l, files);
}

TEST(TTreeReaderBasic, EntryListAndEntryRange)
{
   TTree t("t", "t");
   int x = 0;
   t.Branch("x", &x);
   for (x = 0; x < 10; ++x)
      t.Fill();

   TEntryList l;
   t.SetEntryList(&l);
   l.Enter(1);
   l.Enter(2);
   l.Enter(8);
   l.Enter(9);

   TTreeReader r(&t, &l);
   r.SetEntriesRange(1, 3);
   TTreeReaderValue<int> rv(r, "x");
   EXPECT_TRUE(r.Next());
   EXPECT_EQ(*rv, 2);
   EXPECT_TRUE(r.Next());
   EXPECT_EQ(*rv, 8);
   EXPECT_FALSE(r.Next());

   t.SetEntryList(nullptr);
}

TEST(TTreeReaderBasic, TChainWithSubEntryListsAndEntryRange)
{
   InputFilesRAII files;

   TEntryList l1("l1", "l1", "t", files.fNames[0]);
   l1.Enter(1);
   TEntryList l2("l2", "l2", "t", files.fNames[1]);
   l2.Enter(0);
   l2.Enter(1);

   TEntryList l;
   l.Add(&l1);
   l.Add(&l2);

   TChain c("t");
   c.Add(files.fNames[0]);
   c.Add(files.fNames[1]);
   c.SetEntryList(&l); // strictly required!

   TTreeReader r(&c, &l);
   TTreeReaderValue<int> xv(r, "x");
   r.SetEntriesRange(1, 2);
   EXPECT_TRUE(r.Next());
   EXPECT_EQ(*xv, 2);
   EXPECT_FALSE(r.Next());
}

TEST(TTreeReaderBasic, Values) {
   auto tree = MakeTree();
   TTreeReader tr(tree.get());
   TTreeReaderArray<double> x(tr, "one.x");
   TTreeReaderArray<int> y(tr, "two.y");
   TTreeReaderValue<unsigned int> ny(tr, "two.ny");
   TTreeReaderValue<std::string> str(tr, "str");
   TTreeReaderValue<Double32_t> d32(tr, "d32");
   TTreeReaderValue<Float16_t> f16(tr, "f16");

   // Check values for first entry.
   EXPECT_TRUE(tr.Next());

   EXPECT_DOUBLE_EQ(42, x[1]);
   EXPECT_EQ(42u, *ny);
   EXPECT_EQ(17, y[0]);
   EXPECT_STREQ("first", str->c_str());
   EXPECT_FLOAT_EQ(12, *d32);
   EXPECT_FLOAT_EQ(-12, *f16);
}

// #PR 3692
TEST(TTreeReaderBasic, InfLoop)
{
   auto tree = MakeTree();
   TTreeReader tr(tree.get());
   TTreeReaderArray<float> x(tr, "0.2.0.energy");
   tr.Next();
}

// ROOT-10019
TEST(TTreeReaderBasic, DisappearingBranch)
{
   ROOT::TestSupport::CheckDiagsRAII diags{kError, "TTreeReader::SetEntryBase()",
                                           "There was an error while notifying the proxies."};

   auto createFile = [](const char *fileName, int ncols) {
      // auto r = ROOT::RDataFrame(1).Define("col0",[](){return 0;}).Snapshot("t","f1.root",{"col0"});
      // r->Define("col1",[](){return 0;}).Snapshot("t","f0.root",{"col0","col1"});
      TFile f(fileName, "RECREATE");
      TTree t("t", "t");
      int i = 42;
      t.Branch("col0", &i);
      if (ncols == 2)
         t.Branch("col1", &i);
      t.Fill();
      t.Write();
      f.Close();
   };
   createFile("DisappearingBranch0.root", 2);
   createFile("DisappearingBranch1.root", 1);

   TChain c("t");
   c.Add("DisappearingBranch*.root");
   diags.requiredDiag(kError, "TBranchProxy::Setup()",
                      "Branch 'col1' is not available from tree 't' in file '" +
                         ROOT::Internal::TreeUtils::GetFileNamesFromTree(c)[1] + "'.");

   TTreeReader r(&c);
   TTreeReaderValue<int> rv(r, "col1");
   r.Next();
   EXPECT_EQ(*rv,42);
   EXPECT_FALSE(r.Next());
   
   // Make the warnings fatal.
   gErrorAbortLevel = kWarning;
   TChain c2("t");
   c2.Add("DisappearingBranch0.root");
   c2.Add("DisappearingBranch0.root");
   c2.Add("DisappearingBranch0.root");
   TTreeReader r2(&c2);
   EXPECT_EQ(r2.GetEntries(true),3);
   EXPECT_FALSE(r2.SetEntry(0));
   gErrorAbortLevel = kFatal;

   gSystem->Unlink("DisappearingBranch0.root");
   gSystem->Unlink("DisappearingBranch1.root");
}

// Issue #16249
TEST(TTreeReaderBasic, ZeroEntriesTree)
{
   TTree t("t", "t");
   TTreeReader tr(&t);
   auto b = tr.begin();
   auto e = tr.end();
   auto n_iterations = 0;
   for ([[maybe_unused]] auto &d : tr) {
      ++n_iterations;
   }
   EXPECT_EQ(n_iterations, 0);
   EXPECT_TRUE(b == e);
   EXPECT_TRUE(b == b);
   EXPECT_TRUE(e == e);
   auto b_copy(b);
   EXPECT_TRUE(b++ == e);
   EXPECT_TRUE(++b_copy == e);
}

TEST(TTreeReaderBasic, ZeroEntriesTreeCheckValueStatus)
{
   // Regression test for https://github.com/root-project/root/issues/18955
   struct Dataset {
      Dataset()
      {
         auto f = std::make_unique<TFile>("TTreeReaderBasicZeroEntriesTreeCheckValueStatus.root", "recreate");
         auto t = std::make_unique<TTree>("t", "t");
         std::vector<int> b1;
         t->Branch("b1", &b1);
         f->Write();
      }
      ~Dataset() { std::remove("TTreeReaderBasicZeroEntriesTreeCheckValueStatus.root"); }
   } dataset;

   // Test with TTree
   {
      auto f = std::make_unique<TFile>("TTreeReaderBasicZeroEntriesTreeCheckValueStatus.root");
      auto t = f->Get<TTree>("t");
      TTreeReader tr{t};
      TTreeReaderValue<std::vector<int>> v1{tr, "b1"};
      tr.Next();
      EXPECT_EQ(v1.GetSetupStatus(), ROOT::Internal::TTreeReaderValueBase::ESetupStatus::kSetupMatchButEntryBeyondEnd);
   }

   // Test with TChain
   {
      TChain c{"t"};
      c.Add("TTreeReaderBasicZeroEntriesTreeCheckValueStatus.root");
      TTreeReader tr{&c};
      TTreeReaderValue<std::vector<int>> v1{tr, "b1"};
      tr.Next();
      EXPECT_EQ(v1.GetSetupStatus(), ROOT::Internal::TTreeReaderValueBase::ESetupStatus::kSetupMatchButEntryBeyondEnd);
   }
}

template <typename T>
void TTreeDrawTest()
{
   constexpr auto optionString = std::is_same_v<T, TEntryList>        ? "entrylist"
                                 : std::is_same_v<T, TEntryListArray> ? "entrylistarray"
                                                                      : "";
   auto tree = MakeTree();
   tree->Draw(">>elist", "z>2.", optionString);
   auto eventList = gDirectory->Get<T>("elist");
   ASSERT_NE(eventList, nullptr);
   eventList->SetDirectory(nullptr);
   delete eventList;

   auto elistUnreg = std::make_unique<T>("elistUnreg", "Unregistered entry/event list");
   elistUnreg->SetDirectory(nullptr);
   ROOT_EXPECT_WARNING_PARTIAL(tree->Draw(">>+elistUnreg", "z>2.", optionString), "TSelectorDraw",
                               "TTree::Draw was asked to append to");
   auto elistPost = gDirectory->Get("elistUnreg");
   EXPECT_NE(elistPost, nullptr);
   EXPECT_NE(elistUnreg.get(), elistPost);
   delete elistPost;
}

TEST(TTreeDraw, TEventList)
{
   TTreeDrawTest<TEventList>();
}

TEST(TTreeDraw, TEntryList)
{
   TTreeDrawTest<TEntryList>();
}

TEST(TTreeDraw, TEntryListArray)
{
   TTreeDrawTest<TEntryListArray>();
}

#ifdef R__USE_IMT
// Check the warning emitted to address ROOT-10972
TEST(TTreePerfStats, WarnWithIMT)
{

   auto fName = "file_ROOT-10972.root";
   TFile f(fName, "RECREATE");
   auto tPtr = MakeTree();
   ROOT::EnableImplicitMT();
   ROOT::TestSupport::CheckDiagsRAII diags{kWarning, "TTreePerfStats::TTreePerfStats",
                                           "Results obtained with ImplicitMT enabled are not reliable."};
   TTreePerfStats("tps", tPtr.get());
   ROOT::DisableImplicitMT();
   gSystem->Unlink(fName);
}
#endif

TEST(TTreeReaderBasic, GetContentSize)
{
   auto tree = MakeTree();

   TTreeReader tr(tree.get());
   ROOT::Internal::TTreeReaderUntypedArray x{tr, "one.x", "double"};
   ROOT::Internal::TTreeReaderUntypedArray y{tr, "two.y", "int"};
   ROOT::Internal::TTreeReaderUntypedValue ny{tr, "two.ny", "unsigned int"};
   ROOT::Internal::TTreeReaderUntypedValue nstr{tr, "str", "std::string"};

   tr.Next();

   EXPECT_EQ(x.GetContentSize(), sizeof(double));
   EXPECT_EQ(y.GetContentSize(), sizeof(int));
   EXPECT_EQ(ny.GetContentSize(), sizeof(unsigned int));
   EXPECT_EQ(nstr.GetContentSize(), sizeof(std::string));
}

TEST(TTreeReaderBasic, TypeErasedReadWithDifferentInMemoryType)
{
   struct DatasetRAII {
      const char *fTreeName{"tree"};
      const char *fFileName{"TypeErasedReadWithDifferentInMemoryType.root"};
      DatasetRAII()
      {
         auto f = std::make_unique<TFile>(fFileName, "recreate");
         auto t = std::make_unique<TTree>(fTreeName, fTreeName);

         TStatistic obj;

         t->Branch("stats", &obj);

         // Fill two entries
         obj.Fill(100);
         t->Fill();

         obj.Fill(200);
         t->Fill();

         f->Write();
      }
      ~DatasetRAII() { std::remove(fFileName); }
   } dataset;

   auto f = std::make_unique<TFile>(dataset.fFileName);
   auto *t = f->Get<TTree>(dataset.fTreeName);

   TTreeReader tr{t};
   // The branch "stats" has in-memory type TStatistic, but we request a TTreeReaderValue that reads it with another
   // (related) type (TObject).
   ROOT::Internal::TTreeReaderUntypedValue stats{tr, "stats", "TObject"};

   // Initialize the TTreeReader, the proxy of the branch, gathering required dictionary information along the way
   // This is just a shortcut for the test, and does not represent a more realistic use case. For example, in RDataFrame
   // the RLoopManager schedules centrally the iteration over entries, and in the case of bulk processing it would
   // already set the TTreeReader to move to the first entry in the bulk. In practice, this would intialize the branch
   // proxies so that the rest of the calls in this test (e.g. GetContentSize, SetAddress, GetDeleter) would make sense.
   tr.Next();

   // Create a memory region where the values contained in branch "stats" will be read
   const auto contentSize = stats.GetContentSize();
   // In this test we size the staging area with the number of entries in the TTree. In more realistic use cases, e.g.
   // in RDataFrame with bulk processing we would use the size of the bulk.
   std::vector<std::byte> stagingArea(t->GetEntries() * contentSize);
   std::vector<void *> branchAddresses(t->GetEntries());
   std::vector<void *> branchAddressesOfAddresses(t->GetEntries());
   // This formulation is *crucial*: we must ensure proper cleanup of the objects read, at the same time we have to
   // give stable addresses by reference, so unique_ptr.get() wouldn't help
   const auto deleter = stats.GetDeleter();
   std::vector<std::unique_ptr<void, std::function<void(void *)>>> objRAIIs(t->GetEntries());

   for (auto idx : {0, 1}) {
      branchAddresses[idx] = stagingArea.data() + idx * contentSize;
      branchAddressesOfAddresses[idx] = &branchAddresses[idx];
      objRAIIs[idx] = std::unique_ptr<void, std::function<void(void *)>>(branchAddresses[idx], deleter);
      // Avoid re-reading the same entry
      if (tr.GetCurrentEntry() != idx)
         tr.SetEntry(idx);
      stats.SetAddress(branchAddresses[idx], branchAddressesOfAddresses[idx]);
      stats.Get();
   }

   // Read back the values as a TStatistic: if we didn't reserve enough space in the staging area we would have
   // half-read objects
   for (auto val : {100., 200.}) {
      unsigned idx = static_cast<unsigned>(val) / 100 - 1;
      auto *retrievedObj = reinterpret_cast<TStatistic *>(stagingArea.data() + idx * contentSize);
      EXPECT_DOUBLE_EQ(retrievedObj->GetMax(), val);
   }
}
