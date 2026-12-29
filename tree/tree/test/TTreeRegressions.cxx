#include "TBranch.h"
#include "TChain.h"
#include "TClonesArray.h"
#include "TH1F.h"
#include "TInterpreter.h"
#include "TLeaf.h"
#include "TLeafObject.h"
#include "TMemFile.h"
#include "TMap.h"
#include "TNamed.h"
#include "TObjString.h"
#include "TParameter.h"
#include "TProcessID.h"
#include "TROOT.h"
#include "TRefArray.h"
#include "TSystem.h"
#include "TTree.h"

#include "gtest/gtest.h"

#include <array>
#include <string>
#include <vector>
#include <memory>

// ROOT-10702
TEST(TTreeRegressions, CompositeTypeWithNameClash)
{
   struct Int {
      int x;
   };
   gInterpreter->Declare("struct Int { int x; };");

   TMemFile f("tree_compositetypewithnameclash.root", "recreate");
   {
      Int i{-1};
      int x = 1;
      TTree t("t", "t");
      const auto toJit = "((TTree*)" + std::to_string(reinterpret_cast<std::size_t>(&t)) + ")->Branch(\"i\", (Int*)" +
                         std::to_string(reinterpret_cast<std::size_t>(&i)) + ");";
      gInterpreter->ProcessLine(toJit.c_str());
      t.Branch("x", &x);
      t.Fill();
      t.Write();
   }

   auto &t = *f.Get<TTree>("t");
   int x = 123;

   const auto ret = t.SetBranchAddress("x", &x);
   EXPECT_EQ(ret, 0);

   t.GetEntry(0);
   EXPECT_EQ(x, 1);

   int ix;
   const auto toJit2 = "((TTree*)" + std::to_string(reinterpret_cast<std::size_t>(&t)) +
                       ")->SetBranchAddress(\"i.x\", (int*)" + std::to_string(reinterpret_cast<std::size_t>(&ix)) +
                       ");";
   gInterpreter->ProcessLine(toJit2.c_str());
   t.GetEntry(0);
   EXPECT_EQ(ix, -1);
}

// ROOT-10942
struct SimpleStruct {
   double a;
   double b;
};

TEST(TTreeRegressions, GetLeafByFullName)
{
   gInterpreter->Declare("struct SimpleStruct { double a; double b; };");
   SimpleStruct c;
   TTree t("t1", "t1");
   t.Branch("c", &c);
   t.Fill();

   EXPECT_TRUE(t.GetLeaf("a") != nullptr);
   EXPECT_TRUE(t.GetLeaf("c.a") != nullptr);
   EXPECT_TRUE(t.GetLeaf("c", "a") != nullptr);
   EXPECT_TRUE(t.GetLeaf(t.GetLeaf("a")->GetFullName()) != nullptr);
}

// Issue #6527
TEST(TTreeRegressions, ChangeFileWithTFileOnStack)
{
   TFile f("ChangeFileWithTFileOnStack.root", "recreate");
   EXPECT_FALSE(f.IsOnHeap());
   TTree t("t", "SetMaxTreeSize(1000)", 99, &f);
   int x;
   auto nentries = 20000;

   t.Branch("x", &x, "x/I");
   t.SetMaxTreeSize(1000);

   for (auto i = 0; i < nentries; i++){
      x = i;
      t.Fill();
   }

   auto cf = t.GetCurrentFile();
   cf->Write();
   cf->Close();

   gSystem->Unlink("ChangeFileWithTFileOnStack.root");
   gSystem->Unlink("ChangeFileWithTFileOnStack_1.root");
   gSystem->Unlink("ChangeFileWithTFileOnStack_2.root");
}

// Issue #6964
TEST(TTreeRegressions, GetLeafAndFriends)
{
   TTree t("t", "t");
   int x = 42;
   std::vector<int> v(1, 42);
   t.Branch("x", &x);
   t.Branch("vec", &v);
   t.Fill();

   TTree t2("t2", "t2");
   t2.Branch("x", &x);
   t2.Branch("vec", &v);
   t2.Fill();

   EXPECT_EQ(t.GetLeaf("asdklj", "x"), nullptr);
   EXPECT_EQ(t.GetLeaf("asdklj", "vec"), nullptr);

   t.AddFriend(&t2);
   EXPECT_EQ(t.GetLeaf("asdklj", "x"), nullptr);
   EXPECT_EQ(t.GetLeaf("asdklj", "vec"), nullptr);
}

// PR #14887
TEST(TTreeRegressions, LeafLongString)
{
   TTree t("t", "t");
   char s[1000];
   memset(s, 'a', 999);
   s[999] = 0;
   t.Branch("s", &s, "s/C");

   s[254] = 0;
   t.Fill();
   s[254] = 'a';
   s[255] = 0;
   t.Fill();
   s[255] = 'a';
   t.Fill();

   s[0] = 0;
   t.GetEntry(0);
   EXPECT_EQ(strlen(s), 254);

   s[0] = 0;
   t.GetEntry(1);
   EXPECT_EQ(strlen(s), 255);

   s[0] = 0;
   t.GetEntry(2);
   EXPECT_EQ(strlen(s), 999);
}

// https://github.com/root-project/root/issues/9319
TEST(TTreeRegressions, PrintClustersRounding)
{
   TMemFile file("tree9319_clusters.root", "RECREATE");
   TTree t("t", "t");
   t.SetAutoFlush(5966);
   int x = 0;
   t.Branch("x", &x);
   for (auto i = 0; i < 10000; ++i) {
      t.Fill();
   }

   testing::internal::CaptureStdout();

   t.Print("clusters");

   const std::string output = testing::internal::GetCapturedStdout();
   #ifdef R__HAS_ZLIB_NG
   // We need this distinction because in some cases, at compression level 1, the heuristics of
   // zlib-ng will opt for not compression the buffer.
   // Here we are interested in clustering anyways
   const auto ref = "******************************************************************************\n"
                    "*Tree    :t         : t                                                      *\n"
                    "*Entries :    10000 : Total =           40973 bytes  File  Size =        120 *\n"
                    "*        :          : Tree compression factor = 199.41                       *\n"
                    "******************************************************************************\n"
                    "Cluster Range #  Entry Start      Last Entry           Size   Number of clusters\n"
                    "0                0                9999                 5966          2\n"
                    "Total number of clusters: 2 \n"; // This was 1 before the fix
   #else
   const auto ref = "******************************************************************************\n"
                    "*Tree    :t         : t                                                      *\n"
                    "*Entries :    10000 : Total =           40973 bytes  File  Size =        202 *\n"
                    "*        :          : Tree compression factor = 118.46                       *\n"
                    "******************************************************************************\n"
                    "Cluster Range #  Entry Start      Last Entry           Size   Number of clusters\n"
                    "0                0                9999                 5966          2\n"
                    "Total number of clusters: 2 \n"; // This was 1 before the fix
   #endif
   EXPECT_EQ(output, ref);
}

// Issue ROOT-9961
TEST(TTreeRegressions, PrintTopOnly)
{
   TTree tree("newtree", "");
   tree.Branch("brancha", 0, "brancha/I");
   tree.Branch("branchb", 0, "branchb/I");

   testing::internal::CaptureStdout();

   tree.Print("toponly");

   const std::string output = testing::internal::GetCapturedStdout();
   const auto ref = "******************************************************************************\n"
                    "*Tree    :newtree   :                                                        *\n"
                    "*Entries :        0 : Total =            1285 bytes  File  Size =          0 *\n"
                    "*        :          : Tree compression factor =   1.00                       *\n"
                    "******************************************************************************\n"
                    "branch: brancha                      0\n"
                    "branch: branchb                      0\n";
   EXPECT_EQ(output, ref);
}

// Issue ROOT-7926
struct Event {
   double x;
   double y;
};
TEST(TTreeRegressions, PrintTopOnlySplit)
{
   gInterpreter->Declare("struct Event { double x; double y; };");
   TTree tree("newtree", "");
   Event ev;
   tree.Branch("ev", &ev); // by default, this calls splitlevel=1
   tree.Fill();

   testing::internal::CaptureStdout();

   tree.Print("toponly");

   const std::string output = testing::internal::GetCapturedStdout();
   const auto ref = "******************************************************************************\n"
                    "*Tree    :newtree   :                                                        *\n"
                    "*Entries :        1 : Total =            2188 bytes  File  Size =          0 *\n"
                    "*        :          : Tree compression factor =   1.00                       *\n"
                    "******************************************************************************\n"
                    "branch: ev                           0\n";
   EXPECT_EQ(output, ref);
}

// https://github.com/root-project/root/issues/12537
TEST(TTreeRegressions, EmptyLeafObject)
{
   TLeafObject tlo;
   EXPECT_EQ(tlo.GetObject(), nullptr);
}

// https://its.cern.ch/jira/browse/ROOT-6741
#define MYSUBCLASS struct MySubClass { int id; double x; };
#define MYCLASS struct MyClass { std::vector<MySubClass> sub; MySubClass *Get(int id) { for (size_t i = 0; i < sub.size(); ++i) if (sub[i].id == id) return &sub[i]; return nullptr; } };
MYSUBCLASS
MYCLASS

TEST(TTreeRegressions, TTreeFormulaMemberIndex)
{
   gInterpreter->Declare(_R_QUOTEVAL_(MYSUBCLASS));
   gInterpreter->Declare(_R_QUOTEVAL_(MYCLASS));

   TTree tree("tree", "tree");
   MyClass mc;
   tree.Branch("mc", &mc);

   MySubClass s;
   s.id = 1;
   s.x = 1.11;
   mc.sub.push_back(s);
   s.id = 23;
   s.x = 2.22;
   mc.sub.push_back(s);
   s.id = -2;
   s.x = 3.33;
   mc.sub.push_back(s);
   tree.Fill();

   Long64_t n1 = tree.Draw("mc.Get(1)->x >> h1", "");
   ASSERT_EQ(n1, 1);
   auto h1 = gROOT->Get<TH1F>("h1");
   ASSERT_FLOAT_EQ(mc.Get(1)->x, h1->GetMean());
   delete h1;

   Long64_t n2 = tree.Draw("mc.Get(23)->x >> h2", "");
   ASSERT_EQ(n2, 1);
   auto h2 = gROOT->Get<TH1F>("h2");
   ASSERT_FLOAT_EQ(mc.Get(23)->x, h2->GetMean());
   delete h2;

   Long64_t n3 = tree.Draw("mc.Get(-2)->x >> h3", "");
   ASSERT_EQ(n3, 1);
   auto h3 = gROOT->Get<TH1F>("h3");
   ASSERT_FLOAT_EQ(mc.Get(-2)->x, h3->GetMean());
   delete h3;
}

// https://its.cern.ch/jira/browse/ROOT-5567
TEST(TTreeRegressions, FindBranchBrackets)
{
   TTree t("t", "");
   UShort_t branch[3];
   t.Branch("branch[3]", branch);
   EXPECT_NE(t.FindBranch("branch[3]"), nullptr);
   EXPECT_EQ(t.FindBranch("branch[3]"), t.GetBranch("branch[3]"));
}

// see https://root-forum.cern.ch/t/bug-or-feature-in-ttree-draw/62862
// Due to a poor binning choice in THLimitsFinder, the histogram didn't contain
// all values.
TEST(TTreeRegressions, DrawAutoBinning)
{
   TTree t;
   Float_t x;
   t.Branch("x", &x);
   x = -999;
   t.Fill();
   x = 0;
   t.Fill();
   t.Draw("x");
   auto h = (TH1 *)gROOT->FindObject("htemp");
   ASSERT_NE(h, nullptr);
   EXPECT_EQ(h->GetEntries(), h->GetEffectiveEntries());
   delete h;
   delete gROOT->FindObject("c1");
}

// Regressions for https://github.com/root-project/root/issues/22652
struct RegressionGH22652 : public ::testing::Test {

   constexpr static auto fMainTreeName{"main"};
   constexpr static auto fFriendTreeName{"friend"};
   constexpr static auto fMainTreeFileName{"main_global.root"};
   constexpr static auto fNFiles{3};
   constexpr static auto fNEntriesPerFile{100};
   // file 0: w in [4,5)   file 1: w in [0,1)   file 2: w in [9,10)
   constexpr static std::array<double, 3> fLowerBounds{4.0, 0.0, 9.0};
   constexpr static std::array<const char *, 3> fMainChainFileNames{"main_1.root", "main_2.root", "main_3.root"};
   constexpr static std::array<const char *, 3> fFriendChainFileNames{"friend_1.root", "friend_2.root",
                                                                      "friend_3.root"};

   constexpr static auto fNShortFiles{6};
   constexpr static auto fNEntriesPerShortFile{50};
   constexpr static std::array<const char *, 6> fShortFriendChainFileNames{
      "short_friend_1.root", "short_friend_2.root", "short_friend_3.root",
      "short_friend_4.root", "short_friend_5.root", "short_friend_6.root"};
   // We set the minimum value in the second file to check that the branch address is updated by TChain::GetMinimum
   constexpr static std::array<double, 6> fShortFriendChainValues{10, 0, 30, 40, 50, 60};

   constexpr static std::array<const char *, 3> fMainAlternatingChainFileNames{
      "main_alternating_1.root", "main_alternating_2.root", "main_alternating_3.root"};
   constexpr static std::array<const char *, 3> fFriendAlternatingChainFileNames{
      "friend_alternating_1.root", "friend_alternating_2.root", "friend_alternating_3.root"};

   constexpr static std::array<const char *, 2> fMainChainDifferentEntryLayout{"main_different_entry_layout_1.root",
                                                                               "main_different_entry_layout_2.root"};

   constexpr static std::array<const char *, 10> fFriendChainDifferentEntryLayout{
      "friend_different_entry_layout_01.root", "friend_different_entry_layout_02.root",
      "friend_different_entry_layout_03.root", "friend_different_entry_layout_04.root",
      "friend_different_entry_layout_05.root", "friend_different_entry_layout_06.root",
      "friend_different_entry_layout_07.root", "friend_different_entry_layout_08.root",
      "friend_different_entry_layout_09.root", "friend_different_entry_layout_10.root"};

   static void SetUpTestSuite()
   {
      {
         // Main TTree with cumulated number of entries
         auto fd = std::make_unique<TFile>(fMainTreeFileName, "RECREATE");
         auto td = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         double x{};
         td->Branch("x", &x);
         for ([[maybe_unused]] const auto &_ : fMainChainFileNames)
            for (int i = 0; i < fNEntriesPerFile; ++i)
               td->Fill();
         fd->Write();
      }

      for (int i = 0; i < fNFiles; i++) {
         // Trees for the main chain
         {
            auto fd = std::make_unique<TFile>(fMainChainFileNames[i], "RECREATE");
            auto td = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
            double x{};
            td->Branch("x", &x);
            for (int j = 0; j < fNEntriesPerFile; j++) {
               // x in [-0.5, 0.495]
               x = j * 0.01 - 0.5;
               td->Fill();
            }
            fd->Write();
         }

         // Trees for the friend chain
         {
            auto ff = std::make_unique<TFile>(fFriendChainFileNames[i], "RECREATE");
            auto tf = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
            double w{};
            tf->Branch("w", &w);
            for (int j = 0; j < fNEntriesPerFile; j++) {
               // w in [fLowerBounds[i], fLowerBounds[i] + 1)
               w = fLowerBounds[i] + j * (1.0 / fNEntriesPerFile);
               tf->Fill();
            }
            ff->Write();
         }
      }

      // A second friend chain with the total number of entries but twice as many files (half of the entries per file)
      for (auto i = 0; i < fNShortFiles; i++) {
         auto fd = std::make_unique<TFile>(fShortFriendChainFileNames[i], "RECREATE");
         auto td = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
         double w{};
         td->Branch("w", &w);
         for (int j = 0; j < fNEntriesPerShortFile; j++) {
            w = fShortFriendChainValues[i];
            td->Fill();
         }
         fd->Write();
      }

      // Alternating branch in main and friend trees
      // Main chain
      {
         auto f = std::make_unique<TFile>(fMainAlternatingChainFileNames[0], "RECREATE");
         auto t = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         double w{};
         t->Branch("w", &w);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            // w in [fLowerBounds[i], fLowerBounds[i] + 1)
            w = fLowerBounds[0] + j * (1.0 / fNEntriesPerFile);
            t->Fill();
         }
         f->Write();
      }
      {
         auto f = std::make_unique<TFile>(fMainAlternatingChainFileNames[1], "RECREATE");
         auto t = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            t->Fill();
         }
         f->Write();
      }
      {
         auto f = std::make_unique<TFile>(fMainAlternatingChainFileNames[2], "RECREATE");
         auto t = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         double w{};
         t->Branch("w", &w);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            // w in [fLowerBounds[i], fLowerBounds[i] + 1)
            w = fLowerBounds[2] + j * (1.0 / fNEntriesPerFile);
            t->Fill();
         }
         f->Write();
      }

      // Friend chain
      {
         auto f = std::make_unique<TFile>(fFriendAlternatingChainFileNames[0], "RECREATE");
         auto t = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            t->Fill();
         }
         f->Write();
      }
      {
         auto f = std::make_unique<TFile>(fFriendAlternatingChainFileNames[1], "RECREATE");
         auto t = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
         double w{};
         t->Branch("w", &w);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            // w in [fLowerBounds[i], fLowerBounds[i] + 1)
            w = fLowerBounds[1] + j * (1.0 / fNEntriesPerFile);
            // Inject max value in this file to exercise the logic with GetMaximum
            if (j == (fNEntriesPerFile - 1))
               w = 150;
            t->Fill();
         }
         f->Write();
      }
      {
         auto f = std::make_unique<TFile>(fFriendAlternatingChainFileNames[2], "RECREATE");
         auto t = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
         for (int j = 0; j < fNEntriesPerFile; j++) {
            t->Fill();
         }
         f->Write();
      }

      // Alternating branch to process between main and friend chain, but the
      // friend chain has a different entries layout than the main one
      constexpr auto nEntriesMainDifferentLayout{10};
      constexpr auto nEntriesFriendDifferentLayout{2};
      {
         auto f = std::make_unique<TFile>(fMainChainDifferentEntryLayout[0], "RECREATE");
         auto t = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         double w{};
         t->Branch("w", &w);
         for (int j = 0; j < nEntriesMainDifferentLayout; j++) {
            w = -1 * j;
            t->Fill();
         }
         f->Write();
      }
      {
         auto f = std::make_unique<TFile>(fMainChainDifferentEntryLayout[1], "RECREATE");
         auto t = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         for (int j = 0; j < nEntriesMainDifferentLayout; j++) {
            t->Fill();
         }
         f->Write();
      }

      {
         for (auto i = 0; i < 5; i++) {
            auto f = std::make_unique<TFile>(fFriendChainDifferentEntryLayout[i], "RECREATE");
            auto t = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
            for (int j = 0; j < nEntriesFriendDifferentLayout; j++) {
               t->Fill();
            }
            f->Write();
         }

         for (auto i = 5; i < 10; i++) {
            auto f = std::make_unique<TFile>(fFriendChainDifferentEntryLayout[i], "RECREATE");
            auto t = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
            double w{};
            t->Branch("w", &w);
            for (int j = 0; j < nEntriesFriendDifferentLayout; j++) {
               w = i * j;
               t->Fill();
            }
            f->Write();
         }
      }
   }

   static void TearDownTestSuite()
   {
      std::remove(fMainTreeFileName);

      for (const auto &f : fMainChainFileNames)
         std::remove(f);

      for (const auto &f : fFriendChainFileNames)
         std::remove(f);

      for (const auto &f : fMainAlternatingChainFileNames)
         std::remove(f);

      for (const auto &f : fFriendAlternatingChainFileNames)
         std::remove(f);

      for (const auto &f : fMainChainDifferentEntryLayout)
         std::remove(f);

      for (const auto &f : fFriendChainDifferentEntryLayout)
         std::remove(f);
   }
};

TEST_F(RegressionGH22652, RunMainTChain)
{
   // Main is a TChain, friend is a TChain, entries are aligned
   auto m = std::make_unique<TChain>(fMainTreeName);
   for (const auto &fn : fMainChainFileNames)
      m->Add(fn);

   auto fc = std::make_unique<TChain>(fFriendTreeName);
   for (const auto &fn : fFriendChainFileNames)
      fc->Add(fn);

   m->AddFriend(fc.get());

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), 0.0);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 9.99);
}

TEST_F(RegressionGH22652, RunMainTTree)
{
   // Main is a TTree, friend is a TChain, entries are aligned

   auto fm = std::make_unique<TFile>(fMainTreeFileName);
   std::unique_ptr<TTree> m{fm->Get<TTree>(fMainTreeName)};

   auto fc = std::make_unique<TChain>(fFriendTreeName);
   for (const auto &fn : fFriendChainFileNames)
      fc->Add(fn);

   m->AddFriend(fc.get());

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), 0.0);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 9.99);
}

TEST_F(RegressionGH22652, TChainFriendWithShorterFiles)
{
   // Main is a TChain, friend is a TChain, total number of entries is the same
   // but the friend TChain has double the number of files and half the entries
   // per file. This exercises in particular the correct updating of the branch
   // addresses of the friend TChain when it switches to another file even though
   // the main TChain is still traversing the same file.
   auto m = std::make_unique<TChain>(fMainTreeName);
   for (const auto &fn : fMainChainFileNames)
      m->Add(fn);

   auto fc = std::make_unique<TChain>(fFriendTreeName);
   for (const auto &fn : fShortFriendChainFileNames)
      fc->Add(fn);

   m->AddFriend(fc.get());

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), 0.0);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 60.0);
}

TEST_F(RegressionGH22652, BranchAlternatingInMainAndFriendTChain)
{
   // Main TChain and friend TChain, same number of files, same number of entries per file, aligned.
   // The branch to be processed, "w", is found alternating in trees of the main and the friend one:
   // main file 0 has w, friend file 1 does not have w
   // main file 1 does not have w, friend file 1 has w
   // main file 2 has w, friend file 2 does not have w
   // GetMinimum, GetMaximum should be able to detect the presence of branch "w"
   // in the second file and connect to it to get the missing values from the
   // tree of the main chain
   auto m = std::make_unique<TChain>(fMainTreeName);
   for (const auto &fn : fMainAlternatingChainFileNames)
      m->Add(fn);

   auto fc = std::make_unique<TChain>(fFriendTreeName);
   for (const auto &fn : fFriendAlternatingChainFileNames)
      fc->Add(fn);

   m->AddFriend(fc.get());

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), 0.0);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 150.0);
}

TEST_F(RegressionGH22652, BranchMissingInSecondFileOfChain)
{
   // Main TChain with three files:
   // main file 0 has w
   // main file 1 does not have w
   // main file 2 has w
   // GetMinimum, GetMaximum should be able to compute their values skipping
   // the trees where the branch is not present

   auto m = std::make_unique<TChain>(fMainTreeName);
   for (const auto &fn : fMainAlternatingChainFileNames)
      m->Add(fn);

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), 4.0);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 9.99);
}

TEST_F(RegressionGH22652, AlternatingBranchWithDifferentEntryLayoutInMainAndFriend)
{

   // Main TChain has two files. Each file has 10 entries. File 1 has branch "w", File 2 does not have it
   // Friend TChain has 10 files. Each files has 2 entries.
   // Main and friend are "aligned" such that for each file of main there are 5 corresponding files of friend
   // The first five files of friend do not have branch "w", so that GetMinimum/Maximum should get the values of "w"
   // from the main chain The second five files of friend have branch "w", so that GetMinimum/GetMaximum should get the
   // values of "w" from the friend chain GetMinimum/Maximum should detect that while we are in the entries of the
   // second file of the main chain, we may be jumping to another file in the friend chain

   auto m = std::make_unique<TChain>(fMainTreeName);
   for (const auto &fn : fMainChainDifferentEntryLayout)
      m->Add(fn);
   auto fc = std::make_unique<TChain>(fFriendTreeName);
   for (const auto &fn : fFriendChainDifferentEntryLayout)
      fc->Add(fn);

   m->AddFriend(fc.get());

   EXPECT_DOUBLE_EQ(m->GetMinimum("w"), -9.);
   EXPECT_DOUBLE_EQ(m->GetMaximum("w"), 9.);
}

// Regression tests for https://github.com/root-project/root/issues/23569
struct RegressionGH23569 : public ::testing::Test {
   using target_br_type = int;
   TClass *fClass{nullptr}; // POD type, no TClass
   EDataType fDataType{TDataType::GetType(typeid(target_br_type))};
   static constexpr auto fMainTreeName{"main"};
   static constexpr auto fMainFileName{"regression_gh_23569_main.root"};
   static constexpr auto fFriendTreeName{"friend"};
   static constexpr auto fFriendFileName{"regression_gh_23569_friend.root"};
   static constexpr auto fBranchName{"x"};
   static constexpr auto fMainTreeBranchValue{84};
   static constexpr auto fFriendTreeBranchValue{42};

   static void SetUpTestSuite()
   {
      {
         int x = fMainTreeBranchValue;
         auto f = std::make_unique<TFile>(fMainFileName, "recreate");
         auto tree = std::make_unique<TTree>(fMainTreeName, fMainTreeName);
         tree->Branch(fBranchName, &x);
         tree->Fill();
         f->Write();
      }
      {
         int x = fFriendTreeBranchValue;
         auto f = std::make_unique<TFile>(fFriendFileName, "recreate");
         auto tree = std::make_unique<TTree>(fFriendTreeName, fFriendTreeName);
         tree->Branch(fBranchName, &x);
         tree->Fill();
         f->Write();
      }
   }

   static void TearDownTestSuite()
   {
      std::remove(fMainFileName);
      std::remove(fFriendFileName);
   }

   void Check(TTree &tree)
   {
      target_br_type val{-999};
      void *addr{&val};
      auto targetBranchName = std::string(fFriendTreeName) + "." + std::string(fBranchName);
      tree.SetBranchAddress(targetBranchName.c_str(), addr, /*branchPtr*/ nullptr, fClass, fDataType, /*isPtr*/ false);
      tree.GetEntry(0);
      EXPECT_EQ(val, fFriendTreeBranchValue);
   }
};

TEST_F(RegressionGH23569, TTreeTTree)
{
   auto fmain = std::make_unique<TFile>(fMainFileName);
   auto tmain = fmain->Get<TTree>(fMainTreeName);
   auto ffriend = std::make_unique<TFile>(fFriendFileName);
   auto tfriend = ffriend->Get<TTree>(fFriendTreeName);

   tmain->AddFriend(tfriend);

   Check(*tmain);
}

TEST_F(RegressionGH23569, TTreeTChain)
{
   auto fmain = std::make_unique<TFile>(fMainFileName);
   auto tmain = fmain->Get<TTree>(fMainTreeName);
   auto tfriend = std::make_unique<TChain>(fFriendTreeName);
   tfriend->Add(fFriendFileName);

   tmain->AddFriend(tfriend.get());

   Check(*tmain);
}

TEST_F(RegressionGH23569, TChainTTree)
{
   auto tmain = std::make_unique<TChain>(fMainTreeName);
   tmain->Add(fMainFileName);
   auto ffriend = std::make_unique<TFile>(fFriendFileName);
   auto tfriend = ffriend->Get<TTree>(fFriendTreeName);

   tmain->AddFriend(tfriend);

   Check(*tmain);
}

TEST_F(RegressionGH23569, TChainTChain)
{
   auto tmain = std::make_unique<TChain>(fMainTreeName);
   tmain->Add(fMainFileName);
   auto tfriend = std::make_unique<TChain>(fFriendTreeName);
   tfriend->Add(fFriendFileName);

   tmain->AddFriend(tfriend.get());

   Check(*tmain);
}

// https://its.cern.ch/jira/browse/ROOT-3594
// TRefArray::At must query the TRefTable (loading the referenced branch for
// the current entry) before looking up the TProcessID, like TRef::GetObject
// does; otherwise it returns a stale object from a previously read entry.
TEST(TTreeRegressions, TRefArrayReadsCurrentEntry)
{
   TMemFile f("tree_trefarraycurrententry.root", "recreate");
   {
      TTree t("t", "t");
      t.BranchRef();
      auto *hits = new TClonesArray("TNamed");
      auto *refs = new TRefArray;
      t.Branch("hits", &hits);
      t.Branch("refs", &refs);
      for (int ev = 0; ev < 2; ++ev) {
         const auto objcount = TProcessID::GetObjectCount();
         hits->Clear();
         refs->Clear();
         for (int i = 0; i < 2; ++i) {
            auto *h = new ((*hits)[i]) TNamed(TString::Format("ev%d_hit%d", ev, i).Data(), "");
            refs->Add(h);
         }
         t.Fill();
         TProcessID::SetObjectCount(objcount);
      }
      t.Write();
      delete hits;
      delete refs;
   }

   auto &t = *f.Get<TTree>("t");
   TClonesArray *hits = nullptr;
   TRefArray *refs = nullptr;
   t.SetBranchAddress("hits", &hits);
   t.SetBranchAddress("refs", &refs);

   // Fully load entry 0: its hits get registered in the TProcessID.
   t.GetEntry(0);
   ASSERT_NE(refs->At(0), nullptr);
   EXPECT_STREQ(refs->At(0)->GetName(), "ev0_hit0");

   // Emulate TTree::Draw: move to entry 1 but only read the refs branch. The
   // TRefTable must load the hits branch for entry 1 when dereferencing.
   t.LoadTree(1);
   t.GetBranch("refs")->GetEntry(1);
   ASSERT_NE(refs->At(0), nullptr);
   EXPECT_STREQ(refs->At(0)->GetName(), "ev1_hit0");
   ASSERT_NE(refs->At(1), nullptr);
   EXPECT_STREQ(refs->At(1)->GetName(), "ev1_hit1");
}

// https://its.cern.ch/jira/browse/ROOT-10990
TEST(TTreeRegressions, TMapReadReplacesContent)
{
   TMemFile f("tree_tmapreadreplacescontent.root", "recreate");
   {
      TTree t("t", "t");
      TObjString key("prop");
      TObjString value("value");
      TParameter<int> par("par", 4);
      TMap map;
      auto *mapPtr = &map;
      t.Branch("map", &mapPtr);

      map.Add(&key, &value);
      t.Fill();
      map.Remove(&key);
      map.Add(&key, &par);
      t.Fill();
      map.Clear();
      t.Fill();
      t.Write();
   }

   auto &t = *f.Get<TTree>("t");
   TMap *map = nullptr;
   t.SetBranchAddress("map", &map);

   t.GetEntry(0);
   ASSERT_EQ(map->GetSize(), 1);
   auto *str = dynamic_cast<TObjString *>(map->GetValue("prop"));
   ASSERT_NE(str, nullptr);
   EXPECT_STREQ(str->GetName(), "value");

   t.GetEntry(1);
   ASSERT_EQ(map->GetSize(), 1);
   auto *par = dynamic_cast<TParameter<int> *>(map->GetValue("prop"));
   ASSERT_NE(par, nullptr);
   EXPECT_EQ(par->GetVal(), 4);

   t.GetEntry(2);
   ASSERT_EQ(map->GetSize(), 0);

}

// Covers GitHub issue #24145
TEST(TTreeRegressions, FastCloneLeafCStringTruncationGH24145)
{
   constexpr auto shortFile{"test_ttree_leafc_short_gh24145.root"};
   constexpr auto longFile{"test_ttree_leafc_long_gh24145.root"};
   constexpr auto mergedFile{"test_ttree_leafc_merged_gh24145.root"};
   struct FileGuard {
      ~FileGuard()
      {
         std::remove("test_ttree_leafc_short_gh24145.root");
         std::remove("test_ttree_leafc_long_gh24145.root");
         std::remove("test_ttree_leafc_merged_gh24145.root");
      }
   } _;

   auto writeTree = [](const char *fname, const char *val) {
      auto file = std::unique_ptr<TFile>(TFile::Open(fname, "RECREATE"));
      TTree t("t", "t");
      char s[16]{};
      std::strncpy(s, val, sizeof(s) - 1);
      t.Branch("s", s, "s/C");
      t.Fill();
      t.Write();
      file->Close();
   };

   writeTree(shortFile, "ab");
   writeTree(longFile, "0123456789");

   {
      TChain chain("t");
      chain.Add(shortFile);
      chain.Add(longFile);
      auto out = std::unique_ptr<TFile>(TFile::Open(mergedFile, "RECREATE"));
      auto *cloned = chain.CloneTree(-1, "fast");
      ASSERT_NE(cloned, nullptr);
      cloned->Write();
      out->Close();
   }

   auto file = std::unique_ptr<TFile>(TFile::Open(mergedFile));
   auto *tree = file->Get<TTree>("t");
   ASSERT_NE(tree, nullptr);

   auto *leaf = tree->GetLeaf("s");
   ASSERT_NE(leaf, nullptr);
   EXPECT_GE(leaf->GetLen(), 11);

   char s[16]{};
   tree->SetBranchAddress("s", s);
   ASSERT_EQ(tree->GetEntries(), 2);
   tree->GetEntry(0);
   EXPECT_STREQ(s, "ab");
   tree->GetEntry(1);
   EXPECT_STREQ(s, "0123456789");
}

// Widening the leaf must also grow the buffer that the leaf allocated for itself.
TEST(TTreeRegressions, FastCloneLeafCOwnedBufferGH24145)
{
   const std::string longString(5000, 'x');
   TMemFile file("mem_gh24145.root", "RECREATE");
   auto makeTree = [](const char *name, std::string value) {
      auto tree = std::make_unique<TTree>(name, name);
      tree->Branch("s", value.data(), "s/C");
      tree->Fill();
      tree->FlushBaskets();
      tree->ResetBranchAddresses();
      return tree;
   };
   auto shortTree = makeTree("short", "ab");
   auto longTree = makeTree("long", longString);

   std::unique_ptr<TTree> cloned{shortTree->CloneTree(-1, "fast")};
   ASSERT_NE(cloned, nullptr);
   cloned->ResetBranchAddresses();
   cloned->GetEntry(0); // allocates the buffer for the short string
   ASSERT_GT(cloned->CopyEntries(longTree.get(), -1, "fast"), 0);

   ASSERT_EQ(cloned->GetEntries(), 2);
   cloned->GetEntry(1);
   EXPECT_EQ(static_cast<const char *>(cloned->GetLeaf("s")->GetValuePointer()), longString);
}
