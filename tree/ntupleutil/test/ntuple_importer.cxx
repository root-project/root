#include <ROOT/RNTupleImporter.hxx>

#include <TFile.h>
#include <TTree.h>
#include <TChain.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "CustomStructUtil.hxx"
#include "ntupleutil_test.hxx"

#include "gmock/gmock.h"

using ROOT::RNTupleReader;
using ROOT::Experimental::RNTupleImporter;

TEST(RNTupleImporter, Empty)
{
   FileRaii fileGuard("test_ntuple_importer_empty.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   EXPECT_THROW(importer->Import(), ROOT::RException);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(0U, reader->GetNEntries());
   EXPECT_THROW(importer->Import(), ROOT::RException);
}

TEST(RNTupleImporter, CreateInDirectory)
{
   FileRaii fileGuard("test_ntuple_importer_create_in_directory.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      TDirectory *dir = file->mkdir("dir1");
      ASSERT_NE(dir, nullptr);
      file->cd("dir1");
      auto tree = std::make_unique<TTree>("tree", "");
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "dir1/tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   EXPECT_THROW(importer->Import(), ROOT::RException);
   importer->SetNTupleName("dir2/ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("dir2/ntuple", fileGuard.GetPath());
   EXPECT_EQ(0U, reader->GetNEntries());
   EXPECT_THROW(importer->Import(), ROOT::RException);
}

TEST(RNTupleImporter, CreateFromTree)
{
   FileRaii fileGuard("test_ntuple_importer_empty.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      tree->Write();
   }

   std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str()));
   auto tree = file->Get<TTree>("tree");

   auto importer = RNTupleImporter::Create(tree, fileGuard.GetPath());
   importer->SetIsQuiet(true);
   EXPECT_THROW(importer->Import(), ROOT::RException);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(0U, reader->GetNEntries());
   EXPECT_THROW(importer->Import(), ROOT::RException);
}

TEST(RNTupleImporter, CreateFromChain)
{
   FileRaii treeFileGuard("test_ntuple_create_from_chain_1.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(treeFileGuard.GetPath().c_str(), "RECREATE"));

      auto tree1 = std::make_unique<TTree>("tree1", "");
      Int_t a = 42;
      tree1->Branch("a", &a);
      tree1->Fill();
      tree1->Write();

      auto tree2 = std::make_unique<TTree>("tree2", "");
      a = 43;
      tree2->Branch("a", &a);
      tree2->Fill();
      tree2->Write();
   }

   FileRaii chainFileGuard("test_ntuple_create_from_chain_2.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(chainFileGuard.GetPath().c_str(), "RECREATE"));

      TChain namedChain("tree");
      namedChain.Add((treeFileGuard.GetPath() + "?#tree1").c_str());
      namedChain.Add((treeFileGuard.GetPath() + "?#tree2").c_str());
      namedChain.Write();
   }

   std::unique_ptr<TFile> file(TFile::Open(chainFileGuard.GetPath().c_str()));
   auto namedChain = file->Get<TChain>("tree");

   auto importer1 = RNTupleImporter::Create(namedChain, chainFileGuard.GetPath());
   importer1->SetIsQuiet(true);
   EXPECT_THROW(importer1->Import(), ROOT::RException);
   importer1->SetNTupleName("ntuple");
   importer1->Import();

   auto reader1 = RNTupleReader::Open("ntuple", chainFileGuard.GetPath());
   auto viewA = reader1->GetView<std::int32_t>("a");

   EXPECT_EQ(2U, reader1->GetNEntries());
   EXPECT_EQ(42, viewA(0));
   EXPECT_EQ(43, viewA(1));

   EXPECT_THROW(importer1->Import(), ROOT::RException);

   TChain unnamedChain;
   unnamedChain.Add((treeFileGuard.GetPath() + "?#tree1").c_str());
   unnamedChain.Add((treeFileGuard.GetPath() + "?#tree2").c_str());

   auto importer2 = RNTupleImporter::Create(&unnamedChain, chainFileGuard.GetPath());
   importer2->SetIsQuiet(true);
   importer2->Import();

   // Without explicitly setting the name of the imported chain, we expect it to be equal to the name of the first tree
   // in the chain.
   std::unique_ptr<RNTupleReader> reader2;
   EXPECT_NO_THROW(reader2 = RNTupleReader::Open("tree1", chainFileGuard.GetPath()));
   EXPECT_EQ(2U, reader2->GetNEntries());
}

TEST(RNTupleImporter, Simple)
{
   FileRaii fileGuard("test_ntuple_importer_simple.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      bool myBool = true;
      Char_t myInt8 = -8;
      UChar_t myUInt8 = 8;
      Short_t myInt16 = -16;
      UShort_t myUInt16 = 16;
      Int_t myInt32 = -32;
      UInt_t myUInt32 = 32;
      Long64_t myInt64 = -64;
      ULong64_t myUInt64 = 64;
      Float_t myFloat = 32.0;
      Double_t myDouble = 64.0;
      // TODO(jblomer): Float16_t, Double32_t
      tree->Branch("myBool", &myBool);
      tree->Branch("myInt8", &myInt8);
      tree->Branch("myUInt8", &myUInt8);
      tree->Branch("myInt16", &myInt16);
      tree->Branch("myUInt16", &myUInt16);
      tree->Branch("myInt32", &myInt32);
      tree->Branch("myUInt32", &myUInt32);
      tree->Branch("myInt64", &myInt64);
      tree->Branch("myUInt64", &myUInt64);
      tree->Branch("myFloat", &myFloat);
      tree->Branch("myDouble", &myDouble);
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   reader->LoadEntry(0);
   EXPECT_TRUE(*reader->GetModel().GetDefaultEntry().GetPtr<bool>("myBool"));
   EXPECT_EQ(-8, *reader->GetModel().GetDefaultEntry().GetPtr<char>("myInt8"));
   EXPECT_EQ(8U, *reader->GetModel().GetDefaultEntry().GetPtr<std::uint8_t>("myUInt8"));
   EXPECT_EQ(-16, *reader->GetModel().GetDefaultEntry().GetPtr<std::int16_t>("myInt16"));
   EXPECT_EQ(16U, *reader->GetModel().GetDefaultEntry().GetPtr<std::uint16_t>("myUInt16"));
   EXPECT_EQ(-32, *reader->GetModel().GetDefaultEntry().GetPtr<std::int32_t>("myInt32"));
   EXPECT_EQ(32U, *reader->GetModel().GetDefaultEntry().GetPtr<std::uint32_t>("myUInt32"));
   EXPECT_EQ(-64, *reader->GetModel().GetDefaultEntry().GetPtr<std::int64_t>("myInt64"));
   EXPECT_EQ(64U, *reader->GetModel().GetDefaultEntry().GetPtr<std::uint64_t>("myUInt64"));
   EXPECT_FLOAT_EQ(64.0, *reader->GetModel().GetDefaultEntry().GetPtr<double>("myDouble"));
   EXPECT_FLOAT_EQ(32.0, *reader->GetModel().GetDefaultEntry().GetPtr<float>("myFloat"));
}

TEST(RNTupleImporter, FieldName)
{
   FileRaii fileGuard("test_ntuple_importer_field_name.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t a = 42;
      // For single-leaf branches, use branch name, not leaf name
      tree->Branch("a", &a, "b/I");
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   reader->LoadEntry(0);
   EXPECT_EQ(42, *reader->GetModel().GetDefaultEntry().GetPtr<std::int32_t>("a"));
}

TEST(RNTupleImporter, ConvertDotsInBranchNames)
{
   FileRaii fileGuard("test_ntuple_importer_field_name.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t a = 42;
      Int_t muons_length = 1;
      float muon_pt[1] = {3.14};
      tree->Branch("a.a", &a);
      tree->Branch("muon.length", &muons_length);
      tree->Branch("muon.pt", muon_pt, "muon.pt[muon.length]");
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");

   EXPECT_THROW(importer->Import(), ROOT::RException);

   importer->SetConvertDotsInBranchNames(true);
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   reader->LoadEntry(0);
   EXPECT_EQ(42, *reader->GetModel().GetDefaultEntry().GetPtr<std::int32_t>("a_a"));

   auto viewMuon = reader->GetCollectionView("_collection0");
   auto viewMuonPt = viewMuon.GetView<float>("_0.muon_pt");
   EXPECT_EQ(1, viewMuon(0));
   EXPECT_FLOAT_EQ(3.14, viewMuonPt(0));
}

TEST(RNTupleImporter, FieldModifier)
{
   using ROOT::ENTupleColumnType;
   using ROOT::RFieldBase;

   FileRaii fileGuard("test_ntuple_importer_column_modifier.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      float a = 1.0;
      float b = 2.0;
      tree->Branch("a", &a);
      tree->Branch("b", &b);
      tree->Fill();
      tree->Write();
   }

   auto fnLowPrecisionFloatModifier = [](RFieldBase &field) {
      if (field.GetFieldName() == "a")
         field.SetColumnRepresentatives({{ENTupleColumnType::kReal16}});
   };

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->SetFieldModifier(fnLowPrecisionFloatModifier);
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   reader->LoadEntry(0);
   EXPECT_FLOAT_EQ(1.0, *reader->GetModel().GetDefaultEntry().GetPtr<float>("a"));
   EXPECT_FLOAT_EQ(2.0, *reader->GetModel().GetDefaultEntry().GetPtr<float>("b"));

   EXPECT_EQ(RFieldBase::ColumnRepresentation_t{ENTupleColumnType::kReal16},
             reader->GetModel().GetConstField("a").GetColumnRepresentatives()[0]);
   EXPECT_EQ(RFieldBase::ColumnRepresentation_t{ENTupleColumnType::kSplitReal32},
             reader->GetModel().GetConstField("b").GetColumnRepresentatives()[0]);
}

TEST(RNTupleImporter, CString)
{
   FileRaii fileGuard("test_ntuple_importer_cstring.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      const char *myString = "R";
      tree->Branch("myString", const_cast<char *>(myString), "myString/C");
      tree->Fill();
      myString = "";
      tree->SetBranchAddress("myString", const_cast<char *>(myString));
      tree->Fill();
      myString = "ROOT RNTuple";
      tree->SetBranchAddress("myString", const_cast<char *>(myString));
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(3U, reader->GetNEntries());
   reader->LoadEntry(0);
   EXPECT_EQ(std::string("R"), *reader->GetModel().GetDefaultEntry().GetPtr<std::string>("myString"));
   reader->LoadEntry(1);
   EXPECT_EQ(std::string(""), *reader->GetModel().GetDefaultEntry().GetPtr<std::string>("myString"));
   reader->LoadEntry(2);
   EXPECT_EQ(std::string("ROOT RNTuple"), *reader->GetModel().GetDefaultEntry().GetPtr<std::string>("myString"));
}

TEST(RNTupleImporter, Leaflist)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Int_t a = 1;
         Int_t b = 2;
      } leafList;
      tree->Branch("branch", &leafList, "a/I:b/I");
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   // Field "branch" is an anonymous record, we cannot go through the default model here
   auto viewA = reader->GetView<std::int32_t>("branch.a");
   auto viewB = reader->GetView<std::int32_t>("branch.b");
   EXPECT_EQ(1, viewA(0));
   EXPECT_EQ(2, viewB(0));
}

TEST(RNTupleImporter, FixedSizeArray)
{
   FileRaii fileGuard("test_ntuple_importer_fixed_size_array.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t a[1] = {42};
      Int_t b[2] = {1, 2};
      char c[4] = {'R', 'O', 'O', 'T'};
      tree->Branch("a", a, "a[1]/I");
      tree->Branch("b", b, "b[2]/I");
      tree->Branch("c", c, "c[4]/B");
      struct {
         Int_t a = 1;
         Int_t b[2] = {2, 3};
         Int_t c = 4;
      } leafList;
      tree->Branch("branch", &leafList, "a/I:b[2]/I:c/I");
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   auto viewA = reader->GetView<std::int32_t>("a");
   auto viewB = reader->GetView<std::array<std::int32_t, 2>>("b");
   auto viewC = reader->GetView<std::array<char, 4>>("c");
   EXPECT_EQ(42, viewA(0));
   EXPECT_EQ(2U, viewB(0).size());
   EXPECT_EQ(1, viewB(0)[0]);
   EXPECT_EQ(2, viewB(0)[1]);
   EXPECT_EQ(4U, viewC(0).size());
   EXPECT_EQ('R', viewC(0)[0]);
   EXPECT_EQ('O', viewC(0)[1]);
   EXPECT_EQ('O', viewC(0)[2]);
   EXPECT_EQ('T', viewC(0)[3]);
   auto viewBranchA = reader->GetView<std::int32_t>("branch.a");
   auto viewBranchB = reader->GetView<std::array<std::int32_t, 2>>("branch.b");
   auto viewBranchC = reader->GetView<std::int32_t>("branch.c");
   EXPECT_EQ(1, viewBranchA(0));
   EXPECT_EQ(2U, viewBranchB(0).size());
   EXPECT_EQ(2, viewBranchB(0)[0]);
   EXPECT_EQ(3, viewBranchB(0)[1]);
   EXPECT_EQ(4, viewBranchC(0));
}

TEST(RNTupleImporter, LeafCountArray)
{
   FileRaii fileGuard("test_ntuple_importer_leaf_count_array.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t nmuons = 1;
      Int_t begin = 1;
      Int_t njets;
      float jet_pt[2];
      Int_t middle = 2;
      float jet_eta[2];
      Int_t end = 3;
      float muon_pt[1];
      tree->Branch("nmuons", &nmuons);
      tree->Branch("begin", &begin);
      tree->Branch("njets", &njets);
      tree->Branch("jet_pt", jet_pt, "jet_pt[njets]");
      tree->Branch("middle", &middle);
      tree->Branch("jet_eta", jet_eta, "jet_eta[njets]");
      tree->Branch("end", &end);
      tree->Branch("muon_pt", muon_pt, "muon_pt[nmuons]");
      njets = 1;
      jet_pt[0] = 1.0;
      jet_eta[0] = 2.0;
      muon_pt[0] = 10.0;
      tree->Fill();
      njets = 0;
      muon_pt[0] = 11.0;
      tree->Fill();
      njets = 2;
      jet_pt[0] = 3.0;
      jet_eta[0] = 4.0;
      jet_pt[1] = 5.0;
      jet_eta[1] = 6.0;
      muon_pt[0] = 12.0;
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   // Ensure that it's possible to get a ptr to the projected RVec fields.
   reader->GetModel().GetDefaultEntry().GetPtr<ROOT::RVec<float>>("jet_pt");

   EXPECT_EQ(3U, reader->GetNEntries());
   auto viewBegin = reader->GetView<std::int32_t>("begin");
   auto viewMiddle = reader->GetView<std::int32_t>("middle");
   auto viewEnd = reader->GetView<std::int32_t>("end");
   EXPECT_EQ(1, viewBegin(0));
   EXPECT_EQ(2, viewMiddle(0));
   EXPECT_EQ(3, viewEnd(0));
   auto viewJets = reader->GetCollectionView("_collection0");
   auto viewJetPt = viewJets.GetView<float>("_0.jet_pt");
   auto viewJetEta = viewJets.GetView<float>("_0.jet_eta");
   auto viewMuons = reader->GetCollectionView("_collection1");
   auto viewMuonPt = viewMuons.GetView<float>("_0.muon_pt");
   auto viewProjectedNjets = reader->GetView<ROOT::RNTupleCardinality<std::uint32_t>>("njets");
   auto viewProjectedJetPt = reader->GetView<ROOT::RVec<float>>("jet_pt");
   auto viewProjectedJetEta = reader->GetView<ROOT::RVec<float>>("jet_eta");
   auto viewProjectedNmuons = reader->GetView<ROOT::RNTupleCardinality<std::uint32_t>>("nmuons");
   auto viewProjectedMuonPt = reader->GetView<ROOT::RVec<float>>("muon_pt");

   // Entry 0: 1 jet, 1 muon
   EXPECT_EQ(1, viewJets(0));
   EXPECT_FLOAT_EQ(1.0, viewJetPt(0));
   EXPECT_FLOAT_EQ(2.0, viewJetEta(0));
   EXPECT_EQ(1, viewMuons(0));
   EXPECT_FLOAT_EQ(10.0, viewMuonPt(0));
   EXPECT_EQ(1U, viewProjectedNjets(0));
   EXPECT_EQ(1U, viewProjectedJetPt(0).size());
   EXPECT_FLOAT_EQ(1.0, viewProjectedJetPt(0).at(0));
   EXPECT_EQ(1U, viewProjectedJetEta(0).size());
   EXPECT_FLOAT_EQ(2.0, viewProjectedJetEta(0).at(0));
   EXPECT_EQ(1U, viewProjectedNmuons(0));
   EXPECT_EQ(1U, viewProjectedMuonPt(0).size());
   EXPECT_FLOAT_EQ(10.0, viewProjectedMuonPt(0).at(0));

   // Entry 1: 0 jets, 1 muon
   EXPECT_EQ(0, viewJets(1));
   EXPECT_EQ(1, viewMuons(1));
   EXPECT_FLOAT_EQ(11.0, viewMuonPt(1));
   EXPECT_EQ(0U, viewProjectedNjets(1));
   EXPECT_EQ(0U, viewProjectedJetPt(1).size());
   EXPECT_EQ(0U, viewProjectedJetEta(1).size());
   EXPECT_EQ(1U, viewProjectedNmuons(1));
   EXPECT_EQ(1U, viewProjectedMuonPt(1).size());
   EXPECT_FLOAT_EQ(11.0, viewProjectedMuonPt(1).at(0));

   // Entry 2: 2 jets, 1 muon
   EXPECT_EQ(2, viewJets(2));
   EXPECT_FLOAT_EQ(3.0, viewJetPt(1));
   EXPECT_FLOAT_EQ(4.0, viewJetEta(1));
   EXPECT_FLOAT_EQ(5.0, viewJetPt(2));
   EXPECT_FLOAT_EQ(6.0, viewJetEta(2));
   EXPECT_EQ(1, viewMuons(2));
   EXPECT_FLOAT_EQ(12.0, viewMuonPt(2));
   EXPECT_EQ(2U, viewProjectedNjets(2));
   EXPECT_EQ(2U, viewProjectedJetPt(2).size());
   EXPECT_FLOAT_EQ(3.0, viewProjectedJetPt(2).at(0));
   EXPECT_FLOAT_EQ(5.0, viewProjectedJetPt(2).at(1));
   EXPECT_EQ(2U, viewProjectedJetEta(2).size());
   EXPECT_FLOAT_EQ(4.0, viewProjectedJetEta(2).at(0));
   EXPECT_FLOAT_EQ(6.0, viewProjectedJetEta(2).at(1));
   EXPECT_EQ(1U, viewProjectedNmuons(2));
   EXPECT_EQ(1U, viewProjectedMuonPt(2).size());
   EXPECT_FLOAT_EQ(12.0, viewProjectedMuonPt(2).at(0));
}

namespace {
constexpr int kLeafListMaxCount = 4;

/// Returns the items of the collection field `fieldName` (e.g., a leaf count array inside a leaf list) for `entry`
template <typename T>
std::vector<T> GetCollectionItems(RNTupleReader &reader, std::string_view fieldName, ROOT::NTupleSize_t entry)
{
   auto collection = reader.GetCollectionView(fieldName);
   auto items = collection.GetView<T>("_0");
   std::vector<T> result;
   for (auto i : collection.GetCollectionRange(entry))
      result.emplace_back(items(i));
   return result;
}

/// The array values written by the leaf count array tests: 10 * entry + i
template <typename T>
std::vector<T> GetExpectedItems(std::size_t entry, Int_t count)
{
   std::vector<T> result;
   for (Int_t i = 0; i < count; ++i)
      result.emplace_back(10 * entry + i);
   return result;
}

void ExpectImportError(const std::string &path, const std::string &message)
{
   auto importer = RNTupleImporter::Create(path, "tree", path);
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   try {
      importer->Import();
      FAIL() << "import should fail with: " << message;
   } catch (const ROOT::RException &e) {
      EXPECT_THAT(e.what(), testing::HasSubstr(message));
   }
}
} // anonymous namespace

TEST(RNTupleImporter, LeafListCountArray)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array.root");
   // Includes an empty entry and an entry that fills the array
   const std::vector<Int_t> counts{0, 1, 3, kLeafListMaxCount};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t count = 0;
      struct {
         Float_t foo = 0;
         Int_t values[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("count", &count);
      tree->Branch("leaflist", &leafList, "foo/F:values[count]/I");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         count = counts[e];
         leafList.foo = e + 0.5;
         for (Int_t i = 0; i < count; ++i)
            leafList.values[i] = 10 * e + i;
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   // The count branch is used by no top-level leaf count array, so it is imported as a plain field
   auto viewCount = reader->GetView<std::int32_t>("count");
   auto viewFoo = reader->GetView<float>("leaflist.foo");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_EQ(counts[e], viewCount(e));
      EXPECT_FLOAT_EQ(e + 0.5, viewFoo(e));
      EXPECT_EQ(GetExpectedItems<std::int32_t>(e, counts[e]),
                GetCollectionItems<std::int32_t>(*reader, "leaflist.values", e));
   }
}

TEST(RNTupleImporter, LeafListCountArrayCountFirst)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_count_first.root");
   const std::vector<Int_t> counts{0, 1, 3, kLeafListMaxCount};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Int_t n = 0;
         Float_t x[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("leaflist", &leafList, "n/I:x[n]/F");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         leafList.n = counts[e];
         for (Int_t i = 0; i < leafList.n; ++i)
            leafList.x[i] = 10 * e + i;
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewN = reader->GetView<std::int32_t>("leaflist.n");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_EQ(counts[e], viewN(e));
      EXPECT_EQ(GetExpectedItems<float>(e, counts[e]), GetCollectionItems<float>(*reader, "leaflist.x", e));
   }
}

TEST(RNTupleImporter, LeafListCountArrayCountInside)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_count_inside.root");
   const std::vector<Int_t> counts{0, 1, 3, kLeafListMaxCount};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Float_t foo = 0;
         Int_t n = 0;
         Float_t x[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("leaflist", &leafList, "foo/F:n/I:x[n]/F");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         leafList.foo = e + 0.5;
         leafList.n = counts[e];
         for (Int_t i = 0; i < leafList.n; ++i)
            leafList.x[i] = 10 * e + i;
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewFoo = reader->GetView<float>("leaflist.foo");
   auto viewN = reader->GetView<std::int32_t>("leaflist.n");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_FLOAT_EQ(e + 0.5, viewFoo(e));
      EXPECT_EQ(counts[e], viewN(e));
      EXPECT_EQ(GetExpectedItems<float>(e, counts[e]), GetCollectionItems<float>(*reader, "leaflist.x", e));
   }
}

TEST(RNTupleImporter, LeafListCountArrayUnaligned)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_unaligned.root");
   const std::vector<Int_t> counts{0, 1, 3, kLeafListMaxCount};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      // TTree packs the leaves without padding: c at offset 0, n at offset 1, x at offset 5
      unsigned char buffer[sizeof(Char_t) + sizeof(Int_t) + kLeafListMaxCount * sizeof(Double_t)] = {};
      tree->Branch("leaflist", buffer, "c/B:n/I:x[n]/D");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         const Char_t c = 'a' + e;
         const Int_t n = counts[e];
         std::memcpy(buffer, &c, sizeof(c));
         std::memcpy(buffer + 1, &n, sizeof(n));
         for (Int_t i = 0; i < n; ++i) {
            const Double_t x = 10 * e + i;
            std::memcpy(buffer + 5 + i * sizeof(x), &x, sizeof(x));
         }
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewC = reader->GetView<char>("leaflist.c");
   auto viewN = reader->GetView<std::int32_t>("leaflist.n");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_EQ(static_cast<char>('a' + e), viewC(e));
      EXPECT_EQ(counts[e], viewN(e));
      EXPECT_EQ(GetExpectedItems<double>(e, counts[e]), GetCollectionItems<double>(*reader, "leaflist.x", e));
   }
}

TEST(RNTupleImporter, LeafListCountArrayChain)
{
   FileRaii fileGuard1("test_ntuple_importer_leaflist_count_array_chain_1.root");
   FileRaii fileGuard2("test_ntuple_importer_leaflist_count_array_chain_2.root");
   FileRaii fileGuardOut("test_ntuple_importer_leaflist_count_array_chain_out.root");
   // Both files have the same maximum count: the importer sizes its buffers from the first tree only
   const std::vector<Int_t> counts{1, 3, 3, 0};
   auto writeTree = [&counts](const std::string &path, std::size_t firstEntry) {
      std::unique_ptr<TFile> file(TFile::Open(path.c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t count = 0;
      struct {
         Float_t foo = 0;
         Int_t values[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("count", &count);
      tree->Branch("leaflist", &leafList, "foo/F:values[count]/I");
      for (std::size_t e = firstEntry; e < firstEntry + 2; ++e) {
         count = counts[e];
         leafList.foo = e + 0.5;
         for (Int_t i = 0; i < count; ++i)
            leafList.values[i] = 10 * e + i;
         tree->Fill();
      }
      tree->Write();
   };
   writeTree(fileGuard1.GetPath(), 0);
   writeTree(fileGuard2.GetPath(), 2);

   TChain chain("tree");
   chain.Add(fileGuard1.GetPath().c_str());
   chain.Add(fileGuard2.GetPath().c_str());
   auto importer = RNTupleImporter::Create(&chain, fileGuardOut.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewFoo = reader->GetView<float>("leaflist.foo");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_FLOAT_EQ(e + 0.5, viewFoo(e));
      EXPECT_EQ(GetExpectedItems<std::int32_t>(e, counts[e]),
                GetCollectionItems<std::int32_t>(*reader, "leaflist.values", e));
   }
}

TEST(RNTupleImporter, LeafListCountArraySharedCount)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_shared_count.root");
   const std::vector<Int_t> counts{0, 1, 3, kLeafListMaxCount};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t n = 0;
      Float_t px[kLeafListMaxCount] = {};
      struct {
         Float_t foo = 0;
         Int_t v[kLeafListMaxCount] = {};
      } leafList;
      // The count branch is used by a top-level leaf count array and by a leaf count array inside a leaf list
      tree->Branch("n", &n);
      tree->Branch("px", px, "px[n]/F");
      tree->Branch("leaflist", &leafList, "foo/F:v[n]/I");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         n = counts[e];
         leafList.foo = e + 0.5;
         for (Int_t i = 0; i < n; ++i) {
            px[i] = 10 * e + i;
            leafList.v[i] = 10 * e + i;
         }
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewN = reader->GetView<ROOT::RNTupleCardinality<std::uint32_t>>("n");
   auto viewPx = reader->GetView<ROOT::RVec<float>>("px");
   auto viewFoo = reader->GetView<float>("leaflist.foo");
   for (std::size_t e = 0; e < counts.size(); ++e) {
      EXPECT_EQ(static_cast<std::uint32_t>(counts[e]), viewN(e));
      EXPECT_EQ(GetExpectedItems<float>(e, counts[e]), std::vector<float>(viewPx(e).begin(), viewPx(e).end()));
      EXPECT_FLOAT_EQ(e + 0.5, viewFoo(e));
      EXPECT_EQ(GetExpectedItems<std::int32_t>(e, counts[e]),
                GetCollectionItems<std::int32_t>(*reader, "leaflist.v", e));
   }
}

TEST(RNTupleImporter, LeafListCountArrayBool)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_bool.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Float_t foo = 0;
         Int_t n = 1;
         bool b[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("leaflist", &leafList, "foo/F:n/I:b[n]/O");
      tree->Fill();
      tree->Write();
   }
   // std::vector<bool> does not store its items as an array of bool
   ExpectImportError(fileGuard.GetPath(), "leaf count array b of type std::vector<Bool_t>");
}

TEST(RNTupleImporter, LeafListCountArrayUnregisteredCount)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_unregistered_count.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Float_t foo = 0;
         Int_t n = 1;
      } leafList;
      Float_t x[kLeafListMaxCount] = {};
      // The count leaf of the top-level array x is part of another branch's leaf list
      tree->Branch("leaflist", &leafList, "foo/F:n/I");
      tree->Branch("x", x, "x[n]/F");
      tree->Fill();
      tree->Write();
   }
   ExpectImportError(fileGuard.GetPath(), "neither a branch of its own nor in the same leaf list");
}

TEST(RNTupleImporter, LeafListCountArrayNonIntCount)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_non_int_count.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Float_t foo = 0;
         Short_t n = 1;
         Float_t x[kLeafListMaxCount] = {};
      } leafList;
      tree->Branch("leaflist", &leafList, "foo/F:n/S:x[n]/F");
      tree->Fill();
      tree->Write();
   }
   ExpectImportError(fileGuard.GetPath(), "must be of type Int_t");
}

TEST(RNTupleImporter, LeafListCountArrayMultiDim)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_multi_dim.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      struct {
         Float_t foo = 0;
         Int_t n = 1;
         Float_t x[kLeafListMaxCount][3] = {};
      } leafList;
      tree->Branch("leaflist", &leafList, "foo/F:n/I:x[n][3]/F");
      tree->Fill();
      tree->Write();
   }
   ExpectImportError(fileGuard.GetPath(), "multi-dimensional leaf count array");
}

TEST(RNTupleImporter, LeafListCountArrayNotLast)
{
   FileRaii fileGuard("test_ntuple_importer_leaflist_count_array_not_last.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      // TTree places y at the offset of x, so this layout cannot be read back correctly
      struct {
         Float_t foo = 0;
         Int_t n = 0;
         Float_t x[kLeafListMaxCount] = {};
         Float_t y = 0;
      } leafList;
      tree->Branch("leaflist", &leafList, "foo/F:n/I:x[n]/F:y/F");
      leafList.n = 1;
      tree->Fill();
      tree->Write();
   }
   ExpectImportError(fileGuard.GetPath(), "must be the last leaf");
}

TEST(RNTupleImporter, LeafCountArrayManualLeafList)
{
   // The struct members are written as separate leaf count array branches that share one count branch;
   // the leaf names (px., py.) differ from the branch names and repeat across branches
   FileRaii fileGuard("test_ntuple_importer_leaf_count_array_manual_leaflist.root");
   const std::vector<Int_t> counts{0, 1, 3};
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t count = 0;
      struct {
         Float_t px[kLeafListMaxCount] = {};
         Float_t py[kLeafListMaxCount] = {};
      } leafList, leafList2;
      tree->Branch("leaflist_count", &count);
      tree->Branch("leaflist_px", &leafList.px[0], "px.[leaflist_count]/F");
      tree->Branch("leaflist_py", &leafList.py[0], "py.[leaflist_count]/F");
      tree->Branch("leaflist2_px", &leafList2.px[0], "px.[leaflist_count]/F");
      tree->Branch("leaflist2_py", &leafList2.py[0], "py.[leaflist_count]/F");
      for (std::size_t e = 0; e < counts.size(); ++e) {
         count = counts[e];
         for (Int_t i = 0; i < count; ++i) {
            leafList.px[i] = 10 * e + i;
            leafList.py[i] = 100 + 10 * e + i;
            leafList2.px[i] = 200 + 10 * e + i;
            leafList2.py[i] = 300 + 10 * e + i;
         }
         tree->Fill();
      }
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   ASSERT_EQ(counts.size(), reader->GetNEntries());
   auto viewCount = reader->GetView<ROOT::RNTupleCardinality<std::uint32_t>>("leaflist_count");
   const std::vector<std::pair<std::string, float>> branches{
      {"leaflist_px", 0}, {"leaflist_py", 100}, {"leaflist2_px", 200}, {"leaflist2_py", 300}};
   for (const auto &[name, base] : branches) {
      auto view = reader->GetView<ROOT::RVec<float>>(name);
      for (std::size_t e = 0; e < counts.size(); ++e) {
         auto expected = GetExpectedItems<float>(e, counts[e]);
         for (auto &v : expected)
            v += base;
         EXPECT_EQ(expected, std::vector<float>(view(e).begin(), view(e).end())) << name << " entry " << e;
      }
   }
   for (std::size_t e = 0; e < counts.size(); ++e)
      EXPECT_EQ(static_cast<std::uint32_t>(counts[e]), viewCount(e));
}

TEST(RNTupleImporter, STL)
{
   FileRaii fileGuard("test_ntuple_importer_stl.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      auto vec = new std::vector<float>{1.0, 2.0};
      auto pair = new std::pair<float, float>{3.0, 4.0};
      auto tuple = new std::tuple<int, float, bool>{5, 6.0, true};
      tree->Branch("vec", &vec);
      tree->Branch("pair", &pair);
      tree->Branch("tuple", &tuple);
      tree->Fill();
      tree->Write();
      delete vec;
      delete pair;
      delete tuple;
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();
   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   reader->LoadEntry(0);

   auto vec = reader->GetModel().GetDefaultEntry().GetPtr<std::vector<float>>("vec");
   EXPECT_EQ(2U, vec->size());
   EXPECT_FLOAT_EQ(1.0, vec->at(0));
   EXPECT_FLOAT_EQ(2.0, vec->at(1));
   auto pair = reader->GetModel().GetDefaultEntry().GetPtr<std::pair<float, float>>("pair");
   EXPECT_FLOAT_EQ(3.0, pair->first);
   EXPECT_FLOAT_EQ(4.0, pair->second);
   auto tuple = reader->GetModel().GetDefaultEntry().GetPtr<std::tuple<int, float, bool>>("tuple");
   EXPECT_EQ(5, std::get<0>(*tuple));
   EXPECT_FLOAT_EQ(6.0, std::get<1>(*tuple));
   EXPECT_TRUE(std::get<2>(*tuple));
}

TEST(RNTupleImporter, CustomClass)
{
   FileRaii fileGuard("test_ntuple_importer_custom_class.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      CustomStructUtil *object = nullptr;
      tree->Branch("object", &object);
      object->base = 13;
      object->a = 1.0;
      object->v1.emplace_back(2.0);
      object->v1.emplace_back(3.0);
      object->nnlo.push_back(std::vector<float>{42.0, 43.0});
      object->nnlo.push_back(std::vector<float>());
      object->nnlo.push_back(std::vector<float>{137.0});
      object->s = "ROOT";
      tree->Fill();
      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
   EXPECT_EQ(1U, reader->GetNEntries());
   reader->LoadEntry(0);
   auto object = reader->GetModel().GetDefaultEntry().GetPtr<CustomStructUtil>("object");
   EXPECT_EQ(13, object->base);
   EXPECT_FLOAT_EQ(1.0, object->a);
   EXPECT_EQ(2U, object->v1.size());
   EXPECT_FLOAT_EQ(2.0, object->v1[0]);
   EXPECT_FLOAT_EQ(3.0, object->v1[1]);
   EXPECT_EQ(std::string("ROOT"), object->s);
   EXPECT_EQ(3U, object->nnlo.size());
   EXPECT_EQ(2U, object->nnlo[0].size());
   EXPECT_FLOAT_EQ(42.0, object->nnlo[0][0]);
   EXPECT_FLOAT_EQ(43.0, object->nnlo[0][1]);
   EXPECT_EQ(0U, object->nnlo[1].size());
   EXPECT_EQ(1U, object->nnlo[2].size());
   EXPECT_FLOAT_EQ(137.0, object->nnlo[2][0]);
}

TEST(RNTupleImporter, ComplexClass)
{
   int splitlevels[] = {0, 1, 99};
   for (auto lvl : splitlevels) {
      FileRaii fileGuard("test_ntuple_importer_complex_class.root");
      {
         std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
         auto tree = std::make_unique<TTree>("tree", "");
         ComplexStructUtil *object = nullptr;
         tree->Branch("object", &object, 32000, lvl);
         object->Init1();
         tree->Fill();
         object->Init2();
         tree->Fill();
         object->Init3();
         tree->Fill();
         tree->Write();
      }

      auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
      importer->SetIsQuiet(true);
      importer->SetNTupleName("ntuple");
      importer->Import();

      auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
      EXPECT_EQ(3U, reader->GetNEntries());
      auto object = reader->GetModel().GetDefaultEntry().GetPtr<ComplexStructUtil>("object");
      ComplexStructUtil reference;
      reader->LoadEntry(0);
      reference.Init1();
      EXPECT_EQ(reference, *object);
      reader->LoadEntry(1);
      reference.Init2();
      EXPECT_EQ(reference, *object);
      reader->LoadEntry(2);
      reference.Init3();
      EXPECT_EQ(reference, *object);
   }
}

TEST(RNTupleImporter, CollectionProxyClass)
{
   int splitlevels[] = {0, 1, 99};
   for (auto lvl : splitlevels) {
      FileRaii fileGuard("test_ntuple_importer_collection_proxy_class.root");
      {
         std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
         auto tree = std::make_unique<TTree>("tree", "");
         std::vector<BaseUtil> objectVec;
         tree->Branch("objectVec", &objectVec, 32000, lvl);

         for (int i = 0; i < 3; ++i) {
            BaseUtil b;
            b.base = i;
            objectVec.emplace_back(b);
         }

         tree->Fill();
         tree->Write();
      }

      auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());
      importer->SetIsQuiet(true);
      importer->SetNTupleName("ntuple");
      importer->Import();

      auto reader = RNTupleReader::Open("ntuple", fileGuard.GetPath());
      EXPECT_EQ(1U, reader->GetNEntries());
      auto objectVec = reader->GetModel().GetDefaultEntry().GetPtr<std::vector<BaseUtil>>("objectVec");

      reader->LoadEntry(0);
      EXPECT_EQ(3, objectVec->size());

      for (int i = 0; i < 3; ++i) {
         EXPECT_EQ(i, objectVec->at(i).base);
      }
   }
}

TEST(RNTUpleImporter, MaxEntries)
{
   FileRaii fileGuard("test_ntuple_importer_max_entries.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "");
      Int_t a = 42;
      // For single-leaf branches, use branch name, not leaf name
      tree->Branch("a", &a);

      for (int i = 0; i < 5; ++i) {
         tree->Fill();
      }

      tree->Write();
   }

   auto importer = RNTupleImporter::Create(fileGuard.GetPath(), "tree", fileGuard.GetPath());

   // Base case, we don't do anything with `SetMaxEntries`.
   importer->SetIsQuiet(true);
   importer->SetNTupleName("ntuple1");
   importer->Import();

   auto reader = RNTupleReader::Open("ntuple1", fileGuard.GetPath());
   EXPECT_EQ(5U, reader->GetNEntries());

   // We only want to import 3 entries, which should happen.
   importer->SetMaxEntries(3);
   importer->SetNTupleName("ntuple2");
   importer->Import();

   reader = RNTupleReader::Open("ntuple2", fileGuard.GetPath());
   EXPECT_EQ(3U, reader->GetNEntries());

   // Now we want to import 15 entries, while the original tree only has 5 entries.
   importer->SetMaxEntries(15);
   importer->SetNTupleName("ntuple3");
   importer->Import();

   reader = RNTupleReader::Open("ntuple3", fileGuard.GetPath());
   EXPECT_EQ(5U, reader->GetNEntries());

   // Negative fMaxEntry values should be ignored.
   importer->SetMaxEntries(-15);
   importer->SetNTupleName("ntuple4");
   importer->Import();

   reader = RNTupleReader::Open("ntuple4", fileGuard.GetPath());
   EXPECT_EQ(5U, reader->GetNEntries());
}
