#include "ROOT/RDataFrame.hxx"
#include "ROOT/RDF/Utils.hxx"
#include "ROOT/RNTupleDS.hxx"
#include "TTree.h"

#include "gtest/gtest.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <TBranch.h>

namespace RDFInt = ROOT::Internal::RDF;

TEST(RDataFrameUtils, StringCacheViewsRemainValidAfterGrowth)
{
   RDFInt::RStringCache cache;
   constexpr std::size_t nOriginal = 1024;
   constexpr std::size_t nAdditional = 10000;

   std::vector<std::string> expected;
   std::vector<std::string_view> views;
   expected.reserve(nOriginal);
   views.reserve(nOriginal);

   for (std::size_t i = 0; i < nOriginal; ++i) {
      expected.emplace_back("original-" + std::to_string(i));
      views.emplace_back(cache.Insert(expected.back()));
   }

   for (std::size_t i = 0; i < nAdditional; ++i)
      cache.Insert("additional-" + std::to_string(i));

   for (std::size_t i = 0; i < nOriginal; ++i)
      EXPECT_EQ(views[i], std::string_view(expected[i]));

   EXPECT_EQ(cache.Insert(expected.front()), views.front());
}

// Thanks clang-format...
TEST(RDataFrameUtils, DeduceAllPODsFromDefines)
{
   ROOT::RDataFrame tdf(1);
   auto d = tdf.Define("char_tmp", []() { return char(0); })
               .Define("uchar_tmp", []() { return (unsigned char)(0u); })
               .Define("int_tmp", []() { return int(0); })
               .Define("uint_tmp", []() { return (unsigned int)(0u); })
               .Define("short_tmp", []() { return short(0); })
               .Define("ushort_tmp", []() { return (unsigned short)(0u); })
               .Define("double_tmp", []() { return double(0.); })
               .Define("float_tmp", []() { return float(0.f); })
               .Define("Long64_t_tmp", []() { return Long64_t(0ll); })
               .Define("ULong64_t_tmp", []() { return ULong64_t(0ull); })
               .Define("bool_tmp", []() { return bool(false); });
   auto c = d.Snapshot("t", "dataframe_interfaceAndUtils_1.root",
                       {"char_tmp", "uchar_tmp", "int_tmp", "uint_tmp", "short_tmp", "ushort_tmp", "double_tmp",
                        "float_tmp", "Long64_t_tmp", "ULong64_t_tmp", "bool_tmp"});
}

TEST(RDataFrameUtils, DeduceAllPODsFromColumns)
{
   char c;
   unsigned char uc;
   int i;
   unsigned int ui;
   short s;
   unsigned short us;
   double d;
   float f;
   Long64_t l;
   ULong64_t ul;
   bool b;
   int a[2];

   TTree t("t", "t");
   t.Branch("char", &c);
   t.Branch("uchar", &uc);
   t.Branch("i", &i);
   t.Branch("uint", &ui);
   t.Branch("short", &s);
   t.Branch("ushort", &us);
   t.Branch("double", &d);
   t.Branch("float", &f);
   t.Branch("Long64_t", &l);
   t.Branch("ULong64_t", &ul);
   t.Branch("bool", &b);
   t.Branch("arrint", &a, "a[2]/I");
   t.Branch("vararrint", &a, "a[i]/I");

   std::map<const char *, const char *> nameTypes = {{"char", "Char_t"},
                                                     {"uchar", "UChar_t"},
                                                     {"i", "Int_t"},
                                                     {"uint", "UInt_t"},
                                                     {"short", "Short_t"},
                                                     {"ushort", "UShort_t"},
                                                     {"double", "Double_t"},
                                                     {"float", "Float_t"},
                                                     {"Long64_t", "Long64_t"},
                                                     {"ULong64_t", "ULong64_t"},
                                                     {"bool", "Bool_t"},
                                                     {"arrint.a", "ROOT::VecOps::RVec<Int_t>"},
                                                     {"vararrint.a", "ROOT::VecOps::RVec<Int_t>"}};

   for (auto &nameType : nameTypes) {
      auto typeName = RDFInt::ColumnName2ColumnTypeName(nameType.first, &t, /*ds=*/nullptr, /*define=*/nullptr);
      EXPECT_STREQ(nameType.second, typeName.c_str());
   }
}

TEST(RDataFrameUtils, DeduceTypeOfBranchesWithCustomTitle)
{
   int i;
   float f;
   int a[2];

   TTree t("t", "t");
   auto b = t.Branch("float", &f);
   b->SetTitle("custom title");
   b = t.Branch("i", &i);
   b->SetTitle("custom title");
   b = t.Branch("arrint", &a, "a[2]/I");
   b->SetTitle("custom title");
   b = t.Branch("vararrint", &a, "a[i]/I");
   b->SetTitle("custom title");

   std::map<const char *, const char *> nameTypes = {{"float", "Float_t"},
                                                     {"i", "Int_t"},
                                                     {"arrint.a", "ROOT::VecOps::RVec<Int_t>"},
                                                     {"vararrint.a", "ROOT::VecOps::RVec<Int_t>"}};

   for (auto &nameType : nameTypes) {
      auto typeName = RDFInt::ColumnName2ColumnTypeName(nameType.first, &t, /*ds=*/nullptr, /*define=*/nullptr);
      EXPECT_STREQ(nameType.second, typeName.c_str());
   }
}

TEST(RDataFrameUtils, CheckTypesAndPars)
{
   EXPECT_ANY_THROW(RDFInt::CheckTypesAndPars(5, 4));
}

TEST(RDataFrameUtils, SelectColumnsNNamesDiffersRequiredNames)
{
   EXPECT_ANY_THROW(RDFInt::SelectColumns(3, {"a", "b"}, {}));
}

TEST(RDataFrameUtils, SelectColumnsTooFewRequiredNames)
{
   EXPECT_ANY_THROW(RDFInt::SelectColumns(3, {}, {"bla"}));
}

TEST(RDataFrameUtils, SelectColumnsCheckNames)
{
   RDFInt::ColumnNames_t cols{"a", "b", "c"};
   auto ncols = RDFInt::SelectColumns(2, {}, cols);
   EXPECT_STREQ("a", ncols[0].c_str());
   EXPECT_STREQ("b", ncols[1].c_str());
}

TEST(RDataFrameUtils, FindUnknownColumns)
{
   int i;
   TTree t("t", "t");
   t.Branch("a", &i);

   ROOT::Detail::RDF::RLoopManager lm{&t, {}};
   RDFInt::RColumnRegister defs(&lm);
   defs.AddAlias("b", "a");

   auto ncols = RDFInt::FindUnknownColumns({"a", "b", "c", "d"}, defs, lm.GetDataSource()->GetColumnNames());
   EXPECT_EQ(ncols.size(), 2u);
   EXPECT_STREQ("c", ncols[0].c_str());
   EXPECT_STREQ("d", ncols[1].c_str());
}

TEST(RDataFrameUtils, FindUnknownColumnsWithDataSource)
{
   int i;
   TTree t("t", "t");
   t.Branch("a", &i);
   t.Branch("c", &i);

   ROOT::Detail::RDF::RLoopManager lm{&t, {}};
   RDFInt::RColumnRegister defs(&lm);
   defs.AddAlias("b", "a");

   auto ncols = RDFInt::FindUnknownColumns({"a", "b", "c", "d"}, defs, lm.GetDataSource()->GetColumnNames());
   EXPECT_EQ(ncols.size(), 1u);
   EXPECT_STREQ("d", ncols[0].c_str());
}

struct DummyStruct {
   int a, b;
};

TEST(RDataFrameUtils, FindUnknownColumnsNestedNames)
{
   // check we recognize column names of the form "branch.leaf"
   TTree t("t", "t");
   DummyStruct s{1, 2};
   t.Branch("s", &s, "a/I:b/I");

   ROOT::Detail::RDF::RLoopManager lm{&t, {}};
   auto unknownCols = RDFInt::FindUnknownColumns({"s.a", "s.b", "s", "s.", ".s", "_asd_"}, RDFInt::RColumnRegister{&lm},
                                                 lm.GetDataSource()->GetColumnNames());
   const auto trueUnknownCols = std::vector<std::string>({"s", "s.", ".s", "_asd_"});
   EXPECT_EQ(unknownCols, trueUnknownCols);
}

TEST(RDataFrameUtils, FindUnknownColumnsFriendTrees)
{
   int i;

   TTree t1("t1", "t1");
   t1.Branch("c1", &i);

   TTree t2("t2", "t2");
   t2.Branch("c2", &i);

   TTree t3("t3", "t3");
   t3.Branch("c3", &i);

   // Circular
   TTree t4("t4", "t4");
   t4.Branch("c4", &i);
   t4.AddFriend(&t1);

   t2.AddFriend(&t3);
   t1.AddFriend(&t2);
   t1.AddFriend(&t4);

   ROOT::Detail::RDF::RLoopManager lm{&t1, {}};
   auto ncols = RDFInt::FindUnknownColumns({"c2", "c3", "c4"}, RDFInt::RColumnRegister{&lm},
                                           lm.GetDataSource()->GetColumnNames());
   EXPECT_EQ(ncols.size(), 0u) << "Cannot find column in friend trees.";
}

TEST(RDataFrameUtils, IsDataContainer)
{
   static_assert(RDFInt::IsDataContainer<std::vector<int>>::value, "");
   static_assert(RDFInt::IsDataContainer<ROOT::RVec<int>>::value, "");
   static_assert(RDFInt::IsDataContainer<std::vector<bool>>::value, "");
   static_assert(RDFInt::IsDataContainer<ROOT::RVec<bool>>::value, "");
   static_assert(RDFInt::IsDataContainer<std::tuple<int, int>>::value == false, "");
   static_assert(RDFInt::IsDataContainer<std::string>::value == false, "");
}

TEST(RDataFrameUtils, ValueType)
{
   static_assert(std::is_same<RDFInt::ValueType<std::vector<float>>::value_type, float>::value, "");
   static_assert(std::is_same<RDFInt::ValueType<ROOT::RVec<float>>::value_type, float>::value, "");
   static_assert(std::is_same<RDFInt::ValueType<std::string>::value_type, char>::value, "");
   static_assert(std::is_same<RDFInt::ValueType<float>::value_type, float>::value, "");
   struct Foo {};
   static_assert(std::is_same<RDFInt::ValueType<Foo>::value_type, Foo>::value, "");
}

TEST(RDataFrameUtils, TypeName2TypeID)
{
   EXPECT_EQ(typeid(float), RDFInt::TypeName2TypeID("float"));
   EXPECT_EQ(typeid(std::vector<float>), RDFInt::TypeName2TypeID("std::vector<float>"));
   EXPECT_EQ(typeid(std::vector<std::vector<float>>), RDFInt::TypeName2TypeID("std::vector<std::vector<float>>"));
}

TEST(RDataFrameUtils, GetClusterRanges)
{
   // Helper RAII class for file cleanup
   class FileRAII {
   private:
      std::string fPath;

   public:
      explicit FileRAII(const std::string &path) : fPath(path) {}
      FileRAII(const FileRAII &) = delete;
      FileRAII &operator=(const FileRAII &) = delete;
      ~FileRAII() { std::remove(fPath.c_str()); }
      auto GetPath() const { return fPath.c_str(); }
   };

   FileRAII fTTree1("dataframe_interfaceAndUtils_2_tree_1.root");
   FileRAII fTTree2("dataframe_interfaceAndUtils_2_tree_2.root");
   FileRAII fRNTuple1("dataframe_interfaceAndUtils_2_rntuple_1.root");
   FileRAII fRNTuple2("dataframe_interfaceAndUtils_2_rntuple_2.root");

   const int nEntries = 1000;
   const int clusterSize = 250;

   // Test TTree single file
   {
      ROOT::RDF::RSnapshotOptions opts;
      opts.fAutoFlush = clusterSize;
      auto df = ROOT::RDataFrame(nEntries).Define("i", "rdfentry_");
      df.Snapshot("t", fTTree1.GetPath(), {"i"}, opts);
      df.Snapshot("t", fTTree2.GetPath(), {"i"}, opts);
   }
   {
      ROOT::RDataFrame dfTTree("t", fTTree1.GetPath());
      auto rangesTTree = RDFInt::GetDatasetGlobalClusterBoundaries(dfTTree);

      EXPECT_EQ(rangesTTree.size(), nEntries / clusterSize);
      for (size_t i = 0; i < rangesTTree.size(); ++i) {
         EXPECT_EQ(rangesTTree[i].first, i * clusterSize);
         EXPECT_EQ(rangesTTree[i].second, (i + 1) * clusterSize);
      }
   }

   // Test TTree multiple files (chain)
   {
      ROOT::RDataFrame dfTTreeChain("t", {fTTree1.GetPath(), fTTree2.GetPath()});
      auto rangesTTreeChain = RDFInt::GetDatasetGlobalClusterBoundaries(dfTTreeChain);

      EXPECT_EQ(rangesTTreeChain.size(), 2 * nEntries / clusterSize);
      for (size_t i = 0; i < rangesTTreeChain.size(); ++i) {
         EXPECT_EQ(rangesTTreeChain[i].first, i * clusterSize);
         EXPECT_EQ(rangesTTreeChain[i].second, (i + 1) * clusterSize);
      }
   }

   // Test RNTuple single file
   {
      ROOT::RDF::RSnapshotOptions opts;
      opts.fOutputFormat = ROOT::RDF::ESnapshotOutputFormat::kRNTuple;
      auto df = ROOT::RDataFrame(nEntries).Define("i", "rdfentry_");
      df.Snapshot("nt", fRNTuple1.GetPath(), {"i"}, opts);
      df.Snapshot("nt", fRNTuple2.GetPath(), {"i"}, opts);
   }
   {
      auto dfRNTuple = ROOT::RDF::FromRNTuple("nt", fRNTuple1.GetPath());
      auto rangesRNTuple = RDFInt::GetDatasetGlobalClusterBoundaries(dfRNTuple);

      EXPECT_FALSE(rangesRNTuple.empty());
      EXPECT_EQ(rangesRNTuple.front().first, 0u);
      EXPECT_EQ(rangesRNTuple.back().second, ULong64_t(nEntries));
      for (size_t i = 1; i < rangesRNTuple.size(); ++i) {
         EXPECT_EQ(rangesRNTuple[i].first, rangesRNTuple[i - 1].second);
      }
   }

   // Test RNTuple multiple files
   {
      auto dfRNTupleChain =
         ROOT::RDF::FromRNTuple("nt", std::vector<std::string>{fRNTuple1.GetPath(), fRNTuple2.GetPath()});
      auto rangesRNTupleChain = RDFInt::GetDatasetGlobalClusterBoundaries(dfRNTupleChain);

      EXPECT_FALSE(rangesRNTupleChain.empty());
      EXPECT_EQ(rangesRNTupleChain.front().first, 0u);
      EXPECT_EQ(rangesRNTupleChain.back().second, ULong64_t(2 * nEntries));
      for (size_t i = 1; i < rangesRNTupleChain.size(); ++i) {
         EXPECT_EQ(rangesRNTupleChain[i].first, rangesRNTupleChain[i - 1].second);
      }
   }
}
