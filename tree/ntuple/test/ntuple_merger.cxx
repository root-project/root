#include "ntuple_test.hxx"

#include <ROOT/RConfig.hxx>
#ifndef R__BYTESWAP
#define IS_BIG_ENDIAN 1
#endif

#if IS_BIG_ENDIAN
#include <Byteswap.h>
#endif
#include <ROOT/TBufferMerger.hxx>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <xxhash.h>
#include <zlib.h>

#include <TFileMerger.h>
#include <TKey.h>
#include <TRandom3.h>
#include <TTree.h>

#include <bitset>
#include <string_view>
#include <type_traits>
#include <unordered_map>

using ROOT::TestSupport::CheckDiagsRAII;
using ENTupleMergeActionResult = ROOT::Internal::ENTupleMergeActionResult;
using ROOT::Internal::RNTupleMergeActionContext;

namespace ROOT {
// used by gtest
inline void PrintTo(const ROOT::RNTupleAttrRange &range, std::ostream *o)
{
   *o << "{ start: " << range.GetStart() << ", len: " << range.GetLength() << " }";
}
} // namespace ROOT

// Reads an integer from a little-endian 4 byte buffer
static std::int32_t ReadRawInt(const void *ptr)
{
   std::int32_t val = *reinterpret_cast<const std::int32_t *>(ptr);
#if IS_BIG_ENDIAN
   auto x = (val & 0x0000FFFF) << 16 | (val & 0xFFFF0000) >> 16;
   return (x & 0x00FF00FF) << 8 | (x & 0xFF00FF00) >> 8;
#else
   return val;
#endif
}

TEST(RPageStorage, ReadSealedPages)
{
   FileRaii fileGuard("test_ntuple_sealed_pages.root");

   // Create an ntuple at least 2 clusters, one with 1 entry and one with 100000 entries.
   // Hence the second cluster should have more than a single page per column.  We write uncompressed
   // pages so that we can meaningfully peek into the content of read sealed pages later on.
   auto model = RNTupleModel::Create();
   auto wrPt = model->MakeField<std::int32_t>("pt");
   {
      RNTupleWriteOptions options;
      options.SetCompression(0);
      options.SetMaxUnzippedPageSize(4096);
      auto writer = RNTupleWriter::Recreate(std::move(model), "myNTuple", fileGuard.GetPath(), options);
      *wrPt = 42;
      writer->Fill();
      writer->CommitCluster();
      for (unsigned i = 0; i < 100000; ++i) {
         *wrPt = i;
         writer->Fill();
      }
   }

   RPageSourceFile source("myNTuple", fileGuard.GetPath(), RNTupleReadOptions());
   source.Attach();
   const auto fieldId = source.GetSharedDescriptorGuard()->FindFieldId("pt");
   auto columnId = source.GetSharedDescriptorGuard()->FindPhysicalColumnId(fieldId, 0, 0);
   ROOT::DescriptorId_t clusterId;

   // Check first cluster consisting of a single entry
   {
      source.FindClusterId(columnId, 0, clusterId);
   }
   RNTupleLocalIndex index(clusterId, 0);
   ROOT::Internal::RSealedPage sealedPage;
   source.LoadSealedPage(columnId, index, sealedPage);
   ASSERT_EQ(1U, sealedPage.GetNElements());
   ASSERT_EQ(4U, sealedPage.GetDataSize());
   ASSERT_EQ(12U, sealedPage.GetBufferSize());
   auto buffer = MakeUninitArray<unsigned char>(sealedPage.GetBufferSize());
   sealedPage.SetBuffer(buffer.get());
   source.LoadSealedPage(columnId, index, sealedPage);
   ASSERT_EQ(1U, sealedPage.GetNElements());
   ASSERT_EQ(4U, sealedPage.GetDataSize());
   ASSERT_EQ(12U, sealedPage.GetBufferSize());
   EXPECT_EQ(42, ReadRawInt(sealedPage.GetBuffer()));

   // Check second, big cluster
   {
      source.FindClusterId(columnId, 1, clusterId);
   }
   ASSERT_NE(clusterId, index.GetClusterId());
   const auto clusterDesc = source.GetSharedDescriptorGuard()->GetClusterDescriptor(clusterId).Clone();
   const auto &pageRange = clusterDesc.GetPageRange(columnId);
   EXPECT_GT(pageRange.GetPageInfos().size(), 1U);
   std::uint32_t firstElementInPage = 0;
   for (const auto &pi : pageRange.GetPageInfos()) {
      sealedPage.SetBuffer(nullptr);
      source.LoadSealedPage(columnId, RNTupleLocalIndex(clusterId, firstElementInPage), sealedPage);
      buffer = MakeUninitArray<unsigned char>(sealedPage.GetBufferSize());
      sealedPage.SetBuffer(buffer.get());
      source.LoadSealedPage(columnId, RNTupleLocalIndex(clusterId, firstElementInPage), sealedPage);
      ASSERT_GE(sealedPage.GetBufferSize(), 12U);
      ASSERT_GE(sealedPage.GetDataSize(), 4U);
      EXPECT_EQ(firstElementInPage, ReadRawInt(sealedPage.GetBuffer()));
      firstElementInPage += pi.GetNElements();
   }
}

TEST(RNTupleMerger, MergeSymmetric)
{
   // Write two test ntuples to be merged
   // These files are practically identical except that filed indices are interchanged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   // Now check some information
   // ntuple1 has 10 entries
   // ntuple2 has 10 entries
   // ntuple3 has 20 entries, first 10 identical w/ ntuple1, second 10 identical w/ ntuple2
   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      auto ntuple3 = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      ASSERT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());

      auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("foo");

      auto bar1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto bar3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("bar");

      ntuple1->LoadEntry(1);
      ntuple2->LoadEntry(1);
      ntuple3->LoadEntry(1);
      ASSERT_NE(*foo1, *foo2);
      ASSERT_EQ(*foo1, *foo3);
      ASSERT_NE(*bar1, *bar2);
      ASSERT_EQ(*bar1, *bar3);

      ntuple3->LoadEntry(11);
      ASSERT_EQ(*foo2, *foo3);
      ASSERT_EQ(*bar2, *bar3);

      ntuple1->LoadEntry(9);
      ntuple2->LoadEntry(9);
      ntuple3->LoadEntry(9);
      ASSERT_NE(*foo1, *foo2);
      ASSERT_EQ(*foo1, *foo3);
      ASSERT_NE(*bar1, *bar2);
      ASSERT_EQ(*bar1, *bar3);

      ntuple3->LoadEntry(19);
      ASSERT_EQ(*foo2, *foo3);
      ASSERT_EQ(*bar2, *bar3);
   }
}

TEST(RNTupleMerger, MergeAsymmetric1)
{
   // Write two test ntuples to be merged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // We expect this to fail in Filter and Strict mode since the fields between the sources do NOT match
      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("missing the following field"));
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("missing the following field"));
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }
}

TEST(RNTupleMerger, MergeAsymmetric2)
{
   // Write two test ntuples to be merged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // We expect this to fail in Filter and Strict mode since the fields between the sources do NOT match
      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("missing the following field"));
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("missing the following field"));
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }
}

TEST(RNTupleMerger, MergeAsymmetric3)
{
   // Write two test ntuples to be merged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // We expect this to succeed except in all modes except Strict.
      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("Source RNTuple has extra fields"));
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }
}

TEST(RNTupleMerger, MergeVector)
{
   // Write two test ntuples to be merged
   // These files are practically identical except that filed indices are interchanged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::vector<int>>("foo");
      auto fieldBar = model->MakeField<std::vector<int>>("bar");
      auto opts = RNTupleWriteOptions();
      opts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), opts);
      for (size_t i = 0; i < 10; ++i) {
         fieldFoo->clear();
         fieldBar->clear();
         fieldFoo->push_back(i * 123);
         fieldFoo->push_back(i * 456);
         fieldBar->push_back(i * 789);
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<std::vector<int>>("bar");
      auto fieldFoo = model->MakeField<std::vector<int>>("foo");
      auto opts = RNTupleWriteOptions();
      opts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), opts);
      for (size_t i = 0; i < 10; ++i) {
         fieldFoo->clear();
         fieldBar->clear();
         fieldFoo->push_back(i * 321);
         fieldBar->push_back(i * 654);
         fieldBar->push_back(i * 987);
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
      FileRaii fileGuard3("test_ntuple_merge_out.root");
      {
         // Gather the input sources
         std::vector<std::unique_ptr<RPageSource>> sources;
         sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
         sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
         std::vector<RPageSource *> sourcePtrs;
         for (const auto &s : sources) {
            sourcePtrs.push_back(s.get());
         }

         // Create the output
         auto opts = RNTupleWriteOptions();
         opts.SetCompression(0);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), opts);

         RNTupleMergeOptions mopts;
         mopts.fMergingMode = mmode;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, mopts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }

      // Now check some information
      // ntuple1 has 10 entries
      // ntuple2 has 10 entries
      // ntuple3 has 20 entries, first 10 identical w/ ntuple1, second 10 identical w/ ntuple2
      {
         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
         auto ntuple3 = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
         ASSERT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());

         auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("foo");
         auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("foo");
         auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("foo");

         auto bar1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("bar");
         auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("bar");
         auto bar3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<int>>("bar");

         ntuple1->LoadEntry(1);
         ntuple2->LoadEntry(1);
         ntuple3->LoadEntry(1);
         ASSERT_NE(foo1->size(), foo2->size());
         ASSERT_EQ(foo1->size(), foo3->size());
         ASSERT_NE(bar1->size(), bar2->size());
         ASSERT_EQ(bar1->size(), bar3->size());
         ASSERT_EQ(foo1->at(0), foo3->at(0));
         ASSERT_EQ(foo1->at(1), foo3->at(1));
         ASSERT_NE(foo1->at(0), foo2->at(0));
         ASSERT_EQ(bar1->at(0), bar3->at(0));
         ASSERT_NE(bar1->at(0), bar2->at(0));
         ASSERT_NE(bar2->at(0), bar3->at(0));

         ntuple3->LoadEntry(11);
         ASSERT_NE(foo1->size(), foo3->size());
         ASSERT_EQ(foo2->size(), foo3->size());
         ASSERT_NE(bar1->size(), bar3->size());
         ASSERT_EQ(bar2->size(), bar3->size());
         ASSERT_NE(foo1->at(0), foo2->at(0));
         ASSERT_NE(foo1->at(0), foo3->at(0));
         ASSERT_EQ(foo2->at(0), foo3->at(0));
         ASSERT_NE(bar1->at(0), bar2->at(0));
         ASSERT_NE(bar1->at(0), bar3->at(0));
         ASSERT_EQ(bar2->at(0), bar3->at(0));
         ASSERT_EQ(bar2->at(1), bar3->at(1));
      }
   }
}

TEST(RNTupleMerger, MergeInconsistentTypes)
{
   // Write two test ntuples to be merged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::string>("foo");
      *fieldFoo = "0";
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = std::to_string(i * 123);
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<float>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 5.67;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Create the output
      // We expect this to fail since the fields between the sources do NOT match
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(res);
         if (res.GetError()) {
            EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("type incompatible"));
         }
      }
   }
}

TEST(RNTupleMerger, MergeThroughTFileMerger)
{
   // Write two test ntuples to be merged
   // These files are practically identical except that filed indices are interchanged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs through TFileMerger
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      TFileMerger merger;
      merger.AddFile(fileGuard1.GetPath().c_str());
      merger.AddFile(fileGuard2.GetPath().c_str());
      merger.OutputFile(fileGuard3.GetPath().c_str());
      merger.PartialMerge(); // Merge closes and deletes the output
   }

   // Now check some information
   // ntuple1 has 10 entries
   // ntuple2 has 10 entries
   // ntuple3 has 20 entries, first 10 identical w/ ntuple1, second 10 identical w/ ntuple2
   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      auto ntuple3 = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      ASSERT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());

      auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("foo");

      auto bar1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto bar3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("bar");

      ntuple1->LoadEntry(1);
      ntuple2->LoadEntry(1);
      ntuple3->LoadEntry(1);
      ASSERT_NE(*foo1, *foo2);
      ASSERT_EQ(*foo1, *foo3);
      ASSERT_NE(*bar1, *bar2);
      ASSERT_EQ(*bar1, *bar3);

      ntuple3->LoadEntry(11);
      ASSERT_EQ(*foo2, *foo3);
      ASSERT_EQ(*bar2, *bar3);

      ntuple1->LoadEntry(9);
      ntuple2->LoadEntry(9);
      ntuple3->LoadEntry(9);
      ASSERT_NE(*foo1, *foo2);
      ASSERT_EQ(*foo1, *foo3);
      ASSERT_NE(*bar1, *bar2);
      ASSERT_EQ(*bar1, *bar3);

      ntuple3->LoadEntry(19);
      ASSERT_EQ(*foo2, *foo3);
      ASSERT_EQ(*bar2, *bar3);
   }
}

TEST(RNTupleMerger, MergeThroughTFileMergerWithoutPageChecksums)
{
   FileRaii fileGuard1("test_ntuple_merge_no_checksum_1.root");
   FileRaii fileGuard2("test_ntuple_merge_no_checksum_2.root");

   auto writeNtuple = [](const std::string &path, int offset) {
      auto model = RNTupleModel::Create();
      auto field = model->MakeField<int>("value");

      RNTupleWriteOptions options;
      options.SetCompression(0);
      options.SetEnablePageChecksums(false);

      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", path, options);

      for (int i = 0; i < 10; ++i) {
         *field = offset + i;
         writer->Fill();
      }
   };

   writeNtuple(fileGuard1.GetPath(), 0);
   writeNtuple(fileGuard2.GetPath(), 100);

   FileRaii fileGuardOut("test_ntuple_merge_no_checksum_out.root");
   {
      CheckDiagsRAII diagsRaii;
      diagsRaii.requiredDiag(kWarning, "ROOT.NTuple.Merge", "disabling same-page merging", false);
      TFileMerger merger;
      merger.AddFile(fileGuard1.GetPath().c_str());
      merger.AddFile(fileGuard2.GetPath().c_str());
      merger.OutputFile(fileGuardOut.GetPath().c_str(), "RECREATE", 0);
      ASSERT_TRUE(merger.PartialMerge());
   }

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   ASSERT_EQ(20u, reader->GetNEntries());

   auto values = reader->GetView<int>("value");
   for (int i = 0; i < 10; ++i) {
      EXPECT_EQ(i, values(i));
      EXPECT_EQ(100 + i, values(10 + i));
   }
}

TEST(RNTupleMerger, MergeThroughTFileMergerWithMixedPageChecksums)
{
   FileRaii fileGuard1("test_ntuple_merge_mixed_checksum_1.root");
   FileRaii fileGuard2("test_ntuple_merge_mixed_checksum_2.root");

   auto writeNtuple = [](const std::string &path, int offset, bool enableChecksums) {
      auto model = RNTupleModel::Create();
      auto field = model->MakeField<int>("value");

      RNTupleWriteOptions options;
      options.SetCompression(0);
      options.SetEnablePageChecksums(enableChecksums);

      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", path, options);

      for (int i = 0; i < 10; ++i) {
         *field = offset + i;
         writer->Fill();
      }
   };

   writeNtuple(fileGuard1.GetPath(), 0, false);
   writeNtuple(fileGuard2.GetPath(), 100, true);

   for (bool reverseOrder : {false, true}) {
      FileRaii fileGuardOut("test_ntuple_merge_mixed_checksum_out.root");

      {
         CheckDiagsRAII diagsRaii;
         diagsRaii.requiredDiag(kWarning, "ROOT.NTuple.Merge", "disabling same-page merging", false);
         TFileMerger merger;
         merger.AddFile((reverseOrder ? fileGuard2.GetPath() : fileGuard1.GetPath()).c_str());
         merger.AddFile((reverseOrder ? fileGuard1.GetPath() : fileGuard2.GetPath()).c_str());
         merger.OutputFile(fileGuardOut.GetPath().c_str(), "RECREATE", 0);
         ASSERT_TRUE(merger.PartialMerge());
      }

      auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      ASSERT_EQ(20u, reader->GetNEntries());

      auto values = reader->GetView<int>("value");
      for (int i = 0; i < 10; ++i) {
         EXPECT_EQ(reverseOrder ? 100 + i : i, values(i));
         EXPECT_EQ(reverseOrder ? i : 100 + i, values(10 + i));
      }
   }
}

TEST(RNTupleMerger, MergeThroughTFileMergerIncremental)
{
   // Write two test ntuples to be merged
   // These files are practically identical except that filed indices are interchanged
   FileRaii fileGuardIn("test_ntuple_merge_in.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuardIn.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuardOut("test_ntuple_merge_out.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuardOut.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   {
      // Now merge the inputs through TFileMerger
      TFileMerger merger;
      merger.AddFile(fileGuardIn.GetPath().c_str());
      merger.OutputFile(fileGuardOut.GetPath().c_str(), "UPDATE");
      merger.PartialMerge(); // Merge closes and deletes the output
   }

   // Now check some information
   // ntupleIn has 10 entries
   // ntupleOut has 20 entries, second 10 identical w/ ntupleIn
   {
      auto ntupleIn = RNTupleReader::Open("ntuple", fileGuardIn.GetPath());
      auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      ASSERT_EQ(2 * ntupleIn->GetNEntries(), ntupleOut->GetNEntries());

      auto fooIn = ntupleIn->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto fooOut = ntupleOut->GetModel().GetDefaultEntry().GetPtr<int>("foo");

      auto barIn = ntupleIn->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto barOut = ntupleOut->GetModel().GetDefaultEntry().GetPtr<int>("bar");

      ntupleIn->LoadEntry(1);
      ntupleOut->LoadEntry(1);
      ASSERT_NE(*fooIn, *fooOut);
      ASSERT_EQ(*fooOut, 567);
      ASSERT_NE(*barIn, *barOut);
      ASSERT_EQ(*barOut, 765);

      ntupleOut->LoadEntry(11);
      ASSERT_EQ(*fooIn, *fooOut);
      ASSERT_EQ(*barIn, *barOut);

      ntupleIn->LoadEntry(9);
      ntupleOut->LoadEntry(9);
      ASSERT_NE(*fooIn, *fooOut);
      ASSERT_EQ(*fooOut, 9 * 567);
      ASSERT_NE(*barIn, *barOut);
      ASSERT_EQ(*barOut, 9 * 765);

      ntupleOut->LoadEntry(19);
      ASSERT_EQ(*fooIn, *fooOut);
      ASSERT_EQ(*barIn, *barOut);
   }
}

TEST(RNTupleMerger, MergeThroughTFileMergerKey)
{
   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kError, "ROOT.NTuple.Merge", "Output file already has key, but not of type RNTuple!");
   diags.requiredDiag(kError, "TFileMerger", "Could NOT merge RNTuples!");
   diags.requiredDiag(kError, "TFileMerger", "error during merge of your ROOT files");

   // Write an ntuple to be merged, but the output file already has a key of the same name.
   FileRaii fileGuardIn("test_ntuple_merge_in.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuardIn.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuardOut("test_ntuple_merge_out.root");
   {
      std::unique_ptr<TFile> file(TFile::Open(fileGuardOut.GetPath().c_str(), "RECREATE"));
      std::string ntuple = "ntuple";
      file->WriteObject(&ntuple, ntuple.c_str());
   }

   // Now merge the input
   {
      TFileMerger merger;
      merger.AddFile(fileGuardIn.GetPath().c_str());
      merger.OutputFile(fileGuardOut.GetPath().c_str(), "UPDATE");
      merger.PartialMerge();
   }
}

TEST(RNTupleMerger, MergeThroughTBufferMerger)
{
   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kWarning, "TBufferMergerFile", "not attached to the directory", false);

   FileRaii fileGuard("test_ntuple_merge_TBufferMerger.root");

   static constexpr int NumFiles = 10;
   {
      ROOT::TBufferMerger merger(fileGuard.GetPath().c_str());

      for (int i = 0; i < NumFiles; i++) {
         auto file1 = merger.GetFile();

         auto model = RNTupleModel::Create();
         *model->MakeField<float>("pt") = 42.0;
         auto writer = RNTupleWriter::Append(std::move(model), "ntpl", *file1);
         writer->Fill();
      }
   }

   auto reader = RNTupleReader::Open("ntpl", fileGuard.GetPath());
   EXPECT_EQ(reader->GetDescriptor().GetNClusters(), 10);
   EXPECT_EQ(reader->GetNEntries(), 10);
}

static bool VerifyPageCompression(const std::string_view fileName, std::uint32_t expectedComp)
{
   // Check that the advertised compression is correct
   bool ok = true;
   {
      RNTupleReadOptions opts;
      opts.SetMetadataMode(RNTupleReadOptions::EMetadataMode::kEager);
      auto reader = RNTupleReader::Open("ntuple", fileName, opts);
      auto compSettings = *reader->GetDescriptor().GetClusterDescriptor(0).GetColumnRange(0).GetCompressionSettings();
      if (compSettings != expectedComp) {
         std::cerr << "Advertised compression is wrong: " << compSettings << " instead of " << expectedComp << "\n";
         ok = false;
      }
   }

   // Check that the actual compression is correct
   auto source = RPageSource::Create("ntuple", fileName);
   source->Attach();
   ROOT::Internal::RSealedPage sealedPage;
   source->LoadSealedPage(0, {0, 0}, sealedPage);
   auto buffer = MakeUninitArray<unsigned char>(sealedPage.GetBufferSize());
   sealedPage.SetBuffer(buffer.get());
   source->LoadSealedPage(0, {0, 0}, sealedPage);

   std::uint32_t compAlgo =
      R__getCompressionAlgorithm((const unsigned char *)sealedPage.GetBuffer(), sealedPage.GetDataSize());
   if (compAlgo == ROOT::RCompressionSetting::EAlgorithm::kUndefined)
      compAlgo = 0;
   if (compAlgo != (expectedComp / 100)) {
      if (compAlgo == 0) {
         // This page might be uncompressed because compressing it wouldn't have saved space: check if that's the case.
         const auto nbytesComp =
            RNTupleCompressor::Zip(sealedPage.GetBuffer(), sealedPage.GetDataSize(), expectedComp, buffer.get());
         if (nbytesComp == sealedPage.GetDataSize()) {
            // Yep, the page was uncompressible. Accept that and return true.
            return true;
         }
         // Not good, the page should have been compressed! Fall through and follow the usual error flow.
      }
      std::cerr << "Actual compression is wrong: " << compAlgo << " instead of " << (expectedComp / 100) << "\n";
      ok = false;
   }
   return ok;
}

TEST(RNTupleMerger, ChangeCompression)
{
   FileRaii fileGuard("test_ntuple_merge_changecomp_in.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard.GetPath());
      for (size_t i = 0; i < 1000; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   constexpr auto kNewComp = 404;
   FileRaii fileGuardOutChecksum("test_ntuple_merge_changecomp_out.root");
   FileRaii fileGuardOutNoChecksum("test_ntuple_merge_changecomp_out_nock.root");
   FileRaii fileGuardOutDiffComp("test_ntuple_merge_changecomp_out_diff.root");
   FileRaii fileGuardOutUncomp("test_ntuple_merge_changecomp_out_uncomp.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Create the output
      auto writeOpts = RNTupleWriteOptions{};
      writeOpts.SetEnablePageChecksums(true);
      auto destinationDifferentComp =
         std::make_unique<RPageSinkFile>("ntuple", fileGuardOutDiffComp.GetPath(), writeOpts);
      writeOpts.SetCompression(kNewComp);
      auto destinationChecksum = std::make_unique<RPageSinkFile>("ntuple", fileGuardOutChecksum.GetPath(), writeOpts);
      auto destinationNoChecksum =
         std::make_unique<RPageSinkFile>("ntuple", fileGuardOutNoChecksum.GetPath(), writeOpts);
      writeOpts.SetCompression(0);
      auto destinationUncomp = std::make_unique<RPageSinkFile>("ntuple", fileGuardOutUncomp.GetPath(), writeOpts);
      writeOpts.SetEnablePageChecksums(false);

      auto opts = RNTupleMergeOptions{};
      opts.fCompressionSettings = kNewComp;
      {
         RNTupleMerger merger{std::move(destinationDifferentComp)};
         // This should fail because we specified a different compression than the sink
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         RNTupleMerger merger{std::move(destinationChecksum)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         RNTupleMerger merger{std::move(destinationNoChecksum)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         opts.fCompressionSettings = 0;
         RNTupleMerger merger{std::move(destinationUncomp)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   // Check that compression is the right one
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutChecksum.GetPath(), kNewComp));
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutNoChecksum.GetPath(), kNewComp));
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutUncomp.GetPath(), 0));
}

TEST(RNTupleMerger, ChangeCompressionLowPrecision)
{
   FileRaii input("test_ntuple_merge_changecomp_lowprecision_in.root");
   FileRaii output("test_ntuple_merge_changecomp_lowprecision_out.root");
   {
      auto model = RNTupleModel::Create();
      auto truncated = std::make_unique<RField<float>>("truncated");
      truncated->SetTruncated(20);
      model->AddField(std::move(truncated));
      auto quantized = std::make_unique<RField<float>>("quantized");
      quantized->SetQuantized(20, {0., 20.});
      model->AddField(std::move(quantized));
      RNTupleWriteOptions writeOptions;
      writeOptions.SetCompression(505);
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", input.GetPath(), writeOptions);
      auto truncatedValue = writer->GetModel().GetDefaultEntry().GetPtr<float>("truncated");
      auto quantizedValue = writer->GetModel().GetDefaultEntry().GetPtr<float>("quantized");
      for (unsigned int i = 0; i < 1000; ++i) {
         *truncatedValue = *quantizedValue = (i % 100) / 7.f;
         writer->Fill();
      }
   }

   auto source = RPageSource::Create("ntuple", input.GetPath());
   std::vector<RPageSource *> sources{source.get()};
   RNTupleWriteOptions writeOptions;
   writeOptions.SetCompression(101);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", output.GetPath(), writeOptions);
   RNTupleMerger merger{std::move(destination)};
   RNTupleMergeOptions mergeOptions;
   mergeOptions.fCompressionSettings = 101;
   auto result = merger.Merge(sources, mergeOptions);
   ASSERT_TRUE(bool(result)) << result.GetError()->GetReport();

   auto original = RNTupleReader::Open("ntuple", input.GetPath());
   auto merged = RNTupleReader::Open("ntuple", output.GetPath());
   ASSERT_EQ(original->GetNEntries(), merged->GetNEntries());
   for (const auto *name : {"truncated", "quantized"}) {
      SCOPED_TRACE(name);
      auto originalValue = original->GetView<float>(name);
      auto mergedValue = merged->GetView<float>(name);
      for (auto i : original->GetEntryRange()) {
         SCOPED_TRACE(i);
         EXPECT_EQ(originalValue(i), mergedValue(i));
      }
   }
}

TEST(RNTupleMerger, ChangeCompressionMixed)
{
   FileRaii fileGuard("test_ntuple_merge_changecomp_mixed_in.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::string>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard.GetPath());
      // Craft the input so that we have one column that ends up compressed (the indices) and one that is not (the
      // chars)
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = (char)(i + 'A');
         ntuple->Fill();
      }
   }

   FileRaii fileGuardOutChecksum("test_ntuple_merge_changecomp_mixed_out.root");
   FileRaii fileGuardOutDiffComp("test_ntuple_merge_changecomp_mixed_out_diff.root");
   FileRaii fileGuardOutNoChecksum("test_ntuple_merge_changecomp_mixed_out_nock.root");
   FileRaii fileGuardOutUncomp("test_ntuple_merge_changecomp_mixed_out_uncomp.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Create the output
      auto writeOpts = RNTupleWriteOptions{};
      writeOpts.SetEnablePageChecksums(true);
      auto destinationChecksum = std::make_unique<RPageSinkFile>("ntuple", fileGuardOutChecksum.GetPath(), writeOpts);
      auto destinationNoChecksum =
         std::make_unique<RPageSinkFile>("ntuple", fileGuardOutNoChecksum.GetPath(), writeOpts);
      writeOpts.SetCompression(101);
      auto destinationDifferentComp =
         std::make_unique<RPageSinkFile>("ntuple", fileGuardOutDiffComp.GetPath(), writeOpts);
      writeOpts.SetCompression(0);
      auto destinationUncomp = std::make_unique<RPageSinkFile>("ntuple", fileGuardOutUncomp.GetPath(), writeOpts);
      writeOpts.SetEnablePageChecksums(false);

      auto opts = RNTupleMergeOptions{};
      {
         RNTupleMerger merger{std::move(destinationChecksum)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         RNTupleMerger merger{std::move(destinationNoChecksum)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         opts.fCompressionSettings = 101;
         RNTupleMerger merger{std::move(destinationDifferentComp)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         opts.fCompressionSettings = 0;
         RNTupleMerger merger{std::move(destinationUncomp)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   // Check that compression is the right one
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutChecksum.GetPath(), 505));
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutNoChecksum.GetPath(), 505));
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutDiffComp.GetPath(), 101));
   EXPECT_TRUE(VerifyPageCompression(fileGuardOutUncomp.GetPath(), 0));
}

TEST(RNTupleMerger, MergeLateModelExtension)
{
   // Write two test ntuples to be merged, with different models.
   // Use EMergingMode::kUnion so the output ntuple has all the fields of its inputs.
   FileRaii fileGuard1("test_ntuple_merge_lmext_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::unordered_map<std::string, int>>("foo");
      auto fieldVfoo = model->MakeField<std::vector<int>[3]>("vfoo");
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), RNTupleWriteOptions());
      for (size_t i = 0; i < 10; ++i) {
         fieldFoo->insert(std::make_pair(std::to_string(i), i * 123));
         fieldVfoo[0] = {(int)i * 123};
         fieldVfoo[2] = {(int)i * 345};
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_lmext_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBaz = model->MakeField<int>("baz");
      auto fieldFoo = model->MakeField<std::unordered_map<std::string, int>>("foo");
      auto fieldQux = model->MakeField<int>("qux");
      auto fieldVfoo = model->MakeField<std::vector<int>[3]>("vfoo");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), wopts);
      for (size_t i = 0; i < 10; ++i) {
         *fieldBaz = i * 567;
         fieldFoo->insert(std::make_pair(std::to_string(i), i * 765));
         fieldVfoo[0] = {(int)i * 765};
         fieldVfoo[2] = {(int)i * 987};
         *fieldQux = i * 777;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_lmext_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Create the output
      RNTupleWriteOptions wopts;
      wopts.SetCompression(0);
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), wopts);

      auto opts = RNTupleMergeOptions{};
      opts.fCompressionSettings = 0;
      opts.fMergingMode = ENTupleMergingMode::kUnion;
      RNTupleMerger merger{std::move(destination)};
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }

   {
      auto ntuple = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      EXPECT_EQ(ntuple->GetNEntries(), 20);
      auto foo = ntuple->GetModel().GetDefaultEntry().GetPtr<std::unordered_map<std::string, int>>("foo");
      auto vfoo = ntuple->GetModel().GetDefaultEntry().GetPtr<std::vector<int>[3]>("vfoo");
      auto bar = ntuple->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto baz = ntuple->GetModel().GetDefaultEntry().GetPtr<int>("baz");
      auto qux = ntuple->GetModel().GetDefaultEntry().GetPtr<int>("qux");

      for (int i = 0; i < 10; ++i) {
         ntuple->LoadEntry(i);
         ASSERT_EQ((*foo)[std::to_string(i)], i * 123);
         ASSERT_EQ(vfoo[0][0], i * 123);
         ASSERT_EQ(vfoo[2][0], i * 345);
         ASSERT_TRUE(vfoo[1].empty());
         ASSERT_EQ(*bar, i * 321);
         ASSERT_EQ(*baz, 0);
         ASSERT_EQ(*qux, 0);
      }
      for (int i = 10; i < 20; ++i) {
         ntuple->LoadEntry(i);
         ASSERT_EQ((*foo)[std::to_string(i - 10)], (i - 10) * 765);
         ASSERT_EQ(vfoo[0][0], (i - 10) * 765);
         ASSERT_EQ(vfoo[2][0], (i - 10) * 987);
         ASSERT_TRUE(vfoo[1].empty());
         ASSERT_EQ(*bar, 0);
         ASSERT_EQ(*baz, (i - 10) * 567);
         ASSERT_EQ(*qux, (i - 10) * 777);
      }
   }
}

TEST(RNTupleMerger, MergeCompression)
{
   // Verify that the compression of the output rntuple is the one we ask for
   FileRaii fileGuard1("test_ntuple_merge_comp_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto writeOpts = RNTupleWriteOptions();
      writeOpts.SetCompression(505);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), writeOpts);
      for (size_t i = 0; i < 100; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_comp_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto writeOpts = RNTupleWriteOptions();
      writeOpts.SetCompression(404);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), writeOpts);
      for (size_t i = 0; i < 100; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   const auto kOutCompSettings = ROOT::RCompressionSetting::EDefaults::kUseCompiledDefault;
   FileRaii fileGuard3("test_ntuple_merge_comp_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto wopts = RNTupleWriteOptions();
         wopts.SetCompression(kOutCompSettings);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), wopts);
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         opts.fCompressionSettings = kOutCompSettings;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   EXPECT_TRUE(VerifyPageCompression(fileGuard3.GetPath(), kOutCompSettings));

   {
      FileRaii fileGuard4("test_ntuple_merge_comp_out_tfilemerger.root");
      auto nt1 = std::unique_ptr<TFile>(TFile::Open(fileGuard1.GetPath().c_str()));
      auto nt2 = std::unique_ptr<TFile>(TFile::Open(fileGuard2.GetPath().c_str()));
      TFileMerger fileMerger(kFALSE, kFALSE);
      fileMerger.OutputFile(fileGuard4.GetPath().c_str(), "RECREATE", kOutCompSettings);
      fileMerger.AddFile(nt1.get());
      fileMerger.AddFile(nt2.get());
      fileMerger.Merge();

      EXPECT_TRUE(VerifyPageCompression(fileGuard4.GetPath(), kOutCompSettings));
   }
}

TEST(RNTupleMerger, DifferentCompatibleRepresentations)
{
   // Verify that we can merge two RNTuples with fields that have different, but compatible, column representations.
   FileRaii fileGuard1("test_ntuple_merge_diff_rep_in_1.root");

   auto model = RNTupleModel::Create();
   auto pFoo = model->MakeField<double>("foo");
   auto clonedModel = model->Clone();
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(0);
   {
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), wopts);
      for (size_t i = 0; i < 10; ++i) {
         *pFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_diff_rep_in_2.root");

   {
      auto &fieldFooDbl = clonedModel->GetMutableField("foo");
      fieldFooDbl.SetColumnRepresentatives({{ROOT::ENTupleColumnType::kReal32}});
      auto ntuple = RNTupleWriter::Recreate(std::move(clonedModel), "ntuple", fileGuard2.GetPath(), wopts);
      auto e = ntuple->CreateEntry();
      auto pFoo2 = e->GetPtr<double>("foo");
      for (size_t i = 0; i < 10; ++i) {
         *pFoo2 = i * 567;
         ntuple->Fill(*e);
      }
   }

   // Now merge the inputs. Do both with and without compression change
   FileRaii fileGuard3("test_ntuple_merge_diff_rep_out1.root");
   FileRaii fileGuard4("test_ntuple_merge_diff_rep_out2.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      auto sourcePtrs2 = sourcePtrs;

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), wopts);
         auto opts = RNTupleMergeOptions();
         opts.fCompressionSettings = 0;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard4.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }
}

TEST(RNTupleMerger, MultipleRepresentations)
{
   // verify that we properly handle ntuples with multiple column representations
   FileRaii fileGuard1("test_ntuple_merge_multirep_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_multirep_in_2.root");

   {
      auto model = RNTupleModel::Create();
      auto fldPx = std::make_unique<RField<float>>("px");
      fldPx->SetColumnRepresentatives({{ROOT::ENTupleColumnType::kReal32}, {ROOT::ENTupleColumnType::kReal16}});
      model->AddField(std::move(fldPx));
      auto ptrPx = model->GetDefaultEntry().GetPtr<float>("px");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      *ptrPx = 1.0;
      writer->Fill();
      writer->CommitCluster();
      ROOT::Internal::RFieldRepresentationModifier::SetPrimaryColumnRepresentation(
         const_cast<RFieldBase &>(writer->GetModel().GetConstField("px")), 1);
      *ptrPx = 2.0;
      writer->Fill();
   }
   {
      auto model = RNTupleModel::Create();
      auto fldPx = std::make_unique<RField<float>>("px");
      fldPx->SetColumnRepresentatives({{ROOT::ENTupleColumnType::kSplitReal32}, {ROOT::ENTupleColumnType::kReal32}});
      model->AddField(std::move(fldPx));
      auto ptrPx = model->GetDefaultEntry().GetPtr<float>("px");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      *ptrPx = 1.0;
      writer->Fill();
      writer->CommitCluster();
      ROOT::Internal::RFieldRepresentationModifier::SetPrimaryColumnRepresentation(
         const_cast<RFieldBase &>(writer->GetModel().GetConstField("px")), 1);
      *ptrPx = 2.0;
      writer->Fill();
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_multirep_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      auto sourcePtrs2 = sourcePtrs;

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         auto opts = RNTupleMergeOptions();
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }
}

TEST(RNTupleMerger, MultipleRepresentations2)
{
   // Like MultipleRepresentations but using fields with increased cardinality
   FileRaii fileGuard1("test_ntuple_merge_multirep2_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_multirep2_in_2.root");

   using Tuple_t = std::tuple<std::int32_t, std::int64_t, std::int8_t>;
   {
      auto model = RNTupleModel::Create();
      auto fldStr = std::make_unique<RField<std::string>>("str");
      auto fldTuple = std::make_unique<RField<Tuple_t>>("tuple");
      fldStr->SetColumnRepresentatives({{ROOT::ENTupleColumnType::kIndex64, ROOT::ENTupleColumnType::kChar}});
      model->AddField(std::move(fldStr));
      model->AddField(std::move(fldTuple));
      auto ptrStr = model->GetDefaultEntry().GetPtr<std::string>("str");
      auto ptrTuple = model->GetDefaultEntry().GetPtr<Tuple_t>("tuple");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      *ptrStr = "1";
      *ptrTuple = {32, 64, 8};
      writer->Fill();
      writer->CommitCluster();
      *ptrStr = "2";
      *ptrTuple = {64, 128, 16};
      writer->Fill();
   }
   {
      auto model = RNTupleModel::Create();
      auto fldStr = std::make_unique<RField<std::string>>("str");
      auto fldTuple = std::make_unique<RField<Tuple_t>>("tuple");
      fldStr->SetColumnRepresentatives({{ROOT::ENTupleColumnType::kSplitIndex64, ROOT::ENTupleColumnType::kChar}});
      model->AddField(std::move(fldStr));
      model->AddField(std::move(fldTuple));
      auto ptrStr = model->GetDefaultEntry().GetPtr<std::string>("str");
      auto ptrTuple = model->GetDefaultEntry().GetPtr<Tuple_t>("tuple");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      *ptrStr = "3";
      *ptrTuple = {96, 192, 24};
      writer->Fill();
      writer->CommitCluster();
      *ptrStr = "4";
      *ptrTuple = {128, 256, 32};
      writer->Fill();
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_multirep2_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      auto sourcePtrs2 = sourcePtrs;

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         auto opts = RNTupleMergeOptions();
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 4);
   auto viewStr = reader->GetView<std::string>("str");
   auto viewTuple = reader->GetView<Tuple_t>("tuple");
   EXPECT_EQ(viewStr(0), "1");
   EXPECT_EQ(viewStr(1), "2");
   EXPECT_EQ(viewStr(2), "3");
   EXPECT_EQ(viewStr(3), "4");
   auto t = [](auto a, auto b, auto c) { return std::make_tuple(a, b, c); };
   EXPECT_EQ(viewTuple(0), t(32, 64, 8));
   EXPECT_EQ(viewTuple(1), t(64, 128, 16));
   EXPECT_EQ(viewTuple(2), t(96, 192, 24));
   EXPECT_EQ(viewTuple(3), t(128, 256, 32));
}

TEST(RNTupleMerger, Double32)
{
   // Verify that we can merge two RNTuples with fields that have different, but compatible, column representations.
   FileRaii fileGuard1("test_ntuple_merge_d32_in_1.root");

   {
      auto model = RNTupleModel::Create();
      auto pFoo = model->MakeField<Double32_t>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *pFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_d32_in_2.root");

   {
      auto model = RNTupleModel::Create();
      auto pFoo = model->MakeField<double>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *pFoo = i * 321;
         ntuple->Fill();
      }
   }

   // Now merge the inputs. Do both with and without compression change
   FileRaii fileGuard3("test_ntuple_merge_d32_out1.root");
   FileRaii fileGuard4("test_ntuple_merge_d32_out2.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      auto sourcePtrs2 = sourcePtrs;

      {
         auto wopts = RNTupleWriteOptions();
         wopts.SetCompression(0);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), wopts);
         auto opts = RNTupleMergeOptions();
         opts.fCompressionSettings = 0;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto ntuple = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
         auto foo = ntuple->GetModel().GetDefaultEntry().GetPtr<Double32_t>("foo");

         for (int i = 0; i < 10; ++i) {
            ntuple->LoadEntry(i);
            ASSERT_DOUBLE_EQ(*foo, i * 123);
         }
         for (int i = 10; i < 20; ++i) {
            ntuple->LoadEntry(i);
            ASSERT_DOUBLE_EQ(*foo, (i - 10) * 321);
         }
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard4.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto ntuple = RNTupleReader::Open("ntuple", fileGuard4.GetPath());
         auto foo = ntuple->GetModel().GetDefaultEntry().GetPtr<double>("foo");

         for (int i = 0; i < 10; ++i) {
            ntuple->LoadEntry(i);
            ASSERT_DOUBLE_EQ(*foo, i * 123);
         }
         for (int i = 10; i < 20; ++i) {
            ntuple->LoadEntry(i);
            ASSERT_DOUBLE_EQ(*foo, (i - 10) * 321);
         }
      }
   }
}

TEST(RNTupleMerger, Double32UncompressedSource)
{
   // Regression test: merging a Double32_t column that was written uncompressed (kReal32) into a compressed
   // destination must keep the source representation. AutoAdjustColumnTypes() used to overwrite the
   // representation pinned by RNTupleMerger::ExtendDestinationModel() with kSplitReal32, so the source pages
   // were then copied as raw bytes and decoded under the wrong encoding, silently yielding wrong values.
   //
   // The Double32_t field must be a late model extension field, i.e. absent from the first source's model:
   // ExtendDestinationModel() only pins representations for fields in fExtraSrcFields. A Double32_t field
   // common to all sources is never pinned, hence never clobbered.
   FileRaii fileGuard1("test_ntuple_merge_d32u_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto pE = model->MakeField<int>("e");
      auto options = RNTupleWriteOptions();
      options.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), options);
      for (size_t i = 0; i < 4; ++i) {
         *pE = 100 + i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_d32u_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto pE = model->MakeField<int>("e");
      model->AddField(RFieldBase::Create("d", "Double32_t").Unwrap());
      auto options = RNTupleWriteOptions();
      options.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), options);
      auto pD = ntuple->GetModel().GetDefaultEntry().GetPtr<double>("d");
      for (size_t i = 0; i < 4; ++i) {
         *pE = 200 + i;
         *pD = 4.5 + i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard3("test_ntuple_merge_d32u_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Merge into a compressed destination
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(505);
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), wopts);
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions opts;
      opts.fMergingMode = ENTupleMergingMode::kUnion;
      opts.fCompressionSettings = 505;
      auto res = merger.Merge(sourcePtrs, opts);
      EXPECT_TRUE(bool(res));
   }

   auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuard3.GetPath());
   EXPECT_EQ(8, reader->GetNEntries());
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32, reader->GetModel().GetConstField("d").GetColumnRepresentatives()[0][0]);
   auto pD = reader->GetModel().GetDefaultEntry().GetPtr<double>("d");
   for (size_t i = 0; i < 4; ++i) {
      reader->LoadEntry(i);
      EXPECT_DOUBLE_EQ(0.0, *pD);
   }
   for (size_t i = 4; i < 8; ++i) {
      reader->LoadEntry(i);
      EXPECT_DOUBLE_EQ(4.5 + (i - 4), *pD);
   }
}

TEST(RNTupleMerger, MergeLateExtensionReal32TruncQuant)
{
   // Regression test: truncation/quantization parameters of a late model extension field must survive
   // merging. ExtendDestinationModel() recreates the field from the descriptor and pins only the column
   // type; without restoring the parameters, the destination column gets default (for kReal32Trunc
   // out-of-range) values.
   //
   // Like Double32UncompressedSource above, the low-precision fields must be late model extension fields,
   // i.e. absent from the first source's model. Truncated/quantized fields common to all sources take a
   // different path (MatchColumnRepresentations, covered by MergeReal32Trunc/MergeReal32Quant).
   // truncF / quantD / truncVec / quantF / truncD cover float-truncation, double-quantization,
   // recursive float-truncation inside a collection, float-quantization (whose default bit width is
   // legal, so only the range is wrong), and double-truncation. The vector item field must stay
   // named "_0".
   FileRaii fileGuard1("test_ntuple_merge_late_trunc_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto pE = model->MakeField<int>("e");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 4; ++i) {
         *pE = 100 + i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_late_trunc_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto pE = model->MakeField<int>("e");
      auto fldTrunc = std::make_unique<RField<float>>("truncF");
      fldTrunc->SetTruncated(14);
      model->AddField(std::move(fldTrunc));
      auto fldQuant = std::make_unique<RField<double>>("quantD");
      fldQuant->SetQuantized(12, {0., 100.});
      model->AddField(std::move(fldQuant));
      auto truncItem = std::make_unique<RField<float>>("_0");
      truncItem->SetTruncated(14);
      model->AddField(std::make_unique<ROOT::RVectorField>("truncVec", std::move(truncItem)));
      auto fldQuantFloat = std::make_unique<RField<float>>("quantF");
      fldQuantFloat->SetQuantized(20, {0., 100.});
      model->AddField(std::move(fldQuantFloat));
      auto fldTruncDouble = std::make_unique<RField<double>>("truncD");
      fldTruncDouble->SetTruncated(14);
      model->AddField(std::move(fldTruncDouble));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto pTruncF = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("truncF");
      auto pQuantD = ntuple->GetModel().GetDefaultEntry().GetPtr<double>("quantD");
      auto pTruncVec = ntuple->GetModel().GetDefaultEntry().GetPtr<std::vector<float>>("truncVec");
      auto pQuantF = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("quantF");
      auto pTruncD = ntuple->GetModel().GetDefaultEntry().GetPtr<double>("truncD");
      for (size_t i = 0; i < 4; ++i) {
         *pE = 200 + i;
         *pTruncF = i;
         *pQuantD = 10. * i;
         pTruncVec->clear();
         pTruncVec->push_back(i);
         pTruncVec->push_back(i + 1);
         *pQuantF = 10. * i;
         *pTruncD = i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard3("test_ntuple_merge_late_trunc_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions opts;
      opts.fMergingMode = ENTupleMergingMode::kUnion;
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }

   auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuard3.GetPath());
   EXPECT_EQ(8, reader->GetNEntries());
   const auto &desc = reader->GetDescriptor();
   const auto truncFIds = desc.GetFieldDescriptor(desc.FindFieldId("truncF")).GetLogicalColumnIds();
   ASSERT_EQ(1u, truncFIds.size());
   const auto &truncCol = desc.GetColumnDescriptor(truncFIds[0]);
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32Trunc, truncCol.GetType());
   EXPECT_EQ(14, truncCol.GetBitsOnStorage());
   const auto quantDIds = desc.GetFieldDescriptor(desc.FindFieldId("quantD")).GetLogicalColumnIds();
   ASSERT_EQ(1u, quantDIds.size());
   const auto &quantCol = desc.GetColumnDescriptor(quantDIds[0]);
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32Quant, quantCol.GetType());
   EXPECT_EQ(12, quantCol.GetBitsOnStorage());
   ASSERT_TRUE(quantCol.GetValueRange().has_value());
   EXPECT_DOUBLE_EQ(0., quantCol.GetValueRange()->fMin);
   EXPECT_DOUBLE_EQ(100., quantCol.GetValueRange()->fMax);
   const auto vecLinks = desc.GetFieldDescriptor(desc.FindFieldId("truncVec")).GetLinkIds();
   ASSERT_EQ(1u, vecLinks.size());
   const auto vecItemIds = desc.GetFieldDescriptor(vecLinks[0]).GetLogicalColumnIds();
   ASSERT_EQ(1u, vecItemIds.size());
   const auto &vecItemCol = desc.GetColumnDescriptor(vecItemIds[0]);
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32Trunc, vecItemCol.GetType());
   EXPECT_EQ(14, vecItemCol.GetBitsOnStorage());
   const auto quantFIds = desc.GetFieldDescriptor(desc.FindFieldId("quantF")).GetLogicalColumnIds();
   ASSERT_EQ(1u, quantFIds.size());
   const auto &quantFloatCol = desc.GetColumnDescriptor(quantFIds[0]);
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32Quant, quantFloatCol.GetType());
   EXPECT_EQ(20, quantFloatCol.GetBitsOnStorage());
   ASSERT_TRUE(quantFloatCol.GetValueRange().has_value());
   EXPECT_DOUBLE_EQ(0., quantFloatCol.GetValueRange()->fMin);
   EXPECT_DOUBLE_EQ(100., quantFloatCol.GetValueRange()->fMax);
   const auto truncDIds = desc.GetFieldDescriptor(desc.FindFieldId("truncD")).GetLogicalColumnIds();
   ASSERT_EQ(1u, truncDIds.size());
   const auto &truncDCol = desc.GetColumnDescriptor(truncDIds[0]);
   EXPECT_EQ(ROOT::ENTupleColumnType::kReal32Trunc, truncDCol.GetType());
   EXPECT_EQ(14, truncDCol.GetBitsOnStorage());
   auto pTruncF = reader->GetModel().GetDefaultEntry().GetPtr<float>("truncF");
   auto pQuantD = reader->GetModel().GetDefaultEntry().GetPtr<double>("quantD");
   auto pTruncVec = reader->GetModel().GetDefaultEntry().GetPtr<std::vector<float>>("truncVec");
   auto pQuantF = reader->GetModel().GetDefaultEntry().GetPtr<float>("quantF");
   auto pTruncD = reader->GetModel().GetDefaultEntry().GetPtr<double>("truncD");
   // Entries 0..3 predate the extension: scalars read back zero (quantized zeros unpack to the range
   // minimum, which is 0 here) and the late collection reads back empty.
   for (size_t i = 0; i < 4; ++i) {
      reader->LoadEntry(i);
      EXPECT_FLOAT_EQ(0.0f, *pTruncF);
      EXPECT_DOUBLE_EQ(0.0, *pQuantD);
      EXPECT_TRUE(pTruncVec->empty());
      EXPECT_FLOAT_EQ(0.0f, *pQuantF);
      EXPECT_DOUBLE_EQ(0.0, *pTruncD);
   }
   for (size_t i = 4; i < 8; ++i) {
      reader->LoadEntry(i);
      EXPECT_NEAR(*pTruncF, i - 4, 0.01f);
      EXPECT_NEAR(*pQuantD, 10. * (i - 4), 0.1);
      ASSERT_EQ(2u, pTruncVec->size());
      EXPECT_NEAR(pTruncVec->at(0), i - 4, 0.01f);
      EXPECT_NEAR(pTruncVec->at(1), i - 3, 0.01f);
      EXPECT_NEAR(*pQuantF, 10. * (i - 4), 0.1);
      EXPECT_NEAR(*pTruncD, i - 4, 0.01);
   }
}

TEST(RNTupleMerger, MergeProjectedFields)
{
   // Verify that the projected fields get treated properly by the merge (i.e. we don't try and merge the alias columns
   // but we preserve the projections)
   FileRaii fileGuard1("test_ntuple_merge_proj_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto projBar = RFieldBase::Create("bar", "int").Unwrap();
      model->AddProjectedField(std::move(projBar), [](const std::string &) { return "foo"; });
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_proj_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard2.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      auto res = merger.Merge(sourcePtrs);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }

   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      ASSERT_EQ(ntuple1->GetNEntries() + ntuple1->GetNEntries(), ntuple2->GetNEntries());

      auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("foo");
      auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("foo");

      auto bar1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("bar");

      for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
         ntuple1->LoadEntry(i % ntuple1->GetNEntries());
         ntuple2->LoadEntry(i);
         ASSERT_EQ(*foo1, *foo2);
         ASSERT_EQ(*bar1, *bar2);
      }
   }
}

TEST(RNTupleMerger, MergeProjectedFieldsMultiple)
{
   // Verify that we correctly handle multiple projected fields
   FileRaii fileGuard1("test_ntuple_merge_proj_mul_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldInt = model->MakeField<int>("int");
      auto fieldFlt = model->MakeField<float>("flt");
      auto projIntProj = RFieldBase::Create("intProj", "int").Unwrap();
      model->AddProjectedField(std::move(projIntProj), [](const std::string &) { return "int"; });
      auto projFltProj = RFieldBase::Create("fltProj", "float").Unwrap();
      model->AddProjectedField(std::move(projFltProj), [](const std::string &) { return "flt"; });
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldInt = i * 123;
         *fieldFlt = i * 456;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_proj_mul_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard2.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      auto res = merger.Merge(sourcePtrs);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }

   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      ASSERT_EQ(ntuple1->GetNEntries() + ntuple1->GetNEntries(), ntuple2->GetNEntries());
      const auto &desc1 = ntuple1->GetDescriptor();
      const auto nAliasColumns1 = desc1.GetNLogicalColumns() - desc1.GetNPhysicalColumns();
      ASSERT_EQ(nAliasColumns1, 2);
      const auto &desc2 = ntuple2->GetDescriptor();
      const auto nAliasColumns2 = desc2.GetNLogicalColumns() - desc2.GetNPhysicalColumns();
      ASSERT_EQ(nAliasColumns2, 2);

      auto int1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("int");
      auto int2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("int");
      auto intProj1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("intProj");
      auto intProj2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("intProj");

      auto flt1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      auto flt2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      auto fltProj1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<float>("fltProj");
      auto fltProj2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<float>("fltProj");

      for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
         ntuple1->LoadEntry(i % ntuple1->GetNEntries());
         ntuple2->LoadEntry(i);
         ASSERT_EQ(*int1, *int2);
         ASSERT_EQ(*intProj1, *intProj2);
         ASSERT_FLOAT_EQ(*flt1, *flt2);
         ASSERT_FLOAT_EQ(*fltProj1, *fltProj2);
         ASSERT_FLOAT_EQ(*fltProj1, *flt1);
         ASSERT_FLOAT_EQ(*fltProj2, *flt2);
      }
   }
}

TEST(RNTupleMerger, MergeProjectedFieldsDifferentCompression)
{
   // Verify that we correctly handle projected fields with different compressions
   FileRaii fileGuard1("test_ntuple_merge_proj_diff_comp_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldInt = model->MakeField<int>("int");
      auto fieldFlt = model->MakeField<float>("flt");
      auto projIntProj = std::make_unique<RField<int>>("intProj");
      model->AddProjectedField(std::move(projIntProj), [](const std::string &) { return "int"; });
      auto projFltProj = std::make_unique<RField<float>>("fltProj");
      model->AddProjectedField(std::move(projFltProj), [](const std::string &) { return "flt"; });
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldInt = i * 123;
         *fieldFlt = i * 456;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_proj_diff_comp_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldInt = model->MakeField<int>("int");
      auto fieldFlt = model->MakeField<float>("flt");
      auto projIntProj = std::make_unique<RField<int>>("intProj");
      model->AddProjectedField(std::move(projIntProj), [](const std::string &) { return "int"; });
      auto projFltProj = std::make_unique<RField<float>>("fltProj");
      model->AddProjectedField(std::move(projFltProj), [](const std::string &) { return "flt"; });
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), wopts);
      for (size_t i = 0; i < 10; ++i) {
         *fieldInt = (i + 10) * 123;
         *fieldFlt = (i + 10) * 456;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard3("test_ntuple_merge_proj_diff_comp_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      auto res = merger.Merge(sourcePtrs);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }
   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      auto ntuple3 = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      EXPECT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());
      const auto &desc1 = ntuple1->GetDescriptor();
      const auto nAliasColumns1 = desc1.GetNLogicalColumns() - desc1.GetNPhysicalColumns();
      EXPECT_EQ(nAliasColumns1, 2);
      const auto &desc2 = ntuple2->GetDescriptor();
      const auto nAliasColumns2 = desc2.GetNLogicalColumns() - desc2.GetNPhysicalColumns();
      EXPECT_EQ(nAliasColumns2, 2);
      const auto &desc3 = ntuple3->GetDescriptor();
      const auto nAliasColumns3 = desc3.GetNLogicalColumns() - desc3.GetNPhysicalColumns();
      EXPECT_EQ(nAliasColumns3, 4);

      auto int1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("int");
      auto int2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("int");
      auto int3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("int");
      auto intProj1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("intProj");
      auto intProj2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("intProj");
      auto intProj3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("intProj");

      auto flt1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      auto flt2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      auto flt3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      auto fltProj1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<float>("fltProj");
      auto fltProj2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<float>("fltProj");
      auto fltProj3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<float>("fltProj");

      for (auto i = 0u; i < ntuple1->GetNEntries(); ++i) {
         ntuple1->LoadEntry(i);
         ntuple3->LoadEntry(i);
         EXPECT_EQ(*int1, *int3);
         EXPECT_EQ(*intProj1, *intProj3);
         EXPECT_FLOAT_EQ(*flt1, *flt3);
         EXPECT_FLOAT_EQ(*fltProj1, *fltProj3);
         EXPECT_FLOAT_EQ(*fltProj1, *flt1);
         EXPECT_FLOAT_EQ(*fltProj3, *flt3);
      }
      for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
         ntuple2->LoadEntry(i);
         ntuple3->LoadEntry(ntuple1->GetNEntries() + i);
         EXPECT_EQ(*int2, *int3);
         EXPECT_EQ(*intProj2, *intProj3);
         EXPECT_FLOAT_EQ(*flt2, *flt3);
         EXPECT_FLOAT_EQ(*fltProj2, *fltProj3);
         EXPECT_FLOAT_EQ(*fltProj2, *flt2);
         EXPECT_FLOAT_EQ(*fltProj3, *flt3);
      }
   }
}

TEST(RNTupleMerger, MergeProjectedFieldsOnlyFirst)
{
   // Merge two files where the first has a projection and the second doesn't, and verify that we can
   // read the data from the second file with that projection.
   FileRaii fileGuard1("test_ntuple_merge_proj_onlyfirst_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto projBar = RFieldBase::Create("bar", "int").Unwrap();
      model->AddProjectedField(std::move(projBar), [](const std::string &) { return "foo"; });
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_proj_onlyfirst_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), wopts);
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         FileRaii fileGuardOut("test_ntuple_merge_proj_onlyfirst_out.root");
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         if (mmode != ENTupleMergingMode::kUnion) {
            EXPECT_FALSE(bool(res));
            continue;
         }
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
         auto ntuple3 = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());
         const auto &desc1 = ntuple1->GetDescriptor();
         const auto &desc2 = ntuple2->GetDescriptor();
         const auto &desc3 = ntuple3->GetDescriptor();
         const auto nAliasColumns1 = desc1.GetNLogicalColumns() - desc1.GetNPhysicalColumns();
         const auto nAliasColumns2 = desc2.GetNLogicalColumns() - desc2.GetNPhysicalColumns();
         const auto nAliasColumns3 = desc3.GetNLogicalColumns() - desc3.GetNPhysicalColumns();
         EXPECT_EQ(nAliasColumns1, 1);
         EXPECT_EQ(nAliasColumns2, 0);
         // The output RNTuple has 2 alias columns because one was created by the merger to point to the extended
         // column that was added to field "foo" (since source 2 had a different encoding than source 1).
         EXPECT_EQ(nAliasColumns3, 2);

         auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("foo");
         auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<int>("foo");
         auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("foo");

         auto bar1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<int>("bar");
         auto bar3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<int>("bar");

         for (auto i = 0u; i < ntuple1->GetNEntries(); ++i) {
            ntuple1->LoadEntry(i);
            ntuple3->LoadEntry(i);
            EXPECT_EQ(*foo1, *foo3);
            EXPECT_EQ(*bar1, *foo3);
            EXPECT_EQ(*bar1, *bar3);
         }
         for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
            ntuple2->LoadEntry(i);
            ntuple3->LoadEntry(ntuple1->GetNEntries() + i);
            EXPECT_EQ(*foo2, *foo3);
            // we should be able to read the data from the second ntuple using the projection defined in the first.
            EXPECT_EQ(*foo2, *bar3);
         }
      }
   }
}

TEST(RNTupleMerger, MergeProjectedFieldsOnlySecond)
{
   // Merge two files where the second has a projection and the first doesn't, and verify that we can
   // read the data from the first file with that projection (only in union mode: in filter mode the new
   // projected field won't be added to the output)
   FileRaii fileGuard1("test_ntuple_merge_proj_onlysecond_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::vector<CustomStruct>>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < 10; ++i) {
         CustomStruct s;
         s.v1.push_back(i);
         s.s = std::to_string(i);
         *fieldFoo = {s};
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_proj_onlysecond_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::vector<CustomStruct>>("foo");
      auto projBar = RFieldBase::Create("bar", "std::vector<CustomStruct>").Unwrap();
      const auto mapping = [](const std::string &name) {
         std::string replaced = name;
         replaced.replace(0, 3, "foo");
         return replaced;
      };
      model->AddProjectedField(std::move(projBar), mapping);
      // Add a second projection to test the case of multiple projections
      auto projBaz = RFieldBase::Create("baz", "std::vector<CustomStruct>").Unwrap();
      model->AddProjectedField(std::move(projBaz), mapping);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < 10; ++i) {
         CustomStruct s;
         s.v2.push_back({(float)i});
         s.b = static_cast<std::byte>(i);
         ntuple->Fill();
      }
   }

   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         FileRaii fileGuardOut("test_ntuple_merge_proj_onlysecond_out.root");
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         if (mmode == ENTupleMergingMode::kStrict) {
            EXPECT_FALSE(bool(res));
            continue;
         }
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
         auto ntuple3 = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         ASSERT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());
         const auto &desc1 = ntuple1->GetDescriptor();
         const auto &desc2 = ntuple2->GetDescriptor();
         const auto &desc3 = ntuple3->GetDescriptor();
         const auto nAliasColumns1 = desc1.GetNLogicalColumns() - desc1.GetNPhysicalColumns();
         const auto nAliasColumns2 = desc2.GetNLogicalColumns() - desc2.GetNPhysicalColumns();
         const auto nAliasColumns3 = desc3.GetNLogicalColumns() - desc3.GetNPhysicalColumns();
         ASSERT_EQ(nAliasColumns1, 0);
         // NOTE: CustomStruct decomposes into 10 columns
         ASSERT_EQ(nAliasColumns2, 20);
         ASSERT_EQ(nAliasColumns3, 20 * (mmode == ENTupleMergingMode::kUnion));

         if (mmode == ENTupleMergingMode::kFilter) {
            auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");
            auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");
            auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");

            auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("bar");
            EXPECT_THROW(ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("bar"),
                         ROOT::RException);
            auto baz2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("baz");
            EXPECT_THROW(ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("baz"),
                         ROOT::RException);

            for (auto i = 0u; i < ntuple1->GetNEntries(); ++i) {
               ntuple1->LoadEntry(i);
               ntuple3->LoadEntry(i);
               ASSERT_EQ(*foo1, *foo3);
            }
            for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
               ntuple2->LoadEntry(i);
               ntuple3->LoadEntry(ntuple1->GetNEntries() + i);
               ASSERT_EQ(*foo2, *foo3);
               ASSERT_EQ(*bar2, *foo3);
            }
         } else {
            auto foo1 = ntuple1->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");
            auto foo2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");
            auto foo3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("foo");

            auto bar2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("bar");
            auto bar3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("bar");
            auto baz2 = ntuple2->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("baz");
            auto baz3 = ntuple3->GetModel().GetDefaultEntry().GetPtr<std::vector<CustomStruct>>("baz");

            for (auto i = 0u; i < ntuple1->GetNEntries(); ++i) {
               ntuple1->LoadEntry(i);
               ntuple3->LoadEntry(i);
               ASSERT_EQ(*foo1, *foo3);
               // we should be able to read the data from the second ntuple using the projection defined in the first.
               ASSERT_EQ(*foo1, *bar3);
               ASSERT_EQ(*foo1, *baz3);
            }
            for (auto i = 0u; i < ntuple2->GetNEntries(); ++i) {
               ntuple2->LoadEntry(i);
               ntuple3->LoadEntry(ntuple1->GetNEntries() + i);
               ASSERT_EQ(*foo2, *foo3);
               ASSERT_EQ(*bar2, *foo3);
               ASSERT_EQ(*bar2, *bar3);
               ASSERT_EQ(*baz2, *foo3);
               ASSERT_EQ(*baz2, *baz3);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeProjectedFieldsDifferent)
{
   // Merge two files where both the first and the second have a projection with the same name, but different source.
   // Should refuse to merge.
   FileRaii fileGuard1("test_ntuple_merge_proj_diff_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::vector<CustomStruct>>("foo");
      auto fieldBar = model->MakeField<std::vector<CustomStruct>>("bar");
      auto projBaz = RFieldBase::Create("baz", "std::vector<CustomStruct>").Unwrap();
      const auto mapping = [](const std::string &name) {
         std::string replaced = name;
         replaced.replace(0, 3, "bar");
         return replaced;
      };
      model->AddProjectedField(std::move(projBaz), mapping);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < 10; ++i) {
         CustomStruct s;
         s.v1.push_back(i);
         s.s = std::to_string(i);
         *fieldFoo = {s};
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_proj_diff_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<std::vector<CustomStruct>>("foo");
      auto fieldBar = model->MakeField<std::vector<CustomStruct>>("bar");
      auto projBaz = RFieldBase::Create("baz", "std::vector<CustomStruct>").Unwrap();
      const auto mapping = [](const std::string &name) {
         std::string replaced = name;
         replaced.replace(0, 3, "foo");
         return replaced;
      };
      model->AddProjectedField(std::move(projBaz), mapping);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < 10; ++i) {
         CustomStruct s;
         s.v2.push_back({(float)i});
         s.b = static_cast<std::byte>(i);
         ntuple->Fill();
      }
   }

   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         FileRaii fileGuardOut("test_ntuple_merge_proj_diff_out.root");
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_FALSE(bool(res));
         EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("projected to a different field"));
      }
   }
}

struct RNTupleMergerCheckEncoding : public ::testing::TestWithParam<std::tuple<int, int, int, bool>> {};

TEST_P(RNTupleMergerCheckEncoding, CorrectEncoding)
{
   const auto [compInput0, compInput1, compOutput, useDefaultComp] = GetParam();
   int expectedComp = useDefaultComp ? 505 : compOutput;

   // Verify that if the encoding of the inputs' fields is properly converted to match the output file's compression
   // (e.g. if we merge a compressed RNTuple with SplitInts and output to an uncompressed one, these should map to
   // Ints).
   FileRaii fileGuard1("test_ntuple_merger_enc_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldInt = model->MakeField<int>("int");
      auto fieldFloat = model->MakeField<float>("float");
      auto fieldVec = model->MakeField<std::vector<size_t>>("vec");
      auto writeOpts = RNTupleWriteOptions();
      writeOpts.SetCompression(compInput0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath(), writeOpts);
      for (size_t i = 0; i < 100; ++i) {
         *fieldInt = i * 123;
         *fieldFloat = i * 123;
         *fieldVec = std::vector<size_t>{i, 2 * i, 3 * i};
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merger_enc_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFloat = model->MakeField<float>("float");
      auto fieldVec = model->MakeField<std::vector<size_t>>("vec");
      auto fieldInt = model->MakeField<int>("int");
      auto writeOpts = RNTupleWriteOptions();
      writeOpts.SetCompression(compInput1);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath(), writeOpts);
      for (size_t i = 0; i < 100; ++i) {
         *fieldInt = i * 567;
         *fieldFloat = i * 567;
         *fieldVec = std::vector<size_t>{4 * i, 5 * i, 6 * i};
         ntuple->Fill();
      }
   }

   FileRaii fileGuard3("test_ntuple_merger_enc_out_3.root");
   {
      auto nt1 = std::unique_ptr<TFile>(TFile::Open(fileGuard1.GetPath().c_str()));
      auto nt2 = std::unique_ptr<TFile>(TFile::Open(fileGuard2.GetPath().c_str()));
      TFileMerger fileMerger(kFALSE, kFALSE);
      fileMerger.OutputFile(fileGuard3.GetPath().c_str(), "RECREATE", compOutput);
      fileMerger.AddFile(nt1.get());
      fileMerger.AddFile(nt2.get());
      // If `useDefaultComp` is true, it's as if we were calling hadd without a -f* flag
      if (useDefaultComp)
         fileMerger.SetMergeOptions(TString("DefaultCompression"));
      fileMerger.Merge();

      EXPECT_TRUE(VerifyPageCompression(fileGuard3.GetPath(), expectedComp));
   }

   {
      auto reader = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      auto pInt = reader->GetView<int>("int");
      auto pFloat = reader->GetView<float>("float");
      auto pVec = reader->GetView<std::vector<size_t>>("vec");

      for (size_t i = 0; i < 100; ++i) {
         EXPECT_EQ(pInt(i), i * 123);
         EXPECT_FLOAT_EQ(pFloat(i), i * 123);
         std::vector<size_t> v{i, 2 * i, 3 * i};
         EXPECT_EQ(pVec(i), v);
      }
      for (size_t j = 100; j < 200; ++j) {
         size_t i = j - 100;
         EXPECT_EQ(pInt(j), i * 567);
         EXPECT_FLOAT_EQ(pFloat(j), i * 567);
         std::vector<size_t> v{4 * i, 5 * i, 6 * i};
         EXPECT_EQ(pVec(j), v);
      }
   }
}

INSTANTIATE_TEST_SUITE_P(Seq, RNTupleMergerCheckEncoding,
                         ::testing::Combine(
                            // compression of source 1
                            ::testing::Values(0, 101, 207, 404, 505),
                            // compression of source 2
                            ::testing::Values(0, 101, 207, 404, 505),
                            // compression of output TFile
                            ::testing::Values(0, 101, 207, 404, 505),
                            // use default compression
                            ::testing::Values(true, false)));

TEST(RNTupleMerger, MergeAsymmetric1TFileMerger)
{
   // Exactly the same test as MergeAsymmetric1, but passing through TFileMerger.

   // Write two test ntuples to be merged
   FileRaii fileGuard1("test_ntuple_merge_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *fieldBar = i * 765;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // We expect this to fail in Filter and Strict mode since the fields between the sources do NOT match
      {
         auto nt1 = std::unique_ptr<TFile>(TFile::Open(fileGuard1.GetPath().c_str()));
         auto nt2 = std::unique_ptr<TFile>(TFile::Open(fileGuard2.GetPath().c_str()));
         TFileMerger fileMerger(kFALSE, kFALSE);
         fileMerger.OutputFile(fileGuard3.GetPath().c_str(), "RECREATE");
         fileMerger.AddFile(nt1.get());
         fileMerger.AddFile(nt2.get());
         fileMerger.SetMergeOptions(TString("rntuple.MergingMode=Filter"));
         CheckDiagsRAII diags;
         diags.requiredDiag(kError, "TFileMerger::Merge", "error during merge", false);
         diags.requiredDiag(kError, "ROOT.NTuple.Merge", "missing the following field", false);
         diags.requiredDiag(kError, "TFileMerger::MergeRecursive", "Could NOT merge RNTuples!", false);
         auto res = fileMerger.Merge();
         EXPECT_FALSE(res);
      }
      {
         auto nt1 = std::unique_ptr<TFile>(TFile::Open(fileGuard1.GetPath().c_str()));
         auto nt2 = std::unique_ptr<TFile>(TFile::Open(fileGuard2.GetPath().c_str()));
         TFileMerger fileMerger(kFALSE, kFALSE);
         fileMerger.OutputFile(fileGuard3.GetPath().c_str(), "RECREATE");
         fileMerger.AddFile(nt1.get());
         fileMerger.AddFile(nt2.get());
         fileMerger.SetMergeOptions(TString("rntuple.MergingMode=Strict"));
         CheckDiagsRAII diags;
         diags.requiredDiag(kError, "TFileMerger::Merge", "error during merge", false);
         diags.requiredDiag(kError, "ROOT.NTuple.Merge", "missing the following field", false);
         diags.requiredDiag(kError, "TFileMerger::MergeRecursive", "Could NOT merge RNTuples!", false);
         auto res = fileMerger.Merge();
         EXPECT_FALSE(res);
      }
      {
         auto nt1 = std::unique_ptr<TFile>(TFile::Open(fileGuard1.GetPath().c_str()));
         auto nt2 = std::unique_ptr<TFile>(TFile::Open(fileGuard2.GetPath().c_str()));
         TFileMerger fileMerger(kFALSE, kFALSE);
         fileMerger.OutputFile(fileGuard3.GetPath().c_str(), "RECREATE");
         fileMerger.AddFile(nt1.get());
         fileMerger.AddFile(nt2.get());
         fileMerger.SetMergeOptions(TString("rntuple.MergingMode=Union"));
         CheckDiagsRAII diags;
         auto res = fileMerger.Merge();
         EXPECT_TRUE(res);
      }
   }
}

TEST(RNTupleMerger, SkipMissing)
{
   // Try merging various files, some containing RNTuples and some not; verify that we ignore the ones that don't.
   std::vector<FileRaii> fileGuards;
   for (int i = 0; i < 6; ++i) {
      auto &fileGuard =
         fileGuards.emplace_back(std::string("test_ntuple_merge_skipmissing_") + std::to_string(i) + ".root");

      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      if (i % 2) {
         auto model = RNTupleModel::Create();
         auto p = model->MakeField<std::string>("s");
         auto writer = RNTupleWriter::Append(std::move(model), "ntpl", *file);
         for (int j = 0; j < 10; ++j) {
            *p = std::to_string(j + i);
            writer->Fill();
         }
      } else {
         auto tree = std::make_unique<TTree>("tree", "tree");
         std::string s;
         tree->Branch("s", &s);
         for (int j = 0; j < 10; ++j) {
            s = std::to_string(j + i);
            tree->Fill();
         }
         tree->Write();
      }
   }

   FileRaii fileOut("test_ntuple_merge_skipmissing_out.root");
   TFileMerger merger;
   merger.OutputFile(fileOut.GetPath().c_str());
   for (const auto &file : fileGuards) {
      merger.AddFile(file.GetPath().c_str());
   }

   bool ok = merger.PartialMerge();
   EXPECT_TRUE(ok);
}

struct RNTupleMergerZeroPages : public ::testing::TestWithParam<std::string> {};

TEST_P(RNTupleMergerZeroPages, MissingField)
{
   const auto encoding = GetParam();
   auto check = [&](auto sample) {
      using T = decltype(sample);
      FileRaii first("test_ntuple_merge_zero_pages_first.root");
      FileRaii middle("test_ntuple_merge_zero_pages_middle.root");
      FileRaii last("test_ntuple_merge_zero_pages_last.root");
      FileRaii output("test_ntuple_merge_zero_pages_output.root");
      const std::array<const FileRaii *, 3> files{&first, &middle, &last};
      constexpr unsigned int nEntriesPerSource = 20;
      for (unsigned int source = 0; source < files.size(); ++source) {
         auto model = RNTupleModel::Create();
         auto entry = model->MakeField<unsigned int>("entry");
         if (source != 1) {
            auto field = std::make_unique<RField<T>>("value");
            if constexpr (std::is_same_v<T, float>) {
               if (encoding == "Real16")
                  field->SetHalfPrecision();
               else if (encoding == "Real32Trunc")
                  field->SetTruncated(20);
               else
                  field->SetQuantized(20, {0., 64.});
            }
            model->AddField(std::move(field));
         }
         auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", files[source]->GetPath());
         std::shared_ptr<T> value;
         if (source != 1)
            value = writer->GetModel().GetDefaultEntry().template GetPtr<T>("value");
         for (unsigned int i = 0; i < nEntriesPerSource; ++i) {
            *entry = source * nEntriesPerSource + i;
            if (value)
               *value = T(*entry + 1);
            writer->Fill();
         }
      }

      std::vector<std::unique_ptr<RPageSource>> sources;
      std::vector<RPageSource *> sourcePtrs;
      for (const auto *file : files) {
         sources.push_back(RPageSource::Create("ntuple", file->GetPath()));
         sourcePtrs.push_back(sources.back().get());
      }
      auto destination = std::make_unique<RPageSinkFile>("ntuple", output.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions options;
      options.fMergingMode = ENTupleMergingMode::kUnion;
      auto result = merger.Merge(sourcePtrs, options);
      ASSERT_TRUE(bool(result)) << result.GetError()->GetReport();

      RNTupleReadOptions readOpts;
      readOpts.SetMetadataMode(RNTupleReadOptions::EMetadataMode::kEager);
      auto reader = RNTupleReader::Open("ntuple", output.GetPath(), readOpts);
      ASSERT_EQ(3 * nEntriesPerSource, reader->GetNEntries());
      const auto &descriptor = reader->GetDescriptor();
      const auto &field = descriptor.GetFieldDescriptor(descriptor.FindFieldId("value"));
      ASSERT_EQ(1u, field.GetLogicalColumnIds().size());
      const auto columnId = field.GetLogicalColumnIds()[0];
      const auto repetitions = std::max<std::uint64_t>(field.GetNRepetitions(), 1);
      ASSERT_EQ(3u, descriptor.GetNActiveClusters());
      for (const auto &cluster : descriptor.GetActiveClusterIterable()) {
         ASSERT_EQ(cluster.GetNEntries() * repetitions, cluster.GetColumnRange(columnId).GetNElements());
      }
      auto value = reader->GetModel().GetDefaultEntry().template GetPtr<T>("value");
      for (auto i : reader->GetEntryRange()) {
         SCOPED_TRACE(i);
         reader->LoadEntry(i);
         const auto expected = (i >= nEntriesPerSource && i < 2 * nEntriesPerSource) ? T{} : T(i + 1);
         if constexpr (std::is_same_v<T, float>)
            EXPECT_NEAR(expected, *value, 0.001f);
         else
            EXPECT_EQ(expected, *value);
      }
   };
   if (encoding == "Bool")
      check(bool{});
   else if (encoding == "Bitset8")
      check(std::bitset<8>{});
   else
      check(float{});
}

INSTANTIATE_TEST_SUITE_P(Encoded, RNTupleMergerZeroPages,
                         ::testing::Values("Bool", "Bitset8", "Real16", "Real32Trunc", "Real32Quant"),
                         [](const auto &testParam) { return testParam.param; });

TEST(RNTupleMerger, MissingQuantizedFieldOutsideZeroRange)
{
   FileRaii first("test_ntuple_merge_zero_quant_first.root");
   FileRaii middle("test_ntuple_merge_zero_quant_middle.root");
   FileRaii last("test_ntuple_merge_zero_quant_last.root");
   FileRaii output("test_ntuple_merge_zero_quant_output.root");
   const std::array<const FileRaii *, 3> files{&first, &middle, &last};
   for (unsigned int source = 0; source < files.size(); ++source) {
      auto model = RNTupleModel::Create();
      model->MakeField<int>("entry");
      if (source != 1) {
         auto field = std::make_unique<RField<float>>("value");
         field->SetQuantized(20, {1., 64.});
         model->AddField(std::move(field));
      }
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", files[source]->GetPath());
      if (source != 1)
         *writer->GetModel().GetDefaultEntry().GetPtr<float>("value") = 10.;
      writer->Fill();
   }
   std::vector<std::unique_ptr<RPageSource>> sources;
   std::vector<RPageSource *> sourcePtrs;
   for (const auto *file : files) {
      sources.push_back(RPageSource::Create("ntuple", file->GetPath()));
      sourcePtrs.push_back(sources.back().get());
   }
   auto destination = std::make_unique<RPageSinkFile>("ntuple", output.GetPath(), RNTupleWriteOptions());
   RNTupleMerger merger{std::move(destination)};
   RNTupleMergeOptions options;
   options.fMergingMode = ENTupleMergingMode::kUnion;
   auto result = merger.Merge(sourcePtrs, options);
   ASSERT_FALSE(bool(result));
   EXPECT_THAT(result.GetError()->GetReport(), testing::HasSubstr("cannot generate default values for field `value`"));
   EXPECT_THAT(result.GetError()->GetReport(), testing::HasSubstr("quantization"));
}

struct RNTupleMergerDeferredZeroPages : public ::testing::TestWithParam<std::tuple<std::string, bool>> {};

TEST_P(RNTupleMergerDeferredZeroPages, SecondSource)
{
   const auto &param = GetParam();
   const auto &type = std::get<0>(param);
   const auto &twoClusters = std::get<1>(param);
   auto check = [&](auto sample) {
      using T = decltype(sample);
      auto setValue = [](T &value, unsigned int entry) {
         if constexpr (std::is_same_v<T, std::array<float, 3>>)
            value = {float(entry + 1), float(entry + 2), float(entry + 3)};
         else
            value = T(entry + 1);
      };
      FileRaii first("test_ntuple_merge_deferred_zero_first.root");
      FileRaii second("test_ntuple_merge_deferred_zero_second.root");
      FileRaii output("test_ntuple_merge_deferred_zero_output.root");
      constexpr unsigned int nEntriesPerSource = 10;
      constexpr unsigned int firstDeferredEntry = 5;
      {
         auto model = RNTupleModel::Create();
         model->MakeField<int>("entry");
         auto value = model->MakeField<T>("value");
         auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", first.GetPath());
         for (unsigned int i = 0; i < nEntriesPerSource; ++i) {
            setValue(*value, i);
            writer->Fill();
         }
      }
      {
         auto model = RNTupleModel::Create();
         model->MakeField<int>("entry");
         auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", second.GetPath());
         for (unsigned int i = 0; i < firstDeferredEntry; ++i)
            writer->Fill();
         if (twoClusters)
            writer->CommitCluster();
         auto updater = writer->CreateModelUpdater();
         updater->BeginUpdate();
         updater->AddField(std::make_unique<RField<T>>("value"));
         updater->CommitUpdate();
         auto value = writer->GetModel().GetDefaultEntry().template GetPtr<T>("value");
         for (unsigned int i = firstDeferredEntry; i < nEntriesPerSource; ++i) {
            setValue(*value, nEntriesPerSource + i);
            writer->Fill();
         }
      }

      auto firstSource = RPageSource::Create("ntuple", first.GetPath());
      auto secondSource = RPageSource::Create("ntuple", second.GetPath());
      std::vector<RPageSource *> sources{firstSource.get(), secondSource.get()};
      auto destination = std::make_unique<RPageSinkFile>("ntuple", output.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions options;
      options.fMergingMode = ENTupleMergingMode::kUnion;
      auto result = merger.Merge(sources, options);
      ASSERT_TRUE(bool(result)) << result.GetError()->GetReport();

      RNTupleReadOptions readOpts;
      readOpts.SetMetadataMode(RNTupleReadOptions::EMetadataMode::kEager);
      auto reader = RNTupleReader::Open("ntuple", output.GetPath(), readOpts);
      ASSERT_EQ(2 * nEntriesPerSource, reader->GetNEntries());
      const auto &descriptor = reader->GetDescriptor();
      const auto fieldId = descriptor.FindFieldId(type == "Array3" ? "value._0" : "value");
      const auto &field = descriptor.GetFieldDescriptor(fieldId);
      ASSERT_EQ(1u, field.GetLogicalColumnIds().size());
      const auto columnId = field.GetLogicalColumnIds()[0];
      const auto repetitions = type == "Array3" ? 3u : (type == "Bitset8" ? 8u : 1u);
      ASSERT_EQ(twoClusters ? 3u : 2u, descriptor.GetNActiveClusters());
      for (const auto &cluster : descriptor.GetActiveClusterIterable()) {
         ASSERT_EQ(cluster.GetNEntries() * repetitions, cluster.GetColumnRange(columnId).GetNElements());
      }
      auto value = reader->GetModel().GetDefaultEntry().template GetPtr<T>("value");
      for (auto i : reader->GetEntryRange()) {
         SCOPED_TRACE(i);
         T expected{};
         if (i < nEntriesPerSource || i >= nEntriesPerSource + firstDeferredEntry)
            setValue(expected, i);
         reader->LoadEntry(i);
         EXPECT_EQ(expected, *value);
      }
   };
   if (type == "Array3")
      check(std::array<float, 3>{});
   else if (type == "Bitset8")
      check(std::bitset<8>{});
   else
      check(bool{});
}

INSTANTIATE_TEST_SUITE_P(Repeated, RNTupleMergerDeferredZeroPages,
                         ::testing::Combine(::testing::Values("Array3", "Bitset8", "Bool"), ::testing::Bool()),
                         [](const auto &testParam) {
                            return std::get<0>(testParam.param) +
                                   (std::get<1>(testParam.param) ? "TwoClusters" : "OneCluster");
                         });

struct RNTupleMergerDeferred : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(RNTupleMergerDeferred, MergeSecondDeferred)
{
   // Try merging 2 RNTuples, the first having a regular column "flt" and the second having a deferred column "flt".
   // Verify that the merged file contains the expected values.
   FileRaii fileGuard1("test_ntuple_merge_second_deferred_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_second_deferred_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with regular field "flt"
   {
      auto model = RNTupleModel::Create();
      auto pFlt = model->MakeField<float>("flt");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt = i;
         writer->Fill();
      }
   }

   // Second RNTuple with deferred field "flt"
   {
      auto model = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model->MakeField<int>("int");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = nEntriesPerFile + i;
         writer->Fill();
      }
      auto updater = writer->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt = writer->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = nEntriesPerFile + i;
         *pFlt = nEntriesPerFile + i;
         writer->Fill();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_second_deferred_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = ((int)i >= nEntriesPerFile && (int)i < nEntriesPerFile + firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i >= nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST_P(RNTupleMergerDeferred, MergeSecondDeferredTwoClusters)
{
   // Like MergeSecondDeferred but the deferred column in the second rntuple appears in a different cluster
   FileRaii fileGuard1("test_ntuple_merge_second_deferred_2clusters_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_second_deferred_2clusters_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with regular field "flt"
   {
      auto model = RNTupleModel::Create();
      auto pFlt = model->MakeField<float>("flt");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt = i;
         writer->Fill();
      }
   }

   // Second RNTuple with deferred field "flt"
   {
      auto model = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model->MakeField<int>("int");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = nEntriesPerFile + i;
         writer->Fill();
      }
      writer->CommitCluster();
      auto updater = writer->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt = writer->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = nEntriesPerFile + i;
         *pFlt = nEntriesPerFile + i;
         writer->Fill();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_second_deferred_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = ((int)i >= nEntriesPerFile && (int)i < nEntriesPerFile + firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i >= nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST_P(RNTupleMergerDeferred, MergeSecondDeferredTwoClustersUnaligned)
{
   // Like MergeSecondDeferredTwoClusters but the deferred column is not aligned with cluster boundaries
   FileRaii fileGuard1("test_ntuple_merge_second_deferred_2clusters_unaligned_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_second_deferred_2clusters_unaligned_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto nEntriesPerCluster = 4;
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with regular field "flt"
   {
      auto model = RNTupleModel::Create();
      auto pFlt = model->MakeField<float>("flt");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt = i;
         writer->Fill();
         if (i % nEntriesPerCluster == 0) {
            writer->CommitCluster();
         }
      }
   }

   // Second RNTuple with deferred field "flt"
   {
      auto model = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model->MakeField<int>("int");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = nEntriesPerFile + i;
         writer->Fill();
         if (i > 0 && i % nEntriesPerCluster == 0) {
            writer->CommitCluster();
         }
      }
      auto updater = writer->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt = writer->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = nEntriesPerFile + i;
         *pFlt = nEntriesPerFile + i;
         writer->Fill();
         if (i % nEntriesPerCluster == 0) {
            writer->CommitCluster();
         }
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_second_deferred_unaligned_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = ((int)i >= nEntriesPerFile && (int)i < nEntriesPerFile + firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i >= nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST_P(RNTupleMergerDeferred, MergeFirstDeferred)
{
   // Try merging 2 RNTuples, the first having a late model extended field "flt" (with a deferred column) and the second
   // having a regular field "flt". Verify that the merged file contains the expected values.
   FileRaii fileGuard1("test_ntuple_merge_deferred_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_deferred_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with deferred field "flt"
   {
      auto model1 = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model1->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto writer1 = RNTupleWriter::Recreate(std::move(model1), "ntuple", fileGuard1.GetPath(), wopts);
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = i;
         writer1->Fill();
      }
      auto updater = writer1->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt1 = writer1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = i;
         *pFlt1 = i;
         writer1->Fill();
      }
   }

   // Second RNTuple with regular field "flt"
   {
      auto model2 = RNTupleModel::Create();
      auto pFlt2 = model2->MakeField<float>("flt");
      auto writer2 = RNTupleWriter::Recreate(std::move(model2), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt2 = nEntriesPerFile + i;
         writer2->Fill();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_deferred_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = (i < firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i < nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST_P(RNTupleMergerDeferred, MergeFirstDeferredTwoClusters)
{
   // Like MergeFirstDeferred but the deferred column in the first rntuple appears in a different cluster
   FileRaii fileGuard1("test_ntuple_merge_deferred_2clusters_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_deferred_2clusters_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with deferred field "flt"
   {
      auto model1 = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model1->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto writer1 = RNTupleWriter::Recreate(std::move(model1), "ntuple", fileGuard1.GetPath(), wopts);
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = i;
         writer1->Fill();
      }
      writer1->CommitCluster();
      auto updater = writer1->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt1 = writer1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = i;
         *pFlt1 = i;
         writer1->Fill();
      }
   }

   // Second RNTuple with regular field "flt"
   {
      auto model2 = RNTupleModel::Create();
      auto pFlt2 = model2->MakeField<float>("flt");
      auto writer2 = RNTupleWriter::Recreate(std::move(model2), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt2 = nEntriesPerFile + i;
         writer2->Fill();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_deferred_2clusters_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = (i < firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i < nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST_P(RNTupleMergerDeferred, MergeFirstDeferredTwoClustersUnaligned)
{
   // Like MergeFirstDeferredTwoClusters but the deferred column doesn't align to a cluster boundary
   FileRaii fileGuard1("test_ntuple_merge_deferred_2clusters_unaligned_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_deferred_2clusters_unaligned_in_2.root");

   const auto [nEntriesPerFile, outComp] = GetParam();
   constexpr auto nEntriesPerCluster = 4;
   constexpr auto firstDeferredIdx = 5;
   assert(nEntriesPerFile > firstDeferredIdx);

   // First RNTuple with late model extended field "flt"
   {
      auto model1 = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model1->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto writer1 = RNTupleWriter::Recreate(std::move(model1), "ntuple", fileGuard1.GetPath(), wopts);
      for (int i = 0; i < firstDeferredIdx; ++i) {
         *pInt = i;
         writer1->Fill();
         if (i == nEntriesPerCluster)
            writer1->CommitCluster();
      }
      auto updater = writer1->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt1 = writer1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = firstDeferredIdx; i < nEntriesPerFile; ++i) {
         *pInt = i;
         *pFlt1 = i;
         writer1->Fill();
         if (i % nEntriesPerCluster == 0)
            writer1->CommitCluster();
      }
   }

   // Second RNTuple with regular field "flt"
   {
      auto model2 = RNTupleModel::Create();
      auto pFlt2 = model2->MakeField<float>("flt");
      auto writer2 = RNTupleWriter::Recreate(std::move(model2), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < nEntriesPerFile; ++i) {
         *pFlt2 = nEntriesPerFile + i;
         writer2->Fill();
         if (i % nEntriesPerCluster == 0)
            writer2->CommitCluster();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_deferred_2clusters_unaligned_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(outComp);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 2 * nEntriesPerFile);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i = 0u; i < reader->GetNEntries(); ++i) {
      reader->LoadEntry(i);
      float expectedFlt = (i < firstDeferredIdx) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = ((int)i < nEntriesPerFile) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

INSTANTIATE_TEST_SUITE_P(Seq, RNTupleMergerDeferred,
                         testing::Combine(
                            // number of entries
                            testing::Values(6, 10, 100),
                            // compression
                            testing::Values(0, 505)));

TEST(RNTupleMerger, MergeDeferredAdvanced)
{
   // Try merging 3 RNTuples, the first 2 having a late-model extended field "flt" (where the second one has a deferred
   // column) and the third having a regular field "flt". Verify that the merged file contains the expected values.
   FileRaii fileGuard1("test_ntuple_merge_deferred_adv_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_deferred_adv_in_2.root");
   FileRaii fileGuard3("test_ntuple_merge_deferred_adv_in_3.root");

   // First RNTuple with late model extended field "flt" (column is not deferred because it's still entry 0)
   {
      auto model1 = RNTupleModel::Create();
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto tfile = TFile::Open(fileGuard1.GetPath().c_str(), "RECREATE");
      auto writer1 = RNTupleWriter::Append(std::move(model1), "ntuple", *tfile, wopts);
      auto updater = writer1->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt1 = writer1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *pFlt1 = i;
         writer1->Fill();
      }
   }

   // Second RNTuple with late model extended field "flt"
   {
      auto model2 = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model2->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto writer2 = RNTupleWriter::Recreate(std::move(model2), "ntuple", fileGuard2.GetPath(), wopts);
      for (int i = 0; i < 5; ++i) {
         *pInt = 10 + i;
         writer2->Fill();
      }
      auto updater = writer2->CreateModelUpdater();
      updater->BeginUpdate();
      updater->AddField(RFieldBase::Create("flt", "float").Unwrap());
      updater->CommitUpdate();
      auto pFlt2 = writer2->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 5; i < 10; ++i) {
         *pInt = 10 + i;
         *pFlt2 = 10 + i;
         writer2->Fill();
      }
   }

   // Third RNTuple with regular field "flt"
   {
      auto model3 = RNTupleModel::Create();
      auto pFlt3 = model3->MakeField<float>("flt");
      auto writer3 = RNTupleWriter::Recreate(std::move(model3), "ntuple", fileGuard3.GetPath());
      for (int i = 0; i < 10; ++i) {
         *pFlt3 = 20 + i;
         writer3->Fill();
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard3.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_deferred_adv_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(0);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 30);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i : reader->GetEntryRange()) {
      reader->LoadEntry(i);
      float expectedFlt = (i >= 10 && i < 15) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = (i >= 10 && i < 20) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST(RNTupleMerger, MergeDeferredAdvanced2)
{
   // Like MergeDeferredAdvanced, but make sure the fields have different column types so that the merging produces
   // a late-extended column.
   FileRaii fileGuard1("test_ntuple_merge_deferred_adv2_in_1.root");
   FileRaii fileGuard2("test_ntuple_merge_deferred_adv2_in_2.root");

   // First RNTuple with late model extended field "flt" (column is not deferred because it's still entry 0)
   {
      auto model1 = RNTupleModel::Create();
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto tfile = TFile::Open(fileGuard1.GetPath().c_str(), "RECREATE");
      auto writer1 = RNTupleWriter::Append(std::move(model1), "ntuple", *tfile, wopts);
      auto updater = writer1->CreateModelUpdater();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetHalfPrecision();
      updater->BeginUpdate();
      updater->AddField(std::move(field));
      updater->CommitUpdate();
      auto pFlt1 = writer1->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *pFlt1 = i;
         writer1->Fill();
      }
   }

   // Second RNTuple with late model extended field "flt"
   {
      auto model2 = RNTupleModel::Create();
      // Add a non-late model extended field so we can write some entries before we extend the model and obtain
      // actual deferred columns in the extension header.
      auto pInt = model2->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto writer2 = RNTupleWriter::Recreate(std::move(model2), "ntuple", fileGuard2.GetPath(), wopts);
      for (int i = 0; i < 5; ++i) {
         *pInt = 10 + i;
         writer2->Fill();
      }
      auto updater = writer2->CreateModelUpdater();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetColumnRepresentatives({{ROOT::ENTupleColumnType::kReal32}, {ROOT::ENTupleColumnType::kSplitReal32}});
      updater->BeginUpdate();
      updater->AddField(std::move(field));
      updater->CommitUpdate();
      auto pFlt2 = writer2->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 5; i < 10; ++i) {
         *pInt = 10 + i;
         *pFlt2 = 10 + i;
         writer2->Fill();
         if (i == 7) {
            writer2->CommitCluster();
            auto &fld = const_cast<ROOT::RFieldBase &>(writer2->GetModel().GetConstField("flt"));
            ROOT::Internal::RFieldRepresentationModifier::SetPrimaryColumnRepresentation(fld, 1);
         }
      }
   }

   // Now merge them
   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   FileRaii fileGuardOut("test_ntuple_merge_deferred_adv2_out.root");
   auto wopts = RNTupleWriteOptions();
   wopts.SetCompression(0);
   auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
   RNTupleMerger merger{std::move(destination)};
   auto opts = RNTupleMergeOptions();
   opts.fMergingMode = ENTupleMergingMode::kUnion;
   auto res = merger.Merge(sourcePtrs, opts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();

   auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 20);

   auto pInt = reader->GetModel().GetDefaultEntry().GetPtr<int>("int");
   auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
   for (auto i : reader->GetEntryRange()) {
      reader->LoadEntry(i);
      float expectedFlt = (i >= 10 && i < 15) ? 0 : i;
      EXPECT_FLOAT_EQ(*pFlt, expectedFlt);
      int expectedInt = (i >= 10 && i < 20) * i;
      EXPECT_EQ(*pInt, expectedInt);
   }
}

TEST(RNTupleMerger, MergeIncrementalLMExt)
{
   // Create the input files:
   // File 0: f_0: int
   // File 1: f_0: int, f_1: float
   // File 2: f_0: int, f_1: float, f_2: string
   // File 3: f_0: int, f_1: float, f_2: string, f_3: int
   // ...
   // each file has 5 entries.
   std::vector<FileRaii> inputFiles;
   const auto nInputs = 12;
   auto model = RNTupleModel::Create();
   for (int fileIdx = 0; fileIdx < nInputs; ++fileIdx) {
      auto &fileGuard =
         inputFiles.emplace_back(std::string("test_ntuple_merge_incr_lmext_in_") + std::to_string(fileIdx) + ".root");

      // Each input gets a different model, so we can exercise the late model extension.
      // Just to have some variation, use different types depending on the field index
      const auto fieldName = std::string("f_") + std::to_string(fileIdx);
      switch (fileIdx % 3) {
      case 0: model->MakeField<int>(fieldName); break;
      case 1: model->MakeField<float>(fieldName); break;
      default: model->MakeField<std::string>(fieldName);
      }

      auto writer = RNTupleWriter::Recreate(model->Clone(), "ntpl", fileGuard.GetPath());

      // Fill the RNTuple with nFills per field
      const auto nFills = 5;
      const auto &entry = writer->GetModel().GetDefaultEntry();
      for (int fillIdx = 0; fillIdx < nFills; ++fillIdx) {
         for (int fieldIdx = 0; fieldIdx < fileIdx + 1; ++fieldIdx) {
            const auto fldName = std::string("f_") + std::to_string(fieldIdx);
            switch (fieldIdx % 3) {
            case 0: *entry.GetPtr<int>(fldName) = fileIdx + fillIdx + fieldIdx; break;
            case 1: *entry.GetPtr<float>(fldName) = fileIdx + fillIdx + fieldIdx; break;
            default: *entry.GetPtr<std::string>(fldName) = std::to_string(fileIdx + fillIdx + fieldIdx);
            }
         }
         writer->Fill();
      }
   }

   // Incrementally merge the inputs
   FileRaii fileGuard("test_ntuple_merge_incr_lmext.root");
   const auto compression = 0;

   {
      TFileMerger merger(kFALSE, kFALSE);
      merger.OutputFile(fileGuard.GetPath().c_str(), "RECREATE", compression);
      merger.SetMergeOptions(TString("rntuple.MergingMode=Union"));

      for (int i = 0; i < nInputs; ++i) {
         auto tfile = std::unique_ptr<TFile>(TFile::Open(inputFiles[i].GetPath().c_str(), "READ"));
         merger.AddFile(tfile.get());
         bool result =
            merger.PartialMerge(TFileMerger::kIncremental | TFileMerger::kNonResetable | TFileMerger::kKeepCompression);
         ASSERT_TRUE(result);
      }
   }

   // Now verify that the output file contains all the expected data.
   {
      auto reader = RNTupleReader::Open("ntpl", fileGuard.GetPath());
      const auto &desc = reader->GetDescriptor();
      for (int i = 0; i < nInputs; ++i) {
         const auto fieldId = desc.FindFieldId(std::string("f_") + std::to_string(i));
         EXPECT_NE(fieldId, ROOT::kInvalidDescriptorId);
         const auto &fdesc = desc.GetFieldDescriptor(fieldId);
         for (const auto &colId : fdesc.GetLogicalColumnIds()) {
            const auto &cdesc = desc.GetColumnDescriptor(colId);
            EXPECT_EQ(cdesc.GetFirstElementIndex(), (cdesc.GetIndex() == 0) * i * 5);
         }
      }

      // Merging always produces 1 cluster group.
      EXPECT_EQ(desc.GetNClusterGroups(), 1);
      // Merging doesn't change the number of clusters.
      EXPECT_EQ(desc.GetNClusters(), nInputs);

      const auto *xHeader = desc.GetHeaderExtension();
      EXPECT_NE(xHeader, nullptr);
      // All fields but the first should be in the extension header.
      EXPECT_EQ(xHeader->GetNFields(), nInputs - 1);

      RNTupleView<int> v_int[] = {
         reader->GetView<int>("f_0"),
         reader->GetView<int>("f_3"),
         reader->GetView<int>("f_6"),
         reader->GetView<int>("f_9"),
      };
      RNTupleView<float> v_float[] = {
         reader->GetView<float>("f_1"),
         reader->GetView<float>("f_4"),
         reader->GetView<float>("f_7"),
         reader->GetView<float>("f_10"),
      };
      RNTupleView<std::string> v_string[] = {
         reader->GetView<std::string>("f_2"),
         reader->GetView<std::string>("f_5"),
         reader->GetView<std::string>("f_8"),
         reader->GetView<std::string>("f_11"),
      };
      for (auto entryId : reader->GetEntryRange()) {
         int fileIdx = entryId / 5;
         int localEntryId = entryId % 5;

         for (int i = 0; i < nInputs / 3; ++i) {
            auto x0 = v_int[i](entryId);
            int expected_x0 = (entryId >= 15u * i) * (fileIdx + localEntryId + i * 3);
            EXPECT_EQ(x0, expected_x0);

            auto x1 = v_float[i](entryId);
            float expected_x1 = (entryId >= 5 + 15u * i) * (fileIdx + localEntryId + i * 3 + 1);
            EXPECT_FLOAT_EQ(x1, expected_x1);

            auto x2 = v_string[i](entryId);
            std::string expected_x2 =
               (entryId >= 10 + 15u * i) ? std::to_string(fileIdx + localEntryId + i * 3 + 2) : "";
            EXPECT_EQ(x2, expected_x2);
         }
      }
   }
}

TEST(RNTupleMerger, MergeIncrementalLMExtMemFile)
{
   // Same as MergeIncrementalLMExt but using TMemFiles
   std::vector<std::unique_ptr<TMemFile>> inputFiles;
   const auto nInputs = 12;
   auto model = RNTupleModel::Create();
   for (int fileIdx = 0; fileIdx < nInputs; ++fileIdx) {
      auto &file =
         inputFiles.emplace_back(new TMemFile((std::string("memFile_") + std::to_string(fileIdx)).c_str(), "CREATE"));

      // Each input gets a different model, so we can exercise the late model extension.
      // Just to have some variation, use different types depending on the field index
      const auto fieldName = std::string("f_") + std::to_string(fileIdx);
      switch (fileIdx % 3) {
      case 0: model->MakeField<int>(fieldName); break;
      case 1: model->MakeField<float>(fieldName); break;
      default: model->MakeField<std::string>(fieldName);
      }

      auto writer = RNTupleWriter::Append(model->Clone(), "ntpl", *file);

      // Fill the RNTuple with nFills per field
      const auto nFills = 5;
      const auto &entry = writer->GetModel().GetDefaultEntry();
      for (int fillIdx = 0; fillIdx < nFills; ++fillIdx) {
         for (int fieldIdx = 0; fieldIdx < fileIdx + 1; ++fieldIdx) {
            const auto fldName = std::string("f_") + std::to_string(fieldIdx);
            switch (fieldIdx % 3) {
            case 0: *entry.GetPtr<int>(fldName) = fileIdx + fillIdx + fieldIdx; break;
            case 1: *entry.GetPtr<float>(fldName) = fileIdx + fillIdx + fieldIdx; break;
            default: *entry.GetPtr<std::string>(fldName) = std::to_string(fileIdx + fillIdx + fieldIdx);
            }
         }
         writer->Fill();
      }
   }

   // Incrementally merge the inputs
   FileRaii fileGuard("test_ntuple_merge_incr_lmext_memfile.root");
   const auto compression = 505;

   {
      TFileMerger merger(kFALSE, kFALSE);
      merger.OutputFile(fileGuard.GetPath().c_str(), "RECREATE", compression);
      merger.SetMergeOptions(TString("rntuple.MergingMode=Union"));

      for (int i = 0; i < nInputs; ++i) {
         merger.AddFile(inputFiles[i].get());
         bool result =
            merger.PartialMerge(TFileMerger::kIncremental | TFileMerger::kNonResetable | TFileMerger::kKeepCompression);
         ASSERT_TRUE(result);
      }
   }

   // Now verify that the output file contains all the expected data.
   {
      auto reader = RNTupleReader::Open("ntpl", fileGuard.GetPath());
      const auto &desc = reader->GetDescriptor();
      for (int i = 0; i < nInputs; ++i) {
         const auto fieldId = desc.FindFieldId(std::string("f_") + std::to_string(i));
         EXPECT_NE(fieldId, ROOT::kInvalidDescriptorId);
         const auto &fdesc = desc.GetFieldDescriptor(fieldId);
         for (const auto &colId : fdesc.GetLogicalColumnIds()) {
            const auto &cdesc = desc.GetColumnDescriptor(colId);
            EXPECT_EQ(cdesc.GetFirstElementIndex(), (cdesc.GetIndex() == 0) * i * 5);
         }
      }

      // Merging always produces 1 cluster group.
      EXPECT_EQ(desc.GetNClusterGroups(), 1);
      // Merging doesn't change the number of clusters.
      EXPECT_EQ(desc.GetNClusters(), nInputs);

      const auto *xHeader = desc.GetHeaderExtension();
      EXPECT_NE(xHeader, nullptr);
      // All fields but the first should be in the extension header.
      EXPECT_EQ(xHeader->GetNFields(), nInputs - 1);

      RNTupleView<int> v_int[] = {
         reader->GetView<int>("f_0"),
         reader->GetView<int>("f_3"),
         reader->GetView<int>("f_6"),
         reader->GetView<int>("f_9"),
      };
      RNTupleView<float> v_float[] = {
         reader->GetView<float>("f_1"),
         reader->GetView<float>("f_4"),
         reader->GetView<float>("f_7"),
         reader->GetView<float>("f_10"),
      };
      RNTupleView<std::string> v_string[] = {
         reader->GetView<std::string>("f_2"),
         reader->GetView<std::string>("f_5"),
         reader->GetView<std::string>("f_8"),
         reader->GetView<std::string>("f_11"),
      };
      for (auto entryId : reader->GetEntryRange()) {
         int fileIdx = entryId / 5;
         int localEntryId = entryId % 5;

         for (int i = 0; i < nInputs / 3; ++i) {
            auto x0 = v_int[i](entryId);
            int expected_x0 = (entryId >= 15u * i) * (fileIdx + localEntryId + i * 3);
            EXPECT_EQ(x0, expected_x0);

            auto x1 = v_float[i](entryId);
            float expected_x1 = (entryId >= 5 + 15u * i) * (fileIdx + localEntryId + i * 3 + 1);
            EXPECT_FLOAT_EQ(x1, expected_x1);

            auto x2 = v_string[i](entryId);
            std::string expected_x2 =
               (entryId >= 10 + 15u * i) ? std::to_string(fileIdx + localEntryId + i * 3 + 2) : "";
            EXPECT_EQ(x2, expected_x2);
         }
      }
   }
}

TEST(RNTupleMerger, MergeLMExtBig)
{
   // Merge 2 RNTuples where the first one contains an extra field and the second one contains lots of elements.
   // This is meant to stress test the generation of zero pages when late model extending the merged rntuple.
   FileRaii fileGuard1("test_ntuple_merge_lmext_big_1.root");
   FileRaii fileGuard2("test_ntuple_merge_lmext_big_2.root");
   FileRaii fileGuardOut("test_ntuple_merge_lmext_big_out.root");

   {
      auto model = RNTupleModel::Create();
      auto pFoo = model->MakeField<double>("foo");
      auto pBar = model->MakeField<double>("bar");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < 50; ++i) {
         *pFoo = i;
         *pBar = 2 * i;
         writer->Fill();
      }
   }
   {
      auto model = RNTupleModel::Create();
      auto pFoo = model->MakeField<double>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (int i = 0; i < 50'000; ++i) {
         *pFoo = i;
         writer->Fill();
      }
   }

   // Merge the inputs
   {
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources)
         sourcePtrs.push_back(s.get());

      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
      RNTupleMerger merger{std::move(destination)};
      auto opts = RNTupleMergeOptions();
      opts.fMergingMode = ENTupleMergingMode::kUnion;
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }

   // Now verify that the output file contains the expected data.
   {
      auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(reader->GetNEntries(), 50'050);

      auto vFoo = reader->GetView<double>("foo");
      auto vBar = reader->GetView<double>("bar");
      EXPECT_DOUBLE_EQ(vFoo(0), 0);
      EXPECT_DOUBLE_EQ(vBar(0), 0);
      EXPECT_DOUBLE_EQ(vFoo(49), 49);
      EXPECT_DOUBLE_EQ(vBar(49), 98);
      EXPECT_DOUBLE_EQ(vFoo(50), 0);
      EXPECT_DOUBLE_EQ(vBar(50), 0);
      EXPECT_DOUBLE_EQ(vFoo(1000), 950);
      EXPECT_DOUBLE_EQ(vBar(1000), 0);
      EXPECT_DOUBLE_EQ(vFoo(50'049), 49999);
      EXPECT_DOUBLE_EQ(vBar(50'049), 0);
   }
}

TEST(RNTupleMerger, MergeFirstNoEntries)
{
   // Try merging three ntuples with different schemas, the first two of which have no entries.
   FileRaii fileGuard1("test_ntuple_merge_first_noentries_1.root");
   FileRaii fileGuard2("test_ntuple_merge_first_noentries_2.root");
   FileRaii fileGuard3("test_ntuple_merge_first_noentries_3.root");
   {
      auto model = RNTupleModel::Create();
      model->MakeField<float>("foo");
      model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
   }
   {
      auto model = RNTupleModel::Create();
      model->MakeField<std::string>("asd");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
   }
   {
      auto model = RNTupleModel::Create();
      auto p = model->MakeField<double>("baz");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard3.GetPath());
      for (int i = 0; i < 10; ++i) {
         *p = i;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_first_noentries_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard3.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         // Should fail because the second input doesn't have all the fields of the first
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   {
      auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(ntupleOut->GetNEntries(), 10);
      EXPECT_EQ(ntupleOut->GetDescriptor().GetNFields(), 5); // zero field + the ones we added
      auto pFoo = ntupleOut->GetModel().GetDefaultEntry().GetPtr<float>("foo");
      auto pBar = ntupleOut->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      auto pBaz = ntupleOut->GetModel().GetDefaultEntry().GetPtr<double>("baz");
      auto pAsd = ntupleOut->GetModel().GetDefaultEntry().GetPtr<std::string>("asd");
      for (int i : ntupleOut->GetEntryRange()) {
         ntupleOut->LoadEntry(i);
         EXPECT_FLOAT_EQ(*pFoo, 0);
         EXPECT_EQ(*pBar, 0);
         EXPECT_EQ(*pAsd, "");
         EXPECT_DOUBLE_EQ(*pBaz, i);
      }

      const auto &descFoo = ntupleOut->GetDescriptor().GetColumnDescriptor(0);
      const auto &descBar = ntupleOut->GetDescriptor().GetColumnDescriptor(1);
      const auto &descAsd = ntupleOut->GetDescriptor().GetColumnDescriptor(2);
      const auto &descBaz = ntupleOut->GetDescriptor().GetColumnDescriptor(3);
      EXPECT_FALSE(descFoo.IsDeferredColumn());
      EXPECT_FALSE(descAsd.IsDeferredColumn());
      // The columns extended from the third input are not deferred as they normally would, because the first two
      // inputs had 0 entries, so they still start at index 0.
      EXPECT_FALSE(descBar.IsDeferredColumn());
      EXPECT_FALSE(descBaz.IsDeferredColumn());
   }
}

TEST(RNTupleMerger, MergeSecondNoEntries)
{
   // Try merging two ntuples with the same schema, the second two of which has no entries.
   FileRaii fileGuard1("test_ntuple_merge_second_noentries_1.root");
   FileRaii fileGuard2("test_ntuple_merge_second_noentries_2.root");
   {
      auto model = RNTupleModel::Create();
      model->MakeField<float>("foo");
      auto pBar = model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < 10; ++i) {
         *pBar = i;
         ntuple->Fill();
      }
   }
   {
      auto model = RNTupleModel::Create();
      model->MakeField<float>("foo");
      model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_second_noentries_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      for (auto mode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMergeOptions opts;
         opts.fMergingMode = mode;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   {
      auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(ntupleOut->GetNEntries(), 10);
      EXPECT_EQ(ntupleOut->GetDescriptor().GetNFields(), 3); // zero field + the ones we added
      auto pFoo = ntupleOut->GetModel().GetDefaultEntry().GetPtr<float>("foo");
      auto pBar = ntupleOut->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      for (int i : ntupleOut->GetEntryRange()) {
         ntupleOut->LoadEntry(i);
         EXPECT_FLOAT_EQ(*pFoo, 0);
         EXPECT_EQ(*pBar, i);
      }
   }
}

TEST(RNTupleMerger, MergeNoEntries)
{
   // Try merging two empty ntuples with the same schema
   FileRaii fileGuard1("test_ntuple_merge_both_noentries_1.root");
   FileRaii fileGuard2("test_ntuple_merge_both_noentries_2.root");
   {
      auto model = RNTupleModel::Create();
      model->MakeField<float>("foo");
      model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
   }
   {
      auto model = RNTupleModel::Create();
      model->MakeField<float>("foo");
      model->MakeField<int>("bar");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_both_noentries_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      for (auto mode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         CheckDiagsRAII diagsRaii;
         diagsRaii.requiredDiag(kWarning, "ROOT.NTuple.Merge", "has no entries", false);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMergeOptions opts;
         opts.fMergingMode = mode;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   {
      auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(ntupleOut->GetDescriptor().GetNClusterGroups(), 0);
      EXPECT_EQ(ntupleOut->GetNEntries(), 0);
      EXPECT_EQ(ntupleOut->GetDescriptor().GetNFields(), 3); // zero field + the ones we added
      auto pFoo = ntupleOut->GetModel().GetDefaultEntry().GetPtr<float>("foo");
      auto pBar = ntupleOut->GetModel().GetDefaultEntry().GetPtr<int>("bar");
      EXPECT_NE(pFoo, nullptr);
      EXPECT_NE(pBar, nullptr);
   }
}

TEST(RNTupleMerger, MergeEmptySchema)
{
   // Try merging two ntuples with an empty schema
   FileRaii fileGuard1("test_ntuple_merge_empty_1.root");
   {
      auto model = RNTupleModel::Create();
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_empty_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   // We expect the output ntuple to have 20 entries
   {
      auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(ntupleOut->GetNEntries(), 20);
      // We expect to see only the zero field
      EXPECT_EQ(ntupleOut->GetDescriptor().GetNFields(), 1);
   }
}

TEST(RNTupleMerger, MergeFirstEmptySchema)
{
   // Try merging two ntuples, the first of which has an empty schema
   FileRaii fileGuard1("test_ntuple_merge_firstempty_1.root");
   {
      auto model = RNTupleModel::Create();
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_firstempty_2.root");
   {
      auto model = RNTupleModel::Create();
      auto pi = model->MakeField<int>("int");
      auto pf = model->MakeField<float>("flt");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *pi = i;
         *pf = i;
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_firstempty_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      // In Filter mode, we expect the output ntuple to have 20 entries but an empty schema
      {
         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         ASSERT_EQ(ntupleOut->GetNEntries(), 20);
         ASSERT_EQ(ntupleOut->GetDescriptor().GetNFields(), 1);
      }

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      // In Union mode, we expect the output ntuple to have the entries of the non-empty ntuple, set to zero
      // for the first 10 entries
      {
         auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
         auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         ASSERT_EQ(ntupleOut->GetNEntries(), 20);
         ASSERT_EQ(ntupleOut->GetDescriptor().GetNFields(), ntuple2->GetDescriptor().GetNFields());

         auto viewI = ntupleOut->GetView<int>("int");
         auto viewF = ntupleOut->GetView<float>("flt");
         for (auto idx : ntupleOut->GetEntryRange()) {
            if (idx < 10) {
               EXPECT_EQ(viewI(idx), 0);
               EXPECT_FLOAT_EQ(viewF(idx), 0.);
            } else {
               EXPECT_EQ(viewI(idx), idx - 10);
               EXPECT_FLOAT_EQ(viewF(idx), idx - 10);
            }
         }
      }

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
   }
}

TEST(RNTupleMerger, MergeSecondEmptySchema)
{
   // Try merging two ntuples, the second of which has an empty schema
   FileRaii fileGuard1("test_ntuple_merge_secondempty_1.root");
   {
      auto model = RNTupleModel::Create();
      auto pi = model->MakeField<int>("int");
      auto pf = model->MakeField<float>("flt");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *pi = i;
         *pf = i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_secondempty_2.root");
   {
      auto model = RNTupleModel::Create();
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_secondempty_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      // In Union mode we expect the output ntuple to have the same fields as the first
      {
         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         ASSERT_EQ(ntupleOut->GetNEntries(), 20);
         ASSERT_EQ(ntupleOut->GetDescriptor().GetNFields(), ntuple1->GetDescriptor().GetNFields());

         auto viewI = ntupleOut->GetView<int>("int");
         auto viewF = ntupleOut->GetView<float>("flt");
         for (auto idx : ntupleOut->GetEntryRange()) {
            if (idx < 10) {
               EXPECT_EQ(viewI(idx), idx);
               EXPECT_FLOAT_EQ(viewF(idx), idx);
            } else {
               EXPECT_EQ(viewI(idx), 0);
               EXPECT_FLOAT_EQ(viewF(idx), 0.);
            }
         }
      }

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
   }
}

TEST(RNTupleMerger, MergeSecondEmptySchema2)
{
   // Try merging two ntuples, the second of which has an empty schema and no entries
   FileRaii fileGuard1("test_ntuple_merge_secondempty2_1.root");
   {
      auto model = RNTupleModel::Create();
      auto pi = model->MakeField<int>("int");
      auto pf = model->MakeField<float>("flt");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         *pi = i;
         *pf = i;
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_secondempty2_2.root");
   {
      auto model = RNTupleModel::Create();
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_secondempty2_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      // In Union mode we expect the output ntuple to have the same fields as the first
      {
         auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
         auto ntupleOut = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         ASSERT_EQ(ntupleOut->GetNEntries(), ntuple1->GetNEntries());
         ASSERT_EQ(ntupleOut->GetDescriptor().GetNFields(), ntuple1->GetDescriptor().GetNFields());

         auto viewI = ntupleOut->GetView<int>("int");
         auto viewF = ntupleOut->GetView<float>("flt");
         for (auto idx : ntupleOut->GetEntryRange()) {
            EXPECT_EQ(viewI(idx), idx);
            EXPECT_FLOAT_EQ(viewF(idx), idx);
         }
      }

      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
   }
}

TEST(RNTupleMerger, MergeStaggeredIncremental)
{
   // Minimal repro of ATLAS example:
   // https://gitlab.cern.ch/amete/rootparallelmerger/-/tree/master-rntuple-prototype

   constexpr auto kNEvents = 5;

   std::array<FileRaii, 4> fileGuardsIn{
      FileRaii("test_ntuple_merge_staggered_in1.root"),
      FileRaii("test_ntuple_merge_staggered_in2.root"),
      FileRaii("test_ntuple_merge_staggered_in3.root"),
      FileRaii("test_ntuple_merge_staggered_in4.root"),
   };
   FileRaii fileGuardMerged("test_ntuple_merge_staggered_merged.root");

   // Produce input files.
   // Evenly numbered files have only field "foo", oddly numbered have only "bar".
   for (unsigned fileIdx = 0; fileIdx < fileGuardsIn.size(); ++fileIdx) {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuardsIn[fileIdx].GetPath().c_str(), "RECREATE"));
      const auto fieldName = (fileIdx % 2) == 0 ? "foo" : "bar";
      auto model = RNTupleModel::Create();
      model->MakeField<float>(fieldName);
      auto writer = RNTupleWriter::Append(std::move(model), "ntuple", *file);
      auto pVal = writer->GetModel().GetDefaultEntry().GetPtr<float>(fieldName);

      for (int i = 0; i < kNEvents; ++i) {
         *pVal = fileIdx * kNEvents + i;
         writer->Fill();
      }
      file->Write();
   }

   // Merge the files
   TFileMerger merger(false, false);
   merger.OutputFile(fileGuardMerged.GetPath().c_str(), "RECREATE", 505);
   merger.SetMergeOptions(TString("rntuple.MergingMode=Union"));
   for (const auto &f : fileGuardsIn) {
      auto file = std::unique_ptr<TFile>(TFile::Open(f.GetPath().c_str(), "UPDATE"));
      merger.AddFile(file.get());
      bool ok = merger.PartialMerge(TFileMerger::kAllIncremental | TFileMerger::kKeepCompression);
      EXPECT_TRUE(ok);
   }

   // Verify values match.
   // We expect that "foo" and "bar" alternate having values or being 0 (each having kNEvents consecutively)
   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuardMerged.GetPath().c_str(), "READ"));
      auto ntuple = file->Get<ROOT::RNTuple>("ntuple");
      ASSERT_NE(ntuple, nullptr);

      auto reader = RNTupleReader::Open(*ntuple);
      EXPECT_EQ(reader->GetNEntries(), kNEvents * fileGuardsIn.size());

      auto pnFoo = reader->GetModel().GetDefaultEntry().GetPtr<float>("foo");
      auto pnBar = reader->GetModel().GetDefaultEntry().GetPtr<float>("bar");
      for (auto idx : reader->GetEntryRange()) {
         reader->LoadEntry(idx);
         float expFoo = (idx / kNEvents) % 2 == 0 ? idx : 0;
         float expBar = (idx / kNEvents) % 2 == 1 ? idx : 0;
         EXPECT_FLOAT_EQ(*pnFoo, expFoo);
         EXPECT_FLOAT_EQ(*pnBar, expBar);
      }
   }
}

TEST(RNTupleMerger, MergeUntypedRecordEqual)
{
   // Merge 2 RNTuples with a single Untyped Record field with the same children in the same order.
   // It's supposed to work.

   FileRaii fileGuard1("test_ntuple_merge_untyped_equal_1.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<int>>("int"));
      children.push_back(std::make_unique<RField<float>>("float"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_untyped_equal_2.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<int>>("int"));
      children.push_back(std::make_unique<RField<float>>("float"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_untyped_equal_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
   }

   // Now check some information
   // ntuple1 has 10 entries
   // ntuple2 has 10 entries
   {
      auto ntuple1 = RNTupleReader::Open("ntuple", fileGuard1.GetPath());
      auto ntuple2 = RNTupleReader::Open("ntuple", fileGuard2.GetPath());
      auto ntuple3 = RNTupleReader::Open("ntuple", fileGuard3.GetPath());
      ASSERT_EQ(ntuple1->GetNEntries() + ntuple2->GetNEntries(), ntuple3->GetNEntries());
   }
}

TEST(RNTupleMerger, MergeUntypedRecordDifferent)
{
   // Merge 2 RNTuples with a single Untyped Record field with different children.
   // It's supposed to fail.

   FileRaii fileGuard1("test_ntuple_merge_untyped_diff_1.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<int>>("int"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_untyped_diff_2.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<float>>("float"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_untyped_diff_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
   }
}

TEST(RNTupleMerger, MergeUntypedSymmetric)
{
   // Merge 2 RNTuples with a single Untyped Record field with the same children but in different order.
   // It's supposed to fail.

   FileRaii fileGuard1("test_ntuple_merge_untyped_sym_1.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<int>>("int"));
      children.push_back(std::make_unique<RField<float>>("float"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_untyped_sym_2.root");
   {
      auto model = RNTupleModel::Create();
      std::vector<std::unique_ptr<RFieldBase>> children;
      children.push_back(std::make_unique<RField<float>>("float"));
      children.push_back(std::make_unique<RField<int>>("int"));
      auto record = std::make_unique<ROOT::RRecordField>("record", std::move(children));
      model->AddField(std::move(record));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      for (size_t i = 0; i < 10; ++i) {
         ntuple->Fill();
      }
   }

   // Now merge the inputs
   FileRaii fileGuard3("test_ntuple_merge_untyped_sym_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      RNTupleMergeOptions opts;
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kFilter;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kUnion;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuard3.GetPath(), RNTupleWriteOptions());
         opts.fMergingMode = ENTupleMergingMode::kStrict;
         RNTupleMerger merger{std::move(destination)};
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
      }
   }
}

TEST(RNTupleMerger, GenerateZeroPagesIncremental)
{
   // Incrementally Union-merge RNTuples with alternating fields, so to trigger generation of zero pages.
   // This is a minimal reproducer of a bug uncovered by an ATLAS-like merging flow:
   // https://gitlab.cern.ch/amete/rootparallelmerger/-/tree/master-rntuple-prototype
   FileRaii fileGuardOut("test_ntuple_merge_zeropages_incr_out.root");

   {
      TFileMerger merger(kFALSE, kTRUE);
      merger.SetMergeOptions(TString("rntuple.MergingMode=Union"));
      merger.OutputFile(fileGuardOut.GetPath().c_str(), "RECREATE",
                        ROOT::RCompressionSetting::EDefaults::kUseCompiledDefault);

      auto writeOpts = RNTupleWriteOptions();

      // Produce data
      for (int idx : {0, 1, 2, 3, 4}) {
         auto file = std::unique_ptr<TMemFile>(new TMemFile(std::to_string(idx).c_str(), "CREATE"));

         auto model = ROOT::RNTupleModel::Create();
         const auto dataName = (idx % 2 == 0) ? "foo" : "bar";
         auto field = ROOT::RFieldBase::Create(dataName, "std::vector<int>").Unwrap();
         model->AddField(std::move(field));

         auto writer = ROOT::RNTupleWriter::Append(std::move(model), "ntuple", *file, writeOpts);

         std::vector<int> data;
         for (int i = 0; i < 5000; ++i) {
            auto entry = writer->GetModel().CreateBareEntry();
            data.clear();
            for (int j = 0; j < 1000; ++j) {
               data.push_back(i * j + j);
            }
            entry->BindRawPtr(dataName, &data);
            writer->Fill(*entry);
         }

         writer.reset();

         merger.AddFile(file.get());
         bool res = merger.PartialMerge(TFileMerger::kAllIncremental | TFileMerger::kKeepCompression);
         ASSERT_TRUE(res);

         file->Write();
      }
   }

   // Read back the data
   auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 25000);

   auto viewFoo = reader->GetView<std::vector<int>>("foo");
   auto viewBar = reader->GetView<std::vector<int>>("bar");

   for (int idx : {0, 1, 2, 3, 4}) {
      auto fooData = viewFoo(idx * 5000);
      auto barData = viewBar(idx * 5000);
      if (idx % 2 == 0) {
         ASSERT_EQ(fooData.size(), 1000);
         EXPECT_EQ(fooData[0], 0);
         EXPECT_EQ(fooData[500], 500);
         EXPECT_EQ(barData.size(), 0);

         fooData = viewFoo(idx * 5000 + 4999);
         barData = viewBar(idx * 5000 + 4999);
         ASSERT_EQ(fooData.size(), 1000);
         EXPECT_EQ(fooData[0], 0);
         EXPECT_EQ(fooData[1], 5000);
         EXPECT_EQ(fooData[999], 4995000);
         EXPECT_EQ(barData.size(), 0);
      } else {
         EXPECT_EQ(fooData.size(), 0);
         ASSERT_EQ(barData.size(), 1000);
         EXPECT_EQ(barData[0], 0);
         EXPECT_EQ(barData[500], 500);

         fooData = viewFoo(idx * 5000 + 4999);
         barData = viewBar(idx * 5000 + 4999);
         EXPECT_EQ(fooData.size(), 0);
         ASSERT_EQ(barData.size(), 1000);
         EXPECT_EQ(barData[0], 0);
         EXPECT_EQ(barData[1], 5000);
         EXPECT_EQ(barData[999], 4995000);
      }
   }
}

TEST(RNTupleMerger, MergeStreamerFields)
{
   // Merge two files with custom streamer fields
   FileRaii fileGuard1("test_ntuple_merge_streamer1.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      model->AddField(std::make_unique<ROOT::RStreamerField>("bar", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      auto fieldBar = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("bar");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
         CustomStruct bar;
         bar.a = i;
         *fieldBar = bar;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_streamer2.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("bar", "CustomStruct"));
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      auto fieldBar = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("bar");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
         CustomStruct bar;
         bar.a = 2.f * i;
         *fieldBar = bar;
         ntuple->Fill();
      }
   }

   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_streamer_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
         }

         auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(reader->GetNEntries(), 20);
         auto pFoo = reader->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
         auto pBar = reader->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("bar");
         EXPECT_EQ(reader->GetModel().GetConstField("foo").GetStructure(), ROOT::ENTupleStructure::kStreamer);
         EXPECT_EQ(reader->GetModel().GetConstField("bar").GetStructure(), ROOT::ENTupleStructure::kStreamer);
         for (auto idx : reader->GetEntryRange()) {
            reader->LoadEntry(idx);
            ASSERT_EQ(pFoo->v1.size(), 1);
            EXPECT_FLOAT_EQ(pFoo->v1[0], idx % 10);
            EXPECT_EQ(pFoo->s, std::to_string(idx % 10));
            EXPECT_FLOAT_EQ(pBar->a, idx < 10 ? idx : 2.f * (idx - 10));
         }
      }
   }
}

TEST(RNTupleMerger, MergeStreamerFieldsFirstMissing)
{
   // Merge two files where the second has an additional streamer field - should fail except in Filter mode.
   FileRaii fileGuard1("test_ntuple_merge_streamer_firstmissing1.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_streamer_firstmissing2.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      model->AddField(std::make_unique<ROOT::RStreamerField>("bar", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      auto fieldBar = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("bar");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
         CustomStruct bar;
         bar.a = 2.f * i;
         *fieldBar = bar;
         ntuple->Fill();
      }
   }

   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_streamer_firstmissing_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            if (mmode == ENTupleMergingMode::kFilter)
               ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
            else
               EXPECT_FALSE(bool(res));
         }
      }
   }
}

TEST(RNTupleMerger, MergeStreamerFieldsSecondMissing)
{
   // Merge two files where the first has an additional streamer field - should fail.
   FileRaii fileGuard1("test_ntuple_merge_streamer_secondmissing1.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      model->AddField(std::make_unique<ROOT::RStreamerField>("bar", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      auto fieldBar = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("bar");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
         CustomStruct bar;
         bar.a = 2.f * i;
         *fieldBar = bar;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_streamer_secondmissing2.root");
   {
      auto model = RNTupleModel::Create();
      model->AddField(std::make_unique<ROOT::RStreamerField>("foo", "CustomStruct"));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFoo = ntuple->GetModel().GetDefaultEntry().GetPtr<CustomStruct>("foo");
      for (int i = 0; i < 10; ++i) {
         CustomStruct foo;
         foo.v1.push_back(i);
         foo.s = std::to_string(i);
         *fieldFoo = foo;
         ntuple->Fill();
      }
   }
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_streamer_secondmissing_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            EXPECT_FALSE(bool(res));
         }
      }
   }
}

TEST(RNTupleMerger, MergeNewerVersion)
{
   // Verify that merging RNTuples with future versions works as expected (warn user but successfully merge)
   FileRaii fileGuard("test_ntuple_merge_newer_version.root");

   // Write a regular RNTuple
   {
      auto model = RNTupleModel::Create();
      auto pInt = model->MakeField<int>("int");
      auto wopts = RNTupleWriteOptions();
      wopts.SetCompression(0);
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard.GetPath(), wopts);
      for (int i = 0; i < 10; ++i) {
         *pInt = i;
         ntuple->Fill();
      }
      ntuple->CommitDataset();
   }

   // Get metadata about its anchor
   std::uint64_t anchorSeek = 0, anchorNbytes = 0;
   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str()));
      auto anchorKey = file->GetKey("ntuple");
      ASSERT_NE(anchorKey, nullptr);
      anchorSeek = anchorKey->GetSeekKey() + anchorKey->GetKeylen();
      anchorNbytes = anchorKey->GetNbytes() - anchorKey->GetKeylen() - 8; // 8 for the checksum
   }

   // Patch the anchor version (and update its checksum)
   const std::byte newMajorVersion{0x99};
   // NOTE: skipping the first 6 bytes (nbytes and class version) for checksum calculation
   anchorSeek += 6;
   anchorNbytes -= 6;
   PatchRNTupleSection(fileGuard.GetPath(), anchorSeek, anchorNbytes, 3, &newMajorVersion, sizeof(newMajorVersion),
                       EEndianness::BE);

   // Merge
   FileRaii fileGuardOut("test_ntuple_merge_newer_version_out.root");
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Create the output
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         CheckDiagsRAII diagsRaii;
         diagsRaii.requiredDiag(kWarning, "ROOT.NTuple.Merge", "has a higher format version", false);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }

      // Now merge again but with VersionBehavior set to Abort.
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fVersionBehavior = ROOT::Internal::ENTupleMergeVersionBehavior::kAbortOnHigherVersion;
         auto res = merger.Merge(sourcePtrs, opts);
         EXPECT_FALSE(bool(res));
         EXPECT_THAT(res.GetError()->GetReport(), testing::HasSubstr("has a higher format version"));
      }
   }
}

TEST(RNTupleMerger, MergeReal32Trunc)
{
   // Merge two files, both containing the same Real32Trunc-encoded field, but with different bit widths.
   FileRaii fileGuard1("test_ntuple_merge_real32trunc_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetTruncated(14);
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = i;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_real32trunc_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetTruncated(24);
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = 10 + i;
         ntuple->Fill();
      }
   }
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_real32trunc_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
         }
         {
            auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
            EXPECT_EQ(reader->GetNEntries(), 20);
            EXPECT_EQ(reader->GetDescriptor().GetNPhysicalColumns(), 2);
            auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
            for (auto i : reader->GetEntryRange()) {
               reader->LoadEntry(i);
               EXPECT_NEAR(*pFlt, i, 0.01f);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeReal32Quant)
{
   // Merge two files, both containing the same Real32Quant-encoded field, but with different value ranges.
   FileRaii fileGuard1("test_ntuple_merge_real32quant_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetQuantized(20, {0., 100.});
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = i;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_real32quant_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetQuantized(20, {-100., 100.});
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = 10 + i;
         ntuple->Fill();
      }
   }
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_real32quant_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
         }
         {
            auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
            EXPECT_EQ(reader->GetNEntries(), 20);
            EXPECT_EQ(reader->GetDescriptor().GetNPhysicalColumns(), 2);
            auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
            for (auto i : reader->GetEntryRange()) {
               reader->LoadEntry(i);
               EXPECT_NEAR(*pFlt, i, 0.01f);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeReal32TruncQuantMixed)
{
   // Merge two files, both containing the same field, but with the first being Real32Trunc and the second Real32Quant
   FileRaii fileGuard1("test_ntuple_merge_real32truncquant_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetTruncated(24);
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = i;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_real32truncquant_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<float>>("flt");
      field->SetQuantized(20, {-1., 100.});
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldFlt = ntuple->GetModel().GetDefaultEntry().GetPtr<float>("flt");
      for (int i = 0; i < 10; ++i) {
         *fieldFlt = 10 + i;
         ntuple->Fill();
      }
   }
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_real32truncquant_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
         }
         {
            auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
            EXPECT_EQ(reader->GetNEntries(), 20);
            EXPECT_EQ(reader->GetDescriptor().GetNPhysicalColumns(), 2);
            auto pFlt = reader->GetModel().GetDefaultEntry().GetPtr<float>("flt");
            for (auto i : reader->GetEntryRange()) {
               reader->LoadEntry(i);
               EXPECT_NEAR(*pFlt, i, 0.01f);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeRealRegularQuantMixed)
{
   // Merge two files, both containing the same field, but with the first being a SplitReal64 and the second Real32Quant
   FileRaii fileGuard1("test_ntuple_merge_realregquant_in_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldDbl = model->MakeField<double>("dbl");
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      for (int i = 0; i < 10; ++i) {
         *fieldDbl = i;
         ntuple->Fill();
      }
   }
   FileRaii fileGuard2("test_ntuple_merge_realregquant_in_2.root");
   {
      auto model = RNTupleModel::Create();
      auto field = std::make_unique<RField<double>>("dbl");
      field->SetQuantized(29, {0., 20.});
      model->AddField(std::move(field));
      auto ntuple = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto fieldDbl = ntuple->GetModel().GetDefaultEntry().GetPtr<double>("dbl");
      for (int i = 0; i < 10; ++i) {
         *fieldDbl = 10 + i;
         ntuple->Fill();
      }
   }
   {
      // Gather the input sources
      std::vector<std::unique_ptr<RPageSource>> sources;
      sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
      sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }

      // Now merge the inputs
      for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
         SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
         FileRaii fileGuardOut("test_ntuple_merge_realregquant_out.root");
         {
            auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
            RNTupleMerger merger{std::move(destination)};
            RNTupleMergeOptions opts;
            opts.fMergingMode = mmode;
            auto res = merger.Merge(sourcePtrs, opts);
            ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
         }
         {
            auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
            EXPECT_EQ(reader->GetNEntries(), 20);
            EXPECT_EQ(reader->GetDescriptor().GetNPhysicalColumns(), 2);
            auto pDbl = reader->GetModel().GetDefaultEntry().GetPtr<double>("dbl");
            for (auto i : reader->GetEntryRange()) {
               reader->LoadEntry(i);
               if (i < 10)
                  EXPECT_DOUBLE_EQ(*pDbl, i);
               else
                  EXPECT_NEAR(*pDbl, i, 0.01f);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributesSimple)
{
   // Write two test ntuples to be merged.
   // These files have a single attribute set in common.
   // We expect the output file to contain it, with the union of all the sources' attribute entries.
   FileRaii fileGuard1("test_ntuple_merge_attr1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrInt = attrSetModel->MakeField<int>("attrInt");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrInt = 1;
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrInt = attrSetModel->MakeField<int>("attrInt");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrInt = 2;
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
      SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
      FileRaii fileGuardOut("test_ntuple_merge_attr_out.root");
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(reader->GetNEntries(), 20);
         EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
         {
            auto attrSet = reader->OpenAttributeSet("AttrSet1");
            auto attrEntry = attrSet->CreateEntry();
            auto pAttrInt = attrEntry->GetPtr<int>("attrInt");
            EXPECT_EQ(attrSet->GetNEntries(), 2);
            for (auto idx : attrSet->GetAttributes()) {
               auto range1 = attrSet->LoadEntry(idx, *attrEntry);
               EXPECT_EQ(range1.GetFirst(), 10 * idx);
               EXPECT_EQ(range1.GetLast(), 10 * idx + 9);
               EXPECT_EQ(*pAttrInt, idx + 1);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributes)
{
   // Write two test ntuples to be merged.
   // These files both have 2 attribute sets, one of which (AttrSet1) is common to both.
   // We expect the output file to contain all 3 attribute sets, where AttrSet1 has the union of both sets' entries.
   FileRaii fileGuard1("test_ntuple_merge_attr2_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      attrSetModel->MakeField<int>("int");
      auto attrSet1 = writer->CreateAttributeSet(attrSetModel->Clone(), "AttrSet1");
      attrSetModel->MakeField<long>("long");
      auto attrSet2 = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet2");
      auto &attrEntry1 = attrSet1->GetModel().GetDefaultEntry();
      auto &attrEntry2 = attrSet2->GetModel().GetDefaultEntry();
      auto attrRange1 = attrSet1->BeginRange();
      auto attrRange2 = attrSet2->BeginRange();
      *attrEntry1.GetPtr<int>("int") = 1;
      *attrEntry2.GetPtr<int>("int") = 2;
      *attrEntry2.GetPtr<long>("long") = 3;
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         writer->Fill();
      }
      attrSet1->CommitRange(std::move(attrRange1));
      attrSet2->CommitRange(std::move(attrRange2));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr2_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      attrSetModel->MakeField<int>("int");
      auto attrSet1 = writer->CreateAttributeSet(attrSetModel->Clone(), "AttrSet1");
      attrSetModel->MakeField<std::string>("string");
      auto attrSet3 = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet3");
      auto &attrEntry1 = attrSet1->GetModel().GetDefaultEntry();
      auto &attrEntry3 = attrSet3->GetModel().GetDefaultEntry();
      auto attrRange1 = attrSet1->BeginRange();
      auto attrRange3 = attrSet3->BeginRange();
      *attrEntry1.GetPtr<int>("int") = 4;
      *attrEntry3.GetPtr<int>("int") = 5;
      *attrEntry3.GetPtr<std::string>("string") = "6";
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         *fieldBar = i * 765;
         writer->Fill();
      }
      attrSet1->CommitRange(std::move(attrRange1));
      attrSet3->CommitRange(std::move(attrRange3));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
      SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
      FileRaii fileGuardOut("test_ntuple_merge_attr2_out.root");
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(reader->GetNEntries(), 20);
         EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 3);
         {
            auto attrSet1 = reader->OpenAttributeSet("AttrSet1");
            auto attrEntry1 = attrSet1->CreateEntry();
            auto pInt1 = attrEntry1->GetPtr<int>("int");
            EXPECT_EQ(attrSet1->GetNEntries(), 2);
            for (auto idx : attrSet1->GetAttributes()) {
               auto range1 = attrSet1->LoadEntry(idx, *attrEntry1);
               EXPECT_EQ(range1.GetFirst(), 10 * idx);
               EXPECT_EQ(range1.GetLast(), 10 * idx + 9);
               EXPECT_EQ(*pInt1, idx < 1 ? 1 : 4);
            }
         }
         {
            auto attrSet2 = reader->OpenAttributeSet("AttrSet2");
            auto attrEntry2 = attrSet2->CreateEntry();
            auto pInt2 = attrEntry2->GetPtr<int>("int");
            auto pLong2 = attrEntry2->GetPtr<long>("long");
            EXPECT_EQ(attrSet2->GetNEntries(), 1);
            for (auto idx : attrSet2->GetAttributes()) {
               auto range2 = attrSet2->LoadEntry(idx, *attrEntry2);
               EXPECT_EQ(range2.GetFirst(), 0);
               EXPECT_EQ(range2.GetLast(), 9);
               EXPECT_EQ(*pInt2, 2);
               EXPECT_EQ(*pLong2, 3);
            }
         }
         {
            auto attrSet3 = reader->OpenAttributeSet("AttrSet3");
            auto attrEntry3 = attrSet3->CreateEntry();
            auto pInt3 = attrEntry3->GetPtr<int>("int");
            auto pStr3 = attrEntry3->GetPtr<std::string>("string");
            EXPECT_EQ(attrSet3->GetNEntries(), 1);
            for (auto idx : attrSet3->GetAttributes()) {
               auto range3 = attrSet3->LoadEntry(idx, *attrEntry3);
               EXPECT_EQ(range3.GetFirst(), 10);
               EXPECT_EQ(range3.GetLast(), 19);
               EXPECT_EQ(*pInt3, 5);
               EXPECT_EQ(*pStr3, "6");
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributesMissingFields)
{
   // Write two test ntuples to be merged.
   // These files have 1 attribute set with the same name, but the first contains extra fields.
   // We expect the output file to contain that attribute field with the union of all attributes.
   FileRaii fileGuard1("test_ntuple_merge_attr_missing_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrInt = attrSetModel->MakeField<int>("int");
      auto pAttrChar = attrSetModel->MakeField<char>("char");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrInt = 0x42;
      *pAttrChar = 'f';
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr_missing_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrChar = attrSetModel->MakeField<char>("char");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrChar = 'g';
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
      SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
      FileRaii fileGuardOut("test_ntuple_merge_attr_missing_out.root");
      {
         auto wopts = RNTupleWriteOptions();
         wopts.SetCompression(0);
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), wopts);
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         opts.fCompressionSettings = 0;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(reader->GetNEntries(), 20);
         EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
         {
            auto attrSet1 = reader->OpenAttributeSet("AttrSet1");
            EXPECT_EQ(attrSet1->GetNEntries(), 2);
            const auto &attrEntry1 = attrSet1->GetModel().GetDefaultEntry();
            auto pAttrInt = attrEntry1.GetPtr<int>("int");
            auto pAttrChar = attrEntry1.GetPtr<char>("char");
            for (auto idx : attrSet1->GetAttributes()) {
               auto range1 = attrSet1->LoadEntry(idx);
               EXPECT_EQ(range1.GetFirst(), 10 * idx);
               EXPECT_EQ(range1.GetLast(), 10 * idx + 9);
               EXPECT_EQ(*pAttrInt, idx == 0 ? 0x42 : 0);
               EXPECT_EQ(*pAttrChar, idx == 0 ? 'f' : 'g');
            }
         }
      }
      break;
   }
}

TEST(RNTupleMerger, MergeWithAttributesLateModelExtend)
{
   // Write two test ntuples to be merged.
   // These files have 1 attribute set with the same name, but the second contains extra fields.
   // We expect the output file to contain that attribute field with the union of all attributes.
   FileRaii fileGuard1("test_ntuple_merge_attr_ext_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrInt = attrSetModel->MakeField<int>("int");
      auto pAttrChar = attrSetModel->MakeField<char>("char");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrInt = 42;
      *pAttrChar = 'f';
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr_ext_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttrFloat = attrSetModel->MakeField<float>("float");
      auto pAttrChar = attrSetModel->MakeField<char>("char");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      auto attrRange = attrSet->BeginRange();
      *pAttrFloat = 84.f;
      *pAttrChar = 'g';
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   for (const auto mmode : {ENTupleMergingMode::kFilter, ENTupleMergingMode::kStrict, ENTupleMergingMode::kUnion}) {
      SCOPED_TRACE(std::string("with merging mode = ") + ToString(mmode));
      FileRaii fileGuardOut("test_ntuple_merge_attr_ext_out.root");
      {
         auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
         RNTupleMerger merger{std::move(destination)};
         RNTupleMergeOptions opts;
         opts.fMergingMode = mmode;
         auto res = merger.Merge(sourcePtrs, opts);
         ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      }
      {
         auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
         EXPECT_EQ(reader->GetNEntries(), 20);
         EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
         {
            auto attrSet1 = reader->OpenAttributeSet("AttrSet1");
            EXPECT_EQ(attrSet1->GetNEntries(), 2);
            const auto &attrEntry1 = attrSet1->GetModel().GetDefaultEntry();
            auto pAttrInt = attrEntry1.GetPtr<int>("int");
            auto pAttrChar = attrEntry1.GetPtr<char>("char");
            auto pAttrFloat = attrEntry1.GetPtr<float>("float");
            for (auto idx : attrSet1->GetAttributes()) {
               auto range1 = attrSet1->LoadEntry(idx);
               EXPECT_EQ(range1.GetFirst(), 10 * idx);
               EXPECT_EQ(range1.GetLast(), 10 * idx + 9);
               EXPECT_EQ(*pAttrInt, idx == 0 ? 42 : 0);
               EXPECT_EQ(*pAttrChar, idx == 0 ? 'f' : 'g');
               EXPECT_FLOAT_EQ(*pAttrFloat, idx == 0 ? 0.f : 84.f);
            }
         }
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributesSquashAll)
{
   // Write two test ntuples to be merged.
   // These files both have one attribute set, with a bunch of consecutive entries for each ntuple.
   // When we merge the files we pass a custom actions class that squashes together all attributes into one entry that
   // covers all main entries.
   FileRaii fileGuard1("test_ntuple_merge_attr_squash_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto fieldBar = model->MakeField<int>("bar");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttr = attrSetModel->MakeField<int>("myIntAttr");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      ROOT::RNTupleAttrPendingRange attrRange;
      for (size_t i = 0; i < 100; ++i) {
         // every attribute entry spans 10 entries, with increasing values
         if (i % 10 == 0) {
            if (attrRange)
               attrSet->CommitRange(std::move(attrRange));
            attrRange = attrSet->BeginRange();
            *pAttr = i / 10;
         }
         *fieldFoo = i * 123;
         *fieldBar = i * 321;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr_squash_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldBar = model->MakeField<int>("bar");
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttr = attrSetModel->MakeField<int>("myIntAttr");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet1");
      ROOT::RNTupleAttrPendingRange attrRange;
      for (size_t i = 0; i < 50; ++i) {
         if (i % 10 == 0) {
            if (attrRange)
               attrSet->CommitRange(std::move(attrRange));
            attrRange = attrSet->BeginRange();
            *pAttr = 10 + i / 10;
         }
         *fieldFoo = (i + 100) * 123;
         *fieldBar = (i + 100) * 321;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_attr_squash_out.root");

   // Merge actions that squash all entries into a single one, summing their values.
   class MySquashActions : public ROOT::Internal::RNTupleAttrMergeActions {
      int fTotalValue = 0;

   public:
      ENTupleMergeActionResult
      OnFill(ROOT::REntry &entry, ROOT::RNTupleAttrRange &, const RNTupleMergeActionContext &) final
      {
         fTotalValue += *entry.GetPtr<int>("myIntAttr");
         return ENTupleMergeActionResult::kDrop;
      }

      ENTupleMergeActionResult
      BeforeCommit(ROOT::REntry &entry, ROOT::RNTupleAttrRange &range, const RNTupleMergeActionContext &) final
      {
         *entry.GetPtr<int>("myIntAttr") = fTotalValue;
         range = ROOT::RNTupleAttrRange::FromStartEnd(0, range.GetEnd());
         return ENTupleMergeActionResult::kEmit;
      }
   };

   {
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions opts;
      opts.SetAttributeMergeActions<MySquashActions>("AttrSet1");
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }
   {
      auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(reader->GetNEntries(), 150);
      EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
      {
         auto attrSet = reader->OpenAttributeSet("AttrSet1");
         const auto &attrEntry = attrSet->GetModel().GetDefaultEntry();
         auto pInt = attrEntry.GetPtr<int>("myIntAttr");
         EXPECT_EQ(attrSet->GetNEntries(), 1);
         const auto range = attrSet->LoadEntry(0);
         EXPECT_EQ(range.GetFirst(), 0);
         EXPECT_EQ(range.GetLast(), 149);
         // 105 = 15th triangular number
         EXPECT_EQ(*pInt, 105);
      }
      // check main data, just to be sure
      auto vFoo = reader->GetView<int>("foo");
      auto vBar = reader->GetView<int>("bar");
      for (const auto idx : reader->GetEntryRange()) {
         EXPECT_EQ(vFoo(idx), idx * 123);
         EXPECT_EQ(vBar(idx), idx * 321);
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributesSynthesizeCustom)
{
   // Write two test ntuples to be merged.
   // These files both have one attribute set with no entries.
   // When we merge the files we pass a custom actions class that creates 3 new entries out of thin air, with ranges
   // that cover the entire span.
   FileRaii fileGuard1("test_ntuple_merge_attr_synth_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      attrSetModel->MakeField<std::string>("myMetadata");
      writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet");
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 123;
         writer->Fill();
      }
   }

   FileRaii fileGuard2("test_ntuple_merge_attr_synth_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      attrSetModel->MakeField<std::string>("myMetadata");
      writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet");
      for (size_t i = 0; i < 10; ++i) {
         *fieldFoo = i * 567;
         writer->Fill();
      }
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_attr_synth_out.root");

   // This shared_ptr is here just to demonstrate how a user might want to plug some shared data into their actions that
   // they can then retrieve after the merging is done.
   // It also demonstrates how to pass some Actions that are not default constructible.
   auto nEmitted = std::make_shared<std::size_t>(0);
   static const char *const kToEmit[] = {"firstValue", "secondValue", "thirdValue"};

   // Merge actions that drop all entries and then creates 3 new ones at the end.
   class MySynthActions : public ROOT::Internal::RNTupleAttrMergeActions {
   private:
      std::shared_ptr<std::size_t> fNEmitted;

   public:
      explicit MySynthActions(const std::shared_ptr<std::size_t> &nEmitted) : fNEmitted(nEmitted) {}

      ENTupleMergeActionResult
      BeforeCommit(ROOT::REntry &entry, ROOT::RNTupleAttrRange &range, const RNTupleMergeActionContext &) final
      {
         R__ASSERT(*fNEmitted < std::size(kToEmit));

         // emit global entries
         range = ROOT::RNTupleAttrRange::FromStartEnd(0, range.GetEnd());

         *entry.GetPtr<std::string>("myMetadata") = kToEmit[*fNEmitted];
         *fNEmitted += 1;

         return *fNEmitted < std::size(kToEmit) ? ENTupleMergeActionResult::kEmitMulti
                                                : ENTupleMergeActionResult::kEmit;
      }
   };

   {
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions opts;
      opts.SetAttributeMergeActions<MySynthActions>("AttrSet", [&nEmitted] {
         return std::unique_ptr<ROOT::Internal::RNTupleAttrMergeActions>(new MySynthActions(nEmitted));
      });
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
      EXPECT_EQ(*nEmitted, std::size(kToEmit));
   }
   {
      auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(reader->GetNEntries(), 20);
      EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
      {
         auto attrSet = reader->OpenAttributeSet("AttrSet");
         const auto &attrEntry = attrSet->GetModel().GetDefaultEntry();
         auto pStr = attrEntry.GetPtr<std::string>("myMetadata");
         EXPECT_EQ(attrSet->GetNEntries(), std::size(kToEmit));
         for (const auto idx : attrSet->GetAttributes(6)) {
            auto range = attrSet->LoadEntry(idx);
            EXPECT_EQ(range.GetFirst(), 0);
            EXPECT_EQ(range.GetLast(), 19);
            EXPECT_EQ(*pStr, kToEmit[idx]);
         }
      }
   }
}

TEST(RNTupleMerger, MergeWithAttributesDuplicateEach)
{
   // Write two test ntuples to be merged.
   // These files both have one attribute set with N entries.
   // When we merge the files we pass a custom actions class that emits every entity twice, with the same range.
   FileRaii fileGuard1("test_ntuple_merge_attr_dup_1.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard1.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttr = attrSetModel->MakeField<std::uint32_t>("myAttrInt");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet");
      ROOT::RNTupleAttrPendingRange attrRange;
      for (size_t i = 0; i < 50; ++i) {
         if (i % 10 == 0) {
            if (attrRange)
               attrSet->CommitRange(std::move(attrRange));
            attrRange = attrSet->BeginRange();
            *pAttr = i / 10;
         }
         *fieldFoo = i * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   FileRaii fileGuard2("test_ntuple_merge_attr_dup_2.root");
   {
      auto model = RNTupleModel::Create();
      auto fieldFoo = model->MakeField<int>("foo");
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());
      auto attrSetModel = RNTupleModel::Create();
      auto pAttr = attrSetModel->MakeField<std::uint32_t>("myAttrInt");
      auto attrSet = writer->CreateAttributeSet(std::move(attrSetModel), "AttrSet");
      ROOT::RNTupleAttrPendingRange attrRange;
      for (size_t i = 0; i < 50; ++i) {
         if (i % 10 == 0) {
            if (attrRange)
               attrSet->CommitRange(std::move(attrRange));
            attrRange = attrSet->BeginRange();
            *pAttr = 5 + i / 10;
         }
         *fieldFoo = (i + 5) * 123;
         writer->Fill();
      }
      attrSet->CommitRange(std::move(attrRange));
   }

   std::vector<std::unique_ptr<RPageSource>> sources;
   sources.push_back(RPageSource::Create("ntuple", fileGuard1.GetPath(), RNTupleReadOptions()));
   sources.push_back(RPageSource::Create("ntuple", fileGuard2.GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources) {
      sourcePtrs.push_back(s.get());
   }

   // Now merge the inputs
   FileRaii fileGuardOut("test_ntuple_merge_attr_dup_out.root");

   // Merge actions that duplicate each entry
   class MyDupActions : public ROOT::Internal::RNTupleAttrMergeActions {
   private:
      std::optional<ROOT::RNTupleAttrRange> fPrevRange;
      ROOT::NTupleSize_t fPrevSourceIdx = std::numeric_limits<ROOT::NTupleSize_t>::max();
      std::size_t fNCalls = 0;

   public:
      ENTupleMergeActionResult
      OnFill(ROOT::REntry &, ROOT::RNTupleAttrRange &range, const RNTupleMergeActionContext &ctx) final
      {
         EXPECT_EQ(range.GetStart(), fNCalls / 2 * 10);
         EXPECT_EQ(range.GetEnd(), (fNCalls / 2 + 1) * 10);
         fNCalls += 1;

         // use fPrevRange to know whether we're processing a new entry (fPrevRange == nullopt) or the same entry
         // for the second time.
         if (fPrevRange) {
            // the API promises the range doesn't change from one invocation to the next in case of EmitMulti.
            EXPECT_EQ(*fPrevRange, range);
            // we should not have changed entry index
            EXPECT_EQ(fPrevSourceIdx, ctx.fSourceEntryIndex);
            fPrevRange = std::nullopt;
         } else {
            EXPECT_NE(fPrevSourceIdx, ctx.fSourceEntryIndex);
            fPrevRange = range;
         }
         // this changes once every 2 invocations
         fPrevSourceIdx = ctx.fSourceEntryIndex;

         // don't touch range nor entry, just emit them as-is twice.
         return fPrevRange ? ENTupleMergeActionResult::kEmitMulti : ENTupleMergeActionResult::kEmit;
      }
   };

   {
      auto destination = std::make_unique<RPageSinkFile>("ntuple", fileGuardOut.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      RNTupleMergeOptions opts;
      opts.SetAttributeMergeActions<MyDupActions>("AttrSet");
      auto res = merger.Merge(sourcePtrs, opts);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }
   {
      auto reader = ROOT::RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      EXPECT_EQ(reader->GetNEntries(), 100);
      EXPECT_EQ(reader->GetDescriptor().GetNAttributeSets(), 1);
      {
         auto attrSet = reader->OpenAttributeSet("AttrSet");
         const auto &attrEntry = attrSet->GetModel().GetDefaultEntry();
         auto pAttr = attrEntry.GetPtr<std::uint32_t>("myAttrInt");
         // originally we had 5 + 5 = 10 attr entries, now we duplicated them so they should be 20.
         EXPECT_EQ(attrSet->GetNEntries(), 20);
         for (const auto idx : attrSet->GetAttributes()) {
            auto range = attrSet->LoadEntry(idx);
            EXPECT_EQ(range.GetStart(), idx / 2 * 10);
            EXPECT_EQ(range.GetEnd(), (idx / 2 + 1) * 10);
            EXPECT_EQ(*pAttr, idx / 2);
         }
      }
   }
}

// Covers GitHub issue #24804
TEST(RNTupleMerger, AlternatingColumnRepresentationsGH24804)
{
   FileRaii fileGuardSplit("test_ntuple_merge_alt_split_gh24804.root");
   FileRaii fileGuardUnsplit("test_ntuple_merge_alt_unsplit_gh24804.root");

   auto writeSingle = [](const std::string &path, ROOT::ENTupleColumnType colType, int val) {
      auto field = std::make_unique<RField<int>>("x");
      field->SetColumnRepresentatives({{colType}});
      auto model = RNTupleModel::Create();
      model->AddField(std::move(field));
      auto writer = RNTupleWriter::Recreate(std::move(model), "ntpl", path);
      auto entry = writer->CreateEntry();
      *entry->GetPtr<int>("x") = val;
      writer->Fill(*entry);
   };

   writeSingle(fileGuardSplit.GetPath(), ROOT::ENTupleColumnType::kSplitInt32, 42);
   writeSingle(fileGuardUnsplit.GetPath(), ROOT::ENTupleColumnType::kInt32, 43);

   FileRaii fileGuardOut1("test_ntuple_merge_alt_out1_gh24804.root");
   {
      std::vector<std::unique_ptr<RPageSource>> sources;
      for (const auto &path : {fileGuardSplit.GetPath(), fileGuardUnsplit.GetPath(), fileGuardSplit.GetPath()}) {
         sources.push_back(RPageSource::Create("ntpl", path));
      }
      std::vector<RPageSource *> sourcePtrs;
      for (const auto &s : sources) {
         sourcePtrs.push_back(s.get());
      }
      auto destination = std::make_unique<RPageSinkFile>("ntpl", fileGuardOut1.GetPath(), RNTupleWriteOptions());
      RNTupleMerger merger{std::move(destination)};
      auto res = merger.Merge(sourcePtrs);
      ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
   }
   {
      auto reader = ROOT::RNTupleReader::Open("ntpl", fileGuardOut1.GetPath());
      ASSERT_EQ(reader->GetNEntries(), 3u);
      auto viewX = reader->GetView<int>("x");
      EXPECT_EQ(viewX(0), 42);
      EXPECT_EQ(viewX(1), 43);
      EXPECT_EQ(viewX(2), 42);
   }

   FileRaii fileGuardOut2("test_ntuple_merge_alt_out2_gh24804.root");
   {
      TFileMerger fileMerger(/*isLocal=*/true, /*histFile=*/false);
      ASSERT_TRUE(fileMerger.OutputFile(fileGuardOut2.GetPath().c_str(), "RECREATE"));
      ASSERT_TRUE(fileMerger.AddFile(fileGuardUnsplit.GetPath().c_str()));
      ASSERT_TRUE(fileMerger.AddFile(fileGuardSplit.GetPath().c_str()));
      ASSERT_TRUE(fileMerger.AddFile(fileGuardUnsplit.GetPath().c_str()));
      ASSERT_TRUE(fileMerger.Merge());
   }
   {
      auto reader = ROOT::RNTupleReader::Open("ntpl", fileGuardOut2.GetPath());
      ASSERT_EQ(reader->GetNEntries(), 3u);
      auto viewX = reader->GetView<int>("x");
      EXPECT_EQ(viewX(0), 43);
      EXPECT_EQ(viewX(1), 42);
      EXPECT_EQ(viewX(2), 43);
   }
}
