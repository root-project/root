// Override endianness detection in RColumnElement.hxx; assume big-endian machine
// These tests are simulating a big endian machine; we will turn them off on an actual big endian node.
#define R__LITTLE_ENDIAN 0
#include "../src/RColumnElement.hxx"

#include "gtest/gtest.h"

#include <ROOT/RCluster.hxx>
#include <ROOT/RColumn.hxx>
#include <ROOT/RNTupleDescriptor.hxx>
#include <ROOT/RNTupleModel.hxx>
#include <ROOT/RNTupleReadOptions.hxx>
#include <ROOT/RNTupleWriteOptions.hxx>
#include <ROOT/RNTupleTypes.hxx>
#include <ROOT/RNTupleZip.hxx>
#include <ROOT/RPage.hxx>
#include <ROOT/RPageStorage.hxx>

#include <cstring>
#include <memory>
#include <vector>

using ROOT::DescriptorId_t;
using ROOT::ENTupleColumnType;
using ROOT::NTupleSize_t;
using ROOT::RColumnDescriptor;
using ROOT::RFieldDescriptor;
using ROOT::RNTupleDescriptor;
using ROOT::RNTupleModel;
using ROOT::Internal::RCluster;
using ROOT::Internal::RColumnDescriptorBuilder;
using ROOT::Internal::RColumnElementBase;
using ROOT::Internal::RFieldDescriptorBuilder;
using ROOT::Internal::RPage;
using ROOT::Internal::RPageRef;
using ROOT::Internal::RPageSink;
using ROOT::Internal::RPageSource;

namespace {
class RPageSinkMock : public RPageSink {
protected:
   const RColumnElementBase &fElement;
   std::vector<ROOT::Internal::RSealedPage> fPages;

   void BeginSchemaUpdate(const ROOT::Internal::RNTupleModelChangeset &) final {}
   RFieldDescriptorBuilder NewField() final { return RFieldDescriptorBuilder(); }
   void CommitField(RFieldDescriptor) final {}
   void CommitProjectedField(DescriptorId_t, RFieldDescriptor) final {}
   RColumnDescriptorBuilder NewColumn() final { return RColumnDescriptorBuilder(); }
   void CommitColumn(RColumnDescriptor) final {}
   void CommitSchemaUpdate(const ROOT::Internal::RNTupleModelChangeset &) final {}

   const RNTupleDescriptor &GetDescriptor() const final
   {
      static RNTupleDescriptor descriptor;
      return descriptor;
   }
   ROOT::NTupleSize_t GetNCommittedEntries() const final { return 0; }

   void InitImpl(RNTupleModel &) final {}
   void UpdateSchema(const ROOT::Internal::RNTupleModelChangeset &, NTupleSize_t) final {}
   void UpdateExtraTypeInfo(const ROOT::RExtraTypeInfoDescriptor &) final {}
   void CommitSuppressedColumn(ROOT::DescriptorId_t) final {}
   void CommitSealedPage(ROOT::DescriptorId_t, const ROOT::Internal::RSealedPage &) final {}
   void CommitSealedPageV(std::span<ROOT::Internal::RSealedPageGroup>) final {}
   RStagedCluster StageCluster(NTupleSize_t) final { return {}; }
   void CommitStagedClusters(std::span<RStagedCluster>) final {}
   void CommitClusterGroup() final {}
   ROOT::Internal::RNTupleLink CommitDatasetImpl() final { return {}; }
   void CommitAttributeSet(std::string_view, const ROOT::Internal::RNTupleLink &) final {}

   std::unique_ptr<RPageSink> CloneAsHidden(std::string_view, const ROOT::RNTupleWriteOptions &) const final
   {
      throw ROOT::RException(R__FAIL("cannot clone sink"));
   }

   static ROOT::RNTupleWriteOptions MakeWriteOptsWithoutPageChecksums()
   {
      ROOT::RNTupleWriteOptions opts;
      opts.SetEnablePageChecksums(false);
      return opts;
   }

public:
   RPageSinkMock(const RColumnElementBase &elt) : RPageSink("test", MakeWriteOptsWithoutPageChecksums()), fElement(elt)
   {
   }
   void CommitPage(ROOT::DescriptorId_t, const RColumnElementBase &, const RPage &page) final
   {
      fPages.emplace_back(SealPage(page, fElement));
   }

   const std::vector<ROOT::Internal::RSealedPage> &GetPages() const { return fPages; }
};

/**
 * An RPageSource that can be constructed given the raw content of its pages and unpacks them on demand
 */
class RPageSourceMock : public RPageSource {
   const RColumnElementBase &fElement;
   const std::vector<ROOT::Internal::RSealedPage> &fPages;
   ROOT::Internal::RPagePool fMyPagePool;

protected:
   void LoadStructureImpl() final {}
   RNTupleDescriptor AttachImpl() final { return RNTupleDescriptor(); }
   std::unique_ptr<RPageSource> CloneImpl() const final { return nullptr; }
   void LoadPageListImpl(const ROOT::RNTupleLocator &, unsigned char *) final {}
   void LoadSealedPageImpl(const ROOT::RNTupleLocator &, ROOT::Internal::RSealedPage &) final {}

   std::unique_ptr<ROOT::Internal::RPageSource>
   OpenWithDifferentAnchor(const ROOT::Internal::RNTupleLink &, const ROOT::RNTupleReadOptions &) final
   {
      throw ROOT::RException(R__FAIL("method not implemented"));
   }

public:
   RPageSourceMock(const std::vector<ROOT::Internal::RSealedPage> &pages, const RColumnElementBase &elt)
      : RPageSource("test", ROOT::RNTupleReadOptions()), fElement(elt), fPages(pages), fMyPagePool(*this)
   {
   }

   RPageRef LoadPage(ROOT::DescriptorId_t colid, const ROOT::Internal::RColumnElementBase &, NTupleSize_t i) final
   {
      auto page = RPageSource::UnsealPage(fPages[i], fElement).Unwrap();
      ROOT::Internal::RPagePool::RKey key{colid, std::type_index(typeid(void))};
      return fMyPagePool.RegisterPage(std::move(page), key);
   }
   RPageRef LoadPage(ROOT::DescriptorId_t, const ROOT::Internal::RColumnElementBase &, ROOT::RNTupleLocalIndex) final
   {
      return RPageRef();
   }
   std::vector<std::unique_ptr<RCluster>> LoadClusters(std::span<RCluster::RKey>) final { return {}; }
};
} // anonymous namespace

TEST(RColumnElementEndian, ByteCopy)
{
#ifndef R__BYTESWAP
   GTEST_SKIP() << "Skipping test on big endian node";
#else
   RColumnElement<float, ENTupleColumnType::kReal32> element;
   EXPECT_EQ(element.IsMappable(), false);

   RPageSinkMock sink1(element);
   unsigned char buf1[] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                           0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
   RPage page1(buf1, nullptr, 4, 4);
   page1.GrowUnchecked(4);
   sink1.CommitPage(ROOT::kInvalidDescriptorId, element, page1);

   EXPECT_EQ(0, memcmp(sink1.GetPages()[0].GetBuffer(),
                       "\x03\x02\x01\x00\x07\x06\x05\x04\x0b\x0a\x09\x08\x0f\x0e\x0d\x0c", 16));

   RPageSourceMock source1(sink1.GetPages(), element);
   auto page2Ref = source1.LoadPage(ROOT::kInvalidDescriptorId, element, NTupleSize_t{0});
   EXPECT_EQ(
      0, memcmp(page2Ref.Get().GetBuffer(), "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f", 16));
#endif
}

TEST(RColumnElementEndian, Cast)
{
#ifndef R__BYTESWAP
   GTEST_SKIP() << "Skipping test on big endian node";
#else
   RColumnElement<std::int64_t, ENTupleColumnType::kInt32> element;
   EXPECT_EQ(element.IsMappable(), false);

   RPageSinkMock sink1(element);
   unsigned char buf1[] = {0x00, 0x01, 0x02, 0x03, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                           0x07, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x08, 0x09,
                           0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x0c, 0x0d, 0x0e, 0x0f};
   RPage page1(buf1, nullptr, 8, 4);
   page1.GrowUnchecked(4);
   sink1.CommitPage(ROOT::kInvalidDescriptorId, element, page1);

   EXPECT_EQ(0, memcmp(sink1.GetPages()[0].GetBuffer(),
                       "\x03\x02\x01\x00\x07\x06\x05\x04\x0b\x0a\x09\x08\x0f\x0e\x0d\x0c", 16));

   RPageSourceMock source1(sink1.GetPages(), element);
   auto page2Ref = source1.LoadPage(ROOT::kInvalidDescriptorId, element, NTupleSize_t{0});
   EXPECT_EQ(0, memcmp(page2Ref.Get().GetBuffer(),
                       "\x00\x01\x02\x03\x00\x00\x00\x00\x04\x05\x06\x07\x00\x00\x00\x00"
                       "\x08\x09\x0a\x0b\x00\x00\x00\x00\x0c\x0d\x0e\x0f\x00\x00\x00\x00",
                       32));
#endif
}

TEST(RColumnElementEndian, Split)
{
#ifndef R__BYTESWAP
   GTEST_SKIP() << "Skipping test on big endian node";
#else
   RColumnElement<double, ENTupleColumnType::kSplitReal64> splitElement;

   RPageSinkMock sink1(splitElement);
   unsigned char buf1[] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                           0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};
   RPage page1(buf1, nullptr, 8, 2);
   page1.GrowUnchecked(2);
   sink1.CommitPage(ROOT::kInvalidDescriptorId, splitElement, page1);

   EXPECT_EQ(0, memcmp(sink1.GetPages()[0].GetBuffer(),
                       "\x07\x0f\x06\x0e\x05\x0d\x04\x0c\x03\x0b\x02\x0a\x01\x09\x00\x08", 16));

   RPageSourceMock source1(sink1.GetPages(), splitElement);
   auto page2Ref = source1.LoadPage(ROOT::kInvalidDescriptorId, splitElement, NTupleSize_t{0});
   EXPECT_EQ(
      0, memcmp(page2Ref.Get().GetBuffer(), "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f", 16));
#endif
}

TEST(RColumnElementEndian, DeltaSplit)
{
#ifndef R__BYTESWAP
   GTEST_SKIP() << "Skipping test on big endian node";
#else
   RColumnElement<ROOT::Internal::RColumnIndex, ENTupleColumnType::kSplitIndex32> element;
   EXPECT_EQ(element.IsMappable(), false);

   RPageSinkMock sink1(element);
   unsigned char buf1[] = {0x00, 0x01, 0x02, 0x03, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                           0x07, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x08, 0x09,
                           0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x0c, 0x0d, 0x0e, 0x0f};
   RPage page1(buf1, nullptr, 8, 4);
   page1.GrowUnchecked(4);
   sink1.CommitPage(ROOT::kInvalidDescriptorId, element, page1);

   EXPECT_EQ(0, memcmp(sink1.GetPages()[0].GetBuffer(),
                       "\x03\x04\x04\x04\x02\x04\x04\x04\x01\x04\x04\x04\x00\x04\x04\x04", 16));

   RPageSourceMock source1(sink1.GetPages(), element);
   auto page2Ref = source1.LoadPage(ROOT::kInvalidDescriptorId, element, NTupleSize_t{0});
   EXPECT_EQ(0, memcmp(page2Ref.Get().GetBuffer(),
                       "\x00\x01\x02\x03\x00\x00\x00\x00\x04\x05\x06\x07\x00\x00\x00\x00"
                       "\x08\x09\x0a\x0b\x00\x00\x00\x00\x0c\x0d\x0e\x0f\x00\x00\x00\x00",
                       32));
#endif
}
