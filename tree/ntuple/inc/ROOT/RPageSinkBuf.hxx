/// \file ROOT/RPageSinkBuf.hxx
/// \author Jakob Blomer <jblomer@cern.ch>
/// \author Max Orok <maxwellorok@gmail.com>
/// \author Javier Lopez-Gomez <javier.lopez.gomez@cern.ch>
/// \date 2021-03-17

/*************************************************************************
 * Copyright (C) 1995-2021, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_RPageSinkBuf
#define ROOT_RPageSinkBuf

#include <ROOT/RNTupleMetrics.hxx>
#include <ROOT/RPageStorage.hxx>

#include <atomic>
#include <cstddef>
#include <deque>
#include <functional>
#include <iterator>
#include <memory>
#include <tuple>

namespace ROOT {
namespace Internal {

// clang-format off
/**
\class ROOT::Internal::RPageSinkBuf
\ingroup NTuple
\brief Wrapper sink that coalesces cluster column page writes
*/
// clang-format on
class RPageSinkBuf : public RPageSink {
   /// A buffered column. The column is not responsible for RPage memory management (i.e. ReservePage),
   /// which is handled by the enclosing RPageSinkBuf.
   class RColumnBuf {
   public:
      struct RPageZipItem {
         RPage fPage;
         // Compression scratch buffer for fSealedPage.
         std::unique_ptr<unsigned char[]> fBuf;
         RSealedPage *fSealedPage = nullptr;
         bool IsSealed() const { return fSealedPage != nullptr; }
      };

      RColumnBuf() = default;
      RColumnBuf(const RColumnBuf&) = delete;
      RColumnBuf& operator=(const RColumnBuf&) = delete;
      RColumnBuf(RColumnBuf &&) = default;
      RColumnBuf &operator=(RColumnBuf &&) = default;
      ~RColumnBuf() { DropBufferedPages(); }

      /// Returns a reference to the newly buffered page. The reference remains
      /// valid until DropBufferedPages().
      RPageZipItem &BufferPage()
      {
         // Safety: Insertion at the end of a deque never invalidates references
         // to existing elements.
         return fBufferedPages.emplace_back();
      }
      bool IsEmpty() const { return fBufferedPages.empty(); }
      bool HasSealedPagesOnly() const { return fBufferedPages.size() == fSealedPages.size(); }
      const SealedPageSequence_t &GetSealedPages() const { return fSealedPages; }

      void DropBufferedPages();

      // The returned reference points to a default-constructed RSealedPage. It can be used
      // to fill in data after sealing.
      RSealedPage &RegisterSealedPage()
      {
         return fSealedPages.emplace_back();
      }

   private:
      /// Using a deque guarantees that element iterators are never invalidated
      /// by appends to the end of the iterator by BufferPage.
      std::deque<RPageZipItem> fBufferedPages;
      /// Pages that have been already sealed by a concurrent task. A vector commit can be issued if all
      /// buffered pages have been sealed.
      /// Note that each RSealedPage refers to the same buffer as `fBufferedPages[i].fBuf` for some value of `i`, and
      /// thus owned by RPageZipItem
      SealedPageSequence_t fSealedPages;
   };

   /// I/O performance counters that get registered in fMetrics
   struct RCounters {
      ROOT::Experimental::Detail::RNTuplePlainCounter &fParallelZip;
      ROOT::Experimental::Detail::RNTupleAtomicCounter &fTimeWallZip;
      ROOT::Experimental::Detail::RNTuplePlainCounter &fTimeWallCriticalSection;
      ROOT::Experimental::Detail::RNTupleTickCounter<ROOT::Experimental::Detail::RNTupleAtomicCounter> &fTimeCpuZip;
      ROOT::Experimental::Detail::RNTupleTickCounter<ROOT::Experimental::Detail::RNTuplePlainCounter>
         &fTimeCpuCriticalSection;
   };
   std::unique_ptr<RCounters> fCounters;
   /// The inner sink, responsible for actually performing I/O.
   std::unique_ptr<RPageSink> fInnerSink;
   /// Maximum column ID returned by the inner sink. Used to size fBufferedColumns. We expect column IDs to be
   /// equal (or almost equal) to the column count.
   DescriptorId_t fMaxPhysicalColumnId = 0;
   /// The sum of uncompressed bytes in buffered pages. Used to heuristically reduce the memory usage.
   std::atomic<std::size_t> fBufferedUncompressed = 0;
   /// Vector of buffered column pages. Indexed by column id.
   std::vector<RColumnBuf> fBufferedColumns;
   /// Columns committed as suppressed are stored and passed to the inner sink at cluster commit
   std::vector<DescriptorId_t> fSuppressedColumns;
   /// For parallel page compression
   RNTupleTaskScheduler *fTaskScheduler = nullptr;

   void WaitForAllTasks();
   void FlushClusterImpl(const std::function<void(void)> &FlushClusterFn);

   void InitImpl(ROOT::RNTupleModel &model) final { CallInitImplOn(*fInnerSink, model); }
   RNTupleLink CommitDatasetImpl() final;

public:
   explicit RPageSinkBuf(std::unique_ptr<RPageSink> inner);
   RPageSinkBuf(const RPageSinkBuf&) = delete;
   RPageSinkBuf& operator=(const RPageSinkBuf&) = delete;
   RPageSinkBuf(RPageSinkBuf &&) = delete;
   RPageSinkBuf &operator=(RPageSinkBuf &&) = delete;
   ~RPageSinkBuf() override;

   void SetTaskScheduler(RNTupleTaskScheduler *taskScheduler) final { fTaskScheduler = taskScheduler; }

   void BeginSchemaUpdate(const RNTupleModelChangeset &cs) final { fInnerSink->BeginSchemaUpdate(cs); }
   RFieldDescriptorBuilder NewField() final { return fInnerSink->NewField(); }
   void CommitField(RFieldDescriptor fieldDesc) final { fInnerSink->CommitField(std::move(fieldDesc)); }
   void CommitProjectedField(DescriptorId_t sourceFieldId, RFieldDescriptor fieldDesc) final
   {
      fInnerSink->CommitProjectedField(sourceFieldId, std::move(fieldDesc));
   }
   RColumnDescriptorBuilder NewColumn() final;
   void CommitColumn(RColumnDescriptor columnDesc) final { fInnerSink->CommitColumn(std::move(columnDesc)); }
   void CommitSchemaUpdate(const RNTupleModelChangeset &cs) final;

   void CommitHeader() final { fInnerSink->CommitHeader(); }

   const ROOT::RNTupleDescriptor &GetDescriptor() const final { return fInnerSink->GetDescriptor(); }
   ROOT::NTupleSize_t GetNCommittedEntries() const final { return fInnerSink->GetNCommittedEntries(); }

   void UpdateExtraTypeInfo(const ROOT::RExtraTypeInfoDescriptor &extraTypeInfo) final;

   void CommitSuppressedColumn(DescriptorId_t physicalColumnId) final;
   void CommitPage(DescriptorId_t physicalColumnId, const RColumnElementBase &elem, const RPage &page) final;
   void CommitSealedPage(ROOT::DescriptorId_t physicalColumnId, const RSealedPage &sealedPage) final;
   void CommitSealedPageV(std::span<RSealedPageGroup> ranges) final;
   std::uint64_t CommitCluster(ROOT::NTupleSize_t nNewEntries) final;
   RStagedCluster StageCluster(ROOT::NTupleSize_t nNewEntries) final;
   void CommitStagedClusters(std::span<RStagedCluster> clusters) final;
   void CommitClusterGroup() final;

   RPage ReservePage(RWriteColumn &column, std::size_t nElements) final
   {
      return fInnerSink->ReservePage(column, nElements);
   }

   std::unique_ptr<RPageSink> CloneAsHidden(std::string_view name, const RNTupleWriteOptions &opts) const final
   {
      return fInnerSink->CloneAsHidden(name, opts);
   }
   void CommitAttributeSet(std::string_view attrSetName, const RNTupleLink &attrAnchorInfo) final
   {
      fInnerSink->CommitAttributeSet(attrSetName, attrAnchorInfo);
   }
}; // RPageSinkBuf

} // namespace Internal
} // namespace ROOT

#endif
