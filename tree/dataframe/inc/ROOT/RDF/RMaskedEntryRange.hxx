// Author: Vincenzo Eduardo Padulano, Enrico Guiraud

#ifndef ROOT_RDF_RMASKEDENTRYRANGE
#define ROOT_RDF_RMASKEDENTRYRANGE

#include <ROOT/RVec.hxx>

#include <cassert>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <utility>

namespace ROOT::Internal::RDF {

/// RDataFrame's internal representation of an entry range with a boolean mask.
/// The mask carries information about the current size of the bulk, which could dynamically change during the
/// computation graph run.
class RMaskedEntryRange {
   ROOT::RVec<bool> fMask{};        ///< Boolean mask. Its size is set at construction time.
   std::uint64_t fBulkBeginEntry{}; ///< Entry number of the first entry in the range this mask corresponds to.

public:
   explicit RMaskedEntryRange(std::size_t size, bool set = true, std::uint64_t bulkBeginEntry = 0)
      : fMask(size, set), fBulkBeginEntry(bulkBeginEntry)
   {
   }
   explicit RMaskedEntryRange(const ROOT::RVec<bool> &mask, std::uint64_t bulkBeginEntry)
      : fMask(mask), fBulkBeginEntry(bulkBeginEntry)
   {
   }

   bool operator[](std::size_t idx) const { return fMask[idx]; }
   bool &operator[](std::size_t idx) { return fMask[idx]; }
   std::uint64_t GetFirstEntry() const { return fBulkBeginEntry; }
   void SetFirstEntry(std::uint64_t e) { fBulkBeginEntry = e; }
   std::size_t GetBulkSize() const { return fMask.size(); }
   void AdoptNewMask(ROOT::RVec<bool> &&newMask) { fMask = std::move(newMask); }

   /// \brief Activate elements in this mask corresponding to true elements in \p other.
   void Union(const RMaskedEntryRange &other)
   {
      assert(GetBulkSize() == other.GetBulkSize());
      for (std::size_t i = 0u; i < other.GetBulkSize(); ++i)
         fMask[i] |= other[i];
   }

   // \brief Check if active indices of this mask correspond to active indices of \p other.
   ///
   /// Return std::numeric_limits<std::size_t>::max() if this mask is a superset of other.
   /// Otherwise return the index of the first entry in other that is not contained in this mask.
   /// Does _not_ check whether this->fBulkBeginEntry is equal to other.fBulkBeginEntry.
   std::size_t Mismatch(const RMaskedEntryRange &other) const
   {
      for (std::size_t i = 0u; i < other.GetBulkSize(); ++i)
         if (other.fMask[i] && !fMask[i])
            return i;

      return std::numeric_limits<std::size_t>::max();
   }

   // \brief Return pointer to beginning of mask array, can be used by column readers.
   const bool *GetMaskBeginPtr() const { return fMask.data(); }
};

} // namespace ROOT::Internal::RDF
#endif
