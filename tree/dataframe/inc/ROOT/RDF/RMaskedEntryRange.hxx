// Author: Vincenzo Eduardo Padulano, Enrico Guiraud

#ifndef ROOT_RDF_RMASKEDENTRYRANGE
#define ROOT_RDF_RMASKEDENTRYRANGE

#include <ROOT/RVec.hxx>

#include <cstdint>
#include <cstddef>

namespace ROOT::Internal::RDF {

/// RDataFrame's internal representation of an entry range with a boolean mask.
/// The mask carries information about the current size of the bulk, which could dynamically change during the
/// computation graph run.
class RMaskedEntryRange {
   ROOT::RVec<bool> fMask{}; ///< Boolean mask. Its size is set at construction time.
   std::uint64_t fBegin{};   ///< Entry number of the first entry in the range this mask corresponds to.

public:
   RMaskedEntryRange(std::size_t size, bool set = true, std::uint64_t entry = 0) : fMask(size, set), fBegin(entry) {}
   RMaskedEntryRange(const ROOT::RVec<bool> &mask, std::uint64_t begin) : fMask(mask), fBegin(begin) {}
   const bool &operator[](std::size_t idx) const { return fMask.at(idx); }
   bool &operator[](std::size_t idx) { return fMask.at(idx); }
   std::uint64_t GetFirstEntry() const { return fBegin; }
   void SetFirstEntry(std::uint64_t e) { fBegin = e; }
   std::size_t GetBulkSize() const { return fMask.size(); }
   void SetAll(bool val) { std::fill(fMask.begin(), fMask.end(), val); }
   ROOT::RVec<std::size_t> GetValidIndices() const
   {
      ROOT::RVec<std::size_t> validIndices{};
      for (std::size_t i = 0; i < fMask.size(); ++i) {
         if (fMask[i])
            validIndices.push_back(i);
      }
      return validIndices;
   }
   void Union(const RMaskedEntryRange &other)
   {
      for (std::size_t i = 0u; i < other.GetBulkSize(); ++i)
         fMask[i] |= other[i];
   }

   // Return std::numeric_limits<std::size_t>::max() if this mask is a superset of other.
   // Otherwise return the index of the first entry in other that is not contained in this mask.
   // Does _not_ check whether this->fBegin is equal to other.fBegin.
   std::size_t Contains(const RMaskedEntryRange &other)
   {
      for (std::size_t i = 0u; i < other.GetBulkSize(); ++i)
         if (other.fMask[i] && !fMask[i])
            return i;

      return std::numeric_limits<std::size_t>::max();
   }

   const ROOT::RVec<bool> &GetMask() const { return fMask; }
};

} // namespace ROOT::Internal::RDF
#endif
