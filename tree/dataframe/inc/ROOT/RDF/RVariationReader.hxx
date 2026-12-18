// Author: Enrico Guiraud CERN 11/2021

/*************************************************************************
 * Copyright (C) 1995-2021, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_RDF_RVARIATIONREADER
#define ROOT_RDF_RVARIATIONREADER

#include "RColumnReaderBase.hxx"
#include "RVariationBase.hxx"
#include <Rtypes.h> // Long64_t, R__CLING_PTRCHECK

#include <limits>
#include <type_traits>

namespace ROOT {
namespace Internal {
namespace RDF {

/// Column reader that reads the value for a specific column, variation and slot.
class R__CLING_PTRCHECK(off) RVariationReader final : public ROOT::Detail::RDF::RColumnReaderBase {
   RVariationBase *fVariation;

   /// Address of the beginning of the current bulk and size of one element. Retrieved via GetBulkBeginPtrAndContentSize
   std::pair<void *, std::size_t> fValuePtrAndSize;

   /// The slot this value belongs to.
   unsigned int fSlot = std::numeric_limits<unsigned int>::max();

   void *GetImpl(std::size_t entryInBulk) final
   {
      return reinterpret_cast<std::byte *>(fValuePtrAndSize.first) + entryInBulk * fValuePtrAndSize.second;
   }

   void LoadImpl(const ROOT::Internal::RDF::RMaskedEntryRange &mask) final { fVariation->Update(fSlot, mask); }

public:
   RVariationReader(unsigned int slot, const std::string &colName, const std::string &variationName,
                    RVariationBase &variation)
      : fVariation(&variation),
        fValuePtrAndSize(variation.GetBulkBeginPtrAndContentSize(slot, colName, variationName)),
        fSlot(slot)
   {
   }
};

class RVariationsWithReaders {
   // this is a shared_ptr only because we have to track its lifetime with a weak_ptr that we pass to jitted code
   // (see BookVariationJit). it is never null.
   std::shared_ptr<RVariationBase> fVariation;
   // Column readers for this RVariation for a given variation (map key) and a given slot (vector element).
   std::vector<std::unordered_map<std::string, std::unique_ptr<RVariationReader>>> fReadersPerVariation;

public:
   RVariationsWithReaders(std::shared_ptr<RVariationBase> variation, unsigned int nSlots);
   RVariationBase &GetVariation() const { return *fVariation; }
   RVariationReader &GetReader(unsigned int slot, const std::string &colName, const std::string &variationName);
};

} // namespace RDF
} // namespace Internal
} // namespace ROOT

#endif
