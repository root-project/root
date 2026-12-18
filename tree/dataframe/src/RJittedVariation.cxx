// Author: Enrico Guiraud CERN  02/2021

/*************************************************************************
 * Copyright (C) 1995-2021, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/RDF/RJittedVariation.hxx>

#include <cassert>

using namespace ROOT::Internal::RDF;

RJittedVariation::~RJittedVariation() {}

void RJittedVariation::InitSlot(TTreeReader *r, unsigned int slot)
{
   assert(fConcreteVariation != nullptr);
   fConcreteVariation->InitSlot(r, slot);
}

std::pair<void *, std::size_t> RJittedVariation::GetBulkBeginPtrAndContentSize(unsigned int slot,
                                                                               const std::string &column,
                                                                               const std::string &variation)
{
   assert(fConcreteVariation != nullptr);
   return fConcreteVariation->GetBulkBeginPtrAndContentSize(slot, column, variation);
}

const std::type_info &RJittedVariation::GetTypeId() const
{
   assert(fConcreteVariation != nullptr);
   return fConcreteVariation->GetTypeId();
}

void RJittedVariation::Update(unsigned int slot, const ROOT::Internal::RDF::RMaskedEntryRange &mask)
{
   assert(fConcreteVariation != nullptr);
   fConcreteVariation->Update(slot, mask);
}

void RJittedVariation::FinalizeSlot(unsigned int slot)
{
   assert(fConcreteVariation != nullptr);
   fConcreteVariation->FinalizeSlot(slot);
}
