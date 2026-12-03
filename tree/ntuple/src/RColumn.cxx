/// \file RColumn.cxx
/// \author Jakob Blomer <jblomer@cern.ch>
/// \date 2018-10-04

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/RColumn.hxx>
#include <ROOT/RNTupleDescriptor.hxx>
#include <ROOT/RPageStorage.hxx>

#include <TError.h>

#include <algorithm>
#include <cassert>
#include <utility>

void ROOT::Internal::RWriteColumn::ConnectPageSink(ROOT::DescriptorId_t fieldId, RPageSink &pageSink,
                                                   ROOT::NTupleSize_t firstElementIndex)
{
   fInitialNElements = pageSink.GetWriteOptions().GetInitialUnzippedPageSize() / fElement->GetSize();
   if (fInitialNElements < 1) {
      throw RException(R__FAIL("initial page size is too small for at least one element"));
   }

   fPageSink = &pageSink;
   fFirstElementIndex = firstElementIndex;

   auto columnBuilder = fPageSink->NewColumn();
   fOnDiskId = columnBuilder.GetPhysicalColumnId();

   columnBuilder.FieldId(fieldId)
      .BitsOnStorage(GetBitsOnStorage())
      .ValueRange(GetValueRange())
      .Type(GetType())
      .Index(GetIndex())
      .RepresentationIndex(GetRepresentationIndex())
      .FirstElementIndex(firstElementIndex);
   // For late model extension, we assume that the primary column representation is the active one for the
   // deferred range. All other representations are suppressed.
   if (firstElementIndex > 0 && GetRepresentationIndex() > 0)
      columnBuilder.SetSuppressedDeferred();
   fPageSink->CommitColumn(columnBuilder.MoveDescriptor().Unwrap());

   fWritePage = fPageSink->ReservePage(*this, fInitialNElements);
   if (fWritePage.IsNull())
      throw RException(R__FAIL("page buffer memory budget too small"));
}

void ROOT::Internal::RWriteColumn::Flush()
{
   if (fWritePage.GetNElements() == 0)
      return;

   fPageSink->CommitPage(fOnDiskId, *fElement, fWritePage);
   fWritePage = fPageSink->ReservePage(*this, fInitialNElements);
   R__ASSERT(!fWritePage.IsNull());
   fWritePage.Reset(fNElements);
}

void ROOT::Internal::RWriteColumn::CommitSuppressed()
{
   fPageSink->CommitSuppressedColumn(fOnDiskId);
}

void ROOT::Internal::RReadColumn::ConnectPageSource(ROOT::DescriptorId_t fieldId, RPageSource &pageSource)
{
   fPageSource = &pageSource;
   fOnDiskId = fPageSource->AddColumn(fieldId, fIndex, fRepresentationIndex, fElement->GetIdentifier());
}

ROOT::Internal::RReadColumn::~RReadColumn()
{
   if (fPageSource)
      fPageSource->DropColumn(fOnDiskId, fElement->GetIdentifier());
}

bool ROOT::Internal::RReadColumn::TryMapPage(ROOT::NTupleSize_t globalIndex)
{
   if (!fTeam) {
      fReadPageRef = fPageSource->LoadPage(fOnDiskId, *fElement, globalIndex);
      return fReadPageRef.Get().Contains(globalIndex);
   }

   const auto nTeam = fTeam->fMembers.size();
   std::size_t iTeam = 1;
   do {
      const auto other = fTeam->fMembers.at(fTeam->fLastGoodTeamIdx);
      fReadPageRef = fPageSource->LoadPage(other->fOnDiskId, *other->fElement, globalIndex);
      if (!fReadPageRef.Get().IsNull())
         break;
      fTeam->fLastGoodTeamIdx = (fTeam->fLastGoodTeamIdx + 1) % nTeam;
      iTeam++;
   } while (iTeam <= nTeam);

   return fReadPageRef.Get().Contains(globalIndex);
}

bool ROOT::Internal::RReadColumn::TryMapPage(RNTupleLocalIndex localIndex)
{
   if (!fTeam) {
      fReadPageRef = fPageSource->LoadPage(fOnDiskId, *fElement, localIndex);
      return fReadPageRef.Get().Contains(localIndex);
   }

   const auto nTeam = fTeam->fMembers.size();
   std::size_t iTeam = 1;
   do {
      const auto other = fTeam->fMembers.at(fTeam->fLastGoodTeamIdx);
      fReadPageRef = fPageSource->LoadPage(other->fOnDiskId, *other->fElement, localIndex);
      if (!fReadPageRef.Get().IsNull())
         break;
      fTeam->fLastGoodTeamIdx = (fTeam->fLastGoodTeamIdx + 1) % nTeam;
      iTeam++;
   } while (iTeam <= nTeam);

   return fReadPageRef.Get().Contains(localIndex);
}

void ROOT::Internal::RReadColumn::MergeTeams(RReadColumn &other)
{
   if (!fTeam) {
      fTeam = std::make_unique<RTeam>();
      fTeam->fMembers.emplace_back(this);
   }
   if (!other.fTeam) {
      other.fTeam = std::make_unique<RTeam>();
      other.fTeam->fMembers.emplace_back(&other);
   }

   // We are working on very small vectors here, so quadratic complexity works
   for (auto *c : other.fTeam->fMembers) {
      if (std::find(fTeam->fMembers.begin(), fTeam->fMembers.end(), c) == fTeam->fMembers.end())
         fTeam->fMembers.emplace_back(c);
   }

   for (auto c : fTeam->fMembers) {
      if (c == this)
         continue;
      c->fTeam->fMembers = fTeam->fMembers;
   }
}
