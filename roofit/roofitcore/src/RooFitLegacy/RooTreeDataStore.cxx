/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitCore                                                       *
 * @(#)root/roofitcore:$Id$
 * Authors:                                                                  *
 *   WV, Wouter Verkerke, UC Santa Barbara, verkerke@slac.stanford.edu       *
 *   DK, David Kirkby,    UC Irvine,         dkirkby@uci.edu                 *
 *                                                                           *
 * Copyright (c) 2000-2005, Regents of the University of California          *
 *                          and Stanford University. All rights reserved.    *
 *                                                                           *
 * Redistribution and use in source and binary forms,                        *
 * with or without modification, are permitted according to the terms        *
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)             *
 *****************************************************************************/

/**
\file RooTreeDataStore.cxx
\class RooTreeDataStore
\ingroup Roofitlegacy

Remnant of the TTree-backed data storage, which was removed in ROOT 6.44. It
only exists to read datasets from old files: RooAbsData::Streamer() replaces it
with the RooVectorDataStore from convertToVectorStore() right after reading.

A RooTreeDataStore written to a file by ROOT 6.20 or later doesn't contain its
TTree. The tree is a separate object in the file, named
`RooTreeDataStore_name_title` for a dataset created as
`RooDataSet("name", "title", ...)`.
**/

#include "RooFitLegacy/RooTreeDataStore.h"

#include "RooMsgService.h"
#include "RooRealVar.h"
#include "RooVectorDataStore.h"

#include "TBuffer.h"
#include "TFile.h"
#include "TTree.h"

#include <algorithm>
#include <stdexcept>
#include <string>

////////////////////////////////////////////////////////////////////////////////
/// Constructor for the datasets of ROOT versions before 5.26, which contained
/// their TTree directly. Takes ownership of the tree.

RooTreeDataStore::RooTreeDataStore(RooStringView name, RooStringView title, const RooArgSet &vars, TTree *tree)
   : RooAbsDataStore(name, title, vars), _tree(tree), _varsww(vars)
{
}

RooTreeDataStore::~RooTreeDataStore()
{
   delete _tree;
}

void RooTreeDataStore::notImplemented()
{
   throw std::logic_error("RooTreeDataStore can only be read from old files and converted to a RooVectorDataStore.");
}

Int_t RooTreeDataStore::numEntries() const
{
   return _tree ? _tree->GetEntries() : 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Create a RooVectorDataStore with the same variables and the rows of the tree.

std::unique_ptr<RooAbsDataStore> RooTreeDataStore::convertToVectorStore()
{
   // Not the same collection as _varsww, so assign() below doesn't return early
   const RooArgSet vars{_varsww};

   auto out = std::make_unique<RooVectorDataStore>(GetName(), GetTitle(), vars, _wgtVar ? _wgtVar->GetName() : nullptr);
   out->setDirtyProp(dirtyProp());

   if (!_tree) {
      coutE(DataHandling) << "RooTreeDataStore::convertToVectorStore(" << GetName()
                          << ") the TTree with the data was not found, the dataset will be empty!" << std::endl;
      return out;
   }

   for (RooAbsArg *var : _varsww) {
      var->attachToTree(*_tree);
   }

   const Long64_t nEntries = _tree->GetEntries();
   for (Long64_t i = 0; i < nEntries; ++i) {
      _tree->GetEntry(i, 1);
      // A variable that can't read its branch type directly only gets its value when it is copied.
      vars.assign(_varsww);
      out->fill();
   }

   return out;
}

////////////////////////////////////////////////////////////////////////////////
/// Stream an object of class RooTreeDataStore. Only reading is supported.

void RooTreeDataStore::Streamer(TBuffer &R__b)
{
   if (!R__b.IsReading()) {
      notImplemented();
   }

   UInt_t R__s;
   UInt_t R__c;
   const Version_t R__v = R__b.ReadVersion(&R__s, &R__c);

   R__b.ReadClassBuffer(RooTreeDataStore::Class(), this, R__v, R__s, R__c);

   auto parent = dynamic_cast<TFile *>(R__b.GetParent());
   if (!_tree && parent) {
      // Large trees were written separately, because of the 1 GB I/O limitation.
      std::string title = GetTitle();
      std::replace(title.begin(), title.end(), ' ', '_');
      std::replace(title.begin(), title.end(), '-', '_');
      parent->GetObject((std::string("RooTreeDataStore_") + GetName() + "_" + title).c_str(), _tree);
   }
}
