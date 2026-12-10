/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitCore                                                       *
 *    File: $Id$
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
#ifndef ROO_TREE_DATA_STORE
#define ROO_TREE_DATA_STORE

#include "RooAbsDataStore.h"

class RooRealVar;
class TTree;

class RooTreeDataStore : public RooAbsDataStore {
public:
   RooTreeDataStore() = default;
   RooTreeDataStore(RooStringView name, RooStringView title, const RooArgSet &vars, TTree *tree);
   ~RooTreeDataStore() override;

   std::unique_ptr<RooAbsDataStore> convertToVectorStore();

   Int_t numEntries() const override;

   // The data store interface is not implemented: all of these functions throw.
   using RooAbsDataStore::get;
   RooAbsDataStore *clone(const char * = nullptr) const override { notImplemented(); }
   RooAbsDataStore *clone(const RooArgSet &, const char * = nullptr) const override { notImplemented(); }
   std::unique_ptr<RooAbsDataStore> reduce(RooStringView, RooStringView, const RooArgSet &, const RooFormulaVar *,
                                           const char *, std::size_t, std::size_t) override
   {
      notImplemented();
   }
   Int_t fill() override { notImplemented(); }
   const RooArgSet *get(Int_t) const override { notImplemented(); }
   double weight() const override { notImplemented(); }
   double weightError(RooAbsData::ErrorType = RooAbsData::Poisson) const override { notImplemented(); }
   void weightError(double &, double &, RooAbsData::ErrorType = RooAbsData::Poisson) const override
   {
      notImplemented();
   }
   bool isWeighted() const override { notImplemented(); }
   RooAbsData::RealSpans getBatches(std::size_t, std::size_t) const override { notImplemented(); }
   std::span<const double> getWeightBatch(std::size_t, std::size_t) const override { notImplemented(); }
   bool changeObservableName(const char *, const char *) override { notImplemented(); }
   RooAbsArg *addColumn(RooAbsArg &, bool = true) override { notImplemented(); }
   RooAbsDataStore *merge(const RooArgSet &, std::list<RooAbsDataStore *>) override { notImplemented(); }
   void append(RooAbsDataStore &) override { notImplemented(); }
   void reset() override { notImplemented(); }
   void attachBuffers(const RooArgSet &) override { notImplemented(); }
   void resetBuffers() override { notImplemented(); }
   void loadValues(const RooAbsDataStore *, const RooFormulaVar * = nullptr, const char * = nullptr, std::size_t = 0,
                   std::size_t = std::numeric_limits<std::size_t>::max()) override
   {
      notImplemented();
   }

private:
   [[noreturn]] static void notImplemented();

   TTree *_tree = nullptr;        ///< TTree holding the data points
   RooArgSet _varsww;             ///< Variables, including the weight variable
   RooRealVar *_wgtVar = nullptr; ///< Pointer to weight variable (if set)

   ClassDefOverride(RooTreeDataStore, 3) // Read-only remnant of the TTree-based data storage class
};

#endif
