// Author: Enrico Guiraud, Danilo Piparo CERN  09/2018

/*************************************************************************
 * Copyright (C) 1995-2018, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_RDEFINEBASE
#define ROOT_RDEFINEBASE

#include "ROOT/RDF/GraphNode.hxx"
#include "ROOT/RDF/RColumnRegister.hxx"
#include "ROOT/RDF/RSampleInfo.hxx"
#include "ROOT/RDF/Utils.hxx"
#include "ROOT/RVec.hxx"
#include <ROOT/RDF/RMaskedEntryRange.hxx>

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

class TTreeReader;

namespace ROOT {
namespace RDF {
class RDataSource;
}
namespace Detail {
namespace RDF {

class RLoopManager;

namespace RDFInternal = ROOT::Internal::RDF;

class RDefineBase {
protected:
   const std::string fName; ///< The name of the custom column
   const std::string fType; ///< The type of the custom column as a text string
   /// Which entries in the current bulk are valid, per slot
   std::vector<ROOT::Internal::RDF::RMaskedEntryRange> fMaskPerSlot;
   RDFInternal::RColumnRegister fColRegister;
   RLoopManager *fLoopManager; // non-owning pointer to the RLoopManager
   const ROOT::RDF::ColumnNames_t fColumnNames;
   /// The nth flag signals whether the nth input column is a custom column or not.
   ROOT::RVecB fIsDefine;
   std::vector<std::string> fVariationDeps; ///< List of systematic variations that affect the value of this define.
   std::string fVariation;                  ///< This indicates for what variation this define evaluates values.

public:
   RDefineBase(std::string_view name, std::string_view type, const RDFInternal::RColumnRegister &colRegister,
               RLoopManager &lm, const ColumnNames_t &columnNames, const std::string &variationName = "nominal");

   RDefineBase &operator=(const RDefineBase &) = delete;
   RDefineBase &operator=(RDefineBase &&) = delete;
   virtual ~RDefineBase();
   virtual void InitSlot(TTreeReader *r, unsigned int slot) = 0;
   /// Return the (type-erased) address of the beginning of the bulk of defined values, as well as the size of each
   /// value. The pointer can be safely cast back to a T*, and using the size readers can move to the correct location
   /// of the type-erased array, i.e. static_cast<T *>(ret.first + N * ret.second) will give a pointer of the correct
   /// type to the value at position N in the bulk
   virtual std::pair<void *, std::size_t> GetBulkBeginPtrAndContentSize(unsigned int slot) = 0;
   virtual const std::type_info &GetTypeId() const = 0;
   std::string GetName() const;
   std::string GetTypeName() const;
   /// Update the value at the address returned by GetValuePtr with the content corresponding to the given entry
   virtual void Update(unsigned int slot, const ROOT::Internal::RDF::RMaskedEntryRange &mask) = 0;
   /// Update function to be called once per sample, used if the derived type is a RDefinePerSample
   virtual void Update(unsigned int /*slot*/, const ROOT::RDF::RSampleInfo &/*id*/) {}
   /// Clean-up operations to be performed at the end of a task.
   virtual void FinalizeSlot(unsigned int slot) = 0;

   const std::vector<std::string> &GetVariations() const { return fVariationDeps; }

   /// Create clones of this Define that work with values in varied "universes".
   virtual void MakeVariations(const std::vector<std::string> &variations) = 0;

   /// Return a clone of this Define that works with values in the variationName "universe".
   virtual RDefineBase &GetVariedDefine(const std::string &variationName) = 0;
};

} // ns RDF
} // ns Detail
} // ns ROOT

#endif // ROOT_RDEFINEBASE
