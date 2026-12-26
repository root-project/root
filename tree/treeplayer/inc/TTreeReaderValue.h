// @(#)root/tree:$Id$
// Author: Axel Naumann, 2010-08-02
// Author: Vincenzo Eduardo Padulano CERN 09/2024

/*************************************************************************
 * Copyright (C) 1995-2024, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_TTreeReaderValue
#define ROOT_TTreeReaderValue

////////////////////////////////////////////////////////////////////////////
//                                                                        //
// TTreeReaderValue                                                       //
//                                                                        //
// A simple interface for reading data from trees or chains.              //
//                                                                        //
//                                                                        //
////////////////////////////////////////////////////////////////////////////

#include "TString.h"
#include "TDictionary.h"
#include "TBranchProxy.h"

#include <type_traits>
#include <vector>
#include <string>

class TBranch;
class TBranchElement;
class TLeaf;
class TTreeReader;

namespace ROOT {
namespace Internal {

/** \class TTreeReaderValueBase
Base class of TTreeReaderValue.
*/

class TTreeReaderValueBase {
public:
   /// Status flags, 0 is good
   enum ESetupStatus {
      kSetupMatchButEntryBeyondEnd =
         -10, ///< This branch has been setup, branch data type and reader template type match, but nothing can be read
              ///< because we have already reached the end of the tree.
      kSetupMakeClassModeMismatch = -9, ///< readers disagree on whether TTree::SetMakeBranch() should be on
      kSetupTreeDestructed = -8,        ///< The TTreeReader has been destructed / not set.
      kSetupNotSetup = -7,              ///< No initialization has happened yet.
      kSetupMissingCounterBranch = -6,  ///< The array cannot find its counter branch: Array[CounterBranch]
      kSetupMissingBranch = -5,         ///< The specified branch cannot be found.
      kSetupInternalError = -4,         ///< Some other error - hopefully the error message helps.
      kSetupMissingDictionary = -3,     ///< To read this branch, we need a dictionary.
      kSetupMismatch = -2,              ///< Mismatch of branch type and reader template type.
      kSetupNotACollection = -1,        ///< The branch class type is not a collection.
      kSetupMatch =
         0, ///< This branch has been set up, branch data type and reader template type match, reading should succeed.
      // kSetupMatchConversion = 1, /// This branch has been set up, the branch data type can be converted to the reader
      // template type, reading should succeed. kSetupMatchConversionCollection = 2, /// This branch has been set up,
      // the data type of the branch's collection elements can be converted to the reader template type, reading should
      // succeed. kSetupMakeClass = 3, /// This branch has been set up, enabling MakeClass mode for it, reading should
      // succeed.
      //  kSetupVoidPtr = 4,
      kSetupNoCheck = 5,
      kSetupMatchLeaf = 6, ///< This branch (or TLeaf, really) has been set up, reading should succeed.
      kSetupMatchBranch =
         7, ///< This branch has been set up, branch data type and reader template type match, reading should succeed.
   };
   enum EReadStatus {
      kReadSuccess = 0, ///< Data read okay
      kReadNothingYet,  ///< Data now yet accessed
      kReadError        ///< Problem reading data
   };

   EReadStatus ProxyRead() { return (this->*fProxyReadFunc)(); }

   EReadStatus ProxyReadDefaultImpl();

   typedef bool (ROOT::Detail::TBranchProxy::*BranchProxyRead_t)();
   template <BranchProxyRead_t Func>
   ROOT::Internal::TTreeReaderValueBase::EReadStatus ProxyReadTemplate();

   /// Return true if the branch was setup \em and \em read correctly.
   /// Use GetSetupStatus() to only check the setup status.
   bool IsValid() const { return fProxy && 0 == (int)fSetupStatus && 0 == (int)fReadStatus; }
   /// Return this TTreeReaderValue's setup status.
   /// Use this method to check e.g. whether the TTreeReaderValue is correctly setup and ready for reading.
   ESetupStatus GetSetupStatus() const { return fSetupStatus; }
   virtual EReadStatus GetReadStatus() const { return fReadStatus; }

   /// If we are reading a leaf, return the corresponding TLeaf.
   TLeaf *GetLeaf() { return fLeaf; }

   void *GetAddress();

   const char *GetBranchName() const { return fBranchName; }

   virtual ~TTreeReaderValueBase();

protected:
   TTreeReaderValueBase(TTreeReader *reader, const char *branchname, TDictionary *dict, bool opaqueRead = false);
   TTreeReaderValueBase(const TTreeReaderValueBase &);
   TTreeReaderValueBase &operator=(const TTreeReaderValueBase &);

   void RegisterWithTreeReader();
   void NotifyNewTree(TTree *newTree);

   TBranch *SearchBranchWithCompositeName(TLeaf *&myleaf, TDictionary *&branchActualType, std::string &err);
   virtual void CreateProxy();
   static const char *GetBranchDataType(TBranch *branch, TDictionary *&dict, TDictionary const *curDict);

   virtual const char *GetDerivedTypeName() const = 0;

   Detail::TBranchProxy *GetProxy() const { return fProxy; }

   void MarkTreeReaderUnavailable()
   {
      fTreeReader = nullptr;
      fSetupStatus = kSetupTreeDestructed;
   }

   /// Stringify the template argument.
   static std::string GetElementTypeName(const std::type_info &ti);

   void ErrorAboutMissingProxyIfNeeded();

   TBranch *GetBranchImpl();
   TDictionary *GetOnFileDictionaryImpl() const;

   bool fHaveLeaf : 1;                         ///< Whether the data is in a leaf
   bool fHaveStaticClassOffsets : 1;           ///< Whether !fStaticClassOffsets.empty()
   /**
    * If true, the reader will not do any type-checking against the actual
    * type held by the branch. Useful to just check if the current entry can
    * be read or not without caring about its value.
    * \note Only used by TTreeReaderOpaqueValue.
    */
   bool fOpaqueRead : 1;
   /// Whether this TTreeReaderValueBase can safely read objects of the proxied type into external memory buffers.
   ///
   /// Currently, true by default and false only if the proxied branch is a TBranchObject stored in unsplit mode. In
   /// such case, the branch could contain values of completely different types at every entry, rendering the bulk
   /// reading cumbersome.
   bool fSupportsBulkReading : 1;
   EReadStatus fReadStatus : 2;                ///< Read status of this data access
   ESetupStatus fSetupStatus = kSetupNotSetup; ///< Setup status of this data access
   TString fBranchName;                        ///< Name of the branch to read data from.
   TString fLeafName;
   TTreeReader *fTreeReader;               ///< Tree reader we belong to

   /// A TDictionary created based on what the user requests as the type of the content that this TTreeReaderValueBase
   /// will read.
   ///
   /// For example, TTreeReaderValue<T> will create this TDictionary via TDictionary::GetDictionary(typeid(T)).
   TDictionary *fUserRequestedDict;

   /// A TDictionary corresponding to the on-file type information of the branch this TTreeReaderValueBase will read
   /// from.
   ///
   /// This is retrieved in CreateProxy, after the leaf or branch has been found. This data member is used when the user
   /// requests a certain type, but the on-file type differs and the TTreeReaderValueBase would allow reading it as the
   /// user-requested type (captured in fUserRequestedDict). For example, this can happen when the on-file type is a
   /// derived class and the user requests to read values as the base class. Then, if the user wants to read values
   /// into an external memory location without type knowledge (e.g. an array of bytes), they will need this data member
   /// to compute the correct size of the memory buffer. See also GetContentSizeImpl for usage.
   TDictionary *fOnFileDict;

   Detail::TBranchProxy *fProxy = nullptr; ///< Proxy for this branch, owned by TTreeReader
   TLeaf *fLeaf = nullptr;
   std::vector<Long64_t> fStaticClassOffsets;
   typedef EReadStatus (TTreeReaderValueBase::*Read_t)();
   Read_t fProxyReadFunc = &TTreeReaderValueBase::ProxyReadDefaultImpl; ///<! Pointer to the Read implementation to use.

   // FIXME: re-introduce once we have ClassDefInline!
   // ClassDefOverride(TTreeReaderValueBase, 0);//Base class for accessors to data via TTreeReader

   friend class ::TTreeReader;

   /// Retrieve size of the in-memory type of the leaf/branch proxied by this TTreeReaderValueBase. Return zero on
   /// failure.
   ///
   /// For all intents and purposes, TTreeReaderValueBase will not allow for the on-file type and the in-memory type to
   /// differ, but the intent of this function is to return the in-memory type size.
   virtual std::size_t GetContentSizeImpl() const;
};

/**
 * \brief Read a value in a branch without knowledge of its type
 *
 * This class is helpful in situations where the actual contents of the branch
 * at the current entry are not relevant and one only wants to know whether
 * the entry can be read.
 */
class R__CLING_PTRCHECK(off) TTreeReaderOpaqueValue final : public ROOT::Internal::TTreeReaderValueBase {
public:
   TTreeReaderOpaqueValue(TTreeReader &tr, const char *branchname)
      : TTreeReaderValueBase(&tr, branchname, /*dict*/ nullptr, /*opaqueRead*/ true)
   {
   }

protected:
   const char *GetDerivedTypeName() const final { return ""; }
};

class R__CLING_PTRCHECK(off) TTreeReaderUntypedValue final : public TTreeReaderValueBase {
   std::string fElementTypeName;

public:
   TTreeReaderUntypedValue(TTreeReader &tr, std::string_view branchName, std::string_view typeName)
      : TTreeReaderValueBase(&tr, branchName.data(),
                             /*dict*/ typeName.empty() ? nullptr : TDictionary::GetDictionary(typeName.data()),
                             /*opaqueRead*/ typeName.empty() ? true : false),
        fElementTypeName(typeName)
   {
   }

   void *Get()
   {
      if (!fProxy) {
         ErrorAboutMissingProxyIfNeeded();
         return nullptr;
      }
      void *address = GetAddress(); // Needed to figure out if it's a pointer
      return fProxy->IsaPointer() ? *(void **)address : (void *)address;
   }

   std::size_t GetContentSize() const { return GetContentSizeImpl(); }

   std::function<void(void *)> GetDeleter();
   void SetAddress(void *addr, void *addrOfAddr);

   /// Signal whether this TTreeReaderUntypedValue can read values of the proxied branch into external memory buffers
   ///
   /// When wanting to read a bulk of values into an external memory buffer using the combination of GetContentSize,
   /// GetDeleter, SetAddress, SetEntry, Get, one can first call this function to check whether that would be possible.
   bool SupportsBulkReading() const { return fSupportsBulkReading; }

   TDictionary *GetOnFileDictionary() const { return GetOnFileDictionaryImpl(); }
   TBranch *GetBranch() { return GetBranchImpl(); }

protected:
   const char *GetDerivedTypeName() const final { return fElementTypeName.c_str(); }
};

} // namespace Internal
} // namespace ROOT

template <typename T>
class R__CLING_PTRCHECK(off) TTreeReaderValue final : public ROOT::Internal::TTreeReaderValueBase {
   // R__CLING_PTRCHECK is disabled because pointer / types are checked by CreateProxy().

public:
   using NonConstT_t = typename std::remove_const<T>::type;
   TTreeReaderValue() = delete;
   TTreeReaderValue(TTreeReader &tr, const char *branchname)
      : TTreeReaderValueBase(&tr, branchname, TDictionary::GetDictionary(typeid(NonConstT_t)))
   {
   }

   /// Return a pointer to the value of the current entry.
   /// Return a nullptr and print an error if no entry has been loaded yet.
   /// The returned address is guaranteed to stay constant while a given TTree is being read from a given file,
   /// unless the branch addresses are manipulated directly (e.g. through TTree::SetBranchAddress()).
   /// The address might also change when the underlying TTree/TFile is switched, e.g. when a TChain switches files.
   T *Get()
   {
      if (!fProxy) {
         ErrorAboutMissingProxyIfNeeded();
         return nullptr;
      }
      void *address = GetAddress(); // Needed to figure out if it's a pointer
      return fProxy->IsaPointer() ? *(T **)address : (T *)address;
   }

   /// Return a pointer to the value of the current entry.
   /// Equivalent to Get().
   T *operator->() { return Get(); }

   /// Return a reference to the value of the current entry.
   /// Equivalent to dereferencing the pointer returned by Get(). Behavior is undefined if no entry has been loaded yet.
   /// Most likely a crash will occur.
   T &operator*() { return *Get(); }

protected:
   // FIXME: use IsA() instead once we have ClassDefTInline
   /// Get the template argument as a string.
   const char *GetDerivedTypeName() const override
   {
      static const std::string sElementTypeName = GetElementTypeName(typeid(T));
      return sElementTypeName.data();
   }

   // FIXME: re-introduce once we have ClassDefTInline!
   // ClassDefT(TTreeReaderValue, 0);//Accessor to data via TTreeReader
};

namespace cling {
std::string printValue(ROOT::Internal::TTreeReaderValueBase *val);
template <typename T>
std::string printValue(TTreeReaderValue<T> *val)
{
   return printValue(static_cast<ROOT::Internal::TTreeReaderValueBase *>(val));
}
} // namespace cling

#endif // ROOT_TTreeReaderValue
