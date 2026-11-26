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
\file RooLinkedList.cxx
\class RooLinkedList
\ingroup Roofitcore

Collection class for internal use, storing a collection of TObject pointers
in a vector. It can optionally add a hash table to speed up lookup by name in
large collections.
Use RooAbsCollection derived objects for public use
(e.g. RooArgSet or RooArgList)
**/

#include "RooLinkedList.h"

#include "RooLinkedListIter.h"
#include "RooAbsArg.h"
#include "RooAbsData.h"
#include "RooMsgService.h"

#include "TBuffer.h"
#include "TROOT.h"

#include <algorithm>
#include <cstring>
#include <iostream>

namespace {

// The name pointer of a RooAbsArg or RooAbsData, or nullptr for other objects.
const TNamed *namePtr(TObject const *obj)
{
   if (auto arg = dynamic_cast<RooAbsArg const *>(obj))
      return arg->namePtr();
   if (auto data = dynamic_cast<RooAbsData const *>(obj))
      return data->namePtr();
   return nullptr;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Copy constructor

RooLinkedList::RooLinkedList(const RooLinkedList &other)
   : TObject(other), _hashThresh(other._hashThresh), _name(other._name), _useNptr(other._useNptr)
{
   if (other._htableName)
      _htableName = std::make_unique<HashTableByName>();
   for (TObject *obj : other._list)
      Add(obj);
}

////////////////////////////////////////////////////////////////////////////////
/// Assignment operator, copy contents from 'other'

RooLinkedList& RooLinkedList::operator=(const RooLinkedList& other)
{
  // Prevent self-assignment
  if (&other==this) return *this ;

  // remove old elements
  Clear();
  // Copy elements
  for (TObject *obj : other._list)
     Add(obj);

  return *this ;
}

////////////////////////////////////////////////////////////////////////////////
/// Change the threshold for hash-table use to given size.
/// If a hash table exists when this method is called, it is regenerated.

void RooLinkedList::setHashTableSize(Int_t size)
{
   if (size < 0) {
      coutE(InputArguments) << "RooLinkedList::setHashTable() ERROR size must be positive" << std::endl;
      return;
   }
   if (size == 0) {
      // Remove existing hash table
      _htableName.reset();
      return;
   }

   if (!_htableName) {
      // (Re)create hash table
      _htableName = std::make_unique<HashTableByName>(size);
      for (TObject *obj : _list)
         _htableName->insert({obj->GetName(), obj});
   }

   _htableName->reserve(size);
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor

RooLinkedList::~RooLinkedList()
{
   // Required since we overload TObject::Hash.
   ROOT::CallRecursiveRemoveIfNeeded(*this);
}

////////////////////////////////////////////////////////////////////////////////
/// Insert object into collection

void RooLinkedList::Add(TObject *arg)
{
   if (!arg)
      return;

   // Only use RooAbsArg::namePtr() in lookup-by-name if all elements have it
   if (!dynamic_cast<RooAbsArg *>(arg) && !dynamic_cast<RooAbsData *>(arg))
      _useNptr = false;

   if (!_htableName && _hashThresh > 0 && GetSize() > _hashThresh)
      setHashTableSize(_hashThresh);

   _list.push_back(arg);
   if (_htableName)
      _htableName->insert({arg->GetName(), arg});
}

////////////////////////////////////////////////////////////////////////////////
/// Remove object from collection

bool RooLinkedList::Remove(TObject *arg)
{
   auto found = std::find(_list.begin(), _list.end(), arg);
   if (found == _list.end())
      return false;

   if (_htableName)
      _htableName->erase(arg->GetName());
   _list.erase(found);
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// If one of the TObject we have a referenced to is deleted, remove the
/// reference.

void RooLinkedList::RecursiveRemove(TObject *obj)
{
   Remove(obj); // This is a nop if the obj is not in the collection.
}

////////////////////////////////////////////////////////////////////////////////
/// Return object stored in sequential position given by index.
/// If index is out of range, a null pointer is returned.

TObject *RooLinkedList::At(Int_t index) const
{
   return index < 0 || index >= GetSize() ? nullptr : _list[index];
}

////////////////////////////////////////////////////////////////////////////////
/// Replace object 'oldArg' in collection with new object 'newArg'.
/// If 'oldArg' is not found in collection false is returned

bool RooLinkedList::Replace(const TObject *oldArg, const TObject *newArg)
{
   auto found = std::find(_list.begin(), _list.end(), oldArg);
   if (found == _list.end())
      return false;

   if (_htableName) {
      _htableName->erase(oldArg->GetName());
      _htableName->insert({newArg->GetName(), newArg});
   }
   *found = const_cast<TObject *>(newArg);
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Return pointer to object with given name. If no such object
/// is found return a null pointer.

TObject* RooLinkedList::FindObject(const char* name) const
{
  return find(name) ;
}

////////////////////////////////////////////////////////////////////////////////
/// Find object in list. If list contains object return
/// (same) pointer to object, otherwise return null pointer

TObject *RooLinkedList::FindObject(const TObject *obj) const
{
   return std::find(_list.begin(), _list.end(), obj) != _list.end() ? const_cast<TObject *>(obj) : nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Remove all elements from collection

void RooLinkedList::Clear(Option_t *)
{
   _list.clear();
   if (_htableName)
      _htableName->clear();
}

////////////////////////////////////////////////////////////////////////////////
/// Remove all elements in collection and delete all elements
/// NB: Collection does not own elements, this function should
/// be used judiciously by caller.

void RooLinkedList::Delete(Option_t *)
{
   std::vector<TObject *> objects = std::move(_list);
   Clear();
   for (TObject *obj : objects)
      delete obj;
}

////////////////////////////////////////////////////////////////////////////////
/// Return pointer to object with given name in collection.
/// If no such object is found, return null pointer.

TObject *RooLinkedList::find(const char *name) const
{
   auto findByNamePtr = [&](const TNamed *nptr) -> TObject * {
      auto found = std::find_if(_list.begin(), _list.end(), [&](TObject *obj) { return namePtr(obj) == nptr; });
      return found != _list.end() ? *found : nullptr;
   };

   if (_htableName) {
      auto found = _htableName->find(name);
      if (found != _htableName->end())
         return const_cast<TObject *>(found->second);
      // The hash table misses elements that were renamed to 'name' after they were added
      if (_useNptr) {
         const TNamed *nptr = RooNameReg::known(name);
         return nptr && nptr->TestBit(RooNameReg::kRenamedArg) ? findByNamePtr(nptr) : nullptr;
      }
   }

   // The penalty for RooNameReg lookup seems to be outweighted by the faster search
   // when the size list is longer than ~7, but let's be a bit conservative.
   if (_useNptr && GetSize() > 9) {
      const TNamed *nptr = RooNameReg::known(name);
      return nptr ? findByNamePtr(nptr) : nullptr;
   }

   auto found = std::find_if(_list.begin(), _list.end(), [&](TObject *obj) { return !strcmp(obj->GetName(), name); });
   return found != _list.end() ? *found : nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Return pointer to object with given name in collection.
/// If no such object is found, return null pointer.

RooAbsArg *RooLinkedList::findArg(const RooAbsArg *arg) const
{
   if (_htableName) {
      auto found = _htableName->find(arg->GetName());
      if (found != _htableName->end())
         return static_cast<RooAbsArg *>(const_cast<TObject *>(found->second));
      // See if it might have been renamed
      if (!arg->namePtr()->TestBit(RooNameReg::kRenamedArg))
         return nullptr;
   }

   for (TObject *obj : _list) {
      if (static_cast<RooAbsArg *>(obj)->namePtr() == arg->namePtr())
         return static_cast<RooAbsArg *>(obj);
   }
   return nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Return position of given object in list. If object
/// is not contained in list, return -1

Int_t RooLinkedList::IndexOf(const TObject *arg) const
{
   auto found = std::find(_list.begin(), _list.end(), arg);
   return found != _list.end() ? found - _list.begin() : -1;
}

////////////////////////////////////////////////////////////////////////////////
/// Return position of given object in list. If object
/// is not contained in list, return -1

Int_t RooLinkedList::IndexOf(const char *name) const
{
   auto found = std::find_if(_list.begin(), _list.end(), [&](TObject *obj) { return !strcmp(obj->GetName(), name); });
   return found != _list.end() ? found - _list.begin() : -1;
}

////////////////////////////////////////////////////////////////////////////////
/// Print contents of list, defers to Print() function
/// of contained objects

void RooLinkedList::Print(const char *opt) const
{
   for (TObject *obj : _list) {
      std::cout << obj << " : ";
      obj->Print(opt);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Create a TIterator for this list.
/// \param forward Run in forward direction (default).
/// \return Pointer to a TIterator. The caller owns the pointer.

TIterator* RooLinkedList::MakeIterator(bool forward) const {
  auto iterImpl = std::make_unique<RooLinkedListIterImpl>(this, forward);
  return new RooLinkedListIter(std::move(iterImpl));
}

////////////////////////////////////////////////////////////////////////////////
/// Create an iterator for this list.
/// \param forward Run in forward direction (default).
/// \return RooLinkedListIter (subclass of TIterator) over this list

RooLinkedListIter RooLinkedList::iterator(bool forward) const {
  auto iterImpl = std::make_unique<RooLinkedListIterImpl>(this, forward);
  return RooLinkedListIter(std::move(iterImpl));
}

////////////////////////////////////////////////////////////////////////////////
/// Create a one-time-use forward iterator for this list.
/// \return RooFIter that only supports next()

RooFIter RooLinkedList::fwdIterator() const {
  auto iterImpl = std::make_unique<RooFIterForLinkedList>(this);
  return RooFIter(std::move(iterImpl));
}

RooLinkedListIterImpl RooLinkedList::begin() const {
  return {this, true};
}

RooLinkedListIterImpl RooLinkedList::end() const {
  return {this, -1, true};
}

RooLinkedListIterImpl RooLinkedList::rbegin() const {
  return {this, false};
}

RooLinkedListIterImpl RooLinkedList::rend() const {
  return {this, -1, false};
}

////////////////////////////////////////////////////////////////////////////////
/// Sort the list with TObject::Compare(), keeping the order of equal elements.

void RooLinkedList::Sort(bool ascend)
{
   std::stable_sort(_list.begin(), _list.end(),
                    [ascend](TObject *a, TObject *b) { return ascend ? a->Compare(b) < 0 : b->Compare(a) < 0; });
}

////////////////////////////////////////////////////////////////////////////////
/// Custom streaming handling schema evolution w.r.t past implementations

void RooLinkedList::Streamer(TBuffer &R__b)
{
  if (R__b.IsReading()) {

    Version_t v = R__b.ReadVersion();
    //R__b.ReadVersion();
    TObject::Streamer(R__b);

    Int_t size ;
    TObject* arg ;

    R__b >> size ;
    while(size--) {
      R__b >> arg ;
      Add(arg) ;
    }

    if (v > 1 && v < 4) {
       R__b >> _name;
    }

  } else {
    R__b.WriteVersion(RooLinkedList::IsA());
    TObject::Streamer(R__b);
    R__b << GetSize() ;

    for (TObject *arg : _list) {
      R__b << arg ;
    }

    R__b << _name ;
  }
}
