/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitCore                                                       *
 *    File: $Id: RooLinkedList.h,v 1.15 2007/05/11 09:11:30 verkerke Exp $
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
#ifndef ROO_LINKED_LIST
#define ROO_LINKED_LIST

#include "TObject.h"
#include "TString.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class RooLinkedListIter ;
class RooLinkedListIterImpl ;
class RooFIter;
class TIterator ;
class RooAbsArg ;

class RooLinkedList : public TObject {
public:
  // Constructor
  RooLinkedList(Int_t htsize=0) : _hashThresh(htsize) {}

  // Copy constructor
  RooLinkedList(const RooLinkedList& other) ;

  TObject* Clone(const char* =nullptr) const override {
    return new RooLinkedList(*this) ;
  }

  // Assignment operator
  RooLinkedList& operator=(const RooLinkedList& other) ;

  Int_t getHashTableSize() const {
    // Return size of hash table
    return _htableName ? _htableName->size() : 0 ;
  }

  void setHashTableSize(Int_t size) ;

  // Destructor
  ~RooLinkedList() override ;

  Int_t GetSize() const { return _list.size() ; }
  std::size_t size() const { return _list.size() ; }
  bool empty() const { return _list.empty() ; }

  virtual void Add(TObject* arg) ;
  virtual bool Remove(TObject* arg) ;
  TObject* At(int index) const ;
  bool Replace(const TObject* oldArg, const TObject* newArg) ;
  TIterator* MakeIterator(bool forward = true) const ;
  RooLinkedListIter iterator(bool forward = true) const ;
  RooFIter fwdIterator() const ;
  RooLinkedListIterImpl begin() const;
  RooLinkedListIterImpl end() const;
  RooLinkedListIterImpl rbegin() const;
  RooLinkedListIterImpl rend() const;

  void Clear(Option_t *o=nullptr) override ;
  void Delete(Option_t *o=nullptr) override ;
  TObject* find(const char* name) const ;
  RooAbsArg* findArg(const RooAbsArg*) const ;
  TObject* FindObject(const char* name) const override ;
  TObject* FindObject(const TObject* obj) const override ;
  Int_t IndexOf(const char* name) const ;
  Int_t IndexOf(const TObject* arg) const ;
  TObject* First() const {
    return _list.empty() ? nullptr : _list.front() ;
  }

  // For checking if the list contains an element with a given name from Python.
  bool contains(const char* name) const { return find(name); }

  void RecursiveRemove(TObject *obj) override;

  void Print(const char* opt) const override ;
  void Sort(bool ascend=true) ;

  // const char* GetName() const { return "" ; /*_name.Data() ; */ }
  // void SetName(const char* /*name*/) { /*_name = name ; */ }
  const char* GetName() const override { return _name.Data() ;  }
  void SetName(const char* name) { _name = name ;  }

   void useNptr(bool flag) { _useNptr = flag ; }
   // needed for using it in THashList/THashTable

   ULong_t  Hash() const override { return _name.Hash(); }

protected:

  Int_t _hashThresh = 0;        ///<  Size threshold for hashing
  Int_t _size = 0;              ///<  Unused. Keeps the class checksum of the custom-streamed version 3.
  std::vector<TObject *> _list; ///<! The stored objects

  using HashTableByName = std::unordered_map<std::string,TObject const*>;
  std::unique_ptr<HashTableByName> _htableName; ///<! Hash table by name

  TString             _name ;
  bool              _useNptr = true; ///<!

  ClassDefOverride(RooLinkedList,3) // List of TObjects with optional hash table for lookup by name
};

#endif
