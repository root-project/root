/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitCore                                                       *
 *    File: $Id: RooLinkedListIter.h,v 1.11 2007/05/11 09:11:30 verkerke Exp $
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
#ifndef ROO_LINKED_LIST_ITER
#define ROO_LINKED_LIST_ITER

#include "TIterator.h"
#include "RooLinkedList.h"

#include <memory>
#include <stdexcept>
#include <cassert>

/// Interface for RooFIter-compatible iterators
class GenericRooFIter
{
  public:
  /// Return next element or nullptr if at end.
  virtual RooAbsArg * next() = 0;
  virtual ~GenericRooFIter() {}
};

////////////////////////////////////////////////////////////////////////////////////////////
/// A one-time forward iterator working on RooLinkedList or RooAbsCollection.
/// This wrapper separates the interface visible to the outside from the actual
/// implementation of the iterator.
class RooFIter final
{
  public:
  RooFIter(std::unique_ptr<GenericRooFIter> && itImpl) : fIterImpl{std::move(itImpl)} {}
  RooFIter(const RooFIter &) = delete;
  RooFIter(RooFIter &&) = default;
  RooFIter & operator=(const RooFIter &) = delete;
  RooFIter & operator=(RooFIter &&) = default;

  /// Return next element or nullptr if at end.
  RooAbsArg *next() {
    return fIterImpl->next();
  }

  private:
  std::unique_ptr<GenericRooFIter> fIterImpl;
};

////////////////////////////////////////////////////////////////////////////////////////////
/// Implementation of the GenericRooFIter interface for the RooLinkedList
class RooFIterForLinkedList final : public GenericRooFIter
{
  public:
  RooFIterForLinkedList() {}
  RooFIterForLinkedList(const RooLinkedList* list) : fList(list) {}

  /// Return next element in collection
  RooAbsArg *next() override {
    return fList && fIndex < fList->GetSize() ? (RooAbsArg *)fList->At(fIndex++) : nullptr;
  }

 private:
    const RooLinkedList *fList = nullptr; ///<! Collection iterated over
    Int_t fIndex = 0;                     ///<! Index of the next element
};




////////////////////////////////////////////////////////////////////////////////////////////
/// TIterator and GenericRooFIter front end with STL back end.
///
/// By default, this iterators counts, at which position the current element should be.
/// On request, it does an index access to the underlying collection, and returns the element.
/// This happens because the RooLinkedList, which used to be the default collection in RooFit,
/// will not invalidate iterators when inserting elements. Since the default is now an STL collection,
/// reallocations might invalidate the iterator.
///
/// With an iterator that counts, only inserting before or at the iterator position will create problems.
/// deal with reallocations while iterating. Therefore, this iterator will also check that the last element
/// it was pointing to is the current element when it is invoked again. This ensures that
/// inserting or removing before this iterator does not happen, which was possible with
/// the linked list iterators of RooFit.
/// When NDEBUG is defined, these checks will disappear.
/// \note This is a legacy iterator that only exists to not break old code. Use begin(), end() and
/// range-based for loops with RooArgList and RooArgSet.
template<class STLContainer>
class TIteratorToSTLInterface final : public TIterator , public GenericRooFIter {
public:

  TIteratorToSTLInterface(const STLContainer & container) :
    TIterator(),
    GenericRooFIter(),
    fSTLContainer(container),
    fIndex(0)
#ifdef NDEBUG
    ,fCurrentElem{nullptr}
#else
    ,fCurrentElem{fSTLContainer.empty() ? nullptr : fSTLContainer.front()}
#endif
  {

  }

  TIterator & operator=(const TIterator &) override {
    throw;
  }

  const TCollection *GetCollection() const override {
    return nullptr;
  }

  RooAbsArg * next() override {
    if (atEnd())
      return nullptr;
#ifdef NDEBUG
    return fSTLContainer[fIndex++];
#else
    return nextChecked();
#endif
  }


  TObject * Next() override {
    return static_cast<TObject*>(next());
  }

  void Reset() override {
    fIndex = 0;
#ifndef NDEBUG
    fCurrentElem = fSTLContainer.empty() ? nullptr : fSTLContainer.front();
#endif

  }

  bool operator!=(const TIterator & other) const override {
    const auto * castedOther =
        dynamic_cast<const TIteratorToSTLInterface<STLContainer>*>(&other);
    return !castedOther || &fSTLContainer != &(castedOther->fSTLContainer)
        || fIndex == castedOther->fIndex;
  }

  TObject * operator*() const override {
      if (atEnd())
        return nullptr;

    #ifndef NDEBUG
      assert(fCurrentElem == fSTLContainer[fIndex]);
    #endif

      return static_cast<TObject*>(fSTLContainer[fIndex]);
    }


private:
  bool atEnd() const {
    return fSTLContainer.empty()
        || fIndex >= fSTLContainer.size();
  }


  RooAbsArg * nextChecked() {
    RooAbsArg * ret = fSTLContainer.at(fIndex);
    if (fCurrentElem != nullptr && ret != fCurrentElem) {
      throw std::logic_error("A RooCollection should not be modified while iterating. "
          "Only inserting at end is acceptable.");
    }
    fCurrentElem = ++fIndex < fSTLContainer.size() ? fSTLContainer[fIndex] : nullptr;

    return ret;
  }


  const STLContainer & fSTLContainer; ///<!
  std::size_t fIndex; ///<!
  const RooAbsArg * fCurrentElem; ///<!
};




////////////////////////////////////////////////////////////////////////////////////////////
/// A wrapper around TIterator derivatives.
///
/// It is called RooLinkedListIter because all classes assume that the RooAbsCollections use
/// a RooLinkedList, which is not true, any more.
/// The purpose of this wrapper is to act on the outside like a RooLinkedListIter, even though
/// the underlying implementation may work an a different container, like e.g.
/// an STL container. This is needed to not break user code that is using a RooLinkedList or
/// a RooAbsCollection.
///
/// \note All code using this iterator as an iterator over a RooAbsCollection should move
/// to begin() and end() or range-based for loops. These are faster.
class RooLinkedListIter final : public TIterator {

  public:
  RooLinkedListIter(std::shared_ptr<TIterator> iterImpl) :
    fIterImpl{std::move(iterImpl)} {

  }

  RooLinkedListIter(const RooLinkedListIter &) = delete;
  RooLinkedListIter & operator=(const RooLinkedListIter &) = delete;

  // Setting the move constructor and assignment operator to = default might
  // seem to work, but it causes linker errors when using it because
  // TIterator::operator= is not implemented.
  RooLinkedListIter(RooLinkedListIter && other)
    : fIterImpl{std::move(other.fIterImpl)}
  {}
  RooLinkedListIter & operator=(RooLinkedListIter && other) {
    fIterImpl = std::move(other.fIterImpl);
    return *this;
  }

  TIterator &operator=(const TIterator & other) override {fIterImpl->operator=(other); return *this;}
  const TCollection *GetCollection() const override {return nullptr;}

  TObject * Next() override {return fIterImpl->Next();}
  void Reset() override {fIterImpl->Reset();}
  bool operator!=(const TIterator & other) const override {return fIterImpl->operator!=(other);}
  TObject * operator*() const override {return fIterImpl->operator*();}

  private:
  std::shared_ptr<TIterator> fIterImpl; ///<!
};


////////////////////////////////////////////////////////////////////////////////////////////
/// Implementation of the actual iterator on RooLinkedLists.
/// It holds an index, so elements can be appended while iterating. Next()
/// continues with the element that followed the one it returned last, also if
/// elements were removed in the meantime. In range-based for loops, removing
/// the current or an earlier element skips the next one.
class RooLinkedListIterImpl final : public TIterator {
public:

  RooLinkedListIterImpl(const RooLinkedList* list, Int_t index, bool forward) :
    _list(list), _index(index), _forward(forward) {}

  RooLinkedListIterImpl(const RooLinkedList* list, bool forward) :
    RooLinkedListIterImpl(list, forward ? 0 : list->GetSize() - 1, forward) {}

  TIterator& operator=(const TIterator& other) override {

    // Iterator assignment operator

    if (&other==this) return *this ;
    const RooLinkedListIterImpl* iter = dynamic_cast<const RooLinkedListIterImpl*>(&other) ;
    if (iter) {
      _list = iter->_list ;
      _index = iter->_index ;
      _next = iter->_next ;
      _forward = iter->_forward ;
    }
    return *this ;
  }

  const TCollection *GetCollection() const override {
    // Dummy
    return nullptr ;
  }

  TObject *Next() override {
    // Return next element in collection
    return NextNV();
  }

  TObject *NextNV() {
    // Return next element in collection
    if (_next && _list->At(_index) != _next) {
      // The list was changed, find the element again
      const Int_t index = _list->IndexOf(_next);
      if (index >= 0) _index = index;
    }
    TObject *arg = **this;
    ++*this;
    _next = **this;
    return arg;
  }

  void Reset() override {
    // Return iterator to first element in collection
    _index = _forward ? 0 : _list->GetSize() - 1;
    _next = nullptr;
  }

  bool operator!=(const TIterator &aIter) const override {
    const RooLinkedListIterImpl *iter(dynamic_cast<const RooLinkedListIterImpl*>(&aIter));
    if (iter) return *this != *iter;
    return false; // for base class we don't implement a comparison
  }

  bool operator!=(const RooLinkedListIterImpl &aIter) const {
    return atEnd() || aIter.atEnd() ? atEnd() != aIter.atEnd() : _index != aIter._index;
  }

  TObject *operator*() const override {
    // Return element iterator points to
    return _list->At(_index);
  }

  RooLinkedListIterImpl &operator++() {
     if (!atEnd()) _index += _forward ? 1 : -1;
     return *this;
  }

  RooLinkedListIterImpl operator++(int) {
     RooLinkedListIterImpl tmp(*this);
     operator++();
     return tmp;
  }

protected:
  bool atEnd() const { return _index < 0 || _index >= _list->GetSize(); }

  const RooLinkedList* _list ;     ///<! Collection iterated over
  Int_t _index ;                   ///<! Index of the current element
  TObject *_next = nullptr;        ///<! Element that NextNV() returns next
  bool _forward ;                  ///<!  Iterator direction
};




#endif
