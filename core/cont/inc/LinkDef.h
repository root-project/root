/* @(#)root/cont:$Id$ */

/*************************************************************************
 * Copyright (C) 1995-2000, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifdef __CLING__

// In libstdc++ since GCC 12, <regex> instantiates std::vector<int> (in bits/regex.h), but does not include <vector>
// directly anymore (only bits/stl_vector.h). This makes the instantiation decl hidden and RScanner::shouldVisitDecl
// will skip it, unless explicitly including <regex>. See https://github.com/root-project/root/issues/11329 and related
// issues for all details.
#include <regex>
#include <vector>

#pragma link C++ global kIterForward;
#pragma link C++ global kIterBackward;
#pragma link C++ global gClassTable;
#pragma link C++ global gObjectTable;

#pragma link C++ typedef TAssoc;

#pragma link C++ class TArray!;
#pragma link C++ class TArrayC-!;
#pragma link C++ class TArrayD-!;
#pragma link C++ class TArrayF-!;
#pragma link C++ class TArrayI-!;
#pragma link C++ class TArrayL-!;
#pragma link C++ class TArrayL64-!;
#pragma link C++ class TArrayS-!;
#pragma link C++ class TBits+;
#pragma link C++ class TCollection-;
#pragma link C++ class TBtree-;
#pragma link C++ class TBtreeIter;
#pragma link C++ class TClassTable;
#pragma link C++ class TClonesArray-;
#pragma link C++ class THashTable;
#pragma link C++ class THashTableIter;
#pragma link C++ class TIter;
#pragma link C++ class TIterator;
#pragma link C++ class TList-;
#pragma link C++ class TListIter;
#pragma link C++ class THashList;
#pragma link C++ class TMap-;
#pragma link C++ class TMapIter;
#pragma link C++ class TPair;
#pragma link C++ class TObjArray-;
#pragma link C++ class TObjArrayIter;
#pragma link C++ class TObjectTable;
#pragma link C++ class TOrdCollection;
#pragma link C++ class TOrdCollectionIter;
#pragma link C++ class TSeqCollection;
#pragma link C++ class TSortedList;
#pragma link C++ class TExMap-;
#pragma link C++ class TExMapIter;
#pragma link C++ class TRefArray-;
#pragma link C++ class TRefArrayIter;
#pragma link C++ class TRefTable-;
#pragma link C++ class TVirtualCollectionProxy-;

#pragma link C++ class std::vector<Int_t>;
#pragma link C++ class std::vector<Int_t>::iterator;
#pragma link C++ class std::vector<Int_t>::const_iterator;
#pragma link C++ class std::vector<Int_t>::reverse_iterator;

#pragma link C++ nestedclass;
#pragma link C++ nestedtypedef;

#pragma link C++ class TBits::TReference-;
#pragma link C++ operators TBits;
#pragma link C++ operators TBits::TReference;

#endif
