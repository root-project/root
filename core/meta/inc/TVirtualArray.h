// @(#)root/io:$Id$
// Author: Philippe Canal July, 2008

/*************************************************************************
 * Copyright (C) 1995-2000, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
  *************************************************************************/

#ifndef ROOT_TVirtualArray
#define ROOT_TVirtualArray



/**
\class TVirtualArray
\ingroup io_other
Wrapper around an object and giving indirect access to its content
even if the object is not of a class in the Cint/Reflex dictionary.
*/

#include "TClass.h"
#include "TClassRef.h"
#include "TError.h"
#include <limits>

class TVirtualArray {
public:
   using ObjectPtr = TClass::ObjectPtr;

   TClassRef  fClass;
   ULong64_t  fCapacity;
   ULong64_t  fSize;
   ObjectPtr  fArray; ///< fSize elements

   TVirtualArray(TClass *cl, Long64_t size) : fClass(cl), fCapacity(size >= 0 ? static_cast<ULong64_t>(size) : 0),
                                                fSize(size >= 0 ? static_cast<ULong64_t>(size) : 0)
   {
      if (size < 0) {
         Error("TVirtualArray", "Negative array size %lld.", size);
      }
      if (!cl) {
         fArray = ObjectPtr{nullptr, nullptr};
      } else {
         fArray = cl->NewObjectArray(static_cast<Long64_t>(size));
      }
   }
   ~TVirtualArray() { if (fClass) fClass->DeleteArray( fArray ); }

   TClass *GetClass() { return fClass; }
   char *operator[](Long64_t ind) const { return GetObjectAt(ind); }
   char *GetObjectAt(Long64_t ind) const
   {
      if (ind < 0)
         return nullptr;
      return ((char*)fArray.GetPtr()) + static_cast<ULong64_t>(fClass->Size()) * static_cast<ULong64_t>(ind);
   }

   void SetSize(ULong64_t size) {
      // Set the used size of this array to 'size'.   If size is greater than the existing
      // capacity, reallocate the array BUT no data is preserved.
      if (R__unlikely(size > static_cast<ULong64_t>(std::numeric_limits<Long64_t>::max()))) {
         Error("TVirtualArray", "Array size %llu exceeds the maximum supported size %lld.",
               size, std::numeric_limits<Long64_t>::max());
         return;
      }
      fSize = size;
      if (fSize > fCapacity && fClass) {
         fClass->DeleteArray( fArray );
         fArray = fClass->NewObjectArray(static_cast<Long64_t>(fSize));
         fCapacity = fSize;
      }
   }


};

#endif // ROOT_TVirtualArray
