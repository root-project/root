// @(#)root/io:$Id$
// Author: Rene Brun 17/01/2007

/*************************************************************************
 * Copyright (C) 1995-2007, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

/**
\file TBufferFile.cxx
\class TBufferFile
\ingroup io_other

The concrete implementation of TBuffer for writing/reading to/from a ROOT file or socket.

Limits:
Byte Count positions (refered to as `cntpos` or `startpos` in the code)
   - Internally they are passed as a ULong64_t
   - In legacy user code they are held in UInt_t variables (See type used in
     TBufferFile::WriteVersion and TBufferFile::ReadVersion)
   - The positions passed by value are limited to 4GB (kOverflowPosition)
     and the positions are held in fByteCountStack but retrieved only when
     higher than 4GB (kOverflowCount).
   - Legacy user code that manages a byte count by hand, without registering
     it on fByteCountStack (via ReserveByteCount, WriteVersion(cl, kTRUE) or
     ReadVersion(&startpos, &bcnt)), is still supported (with a warning) for
     positions below 4GB.  It is recognized by a position greater than the one
     at the top of the stack; a smaller position indicates that a nested
     registered byte count was not closed and is a fatal error.
Byte Count values:
   - Internally they are passed as a ULong64_t
   - In legacy user code they are held in UInt_t variables (See type used in
     TBufferFile::WriteVersion and TBufferFile::ReadVersion)
   - The values passed by value are limited to 1GB (kMaxMapCount)
   - The values larger than kMaxMapCount are held in fByteCounts.
*/

#include <cstring>
#include <typeinfo>
#include <string>
#include <limits>
#include <cassert>
#include <atomic>

#include "TFile.h"
#include "TBufferFile.h"
#include "TExMap.h"
#include "TClass.h"
#include "TStorage.h"
#include "TError.h"
#include "TStreamer.h"
#include "TStreamerInfo.h"
#include "TStreamerElement.h"
#include "TSchemaRuleSet.h"
#include "TStreamerInfoActions.h"
#include "TInterpreter.h"
#include "TVirtualMutex.h"
#include "TStreamerInfoCollectionUtils.h"

#if (defined(__linux) || defined(__APPLE__)) && defined(__i386__) && \
     defined(__GNUC__)
#define USE_BSWAPCPY
#endif

#ifdef USE_BSWAPCPY
#include "Bswapcpy.h"
#endif

using namespace TStreamerInfoUtils;

constexpr UInt_t kOverflowPosition   = 0xFFFFFFFF;
constexpr UInt_t kOverflowCount      = 0xFFFFFFFF;
constexpr UInt_t kMaxCountPosition   = 0xFFFFFFFE;   // We reserve the highest value to mark overflow positions

constexpr UInt_t kNewClassTag        = 0xFFFFFFFF;
constexpr UInt_t kClassMask          = 0x80000000;   // OR the class index with this
constexpr UInt_t kByteCountMask      = 0x40000000;   // OR the byte count with this
constexpr UInt_t kMaxMapCount        = 0x3FFFFFFE;   // last valid fMapCount and byte count
constexpr UInt_t kMaxRecordByteCount = kMaxMapCount; // last valid byte count
constexpr Version_t kByteCountVMask  = 0x4000;       // OR the version byte count with this
constexpr Version_t kMaxVersion      = 0x3FFF;       // highest possible version number
constexpr Int_t  kMapOffset          = 2;   // first 2 map entries are taken by null obj and self obj

constexpr ULong64_t kMaxLongRange = 0x0FFFFFFFFFFFFFFE; // We reserve the 4 highest bits for flags, currently only 2 are in use.
constexpr ULong64_t kLongRangeClassMask = 0x8000000000000000; // OR the class index with this
// kLongRangeByteCountMask is currently unused as the byte count are always 32 bits long
// and thus we use kByteCountMask for them, but we keep it here for future use if we want
// to support 64 bits byte counts in the long range format
// constexpr ULong64_t kLongRangeByteCountMask = 0x4000000000000000; // OR the byte count with this
constexpr ULong64_t kLongRangeRefMask    = 0x2000000000000000; // OR the reference index with this

namespace {

// Number of bytes used in the buffer by one element of a Float16_t or
// Double32_t array, see TBufferFile::WriteFloat16 and TBufferFile::WriteDouble32.
// With a range the value is stored as an UInt_t and a Double32_t with neither
// a range nor a number of bits is stored as a Float_t.
constexpr size_t kBytesPerElementFull = sizeof(UInt_t);
static_assert(sizeof(Float_t) == kBytesPerElementFull, "Float_t and UInt_t are expected to have the same size");
// Otherwise the value is stored as an UChar_t (the exponent) followed by an
// UShort_t (the truncated mantissa).
constexpr size_t kBytesPerElementTruncated = sizeof(UChar_t) + sizeof(UShort_t);

// The functions below tell which of the two sizes is used. They do not return
// the size itself so that the callers pass a compile time constant to
// TBufferFile::ShouldNotReadCollection, which lets the compiler replace the
// division it contains by a multiplication or a shift.

bool IsTruncatedFloat16(const TStreamerElement *ele)
{
   return !(ele && ele->GetFactor() != 0);
}

bool IsTruncatedDouble32(Int_t nbits)
{
   return nbits != 0;
}

bool IsTruncatedDouble32(const TStreamerElement *ele)
{
   return ele && ele->GetFactor() == 0 && IsTruncatedDouble32((Int_t)ele->GetXmin());
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Thread-safe check on StreamerInfos of a TClass

static inline bool Class_Has_StreamerInfo(const TClass* cl)
{
   // NOTE: we do not need a R__LOCKGUARD2 since we know the
   //   mutex is available since the TClass constructor will make
   //   it
   R__LOCKGUARD(gInterpreterMutex);
   return cl->GetStreamerInfos()->GetLast()>1;
}

////////////////////////////////////////////////////////////////////////////////
/// Record, on the read side, the position of a byte count.
///
/// If the top of the stack already refers to the same position, the previous
/// entry was left over by user code that read the version (with startpos and
/// bcnt) only to 'peek' at it and then rewound the buffer (for example
/// `ReadVersion(&s, &c); SetBufferOffset(s); ReadClassBuffer(...)`).  Two live
/// entries can not legitimately share a position, as a nested object starts at
/// least after its parent's byte count and version, so we replace the stale
/// entry rather than pushing a new one.

template <typename Stack>
static void PushReadByteCount(Stack &stack, size_t locator, const TClass *cl)
{
   if (!stack.empty() && stack.back().locator == locator) {
      stack.back().cl  = cl;
      stack.back().alt = nullptr;
   } else {
      stack.push_back({locator, cl, nullptr});
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Warn (once per process and per function) that user code is managing a byte
/// count by hand without registering it (e.g. reserving the space with
/// `SetBufferOffset(Length() + sizeof(UInt_t))` or decoding the version and
/// byte count by hand).  This is supported only for buffers smaller than 4GB.

static void
WarnUnregisteredByteCount(std::atomic<bool> &warned, const char *where, ULong64_t pos, const char *classname)
{
   if (!warned.exchange(true)) {
      ::Warning(where,
                "The byte count at position %llu (class %s) was not registered via ReserveByteCount, "
                "WriteVersion(cl, kTRUE) or ReadVersion(&startpos, &bcnt). "
                "This legacy usage is not supported for buffers larger than 4GB. "
                "(This warning is only issued once)",
                pos, classname ? classname : "not specified");
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Create an I/O buffer object. Mode should be either TBuffer::kRead or
/// TBuffer::kWrite. By default the I/O buffer has a size of
/// TBuffer::kInitialSize (1024) bytes.

TBufferFile::TBufferFile(TBuffer::EMode mode)
            :TBufferIO(mode),
             fInfo(nullptr), fInfoStack()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Create an I/O buffer object. Mode should be either TBuffer::kRead or
/// TBuffer::kWrite.

TBufferFile::TBufferFile(TBuffer::EMode mode, Long64_t bufsize)
            :TBufferIO(mode,bufsize),
             fInfo(nullptr), fInfoStack()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Create an I/O buffer object.
/// Mode should be either TBuffer::kRead or
/// TBuffer::kWrite. By default the I/O buffer has a size of
/// TBuffer::kInitialSize (1024) bytes. An external buffer can be passed
/// to TBuffer via the buf argument. By default this buffer will be adopted
/// unless adopt is false.
/// If the new buffer is <b>not</b> adopted and no memory allocation routine
/// is provided, a Fatal error will be issued if the Buffer attempts to
/// expand.

TBufferFile::TBufferFile(TBuffer::EMode mode, Long64_t bufsize, void *buf, Bool_t adopt, ReAllocCharFun_t reallocfunc) :
   TBufferIO(mode,bufsize,buf,adopt,reallocfunc),
   fInfo(nullptr), fInfoStack()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Delete an I/O buffer object.

TBufferFile::~TBufferFile()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Reset buffer maps and clear byte-count tracking structures.

void TBufferFile::ResetMap()
{
   TBufferIO::ResetMap();
   fByteCountStack.clear();
   fByteCounts.clear();
}

////////////////////////////////////////////////////////////////////////////////
/// Increment level.

void TBufferFile::IncrementLevel(TVirtualStreamerInfo* info)
{
   fInfoStack.push_back(fInfo);
   fInfo = (TStreamerInfo*)info;
}

////////////////////////////////////////////////////////////////////////////////
/// Decrement level.

void TBufferFile::DecrementLevel(TVirtualStreamerInfo* /*info*/)
{
   fInfo = fInfoStack.back();
   fInfoStack.pop_back();
}

////////////////////////////////////////////////////////////////////////////////
/// Handle old file formats.
///
/// Files written with versions older than 3.00/06 had a non-portable
/// implementation of Long_t/ULong_t. These types should not have been
/// used at all. However, because some users had already written many
/// files with these types we provide this dirty patch for "backward
/// compatibility"

static void frombufOld(char *&buf, Long_t *x)
{
#ifdef R__BYTESWAP
#ifdef R__B64
   char *sw = (char *)x;
   sw[0] = buf[7];
   sw[1] = buf[6];
   sw[2] = buf[5];
   sw[3] = buf[4];
   sw[4] = buf[3];
   sw[5] = buf[2];
   sw[6] = buf[1];
   sw[7] = buf[0];
#else
   char *sw = (char *)x;
   sw[0] = buf[3];
   sw[1] = buf[2];
   sw[2] = buf[1];
   sw[3] = buf[0];
#endif
#else
   memcpy(x, buf, sizeof(Long_t));
#endif
   buf += sizeof(Long_t);
}

////////////////////////////////////////////////////////////////////////////////
/// Read Long from TBuffer.

void TBufferFile::ReadLong(Long_t &l)
{
   TFile *file = (TFile*)fParent;
   if (file && file->GetVersion() < 30006) {
      frombufOld(fBufCur, &l);
   } else {
      frombuf(fBufCur, &l);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read TString from TBuffer.

void TBufferFile::ReadTString(TString &s)
{
   Long64_t nbig;
   UChar_t  nwh;
   *this >> nwh;
   if (nwh == 0) {
      s.UnLink();
      s.Zero();
   } else {
      if (nwh == 255)
         nbig = ReadCollectionSize(*this);
      else
         nbig = nwh;

      if (nbig > TString::MaxSize()) {
         Error("ReadTString", "String of %lld characters is larger than the maximum TString size (%d)", nbig,
               TString::MaxSize());
         s.UnLink();
         s.Zero();
         // Skip the characters, if they are in the buffer, to keep reading the following data.
         if (!ShouldNotReadCollection(nbig))
            fBufCur += nbig;
         return;
      }
      // update length since Clobber clamps to MaxSize (if Fatal does not abort)
      nbig = s.Clobber(static_cast<Ssiz_t>(nbig));
      char *data = s.GetPointer();
      data[nbig] = 0;
      s.SetSize(nbig);
      ReadFastArray(data, nbig);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write TString to TBuffer.

void TBufferFile::WriteTString(const TString &s)
{
   Int_t nbig = s.Length();
   UChar_t nwh;
   if (nbig > 254) {
      nwh = 255;
      *this << nwh;
      *this << nbig;
   } else {
      nwh = UChar_t(nbig);
      *this << nwh;
   }
   const char *data = s.GetPointer();
   WriteFastArray(data, nbig);
}

////////////////////////////////////////////////////////////////////////////////
/// Read std::string from TBuffer.

void TBufferFile::ReadStdString(std::string *obj)
{
   if (obj == nullptr) {
      Error("TBufferFile::ReadStdString","The std::string address is nullptr but should not");
      return;
   }
   UChar_t nwh;
   *this >> nwh;
   if (nwh == 0)  {
       obj->clear();
   } else {
      if( obj->size() ) {
         // Insure that the underlying data storage is not shared
         (*obj)[0] = '\0';
      }
      if (nwh == 255)  {
         Long64_t nbig = ReadCollectionSize(*this);
         if (ShouldNotReadCollection(nbig)) {
            Error("ReadStdString", "String of %lld characters does not fit in the remaining buffer", nbig);
            obj->clear();
            return;
         }
         obj->resize(nbig,'\0');
         ReadFastArray((char*)obj->data(),nbig);
      }
      else  {
         obj->resize(nwh,'\0');
         ReadFastArray((char*)obj->data(),nwh);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write std::string to TBuffer.

void TBufferFile::WriteStdString(const std::string *obj)
{
   if (obj==0) {
      *this << (UChar_t)0;
      WriteFastArray("",0);
      return;
   }

   const Long64_t nbig = obj->length();
   if (nbig > 254) {
      *this << (UChar_t)255;
      // Write the size as a 32-bit integer or a 63-bit integer depending
      // on the actual size.
      WriteCollectionSize(*this, nbig);
   } else {
      *this << (UChar_t)nbig;
   }
   WriteFastArray(obj->data(),nbig);
}

////////////////////////////////////////////////////////////////////////////////
/// Read char* from TBuffer.

void TBufferFile::ReadCharStar(char* &s)
{
   delete [] s;
   s = nullptr;

   const Long64_t nch = ReadCollectionSize(*this);
   if (nch > 0) {
      if (ShouldNotReadCollection(nch)) {
         Error("ReadCharStar", "String of %lld characters does not fit in the remaining buffer", nch);
         return;
      }
      s = new char[nch+1];
      ReadFastArray(s, nch);
      s[nch] = 0;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write char* into TBuffer.

void TBufferFile::WriteCharStar(char *s)
{
   if (s) {
      const Long64_t nch = strlen(s);
      // Write the size as a 32-bit integer or a 63-bit integer depending
      // on the actual size.
      WriteCollectionSize(*this, nch);
      WriteFastArray(s,nch);
   } else {
      WriteCollectionSize(*this, 0);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Set byte count at position cntpos in the buffer.
/// The count is excluding its own size.
/// \note If underflow or overflow, an Error ir raised (stricter checks in Debug mode)

void TBufferFile::SetByteCount(ULong64_t cntpos, Bool_t packInVersion)
{
   assert( (cntpos == kOverflowPosition ||
            (cntpos < kOverflowPosition && (sizeof(UInt_t) + cntpos) <  static_cast<ULong64_t>(fBufCur - fBuffer)))
        && (fBufCur >= fBuffer)
        && static_cast<ULong64_t>(fBufCur - fBuffer) <= std::numeric_limits<Long64_t>::max()
        && "Byte count position is after the end of the buffer");

   // We can either make this unconditional or we could split the routine
   // in two, one with a new signature and guarantee to get the 64bit position
   // (which may be chunk number + local offset) and one with the old signature
   // which uses the stack to get the position and call the new one.
   // This (of course) also requires that we do the 'same' to the WriteVersion
   // routines.
   bool registered = true;
   if (cntpos == kOverflowPosition) {
      // The position is above 4GB but was cached using a 32 bit variable.
      R__ASSERT(!fByteCountStack.empty() && "Byte count position above 4GB was not registered via ReserveByteCount");
      cntpos = fByteCountStack.back().locator;
   } else if (fByteCountStack.empty() || cntpos > fByteCountStack.back().locator) {
      // The position was never pushed on the stack: this is legacy user code
      // that reserved the space by hand (SetBufferOffset(Length() + sizeof(UInt_t))).
      // Any (properly nested) registered byte count is necessarily before it.
      static std::atomic<bool> warned{false};
      WarnUnregisteredByteCount(warned, "TBufferFile::SetByteCount", cntpos, nullptr);
      registered = false;
   } else if (cntpos != fByteCountStack.back().locator) {
      // cntpos is before the top of the stack: a byte count reserved after it
      // (i.e. nested inside it) was never set.
      const auto stackClass = fByteCountStack.back().cl;
      Fatal("SetByteCount",
            "Incorrect Streamer Function.\n\tByte count position stack mismatch: expected %zu but got %llu.\n"
            "\tThe byte count at position %zu (class %s) was reserved but never set.",
            fByteCountStack.back().locator, cntpos, fByteCountStack.back().locator,
            stackClass ? stackClass->GetName() : "not specified");
   }
   if (registered)
      fByteCountStack.pop_back();
   // if we are not in the same TKey chunk or if the cntpos is too large to fit in UInt_t
   // let's postpone the writing of the byte count
   const ULong64_t full_cnt = ULong64_t(fBufCur - fBuffer) - cntpos - sizeof(UInt_t);
   if (!registered && full_cnt >= kMaxRecordByteCount) {
      // The reader of an unregistered byte count can not look it up in fByteCounts.
      Error("SetByteCount",
            "Byte count at position %llu is too large (%llu bytes, maximum is %u) for a byte count that "
            "was not registered via ReserveByteCount or WriteVersion(cl, kTRUE). The data will be unreadable.",
            cntpos, full_cnt, kMaxRecordByteCount);
      return;
   } else if (full_cnt >= kMaxRecordByteCount) {
      fByteCounts[cntpos] = full_cnt;
      return;
   }
   UInt_t cnt = static_cast<UInt_t>(full_cnt);
   char  *buf = (char *)(fBuffer + cntpos);

   // if true, pack byte count in two consecutive shorts, so it can
   // be read by ReadVersion()
   if (packInVersion) {
      union {
         UInt_t    cnt;
         Version_t vers[2];
      } v;
      v.cnt = cnt;
#ifdef R__BYTESWAP
      tobuf(buf, Version_t(v.vers[1] | kByteCountVMask));
      tobuf(buf, v.vers[0]);
#else
      tobuf(buf, Version_t(v.vers[0] | kByteCountVMask));
      tobuf(buf, v.vers[1]);
#endif
   } else
      tobuf(buf, cnt | kByteCountMask);

   if (cnt >= kMaxRecordByteCount) {
      // NOTE: This should now be unreachable.
      Fatal("WriteByteCount",
            "Control flow error, code should be unreachable and wrote a bytecount that is too large (more than %d)",
            kMaxRecordByteCount);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Check byte count with current buffer position. They should
/// match. If not print warning and position buffer in correct
/// place determined by the byte count. Startpos is position of
/// first byte where the byte count is written in buffer.
/// Returns 0 if everything is ok, otherwise the bytecount offset
/// (< 0 when read too little, >0 when read too much).

Long64_t TBufferFile::CheckByteCount(ULong64_t startpos, ULong64_t bcnt, const TClass *clss, const char *classname)
{
   R__ASSERT(startpos <= kOverflowPosition && bcnt <= kOverflowCount && "Invalid startpos/bcnt");
   auto classMatcher = [](const TClass *stackClass, const TClass *passedClass, const char *passedClassName) {
      return !stackClass
          || (!passedClass && !passedClassName)
          || (passedClass && passedClass == stackClass)
          || (passedClassName && stackClass->GetName() && strcmp(passedClassName, stackClass->GetName()) == 0);
   };
   bool registered = true;
   if (startpos == kOverflowPosition) {
      // The position is above 4GB but was cached using a 32 bit variable.
      R__ASSERT(!fByteCountStack.empty() && "Byte count position above 4GB was not registered via ReadVersion");
      startpos = fByteCountStack.back().locator;
      // See below
      R__ASSERT((fByteCountStack.back().cl == nullptr ||
                (clss == nullptr && (classname == nullptr || classname[0] == '\0')) ||
                (clss && clss == fByteCountStack.back().cl) ||
                (classname && strcmp(classname, fByteCountStack.back().cl->GetName()) == 0))
                && "Class on the byte count position stack does not match the passed class");
   } else if (fByteCountStack.empty() || startpos > fByteCountStack.back().locator) {
      // The position was never pushed on the stack: this is legacy user code
      // that decoded the version and byte count by hand.  Any (properly
      // nested) registered byte count is necessarily before it.
      static std::atomic<bool> warned{false};
      WarnUnregisteredByteCount(warned, "TBufferFile::CheckByteCount", startpos, clss ? clss->GetName() : classname);
      registered = false;
   } else {
      // startpos before the top of the stack means that a byte count
      // registered after it (i.e. nested inside it) was never checked.
      const auto stackClass    = fByteCountStack.back().cl;
      const auto altStackClass = fByteCountStack.back().alt;
      const bool classMatches =
         classMatcher(stackClass, clss, classname) || classMatcher(altStackClass, clss, classname);
      if (startpos != fByteCountStack.back().locator) {
         const char *stackClassName = stackClass ? stackClass->GetName() : "not specified";
         const char *passedClassName = clss ? clss->GetName() : classname ? classname : "not specified";
         Fatal("CheckByteCount",
               "Incorrect Streamer Function.\n\tByte count position stack mismatch: expected %zu but got %llu.\n\tClass on stack is %s, passed class is %s",
               fByteCountStack.back().locator, startpos,
               stackClassName ? stackClassName : "nullptr", passedClassName ? passedClassName : "nullptr");
      } else if (!classMatches) {
         const char *stackClassName = stackClass ? stackClass->GetName() : nullptr;
         const char *passedClassName = clss ? clss->GetName() : classname;
         if (classMatcher(stackClass, clss, classname)) {
            // In case the mismatch comes from the alt class.
            stackClassName = altStackClass ? altStackClass->GetName() : nullptr;
         }
         Fatal("CheckByteCount",
               "Incorrect Streamer Function.\n\tClass mismatch for byte count position %llu: expected %s but got %s",
               startpos, stackClassName ? stackClassName : "nullptr", passedClassName ? passedClassName : "nullptr");
      }
   }
   if (bcnt == kOverflowCount) {
      // in case we are checking a byte count for which we postponed
      // the writing because it was too large, we retrieve it now
      auto it = fByteCounts.find(startpos);
      if (it != fByteCounts.end()) {
         bcnt = it->second;
      } else {
         bcnt = 0;
         Error("CheckByteCount",
               "Could not find byte count for position %llu in the byte count map (size=%zu)",
               startpos, fByteCounts.size());
      }
   }
   if (registered)
      fByteCountStack.pop_back();

   if (!bcnt)
      return 0;

   Long64_t offset = 0;
   // End position is buffer location + start position + byte count + size of byte count field
   Longptr_t endpos = Longptr_t(fBuffer) + startpos + bcnt + sizeof(UInt_t);

   if (Longptr_t(fBufCur) != endpos) {
      offset = Int_t(Longptr_t(fBufCur) - endpos);

      const char *name = clss ? clss->GetName() : classname ? classname : 0;

      if (name) {
         if (offset < 0) {
            Error("CheckByteCount", "object of class %s read too few bytes: %lld instead of %llu",
                  name,bcnt+offset,bcnt);
         }
         if (offset > 0) {
            Error("CheckByteCount", "object of class %s read too many bytes: %lld instead of %llu",
                  name,bcnt+offset,bcnt);
            if (fParent)
               Warning("CheckByteCount","%s::Streamer() not in sync with data on file %s, fix Streamer()",
                       name, fParent->GetName());
            else
               Warning("CheckByteCount","%s::Streamer() not in sync with data, fix Streamer()",
                       name);
         }
      }
      if ( ((char *)endpos) > fBufMax ) {
         offset = fBufMax-fBufCur;
         Error("CheckByteCount",
               "Byte count probably corrupted around buffer position %llu:\n\tByte count is %llu while the buffer size "
               "is %lld",
               startpos, bcnt, offset);
         fBufCur = fBufMax;

      } else {

         fBufCur = (char *) endpos;

      }
   }
   return offset;
}

////////////////////////////////////////////////////////////////////////////////
/// Check byte count with current buffer position. They should
/// match. If not print warning and position buffer in correct
/// place determined by the byte count. Startpos is position of
/// first byte where the byte count is written in buffer.
/// Returns 0 if everything is ok, otherwise the bytecount offset
/// (< 0 when read too little, >0 when read too much).

Long64_t TBufferFile::CheckByteCount(ULong64_t startpos, ULong64_t bcnt, const TClass *clss)
{
   if (!bcnt) return 0;
   return CheckByteCount( startpos, bcnt, clss, nullptr);
}

////////////////////////////////////////////////////////////////////////////////
/// Check byte count with current buffer position. They should
/// match. If not print warning and position buffer in correct
/// place determined by the byte count. Startpos is position of
/// first byte where the byte count is written in buffer.
/// Returns 0 if everything is ok, otherwise the bytecount offset
/// (< 0 when read too little, >0 when read too much).

Long64_t TBufferFile::CheckByteCount(ULong64_t startpos, ULong64_t bcnt, const char *classname)
{
   if (!bcnt) return 0;
   return CheckByteCount( startpos, bcnt, nullptr, classname);
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Float16_t from the buffer,
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16().

void TBufferFile::ReadFloat16(Float_t *f, TStreamerElement *elem)
{
   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   if (ele && ele->GetFactor() != 0) {
      ReadWithFactor(f, ele->GetFactor(), ele->GetXmin());
   } else {
      Int_t nbits = 0;
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) nbits = 12;
      ReadWithNbits(f, nbits);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Double32_t from the buffer,
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32().

void TBufferFile::ReadDouble32(Double_t *d, TStreamerElement *elem)
{
   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   if (ele && ele->GetFactor() != 0) {
      ReadWithFactor(d, ele->GetFactor(), ele->GetXmin());
   } else {
      Int_t nbits = 0;
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) {
         //we read a float and convert it to double
         Float_t afloat;
         *this >> afloat;
         d[0] = (Double_t)afloat;
      } else {
         ReadWithNbits(d, nbits);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Float16_t from the buffer when the factor and minimum value have been specified
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32().

void TBufferFile::ReadWithFactor(Float_t *ptr, Double_t factor, Double_t minvalue)
{
   //a range was specified. We read an integer and convert it back to a double.
   UInt_t aint;
   frombuf(this->fBufCur,&aint);
   ptr[0] = (Float_t)(aint/factor + minvalue);
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Float16_t from the buffer when the number of bits is specified (explicitly or not)
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16().

void TBufferFile::ReadWithNbits(Float_t *ptr, Int_t nbits)
{
   //we read the exponent and the truncated mantissa of the float
   //and rebuild the float.
   union {
      Float_t fFloatValue;
      Int_t   fIntValue;
   } temp;
   UChar_t  theExp;
   UShort_t theMan;
   frombuf(this->fBufCur,&theExp);
   frombuf(this->fBufCur,&theMan);
   temp.fIntValue = theExp;
   temp.fIntValue <<= 23;
   temp.fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
   if(1<<(nbits+1) & theMan) temp.fFloatValue = -temp.fFloatValue;
   ptr[0] = temp.fFloatValue;
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Double32_t from the buffer when the factor and minimum value have been specified
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32().

void TBufferFile::ReadWithFactor(Double_t *ptr, Double_t factor, Double_t minvalue)
{
   //a range was specified. We read an integer and convert it back to a double.
   UInt_t aint;
   frombuf(this->fBufCur,&aint);
   ptr[0] = (Double_t)(aint/factor + minvalue);
}

////////////////////////////////////////////////////////////////////////////////
/// Read a Double32_t from the buffer when the number of bits is specified (explicitly or not)
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32().

void TBufferFile::ReadWithNbits(Double_t *ptr, Int_t nbits)
{
   //we read the exponent and the truncated mantissa of the float
   //and rebuild the float.
   union {
      Float_t fFloatValue;
      Int_t   fIntValue;
   } temp;
   UChar_t  theExp;
   UShort_t theMan;
   frombuf(this->fBufCur,&theExp);
   frombuf(this->fBufCur,&theMan);
   temp.fIntValue = theExp;
   temp.fIntValue <<= 23;
   temp.fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
   if(1<<(nbits+1) & theMan) temp.fFloatValue = -temp.fFloatValue;
   ptr[0] = (Double_t)temp.fFloatValue;
}

////////////////////////////////////////////////////////////////////////////////
/// Write a Float16_t to the buffer.
///
/// The following cases are supported for streaming a Float16_t type
/// depending on the range declaration in the comment field of the data member:
/// Case | Example |
/// -----|---------|
///  A   | Float16_t     fNormal; |
///  B   | Float16_t     fTemperature; //[0,100]|
///  C   | Float16_t     fCharge;      //[-1,1,2]|
///  D   | Float16_t     fVertex[3];   //[-30,30,10]|
///  E   | Float16_t     fChi2;        //[0,0,6]|
///  F   | Int_t         fNsp;<br>Float16_t*    fPointValue;   //[fNsp][0,3]|
///
///   - In case A fNormal is converted from a Float_t to a Float_t with mantissa truncated to 12 bits
///   - In case B fTemperature is converted to a 32 bit unsigned integer
///   - In case C fCharge is converted to a 2 bits unsigned integer
///   - In case D the array elements of fVertex are converted to an unsigned 10 bits integer
///   - In case E fChi2 is converted to a Float_t with truncated precision at 6 bits
///   - In case F the fNsp elements of array fPointvalue are converted to an unsigned 32 bit integer
/// Note that the range specifier must follow the dimension specifier.
/// Case B has more precision (9 to 10 significative digits than case A (6 to 7 digits).
/// In Case A and E, the exponent is stored as is (8 bits), for a total of 21 bits (including 1 bit for sign)
///
/// The range specifier has the general format: [xmin,xmax] or [xmin,xmax,nbits]
///   - [0,1];
///   - [-10,100];
///   - [-pi,pi], [-pi/2,pi/4],[-2pi,2*pi]
///   - [-10,100,16]
///   - [0,0,8]
/// if nbits is not specified, or nbits <2 or nbits>16 it is set to 16. If
/// (xmin==0 and xmax==0 and nbits <=14) the float word will have
/// its mantissa truncated to nbits significative bits.
///
/// ## IMPORTANT NOTE
/// ### NOTE 1
/// Lets assume an original variable float x:
/// When using the format [0,0,8] (ie range not specified) you get the best
/// relative precision when storing and reading back the truncated x, say xt.
/// The variance of (x-xt)/x will be better than when specifying a range
/// for the same number of bits. However the precision relative to the
/// range (x-xt)/(xmax-xmin) will be worst, and vice-versa.
/// The format [0,0,8] is also interesting when the range of x is infinite
/// or unknown.
///
/// ### NOTE 2
/// It is important to understand the difference with the meaning of nbits
///   - in case of [-1,1,nbits], nbits is the total number of bits used to make
/// the conversion from a float to an integer
///   - in case of [0,0,nbits], nbits is the number of bits used for the mantissa, to which is added 8 bits for the exponent.
///
///  See example of use of the Float16_t data type in tutorial float16.C
///  \image html tbufferfile_double32.gif

void TBufferFile::WriteFloat16(Float_t *f, TStreamerElement *elem)
{
   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   if (ele && ele->GetFactor() != 0) {
      //A range is specified. We normalize the double to the range and
      //convert it to an integer using a scaling factor that is a function of nbits.
      //see TStreamerElement::GetRange.
      Double_t x = f[0];
      Double_t xmin = ele->GetXmin();
      Double_t xmax = ele->GetXmax();
      if (x < xmin) x = xmin;
      if (x > xmax) x = xmax;
      UInt_t aint = UInt_t(0.5+ele->GetFactor()*(x-xmin)); *this << aint;
   } else {
      Int_t nbits = 0;
      //number of bits stored in fXmin (see TStreamerElement::GetRange)
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) nbits = 12;
      //a range is not specified, but nbits is.
      //In this case we truncate the mantissa to nbits and we stream
      //the exponent as a UChar_t and the mantissa as a UShort_t.
      union {
         Float_t fFloatValue;
         Int_t   fIntValue;
      };
      fFloatValue = f[0];
      UChar_t  theExp = (UChar_t)(0x000000ff & ((fIntValue<<1)>>24));
      UShort_t theMan = ((1<<(nbits+1))-1) & (fIntValue>>(23-nbits-1));
      theMan++;
      theMan = theMan>>1;
      if (theMan&1<<nbits) theMan = (1<<nbits) - 1;
      if (fFloatValue < 0) theMan |= 1<<(nbits+1);
      *this << theExp;
      *this << theMan;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write a Double32_t to the buffer.
///
/// The following cases are supported for streaming a Double32_t type
/// depending on the range declaration in the comment field of the data member:
/// Case | Example |
/// -----|---------|
///  A   | Double32_t     fNormal; |
///  B   | Double32_t     fTemperature; //[0,100]|
///  C   | Double32_t     fCharge;      //[-1,1,2]|
///  D   | Double32_t     fVertex[3];   //[-30,30,10]|
///  E   | Double32_t     fChi2;        //[0,0,6]|
///  F   | Int_t         fNsp;<br>Double32_t*    fPointValue;   //[fNsp][0,3]|
///
/// In case A fNormal is converted from a Double_t to a Float_t
/// In case B fTemperature is converted to a 32 bit unsigned integer
/// In case C fCharge is converted to a 2 bits unsigned integer
/// In case D the array elements of fVertex are converted to an unsigned 10 bits integer
/// In case E fChi2 is converted to a Float_t with mantissa truncated precision at 6 bits
/// In case F the fNsp elements of array fPointvalue are converted to an unsigned 32 bit integer
///           Note that the range specifier must follow the dimension specifier.
/// Case B has more precision (9 to 10 significative digits than case A (6 to 7 digits).
/// See TBufferFile::WriteFloat16 for more information.
///
///  see example of use of the Double32_t data type in tutorial double32.C
///  \image html tbufferfile_double32.gif

void TBufferFile::WriteDouble32(Double_t *d, TStreamerElement *elem)
{
   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   if (ele && ele->GetFactor() != 0) {
      //A range is specified. We normalize the double to the range and
      //convert it to an integer using a scaling factor that is a function of nbits.
      //see TStreamerElement::GetRange.
      Double_t x = d[0];
      Double_t xmin = ele->GetXmin();
      Double_t xmax = ele->GetXmax();
      if (x < xmin) x = xmin;
      if (x > xmax) x = xmax;
      UInt_t aint = UInt_t(0.5+ele->GetFactor()*(x-xmin)); *this << aint;
   } else {
      Int_t nbits = 0;
      //number of bits stored in fXmin (see TStreamerElement::GetRange)
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) {
         //if no range and no bits specified, we convert from double to float
         Float_t afloat = (Float_t)d[0];
         *this << afloat;
      } else {
         //a range is not specified, but nbits is.
         //In this case we truncate the mantissa to nbits and we stream
         //the exponent as a UChar_t and the mantissa as a UShort_t.
         union {
            Float_t fFloatValue;
            Int_t   fIntValue;
         };
         fFloatValue = (Float_t)d[0];
         UChar_t  theExp = (UChar_t)(0x000000ff & ((fIntValue<<1)>>24));
         UShort_t theMan = ((1<<(nbits+1))-1) & (fIntValue>>(23-nbits-1)) ;
         theMan++;
         theMan = theMan>>1;
         if (theMan&1<<nbits) theMan = (1<<nbits)-1 ;
         if (fFloatValue < 0) theMan |= 1<<(nbits+1);
         *this << theExp;
         *this << theMan;
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read the number of elements of an array written by WriteArray.
///
/// Counts up to 2^31-1 are stored as a single Int_t. Larger counts are stored
/// as an Int_t with the high bit set (carrying bits 32-62 of the count)
/// followed by a UInt_t carrying the low 32 bits.

Long64_t TBufferFile::ReadArrayLength()
{
   return TStreamerInfoUtils::ReadCollectionSize(*this);
}

////////////////////////////////////////////////////////////////////////////////
/// Write the number of elements of an array, see ReadArrayLength for the
/// encoding. Negative counts are written as 0.

void TBufferFile::WriteArrayLength(Long64_t n)
{
   TStreamerInfoUtils::WriteCollectionSize(*this, n < 0 ? 0 : n);
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of bools from the I/O buffer. Returns the number of
/// bools read. If argument is a 0 pointer then space will be
/// allocated for the array.

Long64_t TBufferFile::ReadArray(Bool_t *&b)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n)) return 0;

   if (!b) b = new Bool_t[n];

   if (sizeof(Bool_t) > 1) {
      for (Long64_t i = 0; i < n; i++)
         frombuf(fBufCur, &b[i]);
   } else {
      Long64_t l = sizeof(Bool_t)*n;
      memcpy(b, fBufCur, l);
      fBufCur += l;
   }

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of characters from the I/O buffer. Returns the number of
/// characters read. If argument is a 0 pointer then space will be
/// allocated for the array.

Long64_t TBufferFile::ReadArray(Char_t *&c)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Char_t)))
      return 0;

   if (!c) c = new Char_t[n];

   Long64_t l = sizeof(Char_t) * n;
   memcpy(c, fBufCur, l);
   fBufCur += l;

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of shorts from the I/O buffer. Returns the number of shorts
/// read. If argument is a 0 pointer then space will be allocated for the
/// array.

Long64_t TBufferFile::ReadArray(Short_t *&h)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Short_t)))
      return 0;

   if (!h) h = new Short_t[n];

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy16(h, fBufCur, n);
   fBufCur += sizeof(Short_t) * n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &h[i]);
# endif
#else
   Long64_t l = sizeof(Short_t) * n;
   memcpy(h, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of ints from the I/O buffer. Returns the number of ints
/// read. If argument is a 0 pointer then space will be allocated for the
/// array.

Long64_t TBufferFile::ReadArray(Int_t *&ii)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Int_t)))
      return 0;

   if (!ii) ii = new Int_t[n];

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(ii, fBufCur, n);
   fBufCur += sizeof(Int_t) * n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ii[i]);
# endif
#else
   Long64_t l = sizeof(Int_t) * n;
   memcpy(ii, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of longs from the I/O buffer. Returns the number of longs
/// read. If argument is a 0 pointer then space will be allocated for the
/// array.

Long64_t TBufferFile::ReadArray(Long_t *&ll)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Long_t)))
      return 0;

   if (!ll) ll = new Long_t[n];

   TFile *file = (TFile*)fParent;
   if (file && file->GetVersion() < 30006) {
      for (Long64_t i = 0; i < n; i++) frombufOld(fBufCur, &ll[i]);
   } else {
      for (Long64_t i = 0; i < n; i++) frombuf(fBufCur, &ll[i]);
   }
   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of long longs from the I/O buffer. Returns the number of
/// long longs read. If argument is a 0 pointer then space will be
/// allocated for the array.

Long64_t TBufferFile::ReadArray(Long64_t *&ll)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Long64_t)))
      return 0;

   if (!ll) ll = new Long64_t[n];

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ll[i]);
#else
   Long64_t l = sizeof(Long64_t) * n;
   memcpy(ll, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of floats from the I/O buffer. Returns the number of floats
/// read. If argument is a 0 pointer then space will be allocated for the
/// array.

Long64_t TBufferFile::ReadArray(Float_t *&f)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Float_t)))
      return 0;

   if (!f) f = new Float_t[n];

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(f, fBufCur, n);
   fBufCur += sizeof(Float_t) * n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &f[i]);
# endif
#else
   Long64_t l = sizeof(Float_t) * n;
   memcpy(f, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of doubles from the I/O buffer. Returns the number of doubles
/// read. If argument is a 0 pointer then space will be allocated for the
/// array.

Long64_t TBufferFile::ReadArray(Double_t *&d)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Double_t)))
      return 0;

   if (!d) d = new Double_t[n];

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &d[i]);
#else
   Long64_t l = sizeof(Double_t) * n;
   memcpy(d, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of floats (written as truncated float) from the I/O buffer.
/// Returns the number of floats read.
/// If argument is a 0 pointer then space will be allocated for the array.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

Long64_t TBufferFile::ReadArrayFloat16(Float_t *&f, TStreamerElement *ele)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (IsTruncatedFloat16(ele) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                               : ShouldNotReadCollection(n, kBytesPerElementFull))
      return 0;

   if (!f) f = new Float_t[n];

   ReadFastArrayFloat16(f,n,ele);

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of doubles (written as float) from the I/O buffer.
/// Returns the number of doubles read.
/// If argument is a 0 pointer then space will be allocated for the array.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

Long64_t TBufferFile::ReadArrayDouble32(Double_t *&d, TStreamerElement *ele)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (IsTruncatedDouble32(ele) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                                : ShouldNotReadCollection(n, kBytesPerElementFull))
      return 0;

   if (!d) d = new Double_t[n];

   ReadFastArrayDouble32(d,n,ele);

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of bools from the I/O buffer. Returns the number of bools
/// read.

Long64_t TBufferFile::ReadStaticArray(Bool_t *b)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n)) return 0;

   if (!b) return 0;

   if (sizeof(Bool_t) > 1) {
      for (Long64_t i = 0; i < n; i++)
         frombuf(fBufCur, &b[i]);
   } else {
      Long64_t l = sizeof(Bool_t)*n;
      memcpy(b, fBufCur, l);
      fBufCur += l;
   }

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of characters from the I/O buffer. Returns the number of
/// characters read.

Long64_t TBufferFile::ReadStaticArray(Char_t *c)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Char_t)))
      return 0;

   if (!c) return 0;

   Long64_t l = sizeof(Char_t) * n;
   memcpy(c, fBufCur, l);
   fBufCur += l;

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of shorts from the I/O buffer. Returns the number of shorts
/// read.

Long64_t TBufferFile::ReadStaticArray(Short_t *h)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Short_t)))
      return 0;

   if (!h) return 0;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy16(h, fBufCur, n);
   fBufCur += sizeof(Short_t) * n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &h[i]);
# endif
#else
   Long64_t l = sizeof(Short_t) * n;
   memcpy(h, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of ints from the I/O buffer. Returns the number of ints
/// read.

Long64_t TBufferFile::ReadStaticArray(Int_t *ii)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Int_t)))
      return 0;

   if (!ii) return 0;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(ii, fBufCur, n);
   fBufCur += sizeof(Int_t)*n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ii[i]);
# endif
#else
   Long64_t l = sizeof(Int_t) * n;
   memcpy(ii, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of longs from the I/O buffer. Returns the number of longs
/// read.

Long64_t TBufferFile::ReadStaticArray(Long_t *ll)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Long_t)))
      return 0;

   if (!ll) return 0;

   TFile *file = (TFile*)fParent;
   if (file && file->GetVersion() < 30006) {
      for (Long64_t i = 0; i < n; i++) frombufOld(fBufCur, &ll[i]);
   } else {
      for (Long64_t i = 0; i < n; i++) frombuf(fBufCur, &ll[i]);
   }
   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of long longs from the I/O buffer. Returns the number of
/// long longs read.

Long64_t TBufferFile::ReadStaticArray(Long64_t *ll)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Long64_t)))
      return 0;

   if (!ll) return 0;

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ll[i]);
#else
   Long64_t l = sizeof(Long64_t) * n;
   memcpy(ll, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of floats from the I/O buffer. Returns the number of floats
/// read.

Long64_t TBufferFile::ReadStaticArray(Float_t *f)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Float_t)))
      return 0;

   if (!f) return 0;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(f, fBufCur, n);
   fBufCur += sizeof(Float_t)*n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &f[i]);
# endif
#else
   Long64_t l = sizeof(Float_t) * n;
   memcpy(f, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of doubles from the I/O buffer. Returns the number of doubles
/// read.

Long64_t TBufferFile::ReadStaticArray(Double_t *d)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (ShouldNotReadCollection(n, sizeof(Double_t)))
      return 0;

   if (!d) return 0;

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &d[i]);
#else
   Long64_t l = sizeof(Double_t) * n;
   memcpy(d, fBufCur, l);
   fBufCur += l;
#endif

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of floats (written as truncated float) from the I/O buffer.
/// Returns the number of floats read.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

Long64_t TBufferFile::ReadStaticArrayFloat16(Float_t *f, TStreamerElement *ele)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (IsTruncatedFloat16(ele) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                               : ShouldNotReadCollection(n, kBytesPerElementFull))
      return 0;

   if (!f) return 0;

   ReadFastArrayFloat16(f,n,ele);

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of doubles (written as float) from the I/O buffer.
/// Returns the number of doubles read.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

Long64_t TBufferFile::ReadStaticArrayDouble32(Double_t *d, TStreamerElement *ele)
{
   R__ASSERT(IsReading());

   Long64_t n = ReadArrayLength();

   if (IsTruncatedDouble32(ele) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                                : ShouldNotReadCollection(n, kBytesPerElementFull))
      return 0;

   if (!d) return 0;

   ReadFastArrayDouble32(d,n,ele);

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n bools from the I/O buffer.

void TBufferFile::ReadFastArray(Bool_t *b, Long64_t n)
{
   if (ShouldNotReadCollection(n)) return;

   if (sizeof(Bool_t) > 1) {
      for (Long64_t i = 0; i < n; i++)
         frombuf(fBufCur, &b[i]);
   } else {
      auto l = sizeof(Bool_t)*n;
      memcpy(b, fBufCur, l);
      fBufCur += l;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n characters from the I/O buffer.

void TBufferFile::ReadFastArray(Char_t *c, Long64_t n)
{
   if (ShouldNotReadCollection(n)) return;

   auto l = sizeof(Char_t)*n;
   memcpy(c, fBufCur, l);
   fBufCur += l;
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n characters from the I/O buffer.

void TBufferFile::ReadFastArrayString(Char_t *c, Long64_t n)
{
   Long64_t len;
   UChar_t lenchar;
   *this >> lenchar;
   if (lenchar < 255) {
      len = lenchar;
   } else {
      len = ReadCollectionSize(*this, 12);
   }
   if (len) {
      if (ShouldNotReadCollection(len)) return;
      Long64_t blen = len;
      if (len >= n) len = n-1;

      Long64_t l = sizeof(Char_t)*len;
      memcpy(c, fBufCur, l);
      fBufCur += blen;

      c[len] = 0;
   } else {
      c[0] = 0;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n shorts from the I/O buffer.

void TBufferFile::ReadFastArray(Short_t *h, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Short_t)))
      return;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy16(h, fBufCur, n);
   fBufCur += sizeof(Short_t)*n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &h[i]);
# endif
#else
   auto l = sizeof(Short_t) * n;
   memcpy(h, fBufCur, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n ints from the I/O buffer.

void TBufferFile::ReadFastArray(Int_t *ii, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Int_t)))
      return;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(ii, fBufCur, n);
   fBufCur += sizeof(Int_t)*n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ii[i]);
# endif
#else
   auto l = sizeof(Int_t) * n;
   memcpy(ii, fBufCur, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n longs from the I/O buffer.

void TBufferFile::ReadFastArray(Long_t *ll, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Long_t)))
      return;

   TFile *file = (TFile*)fParent;
   if (file && file->GetVersion() < 30006) {
      for (Long64_t i = 0; i < n; i++) frombufOld(fBufCur, &ll[i]);
   } else {
      for (Long64_t i = 0; i < n; i++) frombuf(fBufCur, &ll[i]);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n long longs from the I/O buffer.

void TBufferFile::ReadFastArray(Long64_t *ll, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Long64_t)))
      return;

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &ll[i]);
#else
   auto l = sizeof(Long64_t) * n;
   memcpy(ll, fBufCur, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n floats from the I/O buffer.

void TBufferFile::ReadFastArray(Float_t *f, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Float_t)))
      return;

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(f, fBufCur, n);
   fBufCur += sizeof(Float_t)*n;
# else
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &f[i]);
# endif
#else
   auto l = sizeof(Float_t) * n;
   memcpy(f, fBufCur, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n doubles from the I/O buffer.

void TBufferFile::ReadFastArray(Double_t *d, Long64_t n)
{
   if (ShouldNotReadCollection(n, sizeof(Double_t)))
      return;

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      frombuf(fBufCur, &d[i]);
#else
   auto l = sizeof(Double_t) * n;
   memcpy(d, fBufCur, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n floats (written as truncated float) from the I/O buffer.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

void TBufferFile::ReadFastArrayFloat16(Float_t *f, Long64_t n, TStreamerElement *elem)
{
   if (IsTruncatedFloat16(elem) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                                : ShouldNotReadCollection(n, kBytesPerElementFull))
      return;

   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   if (ele && ele->GetFactor() != 0) {
      //a range was specified. We read an integer and convert it back to a float
      Double_t xmin = ele->GetXmin();
      Double_t factor = ele->GetFactor();
      for (Long64_t j = 0; j < n; j++) {
         UInt_t aint; *this >> aint; f[j] = (Float_t)(aint/factor + xmin);
      }
   } else {
      Long64_t i;
      Int_t nbits = 0;
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) nbits = 12;
      //we read the exponent and the truncated mantissa of the float
      //and rebuild the new float.
      union {
         Float_t fFloatValue;
         Int_t   fIntValue;
      };
      UChar_t  theExp;
      UShort_t theMan;
      for (i = 0; i < n; i++) {
         *this >> theExp;
         *this >> theMan;
         fIntValue = theExp;
         fIntValue <<= 23;
         fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
         if(1<<(nbits+1) & theMan) fFloatValue = -fFloatValue;
         f[i] = fFloatValue;
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n floats (written as truncated float) from the I/O buffer.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

void TBufferFile::ReadFastArrayWithFactor(Float_t *ptr, Long64_t n, Double_t factor, Double_t minvalue)
{
   if (ShouldNotReadCollection(n, kBytesPerElementFull))
      return;

   //a range was specified. We read an integer and convert it back to a float
   for (Long64_t j = 0; j < n; j++) {
      UInt_t aint; *this >> aint; ptr[j] = (Float_t)(aint/factor + minvalue);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n floats (written as truncated float) from the I/O buffer.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

void TBufferFile::ReadFastArrayWithNbits(Float_t *ptr, Long64_t n, Int_t nbits)
{
   if (ShouldNotReadCollection(n, kBytesPerElementTruncated))
      return;

   if (!nbits) nbits = 12;
   //we read the exponent and the truncated mantissa of the float
   //and rebuild the new float.
   union {
      Float_t fFloatValue;
      Int_t   fIntValue;
   };
   UChar_t  theExp;
   UShort_t theMan;
   for (Long64_t i = 0; i < n; i++) {
      *this >> theExp;
      *this >> theMan;
      fIntValue = theExp;
      fIntValue <<= 23;
      fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
      if(1<<(nbits+1) & theMan) fFloatValue = -fFloatValue;
      ptr[i] = fFloatValue;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n doubles (written as float) from the I/O buffer.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

void TBufferFile::ReadFastArrayDouble32(Double_t *d, Long64_t n, TStreamerElement *elem)
{
   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;
   if (IsTruncatedDouble32(ele) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                                : ShouldNotReadCollection(n, kBytesPerElementFull))
      return;

   if (ele && ele->GetFactor() != 0) {
      //a range was specified. We read an integer and convert it back to a double.
      Double_t xmin = ele->GetXmin();
      Double_t factor = ele->GetFactor();
      for (Long64_t j = 0; j < n; j++) {
         UInt_t aint; *this >> aint; d[j] = (Double_t)(aint/factor + xmin);
      }
   } else {
      Long64_t i;
      Int_t nbits = 0;
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) {
         //we read a float and convert it to double
         Float_t afloat;
         for (i = 0; i < n; i++) {
            *this >> afloat;
            d[i] = (Double_t)afloat;
         }
      } else {
         //we read the exponent and the truncated mantissa of the float
         //and rebuild the double.
         union {
            Float_t fFloatValue;
            Int_t   fIntValue;
         };
         UChar_t  theExp;
         UShort_t theMan;
         for (i = 0; i < n; i++) {
            *this >> theExp;
            *this >> theMan;
            fIntValue = theExp;
            fIntValue <<= 23;
            fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
            if (1<<(nbits+1) & theMan) fFloatValue = -fFloatValue;
            d[i] = (Double_t)fFloatValue;
         }
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n doubles (written as float) from the I/O buffer.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

void TBufferFile::ReadFastArrayWithFactor(Double_t *d, Long64_t n, Double_t factor, Double_t minvalue)
{
   if (ShouldNotReadCollection(n, kBytesPerElementFull))
      return;

   //a range was specified. We read an integer and convert it back to a double.
   for (Long64_t j = 0; j < n; j++) {
      UInt_t aint; *this >> aint; d[j] = (Double_t)(aint/factor + minvalue);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read array of n doubles (written as float) from the I/O buffer.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

void TBufferFile::ReadFastArrayWithNbits(Double_t *d, Long64_t n, Int_t nbits)
{
   if (IsTruncatedDouble32(nbits) ? ShouldNotReadCollection(n, kBytesPerElementTruncated)
                                  : ShouldNotReadCollection(n, kBytesPerElementFull))
      return;

   if (!nbits) {
      //we read a float and convert it to double
      Float_t afloat;
      for (Long64_t i = 0; i < n; i++) {
         *this >> afloat;
         d[i] = (Double_t)afloat;
      }
   } else {
      //we read the exponent and the truncated mantissa of the float
      //and rebuild the double.
      union {
         Float_t fFloatValue;
         Int_t   fIntValue;
      };
      UChar_t  theExp;
      UShort_t theMan;
      for (Long64_t i = 0; i < n; i++) {
         *this >> theExp;
         *this >> theMan;
         fIntValue = theExp;
         fIntValue <<= 23;
         fIntValue |= (theMan & ((1<<(nbits+1))-1)) <<(23-nbits);
         if (1<<(nbits+1) & theMan) fFloatValue = -fFloatValue;
         d[i] = (Double_t)fFloatValue;
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read an array of 'n' objects from the I/O buffer.
/// Stores the objects read starting at the address 'start'.
/// The objects in the array are assume to be of class 'cl'.

void TBufferFile::ReadFastArray(void  *start, const TClass *cl, Long64_t n,
                                TMemberStreamer *streamer, const TClass* onFileClass )
{
   if (streamer) {
      streamer->SetOnFileClass(onFileClass);
      (*streamer)(*this,start,0);
      return;
   }

   auto objectSize = cl->Size();
   char *obj = (char*)start;
   char *end = obj + n*objectSize;

   for(; obj<end; obj+=objectSize) ((TClass*)cl)->Streamer(obj,*this, onFileClass);
}

////////////////////////////////////////////////////////////////////////////////
/// Read an array of 'n' objects from the I/O buffer.
///
/// The objects read are stored starting at the address '*start'
/// The objects in the array are assumed to be of class 'cl' or a derived class.
/// 'mode' indicates whether the data member is marked with '->'

void TBufferFile::ReadFastArray(void **start, const TClass *cl, Long64_t n,
                                Bool_t isPreAlloc, TMemberStreamer *streamer, const TClass* onFileClass)
{
   // if isPreAlloc is true (data member has a ->) we can assume that the pointer (*start)
   // is never 0.

   if (streamer) {
      if (isPreAlloc) {
         for (Long64_t j = 0; j < n; j++) {
            if (!start[j]) start[j] = cl->New();
         }
      }
      streamer->SetOnFileClass(onFileClass);
      (*streamer)(*this,(void*)start,0);
      return;
   }

   if (!isPreAlloc) {

      for (Long64_t j = 0; j < n; j++) {
         //delete the object or collection
         void *old = start[j];
         start[j] = ReadObjectAny(cl);
         if (old && old!=start[j] &&
             TStreamerInfo::CanDelete()
             // There are some cases where the user may set up a pointer in the (default)
             // constructor but not mark this pointer as transient.  Sometime the value
             // of this pointer is the address of one of the object with just created
             // and the following delete would result in the deletion (possibly of the
             // top level object we are goint to return!).
             // Eventhough this is a user error, we could prevent the crash by simply
             // adding:
             // && !CheckObject(start[j],cl)
             // However this can increase the read time significantly (10% in the case
             // of one TLine pointer in the test/Track and run ./Event 200 0 0 20 30000
             //
             // If ReadObjectAny returned the same value as we previous had, this means
             // that when writing this object (start[j] had already been written and
             // is indeed pointing to the same object as the object the user set up
             // in the default constructor).
             ) {
            ((TClass*)cl)->Destructor(old,kFALSE); // call delete and destructor
         }
      }

   } else {
      //case //-> in comment

      for (Long64_t j = 0; j < n; j++) {
         if (!start[j]) start[j] = ((TClass*)cl)->New();
         ((TClass*)cl)->Streamer(start[j],*this,onFileClass);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n bools into the I/O buffer.

void TBufferFile::WriteArray(const Bool_t *b, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(b);

   Long64_t l = sizeof(UChar_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   if (sizeof(Bool_t) > 1) {
      for (Long64_t i = 0; i < n; i++)
         tobuf(fBufCur, b[i]);
   } else {
      memcpy(fBufCur, b, l);
      fBufCur += l;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n characters into the I/O buffer.

void TBufferFile::WriteArray(const Char_t *c, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(c);

   Long64_t l = sizeof(Char_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   memcpy(fBufCur, c, l);
   fBufCur += l;
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n shorts into the I/O buffer.

void TBufferFile::WriteArray(const Short_t *h, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(h);

   Long64_t l = sizeof(Short_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy16(fBufCur, h, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, h[i]);
# endif
#else
   memcpy(fBufCur, h, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n ints into the I/O buffer.

void TBufferFile::WriteArray(const Int_t *ii, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(ii);

   Long64_t l = sizeof(Int_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(fBufCur, ii, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, ii[i]);
# endif
#else
   memcpy(fBufCur, ii, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n longs into the I/O buffer.

void TBufferFile::WriteArray(const Long_t *ll, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(ll);

   Long64_t l = 8*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);
   for (Long64_t i = 0; i < n; i++) tobuf(fBufCur, ll[i]);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n unsigned longs into the I/O buffer.
/// This is an explicit case for unsigned longs since signed longs
/// have a special tobuf().

void TBufferFile::WriteArray(const ULong_t *ll, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(ll);

   Long64_t l = 8*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);
   for (Long64_t i = 0; i < n; i++) tobuf(fBufCur, ll[i]);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n long longs into the I/O buffer.

void TBufferFile::WriteArray(const Long64_t *ll, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(ll);

   Long64_t l = sizeof(Long64_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, ll[i]);
#else
   memcpy(fBufCur, ll, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n floats into the I/O buffer.

void TBufferFile::WriteArray(const Float_t *f, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(f);

   Long64_t l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(fBufCur, f, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, f[i]);
# endif
#else
   memcpy(fBufCur, f, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n doubles into the I/O buffer.

void TBufferFile::WriteArray(const Double_t *d, Long64_t n)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(d);

   Long64_t l = sizeof(Double_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, d[i]);
#else
   memcpy(fBufCur, d, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n floats (as truncated float) into the I/O buffer.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16

void TBufferFile::WriteArrayFloat16(const Float_t *f, Long64_t n, TStreamerElement *ele)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(f);

   Long64_t l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   WriteFastArrayFloat16(f,n,ele);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n doubles (as float) into the I/O buffer.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32

void TBufferFile::WriteArrayDouble32(const Double_t *d, Long64_t n, TStreamerElement *ele)
{
   R__ASSERT(IsWriting());

   WriteArrayLength(n);

   if (n <= 0) return;

   R__ASSERT(d);

   Long64_t l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   WriteFastArrayDouble32(d,n,ele);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n bools into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Bool_t *b, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(UChar_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(UChar_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   if (sizeof(Bool_t) > 1) {
      for (Long64_t i = 0; i < n; i++)
         tobuf(fBufCur, b[i]);
   } else {
      memcpy(fBufCur, b, l);
      fBufCur += l;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n characters into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Char_t *c, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Char_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Char_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   memcpy(fBufCur, c, l);
   fBufCur += l;
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n characters into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArrayString(const Char_t *c, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Char_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   if (n < 255) {
      *this << (UChar_t)n;
   } else {
      *this << (UChar_t)255;
      // Write the size as a 32-bit integer or a 63-bit integer depending
      // on the actual size.
      WriteCollectionSize(*this, n);
   }

   auto l = sizeof(Char_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   memcpy(fBufCur, c, l);
   fBufCur += l;
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n shorts into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Short_t *h, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Short_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Short_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy16(fBufCur, h, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, h[i]);
# endif
#else
   memcpy(fBufCur, h, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n ints into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Int_t *ii, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = 4;
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Int_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(fBufCur, ii, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, ii[i]);
# endif
#else
   memcpy(fBufCur, ii, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n longs into the I/O buffer with 8-byte width.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Long_t *ll, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = 8;
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = 8*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   for (Long64_t i = 0; i < n; i++) tobuf(fBufCur, ll[i]);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n unsigned longs into the I/O buffer with 8-byte width.
/// This is an explicit case for unsigned longs since signed longs
/// have a special tobuf().
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const ULong_t *ll, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = 8;
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = 8*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   for (Long64_t i = 0; i < n; i++) tobuf(fBufCur, ll[i]);
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n long longs into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Long64_t *ll, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Long64_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Long64_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, ll[i]);
#else
   memcpy(fBufCur, ll, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n floats into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Float_t *f, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Float_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
# ifdef USE_BSWAPCPY
   bswapcpy32(fBufCur, f, n);
   fBufCur += l;
# else
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, f[i]);
# endif
#else
   memcpy(fBufCur, f, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n doubles into the I/O buffer.
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(const Double_t *d, Long64_t n)
{
   if (n == 0) return;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Double_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer. %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   auto l = sizeof(Double_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

#ifdef R__BYTESWAP
   for (Long64_t i = 0; i < n; i++)
      tobuf(fBufCur, d[i]);
#else
   memcpy(fBufCur, d, l);
   fBufCur += l;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n floats (as truncated float) into the I/O buffer.
/// see comments about Float16_t encoding at TBufferFile::WriteFloat16
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArrayFloat16(const Float_t *f, Long64_t n, TStreamerElement *elem)
{
   if (n == 0) return;

   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Float_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer (1GB limit). %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   Long64_t l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   if (ele && ele->GetFactor()) {
      //A range is specified. We normalize the float to the range and
      //convert it to an integer using a scaling factor that is a function of nbits.
      //see TStreamerElement::GetRange.
      Double_t factor = ele->GetFactor();
      Double_t xmin = ele->GetXmin();
      Double_t xmax = ele->GetXmax();
      for (Long64_t j = 0; j < n; j++) {
         Float_t x = f[j];
         if (x < xmin) x = xmin;
         if (x > xmax) x = xmax;
         UInt_t aint = UInt_t(0.5+factor*(x-xmin)); *this << aint;
      }
   } else {
      Int_t nbits = 0;
      //number of bits stored in fXmin (see TStreamerElement::GetRange)
      if (ele) nbits = (Int_t)ele->GetXmin();
      if (!nbits) nbits = 12;
      Long64_t i;
      //a range is not specified, but nbits is.
      //In this case we truncate the mantissa to nbits and we stream
      //the exponent as a UChar_t and the mantissa as a UShort_t.
      union {
         Float_t fFloatValue;
         Int_t   fIntValue;
      };
      for (i = 0; i < n; i++) {
         fFloatValue = f[i];
         UChar_t  theExp = (UChar_t)(0x000000ff & ((fIntValue<<1)>>24));
         UShort_t theMan = ((1<<(nbits+1))-1) & (fIntValue>>(23-nbits-1));
         theMan++;
         theMan = theMan>>1;
         if (theMan&1<<nbits) theMan = (1<<nbits) - 1;
         if (fFloatValue < 0) theMan |= 1<<(nbits+1);
         *this << theExp;
         *this << theMan;
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write array of n doubles (as float) into the I/O buffer.
/// see comments about Double32_t encoding at TBufferFile::WriteDouble32
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArrayDouble32(const Double_t *d, Long64_t n, TStreamerElement *elem)
{
   if (n == 0) return;

   // The parameter should be const, however we have not yet decided how to
   // transition the signature since the function is virtual.  This ensures
   // that the function does not inadvertently use non-const parts of
   // TStreamerElement.
   const TStreamerElement *ele = elem;

   constexpr Long64_t dataWidth = static_cast<Long64_t>(sizeof(Float_t));
   const Long64_t maxElements = (std::numeric_limits<Long64_t>::max() - Length64())/dataWidth;
   if (n < 0 || n > maxElements)
   {
      Fatal("WriteFastArray", "Not enough space left in the buffer (1GB limit). %lld elements is greater than the max left of %lld", n, maxElements);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }

   Long64_t l = sizeof(Float_t)*n;
   if (fBufCur + l > fBufMax) AutoExpand(fBufSize+l);

   if (ele && ele->GetFactor()) {
      //A range is specified. We normalize the double to the range and
      //convert it to an integer using a scaling factor that is a function of nbits.
      //see TStreamerElement::GetRange.
      Double_t factor = ele->GetFactor();
      Double_t xmin = ele->GetXmin();
      Double_t xmax = ele->GetXmax();
      for (Long64_t j = 0; j < n; j++) {
         Double_t x = d[j];
         if (x < xmin) x = xmin;
         if (x > xmax) x = xmax;
         UInt_t aint = UInt_t(0.5+factor*(x-xmin)); *this << aint;
      }
   } else {
      Int_t nbits = 0;
      //number of bits stored in fXmin (see TStreamerElement::GetRange)
      if (ele) nbits = (Int_t)ele->GetXmin();
      Long64_t i;
      if (!nbits) {
         //if no range and no bits specified, we convert from double to float
         for (i = 0; i < n; i++) {
            Float_t afloat = (Float_t)d[i];
            *this << afloat;
         }
      } else {
         //a range is not specified, but nbits is.
         //In this case we truncate the mantissa to nbits and we stream
         //the exponent as a UChar_t and the mantissa as a UShort_t.
         union {
            Float_t fFloatValue;
            Int_t   fIntValue;
         };
         for (i = 0; i < n; i++) {
            fFloatValue = (Float_t)d[i];
            UChar_t  theExp = (UChar_t)(0x000000ff & ((fIntValue<<1)>>24));
            UShort_t theMan = ((1<<(nbits+1))-1) & (fIntValue>>(23-nbits-1));
            theMan++;
            theMan = theMan>>1;
            if(theMan&1<<nbits) theMan = (1<<nbits) - 1;
            if (fFloatValue < 0) theMan |= 1<<(nbits+1);
            *this << theExp;
            *this << theMan;
         }
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write an array of object starting at the address 'start' and of length 'n'
/// the objects in the array are assumed to be of class 'cl'
/// \note Due to the current limit of the buffer size, the function aborts execution of the program in case of underflow or overflow. See https://github.com/root-project/root/issues/6734 for more details.

void TBufferFile::WriteFastArray(void  *start, const TClass *cl, Long64_t n,
                                 TMemberStreamer *streamer)
{
   if (streamer) {
      (*streamer)(*this, start, 0);
      return;
   }

   char *obj = (char*)start;
   if (!n) n=1;
   else if (n < 0)
   {
      Fatal("WriteFastArray", "Negative number of elements %lld", n);
      return; // In case the user re-routes the error handler to not die when Fatal is called
   }
   auto size = cl->Size();

   for(Long64_t j=0; j<n; j++,obj+=size) {
      ((TClass*)cl)->Streamer(obj,*this);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Write an array of object starting at the address '*start' and of length 'n'
/// the objects in the array are of class 'cl'
/// 'isPreAlloc' indicates whether the data member is marked with '->'
/// Return:
///   - 0: success
///   - 2: truncated success (i.e actual class is missing. Only ptrClass saved.)
///   - -1: underflow, operation skipped

Int_t TBufferFile::WriteFastArray(void **start, const TClass *cl, Long64_t n,
                                  Bool_t isPreAlloc, TMemberStreamer *streamer)
{
   // if isPreAlloc is true (data member has a ->) we can assume that the pointer
   // is never 0.

   if (streamer) {
      (*streamer)(*this,(void*)start,0);
      return 0;
   }
   if (n < 0) return -1;
   int strInfo = 0;

   Int_t res = 0;

   if (!isPreAlloc) {

      for (Long64_t j = 0; j < n; j++) {
         //must write StreamerInfo if pointer is null
         if (!strInfo && !start[j]) {
            if (cl->Property() & kIsAbstract) {
               // Do not try to generate the StreamerInfo for an abstract class
            } else {
               TStreamerInfo *info = (TStreamerInfo*)((TClass*)cl)->GetStreamerInfo();
               ForceWriteInfo(info,kFALSE);
            }
         }
         strInfo = 2003;
         res |= WriteObjectAny(start[j],cl);
      }

   } else {
      //case //-> in comment

      for (Long64_t j = 0; j < n; j++) {
         if (!start[j]) start[j] = ((TClass*)cl)->New();
         ((TClass*)cl)->Streamer(start[j],*this);
      }

   }
   return res;
}

////////////////////////////////////////////////////////////////////////////////
/// Read object from I/O buffer. clReq is NOT used.
///
/// The value returned is the address of the actual start in memory of
/// the object. Note that if the actual class of the object does not
/// inherit first from TObject, the type of the pointer is NOT 'TObject*'.
/// [More accurately, the class needs to start with the TObject part, for
/// the pointer to be a real TObject*].
/// We recommend using ReadObjectAny instead of ReadObject

TObject *TBufferFile::ReadObject(const TClass * /*clReq*/)
{
   return (TObject*) ReadObjectAny(nullptr);
}

////////////////////////////////////////////////////////////////////////////////
/// Skip any kind of object from buffer

void TBufferFile::SkipObjectAny()
{
   UInt_t start, count;
   ReadVersion(&start, &count);
   if (count == kOverflowPosition)
      SetBufferOffset(start+ fByteCountStack.back().locator + sizeof(UInt_t));
   else
      SetBufferOffset(start+count+sizeof(UInt_t));
   // The byte count location is pushed on the stack only if there is
   // actually a byte count.
   if (count)
      fByteCountStack.pop_back();
}

////////////////////////////////////////////////////////////////////////////////
/// Skip any kind of object from buffer

void TBufferFile::SkipObjectAny(Long64_t start, UInt_t count)
{
   if (count == kOverflowPosition)
      SetBufferOffset(start + fByteCountStack.back().locator + sizeof(UInt_t));
   else
      SetBufferOffset(start + count + sizeof(UInt_t));
   fByteCountStack.pop_back();
}

////////////////////////////////////////////////////////////////////////////////
/// Read object from I/O buffer.
///
/// A typical use for this function is:
///
///     MyClass *ptr = (MyClass*)b.ReadObjectAny(MyClass::Class());
///
/// I.e. clCast should point to a TClass object describing the class pointed
/// to by your pointer.
/// In case of multiple inheritance, the return value might not be the
/// real beginning of the object in memory.  You will need to use a
/// dynamic_cast later if you need to retrieve it.



void *TBufferFile::ReadObjectAny(const TClass *clCast)
{
   R__ASSERT(IsReading());

   // make sure fMap is initialized
   InitMap();

   struct CaptureAndCheck {
      using ByteCountStack_t = TBufferFile::ByteCountStack_t;
      size_t fCurrent;
      ByteCountStack_t *fByteCountStack;

      CaptureAndCheck(ByteCountStack_t *stack) : fCurrent(stack->size()), fByteCountStack(stack) {}
      ~CaptureAndCheck() {
         if (fCurrent != fByteCountStack->size()) {
            ::Fatal("CaptureAndCheck", "Byte count stack was not properly cleaned up. Current size is %zu but should be %zu", fByteCountStack->size(), fCurrent);
         }
      }
   };
   CaptureAndCheck checker(&(this->fByteCountStack));

   // before reading object save start position
   ULong64_t startpos = static_cast<ULong64_t>(fBufCur-fBuffer);
   ULong64_t cntpos = startpos <= kMaxCountPosition ? startpos : kOverflowPosition;

   // attempt to load next object as TClass clCast
   ULong64_t tag;       // either tag or byte count
   // ReadClass will push on fByteCountStack if needed.
   TClass *clRef = ReadClass(clCast, &tag);
   TClass *clOnfile = nullptr;
   Int_t baseOffset = 0;
   if (clRef && (clRef!=(TClass*)(-1)) && clCast) {
      //baseOffset will be -1 if clRef does not inherit from clCast.
      baseOffset = clRef->GetBaseClassOffset(clCast);
      if (baseOffset == -1) {
         // The 2 classes are unrelated, maybe there is a converter between the 2.

         if (!clCast->GetSchemaRules() ||
             !clCast->GetSchemaRules()->HasRuleWithSourceClass(clRef->GetName()))
         {
            // There is no converter
            Error("ReadObject", "got object of wrong class! requested %s but got %s",
                  clCast->GetName(), clRef->GetName());

            CheckByteCount(cntpos, tag, (TClass *)nullptr); // avoid mis-leading byte count error message
            return 0; // We better return at this point
         }
         baseOffset = 0; // For now we do not support requesting from a class that is the base of one of the class for which there is transformation to ....

         if (gDebug > 0)
            Info("ReadObjectAny","Using Converter StreamerInfo from %s to %s",clRef->GetName(),clCast->GetName());
         clOnfile = clRef;
         clRef = const_cast<TClass*>(clCast);

      }
      if (clCast->GetState() > TClass::kEmulated && clRef->GetState() <= TClass::kEmulated) {
         //we cannot mix a compiled class with an emulated class in the inheritance
         Error("ReadObject", "trying to read an emulated class (%s) to store in a compiled pointer (%s)",
               clRef->GetName(),clCast->GetName());
         CheckByteCount(cntpos, tag, (TClass *)nullptr); // avoid mis-leading byte count error message
         return 0;
      }
   }

   // check if object has not already been read
   // (this can only happen when called via CheckObject())
   char *obj;
   if (fVersion > 0) {
      obj = (char *) (Longptr_t)fMap->GetValue(startpos+kMapOffset);
      if (obj == (void*) -1) obj = nullptr;
      if (obj) {
         CheckByteCount(cntpos, tag, (TClass *)nullptr);
         return (obj + baseOffset);
      }
   }

   // unknown class, skip to next object and return 0 obj
   if (clRef == (TClass*) -1) {
      if (fBufCur >= fBufMax) return 0;
      if (fVersion > 0)
         MapObject((TObject*) -1, startpos+kMapOffset);
      else
         MapObject((void*)nullptr, nullptr, fMapCount);
      CheckByteCount(cntpos, tag, (TClass *)nullptr);
      return 0;
   }

   if (!clRef) {

      // got a reference to an already read object
      if (fVersion > 0) {
         tag += fDisplacement;
         tag = CheckObject(tag, clCast);
      } else {
         if (tag > (UInt_t)fMap->GetSize()) {
            Error("ReadObject", "object tag too large, I/O buffer corrupted");
            return 0;
            // exception
         }
      }
      obj = (char *) (Longptr_t)fMap->GetValue(tag);
      clRef = (TClass*) (Longptr_t)fClassMap->GetValue(tag);

      if (clRef && (clRef!=(TClass*)(-1)) && clCast) {
         //baseOffset will be -1 if clRef does not inherit from clCast.
         baseOffset = clRef->GetBaseClassOffset(clCast);
         if (baseOffset == -1) {
            Error("ReadObject", "Got object of wrong class (Got %s while expecting %s)",
                  clRef->GetName(),clCast->GetName());
            // exception
            baseOffset = 0;
         }
      }

      // There used to be a warning printed here when:
      //   obj && isTObject && !((TObject*)obj)->IsA()->InheritsFrom(clReq)
      // however isTObject was based on clReq (now clCast).
      // If the test was to fail, then it is as likely that the object is not a TObject
      // and then we have a potential core dump.
      // At this point (missing clRef), we do NOT have enough information to really
      // answer the question: is the object read of the type I requested.

   } else {

      // allocate a new object based on the class found
      obj = (char*)clRef->New();
      if (!obj) {
         Error("ReadObject", "could not create object of class %s",
               clRef->GetName());
         // exception
         return 0;
      }

      // add to fMap before reading rest of object
      if (fVersion > 0)
         MapObject(obj, clRef, startpos+kMapOffset);
      else
         MapObject(obj, clRef, fMapCount);

      // let the object read itself
      clRef->Streamer( obj, *this, clOnfile );

      CheckByteCount(cntpos, tag, clRef);
   }

   return obj+baseOffset;
}

////////////////////////////////////////////////////////////////////////////////
/// Write object to I/O buffer.
/// This function assumes that the value of 'actualObjectStart' is the actual start of
/// the object of class 'actualClass'
/// If 'cacheReuse' is true (default) upon seeing an object address a second time,
/// we record the offset where its was written the first time rather than streaming
/// the object a second time.
/// If 'cacheReuse' is false, we always stream the object.  This allows the (re)use
/// of temporary object to store different data in the same buffer.

void TBufferFile::WriteObjectClass(const void *actualObjectStart, const TClass *actualClass, Bool_t cacheReuse)
{
   R__ASSERT(IsWriting());

   if (!actualObjectStart) {

      // save kNullTag to represent nullptr pointer
      *this << (UInt_t) kNullTag;

   } else {

      // make sure fMap is initialized
      InitMap();

      ULongptr_t idx;
      UInt_t slot;
      ULong_t hash = Void_Hash(actualObjectStart);

      if ((idx = (ULongptr_t)fMap->GetValue(hash, (Longptr_t)actualObjectStart, slot)) != 0) {
         const bool shortRange = (fBufCur - fBuffer) <= kMaxMapCount;

         // save index of already stored object
         if (R__likely(shortRange)) {
            // truncation is OK the value we did put in the map is an 30-bit offset
            // and not a pointer
            UInt_t objIdx = UInt_t(idx);
            *this << objIdx;
         } else {
            // The 64-bit value is stored highest bytes first in the buffer,
            // so when reading just the first 32-bits we get the control bits in place.
            // This is needed so that the reader can distinguish between references,
            // bytecounts, and new class definitions.
            ULong64_t objIdx = static_cast<ULong64_t>(idx);
            assert(objIdx <= kMaxLongRange);
            *this << (objIdx | kLongRangeRefMask);
         }

      } else {

         // A warning to let the user know it will need to change the class code
         // to  be able to read this back.
         if (!actualClass->HasDefaultConstructor(kTRUE)) {
            Warning("WriteObjectAny", "since %s has no public constructor\n"
               "\twhich can be called without argument, objects of this class\n"
               "\tcan not be read with the current library. You will need to\n"
               "\tadd a default constructor before attempting to read it.",
               actualClass->GetName());
         }

         // reserve space for leading byte count
         UInt_t cntpos = ReserveByteCount(actualClass);

         // write class of object first
         Int_t mapsize = fMap->Capacity(); // The slot depends on the capacity and WriteClass might induce an increase.
         WriteClass(actualClass);

         if (cacheReuse) {
            // add to map before writing rest of object (to handle self reference)
            // (+kMapOffset so it's != kNullTag)
            //MapObject(actualObjectStart, actualClass, cntpos+kMapOffset);
            UInt_t offset = cntpos+kMapOffset;
            if (mapsize == fMap->Capacity()) {
               fMap->AddAt(slot, hash, (Longptr_t)actualObjectStart, offset);
            } else {
               // The slot depends on the capacity and WriteClass has induced an increase.
               fMap->Add(hash, (Longptr_t)actualObjectStart, offset);
            }
            // No need to keep track of the class in write mode
            // fClassMap->Add(hash, (Long_t)obj, (Long_t)((TObject*)obj)->IsA());
            fMapCount++;
         }

         ((TClass*)actualClass)->Streamer((void*)actualObjectStart,*this);

         // write byte count
         SetByteCount(cntpos);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read class definition from I/O buffer.
///
/// \param[in] clReq Can be used to cross check if the actually read object is of the requested class.
/// \param[in] objTag Set in case the object is a reference to an already read object.

TClass *TBufferFile::ReadClass(const TClass *clReq, ULong64_t *objTag)
{
   R__ASSERT(IsReading());

   // read byte count and/or tag (older files don't have byte count)
   if (fBufCur < fBuffer || fBufCur > fBufMax) {
      fBufCur = fBufMax;
      return (TClass*)-1;
   }
   UInt_t bcnt;
   Long64_t tag64, startpos = 0;
   const bool shortRange = (fBufCur - fBuffer) <= kMaxMapCount;
   bool isNewClassTag = false;

   *this >> bcnt;
   if (bcnt == kNewClassTag) {
      isNewClassTag = true;
      tag64 = 0;
      bcnt = 0;
   } else if (!(bcnt & kByteCountMask)) {
      if (R__likely(shortRange)) {
         tag64 = bcnt;
      } else if (bcnt & ((kLongRangeRefMask|kLongRangeClassMask) >> 32)) {
         // Two implementation choices:
         // 1) rewind and read full 64-bit value
         // 2) use the already read 32-bits, read the rest and combine
         UInt_t low32;
         *this >> low32;
         tag64 = (static_cast<ULong64_t>(bcnt) << 32) | low32;
         tag64 &= ~kLongRangeRefMask;
      } else {
         R__ASSERT(bcnt == 0); // isn't it? If true we could return 0 early with (*objTag=0)
         tag64 = bcnt;
      }
      bcnt = 0;
   } else {
      fVersion = 1;
      // When objTag is not used, the caller is not interested in the byte
      // count and will not (can not) call CheckByteCount.
      if (objTag) {
         // Note: the actual class is set later on.
         fByteCountStack.push_back({fBufCur - fBuffer - sizeof(UInt_t), clReq, nullptr});
      }
      startpos = static_cast<Long64_t>(fBufCur - fBuffer);
      if (R__likely(shortRange)) {
         UInt_t tag;
         *this >> tag;
         isNewClassTag = (tag == kNewClassTag);
         tag64 = tag;
      } else {
         UInt_t high32, low32;
         *this >> high32;
         if (high32 == kNewClassTag) {
            isNewClassTag = true;
            tag64 = 0;
         } else if (high32 & ((kLongRangeRefMask|kLongRangeClassMask) >> 32)) {
            // continue reading low 32-bits
            *this >> low32;
            tag64 = (static_cast<ULong64_t>(high32) << 32) | low32;
            tag64 &= ~kLongRangeRefMask;
         } else {
            R__ASSERT(high32 == 0); // isn't it? If true we could return 0 early with (*objTag=0)
            tag64 = high32;
         }
      }
   }

   const bool isClassTag = shortRange ? (tag64 & kClassMask) : (tag64 & kLongRangeClassMask);

   // in case tag is object tag return tag
   // NOTE: if we return early for reference for longRange, this would be only for shortRange
   if (!isClassTag && !isNewClassTag) {
      if (objTag)
         *objTag = tag64;
      return 0;
   }

   TClass *cl;
   if (isNewClassTag) {

      // got a new class description followed by a new object
      // (class can be 0 if class dictionary is not found, in that
      // case object of this class must be skipped)
      cl = TClass::Load(*this);

      // add class to fMap for later reference
      if (fVersion > 0) {
         // check if class was already read
         TClass *cl1 = (TClass *)(Longptr_t)fMap->GetValue(startpos+kMapOffset);
         if (cl1 != cl)
            MapObject(cl ? cl : (TObject*) -1, startpos+kMapOffset);
      } else
         MapObject(cl, fMapCount);

   } else {

      // got a tag to an already seen class
      ULong64_t clTag = shortRange ? (tag64 & ~kClassMask) : (tag64 & ~kLongRangeClassMask);

      if (fVersion > 0) {
         clTag += fDisplacement;
         clTag = CheckObject(clTag, clReq, kTRUE);
      } else {
         if (clTag == 0 || clTag > (UInt_t)fMap->GetSize()) {
            Error("ReadClass", "illegal class tag=%lld (0<tag<=%d), I/O buffer corrupted",
                  clTag, fMap->GetSize());
            // exception
         }
      }

      // class can be 0 if dictionary was not found
      cl = (TClass *)(Longptr_t)fMap->GetValue(clTag);
   }

   if (cl && clReq &&
       (!cl->InheritsFrom(clReq) &&
        !(clReq->GetSchemaRules() &&
          clReq->GetSchemaRules()->HasRuleWithSourceClass(cl->GetName()) )
        ) ) {
      Error("ReadClass", "The on-file class is \"%s\" which is not compatible with the requested class: \"%s\"",
            cl->GetName(), clReq->GetName());
      // exception
   }

   // return bytecount in objTag
   if (objTag) {
      *objTag = (bcnt & ~kByteCountMask);
      if (*objTag == 0) {
         // The byte count was stored but is zero, this means the data
         // did not fit and thus we stored it in 'fByteCounts' instead.
         // Mark this case by setting startpos to kOverflowCount.
         *objTag = kOverflowCount;
         // We do not have access to the caller's "cntpos" and can not
         // update to kOverflowPosition (unlike the same code in ReadVersion).
      }
      if (cl)
        fByteCountStack.back().alt = cl;
   }

   // case of unknown class
   if (!cl)
      cl = (TClass*)-1;

   return cl;
}

////////////////////////////////////////////////////////////////////////////////
/// Write class description to I/O buffer.

void TBufferFile::WriteClass(const TClass *cl)
{
   R__ASSERT(IsWriting());

   ULongptr_t idx;
   ULong_t hash = Void_Hash(cl);
   UInt_t slot;

   if ((idx = (ULongptr_t)fMap->GetValue(hash, (Longptr_t)cl, slot)) != 0) {
      const bool shortRange = (fBufCur - fBuffer) <= kMaxMapCount;
      if (R__likely(shortRange)) {
         // truncation is OK the value we did put in the map is an 30-bit offset
         // and not a pointer
         UInt_t clIdx = UInt_t(idx);

         // save index of already stored class
         *this << (clIdx | kClassMask);
      } else {
         // The 64-bit value is stored highest bytes first in the buffer,
         // so when reading just the first 32-bits we get the control bits in place.
         // This is needed so that the reader can distinguish between references,
         // bytecounts, and new class definitions.
         ULong64_t clIdx = static_cast<ULong64_t>(idx);
         assert(clIdx <= kMaxLongRange);
         *this << (clIdx | kLongRangeClassMask);
      }
   } else {
      // offset in buffer where class info is written
      Long64_t offset = (static_cast<Long64_t>(fBufCur-fBuffer));

      // save new class tag
      *this << kNewClassTag;

      // write class name
      cl->Store(*this);

      // store new class reference in fMap (+kMapOffset so it's != kNullTag)
      CheckCount(offset+kMapOffset);
      fMap->AddAt(slot, hash, (Longptr_t)cl, offset+kMapOffset);
      fMapCount++;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Skip class version from I/O buffer.

void TBufferFile::SkipVersion(const TClass *cl)
{
   Version_t version;

   // not interested in byte count
   frombuf(this->fBufCur,&version);

   // if this is a byte count, then skip next short and read version
   if (version & kByteCountVMask) {
      frombuf(this->fBufCur,&version);
      frombuf(this->fBufCur,&version);
   }

   if (cl && cl->GetClassVersion() != 0  && version<=1) {
      if (version <= 0)  {
         UInt_t checksum = 0;
         //*this >> checksum;
         frombuf(this->fBufCur,&checksum);
         TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
         if (vinfo) {
            return;
         } else {
            // There are some cases (for example when the buffer was stored outside of
            // a ROOT file) where we do not have a TStreamerInfo.  If the checksum is
            // the one from the current class, we can still assume that we can read
            // the data so let use it.
            if (checksum==cl->GetCheckSum() || cl->MatchLegacyCheckSum(checksum)) {
               version = cl->GetClassVersion();
            } else {
               if (fParent) {
                  Error("SkipVersion", "Could not find the StreamerInfo with a checksum of %d for the class \"%s\" in %s.",
                        checksum, cl->GetName(), ((TFile*)fParent)->GetName());
               } else {
                  Error("SkipVersion", "Could not find the StreamerInfo with a checksum of %d for the class \"%s\" (buffer with no parent)",
                        checksum, cl->GetName());
               }
               return;
            }
         }
      }  else if (version == 1 && fParent && ((TFile*)fParent)->GetVersion()<40000 ) {
         // We could have a file created using a Foreign class before
         // the introduction of the CheckSum.  We need to check
         if ((!cl->IsLoaded() || cl->IsForeign()) &&
             Class_Has_StreamerInfo(cl) ) {

            const TList *list = ((TFile*)fParent)->GetStreamerInfoCache();
            const TStreamerInfo *local = list ? (TStreamerInfo*)list->FindObject(cl->GetName()) : 0;
            if ( local )  {
               UInt_t checksum = local->GetCheckSum();
               TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
               if (vinfo) {
                  version = vinfo->GetClassVersion();
               } else {
                  Error("SkipVersion", "Could not find the StreamerInfo with a checksum of %d for the class \"%s\" in %s.",
                        checksum, cl->GetName(), ((TFile*)fParent)->GetName());
                  return;
               }
            }
            else  {
               Error("SkipVersion", "Class %s not known to file %s.",
                     cl->GetName(), ((TFile*)fParent)->GetName());
               version = 0;
            }
         }
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Read class version from I/O buffer.
/// If passing startpos and bcnt, CheckByteCount must be called later with
/// the same startpos and bcnt (this is needed to properly handle the byte
/// count stack used to support very large buffers)

Version_t TBufferFile::ReadVersion(UInt_t *startpos, UInt_t *bcnt, const TClass *cl)
{
   assert((!startpos && !bcnt) || (startpos && bcnt)); // both or none should be set

   Version_t version;

   if (startpos) {
      // before reading object save start position
      auto full_startpos = fBufCur - fBuffer;
      *startpos = full_startpos <= kMaxCountPosition ? UInt_t(full_startpos) : kOverflowPosition;
      if (bcnt)
         PushReadByteCount(fByteCountStack, (size_t)full_startpos, cl);
   }

   // read byte count (older files don't have byte count)
   // byte count is packed in two individual shorts, this to be
   // backward compatible with old files that have at this location
   // only a single short (i.e. the version)
   union {
      UInt_t     cnt;
      Version_t  vers[2];
   } v;
#ifdef R__BYTESWAP
   frombuf(this->fBufCur,&v.vers[1]);
   frombuf(this->fBufCur,&v.vers[0]);
#else
   frombuf(this->fBufCur,&v.vers[0]);
   frombuf(this->fBufCur,&v.vers[1]);
#endif

   // no bytecount, backup and read version
   if (!(v.cnt & kByteCountMask)) {
      fBufCur -= sizeof(UInt_t);
      v.cnt = 0;
   }
   if (bcnt) {
      // We also have (asserted) that (startpos != nullptr)
      if (!v.cnt) {
         // no byte count stored
         *bcnt = 0;
         fByteCountStack.pop_back();
      } else {
         *bcnt = (v.cnt & ~kByteCountMask);
         if (*bcnt == 0) {
            // The byte count was stored but is zero, this means the data
            // did not fit and thus we stored it in 'fByteCounts' instead.
            // Mark this case by setting startpos to kOverflowCount.
            *bcnt = kOverflowCount;
            if (startpos)
               *startpos = kOverflowPosition;
         }
      }
   }
   frombuf(this->fBufCur,&version);

   // NOTE: The code above is not straightforward to refactor by a call
   // to ReadVersionNoCheckSum because of the following code need the
   // 'raw' value in `v`.

   if (version<=1) {
      if (version <= 0)  {
         if (cl) {
            auto clversion = cl->GetClassVersion();
            if ((clversion != 0
                // If v.cnt < 6 then we have a class with a version that used to be zero and so there is no checksum.
                 && (v.cnt && v.cnt >= 6)) ||
                // ::WriteVersion for a foreign class (no ClassDef) but defining Class_Version() { return 0; } does write checksum.
                (clversion == 0 && version == 0 && cl->IsForeign())
                ) {
               UInt_t checksum = 0;
               //*this >> checksum;
               frombuf(this->fBufCur,&checksum);
               TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
               if (vinfo) {
                  return vinfo->TStreamerInfo::GetClassVersion(); // Try to get inlining.
               } else {
                  // There are some cases (for example when the buffer was stored outside of
                  // a ROOT file) where we do not have a TStreamerInfo. If the checksum is
                  // the one from the current class, we can still assume that we can read
                  // the data so let use it.
                  if (checksum==cl->GetCheckSum() || cl->MatchLegacyCheckSum(checksum)) {
                     version = clversion;
                  } else {
                     if (fParent) {
                        Error("ReadVersion", "Could not find the StreamerInfo with a checksum of 0x%x for the class \"%s\" in %s.",
                              checksum, cl->GetName(), ((TFile*)fParent)->GetName());
                     } else {
                        Error("ReadVersion", "Could not find the StreamerInfo with a checksum of 0x%x for the class \"%s\" (buffer with no parent)",
                              checksum, cl->GetName());
                     }
                     return 0;
                  }
               }
            }
         } else { // of if (cl) {
            UInt_t checksum = 0;
            //*this >> checksum;
            // If *bcnt < 6 then we have a class with 'just' version zero and no checksum
            if (v.cnt && v.cnt >= 6)
               frombuf(this->fBufCur,&checksum);
         }
      }  else if (version == 1 && fParent && ((TFile*)fParent)->GetVersion()<40000 && cl && cl->GetClassVersion() != 0) {
         // We could have a file created using a Foreign class before
         // the introduction of the CheckSum.  We need to check
         if ((!cl->IsLoaded() || cl->IsForeign()) &&
             Class_Has_StreamerInfo(cl) ) {

            const TList *list = ((TFile*)fParent)->GetStreamerInfoCache();
            const TStreamerInfo *local = list ? (TStreamerInfo*)list->FindObject(cl->GetName()) : 0;
            if ( local )  {
               UInt_t checksum = local->GetCheckSum();
               TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
               if (vinfo) {
                  version = vinfo->GetClassVersion();
               } else {
                  Error("ReadVersion", "Could not find the StreamerInfo with a checksum of 0x%x for the class \"%s\" in %s.",
                        checksum, cl->GetName(), ((TFile*)fParent)->GetName());
                  return 0;
               }
            }
            else  {
               Error("ReadVersion", "Class %s not known to file %s.",
                 cl->GetName(), ((TFile*)fParent)->GetName());
               version = 0;
            }
         }
      }
   }
   return version;
}

////////////////////////////////////////////////////////////////////////////////
/// Read class version from I/O buffer, when the caller knows for sure that
/// there is no checksum written/involved.
///
/// This routine can be used from custom streamers when it is known that the
/// class was always versioned (and thus never stored a checksum within the buffer).
/// This allows to disambiguate the case where the class used to have a version
/// number equal to zero and did not save a byte count and is now versioned.
///
/// When reading the version number being zero, without the byte count we have
/// no way to guess whether the class was version un-versioned or had previously
/// a version number equal to zero.

Version_t TBufferFile::ReadVersionNoCheckSum(UInt_t *startpos, UInt_t *bcnt)
{
   assert((!startpos && !bcnt) || (startpos && bcnt)); // both or none should be set

   Version_t version;

   if (startpos) {
      // before reading object save start position
      auto full_startpos = fBufCur - fBuffer;
      *startpos = full_startpos < kMaxCountPosition ? UInt_t(full_startpos) : kOverflowPosition;
      // TODO: Extend ReadVersionNoCheckSum to take the class pointer.
      if (bcnt)
         PushReadByteCount(fByteCountStack, (size_t)full_startpos, nullptr);
   }

   // read byte count (older files don't have byte count)
   // byte count is packed in two individual shorts, this to be
   // backward compatible with old files that have at this location
   // only a single short (i.e. the version)
   union {
      UInt_t     cnt;
      Version_t  vers[2];
   } v;
#ifdef R__BYTESWAP
   frombuf(this->fBufCur,&v.vers[1]);
   frombuf(this->fBufCur,&v.vers[0]);
#else
   frombuf(this->fBufCur,&v.vers[0]);
   frombuf(this->fBufCur,&v.vers[1]);
#endif

   // no bytecount, backup and read version
   if (!(v.cnt & kByteCountMask)) {
      fBufCur -= sizeof(UInt_t);
      v.cnt = 0;
   }
   if (bcnt) {
      if (!v.cnt) {
         // no byte count stored
         *bcnt = 0;
         fByteCountStack.pop_back();
      } else {
         *bcnt = (v.cnt & ~kByteCountMask);
         if (*bcnt == 0) {
            // The byte count was stored but is zero, this means the data
            // did not fit and thus we stored it in 'fByteCounts' instead.
            // Mark this case by setting startpos to kOverflowCount.
            *bcnt = kOverflowCount;
            if (startpos)
               *startpos = kOverflowPosition;
         }
      }
   }
   frombuf(this->fBufCur,&version);

   return version;
}

////////////////////////////////////////////////////////////////////////////////
/// Read class version from I/O buffer
///
/// To be used when streaming out member-wise streamed collection where we do not
/// care (not save) about the byte count and can safely ignore missing streamerInfo
/// (since they usually indicate empty collections).

Version_t TBufferFile::ReadVersionForMemberWise(const TClass *cl)
{
   Version_t version;

   // not interested in byte count
   frombuf(this->fBufCur,&version);

   if (version<=1) {
      if (version <= 0)  {
         if (cl) {
            if (cl->GetClassVersion() != 0) {
               UInt_t checksum = 0;
               frombuf(this->fBufCur,&checksum);
               TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
               if (vinfo) {
                  return vinfo->TStreamerInfo::GetClassVersion(); // Try to get inlining.
               } else {
                  // There are some cases (for example when the buffer was stored outside of
                  // a ROOT file) where we do not have a TStreamerInfo.  If the checksum is
                  // the one from the current class, we can still assume that we can read
                  // the data so let use it.
                  if (checksum==cl->GetCheckSum() || cl->MatchLegacyCheckSum(checksum)) {
                     version = cl->GetClassVersion();
                  } else {
                     // If we can not find the streamerInfo this means that
                     // we do not actually need it (the collection is always empty
                     // in this file), so no need to issue a warning.
                     return 0;
                  }
               }
            }
         } else { // of if (cl) {
            UInt_t checksum = 0;
            frombuf(this->fBufCur,&checksum);
         }
      }  else if (version == 1 && fParent && ((TFile*)fParent)->GetVersion()<40000 && cl && cl->GetClassVersion() != 0) {
         // We could have a file created using a Foreign class before
         // the introduction of the CheckSum.  We need to check
         if ((!cl->IsLoaded() || cl->IsForeign()) && Class_Has_StreamerInfo(cl) ) {

            const TList *list = ((TFile*)fParent)->GetStreamerInfoCache();
            const TStreamerInfo *local = list ? (TStreamerInfo*)list->FindObject(cl->GetName()) : 0;
            if ( local )  {
               UInt_t checksum = local->GetCheckSum();
               TStreamerInfo *vinfo = (TStreamerInfo*)cl->FindStreamerInfo(checksum);
               if (vinfo) {
                  version = vinfo->GetClassVersion();
               } else {
                  // If we can not find the streamerInfo this means that
                  // we do not actually need it (the collection is always empty
                  // in this file), so no need to issue a warning.
                  return 0;
               }
            }
            else  {
               Error("ReadVersion", "Class %s not known to file %s.",
                 cl->GetName(), ((TFile*)fParent)->GetName());
               version = 0;
            }
         }
      }
   }
   return version;
}

////////////////////////////////////////////////////////////////////////////////
/// Write class version to I/O buffer.

UInt_t TBufferFile::WriteVersion(const TClass *cl, Bool_t useBcnt)
{
   UInt_t cntpos = 0;
   if (useBcnt) {
      // reserve space for leading byte count
      cntpos = ReserveByteCount(cl);
   }

   Version_t version = cl->GetClassVersion();
   if (version<=1 && cl->IsForeign()) {
      *this << Version_t(0);
      *this << cl->GetCheckSum();
   } else {
      if (version > kMaxVersion) {
         Error("WriteVersion", "version number cannot be larger than %hd)",
               kMaxVersion);
         version = kMaxVersion;
      }
      *this <<version;
   }

   // return position where to store possible byte count
   return cntpos;
}

////////////////////////////////////////////////////////////////////////////////
/// Write class version to I/O buffer after setting the kStreamedMemberWise
/// bit in the version number.

UInt_t TBufferFile::WriteVersionMemberWise(const TClass *cl, Bool_t useBcnt)
{
   UInt_t cntpos = 0;
   if (useBcnt) {
      // reserve space for leading byte count
      cntpos = ReserveByteCount(cl);
   }

   Version_t version = cl->GetClassVersion();
   if (version<=1 && cl->IsForeign()) {
      Error("WriteVersionMemberWise", "Member-wise streaming of foreign collection not yet implemented!");
      *this << Version_t(0);
      *this << cl->GetCheckSum();
   } else {
      if (version > kMaxVersion) {
         Error("WriteVersionMemberWise", "version number cannot be larger than %hd)",
               kMaxVersion);
         version = kMaxVersion;
      }
      version |= kStreamedMemberWise;
      *this <<version;
   }

   // return position where to store possible byte count
   return cntpos;
}

////////////////////////////////////////////////////////////////////////////////
/// Stream an object given its C++ typeinfo information.

void TBufferFile::StreamObject(void *obj, const std::type_info &typeinfo, const TClass* onFileClass )
{
   TClass *cl = TClass::GetClass(typeinfo);
   if (cl) cl->Streamer(obj, *this, (TClass*)onFileClass );
   else Warning("StreamObject","No TClass for the type %s is available, the object was not read.", typeinfo.name());
}

////////////////////////////////////////////////////////////////////////////////
/// Stream an object given the name of its actual class.

void TBufferFile::StreamObject(void *obj, const char *className, const TClass* onFileClass)
{
   TClass *cl = TClass::GetClass(className);
   if (cl) cl->Streamer(obj, *this, (TClass*)onFileClass );
   else Warning("StreamObject","No TClass for the type %s is available, the object was not read.", className);
}

////////////////////////////////////////////////////////////////////////////////
/// Stream an object given a pointer to its actual class.

void TBufferFile::StreamObject(void *obj, const TClass *cl, const TClass* onFileClass )
{
   ((TClass*)cl)->Streamer(obj, *this, (TClass*)onFileClass );
}

////////////////////////////////////////////////////////////////////////////////
/// Stream an object inheriting from TObject using its streamer.

void TBufferFile::StreamObject(TObject *obj)
{
   obj->Streamer(*this);
}

////////////////////////////////////////////////////////////////////////////////
/// Check if offset is not too large (< kMaxMapCount) when writing.

void TBufferFile::CheckCount(ULong64_t offset)
{
   // FIXME:
   // We could continue to issue the error for cases where we don't want to
   // support storing more than 1GB in a single TBufferFile.
   const bool bufferLimitedToMaxMapCount = false;
   if (bufferLimitedToMaxMapCount && IsWriting()) {
      if (offset > kMaxRecordByteCount) { // We have kMaxMapCount == kMaxRecordByteCount
         Error("CheckCount", "buffer offset too large (larger than %d)", kMaxMapCount);
         // exception
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Check for object in the read map. If the object is 0 it still has to be
/// read. Try to read it from the buffer starting at location offset. If the
/// object is -1 then it really does not exist and we return 0. If the object
/// exists just return the offset.

ULong64_t TBufferFile::CheckObject(ULong64_t offset, const TClass *cl, Bool_t readClass)
{
   // in position 0 we always have the reference to the null object
   if (!offset) return offset;

   Longptr_t cli;

   if (readClass) {
      if ((cli = fMap->GetValue(offset)) == 0) {
         // No class found at this location in map. It might have been skipped
         // as part of a skipped object. Try to explicitly read the class.

         // save fBufCur and set to place specified by offset (-kMapOffset-sizeof(bytecount))
         char *bufsav = fBufCur;
         fBufCur = (char *)(fBuffer + offset-kMapOffset-sizeof(UInt_t));

         TClass *c = ReadClass(cl);
         if (c == (TClass*) -1) {
            // mark class as really not available
            fMap->Remove(offset);
            fMap->Add(offset, -1);
            offset = 0;
            if (cl)
               Warning("CheckObject", "reference to unavailable class %s,"
                       " pointers of this type will be 0", cl->GetName());
            else
               Warning("CheckObject", "reference to an unavailable class,"
                       " pointers of that type will be 0");
         }

         fBufCur = bufsav;

      } else if (cli == -1) {

         // class really does not exist
         return 0;
      }

   } else {

      if ((cli = fMap->GetValue(offset)) == 0) {
         // No object found at this location in map. It might have been skipped
         // as part of a skipped object. Try to explicitly read the object.

         // save fBufCur and set to place specified by offset (-kMapOffset)
         char *bufsav = fBufCur;
         fBufCur = (char *)(fBuffer + offset-kMapOffset);

         TObject *obj = ReadObject(cl);
         if (!obj) {
            // mark object as really not available
            fMap->Remove(offset);
            fMap->Add(offset, -1);
            Warning("CheckObject", "reference to object of unavailable class %s, offset=%llu"
                    " pointer will be 0", cl ? cl->GetName() : "TObject", offset);
            offset = 0;
         }

         fBufCur = bufsav;

      } else if (cli == -1) {

         // object really does not exist
         return 0;
      }

   }

   return offset;
}

////////////////////////////////////////////////////////////////////////////////
/// Reserve space for a leading byte count and return the position where to
/// store the byte count value.
///
/// \param[in] cl The class for which we are reserving the byte count, used for error reporting.
/// \return The position (cntpos) where the byte count should be stored later,
///         or kOverflowPosition if the position exceeds kMaxCountPosition

UInt_t TBufferFile::ReserveByteCount(const TClass *cl)
{
   // reserve space for leading byte count
   size_t full_cntpos = fBufCur - fBuffer;
   fByteCountStack.push_back({full_cntpos, cl, nullptr});
   *this << (UInt_t)kByteCountMask; // placeholder for byte count
   return static_cast<UInt_t>(full_cntpos <= kMaxCountPosition ? full_cntpos : kOverflowPosition);
}

////////////////////////////////////////////////////////////////////////////////
/// Read max bytes from the I/O buffer into buf. The function returns
/// the actual number of bytes read.

Long64_t TBufferFile::ReadBuf(void *buf, Long64_t max)
{
   R__ASSERT(IsReading());

   if (max == 0) return 0;

   Long64_t n = std::min(max, (Long64_t)(fBufMax - fBufCur));

   memcpy(buf, fBufCur, n);
   fBufCur += n;

   return n;
}

////////////////////////////////////////////////////////////////////////////////
/// Write max bytes from buf into the I/O buffer.

void TBufferFile::WriteBuf(const void *buf, Long64_t max)
{
   R__ASSERT(IsWriting());

   if (max == 0) return;

   if (fBufCur + max > fBufMax) AutoExpand(fBufSize+max); // a more precise request would be: fBufSize + max - (fBufMax - fBufCur)

   memcpy(fBufCur, buf, max);
   fBufCur += max;
}

////////////////////////////////////////////////////////////////////////////////
/// Read string from I/O buffer. String is read till 0 character is
/// found or till max-1 characters are read (i.e. string s has max
/// bytes allocated). If max = -1 no check on number of character is
/// made, reading continues till 0 character is found or MaxInt-1 chars are read.

char *TBufferFile::ReadString(char *s, Long64_t max)
{
   R__ASSERT(IsReading());
   R__ASSERT(max <= kMaxInt);
   char  ch;
   Long64_t nr = 0;

   if (max == -1) max = kMaxInt;

   while (nr < max-1) {

      *this >> ch;

      // stop when 0 read
      if (ch == 0) break;

      s[nr++] = ch;
   }

   s[nr] = 0;
   return s;
}

////////////////////////////////////////////////////////////////////////////////
/// Write string to I/O buffer. Writes string upto and including the
/// terminating 0.

void TBufferFile::WriteString(const char *s)
{
   WriteBuf(s, (strlen(s)+1)*sizeof(char));
}

////////////////////////////////////////////////////////////////////////////////
/// Read emulated class.

Int_t TBufferFile::ReadClassEmulated(const TClass *cl, void *object, const TClass *onFileClass)
{
   UInt_t start,count;
   //We assume that the class was written with a standard streamer
   //We attempt to recover if a version count was not written
   Version_t v = ReadVersion(&start,&count);

   TStreamerInfo *sinfo = nullptr;
   if (onFileClass) {
      sinfo = (TStreamerInfo *)cl->GetConversionStreamerInfo(onFileClass, v);
      if (!sinfo)
         return 0;
   }
   if (!sinfo)
      sinfo = (TStreamerInfo*)cl->GetStreamerInfo(v);

   if (count) {
      ApplySequence(*(sinfo->GetReadObjectWiseActions()), object);
      if (sinfo->IsRecovered()) count=0;
      CheckByteCount(start,count,cl);
   } else {
      SetBufferOffset(start);
      ApplySequence(*(sinfo->GetReadObjectWiseActions()), object);
   }
   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Deserialize information from a buffer into an object.
///
/// Note: This function is called by the xxx::Streamer() functions in
/// rootcling-generated dictionaries.
/// This function assumes that the class version and the byte count
/// information have been read.
///
/// \param[in] cl pointer to the local TClass
/// \param[out] pointer void pointer to object
/// \param[in] version The version number of the class
/// \param[in] start   The starting position in the buffer b
/// \param[in] count   The number of bytes for this object in the buffer
/// \param[in] onFileClass pointer to TClass object on file
///

Int_t TBufferFile::ReadClassBuffer(const TClass *cl, void *pointer, Int_t version, UInt_t start, UInt_t count, const TClass *onFileClass)
{

   //---------------------------------------------------------------------------
   // The ondisk class has been specified so get foreign streamer info
   /////////////////////////////////////////////////////////////////////////////

   TStreamerInfo *sinfo = nullptr;
   if( onFileClass ) {
      sinfo = (TStreamerInfo*)cl->GetConversionStreamerInfo( onFileClass, version );
      if( !sinfo ) {
         Error("ReadClassBuffer",
               "Could not find the right streamer info to convert %s version %d into a %s, object skipped at offset %zu",
               onFileClass->GetName(), version, cl->GetName(), Length64() );
         CheckByteCount(start, count, onFileClass);
         return 0;
      }
   }
   //---------------------------------------------------------------------------
   // Get local streamer info
   /////////////////////////////////////////////////////////////////////////////
   /// The StreamerInfo should exist at this point.

   else {
      R__READ_LOCKGUARD(ROOT::gCoreMutex);
      auto infos = cl->GetStreamerInfos();
      auto ninfos = infos->GetSize();
      if (version < -1 || version >= ninfos) {
         Error("ReadClassBuffer", "class: %s, attempting to access a wrong version: %d, object skipped at offset %zu",
               cl->GetName(), version, Length64() );
         CheckByteCount(start, count, cl);
         return 0;
      }
      sinfo = (TStreamerInfo*)infos->At(version);
      if (sinfo == nullptr) {
         // Unless the data is coming via a socket connection from with schema evolution
         // (tracking) was not enabled.  So let's create the StreamerInfo if it is the
         // one for the current version, otherwise let's complain ...
         // We could also get here if there old class version was '1' and the new class version is higher than 1
         // AND the checksum is the same.
         R__WRITE_LOCKGUARD(ROOT::gCoreMutex);
         // check if another thread took care of this already
         sinfo = (TStreamerInfo*)cl->GetStreamerInfos()->At(version);
         if (sinfo == nullptr) {
            if ( version == cl->GetClassVersion() || version == 1 ) {
               const_cast<TClass*>(cl)->BuildRealData(pointer);
               // This creation is alright since we just checked within the
               // current 'locked' section.
               sinfo = new TStreamerInfo(const_cast<TClass*>(cl));
               const_cast<TClass*>(cl)->RegisterStreamerInfo(sinfo);
               if (gDebug > 0) Info("ReadClassBuffer", "Creating StreamerInfo for class: %s, version: %d", cl->GetName(), version);
               sinfo->Build();
            } else if (version==0) {
               // When the object was written the class was version zero, so
               // there is no StreamerInfo to be found.
               // Check that the buffer position corresponds to the byte count.
               CheckByteCount(start, count, cl);
               return 0;
            } else {
               Error("ReadClassBuffer", "Could not find the StreamerInfo for version %d of the class %s, object skipped at offset %zu",
                     version, cl->GetName(), Length64() );
               CheckByteCount(start, count, cl);
               return 0;
            }
         }
      } else if (!sinfo->IsCompiled()) {  // Note this read is protected by the above lock.
         // Streamer info has not been compiled, but exists.
         // Therefore it was read in from a file and we have to do schema evolution.
         R__WRITE_LOCKGUARD(ROOT::gCoreMutex);
         // check if another thread took care of this already
         if (!sinfo->IsCompiled()) {
            const_cast<TClass*>(cl)->BuildRealData(pointer);
            sinfo->BuildOld();
         }
      }
   }

   // Deserialize the object.
   ApplySequence(*(sinfo->GetReadObjectWiseActions()), (char*)pointer);
   if (sinfo->IsRecovered()) count=0;

   // Check that the buffer position corresponds to the byte count.
   CheckByteCount(start, count, cl);
   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Deserialize information from a buffer into an object.
///
/// Note: This function is called by the xxx::Streamer()
/// functions in rootcling-generated dictionaries.
///

Int_t TBufferFile::ReadClassBuffer(const TClass *cl, void *pointer, const TClass *onFileClass)
{
   // Read the class version from the buffer.
   UInt_t R__s = 0; // Start of object.
   UInt_t R__c = 0; // Count of bytes.
   Version_t version;

   if( onFileClass )
      version = ReadVersion(&R__s, &R__c, onFileClass);
   else
      version = ReadVersion(&R__s, &R__c, cl);

   size_t current = fByteCountStack.size();
   Bool_t v2file = kFALSE;
   TFile *file = (TFile*)GetParent();
   if (file && file->GetVersion() < 30000) {
      version = -1; //This is old file
      v2file = kTRUE;
   }

   //---------------------------------------------------------------------------
   // The ondisk class has been specified so get foreign streamer info
   /////////////////////////////////////////////////////////////////////////////

   TStreamerInfo *sinfo = nullptr;
   if( onFileClass ) {
      sinfo = (TStreamerInfo*)cl->GetConversionStreamerInfo( onFileClass, version );
      if( !sinfo ) {
         Error("ReadClassBuffer",
               "Could not find the right streamer info to convert %s version %d into a %s, object skipped at offset %zu",
               onFileClass->GetName(), version, cl->GetName(), Length64() );
         --current;
         CheckByteCount(R__s, R__c, onFileClass);
         return 0;
      }
   }
   //---------------------------------------------------------------------------
   // Get local streamer info
   /////////////////////////////////////////////////////////////////////////////
   /// The StreamerInfo should exist at this point.

   else {
      TStreamerInfo *guess = (TStreamerInfo*)cl->GetLastReadInfo();
      if (guess && guess->GetClassVersion() == version) {
         sinfo = guess;
      } else {
         // The last one is not the one we are looking for.
         {
            R__LOCKGUARD(gInterpreterMutex);

            const TObjArray *infos = cl->GetStreamerInfos();
            Int_t infocapacity = infos->Capacity();
            if (infocapacity) {
               if (version < -1 || version >= infocapacity) {
                  Error("ReadClassBuffer","class: %s, attempting to access a wrong version: %d, object skipped at offset %zu",
                        cl->GetName(), version, Length64());
                  --current;
                  CheckByteCount(R__s, R__c, cl);
                  return 0;
               }
               sinfo = (TStreamerInfo*) infos->UncheckedAt(version);
               if (sinfo) {
                  if (!sinfo->IsCompiled())
                  {
                     // Streamer info has not been compiled, but exists.
                     // Therefore it was read in from a file and we have to do schema evolution?
                     R__LOCKGUARD(gInterpreterMutex);
                     const_cast<TClass*>(cl)->BuildRealData(pointer);
                     sinfo->BuildOld();
                  }
                  // If the compilation succeeded, remember this StreamerInfo.
                  // const_cast okay because of the lock on gInterpreterMutex.
                  if (sinfo->IsCompiled()) const_cast<TClass*>(cl)->SetLastReadInfo(sinfo);
               }
            }
         }

         if (sinfo == nullptr) {
            // Unless the data is coming via a socket connection from with schema evolution
            // (tracking) was not enabled.  So let's create the StreamerInfo if it is the
            // one for the current version, otherwise let's complain ...
            // We could also get here when reading a file prior to the introduction of StreamerInfo.
            // We could also get here if the old class version was '1' and the new class version is higher than 1
            // We could also get here if the stored-in-file class version was '3' and the current-in-memory class version is not defined
            // AND the checksum is the same.
            if (v2file || version == cl->GetClassVersion() || version == 1 || (version > 0 && cl->GetClassVersion() == -1) ) {
               R__LOCKGUARD(gInterpreterMutex);

               // We need to check if another thread did not get here first
               // and did the StreamerInfo creation already.
               auto infos = cl->GetStreamerInfos();
               auto ninfos = infos->GetSize();
               if (!(version < -1 || version >= ninfos)) {
                  sinfo = (TStreamerInfo *) infos->At(version);
               }
               if (!sinfo) {
                  const_cast<TClass *>(cl)->BuildRealData(pointer);
                  sinfo = new TStreamerInfo(const_cast<TClass *>(cl));
                  sinfo->SetClassVersion(version);
                  const_cast<TClass *>(cl)->RegisterStreamerInfo(sinfo);
                  if (gDebug > 0)
                     Info("ReadClassBuffer", "Creating StreamerInfo for class: %s, version: %d",
                           cl->GetName(), version);
                  if (v2file) {
                     sinfo->Build();             // Get the elements.
                     sinfo->Clear("build");      // Undo compilation.
                     sinfo->BuildEmulated(file); // Fix the types and redo compilation.
                  } else {
                     sinfo->Build();
                  }
               }
            } else if (version==0) {
               // When the object was written the class was version zero, so
               // there is no StreamerInfo to be found.
               // Check that the buffer position corresponds to the byte count.
               --current;
               CheckByteCount(R__s, R__c, cl);
               return 0;
            } else {
               Error( "ReadClassBuffer", "Could not find the StreamerInfo for version %d of the class %s, object skipped at offset %zu",
                     version, cl->GetName(), Length64() );
               --current;
               CheckByteCount(R__s, R__c, cl);
               return 0;
            }
         }
      }
   }

   //deserialize the object
   ApplySequence(*(sinfo->GetReadObjectWiseActions()), (char*)pointer );
   if (sinfo->TStreamerInfo::IsRecovered()) R__c=0; // 'TStreamerInfo::' avoids going via a virtual function.

   if (current != fByteCountStack.size())
      Fatal("ReadClassBuffer", "We are out of sync at level %zu vs %zu for %s", current, fByteCountStack.size(), cl->GetName());
   --current;
   // Check that the buffer position corresponds to the byte count.
   CheckByteCount(R__s, R__c, cl);

   if (gDebug > 2) Info("ReadClassBuffer", "For class: %s has read %d bytes", cl->GetName(), R__c);

   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Function called by the Streamer functions to serialize object at p
/// to buffer b. The optional argument info may be specified to give an
/// alternative StreamerInfo instead of using the default StreamerInfo
/// automatically built from the class definition.
/// For more information, see class TStreamerInfo.

Int_t TBufferFile::WriteClassBuffer(const TClass *cl, void *pointer)
{
   //build the StreamerInfo if first time for the class
   TStreamerInfo *sinfo = (TStreamerInfo*)const_cast<TClass*>(cl)->GetCurrentStreamerInfo();
   if (sinfo == nullptr) {
      //Have to be sure between the check and the taking of the lock if the current streamer has changed
      R__LOCKGUARD(gInterpreterMutex);
      sinfo = (TStreamerInfo*)const_cast<TClass*>(cl)->GetCurrentStreamerInfo();
      if (sinfo == nullptr)
         sinfo = (TStreamerInfo*)const_cast<TClass*>(cl)->GetStreamerInfo();
      if (sinfo == nullptr) {
         const_cast<TClass*>(cl)->BuildRealData(pointer);
         sinfo = new TStreamerInfo(const_cast<TClass*>(cl));
         const_cast<TClass*>(cl)->SetCurrentStreamerInfo(sinfo);
         const_cast<TClass*>(cl)->RegisterStreamerInfo(sinfo);
         if (gDebug > 0) Info("WritedClassBuffer", "Creating StreamerInfo for class: %s, version: %d",cl->GetName(),cl->GetClassVersion());
         sinfo->Build();
      }
   } else if (!sinfo->IsCompiled()) {
      R__LOCKGUARD(gInterpreterMutex);
      // Redo the test in case we have been victim of a data race on fIsCompiled.
      if (!sinfo->IsCompiled()) {
         const_cast<TClass*>(cl)->BuildRealData(pointer);
         sinfo->BuildOld();
      }
   }

   //write the class version number and reserve space for the byte count
   UInt_t R__c = WriteVersion(cl, kTRUE);

   //NOTE: In the future Philippe wants this to happen via a custom action
   TagStreamerInfo(sinfo);
   ApplySequence(*(sinfo->GetWriteObjectWiseActions()), (char*)pointer);

   //write the byte count at the start of the buffer
   SetByteCount(R__c, kTRUE);

   if (gDebug > 2) Info("WritedClassBuffer", "For class: %s version %d has written %d bytes",cl->GetName(),cl->GetClassVersion(),UInt_t(fBufCur - fBuffer) - R__c - (UInt_t)sizeof(UInt_t));
   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Read one collection of objects from the buffer using the StreamerInfoLoopAction.
/// The collection needs to be a split TClonesArray or a split vector of pointers.

Int_t TBufferFile::ApplySequence(const TStreamerInfoActions::TActionSequence &sequence, void *obj)
{
   if (gDebug) {
      //loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         auto current = fByteCountStack.size();
         (*iter).PrintDebug(*this,obj);
         (*iter)(*this,obj);
         if (current != fByteCountStack.size())
            Fatal("ApplySequence", "We are out of sync starting at level %zu vs %zu", current, fByteCountStack.size());
      }

   } else {
      //loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         auto current = fByteCountStack.size();
         (*iter)(*this,obj);
         if (current != fByteCountStack.size())
            Fatal("ApplySequence", "ByteCountStack is out of sync starting at level %zu vs %zu", current, fByteCountStack.size());
      }
   }

   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Read one collection of objects from the buffer using the StreamerInfoLoopAction.
/// The collection needs to be a split TClonesArray or a split vector of pointers.

Int_t TBufferFile::ApplySequenceVecPtr(const TStreamerInfoActions::TActionSequence &sequence, void *start_collection, void *end_collection)
{
   if (gDebug) {
      //loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         if (!start_collection || start_collection == end_collection)
            (*iter).PrintDebug(*this, nullptr);  // Warning: This limits us to TClonesArray and vector of pointers.
         else
            (*iter).PrintDebug(*this, *(char**)start_collection);  // Warning: This limits us to TClonesArray and vector of pointers.
         (*iter)(*this, start_collection, end_collection);
      }

   } else {
      //loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         (*iter)(*this,start_collection,end_collection);
      }
   }

   return 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Read one collection of objects from the buffer using the StreamerInfoLoopAction.

Int_t TBufferFile::ApplySequence(const TStreamerInfoActions::TActionSequence &sequence, void *start_collection, void *end_collection)
{
   TStreamerInfoActions::TLoopConfiguration *loopconfig = sequence.fLoopConfig.get();
   if (gDebug) {

      // Get the address of the first item for the PrintDebug.
      // (Performance is not essential here since we are going to print to
      // the screen anyway).
      void *arr0 = start_collection ? loopconfig->GetFirstAddress(start_collection,end_collection) : 0;
      // loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         (*iter).PrintDebug(*this,arr0);
         (*iter)(*this,start_collection,end_collection,loopconfig);
      }

   } else {
      //loop on all active members
      TStreamerInfoActions::ActionContainer_t::const_iterator end = sequence.fActions.end();
      for(TStreamerInfoActions::ActionContainer_t::const_iterator iter = sequence.fActions.begin();
          iter != end;
          ++iter) {
         (*iter)(*this,start_collection,end_collection,loopconfig);
      }
   }

   return 0;
}
