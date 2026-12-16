#include "gtest/gtest.h"

#include "ROOT/TestSupport.hxx"

#include "TBufferFile.h"
#include "TMemFile.h"
#include "TClass.h"
#include "TInterpreter.h"
#include "TKey.h"
#include "TNamed.h"
#include "TStreamerElement.h"
#include "TVirtualStreamerInfo.h"
#include <type_traits>
#include <utility>
#include <vector>
#include <iostream>

// Tests ROOT-8367
TEST(TBufferFile, ROOT_8367)
{
   std::vector<int> v{1, 2, 3, 4, 5, 6, 7};

   TClass *cl1 = TClass::GetClass("vector<int>");
   TClass *cl2 = TClass::GetClass("vector<float>");

   TBufferFile *m_buff = new TBufferFile(TBuffer::kWrite);
   m_buff->WriteObjectAny(&v, cl1);
   m_buff->SetReadMode();
   m_buff->Reset();
   void *obj = m_buff->ReadObjectAny(cl2);
   std::vector<float> &v2 = *reinterpret_cast<std::vector<float> *>(obj);
   EXPECT_FLOAT_EQ(v2[0], 1.);
   EXPECT_FLOAT_EQ(v2[1], 2.);
   EXPECT_FLOAT_EQ(v2[2], 3.);
   EXPECT_FLOAT_EQ(v2[5], 6.);
   EXPECT_FLOAT_EQ(v2[6], 7.);
   EXPECT_EQ(v2.size(), 7);
}

// https://github.com/root-project/root/issues/19371
#define MYSTRUCT0 struct MyS0 { static constexpr short Class_Version() { return 0; } };
#define MYSTRUCT1 struct MyS1 { static constexpr short Class_Version() { return 1; } };
MYSTRUCT0
MYSTRUCT1
#define TO_LITERAL(string) _QUOTE_(string)
TEST(TBufferFile, ForeignZeroVersionClass)
{
   gInterpreter->Declare(TO_LITERAL(MYSTRUCT0));
   gInterpreter->Declare(TO_LITERAL(MYSTRUCT1));
   MyS0 s0;
   MyS1 s1;
   TMemFile f("mem19371.root", "RECREATE");
   f.WriteObject(&s0, "s0");
   f.WriteObject(&s1, "s1");
   EXPECT_NE(f.Get<MyS0>("s0"), nullptr); // Before the fix, even if return was already not nullptr, this line was raising an Error thus test would fail with unexpected diagnostic
   EXPECT_NE(f.Get<MyS1>("s1"), nullptr);
   EXPECT_EQ(f.GetKey("s0")->GetObjlen(), 10);
}

// Arrays with up to 2^31-1 elements keep the historical on-file layout: a 32-bit count followed by the data.
TEST(TBufferFile, ArrayLengthSmall)
{
   const Int_t data[3] = {1, 2, 3};
   TBufferFile wbuf(TBuffer::kWrite);
   wbuf.WriteArray(data, 3);
   EXPECT_EQ(wbuf.Length64(), static_cast<Int_t>(sizeof(Int_t) + sizeof(data)));

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   Int_t count = 0;
   rbuf >> count;
   EXPECT_EQ(count, 3);

   rbuf.SetBufferOffset(0);
   Int_t *out = nullptr;
   EXPECT_EQ(rbuf.ReadArray(out), 3);
   ASSERT_NE(out, nullptr);
   EXPECT_EQ(out[0], 1);
   EXPECT_EQ(out[1], 2);
   EXPECT_EQ(out[2], 3);
   delete[] out;
}

// A negative count is written as 0 so that it can not be mistaken for the 64-bit count encoding.
TEST(TBufferFile, ArrayLengthNegative)
{
   const Int_t data[1] = {1};
   TBufferFile wbuf(TBuffer::kWrite);
   wbuf.WriteArray(data, -5);
   EXPECT_EQ(wbuf.Length64(), static_cast<Int_t>(sizeof(Int_t)));

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   Int_t count = -1;
   rbuf >> count;
   EXPECT_EQ(count, 0);
}

// Counts are read using the 64-bit encoding: an Int_t with the high bit set carrying bits 32-62 followed by
// a UInt_t carrying the low 32 bits.
TEST(TBufferFile, ArrayLength64BitEncoding)
{
   TBufferFile wbuf(TBuffer::kWrite);
   wbuf.WriteInt(static_cast<Int_t>(0x80000000u));
   wbuf.WriteUInt(3);
   const Char_t data[3] = {'a', 'b', 'c'};
   wbuf.WriteFastArray(data, 3);

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   Char_t *out = nullptr;
   EXPECT_EQ(rbuf.ReadArray(out), 3);
   ASSERT_NE(out, nullptr);
   EXPECT_EQ(out[0], 'a');
   EXPECT_EQ(out[1], 'b');
   EXPECT_EQ(out[2], 'c');
   EXPECT_EQ(rbuf.Length64(), wbuf.Length64());
   delete[] out;
}

// A corrupt 64-bit count whose byte length wraps around must not be accepted.
// On 32-bit systems, size_t casts of a corrupt 64-bit count and its byte length can wrap around.
TEST(TBufferFile, ArrayLength64BitOverflow)
{
   TBufferFile wbuf(TBuffer::kWrite);
   // count = 2^32 + 1; on 32-bit systems the size_t casts become 1 and 8 bytes, respectively.
   wbuf.WriteInt(static_cast<Int_t>(0x80000001u));
   wbuf.WriteUInt(1);
   wbuf.WriteDouble(1.);

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   Double_t *out = nullptr;
   EXPECT_EQ(rbuf.ReadArray(out), 0);
   EXPECT_EQ(out, nullptr);
   delete[] out;
}

// A count that fits in the rest of the buffer as a number of elements, but not as a number of bytes, must not
// be accepted, whether or not the byte length of the collection can be represented.
TEST(TBufferFile, ArrayLengthTruncatedBuffer)
{
   {
      TBufferFile wbuf(TBuffer::kWrite);
      wbuf.WriteInt(3);
      wbuf.WriteDouble(1.);
      wbuf.WriteDouble(2.);

      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      Double_t   *out = nullptr;
      EXPECT_EQ(rbuf.ReadArray(out), 0);
      EXPECT_EQ(out, nullptr);
      delete[] out;
   }
   {
      TBufferFile wbuf(TBuffer::kWrite);
      // count = 0x5555555555555556; three times the count is 2 modulo 2^64.
      wbuf.WriteInt(static_cast<Int_t>(0xD5555555u));
      wbuf.WriteUInt(0x55555556u);
      wbuf.WriteFloat(1.f);

      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      Float_t    *out = nullptr;
      EXPECT_EQ(rbuf.ReadArrayFloat16(out), 0);
      EXPECT_EQ(out, nullptr);
      delete[] out;
   }
}

// Float16_t and Double32_t elements take 3 or 4 bytes in the buffer depending on the encoding. A buffer that
// holds 3 bytes per element must not be accepted when the encoding needs 4 bytes per element.
TEST(TBufferFile, ArrayLengthTruncatedFloat16Double32)
{
   constexpr Long64_t n       = 4;
   const Double_t     data[n] = {1., 2., 3., 4.};
   TStreamerBasicType float16WithRange("f", "[0,10,20]", 0, TVirtualStreamerInfo::kFloat16, "Float16_t");
   TStreamerBasicType double32WithRange("d", "[0,10,20]", 0, TVirtualStreamerInfo::kDouble32, "Double32_t");
   ASSERT_NE(float16WithRange.GetFactor(), 0.);
   ASSERT_NE(double32WithRange.GetFactor(), 0.);

   // The underlying array holds the 4 elements, but the buffer is told about only 3 bytes per element.
   TBufferFile wbuf(TBuffer::kWrite);
   wbuf.WriteFastArrayDouble32(data, n);
   ASSERT_EQ(wbuf.Length64(), 4 * n);
   const Int_t truncated = 3 * n;

#define EXPECT_NOT_READ(Type, call)                                       \
   {                                                                      \
      TBufferFile rbuf(TBuffer::kRead, truncated, wbuf.Buffer(), kFALSE); \
      Type        out[n] = {-1, -1, -1, -1};                              \
      rbuf.call;                                                          \
      EXPECT_EQ(rbuf.Length64(), 0) << #call;                             \
      for (Long64_t i = 0; i < n; ++i)                                    \
         EXPECT_EQ(out[i], -1) << #call;                                  \
   }

   EXPECT_NOT_READ(Float_t, ReadFastArrayWithFactor(out, n, 1., 0.));
   EXPECT_NOT_READ(Float_t, ReadFastArrayFloat16(out, n, &float16WithRange));
   EXPECT_NOT_READ(Double_t, ReadFastArrayWithFactor(out, n, 1., 0.));
   EXPECT_NOT_READ(Double_t, ReadFastArrayWithNbits(out, n, 0));
   EXPECT_NOT_READ(Double_t, ReadFastArrayDouble32(out, n));
   EXPECT_NOT_READ(Double_t, ReadFastArrayDouble32(out, n, &double32WithRange));

#undef EXPECT_NOT_READ

   // The encodings using 3 bytes per element are still read.
   {
      TBufferFile rbuf(TBuffer::kRead, truncated, wbuf.Buffer(), kFALSE);
      Float_t     out[n];
      rbuf.ReadFastArrayFloat16(out, n);
      EXPECT_EQ(rbuf.Length64(), truncated);
   }
   {
      TBufferFile rbuf(TBuffer::kRead, truncated, wbuf.Buffer(), kFALSE);
      Double_t    out[n];
      rbuf.ReadFastArrayWithNbits(out, n, 12);
      EXPECT_EQ(rbuf.Length64(), truncated);
   }

   // And so is a complete buffer.
   {
      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      Double_t    out[n] = {-1., -1., -1., -1.};
      rbuf.ReadFastArrayDouble32(out, n);
      EXPECT_EQ(rbuf.Length64(), wbuf.Length64());
      for (Long64_t i = 0; i < n; ++i)
         EXPECT_EQ(out[i], data[i]);
   }

   // The functions allocating the array must apply the same limit.
   {
      TBufferFile wbufWithCount(TBuffer::kWrite);
      wbufWithCount.WriteArrayDouble32(data, n);
      ASSERT_EQ(wbufWithCount.Length64(), static_cast<Int_t>(sizeof(Int_t)) + 4 * n);

      TBufferFile rbuf(TBuffer::kRead, sizeof(Int_t) + truncated, wbufWithCount.Buffer(), kFALSE);
      Double_t   *out = nullptr;
      EXPECT_EQ(rbuf.ReadArrayDouble32(out), 0);
      EXPECT_EQ(out, nullptr);
      delete[] out;

      rbuf.SetBufferOffset(0);
      Double_t outStatic[n] = {-1., -1., -1., -1.};
      EXPECT_EQ(rbuf.ReadStaticArrayDouble32(outStatic), 0);
      EXPECT_EQ(outStatic[0], -1.);
   }
}

// String lengths larger than 254 are written as 255 followed by an Int_t; strings shorter than 2^31 characters keep
// that format.
TEST(TBufferFile, StringLength32BitEncoding)
{
   const std::string str(300, 'x');
   TBufferFile       wbuf(TBuffer::kWrite);
   wbuf.WriteStdString(&str);
   wbuf.WriteCharStar(const_cast<char *>(str.c_str()));
   wbuf.WriteTString(TString(str.c_str()));

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   UChar_t     nwh;
   Int_t       nbig;
   rbuf >> nwh >> nbig;
   EXPECT_EQ(nwh, 255);
   EXPECT_EQ(nbig, 300);
   rbuf.SetBufferOffset(rbuf.Length64() + nbig);
   rbuf >> nbig;
   EXPECT_EQ(nbig, 300);
   rbuf.SetBufferOffset(rbuf.Length64() + nbig);
   rbuf >> nwh >> nbig;
   EXPECT_EQ(nwh, 255);
   EXPECT_EQ(nbig, 300);

   rbuf.SetBufferOffset(0);
   std::string outStr;
   char       *outCharStar = nullptr;
   TString     outTString;
   rbuf.ReadStdString(&outStr);
   rbuf.ReadCharStar(outCharStar);
   rbuf.ReadTString(outTString);
   EXPECT_EQ(outStr, str);
   ASSERT_NE(outCharStar, nullptr);
   EXPECT_EQ(std::string(outCharStar), str);
   EXPECT_EQ(std::string(outTString.Data()), str);
   EXPECT_EQ(rbuf.Length64(), wbuf.Length64());
   delete[] outCharStar;
}

// String lengths are read using the 64-bit encoding of collection sizes.
TEST(TBufferFile, StringLength64BitEncoding)
{
   TBufferFile wbuf(TBuffer::kWrite);
   auto        writeLength = [&wbuf]() {
      wbuf.WriteInt(static_cast<Int_t>(0x80000000u));
      wbuf.WriteUInt(3);
      wbuf.WriteFastArray("abc", 3);
   };
   wbuf.WriteUChar(255);
   writeLength();
   writeLength();
   wbuf.WriteUChar(255);
   writeLength();

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   std::string outStr;
   char       *outCharStar = nullptr;
   TString     outTString;
   rbuf.ReadStdString(&outStr);
   rbuf.ReadCharStar(outCharStar);
   rbuf.ReadTString(outTString);
   EXPECT_EQ(outStr, "abc");
   ASSERT_NE(outCharStar, nullptr);
   EXPECT_STREQ(outCharStar, "abc");
   EXPECT_EQ(outTString, "abc");
   EXPECT_EQ(rbuf.Length64(), wbuf.Length64());
   delete[] outCharStar;
}

// String lengths that do not fit in the buffer, or in a TString, must not be accepted.
TEST(TBufferFile, StringLengthTooLarge)
{
   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kError, "TBufferFile::ReadStdString", "does not fit in the remaining buffer",
                      /*matchFullMessage*/ false);
   diags.requiredDiag(kError, "TBufferFile::ReadCharStar", "does not fit in the remaining buffer",
                      /*matchFullMessage*/ false);
   diags.requiredDiag(kError, "TBufferFile::ReadTString", "larger than the maximum TString size",
                      /*matchFullMessage*/ false);
   diags.requiredDiag(kError, "TString::ReadBuffer", "larger than the maximum TString size",
                      /*matchFullMessage*/ false);

   TBufferFile wbuf(TBuffer::kWrite);
   // length = 2^32 + 3
   wbuf.WriteUChar(255);
   wbuf.WriteInt(static_cast<Int_t>(0x80000001u));
   wbuf.WriteUInt(3);
   wbuf.WriteFastArray("abc", 3);
   {
      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      std::string outStr = "old";
      rbuf.ReadStdString(&outStr);
      EXPECT_TRUE(outStr.empty());
   }
   {
      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      rbuf.SetBufferOffset(1);
      char *outCharStar = nullptr;
      rbuf.ReadCharStar(outCharStar);
      EXPECT_EQ(outCharStar, nullptr);
   }
   {
      TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
      TString     outTString = "old";
      rbuf.ReadTString(outTString);
      EXPECT_TRUE(outTString.IsNull());
   }
   {
      char   *buffer     = wbuf.Buffer();
      TString outTString = "old";
      EXPECT_EQ(outTString.ReadBuffer(buffer, wbuf.Length64()), 0u);
      EXPECT_TRUE(outTString.IsNull());
   }
}

namespace {
// Byte counts managed by hand (not registered on the byte count stack) are
// still supported for buffers below 4GB, but warn once.
void AllowUnregisteredByteCountWarnings(ROOT::TestSupport::CheckDiagsRAII &diags)
{
   diags.optionalDiag(kWarning, "TBufferFile::SetByteCount", "was not registered", /*matchFullMessage*/ false);
   diags.optionalDiag(kWarning, "TBufferFile::CheckByteCount", "was not registered", /*matchFullMessage*/ false);
}
} // namespace

// Legacy streamer reserving the byte count by hand, nested in a registered one.
TEST(TBufferFile, UnregisteredByteCountWrite)
{
   ROOT::TestSupport::CheckDiagsRAII diags;
   AllowUnregisteredByteCountWarnings(diags);

   TBufferFile wbuf(TBuffer::kWrite);
   UInt_t      outer = wbuf.WriteVersion(TNamed::Class(), kTRUE);
   {
      UInt_t inner = wbuf.Length64();
      wbuf.SetBufferOffset(inner + sizeof(UInt_t));
      wbuf << Version_t(1);
      wbuf << Int_t(42);
      wbuf.SetByteCount(inner, kTRUE);
   }
   wbuf << Int_t(43);
   wbuf.SetByteCount(outer, kTRUE);

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   UInt_t      s1, c1, s2, c2;
   Int_t       i1 = 0, i2 = 0;
   rbuf.ReadVersion(&s1, &c1, TNamed::Class());
   EXPECT_EQ(rbuf.ReadVersion(&s2, &c2), 1);
   rbuf >> i1;
   EXPECT_EQ(rbuf.CheckByteCount(s2, c2, (const char *)nullptr), 0);
   rbuf >> i2;
   EXPECT_EQ(rbuf.CheckByteCount(s1, c1, TNamed::Class()), 0);
   EXPECT_EQ(i1, 42);
   EXPECT_EQ(i2, 43);
}

// Legacy streamer decoding the byte count by hand before calling ReadClassBuffer.
TEST(TBufferFile, UnregisteredByteCountRead)
{
   ROOT::TestSupport::CheckDiagsRAII diags;
   AllowUnregisteredByteCountWarnings(diags);

   TNamed      n("name", "title");
   TBufferFile wbuf(TBuffer::kWrite);
   n.Streamer(wbuf);

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   UInt_t      start = rbuf.Length64();
   UInt_t      cnt;
   Version_t   v;
   rbuf >> cnt;
   rbuf >> v;
   TNamed r;
   static_cast<TBuffer &>(rbuf).ReadClassBuffer(TNamed::Class(), &r, v, start, cnt & ~0x40000000u);
   EXPECT_STREQ(r.GetName(), "name");
   EXPECT_EQ(rbuf.Length64(), wbuf.Length64());
}

// Legacy streamer peeking at the version and rewinding before ReadClassBuffer.
TEST(TBufferFile, PeekVersionAndRewind)
{
   TNamed      n("name", "title");
   TBufferFile wbuf(TBuffer::kWrite);
   UInt_t      outer = wbuf.WriteVersion(TNamed::Class(), kTRUE);
   n.Streamer(wbuf);
   wbuf.SetByteCount(outer, kTRUE);

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length64(), wbuf.Buffer(), kFALSE);
   UInt_t      s1, c1, s2, c2;
   rbuf.ReadVersion(&s1, &c1, TNamed::Class());
   rbuf.ReadVersion(&s2, &c2);
   rbuf.SetBufferOffset(s2);
   TNamed r;
   static_cast<TBuffer &>(rbuf).ReadClassBuffer(TNamed::Class(), &r);
   EXPECT_EQ(rbuf.CheckByteCount(s1, c1, TNamed::Class()), 0);
   EXPECT_STREQ(r.GetName(), "name");
}

// A registered byte count that is never set must still be diagnosed.
TEST(TBufferFile, UnsetNestedByteCountIsFatal)
{
   EXPECT_DEATH(
      {
         TBufferFile wbuf(TBuffer::kWrite);
         UInt_t      outer = wbuf.WriteVersion(TNamed::Class(), kTRUE);
         wbuf.WriteVersion(TNamed::Class(), kTRUE);
         wbuf << Int_t(1);
         wbuf.SetByteCount(outer, kTRUE);
      },
      "reserved but never set");
}

#ifndef R__HAS_64BIT_BUFSIZE
#error "R__HAS_64BIT_BUFSIZE should be defined"
#endif
static_assert(std::is_same_v<decltype(std::declval<TBuffer &>().Length64()), std::size_t>);
static_assert(std::is_constructible_v<TBuffer::ByteCountWriter, TBuffer &, const TClass *>);
static_assert(std::is_same_v<decltype(static_cast<Int_t (TObject::*)(const char *, Int_t, Long64_t) const>(&TObject::Write)),
                             Int_t (TObject::*)(const char *, Int_t, Long64_t) const>);
