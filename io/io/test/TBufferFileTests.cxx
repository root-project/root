#include "gtest/gtest.h"

#include "TBufferFile.h"
#include "TMemFile.h"
#include "TClass.h"
#include "TInterpreter.h"
#include "TKey.h"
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
   EXPECT_EQ(wbuf.Length(), static_cast<Int_t>(sizeof(Int_t) + sizeof(data)));

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length(), wbuf.Buffer(), kFALSE);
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
   EXPECT_EQ(wbuf.Length(), static_cast<Int_t>(sizeof(Int_t)));

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length(), wbuf.Buffer(), kFALSE);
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

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length(), wbuf.Buffer(), kFALSE);
   Char_t *out = nullptr;
   EXPECT_EQ(rbuf.ReadArray(out), 3);
   ASSERT_NE(out, nullptr);
   EXPECT_EQ(out[0], 'a');
   EXPECT_EQ(out[1], 'b');
   EXPECT_EQ(out[2], 'c');
   EXPECT_EQ(rbuf.Length(), wbuf.Length());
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

   TBufferFile rbuf(TBuffer::kRead, wbuf.Length(), wbuf.Buffer(), kFALSE);
   Double_t *out = nullptr;
   EXPECT_EQ(rbuf.ReadArray(out), 0);
   EXPECT_EQ(out, nullptr);
   delete[] out;
}
