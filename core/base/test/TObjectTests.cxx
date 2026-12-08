#include "gtest/gtest.h"

#include "TInterpreter.h"
#include "TObject.h"

namespace {
struct WriteRecorder : public TObject {
   mutable Long64_t fBufSize   = -1;
   mutable int      fNConst    = 0;
   int              fNNonConst = 0;

   using TObject::Write;
   Int_t Write(const char *, Int_t, Long64_t bufsize) override
   {
      ++fNNonConst;
      fBufSize = bufsize;
      return 1;
   }
   Int_t Write(const char *, Int_t, Long64_t bufsize) const override
   {
      ++fNConst;
      fBufSize = bufsize;
      return 2;
   }
};
} // namespace

// The legacy signature (Int_t bufsize) must reach the overrides of the 64-bit one.
TEST(TObject, WriteLegacySignatureForwards)
{
   WriteRecorder  rec;
   TObject       *obj  = &rec;
   const TObject *cobj = &rec;

   Int_t bufsize = 1234;
   EXPECT_EQ(1, obj->Write("name", 0, bufsize));
   EXPECT_EQ(1, rec.fNNonConst);
   EXPECT_EQ(1234, rec.fBufSize);

   EXPECT_EQ(2, cobj->Write("name", 0, 4321));
   EXPECT_EQ(1, rec.fNConst);
   EXPECT_EQ(4321, rec.fBufSize);

   EXPECT_EQ(1, rec.Write("name", 0, 42));
   EXPECT_EQ(2, rec.fNNonConst);
   EXPECT_EQ(42, rec.fBufSize);

   const Long64_t large = 5000000000LL;
   EXPECT_EQ(1, obj->Write("name", 0, large));
   EXPECT_EQ(large, rec.fBufSize);
}

// A class still declaring Write with an Int_t bufsize must fail to compile rather than
// silently hide TObject::Write.
TEST(TObject, WriteLegacyOverrideRejected)
{
   EXPECT_TRUE(gInterpreter->Declare("struct TObjectTests_NewWrite : public TObject {\n"
                                     "   using TObject::Write;\n"
                                     "   Int_t Write(const char *, Int_t, Long64_t) override { return 0; }\n"
                                     "   Int_t Write(const char *, Int_t, Long64_t) const override { return 0; }\n"
                                     "};"));
   EXPECT_FALSE(gInterpreter->Declare("struct TObjectTests_LegacyWrite : public TObject {\n"
                                      "   Int_t Write(const char * = nullptr, Int_t = 0, Int_t = 0) { return 0; }\n"
                                      "};"));
   EXPECT_FALSE(
      gInterpreter->Declare("struct TObjectTests_LegacyConstWrite : public TObject {\n"
                            "   Int_t Write(const char * = nullptr, Int_t = 0, Int_t = 0) const { return 0; }\n"
                            "};"));
}
