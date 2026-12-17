#include "gtest/gtest.h"

#include <ROOT/TestSupport.hxx>

#include "TTimeStamp.h"
#include "TBufferFile.h"
#include "TString.h"

#include <ctime>
#include <cstdio>

// 2^31: the first second that does not fit in a signed 32-bit integer
// (2038-01-19 03:14:08 UTC).
static constexpr Long64_t kFirstSecondPast32Bit = 2147483648LL;

TEST(TTimeStamp, SecondsFieldIs64Bit)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   TTimeStamp ts(2038u, 1u, 19u, 3u, 14u, 8u, 0u, kTRUE, 0);
   EXPECT_EQ(kFirstSecondPast32Bit, static_cast<Long64_t>(ts.GetSec()));
   EXPECT_EQ(20380119u, ts.GetDate(kTRUE, 0));
   EXPECT_EQ(31408u, ts.GetTime(kTRUE, 0));
}

TEST(TTimeStamp, OrderingAcrossYear2038)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   TTimeStamp before(2038u, 1u, 19u, 3u, 14u, 7u, 0u, kTRUE, 0);
   TTimeStamp after(2038u, 1u, 19u, 3u, 14u, 8u, 0u, kTRUE, 0);
   EXPECT_TRUE(before < after);
   EXPECT_TRUE(after > before);
   EXPECT_NEAR(1.0, after.AsDouble() - before.AsDouble(), 1e-6);
}

TEST(TTimeStamp, ConstructFromTimespecPast2038)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   timespec_t spec;
   spec.tv_sec = static_cast<time_t>(4000000000LL); // year 2096
   spec.tv_nsec = 500;
   TTimeStamp ts(spec);
   EXPECT_EQ(4000000000LL, static_cast<Long64_t>(ts.GetSec()));
   EXPECT_EQ(500, ts.GetNanoSec());
   EXPECT_EQ(4000000000LL, static_cast<Long64_t>(ts.GetTimeSpec().tv_sec));
}

TEST(TTimeStamp, SetSecAcceptsLargeValues)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   TTimeStamp ts(time_t(0), 0);
   ts.SetSec(kFirstSecondPast32Bit + 10);
   EXPECT_EQ(kFirstSecondPast32Bit + 10, static_cast<Long64_t>(ts.GetSec()));
}

TEST(TTimeStamp, NormalizationAtThe32BitBoundary)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   // 1.5 s worth of nanoseconds must carry into the seconds field
   TTimeStamp ts(static_cast<time_t>(kFirstSecondPast32Bit - 1), 1500000000);
   EXPECT_EQ(kFirstSecondPast32Bit, static_cast<Long64_t>(ts.GetSec()));
   EXPECT_EQ(500000000, ts.GetNanoSec());
}

TEST(TTimeStamp, CenturyIsNotALeapYearIn2100)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   // Absolute seconds since the epoch, so that both the 64-bit arithmetic and
   // the century terms of the epoch formula are exercised.
   TTimeStamp mar01in2000(2000u, 3u, 1u, 0u, 0u, 0u, 0u, kTRUE, 0);
   EXPECT_EQ(951868800LL, static_cast<Long64_t>(mar01in2000.GetSec())); // 2000 is a leap year

   TTimeStamp feb28(2100u, 2u, 28u, 0u, 0u, 0u, 0u, kTRUE, 0);
   TTimeStamp mar01(2100u, 3u, 1u, 0u, 0u, 0u, 0u, kTRUE, 0);
   EXPECT_EQ(4107456000LL, static_cast<Long64_t>(feb28.GetSec()));
   EXPECT_EQ(4107542400LL, static_cast<Long64_t>(mar01.GetSec()));
   EXPECT_EQ(86400LL, static_cast<Long64_t>(mar01.GetSec()) - static_cast<Long64_t>(feb28.GetSec())); // 2100 is not a leap year
}

TEST(TTimeStamp, AsStringPrintsFullSeconds)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   TTimeStamp ts(static_cast<time_t>(4000000000LL), 7);
   EXPECT_STREQ("{4000000000,7}", ts.AsString("2"));
   EXPECT_TRUE(TString(ts.AsString("s")).BeginsWith("2096-"));
}

// Days since 1970-01-01 of a proleptic Gregorian date, computed independently
// of TTimeStamp (H. Hinnant's days_from_civil algorithm).
static Long64_t DaysFromCivil(int y, unsigned m, unsigned d)
{
   y -= m <= 2;
   const Long64_t era = (y >= 0 ? y : y - 399) / 400;
   const unsigned yoe = unsigned(y - era * 400);
   const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
   const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
   return era * 146097 + Long64_t(doe) - 719468;
}

// Dates before the Epoch were off by a day in some years
// (root-project/root issue 12569). These dates also fit a 32-bit time_t.
TEST(TTimeStamp, DatesBeforeTheEpoch)
{
   EXPECT_EQ(time_t(-295401600), TTimeStamp(1960, 8, 22, 0, 0, 0).GetSec());
   EXPECT_EQ(time_t(-86400), TTimeStamp(1969, 12, 31, 0, 0, 0).GetSec());
   EXPECT_EQ(time_t(-2), TTimeStamp(1969, 12, 31, 23, 59, 58).GetSec());
   // -1 is the error value of mktime, but a valid time here (no error message)
   EXPECT_EQ(time_t(-1), TTimeStamp(1969, 12, 31, 23, 59, 59).GetSec());
   EXPECT_EQ(time_t(0), TTimeStamp(1970, 1, 1, 0, 0, 0).GetSec());
}

TEST(TTimeStamp, EveryDayFrom1900To2400)
{
   if (sizeof(time_t) < 8)
      GTEST_SKIP() << "time_t is 32 bits on this platform";

   static const int daysInMonth[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
   int nWrong = 0;
   for (int year = 1900; year <= 2400 && nWrong < 10; ++year) {
      const bool leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
      for (int month = 1; month <= 12; ++month) {
         const int nDays = daysInMonth[month - 1] + (leap && month == 2 ? 1 : 0);
         for (int day = 1; day <= nDays; ++day) {
            const Long64_t expected = DaysFromCivil(year, month, day) * 86400 + 12 * 3600 + 34 * 60 + 56;
            const TTimeStamp ts(year, month, day, 12, 34, 56);
            if (Long64_t(ts.GetSec()) != expected) {
               ADD_FAILURE() << year << "-" << month << "-" << day << ": expected " << expected << ", got "
                             << Long64_t(ts.GetSec());
               ++nWrong;
            }
         }
      }
   }
   EXPECT_EQ(0, nWrong);
}

// The tests below use only the stored seconds (SetSec, AsDouble, comparisons,
// Copy and streaming) and never go through time_t, so they also run, and check
// the 64-bit storage, on platforms where time_t is 32 bits.

TEST(TTimeStamp, StoredSecondsPast2038)
{
   TTimeStamp ts;
   ts.SetSec(kFirstSecondPast32Bit + 10);
   ts.SetNanoSec(250000000);
   EXPECT_DOUBLE_EQ(2147483658.25, ts.AsDouble());
}

TEST(TTimeStamp, OrderingOfStoredSeconds)
{
   TTimeStamp before, after;
   before.SetSec(kFirstSecondPast32Bit - 1);
   before.SetNanoSec(0);
   after.SetSec(kFirstSecondPast32Bit);
   after.SetNanoSec(0);
   EXPECT_TRUE(before < after);
   EXPECT_TRUE(before <= after);
   EXPECT_TRUE(after > before);
   EXPECT_TRUE(after >= before);
   EXPECT_TRUE(before != after);
   EXPECT_FALSE(before == after);
}

TEST(TTimeStamp, CopyKeepsFull64BitSeconds)
{
   TTimeStamp in;
   in.SetSec(4000000000LL);
   in.SetNanoSec(7);
   TTimeStamp copy;
   in.Copy(copy);
   EXPECT_TRUE(in == copy);
   EXPECT_DOUBLE_EQ(in.AsDouble(), copy.AsDouble());
   EXPECT_GE(copy.AsDouble(), 4000000000.0);
}

TEST(TTimeStamp, StreamerRoundTrip)
{
   TTimeStamp in;
   in.SetSec(4000000000LL);
   in.SetNanoSec(123456789);

   TBufferFile buf(TBuffer::kWrite);
   buf.WriteObjectAny(&in, TTimeStamp::Class());

   buf.SetReadMode();
   buf.SetBufferOffset(0);
   auto *out = static_cast<TTimeStamp *>(buf.ReadObjectAny(TTimeStamp::Class()));
   ASSERT_NE(nullptr, out);
   EXPECT_TRUE(in == *out);
   EXPECT_EQ(123456789, out->GetNanoSec());
   EXPECT_NEAR(4000000000.123456789, out->AsDouble(), 1e-6);
   delete out;
}

TEST(TTimeStamp, MktimeFromUTC)
{
   // Emulates how TGAxis use MktimeFromUTC
   Int_t year, mm, dd, hh, mi, ss;
   // Typical mistake: start month and day at zero instead of one
   ASSERT_EQ(6, sscanf("1970-00-00 00:00:00", "%d-%d-%d %d:%d:%d", &year, &mm, &dd, &hh, &mi, &ss));
   //Get time offset in seconds since EPOCH:
   struct tm tp;
   tp.tm_year   = year - 1900;
   tp.tm_mon    = mm - 1; // month is now -1
   tp.tm_mday   = dd;
   tp.tm_hour   = hh;
   tp.tm_min    = mi;
   tp.tm_sec    = ss;
   tp.tm_isdst  = 0;

   ROOT::TestSupport::CheckDiagsRAII diagRAII;
   diagRAII.requiredDiag(kError, "TTimeStamp::MktimeFromUTC", "invalid tm_t input timestamp");
   TTimeStamp::MktimeFromUTC(&tp);
}
