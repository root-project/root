#include "gtest/gtest.h"

#include "TH2.h"

TEST(TH2L, SetBinContent)
{
   TH2L h("", "", 1, 0, 1, 1, 0, 1);
   // Something that does not fit into Int_t, but is exactly representable in Double_t
   static constexpr long long Large = 1LL << 42;
   h.SetBinContent(1, 1, Large);
   EXPECT_EQ(h.GetBinContent(1, 1), Large);
}

TEST(TH2, Normalize)
{
   TH2F h1("h1", "h1", 3, 0, 6, 2, 0, 4);
   h1.SetBinContent(1, 1, -4.);
   h1.SetBinContent(2, 1, 3.);
   h1.SetBinContent(3, 1, 1.);
   h1.SetBinContent(1, 2, 6.);
   h1.SetBinContent(3, 2, 2.);
   EXPECT_FLOAT_EQ(h1.GetEntries(), 5.);
   EXPECT_FLOAT_EQ(h1.GetSumOfWeights(), 8.);
   EXPECT_FLOAT_EQ(h1.Integral(), 8.);
   EXPECT_FLOAT_EQ(h1.Integral("width"), 32.);
   EXPECT_FLOAT_EQ(h1.GetMaximum(), 6.);
   TH2F h2(h1);
   h2.Normalize();
   EXPECT_FLOAT_EQ(h2.GetEntries(), 5.);
   EXPECT_FLOAT_EQ(h2.GetSumOfWeights(), 1. / 4);
   EXPECT_FLOAT_EQ(h2.Integral(), 1. / 4);
   EXPECT_FLOAT_EQ(h2.Integral("width"), 1.);
   EXPECT_FLOAT_EQ(h2.GetMaximum(), 6. / 32);
   TH2F h3(h1);
   h3.Normalize("max");
   EXPECT_FLOAT_EQ(h3.GetEntries(), 5.);
   EXPECT_FLOAT_EQ(h3.GetSumOfWeights(), 4. / 3);
   EXPECT_FLOAT_EQ(h3.Integral(), 4. / 3);
   EXPECT_FLOAT_EQ(h3.Integral("width"), 16. / 3);
   EXPECT_FLOAT_EQ(h3.GetMaximum(), 1.);
   TH2F h4(h1);
   h4.Normalize("sum");
   EXPECT_FLOAT_EQ(h4.GetEntries(), 5.);
   EXPECT_FLOAT_EQ(h4.GetSumOfWeights(), 1.);
   EXPECT_FLOAT_EQ(h4.Integral(), 1.);
   EXPECT_FLOAT_EQ(h4.Integral("width"), 4.);
   EXPECT_FLOAT_EQ(h4.GetMaximum(), 3. / 4);
}

TEST(TH2, NormalizeVariableBinWidths)
{
   const Double_t xbins[] = {0., 1., 3.};
   const Double_t ybins[] = {0., 2., 3., 6.};
   TH2F h1("h1", "h1", 2, xbins, 3, ybins);
   h1.SetBinContent(1, 1, 3.);
   h1.SetBinContent(2, 1, 2.);
   h1.SetBinContent(1, 2, 4.);
   h1.SetBinContent(2, 2, -3.);
   h1.SetBinContent(1, 3, 1.);
   h1.SetBinContent(2, 3, 2.);
   EXPECT_FLOAT_EQ(h1.GetEntries(), 6.);
   EXPECT_FLOAT_EQ(h1.GetSumOfWeights(), 9.);
   EXPECT_FLOAT_EQ(h1.Integral(), 9.);
   EXPECT_FLOAT_EQ(h1.Integral("width"), 27.);
   EXPECT_FLOAT_EQ(h1.GetMaximum(), 4.);
   TH2F h2(h1);
   h2.Normalize();
   EXPECT_FLOAT_EQ(h2.GetBinContent(1, 1), 3. / 27);
   EXPECT_FLOAT_EQ(h2.GetBinContent(2, 2), -3. / 27);
   EXPECT_FLOAT_EQ(h2.GetEntries(), 6.);
   EXPECT_FLOAT_EQ(h2.GetSumOfWeights(), 1. / 3);
   EXPECT_FLOAT_EQ(h2.Integral(), 1. / 3);
   EXPECT_FLOAT_EQ(h2.Integral("width"), 1.);
   EXPECT_FLOAT_EQ(h2.GetMaximum(), 4. / 27);
}
