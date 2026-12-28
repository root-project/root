#include "TArrow.h"
#include "TAxis.h"
#include "TCanvas.h"
#include "TGaxis.h"
#include "TLine.h"
#include "gtest/gtest.h"
#include <memory>

// TGaxis uses bits 14-16 of fBits for TAxis flags (kCenterLabels, kRotateTitle,
// kPalette), the same bits TLine uses for kLineNDC, kVertical, kHorizontal.

TEST(TGaxisLineBits, SetNDCKeepsAxisBits)
{
   TGaxis axis(0.1, 0.5, 0.9, 0.5, 0., 10.);
   axis.SetNDC();
   EXPECT_TRUE(axis.IsNDC());
   EXPECT_FALSE(axis.TestBit(TAxis::kCenterLabels));
   axis.SetNDC(kFALSE);
   EXPECT_FALSE(axis.IsNDC());
}

TEST(TGaxisLineBits, AxisBitsAreNotLineBits)
{
   TGaxis axis(0.1, 0.5, 0.9, 0.5, 0., 10.);
   axis.CenterLabels();
   axis.SetBit(TAxis::kRotateTitle);
   axis.SetBit(TAxis::kPalette);
   EXPECT_FALSE(axis.IsNDC());
   EXPECT_FALSE(axis.IsVertical());
   EXPECT_FALSE(axis.IsHorizontal());
   axis.SetVertical(kFALSE);
   axis.SetHorizontal(kFALSE);
   EXPECT_TRUE(axis.TestBit(TAxis::kRotateTitle));
   EXPECT_TRUE(axis.TestBit(TAxis::kPalette));
}

TEST(TGaxisLineBits, SetVerticalMovesEndPoint)
{
   TCanvas c("c_linebits", "", 400, 400);
   TGaxis axis(0.2, 0.2, 0.6, 0.5, 0., 10.);
   axis.SetVertical();
   EXPECT_TRUE(axis.IsVertical());
   EXPECT_FALSE(axis.IsHorizontal());
   EXPECT_DOUBLE_EQ(axis.GetX2(), axis.GetX1());
   EXPECT_FALSE(axis.TestBit(TAxis::kRotateTitle));
}

TEST(TGaxisLineBits, CloneKeepsLineBits)
{
   TGaxis axis(0.1, 0.5, 0.9, 0.5, 0., 10.);
   axis.SetNDC();
   std::unique_ptr<TGaxis> copy(static_cast<TGaxis *>(axis.Clone()));
   EXPECT_TRUE(copy->IsNDC());
   EXPECT_FALSE(copy->TestBit(TAxis::kCenterLabels));
}

TEST(TGaxisLineBits, LineAndArrowStillUseBits)
{
   TLine line(0.1, 0.1, 0.9, 0.9);
   line.SetNDC();
   EXPECT_TRUE(line.IsNDC());
   EXPECT_TRUE(line.TestBit(TLine::kLineNDC));
   TArrow arrow(0.1, 0.1, 0.9, 0.9);
   arrow.SetNDC();
   EXPECT_TRUE(arrow.IsNDC());
}