#include "TPaletteAxis.h"
#include "TCanvas.h"
#include "TROOT.h"
#include "gtest/gtest.h"

// Copying a palette must keep its log setting (fLog).

TEST(TPaletteAxis, CopyKeepsLog)
{
   gROOT->SetBatch(kTRUE);
   TCanvas c("c", "c", 400, 300); // GetLog() asks gPad when fLog is 0
   TPaletteAxis p(0., 0., 1., 1., 1., 100.);
   p.SetLog(2);
   ASSERT_EQ(p.GetLog(), 1);
   TPaletteAxis copied(p);
   EXPECT_EQ(copied.GetLog(), 1);
   TPaletteAxis assigned(0., 0., 1., 1., 1., 100.);
   assigned = p;
   EXPECT_EQ(assigned.GetLog(), 1);
}