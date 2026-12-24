#include "TPaletteAxis.h"
#include "TCanvas.h"
#include "TFile.h"
#include "TH2D.h"
#include "TROOT.h"
#include "TSystem.h"

#include "ROOT/TestSupport.hxx"
#include "gtest/gtest.h"

#include <memory>
#include <sstream>
#include <string>

// Copying a palette must keep its log setting (fLog).
TEST(TPaletteAxis, CopyKeepsLog)
{
   gROOT->SetBatch(kTRUE);
   TCanvas c("c", "c", 400, 300); // GetLog() asks gPad when fLog is 0

   TPaletteAxis p(0., 0., 1., 1., 1., 100.);
   p.SetLog(2); // 2 = always logarithmic
   ASSERT_EQ(p.GetLog(), 1);

   TPaletteAxis copied(p); // copy constructor
   EXPECT_EQ(copied.GetLog(), 1);

   TPaletteAxis assigned(0., 0., 1., 1., 1., 100.);
   assigned = p; // assignment operator
   EXPECT_EQ(assigned.GetLog(), 1);
}

// The default keeps today's look: tick marks on one side.
TEST(TPaletteAxis, DefaultTicks)
{
   TPaletteAxis p;
   EXPECT_EQ(p.GetTicks(), 1);
}

// Copying a palette must keep its tick setting (fTicks).
TEST(TPaletteAxis, CopyKeepsTicks)
{
   gROOT->SetBatch(kTRUE);
   TCanvas c("c", "c", 400, 300); // the palette constructors use gPad

   TPaletteAxis p(0., 0., 1., 1., 1., 100.);
   p.SetTicks(2);

   TPaletteAxis copied(p);
   EXPECT_EQ(copied.GetTicks(), 2);

   TPaletteAxis assigned(0., 0., 1., 1., 1., 100.);
   assigned = p;
   EXPECT_EQ(assigned.GetTicks(), 2);
}

// Values other than 0, 1 and 2 are refused with a warning.
TEST(TPaletteAxis, SetTicksRejectsBadValue)
{
   TPaletteAxis p;
   p.SetTicks(0);
   ROOT_EXPECT_WARNING(p.SetTicks(5), "TPaletteAxis::SetTicks", "invalid value 5, it must be 0, 1 or 2");
   EXPECT_EQ(p.GetTicks(), 0);
}

// SavePrimitive writes SetTicks only when it is not the default.
TEST(TPaletteAxis, SavePrimitiveTicks)
{
   gROOT->SetBatch(kTRUE);
   TCanvas c("c", "c", 400, 300); // the palette constructors use gPad

   TH2D h("h_save", "", 10, 0., 1., 10, 0., 1.);
   TPaletteAxis p(0.9, 0.1, 0.95, 0.9, &h);

   std::ostringstream def;
   p.SavePrimitive(def, "");
   EXPECT_EQ(def.str().find("SetTicks"), std::string::npos);

   p.SetTicks(2);
   std::ostringstream two;
   p.SavePrimitive(two, "");
   EXPECT_NE(two.str().find("palette->SetTicks(2);"), std::string::npos);
}

// fTicks is stored in ROOT files.
TEST(TPaletteAxis, FileRoundTrip)
{
   gROOT->SetBatch(kTRUE);
   TCanvas c("c", "c", 400, 300); // the palette constructors use gPad

   const char *fname = "test_TPaletteAxis_ticks.root";
   {
      TPaletteAxis p(0.9, 0.1, 0.95, 0.9, 0., 1.);
      p.SetTicks(2);
      TFile f(fname, "RECREATE");
      f.WriteObject(&p, "pal");
   }
   {
      TFile f(fname);
      std::unique_ptr<TPaletteAxis> back(f.Get<TPaletteAxis>("pal"));
      ASSERT_NE(back, nullptr);
      EXPECT_EQ(back->GetTicks(), 2);
   }
   gSystem->Unlink(fname);
}