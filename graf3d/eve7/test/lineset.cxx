// @(#)root/eve7:$Id$
// Author: Sergey Linev, 2019-02-26

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "gtest/gtest.h"

#include "TRandom.h"

#include <ROOT/REveElement.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveStraightLineSet.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>

#include <nlohmann/json.hpp>

namespace REX = ROOT::Experimental;

// Test creation of LineSet
TEST(REveManager, LinesSet)
{
   Int_t nlines = 40, nmarkers = 4;

   auto eveMng = REX::REveManager::Create();

   TRandom r(0);
   Float_t s = 100;

   auto ls = new REX::REveStraightLineSet();
   ls->SetMainColor(kBlue);
   ls->SetMarkerColor(kRed);

   Int_t ntotm = 0;
   for (Int_t i = 0; i<nlines; i++) {
      ls->AddLine( r.Uniform(-s,s), r.Uniform(-s,s), r.Uniform(-s,s),
                   r.Uniform(-s,s), r.Uniform(-s,s), r.Uniform(-s,s));
      // add random number of markers
      Int_t nm = Int_t(nmarkers* r.Rndm());
      for (Int_t m = 0; m < nm; m++) ls->AddMarker(i, r.Rndm());
      ntotm += nm;
   }

   ls->SetMarkerSize(1.5);
   ls->SetMarkerStyle(4);
   eveMng->GetEventScene()->AddElement(ls);

   EXPECT_EQ(ls->GetLinePlex().Size(), nlines);
   EXPECT_EQ(ls->GetMarkerPlex().Size(), ntotm);

   // Two vertices per line in `pos`; one texel per marker in `mrk` and its
   // line id in `mline`. The entries, not the core JSON, carry the counts.
   REX::REveJson rj;
   Int_t bin = ls->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   auto &rd = j["render_data"];
   EXPECT_EQ(rd["rnr_func"], "makeStraightLineSet");
   EXPECT_EQ(rd["entries"]["pos"]["count"], 2 * nlines);
   if (ntotm > 0) {
      EXPECT_EQ(rd["entries"]["mrk"]["count"], ntotm);
      EXPECT_EQ(rd["entries"]["mline"]["count"], ntotm);
   }
   EXPECT_EQ(bin, ls->GetRenderData()->GetBinarySize());
}

// REveStraightLineSetProjected inherits BuildRenderData(). In RhoZ a line
// that crosses the y = 0 plane is split in two, so the projected set has more
// lines than the model; the markers keep their line ids.
TEST(REveStraightLineSet, ProjectedEntries)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("ls_src");
   auto dst = eve->SpawnNewScene("ls_dst");

   auto ls = new REX::REveStraightLineSet("model");
   ls->AddLine(1, 5, 2, 1, 6, 3);  // above y = 0
   ls->AddLine(1, -5, 4, 1, 5, 6); // crosses y = 0
   ls->AddMarker(1, 0.5f);
   src->AddElement(ls);

   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RhoZ);
   auto pr = dynamic_cast<REX::REveStraightLineSetProjected *>(mng->ImportElements(ls, dst));
   ASSERT_NE(pr, nullptr);
   ASSERT_EQ(pr->GetLinePlex().Size(), 3);
   pr->BuildRenderData();

   auto rd = pr->GetRenderData();
   ASSERT_NE(rd, nullptr);
   EXPECT_EQ(rd->GetRnrFunc(), "makeStraightLineSet");
   auto pos = rd->Find("pos");
   ASSERT_NE(pos, nullptr);
   ASSERT_EQ(pos->Count(), 6u);

   // The vertices are the projected lines', in plex order.
   const float *p = pos->DataAs<float>();
   REX::REveChunkManager::iterator li(pr->GetLinePlex());
   int k = 0;
   while (li.next()) {
      auto l = (REX::REveStraightLineSet::Line_t *)li();
      for (int c = 0; c < 3; ++c) {
         EXPECT_FLOAT_EQ(p[k + c], l->fV1[c]);
         EXPECT_FLOAT_EQ(p[k + 3 + c], l->fV2[c]);
      }
      k += 6;
   }
   // RhoZ puts z on the x axis.
   EXPECT_FLOAT_EQ(p[0], 2.f);

   auto mline = rd->Find("mline");
   ASSERT_NE(mline, nullptr);
   ASSERT_EQ(mline->Count(), 1u);
   EXPECT_EQ(mline->DataAs<Int_t>()[0], 1);
   auto mrk = rd->Find("mrk");
   ASSERT_NE(mrk, nullptr);
   EXPECT_FLOAT_EQ(mrk->DataAs<float>()[0], 5.f); // z of the marker, on x
}
