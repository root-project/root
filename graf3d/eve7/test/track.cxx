/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The render data of REveTrackProjected: one range of `pos` per piece of the
// track.

#include "gtest/gtest.h"

#include <ROOT/REveLine.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackProjected.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveVSDStructs.hxx>

#include <nlohmann/json.hpp>

#include <cmath>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

namespace {

/// 3.8 T along z, the volume of the tutorials.
REX::REveTrackPropagator *NewPropagator()
{
   auto prop = new REX::REveTrackPropagator("track_prop");
   prop->SetMagFieldObj(new REX::REveMagFieldConst(0, 0, 3.8));
   prop->SetMaxR(120);
   prop->SetMaxZ(300);
   return prop;
}

/// A positive track from (x, y, 0) with momentum p, propagated.
REX::REveTrack *MakeTrack(const char *name, REX::REveVectorD v, REX::REveVectorD p)
{
   REX::REveRecTrackD rt;
   rt.fSign = 1;
   rt.fV = v;
   rt.fP = p;
   auto track = new REX::REveTrack(&rt, NewPropagator());
   track->SetName(name);
   track->MakeTrack();
   return track;
}

/// The point of `pos` at index i.
REX::REveVector At(const RD::Entry *pos, int i)
{
   const float *p = reinterpret_cast<const float *>(pos->RawData()) + 3 * i;
   return REX::REveVector(p[0], p[1], p[2]);
}

} // namespace

// In RhoZ a track that crosses y = 0 is broken there into two pieces, one in
// each half of the projection. The entry `pos` has a range per piece: the
// ranges are contiguous and cover every point, the points of a piece are on
// one side, and the two points at a break are the bisected crossing, at the
// same z, one on each side.
TEST(REveTrackProjected, RhoZBreak)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("track_rhoz_src");
   auto dst = eve->SpawnNewScene("track_rhoz_dst");

   // From y = -10 at x = 5, going up through y = 0 and on.
   auto track = MakeTrack("model", {5, -10, 0}, {0.0, 2.0, 1.0});
   src->AddElement(track);

   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RhoZ);
   auto pr = dynamic_cast<REX::REveTrackProjected *>(mng->ImportElements(track, dst));
   ASSERT_NE(pr, nullptr);

   REX::REveJson rj;
   pr->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   auto &jrd = j["render_data"];
   auto pos = pr->GetRenderData()->Find("pos");
   ASSERT_NE(pos, nullptr);
   const int n = pr->GetSize();
   ASSERT_EQ(pos->Count(), size_t(n));

   auto &jr = jrd["entries"]["pos"]["ranges"];
   ASSERT_EQ(jr.size(), 2u);
   const int start[2] = {jr[0][0].get<int>(), jr[1][0].get<int>()};
   const int count[2] = {jr[0][1].get<int>(), jr[1][1].get<int>()};
   EXPECT_EQ(start[0], 0);
   EXPECT_EQ(start[1], count[0]);
   EXPECT_EQ(start[1] + count[1], n);
   ASSERT_GE(count[0], 2);
   ASSERT_GE(count[1], 2);

   // Each piece on one side of the projection's y = 0, the two on opposite
   // sides; the first starts below, as the model does.
   for (int k = 0; k < 2; ++k) {
      const float sign = k == 0 ? -1 : 1;
      for (int i = start[k]; i < start[k] + count[k]; ++i)
         EXPECT_GE(sign * At(pos, i).fY, 0) << "piece " << k << " point " << i;
   }

   // The break: z, on the x axis in RhoZ, is the same on both sides and rho
   // is the model's x where it crosses y = 0, 5 less the curvature's bend.
   auto l = At(pos, start[1] - 1), r = At(pos, start[1]);
   EXPECT_NEAR(l.fX, r.fX, 1e-3);
   EXPECT_NEAR(l.fY, -r.fY, 1e-3);
   EXPECT_NEAR(std::abs(l.fY), 5, 0.5);
}
