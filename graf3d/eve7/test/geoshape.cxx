/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The triangles of REveGeoShape, written by REveGeoPolyShape::FillRenderData(),
// and of REvePolygonSetProjected, the projection of a geo shape in RPhi and
// RhoZ, with its outlines.

#include "gtest/gtest.h"

#include <ROOT/REveGeoPolyShape.hxx>
#include <ROOT/REveGeoShape.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REvePolygonSetProjected.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveUtil.hxx>

#include "TGeoBBox.h"
#include "TGeoTube.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <functional>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

namespace {

/// A geo shape of `shape`, registered with REve's geo manager, which
/// REveGeoShape deletes it from, see REveStreaming.GeoShapeBBoxAboutOrigin.
REX::REveGeoShape *MakeGeoShape(const char *name, std::function<TGeoShape *()> make)
{
   auto gs = new REX::REveGeoShape(name);
   REX::REveGeoManagerHolder gmgr(REX::REveGeoShape::GetGeoManager());
   gs->SetShape(make());
   return gs;
}

REX::REveGeoShape *MakeBox(const char *name)
{
   return MakeGeoShape(name, [] { return new TGeoBBox(5, 6, 7); });
}

REX::REveGeoShape *MakeTube(const char *name)
{
   return MakeGeoShape(name, [] { return new TGeoTube(20, 30, 40); });
}

/// The sum of the areas of the triangles of `idx` over the points of `pos`,
/// each index checked to be inside `pos`.
double CheckMesh(const RD &rd, const char *what)
{
   auto pos = rd.Find("pos");
   auto idx = rd.Find("idx");
   EXPECT_NE(pos, nullptr) << what;
   EXPECT_NE(idx, nullptr) << what;
   if (!pos || !idx)
      return 0;

   const size_t nv = pos->Count();
   const float *p = reinterpret_cast<const float *>(pos->RawData());
   const UInt_t *t = reinterpret_cast<const UInt_t *>(idx->RawData());
   double area = 0;
   for (size_t i = 0; i < idx->Count(); ++i) {
      const UInt_t a = t[3 * i], b = t[3 * i + 1], c = t[3 * i + 2];
      EXPECT_LT(a, nv) << what << " triangle " << i;
      EXPECT_LT(b, nv) << what << " triangle " << i;
      EXPECT_LT(c, nv) << what << " triangle " << i;
      if (a >= nv || b >= nv || c >= nv)
         continue;
      REX::REveVector A(p + 3 * a), B(p + 3 * b), C(p + 3 * c);
      area += 0.5 * (B - A).Cross(C - A).Mag();
   }
   return area;
}

} // namespace

// A box is 8 corners and 12 triangles, the entry `idx`, whose areas add up to
// the box's surface.
TEST(REveGeoShape, BoxTriangles)
{
   REX::REveManager::Create();
   auto gs = MakeBox("box");
   gs->BuildRenderData();

   auto rd = gs->GetRenderData();
   ASSERT_NE(rd, nullptr);
   EXPECT_NEAR(CheckMesh(*rd, "box"), 2 * (10 * 12 + 10 * 14 + 12 * 14), 1e-3);
   EXPECT_EQ(rd->Find("pos")->Count(), 8u);
   EXPECT_EQ(rd->Find("idx")->Count(), 12u);

   delete gs;
}

// The projected tube in RPhi and RhoZ: a polygon set whose triangles cover its
// polygons, and whose outline ranges follow one another through the entry
// `outline`, one per polygon, each index a point of `pos`.
TEST(REvePolygonSetProjected, Entries)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("geo_src");
   auto gs = MakeTube("tube");
   src->AddElement(gs);

   for (auto type : {REX::REveProjection::kPT_RPhi, REX::REveProjection::kPT_RhoZ}) {
      auto dst = eve->SpawnNewScene("geo_dst");
      auto mng = new REX::REveProjectionManager(type);
      auto pr = dynamic_cast<REX::REvePolygonSetProjected *>(mng->ImportElements(gs, dst));
      ASSERT_NE(pr, nullptr) << "projection " << type;

      REX::REveJson rj;
      pr->WriteCoreJson(rj, 0);
      auto j = nlohmann::json::parse(rj.dump());
      auto rd = pr->GetRenderData();
      ASSERT_NE(rd, nullptr) << "projection " << type;
      auto &jrd = j["render_data"];

      const double tri_area = CheckMesh(*rd, "polygon set");

      auto pos = rd->Find("pos");
      auto outline = rd->Find("outline");
      ASSERT_NE(pos, nullptr);
      ASSERT_NE(outline, nullptr);

      auto &jo = jrd["entries"]["outline"];
      ASSERT_TRUE(jo.contains("ranges"));
      auto &ranges = jo["ranges"];
      ASSERT_GT(ranges.size(), 0u) << "projection " << type;

      // The ranges tile the entry, in order, and each polygon's area is its
      // triangles' area: the tessellation is per polygon.
      const size_t nv = pos->Count();
      const float *p = reinterpret_cast<const float *>(pos->RawData());
      const UInt_t *o = reinterpret_cast<const UInt_t *>(outline->RawData());
      size_t next = 0;
      double pol_area = 0;
      for (auto &r : ranges) {
         ASSERT_EQ(r.size(), 2u);
         const size_t start = r[0], count = r[1];
         EXPECT_EQ(start, next) << "projection " << type;
         EXPECT_GE(count, 3u) << "projection " << type;
         next = start + count;
         ASSERT_LE(next, outline->Count());
         double a2 = 0;
         for (size_t k = 0; k < count; ++k) {
            const UInt_t i0 = o[start + k], i1 = o[start + (k + 1) % count];
            ASSERT_LT(i0, nv) << "projection " << type;
            a2 += p[3 * i0] * p[3 * i1 + 1] - p[3 * i1] * p[3 * i0 + 1];
         }
         pol_area += 0.5 * std::abs(a2);
      }
      EXPECT_EQ(next, outline->Count()) << "projection " << type;
      EXPECT_GT(pol_area, 0.);
      EXPECT_NEAR(tri_area, pol_area, 1e-4 * pol_area) << "projection " << type;

      // In RhoZ the tube is the two rectangles z in [-40, 40], rho in
      // [20, 30] above and below the axis.
      if (type == REX::REveProjection::kPT_RhoZ) {
         EXPECT_NEAR(pol_area, 2 * 80 * 10, 1e-2);
      }
   }
}
