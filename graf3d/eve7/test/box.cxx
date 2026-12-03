/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The render data of REveBoxProjected: the projected hulls.

#include "gtest/gtest.h"

#include <ROOT/REveBox.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveScene.hxx>

#include <nlohmann/json.hpp>

#include <cmath>

namespace REX = ROOT::Experimental;

namespace {

/// An axis-aligned box in the standard vertex order: 0-3 the bottom (z0)
/// rectangle, 4-7 the top (z1) one, 4 above 0 and so on.
REX::REveBox *MakeBox(const char *name, float x0, float x1, float y0, float y1, float z0, float z1)
{
   auto b = new REX::REveBox(name);
   b->SetVertex(0, x0, y0, z0);
   b->SetVertex(1, x0, y1, z0);
   b->SetVertex(2, x1, y1, z0);
   b->SetVertex(3, x1, y0, z0);
   b->SetVertex(4, x0, y0, z1);
   b->SetVertex(5, x0, y1, z1);
   b->SetVertex(6, x1, y1, z1);
   b->SetVertex(7, x1, y0, z1);
   return b;
}

/// Each of the n points (x, y, depth) at p is the projection of a vertex of
/// `box`, as REveBoxProjected::UpdateProjection() computes it.
void ExpectProjectedVertices(REX::REveBox *box, REX::REveProjection *proj, const float *p, size_t n, float depth)
{
   for (size_t k = 0; k < n; ++k) {
      EXPECT_FLOAT_EQ(p[3 * k + 2], depth) << k;
      bool found = false;
      for (int i = 0; i < 8 && !found; ++i) {
         float v[3];
         proj->ProjectPointfv(nullptr, box->GetVertex(i), v, depth);
         found = std::abs(v[0] - p[3 * k]) < 1e-4f && std::abs(v[1] - p[3 * k + 1]) < 1e-4f;
      }
      EXPECT_TRUE(found) << "point " << k << " (" << p[3 * k] << ", " << p[3 * k + 1] << ") is no projected vertex";
   }
}

} // namespace

// In RPhi the box is one hull: the four corners of its xy rectangle, at the
// projection depth, and no break.
TEST(REveBoxProjected, RPhi)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("box_rphi_src");
   auto dst = eve->SpawnNewScene("box_rphi_dst");

   auto box = MakeBox("model", 20, 40, 30, 50, -10, 10);
   src->AddElement(box);

   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi);
   mng->SetCurrentDepth(-7);
   auto pr = dynamic_cast<REX::REveBoxProjected *>(mng->ImportElements(box, dst));
   ASSERT_NE(pr, nullptr);
   EXPECT_FLOAT_EQ(pr->GetDepth(), -7.f);

   REX::REveJson rj;
   pr->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   EXPECT_EQ(j["fBreakIdx"], 0);

   auto pos = pr->GetRenderData()->Find("pos");
   ASSERT_NE(pos, nullptr);
   ASSERT_EQ(pos->Count(), 4u);
   ExpectProjectedVertices(box, mng->GetProjection(), pos->DataAs<float>(), pos->Count(), -7.f);
}

// In RhoZ a box that straddles y = 0 is two hulls, one per half-plane: the
// points before fBreakIdx are above the projected centre, the rest below.
TEST(REveBoxProjected, RhoZBreak)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("box_rhoz_src");
   auto dst = eve->SpawnNewScene("box_rhoz_dst");

   // rho is 10 at x = 0 and 22.4 at x = 20: four distinct points per half.
   auto box = MakeBox("model", 0, 20, -10, 10, 30, 50);
   src->AddElement(box);

   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RhoZ);
   auto pr = dynamic_cast<REX::REveBoxProjected *>(mng->ImportElements(box, dst));
   ASSERT_NE(pr, nullptr);

   REX::REveJson rj;
   pr->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   ASSERT_TRUE(j["fBreakIdx"].is_number_integer());
   const int brk = j["fBreakIdx"];
   EXPECT_EQ(brk, 4);
   EXPECT_EQ(j["render_data"]["entries"]["pos"]["count"], 8);

   auto pos = pr->GetRenderData()->Find("pos");
   ASSERT_NE(pos, nullptr);
   ASSERT_EQ(pos->Count(), 8u);
   const float *p = pos->DataAs<float>();
   ExpectProjectedVertices(box, mng->GetProjection(), p, pos->Count(), pr->GetDepth());

   // The break index separates the sub-spaces, as the client splits the fan.
   auto proj = mng->GetProjection();
   for (int k = 0; k < 8; ++k) {
      REX::REveVector v(p[3 * k], p[3 * k + 1], p[3 * k + 2]);
      EXPECT_EQ(proj->SubSpaceId(v), k < brk ? 0 : 1) << "point " << k;
   }
   // RhoZ puts z on the x axis.
   for (int k = 0; k < 8; ++k)
      EXPECT_TRUE(p[3 * k] == 30.f || p[3 * k] == 50.f) << "point " << k;
}

// A box whose projection has fewer than three points has no area and no
// render data: in RPhi, all eight vertices on two (x, y) points.
TEST(REveBoxProjected, NoArea)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("box_flat_src");
   auto dst = eve->SpawnNewScene("box_flat_dst");

   auto box = MakeBox("model", 1, 2, 5, 5, 0, 3);
   src->AddElement(box);

   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi);
   auto pr = dynamic_cast<REX::REveBoxProjected *>(mng->ImportElements(box, dst));
   ASSERT_NE(pr, nullptr);

   REX::REveJson rj;
   EXPECT_EQ(pr->WriteCoreJson(rj, 0), 0);
   auto j = nlohmann::json::parse(rj.dump());
   EXPECT_EQ(pr->GetRenderData(), nullptr);
   EXPECT_FALSE(j.contains("render_data"));
}
