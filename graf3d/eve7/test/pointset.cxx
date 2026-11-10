// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REvePointSet render data: the entry `pts`, one rgba32f texel (x, y, z, 0)
// per point.

#include "gtest/gtest.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REvePointSet.hxx>
#include <ROOT/REveRenderData.hxx>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

// The entry holds the points set, not the capacity Reset() allocated: three
// texels of points, in a texture sized for three, the rest zero.
TEST(REvePointSet, EntryCountIsSizeNotCapacity)
{
   REX::REveManager::Create();
   auto ps = new REX::REvePointSet("ps", "", 64);
   for (int i = 0; i < 3; ++i)
      ps->SetNextPoint(1.f + i, 10.f + 2 * i, -100.f + 3 * i);
   ASSERT_EQ(ps->GetSize(), 3);
   ps->BuildRenderData();

   ASSERT_NE(ps->GetRenderData(), nullptr);
   auto pts = ps->GetRenderData()->Find("pts");
   ASSERT_NE(pts, nullptr);
   ASSERT_EQ(pts->Count(), 3u);
   int w = 0, h = 0;
   RD::CalcTextureSize(3, 1, w, h);
   EXPECT_EQ(pts->GetTexW(), w);
   EXPECT_EQ(pts->GetTexH(), h);
   ASSERT_EQ(pts->Bytes(), size_t(16 * w * h));

   const float *v = pts->DataAs<float>();
   for (int i = 0; i < 3; ++i) {
      EXPECT_FLOAT_EQ(v[4 * i], 1.f + i) << i;
      EXPECT_FLOAT_EQ(v[4 * i + 1], 10.f + 2 * i) << i;
      EXPECT_FLOAT_EQ(v[4 * i + 2], -100.f + 3 * i) << i;
      EXPECT_FLOAT_EQ(v[4 * i + 3], 0.f) << i;
   }
   for (int k = 12; k < 4 * w * h; ++k)
      EXPECT_EQ(v[k], 0.f) << "padding " << k;

   delete ps;
}
