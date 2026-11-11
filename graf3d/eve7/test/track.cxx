/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The render data of REveLine, REveTrack and REveTrackProjected: one stroke of
// ZLines in the two texture entries `pts` and `tbl`, read back from the
// entries' bytes.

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
#include <ROOT/REveTrackSet.hxx>
#include <ROOT/REveVSDStructs.hxx>
#include <ROOT/REveZLinesData.hxx>

#include "TColor.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;
using ZL = REX::REveZLinesData;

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

REX::REveRecTrackD RecTrack(REX::REveVectorD v, REX::REveVectorD p)
{
   REX::REveRecTrackD rt;
   rt.fSign = 1;
   rt.fV = v;
   rt.fP = p;
   return rt;
}

/// A positive track from v with momentum p, propagated.
REX::REveTrack *MakeTrack(const char *name, REX::REveVectorD v, REX::REveVectorD p)
{
   auto rt = RecTrack(v, p);
   auto track = new REX::REveTrack(&rt, NewPropagator());
   track->SetName(name);
   track->MakeTrack();
   return track;
}

/// The tables of one element's render data, decoded from the entries' bytes.
struct Stroke {
   int nStrokes = 0, nSegs = 0, segBase = 0, version = 0;
   std::vector<ZL::Point> pts;
   std::vector<ZL::Stroke> strokes;
   std::vector<ZL::Segment> segs;
};

/// The stroke of line, checked to be the one stroke of a "makeTrack" render
/// data with the two texture entries.
Stroke Decode(REX::REveLine *line)
{
   Stroke r;
   auto rd = line->GetRenderData();
   EXPECT_NE(rd, nullptr);
   if (!rd)
      return r;
   EXPECT_EQ(rd->GetRnrFunc(), "makeTrack");
   EXPECT_EQ(rd->RefEntries().size(), 2u);
   auto pts = rd->Find("pts");
   auto tbl = rd->Find("tbl");
   EXPECT_NE(pts, nullptr);
   EXPECT_NE(tbl, nullptr);
   if (!pts || !tbl)
      return r;
   EXPECT_EQ(pts->GetType(), RD::EType::kF32);
   EXPECT_EQ(pts->GetItemSize(), 4);
   EXPECT_EQ(pts->GetTexFormat(), RD::ETexFormat::kRGBA32F);
   EXPECT_EQ(tbl->GetType(), RD::EType::kI32);
   EXPECT_EQ(tbl->GetItemSize(), 4);
   EXPECT_EQ(tbl->GetTexFormat(), RD::ETexFormat::kRGBA32I);

   const Int_t *t = reinterpret_cast<const Int_t *>(tbl->RawData());
   r.nStrokes = t[0];
   r.nSegs = t[1];
   r.segBase = t[2];
   r.version = t[3];
   EXPECT_EQ(r.version, ZL::kTablesVersion);
   EXPECT_EQ(r.segBase, ZL::SegBase(r.nStrokes));
   EXPECT_EQ(tbl->Count(), size_t(r.segBase + 2 * r.nSegs));
   r.strokes.resize(r.nStrokes);
   std::memcpy(r.strokes.data(), t + 4, r.nStrokes * sizeof(ZL::Stroke));
   r.segs.resize(r.nSegs);
   std::memcpy(r.segs.data(), t + 4 * r.segBase, r.nSegs * sizeof(ZL::Segment));

   EXPECT_EQ(pts->Count() % 3, 0u);
   r.pts.resize(pts->Count() / 3);
   std::memcpy(r.pts.data(), pts->RawData(), r.pts.size() * sizeof(ZL::Point));
   return r;
}

REX::REveVector Pos(const ZL::Point &p)
{
   return REX::REveVector(p.x, p.y, p.z);
}
REX::REveVector Dir(const ZL::Point &p)
{
   return REX::REveVector(p.dx, p.dy, p.dz);
}

/// A daughter path mark half way along the track of rt, a little off the
/// helix, which takes a part of the momentum: a kink.
void AddDaughter(REX::REveTrack &track, REX::REveRecTrackD &rt, REX::REveTrackPropagator *prop)
{
   REX::REveTrack probe(&rt, prop);
   ASSERT_TRUE(probe.Propagate(*prop));
   std::vector<REX::REveTrackPropagator::HermitePoint> hp;
   prop->FillHermite(hp);
   prop->ResetTrack();
   const auto &m = hp[hp.size() / 2];
   track.AddPathMark(REX::REvePathMarkD(REX::REvePathMarkD::kDaughter, REX::REveVectorD(m.x + 0.5, m.y - 0.5, m.z),
                                        REX::REveVectorD(0.3, -0.2, 0.1)));
}

} // namespace

// A line is one stroke through its points in the line colour, with the chords
// as arc lengths and the neighbour points. Without directions every segment has
// the straight flag unless the line is smooth, when the client draws the
// Catmull-Rom curve through the points; not smooth is the default. A line with
// directions has no straight flag, and its points carry the unit directions,
// zero for the first point, which was given without one. A line with fewer
// than two points has no render data.
TEST(REveLine, Stroke)
{
   REX::REveManager::Create();
   const float xyz[4][3] = {{1, 2, 3}, {1, 2, 4}, {-4, 5, -6}, {7.5f, -8, 9}};
   const REX::REveVector dir[4] = {{0, 0, 0}, {0, 0, 2}, {3, 0, -4}, {0, -1, 0}};
   struct Case {
      const char *fName;
      bool fSmooth, fDirs;
   };
   for (const auto &c :
        {Case{"not smooth", false, false}, Case{"smooth", true, false}, Case{"directions", false, true}}) {
      SCOPED_TRACE(c.fName);
      const bool straight = !c.fSmooth && !c.fDirs;
      auto line = new REX::REveLine("line");
      line->SetLineColor(kOrange);
      if (c.fSmooth)
         line->SetSmooth(kTRUE);
      else
         EXPECT_FALSE(line->GetSmooth());
      line->BuildRenderData();
      EXPECT_EQ(line->GetRenderData(), nullptr);
      line->SetNextPoint(xyz[0][0], xyz[0][1], xyz[0][2]);
      line->BuildRenderData();
      EXPECT_EQ(line->GetRenderData(), nullptr);
      for (int i = 1; i < 4; ++i) {
         if (c.fDirs)
            line->SetNextPoint(REX::REveVector(xyz[i][0], xyz[i][1], xyz[i][2]), dir[i]);
         else
            line->SetNextPoint(xyz[i][0], xyz[i][1], xyz[i][2]);
      }
      line->BuildRenderData();

      auto s = Decode(line);
      ASSERT_EQ(s.nStrokes, 1);
      ASSERT_EQ(s.nSegs, 3);
      ASSERT_EQ(s.pts.size(), 4u);
      EXPECT_EQ(s.strokes[0].firstSeg, 0);
      EXPECT_EQ(s.strokes[0].nSeg, 3);
      EXPECT_EQ(s.strokes[0].rgba, ZL::RGBA(kOrange));
      EXPECT_EQ(s.strokes[0].flags & ZL::kSF_Visible, ZL::kSF_Visible);
      for (int i = 0; i < 4; ++i) {
         EXPECT_FLOAT_EQ(s.pts[i].x, xyz[i][0]) << "point " << i;
         EXPECT_FLOAT_EQ(s.pts[i].y, xyz[i][1]) << "point " << i;
         EXPECT_FLOAT_EQ(s.pts[i].z, xyz[i][2]) << "point " << i;
         if (c.fDirs && i > 0) {
            const auto d = dir[i] * (1.0f / dir[i].Mag());
            EXPECT_FLOAT_EQ(s.pts[i].dx, d.fX) << "point " << i;
            EXPECT_FLOAT_EQ(s.pts[i].dy, d.fY) << "point " << i;
            EXPECT_FLOAT_EQ(s.pts[i].dz, d.fZ) << "point " << i;
         } else {
            EXPECT_EQ(Dir(s.pts[i]).Mag2(), 0) << "point " << i;
         }
         EXPECT_EQ(s.pts[i].W, 1);
      }
      for (int i = 0; i < 3; ++i) {
         const auto &g = s.segs[i];
         EXPECT_EQ(g.i0, i);
         EXPECT_EQ(g.i1, i + 1);
         EXPECT_EQ(g.stroke, 0);
         EXPECT_EQ(g.iPrev, i > 0 ? i - 1 : -1);
         EXPECT_EQ(g.iNext, i < 2 ? i + 2 : -1);
         EXPECT_FLOAT_EQ(g.L, Pos(s.pts[i + 1]).Distance(Pos(s.pts[i])));
         EXPECT_EQ((g.flags & ZL::kSegStraight) != 0, straight) << "segment " << i;
         EXPECT_EQ(g.flags & ZL::kSegBreak, 0) << "segment " << i;
      }
      EXPECT_TRUE(s.segs[0].flags & ZL::kSegCapStart);
      EXPECT_TRUE(s.segs[2].flags & ZL::kSegCapEnd);

      delete line;
   }
}

// A propagated track keeps the propagator's records beside its points: the
// unit momentum directions and the path lengths that FillHermite() and
// GetPathLengths() give for the same propagation, and a kink at a daughter
// path mark. Its stroke is packed by the same code as the stroke of the same
// track in an REveTrackSet, see REveTrackSet.AddTrack: the same points and
// segments, kink included. The segments are curved whatever the track's smooth
// attribute. The track's own points, which the bounding box and the
// projections use, have the kink's position once. A copy of the track writes
// the same stroke.
TEST(REveTrack, Stroke)
{
   REX::REveManager::Create();
   auto prop = NewPropagator();
   prop->SetMaxAng(30);
   prop->SetDelta(1e9);
   prop->SetMaxStep(1e9);
   auto rt = RecTrack({0, 0, 0}, {2.0, 0.0, 0.3});
   REX::REveTrack track(&rt, prop);
   AddDaughter(track, rt, prop);

   REX::REveTrackSet ts("ts", "", prop);
   ts.AddTrack(track);
   track.MakeTrack();
   const int n = track.GetSize();
   ASSERT_GT(n, 2);
   ASSERT_EQ((int)track.RefDirections().size(), n);
   ASSERT_EQ((int)track.RefPathLengths().size(), n);
   ASSERT_EQ(track.RefKinks().size(), 1u);

   ASSERT_TRUE(track.Propagate(*prop));
   std::vector<REX::REveTrackPropagator::HermitePoint> hp;
   prop->FillHermite(hp);
   const std::vector<Double_t> s_ref = prop->GetPathLengths();
   prop->ResetTrack();
   ASSERT_EQ((int)hp.size(), n);
   for (int i = 0; i < n; ++i) {
      const auto &d = track.RefDirections()[i];
      EXPECT_EQ(d.fX, hp[i].dx) << "point " << i;
      EXPECT_EQ(d.fY, hp[i].dy) << "point " << i;
      EXPECT_EQ(d.fZ, hp[i].dz) << "point " << i;
      EXPECT_EQ(track.RefPathLengths()[i], s_ref[i]) << "point " << i;
   }

   track.BuildRenderData();
   auto s = Decode(&track);
   const auto &zl = ts.RefZLines();
   ASSERT_EQ((int)s.pts.size(), n + 1);
   ASSERT_EQ(s.pts.size(), zl.RefPoints().size());
   ASSERT_EQ(s.segs.size(), zl.RefSegments().size());
   EXPECT_EQ(std::memcmp(s.pts.data(), zl.RefPoints().data(), s.pts.size() * sizeof(ZL::Point)), 0);
   EXPECT_EQ(std::memcmp(s.segs.data(), zl.RefSegments().data(), s.segs.size() * sizeof(ZL::Segment)), 0);

   // A copy of the track has the same path and writes the same stroke.
   REX::REveTrack copy(track);
   copy.BuildRenderData();
   auto sc = Decode(&copy);
   ASSERT_EQ(sc.pts.size(), s.pts.size());
   ASSERT_EQ(sc.segs.size(), s.segs.size());
   ASSERT_EQ(sc.strokes.size(), s.strokes.size());
   EXPECT_EQ(std::memcmp(sc.pts.data(), s.pts.data(), s.pts.size() * sizeof(ZL::Point)), 0);
   EXPECT_EQ(std::memcmp(sc.segs.data(), s.segs.data(), s.segs.size() * sizeof(ZL::Segment)), 0);
   EXPECT_EQ(std::memcmp(sc.strokes.data(), s.strokes.data(), s.strokes.size() * sizeof(ZL::Stroke)), 0);
}

// A projected track is one stroke through the projected points, with zero
// directions and no straight flag. In RhoZ a track that crosses y = 0 is
// broken there into two pieces, one in each half of the projection: the
// segment from the last point of the first piece to the first point of the
// second is left out, and the second piece's first segment has the break
// flag. The two points at the break are the bisected crossing, at the same z,
// one on each side. In RPhi the same track is one piece.
TEST(REveTrackProjected, Breaks)
{
   auto eve = REX::REveManager::Create();
   struct Case {
      const char *fName;
      REX::REveProjection::EPType_e fType;
      int fNBreaks;
   };
   for (const auto &c :
        {Case{"RhoZ", REX::REveProjection::kPT_RhoZ, 1}, Case{"RPhi", REX::REveProjection::kPT_RPhi, 0}}) {
      SCOPED_TRACE(c.fName);
      auto src = eve->SpawnNewScene((std::string("track_src_") + c.fName).c_str());
      auto dst = eve->SpawnNewScene((std::string("track_dst_") + c.fName).c_str());

      // From y = -10 at x = 5, going up through y = 0 and on.
      auto track = MakeTrack("model", {5, -10, 0}, {0.0, 2.0, 1.0});
      src->AddElement(track);

      auto mng = new REX::REveProjectionManager(c.fType);
      auto pr = dynamic_cast<REX::REveTrackProjected *>(mng->ImportElements(track, dst));
      ASSERT_NE(pr, nullptr);
      EXPECT_TRUE(pr->RefDirections().empty());
      pr->BuildRenderData();

      auto s = Decode(pr);
      const int n = pr->GetSize();
      ASSERT_EQ((int)s.pts.size(), n);
      ASSERT_EQ(s.nStrokes, 1);
      ASSERT_EQ(s.nSegs, n - 1 - c.fNBreaks);
      for (auto &p : s.pts)
         EXPECT_EQ(Dir(p).Mag2(), 0);

      int b = -1, n_breaks = 0;
      for (int i = 0; i < s.nSegs; ++i) {
         const auto &g = s.segs[i];
         EXPECT_EQ(g.flags & ZL::kSegStraight, 0) << "segment " << i;
         EXPECT_EQ(g.i1, g.i0 + 1);
         if (g.flags & ZL::kSegBreak) {
            ++n_breaks;
            b = g.i0;
            EXPECT_EQ(g.iPrev, -1);
            EXPECT_TRUE(g.flags & ZL::kSegCapStart);
            EXPECT_EQ(s.segs[i - 1].i1, b - 1);
            EXPECT_EQ(s.segs[i - 1].iNext, -1);
            EXPECT_TRUE(s.segs[i - 1].flags & ZL::kSegCapEnd);
         }
      }
      ASSERT_EQ(n_breaks, c.fNBreaks);
      if (b < 0)
         continue;
      ASSERT_GE(b, 2);
      ASSERT_LE(b, n - 2);

      // Each piece on one side of the projection's y = 0, the two on opposite
      // sides; the first starts below, as the model does. No segment has its
      // ends on opposite sides.
      for (int i = 0; i < n; ++i)
         EXPECT_GE((i < b ? -1 : 1) * s.pts[i].y, 0) << "point " << i;
      for (auto &g : s.segs)
         EXPECT_GE(s.pts[g.i0].y * s.pts[g.i1].y, 0);

      // The break: z, on the x axis in RhoZ, is the same on both sides and rho
      // is the model's x where it crosses y = 0, 5 less the curvature's bend.
      const auto &l = s.pts[b - 1], &r = s.pts[b];
      EXPECT_NEAR(l.x, r.x, 1e-3);
      EXPECT_NEAR(l.y, -r.y, 1e-3);
      EXPECT_NEAR(std::abs(l.y), 5, 0.5);
   }
}
