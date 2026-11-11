// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REveTrackSet: the strokes, segments and points from each kind of input,
// their packing into the two texture entries, the in-place update of the
// tables through a scene, and the secondary selection of a stroke.

#include "gtest/gtest.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveClient.hxx>
#include <ROOT/REveSelection.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveTrackSet.hxx>

#include "TColor.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;
using TS = REX::REveTrackSet;
using ZL = REX::REveZLinesData;

namespace {

/// A scene that accepts changes, subscribed under a connection id the web
/// window does not have, as in render_data.cxx.
REX::REveScene *NewScene(const char *name)
{
   auto eve = REX::REveManager::Create();
   auto s = eve->SpawnNewScene(name);
   auto win = eve->GetWebWindow();
   s->AddSubscriber(std::make_unique<REX::REveClient>(999997u, win));
   return s;
}

template <typename T>
T At(const void *buf, size_t byte_off)
{
   T v;
   std::memcpy(&v, (const char *)buf + byte_off, sizeof(T));
   return v;
}

/// The propagator of the tutorial: 3.8 T, control points every 30 degrees.
REX::REveTrackPropagator *NewPropagator()
{
   auto prop = new REX::REveTrackPropagator("ts_prop");
   prop->SetMagFieldObj(new REX::REveMagFieldConst(0, 0, 3.8));
   prop->SetMaxAng(30);
   prop->SetDelta(1e9);
   prop->SetMaxStep(1e9);
   prop->SetMaxR(120);
   prop->SetMaxZ(300);
   return prop;
}

REX::REveRecTrackD RecTrack(int charge, double pt, double phi, double pz)
{
   REX::REveRecTrackD rt;
   rt.fSign = charge;
   rt.fV.Set(0, 0, 0);
   rt.fP.Set(pt * std::cos(phi), pt * std::sin(phi), pz);
   return rt;
}

/// A propagator whose tracks end after n_max points, for the truncation.
struct NMaxPropagator : public REX::REveTrackPropagator {
   NMaxPropagator(int n_max) : REX::REveTrackPropagator("ts_nmax_prop")
   {
      SetMagFieldObj(new REX::REveMagFieldConst(0, 0, 3.8));
      SetMaxAng(30);
      SetDelta(1e9);
      SetMaxStep(1e9);
      SetMaxR(120);
      SetMaxZ(300);
      SetMaxOrbs(4);
      fNMax = n_max;
   }
};

/// Three splines without momenta of 4, 2 and 6 points, and one two-state track.
void FillSimple(TS &ts)
{
   std::vector<REX::REveVectorD> a = {{0, 0, 0}, {1, 0, 0}, {2, 1, 0}, {3, 1, 1}};
   std::vector<REX::REveVectorD> b = {{0, 0, 0}, {0, 2, 0}};
   std::vector<REX::REveVectorD> c;
   for (int i = 0; i < 6; ++i)
      c.emplace_back(i, i * i, -i);
   ts.AddSpline(a);
   ts.AddSpline(b);
   ts.AddSpline(c);
   ts.AddSpline({{0, 0, 0}, {0, 0, 5}}, {{0, 0, 2}, {0, 1, 0}});
}

} // namespace

// The two texture entries, read back from their bytes. `pts` holds each point
// as three texels in one texture row. `tbl` holds the header texel (strokes,
// segments, segBase, version), the strokes from texel 1, each a contiguous
// range of segments, and the segments, two texels each, from segBase, the
// even texel after the strokes; the arc length is the bits of a float.
TEST(REveTrackSet, Entries)
{
   REX::REveManager::Create();
   TS ts("pack");
   const auto &zl = ts.RefZLines();
   FillSimple(ts);
   ASSERT_EQ(ts.GetNStrokes(), 4);
   ASSERT_EQ(ts.GetNSegments(), 3 + 1 + 5 + 1);

   ts.BuildRenderData();
   const RD *rd = ts.GetRenderData();
   ASSERT_NE(rd, nullptr);
   const RD::Entry *pts = rd->Find("pts");
   const RD::Entry *tbl = rd->Find("tbl");
   ASSERT_NE(pts, nullptr);
   ASSERT_NE(tbl, nullptr);

   EXPECT_EQ(pts->Count(), 3u * ts.GetNPoints());
   EXPECT_EQ(pts->GetTexW() % 3, 0);
   EXPECT_EQ(std::memcmp(pts->RawData(), zl.RefPoints().data(), ts.GetNPoints() * sizeof(ZL::Point)), 0);

   const Int_t *t = (const Int_t *)tbl->RawData();
   const int nst = 4, nsg = 10, sb = t[2];
   EXPECT_EQ(t[0], nst);
   EXPECT_EQ(t[1], nsg);
   EXPECT_EQ(t[3], ZL::kTablesVersion);
   EXPECT_EQ(sb % 2, 0);
   EXPECT_GE(sb, 1 + nst);
   EXPECT_LE(sb, 2 + nst);
   EXPECT_EQ(tbl->Count(), size_t(sb + 2 * nsg));

   int next = 0;
   for (int k = 0; k < nst; ++k) {
      const Int_t *st = t + 4 * (1 + k);
      const ZL::Stroke &z = zl.RefStrokes()[k];
      EXPECT_EQ(st[0], next) << "stroke " << k;
      EXPECT_EQ(st[1], z.nSeg) << "stroke " << k;
      EXPECT_EQ((unsigned)st[2], z.rgba) << "stroke " << k;
      EXPECT_EQ(st[3], z.flags) << "stroke " << k;
      next += st[1];
   }
   EXPECT_EQ(next, nsg);
   for (int s = 0; s < nsg; ++s) {
      const Int_t *sg = t + 4 * (sb + 2 * s);
      const ZL::Segment &z = zl.RefSegments()[s];
      EXPECT_EQ(sg[0], z.i0) << "segment " << s;
      EXPECT_EQ(sg[1], z.i1) << "segment " << s;
      EXPECT_EQ(At<float>(sg, 8), z.L) << "segment " << s;
      EXPECT_EQ(sg[3], z.stroke) << "segment " << s;
      EXPECT_EQ(sg[4], z.iPrev) << "segment " << s;
      EXPECT_EQ(sg[5], z.iNext) << "segment " << s;
      EXPECT_EQ(sg[6], z.flags) << "segment " << s;
   }
}

// AddTrack(), from track parameters and from an REveTrack: the stroke's points
// are the propagator's records, as FillHermite() gives them, and the
// segments' arc lengths are the differences of its path lengths, for either
// charge, a neutral track and the Runge-Kutta stepper. A daughter path mark
// changes the momentum: the outgoing segment starts at a second point at the
// mark, after the track's points, with the new unit momentum and the break
// flag. Without a propagator in the set or the track, AddTrack() propagates
// with the default propagator.
TEST(REveTrackSet, AddTrack)
{
   using TP = REX::REveTrackPropagator;
   REX::REveManager::Create();
   struct Case {
      const char *fName;
      int fCharge;
      double fPt, fPz;
      TP::EStepper_e fStepper;
      bool fDaughter, fNoPropagator;
   };
   // clang-format off
   const std::vector<Case> cases = {
      {"positive",      +1, 0.5, 0.5, TP::kHelix,      false, false},
      {"negative",      -1, 0.5, 0.5, TP::kHelix,      false, false},
      {"neutral",        0, 1.0, 0.5, TP::kHelix,      false, false},
      {"Runge-Kutta",   +1, 0.5, 0.5, TP::kRungeKutta, false, false},
      {"daughter",      +1, 2.0, 0.3, TP::kHelix,      true,  false},
      {"no propagator", +1, 1.0, 0.2, TP::kHelix,      false, true},
   };
   // clang-format on
   for (const auto &c : cases) {
      SCOPED_TRACE(c.fName);
      TP *prop = c.fNoPropagator ? nullptr : NewPropagator();
      TS ts("ts", "", prop);
      if (prop)
         prop->SetStepper(c.fStepper);
      else
         ts.SetPropagator(nullptr);
      // Without a propagator the set uses REveTrackPropagator::fgDefault. The
      // reference uses a default propagator of its own: the test cannot link
      // to a static data member of the library on Windows.
      TP def;
      TP &rp = prop ? *prop : def;
      const auto &zl = ts.RefZLines();

      const auto rt = RecTrack(c.fCharge, c.fPt, 0.4, c.fPz);
      REX::REveRecTrackD copy(rt);
      REX::REveTrack track(&copy, prop);
      std::vector<TP::HermitePoint> hp;
      if (c.fDaughter) {
         // A point half way out, a little off the helix; the daughter takes
         // a part of the momentum.
         ASSERT_TRUE(track.Propagate(rp));
         rp.FillHermite(hp);
         rp.ResetTrack();
         const auto &m = hp[hp.size() / 2];
         track.AddPathMark(REX::REvePathMarkD(REX::REvePathMarkD::kDaughter,
                                              REX::REveVectorD(m.x + 0.5, m.y - 0.5, m.z),
                                              REX::REveVectorD(0.3, -0.2, 0.1)));
         hp.clear();
      }

      // The reference: the same track through the same propagator.
      std::vector<REX::REveTrack::Kink_t> kinks;
      ASSERT_TRUE(track.Propagate(rp, &kinks));
      rp.FillHermite(hp);
      const std::vector<Double_t> s = rp.GetPathLengths();
      rp.ResetTrack();
      const int n = (int)hp.size();
      ASSERT_GE(n, 2);
      ASSERT_EQ(kinks.size(), c.fDaughter ? 1u : 0u);

      std::vector<int> strokes;
      if (!c.fDaughter) {
         EXPECT_EQ(ts.AddTrack(rt), (int)strokes.size());
         strokes.push_back(ts.GetNStrokes() - 1);
      }
      EXPECT_EQ(ts.AddTrack(track), (int)strokes.size());
      strokes.push_back(ts.GetNStrokes() - 1);

      int p_base = 0;
      for (int k : strokes) {
         const ZL::Stroke &st = zl.RefStrokes()[k];
         ASSERT_EQ(st.nSeg, n - 1) << "stroke " << k;
         for (int i = 0; i < n; ++i) {
            const ZL::Point &p = zl.RefPoints()[p_base + i];
            EXPECT_EQ(std::memcmp(&p, &hp[i], sizeof(ZL::Point)), 0) << "stroke " << k << " point " << i;
            EXPECT_NEAR(std::hypot(p.dx, p.dy, p.dz), 1, 1e-6) << "stroke " << k << " point " << i;
         }
         for (int i = 0; i + 1 < n; ++i) {
            const ZL::Segment &sg = zl.RefSegments()[st.firstSeg + i];
            const bool kink = !kinks.empty() && i == kinks[0].fPoint;
            EXPECT_EQ(sg.i1, p_base + i + 1) << "stroke " << k << " segment " << i;
            EXPECT_EQ(sg.L, (float)(s[i + 1] - s[i])) << "stroke " << k << " segment " << i;
            EXPECT_GT(sg.L, 0);
            EXPECT_EQ((sg.flags & ZL::kSegBreak) != 0, kink) << "stroke " << k << " segment " << i;
            if (!kink) {
               EXPECT_EQ(sg.i0, p_base + i) << "stroke " << k << " segment " << i;
               continue;
            }
            EXPECT_EQ(sg.i0, p_base + n);
            EXPECT_EQ(sg.iPrev, -1);
            const ZL::Point &q = zl.RefPoints()[sg.i0];
            EXPECT_EQ(q.x, hp[i].x);
            EXPECT_EQ(q.y, hp[i].y);
            EXPECT_EQ(q.z, hp[i].z);
            const REX::REveVectorD &pn = kinks[0].fP;
            EXPECT_NEAR(q.dx, pn.fX / pn.Mag(), 1e-6);
            EXPECT_NEAR(q.dy, pn.fY / pn.Mag(), 1e-6);
            EXPECT_NEAR(q.dz, pn.fZ / pn.Mag(), 1e-6);
         }
         p_base += n + (int)kinks.size();
      }
      EXPECT_EQ(ts.GetNPoints(), p_base);
   }
}

// A propagator that stops at fNMax points: the stroke takes the first fNMax
// records, a kink inside them breaks the stroke, a kink at the last of them
// has no outgoing segment and is dropped, and every index and arc length stays
// within the records.
TEST(REveTrackSet, NMaxTruncationWithKinks)
{
   REX::REveManager::Create();

   // pT 0.5, R = 44 cm, four orbits in 30-degree steps without the limit.
   const auto rt = RecTrack(+1, 0.5, 0.2, 0.1);
   REX::REveRecTrackD copy(rt);

   // The track with a daughter mark near record `m`, through `prop`.
   auto make_track = [&](REX::REveTrackPropagator *prop, const REX::REveTrackPropagator::HermitePoint &m) {
      auto t = std::make_unique<REX::REveTrack>(&copy, prop);
      t->AddPathMark(REX::REvePathMarkD(REX::REvePathMarkD::kDaughter, REX::REveVectorD(m.x + 0.2, m.y - 0.2, m.z),
                                        REX::REveVectorD(0.1, -0.05, 0.02)));
      return t;
   };

   auto free_prop = new NMaxPropagator(4096);
   free_prop->IncRefCount();
   std::vector<REX::REveTrackPropagator::HermitePoint> hp_free;
   {
      REX::REveTrack probe(&copy, free_prop);
      ASSERT_TRUE(probe.Propagate(*free_prop));
      free_prop->FillHermite(hp_free);
      free_prop->ResetTrack();
   }
   ASSERT_GT(hp_free.size(), 30u);

   // The kink point of a mark near record 12 without the limit.
   int late_kink;
   {
      auto t = make_track(free_prop, hp_free[12]);
      std::vector<REX::REveTrack::Kink_t> kinks;
      ASSERT_TRUE(t->Propagate(*free_prop, &kinks));
      free_prop->ResetTrack();
      ASSERT_EQ(kinks.size(), 1u);
      late_kink = kinks[0].fPoint;
   }
   free_prop->DecRefCount();

   // Ten records with the kink near record 3; then the limit at the kink.
   for (auto [n_max, at] : std::vector<std::pair<int, int>>{{10, 3}, {late_kink + 1, 12}}) {
      auto prop = new NMaxPropagator(n_max);
      TS ts("nmax", "", prop);
      const auto &zl = ts.RefZLines();
      auto track = make_track(prop, hp_free[at]);

      std::vector<REX::REveTrack::Kink_t> kinks;
      ASSERT_TRUE(track->Propagate(*prop, &kinks));
      std::vector<REX::REveTrackPropagator::HermitePoint> hp;
      prop->FillHermite(hp);
      const std::vector<Double_t> s = prop->GetPathLengths();
      prop->ResetTrack();
      ASSERT_EQ(kinks.size(), 1u);
      const int n = (int)hp.size();
      ASSERT_EQ(n, n_max) << "n_max " << n_max;
      ASSERT_GE((int)s.size(), n);
      const bool kink_inside = at < 10;
      if (kink_inside)
         EXPECT_LT(kinks[0].fPoint, n - 1);
      else
         EXPECT_EQ(kinks[0].fPoint, n - 1);

      const int k = ts.AddTrack(*track);
      const ZL::Stroke &st = zl.RefStrokes()[k];
      EXPECT_EQ(st.nSeg, n - 1) << "n_max " << n_max;
      EXPECT_EQ(ts.GetNPoints(), n + (kink_inside ? 1 : 0)) << "n_max " << n_max;
      int n_break = 0;
      for (int i = 0; i < st.nSeg; ++i) {
         const ZL::Segment &sg = zl.RefSegments()[st.firstSeg + i];
         EXPECT_LT(sg.i0, ts.GetNPoints());
         EXPECT_LT(sg.i1, n);
         EXPECT_LT(sg.iNext, n);
         EXPECT_EQ(sg.L, (float)(s[i + 1] - s[i])) << "segment " << i;
         if (sg.flags & ZL::kSegBreak) {
            ++n_break;
            EXPECT_EQ(i, kinks[0].fPoint);
         }
      }
      EXPECT_EQ(n_break, kink_inside ? 1 : 0) << "n_max " << n_max;
   }
}

// AddSpline() and AddPolyline() give one stroke per call, numbered in the order
// of the calls. A segment joins two consecutive points, with the chord as its
// arc length and the neighbour points, -1 at the ends of the stroke, where the
// segments have the caps. A point has the unit momentum as its direction, none
// without momenta or for a zero momentum, and the sum of the chords as its path
// length. A polyline's segments have the straight flag, and so do the segments
// a spline lists, in any order and with repeats; indices outside the path are
// ignored. The pT and eta of a spline with momenta are those of the first
// momentum. Fewer than two points, or a different number of momenta and
// points, give a stroke without segments and without kinematics.
TEST(REveTrackSet, Strokes)
{
   using V = std::vector<REX::REveVectorD>;
   REX::REveManager::Create();
   struct Case {
      const char *fName;
      V fPts, fMom;               // no momenta: AddSpline(pts)
      std::vector<int> fIdcs;     // the straight indices given
      bool fPolyline;             // AddPolyline(pts)
      std::vector<int> fStraight; // the straight flag of each segment, none if empty
   };
   V seven;
   for (int i = 0; i < 7; ++i)
      seven.emplace_back(i, 0.1 * i * i, 0);
   // Segment 2 ends and segment 3 starts at the zero momentum.
   const V mom7 = {{1, 0, 0}, {2, 0.2, 0}, {3, 1, 0}, {0, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, 4, 0}};
   const V three = {{0, 0, 0}, {3, 4, 0}, {3, 4, 12}};
   // clang-format off
   const std::vector<Case> cases = {
      {"two states", {{1, 2, 3}, {4, 6, 3}}, {{0, 3, 4}, {3, 0, 0}}, {}, false, {}},
      {"two states, zero momentum first", {{0, 0, 0}, {0, 0, 2}}, {{0, 0, 0}, {0, 7, 0}}, {}, false, {}},
      {"zero momentum inside and last", {{0, 0, 0}, {3, 4, 0}, {3, 4, 12}, {6, 8, 12}},
       {{0, 2, 0}, {0, 0, 0}, {1, 1, 0}, {0, 0, 0}}, {}, false, {}},
      {"no momenta", three, {}, {}, false, {}},
      {"polyline", three, {}, {}, true, {}},
      {"straight indices", seven, mom7, {4, 1, 4, 2}, false, {0, 1, 1, 0, 1, 0}},
      {"straight indices outside", seven, mom7, {-1, 6, 7, 100}, false, {}},
      {"straight at the ends and the zero momentum", seven, mom7, {5, 0, -3, 3}, false, {1, 0, 0, 1, 0, 1}},
      {"one point", {{1, 1, 1}}, {}, {}, false, {}},
      {"one point with a momentum", {{1, 1, 1}}, {{1, 0, 0}}, {0}, false, {}},
      {"more momenta than points", {{0, 0, 0}, {1, 0, 0}}, {{1, 0, 0}, {1, 0, 0}, {1, 0, 0}}, {}, false, {}},
   };
   // clang-format on

   TS ts("strokes");
   const auto &zl = ts.RefZLines();
   for (size_t c = 0; c < cases.size(); ++c) {
      const Case &cs = cases[c];
      SCOPED_TRACE(cs.fName);
      const int p_base = ts.GetNPoints(), s_base = ts.GetNSegments();
      const int k = cs.fPolyline      ? ts.AddPolyline(cs.fPts)
                    : cs.fMom.empty() ? ts.AddSpline(cs.fPts)
                                      : ts.AddSpline(cs.fPts, cs.fMom, cs.fIdcs);
      ASSERT_EQ(k, (int)c);

      const int n = cs.fPts.size();
      const bool valid = n >= 2 && (cs.fMom.empty() || cs.fMom.size() == cs.fPts.size());
      const ZL::Stroke &st = zl.RefStrokes()[k];
      EXPECT_EQ(st.firstSeg, s_base);
      ASSERT_EQ(st.nSeg, valid ? n - 1 : 0);
      ASSERT_EQ(ts.GetNPoints() - p_base, valid ? n : 0);
      if (valid && !cs.fMom.empty()) {
         EXPECT_FLOAT_EQ(ts.GetStrokePt(k), cs.fMom[0].Perp());
         if (cs.fMom[0].Perp() > 0) {
            EXPECT_NEAR(ts.GetStrokeEta(k), cs.fMom[0].Eta(), 1e-6);
         }
      } else {
         EXPECT_TRUE(std::isnan(ts.GetStrokePt(k)));
      }
      if (!valid)
         continue;

      double len = 0;
      for (int i = 0; i < n; ++i) {
         const ZL::Point &p = zl.RefPoints()[p_base + i];
         if (i > 0)
            len += (cs.fPts[i] - cs.fPts[i - 1]).Mag();
         const REX::REveVectorD m = cs.fMom.empty() ? REX::REveVectorD() : cs.fMom[i];
         const REX::REveVectorD d = m.Mag() > 0 ? m * (1 / m.Mag()) : REX::REveVectorD();
         EXPECT_FLOAT_EQ(p.x, cs.fPts[i].fX) << "point " << i;
         EXPECT_FLOAT_EQ(p.y, cs.fPts[i].fY) << "point " << i;
         EXPECT_FLOAT_EQ(p.z, cs.fPts[i].fZ) << "point " << i;
         EXPECT_FLOAT_EQ(p.dx, d.fX) << "point " << i;
         EXPECT_FLOAT_EQ(p.dy, d.fY) << "point " << i;
         EXPECT_FLOAT_EQ(p.dz, d.fZ) << "point " << i;
         EXPECT_FLOAT_EQ(p.param, len) << "point " << i;
         EXPECT_EQ(p.W, 1) << "point " << i;
      }
      for (int i = 0; i + 1 < n; ++i) {
         const ZL::Segment &g = zl.RefSegments()[s_base + i];
         const bool straight = cs.fPolyline || (!cs.fStraight.empty() && cs.fStraight[i]);
         const int flags =
            (straight ? ZL::kSegStraight : 0) | (i == 0 ? ZL::kSegCapStart : 0) | (i == n - 2 ? ZL::kSegCapEnd : 0);
         EXPECT_EQ(g.i0, p_base + i) << "segment " << i;
         EXPECT_EQ(g.i1, p_base + i + 1) << "segment " << i;
         EXPECT_EQ(g.stroke, k) << "segment " << i;
         EXPECT_EQ(g.iPrev, i > 0 ? p_base + i - 1 : -1) << "segment " << i;
         EXPECT_EQ(g.iNext, i + 2 < n ? p_base + i + 2 : -1) << "segment " << i;
         EXPECT_FLOAT_EQ(g.L, (cs.fPts[i + 1] - cs.fPts[i]).Mag()) << "segment " << i;
         EXPECT_EQ(g.flags, flags) << "segment " << i;
      }
   }
}

// A visibility change stamps tbl alone; the scene's delta carries only its
// bytes, with the stroke's flag cleared. A recolour through the main colour
// sends tbl and the core JSON, and a width change the core JSON alone.
TEST(REveTrackSet, StrokeVisibleDelta)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("ts_entries");
   auto ts = new TS("ts_delta");
   FillSimple(*ts);
   s->AddElement(ts);
   s->StreamElements();
   {
      auto j = nlohmann::json::parse(s->GetOutputJson());
      auto &e = j[2];
      EXPECT_EQ(e["render_data"]["rnr_func"], "makeTrackSet");
      EXPECT_EQ(e["render_data"]["entries"].size(), 2u);
      EXPECT_EQ(e["fSecondarySelect"], true);
      EXPECT_EQ(e["fSamples"], ts->GetSamples());
      EXPECT_EQ(e["fScreenWidth"], true);
      EXPECT_TRUE(e.contains("bbox"));
   }

   eve->BeginChange();
   ts->SetStrokeVisible(2, false);
   EXPECT_EQ(ts->GetChangeBits(), REX::REveElement::kCBRenderEntries);
   EXPECT_EQ(ts->GetChangedEntryTags(), std::set<std::string>({"tbl"}));
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   std::vector<char> bin = s->GetOutputBinary();
   eve->EndChange();

   ASSERT_EQ(j["arr"].size(), 1u);
   auto &e = j["arr"][0];
   EXPECT_EQ(e["changeBit"], REX::REveElement::kCBRenderEntries);
   auto &rd = e["render_data"];
   ASSERT_EQ(rd["entries"].size(), 1u);
   ASSERT_TRUE(rd["entries"].contains("tbl"));
   const RD::Entry *tbl = ts->GetRenderData()->Find("tbl");
   EXPECT_EQ(j["header"]["fTotalBinarySize"], tbl->AlignedBytes());
   ASSERT_EQ(bin.size(), tbl->AlignedBytes());
   EXPECT_EQ(At<Int_t>(bin.data(), 0), 4);
   for (int k = 0; k < 4; ++k)
      EXPECT_EQ(At<Int_t>(bin.data(), 16 * (1 + k) + 12) & ZL::kSF_Visible, k == 2 ? 0 : 1) << "stroke " << k;
   EXPECT_EQ(std::memcmp(bin.data(), tbl->RawData(), tbl->Bytes()), 0);

   // The main colour recolours the strokes that have it: tbl and the core JSON.
   eve->BeginChange();
   ts->SetStrokeColor(1, kRed);
   ts->SetMainColor(kBlue);
   EXPECT_EQ(ts->GetChangeBits(), REX::REveElement::kCBRenderEntries | REX::REveElement::kCBCoreJson);
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j2 = nlohmann::json::parse(s->GetOutputJson());
   std::vector<char> bin2 = s->GetOutputBinary();
   eve->EndChange();
   ASSERT_EQ(j2["arr"][0]["render_data"]["entries"].size(), 1u);
   ASSERT_EQ(bin2.size(), tbl->AlignedBytes());
   for (int k = 0; k < 4; ++k)
      EXPECT_EQ((unsigned)At<Int_t>(bin2.data(), 16 * (1 + k) + 8), TS::RGBA(k == 1 ? kRed : kBlue)) << "stroke " << k;

   // A width change is core JSON only.
   eve->BeginChange();
   ts->SetLineWidth(3);
   EXPECT_EQ(ts->GetChangeBits(), REX::REveElement::kCBCoreJson);
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j3 = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();
   EXPECT_FALSE(j3["arr"][0].contains("render_data"));
   EXPECT_EQ(j3["arr"][0]["fLineWidth"], 3);
}

// NewShapePicked puts the stroke index in the selection, and the highlight
// tooltip is the stroke's title.
TEST(REveTrackSet, NewShapePicked)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("ts_pick");
   auto ts = new TS("ts_pick");
   FillSimple(*ts);
   ts->SetStrokeTitle(2, "third");
   s->AddElement(ts);

   REX::REveSelection *sel = eve->GetSelection();
   eve->BeginChange();
   ts->NewShapePicked(2, sel->GetElementId(), false);
   eve->EndChange();

   EXPECT_EQ(ts->RefSelectedSet(), std::set<int>({2}));
   EXPECT_TRUE(sel->HasNiece(ts));
   REX::REveJson rj;
   sel->WriteCoreJson(rj, -1);
   auto j = nlohmann::json::parse(rj.dump());
   ASSERT_EQ(j["sel_list"].size(), 1u);
   EXPECT_EQ(j["sel_list"][0]["primary"], ts->GetElementId());
   EXPECT_EQ(j["sel_list"][0]["sec_idcs"], nlohmann::json::array({2}));

   EXPECT_EQ(ts->GetHighlightTooltip({2}), "third");
   EXPECT_EQ(ts->GetHighlightTooltip({1}), "ts_pick stroke 1");

   // An index out of range selects nothing.
   eve->BeginChange();
   ts->NewShapePicked(7, sel->GetElementId(), false);
   eve->EndChange();
   EXPECT_EQ(ts->RefSelectedSet(), std::set<int>({2}));

   eve->BeginChange();
   sel->ClearSelection();
   eve->EndChange();
}

// Each stroke from a track keeps the pT and eta of its momentum; SelectByPt()
// and SelectByEta() set the visibility from both ranges together, leave a
// polyline alone, and go to the client as `tbl` plus the core JSON.
TEST(REveTrackSet, SelectByPtEta)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("ts_select");
   auto prop = NewPropagator();
   auto ts = new TS("ts_select", "", prop);

   // pT and eta of the tracks, stroke k = track k; then a polyline.
   const std::vector<double> pt = {0.5, 1.5, 2.5, 4.0, 6.0};
   const std::vector<double> eta = {0.0, -1.2, 0.8, 1.55, -0.3};
   for (size_t i = 0; i < pt.size(); ++i) {
      if (i % 2 == 0) {
         ts->AddTrack(RecTrack(+1, pt[i], 0.3 * i, pt[i] * std::sinh(eta[i])));
      } else {
         // The REveTrack path: the kinematics come from the track's momentum.
         auto rt = RecTrack(-1, pt[i], 0.3 * i, pt[i] * std::sinh(eta[i]));
         REX::REveTrack track(&rt, prop);
         ts->AddTrack(track);
      }
   }
   const int kp = ts->AddPolyline({{0, 0, 0}, {1, 1, 1}, {2, 1, 3}});
   ASSERT_EQ(ts->GetNStrokes(), 6);
   for (size_t k = 0; k < pt.size(); ++k) {
      EXPECT_FLOAT_EQ(ts->GetStrokePt(k), pt[k]) << "stroke " << k;
      EXPECT_NEAR(ts->GetStrokeEta(k), eta[k], 1e-6) << "stroke " << k;
   }
   EXPECT_TRUE(std::isnan(ts->GetStrokePt(kp)));
   EXPECT_FLOAT_EQ(ts->GetLimPt(), 6.0);
   EXPECT_NEAR(ts->GetLimEta(), 1.55, 1e-6);

   s->AddElement(ts);
   s->StreamElements();
   {
      // Unbounded ends are written as the limits rounded outwards: 6 and 1.6.
      auto j = nlohmann::json::parse(s->GetOutputJson());
      auto &e = j[2];
      EXPECT_EQ(e["fMinPt"], 0);
      EXPECT_EQ(e["fMaxPt"], 6);
      EXPECT_FLOAT_EQ(e["fMinEta"].get<float>(), -1.6f);
      EXPECT_FLOAT_EQ(e["fMaxEta"].get<float>(), 1.6f);
   }

   auto visible = [&]() {
      std::vector<bool> v;
      for (int k = 0; k < ts->GetNStrokes(); ++k)
         v.push_back(ts->GetStrokeVisible(k));
      return v;
   };

   ts->SetStrokeVisible(kp, false);

   eve->BeginChange();
   ts->SelectByPt(1, 5);
   EXPECT_EQ(visible(), std::vector<bool>({false, true, true, true, false, false}));
   EXPECT_EQ(ts->GetChangeBits(), REX::REveElement::kCBRenderEntries | REX::REveElement::kCBCoreJson);
   EXPECT_EQ(ts->GetChangedEntryTags(), std::set<std::string>({"tbl"}));
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   std::vector<char> bin = s->GetOutputBinary();
   eve->EndChange();
   ASSERT_EQ(j["arr"].size(), 1u);
   EXPECT_EQ(j["arr"][0]["fMinPt"], 1);
   EXPECT_EQ(j["arr"][0]["fMaxPt"], 5);
   ASSERT_EQ(j["arr"][0]["render_data"]["entries"].size(), 1u);
   for (int k = 0; k < 6; ++k)
      EXPECT_EQ((At<Int_t>(bin.data(), 16 * (1 + k) + 12) & ZL::kSF_Visible) != 0, (bool)visible()[k])
         << "stroke " << k;

   // The eta range combines with the pT range.
   ts->SelectByEta(-1, 1);
   EXPECT_EQ(visible(), std::vector<bool>({false, false, true, false, false, false}));
   EXPECT_EQ(ts->GetMinEta(), -1);

   // Opening both ranges shows every track; the polyline stays hidden.
   ts->SelectByPt(0, 1e9);
   ts->SelectByEta(-10, 10);
   EXPECT_EQ(visible(), std::vector<bool>({true, true, true, true, true, false}));

   // A selection that changes no stroke stamps the core JSON only.
   eve->BeginChange();
   ts->SelectByPt(0, 2e9);
   EXPECT_EQ(ts->GetChangeBits(), REX::REveElement::kCBCoreJson);
   eve->EndChange();

   // Reset forgets the kinematics.
   ts->Reset();
   EXPECT_EQ(ts->GetLimPt(), 0);
   EXPECT_EQ(ts->GetLimEta(), 0);
}

// A stroke is visible when SetStrokeVisible() left it on and it is inside the
// kinematic ranges; neither overrides the other, in either order. A stroke
// added after a selection is inside the ranges until the next one.
TEST(REveTrackSet, CombinedVisibility)
{
   REX::REveManager::Create();
   auto prop = NewPropagator();
   TS ts("ts_vis", "", prop);
   for (double pt : {0.5, 1.5, 2.5, 4.0})
      ts.AddTrack(RecTrack(+1, pt, 0.3, 0.2));

   auto visible = [&]() {
      std::vector<bool> v;
      for (int k = 0; k < ts.GetNStrokes(); ++k)
         v.push_back(ts.GetStrokeVisible(k));
      return v;
   };

   // Item hidden and in range: hidden. Item visible and out of range: hidden.
   ts.SetStrokeVisible(1, false);
   ts.SelectByPt(1, 3);
   EXPECT_EQ(visible(), std::vector<bool>({false, false, true, false}));

   // A changed range does not bring back the hidden item.
   ts.SelectByPt(1, 5);
   EXPECT_EQ(visible(), std::vector<bool>({false, false, true, true}));

   // Showing an item outside the range keeps it hidden; inside, it shows.
   ts.SetStrokeVisible(0, true);
   ts.SetStrokeVisible(1, true);
   EXPECT_EQ(visible(), std::vector<bool>({false, true, true, true}));

   // Hiding an item inside the range hides it; opening the range keeps it hidden.
   ts.SetStrokeVisible(2, false);
   ts.SelectByPt(0, 1e9);
   EXPECT_EQ(visible(), std::vector<bool>({true, true, false, true}));

   // Both: item visible and in range.
   ts.SetStrokeVisible(2, true);
   EXPECT_EQ(visible(), std::vector<bool>({true, true, true, true}));

   // Added after a cut that excludes its pT: visible until the next selection.
   ts.SelectByPt(2, 5);
   const int k = ts.AddTrack(RecTrack(-1, 0.6, 1.0, 0.1));
   EXPECT_TRUE(ts.GetStrokeVisible(k));
   ts.SelectByPt(2, 5);
   EXPECT_FALSE(ts.GetStrokeVisible(k));

   // An index out of range throws on both sides.
   EXPECT_THROW(ts.GetStrokeVisible(ts.GetNStrokes()), std::out_of_range);
   EXPECT_THROW(ts.SetStrokeVisible(ts.GetNStrokes(), true), std::out_of_range);
}
