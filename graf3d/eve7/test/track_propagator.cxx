// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// Per-point records of REveTrackPropagator (position, momentum, cumulative path
// length) and their use as control points of cubic Hermite segments.

#include "gtest/gtest.h"

#include <ROOT/REveTrackPropagator.hxx>

#include "TMath.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace REX = ROOT::Experimental;

namespace {

const double kB = 3.8;  // field along +z
const double kPt = 1.0; // GeV
const double kPhi0 = 0.3;

/// Gives the tests the propagator's records in double precision.
class TestPropagator : public REX::REveTrackPropagator {
public:
   TestPropagator() : REX::REveTrackPropagator("test")
   {
      SetMagField(0, 0, kB);
      SetMaxR(1e4);
      SetMaxZ(1e4);
   }
   const std::vector<REX::REveVector4D> &Points() const { return fPoints; }
   const std::vector<REX::REveVectorD> &Momenta() const { return fMomenta; }
};

/// Analytic helix from the origin in a uniform field kB along +z, as a function
/// of the transverse turning angle phi.
struct Helix {
   double fR;   // transverse radius
   double fLam; // pz / pt
   REX::REveVectorD fE2, fE3, fZ{0, 0, 1};
   REX::REveVectorD fP0;

   Helix(int charge, double eta, double pt = kPt)
   {
      fR = pt / (REX::REveTrackPropagator::fgkB2C * kB);
      fLam = std::sinh(eta);
      fE2.Set(std::cos(kPhi0), std::sin(kPhi0), 0);
      // Lorentz force direction for v x B with B along +z: -q (z x e2).
      fE3.Set(charge * std::sin(kPhi0), -charge * std::cos(kPhi0), 0);
      fP0.Set(pt * std::cos(kPhi0), pt * std::sin(kPhi0), pt * fLam);
   }

   double Stretch() const { return std::sqrt(1 + fLam * fLam); } // ds / (R dphi) = 1 / cos(dip)

   REX::REveVectorD Pos(double phi) const
   {
      return fE2 * (fR * std::sin(phi)) + fE3 * (fR * (1 - std::cos(phi))) + fZ * (fR * fLam * phi);
   }
   REX::REveVectorD Dir(double phi) const
   {
      return (fE2 * std::cos(phi) + fE3 * std::sin(phi) + fZ * fLam) * (1 / Stretch());
   }
   double PathLen(double phi) const { return fR * phi * Stretch(); }
   double PhiAtS(double s) const { return s / (fR * Stretch()); }
   double PhiAtZ(double z) const { return z / (fR * fLam); }
};

REX::REveVectorD Vec(const REX::REveVector4D &v)
{
   return REX::REveVectorD(v.fX, v.fY, v.fZ);
}

REX::REveVectorD Unit(const REX::REveVectorD &p)
{
   return p * (1 / p.Mag());
}

void Propagate(TestPropagator &prop, int charge, const Helix &h)
{
   prop.InitTrack(REX::REveVectorD(0, 0, 0), charge);
   REX::REveVectorD p = h.fP0;
   prop.GoToBounds(p);
}

/// Propagator set up for Hermite control points every 30 degrees.
void SetHermiteSteps(TestPropagator &prop)
{
   prop.SetMaxAng(30);
   prop.SetDelta(1e9);
   prop.SetMaxStep(1e9);
   prop.SetMaxOrbs(2);
}

} // namespace

// Records of the helix stepper against the analytic helix, both charges.
TEST(REveTrackPropagator, HelixRecords)
{
   for (int charge : {+1, -1}) {
      const Helix h(charge, charge > 0 ? 1.0 : -1.0);
      TestPropagator prop;
      SetHermiteSteps(prop);
      Propagate(prop, charge, h);

      const auto &pts = prop.Points();
      const auto &moms = prop.Momenta();
      const auto &s = prop.GetPathLengths();
      ASSERT_GE(pts.size(), 25u); // two orbits at 30 degrees
      ASSERT_EQ(moms.size(), pts.size());
      ASSERT_EQ(s.size(), pts.size());
      EXPECT_EQ(s[0], 0);

      std::vector<REX::REveTrackPropagator::HermitePoint> hp;
      prop.FillHermite(hp);
      ASSERT_EQ(hp.size(), pts.size());

      double prev_phi = 0;
      for (size_t i = 0; i < pts.size(); ++i) {
         const double phi = h.PhiAtZ(pts[i].fZ);
         EXPECT_NEAR((Vec(pts[i]) - h.Pos(phi)).Mag(), 0, 1e-6) << "charge " << charge << " point " << i;
         EXPECT_NEAR((Unit(moms[i]) - h.Dir(phi)).Mag(), 0, 1e-6) << "charge " << charge << " point " << i;
         if (i > 0) {
            EXPECT_NEAR(s[i] / h.PathLen(phi), 1, 1e-6) << "charge " << charge << " point " << i;
            EXPECT_NEAR(phi - prev_phi, 30 * TMath::DegToRad(), 1e-9) << "charge " << charge << " step " << i;
         }
         prev_phi = phi;

         // The Hermite output carries the same record in float.
         const REX::REveVectorD d = h.Dir(phi);
         EXPECT_NEAR(hp[i].dx, d.fX, 1e-6);
         EXPECT_NEAR(hp[i].dy, d.fY, 1e-6);
         EXPECT_NEAR(hp[i].dz, d.fZ, 1e-6);
         EXPECT_EQ(hp[i].x, (float)pts[i].fX);
         EXPECT_EQ(hp[i].param, (float)s[i]);
         EXPECT_EQ(hp[i].W, 1.f);
         EXPECT_EQ(hp[i].S, 0.f);
      }
   }
}

// The Runge-Kutta stepper against the helix stepper, both forced to 5 cm steps of
// arc length by fMaxStep, so that their points are at the same s.
TEST(REveTrackPropagator, RungeKuttaVsHelix)
{
   const int charge = +1;
   const Helix h(charge, 1.0);

   TestPropagator hel, rk;
   for (auto *prop : {&hel, &rk}) {
      prop->SetMaxStep(5);
      prop->SetMaxOrbs(1);
   }
   rk.SetStepper(REX::REveTrackPropagator::kRungeKutta);
   Propagate(hel, charge, h);
   Propagate(rk, charge, h);

   const size_t n = std::min(hel.Points().size(), rk.Points().size());
   ASSERT_GE(n, 100u);
   double max_dpos = 0, max_ddir = 0;
   for (size_t i = 0; i < n; ++i) {
      ASSERT_NEAR(rk.GetPathLengths()[i], hel.GetPathLengths()[i], 1e-9 * (1 + hel.GetPathLengths()[i]));
      const double dpos = (Vec(rk.Points()[i]) - Vec(hel.Points()[i])).Mag();
      const double ddir = (Unit(rk.Momenta()[i]) - Unit(hel.Momenta()[i])).Mag();
      max_dpos = std::max(max_dpos, dpos);
      max_ddir = std::max(max_ddir, ddir);
      EXPECT_LT(dpos, 1e-4) << "point " << i << " s = " << hel.GetPathLengths()[i];
      EXPECT_LT(ddir, 1e-5) << "point " << i << " s = " << hel.GetPathLengths()[i];
   }
   // clang-format off
   printf("[track_propagator] RK vs helix over %zu points, s to %.1f cm: max |dpos| = %.3g cm, max |ddir| = %.3g\n",
          n, hel.GetPathLengths()[n - 1], max_dpos, max_ddir);
   // clang-format on
}

// The cubic Hermite segment from two consecutive records, with the arc length
// as the tangent magnitude, against the analytic helix at mid-arc.
TEST(REveTrackPropagator, HermiteMidpoint)
{
   const int charge = -1;
   const Helix h(charge, -1.0);
   TestPropagator prop;
   SetHermiteSteps(prop);
   Propagate(prop, charge, h);

   std::vector<REX::REveTrackPropagator::HermitePoint> hp;
   prop.FillHermite(hp);
   const auto &s = prop.GetPathLengths();
   ASSERT_GE(hp.size(), 25u);

   const double dalpha = 30 * TMath::DegToRad();
   const double bound = h.fR * std::pow(dalpha, 4) / 384 * 1.1;
   double max_err = 0, min_chord_err = 1e99;
   for (size_t i = 0; i + 1 < hp.size(); ++i) {
      const REX::REveVectorD p0(hp[i].x, hp[i].y, hp[i].z), p1(hp[i + 1].x, hp[i + 1].y, hp[i + 1].z);
      const REX::REveVectorD d0(hp[i].dx, hp[i].dy, hp[i].dz), d1(hp[i + 1].dx, hp[i + 1].dy, hp[i + 1].dz);
      const double L = s[i + 1] - s[i];

      const REX::REveVectorD P = p1 - p0;
      const REX::REveVectorD Q = d0 * L;
      const REX::REveVectorD R = d1 * L - P * 2.0 + Q;
      const REX::REveVectorD c2 = P - Q - R;
      const REX::REveVectorD mid = p0 + Q * 0.5 + c2 * 0.25 + R * 0.125;

      const REX::REveVectorD exact = h.Pos(h.PhiAtS(s[i] + L / 2));
      const double err = (mid - exact).Mag();
      const double chord_err = ((p0 + p1) * 0.5 - exact).Mag();
      max_err = std::max(max_err, err);
      min_chord_err = std::min(min_chord_err, chord_err);
      EXPECT_LT(err, bound) << "segment " << i;
      EXPECT_GT(chord_err, err) << "segment " << i;
   }
   EXPECT_GT(min_chord_err, bound);
   printf("[track_propagator] Hermite midpoint, 30 deg steps, R = %.4f cm: max error %.6g cm, bound %.6g cm "
          "(R dalpha^4/384 = %.6g); chord midpoint error >= %.6g cm\n",
          h.fR, max_err, bound, bound / 1.1, min_chord_err);
}

// A track that leaves through MaxR or MaxZ: the points before the last are
// inside the bounds, and the last one is on the bound crossed first, inside
// the other, and on the helix, with the helix tangent there, the start
// momentum's magnitude and the arc length to it. The helix stepper takes
// 30-degree steps, where the chord of the overshooting step is up to 15 cm off
// the helix; at eta 0.8 and pT 1 one step crosses MaxZ and then MaxR. The
// Runge-Kutta stepper takes 5 cm steps, where the chord is up to 0.036 cm off
// the helix, and finds the crossing on its own step as close to the helix as
// its other points.
TEST(REveTrackPropagator, BoundCrossing)
{
   using TP = REX::REveTrackPropagator;
   const double maxR = 120, maxZ = 100;
   struct Case {
      const char *fName;
      TP::EStepper_e fStepper;
      double fEta;
      std::vector<double> fPt;
      double fPos, fDir, fRelLen; // tolerances on the last point
   };
   // clang-format off
   const std::vector<Case> cases = {
      {"helix, MaxR",          TP::kHelix,      0.5, {1, 2, 5}, 1e-9, 1e-9, 1e-11},
      {"helix, MaxZ",          TP::kHelix,      2.0, {1, 2, 5}, 1e-9, 1e-9, 1e-11},
      {"helix, MaxZ and MaxR", TP::kHelix,      0.8, {1},       1e-9, 1e-9, 1e-11},
      {"Runge-Kutta, MaxR",    TP::kRungeKutta, 0.5, {1, 2, 5}, 1e-3, 1e-5, 1e-5},
      {"Runge-Kutta, MaxZ",    TP::kRungeKutta, 2.0, {1, 2, 5}, 1e-3, 1e-5, 1e-5},
   };
   // clang-format on
   for (const auto &c : cases) {
      for (double pt : c.fPt) {
         for (int charge : {+1, -1}) {
            SCOPED_TRACE(testing::Message() << c.fName << ", pT " << pt << ", charge " << charge);
            const Helix h(charge, c.fEta * charge, pt);
            TestPropagator prop;
            if (c.fStepper == TP::kHelix) {
               SetHermiteSteps(prop);
            } else {
               prop.SetStepper(c.fStepper);
               prop.SetMaxStep(5);
            }
            prop.SetMaxR(maxR);
            prop.SetMaxZ(maxZ);
            Propagate(prop, charge, h);

            const auto &pts = prop.Points();
            const size_t n = pts.size() - 1;
            ASSERT_GE(n, 1u);
            for (size_t i = 0; i < n; ++i) {
               ASSERT_LT(pts[i].Perp(), maxR) << "point " << i;
               ASSERT_LT(std::abs(pts[i].fZ), maxZ) << "point " << i;
            }

            const double phi = h.PhiAtZ(pts[n].fZ);
            EXPECT_NEAR(std::max(pts[n].Perp() - maxR, std::abs(pts[n].fZ) - maxZ), 0, 1e-6);
            EXPECT_NEAR((Vec(pts[n]) - h.Pos(phi)).Mag(), 0, c.fPos);
            EXPECT_NEAR((Unit(prop.Momenta()[n]) - h.Dir(phi)).Mag(), 0, c.fDir);
            EXPECT_NEAR(prop.Momenta()[n].Mag() / h.fP0.Mag(), 1, 1e-12);
            EXPECT_NEAR(prop.GetPathLengths()[n] / h.PathLen(phi), 1, c.fRelLen);
         }
      }
   }
}

// A reference mark on the helix, or a line segment across it, closer than one
// 30-degree step: the leg has one record, at the mark or on the segment, with
// the helix tangent and the arc length at the fraction of the step that
// reaches it, and the momentum handed back is the one the leg started with.
// For a mark the fraction is that of its helix angle. For a segment the record
// is the point of the segment closest to the step's chord, and the fraction is
// that of its projection on the chord.
TEST(REveTrackPropagator, MarkWithinFirstStep)
{
   const int charge = +1;
   const Helix h(charge, 1.0);
   const double step = 30 * TMath::DegToRad();
   struct Case {
      const char *fName;
      double fDeg;
      bool fSegment;
   };
   // clang-format off
   const std::vector<Case> cases = {
      {"mark at 5 deg",      5, false},
      {"mark at 10 deg",    10, false},
      {"mark at 20 deg",    20, false},
      {"segment at 10 deg", 10, true},
      {"segment at 20 deg", 20, true},
   };
   // clang-format on
   for (const auto &c : cases) {
      SCOPED_TRACE(c.fName);
      const double phi = c.fDeg * TMath::DegToRad();
      TestPropagator prop;
      SetHermiteSteps(prop);
      prop.InitTrack(REX::REveVectorD(0, 0, 0), charge);
      REX::REveVectorD p = h.fP0;

      double phi_rec = phi;
      if (!c.fSegment) {
         REX::REveVectorD mark = h.Pos(phi);
         ASSERT_TRUE(prop.GoToVertex(mark, p));
         ASSERT_EQ(prop.Points().size(), 2u);
         const REX::REveVectorD v = Vec(prop.Points()[1]);
         EXPECT_EQ(v.fX, mark.fX);
         EXPECT_EQ(v.fY, mark.fY);
         EXPECT_EQ(v.fZ, mark.fZ);
      } else {
         // A segment through the helix at phi, transverse to it.
         const REX::REveVectorD d = h.Dir(phi);
         const REX::REveVectorD u = Unit(REX::REveVectorD(-d.fY, d.fX, 0));
         const REX::REveVectorD s0 = h.Pos(phi) - u * 5.0;
         ASSERT_TRUE(prop.GoToLineSegment(s0, u * 10.0, p));
         ASSERT_EQ(prop.Points().size(), 2u);
         const REX::REveVectorD v = Vec(prop.Points()[1]);
         EXPECT_NEAR((v - s0).Cross(u).Mag(), 0, 1e-9);
         const REX::REveVectorD chord = h.Pos(step);
         phi_rec = step * chord.Dot(v) / chord.Mag2();
      }
      EXPECT_NEAR((Unit(prop.Momenta()[1]) - h.Dir(phi_rec)).Mag(), 0, 1e-9);
      EXPECT_NEAR(prop.GetPathLengths()[1], h.PathLen(phi_rec), 1e-9);
      EXPECT_EQ(p.fX, h.fP0.fX);
      EXPECT_EQ(p.fY, h.fP0.fY);
      EXPECT_EQ(p.fZ, h.fP0.fZ);
   }
}

// A leg to a mark off the helix, then on to the bounds. The record at the end
// of the leg is the mark. Every point of the leg is the helix point shifted by
// off * fT, and every direction, the first point's included, is the tangent of
// that sheared curve, the helix tangent plus off dT/ds. The first momentum
// keeps the magnitude of the start momentum, and the path length grows along
// the whole track.
TEST(REveTrackPropagator, MarkOffHelix)
{
   const int charge = +1;
   const Helix h(charge, 1.0);
   TestPropagator prop;
   SetHermiteSteps(prop);
   prop.InitTrack(REX::REveVectorD(0, 0, 0), charge);
   REX::REveVectorD p = h.fP0;
   REX::REveVectorD mark = h.Pos(1.5) + REX::REveVectorD(0.2, -0.1, 0.15);
   ASSERT_TRUE(prop.GoToVertex(mark, p));

   const auto &pts = prop.Points();
   const auto &moms = prop.Momenta();
   const auto &s = prop.GetPathLengths();
   const size_t i_mark = pts.size() - 1;
   ASSERT_GE(i_mark, 3u); // two full steps and the fractional one
   EXPECT_NEAR((Vec(pts[i_mark]) - mark).Mag(), 0, 1e-9);

   // Point 1 ends a full step, so its unsheared position is the helix at 30 degrees.
   const REX::REveVectorD off = (Vec(pts[1]) - h.Pos(30 * TMath::DegToRad())) * (1 / pts[1].fT);
   const REX::REveVectorD shear = off * (std::abs(h.fLam) / h.Stretch()); // off dT/ds
   ASSERT_GT(shear.Mag(), 1e-3);

   EXPECT_NEAR((Unit(moms[0]) - Unit(h.Dir(0) + shear)).Mag(), 0, 1e-9);
   EXPECT_NEAR(moms[0].Mag(), h.fP0.Mag(), 1e-12);
   for (size_t i = 1; i <= i_mark; ++i) {
      const REX::REveVectorD u = Vec(pts[i]) - off * pts[i].fT;
      const double phi = h.PhiAtZ(u.fZ);
      EXPECT_NEAR((u - h.Pos(phi)).Mag(), 0, 1e-9) << "point " << i;
      EXPECT_NEAR((Unit(moms[i]) - Unit(h.Dir(phi) + shear)).Mag(), 0, 1e-9) << "point " << i;
   }

   // On to the bounds with the momentum less a daughter's.
   p -= REX::REveVectorD(0.1, 0.05, 0.0);
   prop.GoToBounds(p);
   ASSERT_EQ(moms.size(), pts.size());
   ASSERT_EQ(s.size(), pts.size());
   ASSERT_GT(pts.size(), i_mark + 10);
   for (size_t i = 1; i < s.size(); ++i)
      EXPECT_GT(s[i], s[i - 1]) << "point " << i;
}
