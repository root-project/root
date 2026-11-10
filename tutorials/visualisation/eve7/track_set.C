/// \file
/// \ingroup tutorial_eve_7
/// A thousand tracks in a 3.8 T field drawn as one REveTrackSet: each track is
/// a stroke of cubic Hermite segments between control points 30 degrees
/// apart, evaluated on the GPU. Click a track to select it.
///
/// With `as_list = true` the same tracks are built as an REveTrackList of
/// REveTrack elements, one object each, for comparison.
///
/// hide_every(k), recolor_every(k, color) and show_all() change the strokes
/// of the running display, for example from the ROOT prompt.
///
/// \macro_code
///
/// \author Matevz Tadel

#include "TRandom3.h"
#include "TMath.h"
#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveTrackSet.hxx>

namespace REX = ROOT::Experimental;

REX::REveTrackSet *g_ts = nullptr;
REX::REveTrackList *g_tl = nullptr;

/// Visit stroke or track i for every k-th i.
template <typename F>
void for_every(int k, F f)
{
   if (k < 1)
      return;
   REX::REveManager::ChangeGuard ch;
   if (g_ts) {
      for (int i = 0; i < g_ts->GetNStrokes(); i += k)
         f(i, g_ts, nullptr);
   } else if (g_tl) {
      int i = 0;
      for (auto c : g_tl->RefChildren()) {
         if (i % k == 0)
            f(i, nullptr, (REX::REveTrack *)c);
         ++i;
      }
   }
}

void hide_every(int k)
{
   for_every(k, [](int i, REX::REveTrackSet *ts, REX::REveTrack *t) {
      if (ts)
         ts->SetStrokeVisible(i, false);
      else
         t->SetRnrSelf(false);
   });
}

void show_all()
{
   for_every(1, [](int i, REX::REveTrackSet *ts, REX::REveTrack *t) {
      if (ts)
         ts->SetStrokeVisible(i, true);
      else
         t->SetRnrSelf(true);
   });
}

void recolor_every(int k, Color_t c)
{
   for_every(k, [c](int i, REX::REveTrackSet *ts, REX::REveTrack *t) {
      if (ts)
         ts->SetStrokeColor(i, c);
      else
         t->SetMainColor(c);
   });
}

void track_set(bool as_list = false)
{
   auto eveMng = REX::REveManager::Create();
   eveMng->AllowMultipleRemoteConnections(false, false);

   const double B = 3.8;
   auto prop = new REX::REveTrackPropagator("Propagator");
   prop->SetMagFieldObj(new REX::REveMagFieldConst(0, 0, B));
   // Control points every 30 degrees of turning; the step limits by distance
   // are lifted so that the angle alone sets them.
   prop->SetMaxAng(30);
   prop->SetDelta(1e9);
   prop->SetMaxStep(1e9);
   prop->SetMaxR(120);
   prop->SetMaxZ(300);

   if (as_list) {
      g_tl = new REX::REveTrackList("Tracks", prop);
      eveMng->GetEventScene()->AddElement(g_tl);
   } else {
      g_ts = new REX::REveTrackSet("Tracks", "", prop);
      eveMng->GetEventScene()->AddElement(g_ts);
   }

   TRandom3 rnd(1);
   const int n_tracks = 1000;
   for (int i = 0; i < n_tracks; ++i) {
      const int q = rnd.Integer(2) ? 1 : -1;
      const double pt = rnd.Uniform(0.3, 5);
      const double eta = rnd.Uniform(-2, 2);
      const double phi = rnd.Uniform(0, TMath::TwoPi());

      REX::REveRecTrackD rt;
      rt.fSign = q;
      rt.fV.Set(0, 0, 0);
      rt.fP.Set(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta));

      REX::REveTrack *track = new REX::REveTrack(&rt, prop);
      track->SetName(Form("Track %d", i));
      track->SetTitle(Form("Track %d\ncharge %+d, pT %.2f GeV, eta %.2f, phi %.2f", i, q, pt, eta, phi));
      track->SetMainColor(q > 0 ? kRed : kCyan);

      if (i % 10 == 0) {
         // A daughter on the helix, at a turning angle that keeps it within
         // 40 cm of the axis, taking 30% of pT sideways.
         const double R = pt / (REX::REveTrackPropagator::fgkB2C * B);
         const double a = std::min(1.0, 40 / R);
         const double lam = std::sinh(eta);
         const REX::REveVectorD e2(std::cos(phi), std::sin(phi), 0);
         const REX::REveVectorD e3(q * std::sin(phi), -q * std::cos(phi), 0);
         const REX::REveVectorD v =
            e2 * (R * std::sin(a)) + e3 * (R * (1 - std::cos(a))) + REX::REveVectorD(0, 0, R * lam * a);
         const REX::REveVectorD side = e3 * std::cos(a) - e2 * std::sin(a);
         track->AddPathMark(REX::REvePathMarkD(REX::REvePathMarkD::kDaughter, v, side * (0.3 * pt)));
      }

      if (as_list) {
         track->MakeTrack();
         g_tl->AddElement(track);
      } else {
         const int k = g_ts->AddTrack(*track);
         g_ts->SetStrokeColor(k, track->GetMainColor());
         g_ts->SetStrokeTitle(k, track->GetTitle());
         delete track;
      }
   }

   eveMng->Show();
}
