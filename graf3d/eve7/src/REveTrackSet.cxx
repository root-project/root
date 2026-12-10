// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveTrackSet.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveSelection.hxx>
#include <ROOT/REveUtil.hxx>
#include <ROOT/RLogger.hxx>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ROOT::Experimental;

using ZL = REveZLinesData;

/** \class REveTrackSet
\ingroup REve
A set of tracks drawn as one object. Each track is a stroke, a contiguous run
of cubic Hermite segments between control points that carry a position and a
unit direction; the client evaluates the curve in the vertex shader, so a
helix is drawn smooth from control points 30 degrees apart.

Unlike REveTrackList, whose tracks are elements, a set is one element: its
tracks are not addressable as elements, have no Ged page of their own and are
not projected into RhoZ or RPhi. The client draws the set as one ZLines object
from two textures, whatever the number of tracks.

The data are the three tables of RenderCore's ZLines, points, segments and
strokes, held and packed by REveZLinesData. BuildRenderData() writes them as
two texture entries, `pts` with the points and `tbl` with the header, strokes
and segments. A change of stroke colour or visibility rewrites `tbl` in place
and goes to the client as a kCBRenderEntries update, without the points.

Tracks are added from a propagated REveTrack, AddTrack(), whose propagator
gives each point its momentum direction and path length; from points with a
momentum at each, AddSpline(), as a simulated particle's recorded trajectory
or, with two points, a track between two states; from points alone,
AddSpline() without momenta, for which the client takes Catmull-Rom tangents
from the neighbour points; or as a polyline of straight segments,
AddPolyline().

A stroke is a snapshot of its track at the time it is added. The set keeps no
reference to the track, and the propagator rebuilds only the REveTrack elements
that refer to it, not the set, so changing either afterwards does not redraw
the set; Reset() and adding the tracks again does.

Secondary selection picks a stroke: the client maps the picked segment to its
stroke and calls NewShapePicked().

A stroke added from a track keeps the track's pT and pseudorapidity at its
first point; SelectByPt() and SelectByEta() show the strokes inside both ranges
and hide the others, as REveTrackList::SelectByPt() does for its tracks. A
stroke is drawn when it is inside both ranges and SetStrokeVisible() left it
on, so the kinematic selection and the visibility of a collection's items
combine. Strokes added after a selection are inside the ranges whatever their
kinematics until the next SelectByPt() or SelectByEta(), as tracks added to an
REveTrackList after its SelectByPt() are shown.
*/

namespace {

REveVectorD Unit(const REveVectorD &p)
{
   const double m = p.Mag();
   return m > 0 ? p * (1.0 / m) : REveVectorD();
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Constructor. Without a propagator a new one is made, owned by the set
/// through its reference count, as in REveTrackList.

REveTrackSet::REveTrackSet(const std::string &n, const std::string &t, REveTrackPropagator *prop) : REveElement(n, t)
{
   fMainColorPtr = &fLineColor;
   fPickable = kTRUE;
   fAlwaysSecSelect = kTRUE;

   if (!prop)
      prop = new REveTrackPropagator;
   SetPropagator(prop);
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor.

REveTrackSet::~REveTrackSet()
{
   SetPropagator(nullptr);
}

////////////////////////////////////////////////////////////////////////////////
/// Set the propagator AddTrack() uses for tracks that have none. The strokes
/// already added keep their shape: the set holds a reference count on the
/// propagator but is not one of the back references it rebuilds, so neither
/// this call nor a later change of the propagator redraws them.

void REveTrackSet::SetPropagator(REveTrackPropagator *prop)
{
   if (fPropagator == prop)
      return;
   if (fPropagator)
      fPropagator->DecRefCount();
   fPropagator = prop;
   if (fPropagator)
      fPropagator->IncRefCount();
}

////////////////////////////////////////////////////////////////////////////////
/// Remove all strokes, segments and points.

void REveTrackSet::Reset()
{
   fZLines.Clear();
   fTitles.clear();
   fPt.clear();
   fEta.clear();
   fItemVisible.clear();
   fInRange.clear();
   fLimPt = fLimEta = 0;
   fSelectedSet.clear();
   fHighlightedSet.clear();
   StampObjProps();
}

////////////////////////////////////////////////////////////////////////////////
/// Open a new stroke in the set's main colour, visible and inside the
/// kinematic ranges, starting at the next segment, with `seg_flags` on each of
/// its segments. Returns its index.

int REveTrackSet::BeginStroke(const std::string &title, int seg_flags)
{
   fTitles.push_back(title);
   fPt.push_back(std::numeric_limits<Float_t>::quiet_NaN());
   fEta.push_back(std::numeric_limits<Float_t>::quiet_NaN());
   fItemVisible.push_back(true);
   fInRange.push_back(true);
   return fZLines.BeginStroke(RGBA(GetMainColor()), ZL::kSF_Visible, seg_flags);
}

////////////////////////////////////////////////////////////////////////////////
/// Close the open stroke, see REveZLinesData::EndStroke(), and stamp the set
/// for a full update.

void REveTrackSet::EndStroke(int /* k */)
{
   fZLines.EndStroke();
   StampObjProps();
}

////////////////////////////////////////////////////////////////////////////////
/// Record the pT and pseudorapidity of stroke `k` from momentum `p`, for the
/// kinematic selection. A momentum along the axis has eta +-1e10, as
/// REveVector::Eta() gives, without its warning.

void REveTrackSet::SetStrokeKinematics(int k, const REveVectorD &p)
{
   const double pt = p.Perp();
   const double eta = pt > 0 ? p.Eta() : (p.fZ >= 0 ? 1e10 : -1e10);
   fPt[k] = pt;
   fEta[k] = eta;
   fLimPt = std::max(fLimPt, fPt[k]);
   fLimEta = std::max(fLimEta, std::abs(fEta[k]));
}

////////////////////////////////////////////////////////////////////////////////
/// Add a track propagated through its path marks, with its own propagator or,
/// if it has none, the set's; without either, with
/// REveTrackPropagator::fgDefault, as REveTrack::MakeTrack() does. The
/// track's own points are not used, so a track with locked or hand-set points
/// is drawn from its path marks. Each propagated point becomes a control point
/// with the momentum direction and the path length; consecutive points make
/// the segments, with arc lengths from the propagator's path lengths. Where a
/// daughter or reference path mark changes the momentum, the outgoing segment
/// starts at a second point at the same position, with the new direction and
/// the break flag, see REveZLinesData::AddPath(). A track whose vertex is
/// outside the bounds gives a stroke without segments, so that stroke indices
/// follow the order of the calls. Returns the stroke index.

int REveTrackSet::AddTrack(REveTrack &track)
{
   REveTrackPropagator *prop = track.GetPropagator() ? track.GetPropagator() : fPropagator;
   REveTrackPropagator &rTP = prop ? *prop : REveTrackPropagator::fgDefault;

   std::string title = track.GetTitle();
   if (title.empty())
      title = track.GetName();
   const int k = BeginStroke(title);
   SetStrokeKinematics(k, track.GetMomentum());

   std::vector<REveTrack::Kink_t> kinks;
   if (track.Propagate(rTP, &kinks)) {
      std::vector<REveTrackPropagator::HermitePoint> hp;
      rTP.FillHermite(hp);
      const std::vector<Double_t> &s = rTP.GetPathLengths();
      const int n = (int)hp.size();

      std::vector<REveVector> pos(n), dir(n);
      for (int i = 0; i < n; ++i) {
         pos[i].Set(hp[i].x, hp[i].y, hp[i].z);
         dir[i].Set(hp[i].dx, hp[i].dy, hp[i].dz);
      }
      std::vector<ZL::Kink> zk;
      for (auto &kk : kinks)
         zk.push_back({kk.fPoint, REveVector(Unit(kk.fP))});
      fZLines.AddPath(n, pos.data(), dir.data(), s.data(), &zk);
      rTP.ResetTrack();
   }

   EndStroke(k);
   return k;
}

////////////////////////////////////////////////////////////////////////////////
/// Add a track from reconstructed track parameters, propagated with the set's
/// propagator, or REveTrackPropagator::fgDefault when the set has none.
/// Returns the stroke index.

int REveTrackSet::AddTrack(const REveRecTrackD &rt)
{
   REveRecTrackD copy(rt);
   REveTrack track(&copy, fPropagator);
   return AddTrack(track);
}

////////////////////////////////////////////////////////////////////////////////
/// Add a smooth curve through `pts`, with no directions: the client takes the
/// tangents from the neighbour points, Catmull-Rom. The arc lengths are the
/// chords. The stroke has no kinematics, and the kinematic selection leaves it
/// alone. Fewer than two points give a stroke without segments, so that stroke
/// indices follow the order of the calls. Returns the stroke index.

int REveTrackSet::AddSpline(const std::vector<REveVectorD> &pts)
{
   const int k = BeginStroke("");
   fZLines.AddPath((int)pts.size(), pts.data());
   EndStroke(k);
   return k;
}

////////////////////////////////////////////////////////////////////////////////
/// Add a smooth curve through `pts` with the momentum at each point, as recorded
/// along a simulated particle's trajectory; with two points, a track between
/// two states. Each segment is a cubic Hermite whose tangents point along the
/// momenta at its two points; its chord is its arc length and the tangents'
/// magnitude. A point with zero momentum, as where a particle stops, has no
/// direction, and the client takes the direction of the chord between its
/// neighbour points, or of its one segment at an end of the path. The
/// kinematics for the selection are those of the first momentum. Fewer than
/// two points, or a different number of momenta and points, give a stroke
/// without segments and without kinematics, so that stroke indices follow the
/// order of the calls. Returns the stroke index.
///
/// The segments listed in `straight` get the straight flag and are drawn as
/// their chords, with a corner at each end. Segment i runs from point i to
/// point i + 1. Indices outside the path are ignored, and the order and
/// repeats of the indices do not matter. The list suits a trajectory on which
/// the caller has found segments that a curve along the momenta would not
/// follow, such as one holding a scattering or an interaction.

int REveTrackSet::AddSpline(const std::vector<REveVectorD> &pts, const std::vector<REveVectorD> &momenta,
                            const std::vector<int> &straight)
{
   const int k = BeginStroke("");
   const int n = (int)pts.size();
   if (n >= 2 && momenta.size() == pts.size()) {
      SetStrokeKinematics(k, momenta[0]);
      std::vector<REveVector> dir(n);
      for (int i = 0; i < n; ++i)
         dir[i].Set(Unit(momenta[i]));
      const int first = fZLines.GetNSegments();
      fZLines.AddPath(n, pts.data(), dir.data());
      // Without kinks or breaks, segment i of the path runs from point i to i + 1.
      for (int i : straight)
         if (i >= 0 && i + 1 < n)
            fZLines.RefSegment(first + i).flags |= ZL::kSegStraight;
   }
   EndStroke(k);
   return k;
}

////////////////////////////////////////////////////////////////////////////////
/// Add a polyline through `pts`, each segment drawn as its chord whatever its
/// neighbours. The arc lengths are the chords. A polyline has no kinematics,
/// and the kinematic selection leaves it alone. Fewer than two points give a
/// stroke without segments. Returns the stroke index.

int REveTrackSet::AddPolyline(const std::vector<REveVectorD> &pts)
{
   const int k = BeginStroke("", ZL::kSegStraight);
   fZLines.AddPath((int)pts.size(), pts.data());
   EndStroke(k);
   return k;
}

////////////////////////////////////////////////////////////////////////////////
/// The strokes changed colour or visibility: stamp the tables for an in-place
/// rewrite, sent without the points.

void REveTrackSet::StampStrokes()
{
   StampRenderEntry("tbl");
}

////////////////////////////////////////////////////////////////////////////////
/// Set the colour of stroke `k` to colour index `c`.

void REveTrackSet::SetStrokeColor(int k, Color_t c)
{
   if (k < 0 || k >= GetNStrokes()) {
      R__LOG_ERROR(REveLog()) << "REveTrackSet::SetStrokeColor(): no stroke " << k;
      return;
   }
   fZLines.RefStroke(k).rgba = RGBA(c);
   StampStrokes();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the colour of stroke `k` from its components.

void REveTrackSet::SetStrokeColorRGBA(int k, UChar_t r, UChar_t g, UChar_t b, UChar_t a)
{
   if (k < 0 || k >= GetNStrokes()) {
      R__LOG_ERROR(REveLog()) << "REveTrackSet::SetStrokeColorRGBA(): no stroke " << k;
      return;
   }
   fZLines.RefStroke(k).rgba = ((unsigned)r << 24) | ((unsigned)g << 16) | ((unsigned)b << 8) | (unsigned)a;
   StampStrokes();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the visibility of stroke `k`, for example from the visibility of its
/// collection item. The stroke is drawn when this is on and the stroke is
/// inside the kinematic ranges, see SelectByPt().

void REveTrackSet::SetStrokeVisible(int k, bool on)
{
   fItemVisible.at(k) = on;
   if (UpdateStrokeVisible(k))
      StampStrokes();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the visible flag of stroke `k` from its own visibility and the result of
/// the kinematic selection. Returns true when the flag changed.

bool REveTrackSet::UpdateStrokeVisible(int k)
{
   ZL::Stroke &st = fZLines.RefStroke(k);
   const bool on = fItemVisible[k] && fInRange[k];
   const int f = on ? (st.flags | ZL::kSF_Visible) : (st.flags & ~ZL::kSF_Visible);
   if (f == st.flags)
      return false;
   st.flags = f;
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Set the tooltip of stroke `k`. The tooltip is made on the server, so nothing
/// is sent to the client.

void REveTrackSet::SetStrokeTitle(int k, const std::string &title)
{
   fTitles.at(k) = title;
}

////////////////////////////////////////////////////////////////////////////////
/// Show the strokes whose pT is within [`min_pt`, `max_pt`] and whose eta is within
/// the range of SelectByEta(), and hide the other strokes that have
/// kinematics. A stroke hidden by SetStrokeVisible() stays hidden inside the
/// ranges, and a stroke outside them stays hidden whatever SetStrokeVisible()
/// sets. The two ranges are kept together so that a pT cut and an eta cut
/// combine. Strokes added after this call are inside the ranges until the
/// next call, as with REveTrackList::SelectByPt().

void REveTrackSet::SelectByPt(Float_t min_pt, Float_t max_pt)
{
   fMinPt = min_pt;
   fMaxPt = max_pt;
   ApplyKinematicSelection();
}

////////////////////////////////////////////////////////////////////////////////
/// Show the strokes whose eta is within [`min_eta`, `max_eta`] and whose pT is
/// within the range of SelectByPt(), see there.

void REveTrackSet::SelectByEta(Float_t min_eta, Float_t max_eta)
{
   fMinEta = min_eta;
   fMaxEta = max_eta;
   ApplyKinematicSelection();
}

////////////////////////////////////////////////////////////////////////////////
/// Test every stroke with kinematics against the two ranges and update its
/// visible flag from the result and its own visibility. Only the stroke flags
/// change, so the tables go as an in-place update, and only when a flag
/// changed; the ranges go in the core JSON, for the editor.

void REveTrackSet::ApplyKinematicSelection()
{
   bool changed = false;
   for (int k = 0; k < GetNStrokes(); ++k) {
      if (std::isnan(fPt[k]))
         continue;
      fInRange[k] = fPt[k] >= fMinPt && fPt[k] <= fMaxPt && fEta[k] >= fMinEta && fEta[k] <= fMaxEta;
      if (UpdateStrokeVisible(k))
         changed = true;
   }
   if (changed)
      StampStrokes();
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the main colour, and with it every stroke that still has the old main
/// colour, as REveTrackList does for its tracks.

void REveTrackSet::SetMainColor(Color_t c)
{
   const unsigned old_rgba = RGBA(GetMainColor()), new_rgba = RGBA(c);
   bool changed = false;
   for (int k = 0; k < GetNStrokes(); ++k) {
      ZL::Stroke &st = fZLines.RefStroke(k);
      if (st.rgba == old_rgba && old_rgba != new_rgba) {
         st.rgba = new_rgba;
         changed = true;
      }
   }
   REveElement::SetMainColor(c);
   if (changed)
      StampStrokes();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the line width, in pixels or in world units, see SetScreenWidth().
/// The client applies it without rebuilding the object.

void REveTrackSet::SetLineWidth(Float_t w)
{
   fLineWidth = w;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the width in pixels (true) or in world units (false).

void REveTrackSet::SetScreenWidth(Bool_t s)
{
   fScreenWidth = s;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the most quads per segment along the curve, at least 1. The client's
/// level of detail draws fewer where fewer suffice.

void REveTrackSet::SetSamples(Int_t n)
{
   fSamples = std::max(1, n);
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// The client picked stroke `strokeIdx`; select it in selection `selectionId`.

void REveTrackSet::NewShapePicked(int strokeIdx, Int_t selectionId, bool multi)
{
   auto selection = dynamic_cast<REveSelection *>(gEve->FindElementById(selectionId));
   if (!selection || strokeIdx < 0 || strokeIdx >= GetNStrokes())
      return;

   std::set<int> sset = {strokeIdx};
   RefSelectedSet() = sset;
   selection->NewElementPicked(GetElementId(), multi, true, sset);
}

////////////////////////////////////////////////////////////////////////////////
/// The titles of the strokes, one per line; a stroke without a title is named
/// by its index.

std::string REveTrackSet::GetHighlightTooltip(const std::set<int> &secondary_idcs) const
{
   if (secondary_idcs.empty())
      return REveElement::GetHighlightTooltip(secondary_idcs);

   std::string tt;
   for (int k : secondary_idcs) {
      if (!tt.empty())
         tt += "\n";
      if (k >= 0 && k < GetNStrokes() && !fTitles[k].empty())
         tt += fTitles[k];
      else
         tt += GetName() + " stroke " + std::to_string(k);
   }
   return tt;
}

////////////////////////////////////////////////////////////////////////////////
/// Write the core JSON: the width, its mode and the samples per segment, which
/// the client applies without a rebuild, the secondary-selection flag, and the
/// ranges of the kinematic selection, which only the editor reads.

Int_t REveTrackSet::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   Int_t ret = REveElement::WriteCoreJson(j, rnr_offset);

   j["fLineWidth"] = fLineWidth;
   j["fScreenWidth"] = fScreenWidth;
   j["fSamples"] = fSamples;
   j["fSecondarySelect"] = fAlwaysSecSelect;

   // JSON has no infinity: an unbounded end of a range is shown as the limit
   // over the strokes, rounded outwards, which selects the same strokes. The
   // limits go too, as the bounds of the editor's sliders: pT rounded up to a
   // whole number, eta to a tenth.
   const double lim_pt = std::ceil(fLimPt), lim_eta = std::ceil(10 * double(fLimEta)) / 10;
   j["fLimPt"] = lim_pt;
   j["fLimEta"] = lim_eta;
   j["fMinPt"] = fMinPt;
   j["fMaxPt"] = std::isinf(fMaxPt) ? lim_pt : fMaxPt;
   j["fMinEta"] = std::isinf(fMinEta) ? -lim_eta : fMinEta;
   j["fMaxEta"] = std::isinf(fMaxEta) ? lim_eta : fMaxEta;

   return ret;
}

////////////////////////////////////////////////////////////////////////////////
/// Write two texture entries, `pts` and `tbl`, see REveZLinesData::WriteEntries().
/// A set without segments has nothing to draw and builds no render data.

void REveTrackSet::BuildRenderData()
{
   if (GetNSegments() == 0)
      return;

   fRenderData = std::make_unique<REveRenderData>("makeTrackSet");
   fZLines.WriteEntries(*fRenderData);
}

////////////////////////////////////////////////////////////////////////////////
/// Refresh the entries named in `tags` in place: `tbl` is repacked from the
/// strokes and segments, `pts` from the points. Their sizes do not change, as
/// only colours and flags change. Without render data, everything is built.

void REveTrackSet::BuildRenderEntries(const std::set<std::string> &tags)
{
   if (!fRenderData || !fZLines.RefreshEntries(*fRenderData, tags))
      REveElement::BuildRenderEntries(tags);
}

////////////////////////////////////////////////////////////////////////////////
/// The bounding box of the control points. A segment between two of them
/// can reach past their box by its sagitta, under 3.5% of the radius of a
/// helix drawn with 30-degree steps.

void REveTrackSet::ComputeBBox()
{
   BBoxInit();
   for (auto &p : fZLines.RefPoints())
      BBoxCheckPoint(p.x, p.y, p.z);
}
