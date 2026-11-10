// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveTrackSet
#define ROOT7_REveTrackSet

#include <ROOT/REveElement.hxx>
#include <ROOT/REveSecondarySelectable.hxx>
#include <ROOT/REveVector.hxx>
#include <ROOT/REveVSDStructs.hxx>

#include <limits>
#include <set>
#include <string>
#include <vector>

namespace ROOT {
namespace Experimental {

class REveTrack;
class REveTrackPropagator;

////////////////////////////////////////////////////////////////////////////////
/// REveTrackSet
/// A set of tracks drawn as one object: strokes of cubic Hermite segments.
////////////////////////////////////////////////////////////////////////////////

class REveTrackSet : public REveElement, public REveSecondarySelectable {
   REveTrackSet(const REveTrackSet &) = delete;
   REveTrackSet &operator=(const REveTrackSet &) = delete;

public:
   /// A control point, three RGBA32F texels of the points texture.
   struct Point {
      float x, y, z, W;        // position; width scale, 1 = the set's width
      float dx, dy, dz, S;     // unit direction, zero = none given; dW/dt
      float nx, ny, nz, param; // ribbon vector, zero = camera-facing; path length
   };
   /// A cubic Hermite segment between two points, two RGBA32I texels of the tables texture.
   struct Segment {
      int i0, i1; // points at t = 0 and t = 1
      float L;    // arc length, the tangents' magnitude
      int stroke; // the stroke the segment belongs to
      int iPrev;  // the point before i0, -1 for none
      int iNext;  // the point after i1, -1 for none
      int flags;  // ESegFlags_e
      int spare;
   };
   /// A stroke, one track: a contiguous range of segments, one RGBA32I texel.
   struct Stroke {
      int firstSeg, nSeg;
      unsigned rgba; // 0xRRGGBBAA
      int flags;     // EStrokeFlags_e
   };

   enum EStrokeFlags_e {
      kSF_Visible = BIT(0)
   };
   enum ESegFlags_e {
      kSegBreak = BIT(0),
      kSegCapStart = BIT(1),
      kSegCapEnd = BIT(2)
   };

   static constexpr int kTablesVersion = 1;

protected:
   std::vector<Point> fPoints;       ///<!
   std::vector<Segment> fSegments;   ///<!
   std::vector<Stroke> fStrokes;     ///<!
   std::vector<std::string> fTitles; ///<! Tooltip of each stroke.
   std::vector<Float_t> fPt;         ///<! pT of each stroke at its first point, NaN without kinematics.
   std::vector<Float_t> fEta;        ///<! Pseudorapidity of each stroke, NaN without kinematics.
   std::vector<bool> fItemVisible;   ///<! Visibility of each stroke as set by SetStrokeVisible().
   std::vector<bool> fInRange;       ///<! Whether each stroke passed the last kinematic selection.

   REveTrackPropagator *fPropagator{nullptr}; // Propagator for AddTrack(); owned through its reference count.

   Color_t fLineColor{kGreen}; // Main colour, the colour of new strokes.
   Float_t fLineWidth{2};      // Full width, pixels or world units.
   Bool_t fScreenWidth{kTRUE}; // Width in pixels, else in world units.
   Int_t fSamples{8};          // Most quads per segment.

   // The kinematic selection, see SelectByPt(); unbounded until it is set.
   Float_t fMinPt{0};
   Float_t fMaxPt{std::numeric_limits<Float_t>::infinity()};
   Float_t fMinEta{-std::numeric_limits<Float_t>::infinity()};
   Float_t fMaxEta{std::numeric_limits<Float_t>::infinity()};
   Float_t fLimPt{0};  // Highest pT of the strokes.
   Float_t fLimEta{0}; // Highest |eta| of the strokes.

   int BeginStroke(const std::string &title);
   void EndStroke(int k);
   void PackTables(Int_t *t) const;
   void StampStrokes();
   void SetStrokeKinematics(int k, const REveVectorD &p);
   bool UpdateStrokeVisible(int k);
   void ApplyKinematicSelection();

public:
   REveTrackSet(const std::string &n = "REveTrackSet", const std::string &t = "", REveTrackPropagator *prop = nullptr);
   ~REveTrackSet() override;

   void Reset();

   int AddTrack(REveTrack &track);
   int AddTrack(const REveRecTrackD &rt);
   int AddSegmentTrack(const REveVectorD &x0, const REveVectorD &p0, const REveVectorD &x1, const REveVectorD &p1);
   int AddPolyline(const std::vector<REveVectorD> &pts);

   REveTrackPropagator *GetPropagator() const { return fPropagator; }
   void SetPropagator(REveTrackPropagator *prop);

   int GetNStrokes() const { return (int)fStrokes.size(); }
   int GetNSegments() const { return (int)fSegments.size(); }
   int GetNPoints() const { return (int)fPoints.size(); }
   const std::vector<Point> &RefPoints() const { return fPoints; }
   const std::vector<Segment> &RefSegments() const { return fSegments; }
   const std::vector<Stroke> &RefStrokes() const { return fStrokes; }

   /// The texel where the segments start in the tables texture: after the
   /// header and the strokes, on an even texel.
   static int SegBase(int n_strokes) { return (1 + n_strokes) + ((1 + n_strokes) & 1); }

   void SetStrokeColor(int k, Color_t c);
   void SetStrokeColorRGBA(int k, UChar_t r, UChar_t g, UChar_t b, UChar_t a = 255);
   void SetStrokeVisible(int k, bool on);
   void SetStrokeTitle(int k, const std::string &title);
   unsigned GetStrokeRGBA(int k) const { return fStrokes.at(k).rgba; }
   bool GetStrokeVisible(int k) const { return fStrokes.at(k).flags & kSF_Visible; }
   const std::string &GetStrokeTitle(int k) const { return fTitles.at(k); }

   Float_t GetStrokePt(int k) const { return fPt.at(k); }
   Float_t GetStrokeEta(int k) const { return fEta.at(k); }

   void SelectByPt(Float_t min_pt, Float_t max_pt);
   void SelectByEta(Float_t min_eta, Float_t max_eta);
   Float_t GetMinPt() const { return fMinPt; }
   Float_t GetMaxPt() const { return fMaxPt; }
   Float_t GetMinEta() const { return fMinEta; }
   Float_t GetMaxEta() const { return fMaxEta; }
   Float_t GetLimPt() const { return fLimPt; }
   Float_t GetLimEta() const { return fLimEta; }

   void SetMainColor(Color_t c) override;

   Float_t GetLineWidth() const { return fLineWidth; }
   void SetLineWidth(Float_t w);
   Bool_t GetScreenWidth() const { return fScreenWidth; }
   void SetScreenWidth(Bool_t s);
   Int_t GetSamples() const { return fSamples; }
   void SetSamples(Int_t n);

   static unsigned RGBA(Color_t c);

   void NewShapePicked(int strokeIdx, Int_t selectionId, bool multi);

   using REveElement::GetHighlightTooltip;
   std::string GetHighlightTooltip(const std::set<int> &secondary_idcs) const override;

   Int_t WriteCoreJson(REveJson &j, Int_t rnr_offset) override;
   void BuildRenderData() override;
   void BuildRenderEntries(const std::set<std::string> &tags) override;
   void ComputeBBox() override;
};

} // namespace Experimental
} // namespace ROOT

#endif
