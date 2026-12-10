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
#include <ROOT/REveZLinesData.hxx>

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

protected:
   REveZLinesData fZLines;           ///<! Points, segments and strokes.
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

   int BeginStroke(const std::string &title, int seg_flags = 0);
   void EndStroke(int k);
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
   int AddSpline(const std::vector<REveVectorD> &pts);
   int AddSpline(const std::vector<REveVectorD> &pts, const std::vector<REveVectorD> &momenta,
                 const std::vector<int> &straight = {});
   int AddPolyline(const std::vector<REveVectorD> &pts);

   REveTrackPropagator *GetPropagator() const { return fPropagator; }
   void SetPropagator(REveTrackPropagator *prop);

   int GetNStrokes() const { return fZLines.GetNStrokes(); }
   int GetNSegments() const { return fZLines.GetNSegments(); }
   int GetNPoints() const { return fZLines.GetNPoints(); }
   const REveZLinesData &RefZLines() const { return fZLines; }

   static int SegBase(int n_strokes) { return REveZLinesData::SegBase(n_strokes); }

   void SetStrokeColor(int k, Color_t c);
   void SetStrokeColorRGBA(int k, UChar_t r, UChar_t g, UChar_t b, UChar_t a = 255);
   void SetStrokeVisible(int k, bool on);
   void SetStrokeTitle(int k, const std::string &title);
   unsigned GetStrokeRGBA(int k) const { return fZLines.RefStrokes().at(k).rgba; }
   bool GetStrokeVisible(int k) const { return fZLines.RefStrokes().at(k).flags & REveZLinesData::kSF_Visible; }
   const std::string &GetStrokeTitle(int k) const { return fTitles.at(k); }

   Float_t GetStrokePt(int k) const { return fPt.at(k); }
   Float_t GetStrokeEta(int k) const { return fEta.at(k); }

   void SelectByPt(Float_t min_pt, Float_t max_pt);    // MIR{}
   void SelectByEta(Float_t min_eta, Float_t max_eta); // MIR{}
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
   void SetSamples(Int_t n); // MIR{range=1:64}

   static unsigned RGBA(Color_t c) { return REveZLinesData::RGBA(c); }

   void NewShapePicked(int strokeIdx, Int_t selectionId, bool multi); // MIR{}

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
