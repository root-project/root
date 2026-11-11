// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveZLinesData
#define ROOT7_REveZLinesData

#include <ROOT/REveVector.hxx>

#include "Rtypes.h"

#include <set>
#include <string>
#include <vector>

namespace ROOT {
namespace Experimental {

class REveRenderData;

////////////////////////////////////////////////////////////////////////////////
/// REveZLinesData
/// Points, segments and strokes of RenderCore's ZLines, and their packing
/// into the two textures the client draws them from.
////////////////////////////////////////////////////////////////////////////////

class REveZLinesData {
public:
   /// A control point, three RGBA32F texels of the points texture.
   struct Point {
      float x, y, z, W;        // position; width scale, 1 = the drawing's width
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
   /// A stroke: a contiguous range of segments, one RGBA32I texel.
   struct Stroke {
      int firstSeg, nSeg;
      unsigned rgba; // 0xRRGGBBAA
      int flags;     // EStrokeFlags_e
   };
   /// A point of a path where the direction jumps, see AddPath().
   struct Kink {
      int fPoint;      // index of the point in the path
      REveVector fDir; // unit direction of the segment that starts there
   };

   // clang-format off
   enum EStrokeFlags_e { kSF_Visible = BIT(0) };
   enum ESegFlags_e { kSegBreak = BIT(0), kSegCapStart = BIT(1), kSegCapEnd = BIT(2), kSegStraight = BIT(3) };
   // clang-format on

   static constexpr int kTablesVersion = 1;

protected:
   std::vector<Point> fPoints;
   std::vector<Segment> fSegments;
   std::vector<Stroke> fStrokes;
   int fSegFlags{0}; // ORed into every segment of the open stroke

public:
   void Clear();

   int BeginStroke(unsigned rgba, int flags = kSF_Visible, int seg_flags = 0);
   void EndStroke();

   int AddPoint(const Point &p);
   void AddSegment(const Segment &s);

   template <typename TT>
   void AddPath(int n, const REveVectorT<TT> *pos, const REveVector *dir = nullptr, const Double_t *s = nullptr,
                const std::vector<Kink> *kinks = nullptr, const std::vector<int> *breaks = nullptr);

   static Point MakePoint(const REveVectorD &x, const REveVectorD &d, double s);

   int GetNStrokes() const { return (int)fStrokes.size(); }
   int GetNSegments() const { return (int)fSegments.size(); }
   int GetNPoints() const { return (int)fPoints.size(); }
   const std::vector<Point> &RefPoints() const { return fPoints; }
   const std::vector<Segment> &RefSegments() const { return fSegments; }
   Segment &RefSegment(int s) { return fSegments.at(s); }
   const std::vector<Stroke> &RefStrokes() const { return fStrokes; }
   Stroke &RefStroke(int k) { return fStrokes.at(k); }

   /// The texel where the segments start in the tables texture: after the
   /// header and the strokes, on an even texel.
   static int SegBase(int n_strokes) { return (1 + n_strokes) + ((1 + n_strokes) & 1); }

   static unsigned RGBA(Color_t c);

   void PackTables(Int_t *t) const;
   void WriteEntries(REveRenderData &rd) const;
   bool RefreshEntries(REveRenderData &rd, const std::set<std::string> &tags) const;
};

} // namespace Experimental
} // namespace ROOT

#endif
