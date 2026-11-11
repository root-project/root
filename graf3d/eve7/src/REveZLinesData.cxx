// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveZLinesData.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveUtil.hxx>

#include <algorithm>
#include <cstring>

using namespace ROOT::Experimental;

/** \class REveZLinesData
\ingroup REve
The data of RenderCore's ZLines, a set of strokes drawn as cubic Hermite
segments evaluated in the vertex shader, as three tables:
  - points, three RGBA32F texels each: position and width scale; direction and
    width rate; ribbon vector and the path length;
  - segments, two RGBA32I texels each: the two points, the arc length as float
    bits and the stroke; the neighbour points before and after, and flags;
  - strokes, one RGBA32I texel each: the first segment, the segment count, the
    colour as 0xRRGGBBAA and flags, bit 0 visible.

The segments of a stroke are contiguous: a stroke is opened by BeginStroke(),
filled by AddPath() or by AddPoint() and AddSegment(), and closed by
EndStroke() before the next one is opened.

WriteEntries() writes the tables as two texture entries of an REveRenderData,
`pts` with the points and `tbl` with a header texel (number of strokes, number
of segments, segBase, version), the strokes from texel 1 and the segments from
texel segBase. The client hands both to ZLines.setTextures(), which reads the
counts from the header.

REveTrackSet keeps one of these for the life of the set, since it changes the
strokes' colours and visibility in place; REveLine and REveTrack build one
stroke in BuildRenderData() and keep only the entries.
*/

static_assert(sizeof(REveZLinesData::Point) == 48, "Point is three RGBA32F texels");
static_assert(sizeof(REveZLinesData::Segment) == 32, "Segment is two RGBA32I texels");
static_assert(sizeof(REveZLinesData::Stroke) == 16, "Stroke is one RGBA32I texel");

////////////////////////////////////////////////////////////////////////////////
/// Remove all strokes, segments and points.

void REveZLinesData::Clear()
{
   fPoints.clear();
   fSegments.clear();
   fStrokes.clear();
}

////////////////////////////////////////////////////////////////////////////////
/// Colour index `c` as 0xRRGGBBAA.

unsigned REveZLinesData::RGBA(Color_t c)
{
   UChar_t rgba[4];
   REveUtil::ColorFromIdx(c, rgba, kTRUE);
   return ((unsigned)rgba[0] << 24) | ((unsigned)rgba[1] << 16) | ((unsigned)rgba[2] << 8) | (unsigned)rgba[3];
}

////////////////////////////////////////////////////////////////////////////////
/// A point at `x` with unit direction `d`, zero for none, and path length `s`;
/// width scale 1, no width rate, camera-facing.

REveZLinesData::Point REveZLinesData::MakePoint(const REveVectorD &x, const REveVectorD &d, double s)
{
   // clang-format off
   return {(float)x.fX, (float)x.fY, (float)x.fZ, 1.f,
           (float)d.fX, (float)d.fY, (float)d.fZ, 0.f,
           0.f, 0.f, 0.f, (float)s};
   // clang-format on
}

////////////////////////////////////////////////////////////////////////////////
/// Open a new stroke of colour `rgba`, starting at the next segment. `seg_flags`
/// are ORed into the flags of every segment of the stroke: kSegStraight makes
/// a polyline of straight segments, each drawn as its chord whatever the
/// directions of its points. Returns the stroke's index.

int REveZLinesData::BeginStroke(unsigned rgba, int flags, int seg_flags)
{
   fSegFlags = seg_flags;
   fStrokes.push_back({(int)fSegments.size(), 0, rgba, flags});
   return (int)fStrokes.size() - 1;
}

////////////////////////////////////////////////////////////////////////////////
/// Close the open stroke: set its segment count and the cap flags of its first
/// and last segments.

void REveZLinesData::EndStroke()
{
   Stroke &st = fStrokes.back();
   st.nSeg = (int)fSegments.size() - st.firstSeg;
   if (st.nSeg > 0) {
      fSegments[st.firstSeg].flags |= kSegCapStart;
      fSegments[st.firstSeg + st.nSeg - 1].flags |= kSegCapEnd;
   }
   fSegFlags = 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Append point `p`. Returns its index.

int REveZLinesData::AddPoint(const Point &p)
{
   fPoints.push_back(p);
   return (int)fPoints.size() - 1;
}

////////////////////////////////////////////////////////////////////////////////
/// Append segment `s` to the open stroke, with the stroke's segment flags.

void REveZLinesData::AddSegment(const Segment &s)
{
   fSegments.push_back(s);
   fSegments.back().flags |= fSegFlags;
}

////////////////////////////////////////////////////////////////////////////////
/// Give the open stroke a path through the `n` points `pos`, with the n - 1
/// segments between consecutive points. Fewer than two points add nothing.
///
/// - `dir`: the unit direction at each point, or null for none, in which case the
///   client takes Catmull-Rom tangents from the neighbour points.
/// - `s`: the path length at each point, from which a segment's arc length is the
///   difference; or null, for the chords.
/// - `kinks`, sorted by point: where the direction jumps at a point, as at a
///   daughter path mark of a track, the outgoing segment starts at a second
///   point at the same position with the new direction and the break flag, so
///   that it is not joined to the incoming one. The second points go after the
///   path's n points, in the order of the kinks. A kink at the first or last
///   point has no effect.
/// - `breaks`: the points where a new piece of the path starts, as where
///   a projected track crosses between the halves of RhoZ. The segment from the
///   point before a break to the break is left out, the segment from the break
///   has the break flag and a start cap, the one into the point before it has
///   an end cap, and neither looks across the gap for its neighbour point.

template <typename TT>
void REveZLinesData::AddPath(int n, const REveVectorT<TT> *pos, const REveVector *dir, const Double_t *s,
                             const std::vector<Kink> *kinks, const std::vector<int> *breaks)
{
   if (n < 2)
      return;

   const int k = (int)fStrokes.size() - 1;
   const int base = (int)fPoints.size();

   double cs = 0;
   for (int i = 0; i < n; ++i) {
      if (!s && i > 0)
         cs += (pos[i] - pos[i - 1]).Mag();
      const REveVectorD d = dir ? REveVectorD(dir[i]) : REveVectorD();
      fPoints.push_back(MakePoint(pos[i], d, s ? s[i] : cs));
   }

   // Point i starts a new piece.
   std::vector<char> is_break;
   if (breaks) {
      is_break.assign(n, 0);
      for (int b : *breaks)
         if (b > 0 && b < n)
            is_break[b] = 1;
   }
   std::vector<Kink>::const_iterator kink;
   if (kinks)
      kink = kinks->begin();

   for (int i = 0; i + 1 < n; ++i) {
      int flags = 0;
      int iPrev = i > 0 ? base + i - 1 : -1;
      int iNext = i + 2 < n ? base + i + 2 : -1;
      if (breaks) {
         // The segment into a break would join two pieces.
         if (is_break[i + 1])
            continue;
         if (is_break[i]) {
            iPrev = -1;
            flags |= kSegBreak | kSegCapStart;
         }
         if (i + 2 < n && is_break[i + 2]) {
            iNext = -1;
            flags |= kSegCapEnd;
         }
      }

      int i0 = base + i;
      if (kinks) {
         while (kink != kinks->end() && kink->fPoint < i)
            ++kink;
         if (kink != kinks->end() && kink->fPoint == i && i > 0) {
            // The outgoing record of the kink: same position, new direction.
            Point p = fPoints[base + i];
            p.dx = kink->fDir.fX;
            p.dy = kink->fDir.fY;
            p.dz = kink->fDir.fZ;
            fPoints.push_back(p);
            i0 = (int)fPoints.size() - 1;
            iPrev = -1;
            flags |= kSegBreak;
         }
      }

      // With path lengths the arc length is their difference, else the chord.
      const float L = s ? (float)(s[i + 1] - s[i]) : (float)(pos[i + 1] - pos[i]).Mag();
      fSegments.push_back({i0, base + i + 1, L, k, iPrev, iNext, flags | fSegFlags, 0});
   }
}

template void REveZLinesData::AddPath<Float_t>(int, const REveVectorT<Float_t> *, const REveVector *, const Double_t *,
                                               const std::vector<Kink> *, const std::vector<int> *);
template void REveZLinesData::AddPath<Double_t>(int, const REveVectorT<Double_t> *, const REveVector *,
                                                const Double_t *, const std::vector<Kink> *, const std::vector<int> *);

////////////////////////////////////////////////////////////////////////////////
/// Pack the tables into `t` as texels: the header (nStrokes, nSegs, segBase,
/// version), the strokes from texel 1 and the segments from texel segBase. `t`
/// holds at least 4 * (segBase + 2 * nSegs) ints.

void REveZLinesData::PackTables(Int_t *t) const
{
   const int nst = GetNStrokes(), nsg = GetNSegments(), sb = SegBase(nst);
   t[0] = nst;
   t[1] = nsg;
   t[2] = sb;
   t[3] = kTablesVersion;
   std::memcpy(t + 4, fStrokes.data(), nst * sizeof(Stroke));
   std::memset(t + 4 * (1 + nst), 0, 4 * (sb - 1 - nst) * sizeof(Int_t));
   std::memcpy(t + 4 * sb, fSegments.data(), nsg * sizeof(Segment));
}

////////////////////////////////////////////////////////////////////////////////
/// Add two texture entries to `rd`: `pts`, the points, three RGBA32F texels
/// each, and `tbl`, the header, strokes and segments in RGBA32I texels.

void REveZLinesData::WriteEntries(REveRenderData &rd) const
{
   using RD = REveRenderData;

   auto &pts = rd.NewEntry("pts", RD::EType::kF32, 4);
   auto p = pts.Alloc<float>(3 * fPoints.size());
   std::memcpy(p.data(), fPoints.data(), fPoints.size() * sizeof(Point));
   pts.AsTexture(RD::ETexFormat::kRGBA32F, 3);

   auto &tbl = rd.NewEntry("tbl", RD::EType::kI32, 4);
   auto t = tbl.Alloc<Int_t>(SegBase(GetNStrokes()) + 2 * GetNSegments());
   PackTables(t.data());
   tbl.AsTexture(RD::ETexFormat::kRGBA32I);
}

////////////////////////////////////////////////////////////////////////////////
/// Rewrite the entries of `rd` named in `tags` in place: `tbl` is repacked from
/// the strokes and segments, `pts` from the points. Their sizes must not have
/// changed since WriteEntries(), as when only colours and flags change. Returns
/// false when `rd` lacks either entry.

bool REveZLinesData::RefreshEntries(REveRenderData &rd, const std::set<std::string> &tags) const
{
   REveRenderData::Entry *tbl = rd.Find("tbl");
   REveRenderData::Entry *pts = rd.Find("pts");
   if (!tbl || !pts)
      return false;
   if (tags.count("tbl"))
      PackTables(tbl->DataAs<Int_t>());
   if (tags.count("pts"))
      std::memcpy(pts->DataAs<float>(), fPoints.data(), fPoints.size() * sizeof(Point));
   return true;
}
