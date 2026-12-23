// @(#)root/gl:$Id$
// Author:  Olivier Couet, Timur Pocheptsov (vertex merge)  06/05/2009

/*************************************************************************
 * Copyright (C) 1995-2009, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include "TPadPainter.h"
#include "TVirtualX.h"
#include "TASUtils.h"
#include "TSystem.h"
#include "TCanvas.h"
#include "TPoint.h"
#include "TError.h"
#include "TImage.h"
#include "TROOT.h"
#include "TMath.h"
#include "TEnv.h"
#include "TPad.h"

namespace {

//Typedef is fine, but let's pretend we look cool and modern:
using size_type = std::vector<TPoint>::size_type;

////////////////////////////////////////////////////////////////////////////////
///I'm using 'pad' pointer to get rid of this damned gPad.
///Unfortunately, TPadPainter itself still has to use it.
///But at least this code does not have to be fixed.

template<typename T>
void ConvertPoints(TVirtualPad *pad, unsigned nPoints, const T *x, const T *y,
                   std::vector<TPoint> &dst, Bool_t absCoord)
{
   if (!nPoints)
      return;

   dst.resize(nPoints);

   if (absCoord) {
      for (unsigned i = 0; i < nPoints; ++i) {
         dst[i].fX = (SCoord_t) pad->XtoAbsPixel(x[i]);
         dst[i].fY = (SCoord_t) pad->YtoAbsPixel(y[i]);
      }
   } else {
      for (unsigned i = 0; i < nPoints; ++i) {
         dst[i].fX = (SCoord_t) pad->XtoPixel(x[i]);
         dst[i].fY = (SCoord_t) pad->YtoPixel(y[i]);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////

inline void MergePointsX(std::vector<TPoint> &points, unsigned nMerged, SCoord_t yMin,
                         SCoord_t yMax, SCoord_t yLast)
{
   const auto firstPointX = points.back().fX;
   const auto firstPointY = points.back().fY;

   if (nMerged == 2) {
      points.push_back(TPoint(firstPointX, yLast));//We have not merge anything.
   } else if (nMerged == 3) {
      yMin == firstPointY ? points.push_back(TPoint(firstPointX, yMax)) :
                            points.push_back(TPoint(firstPointX, yMin));
      points.push_back(TPoint(firstPointX, yLast));
   } else {
      points.push_back(TPoint(firstPointX, yMin));
      points.push_back(TPoint(firstPointX, yMax));
      points.push_back(TPoint(firstPointX, yLast));
   }
}

////////////////////////////////////////////////////////////////////////////////
///Indices below are _valid_.

inline size_type MergePointsInplaceY(std::vector<TPoint> &dst, size_type nMerged, SCoord_t xMin,
                                     SCoord_t xMax, SCoord_t xLast, size_type first)
{
   const TPoint &firstPoint = dst[first];//This point is never updated.

   if (nMerged == 2) {
      dst[first + 1].fX = xLast;
      dst[first + 1].fY = firstPoint.fY;
   } else if (nMerged == 3) {
      dst[first + 1].fX = xMin == firstPoint.fX ? xMax : xMin;
      dst[first + 1].fY = firstPoint.fY;
      dst[first + 2].fX = xLast;
      dst[first + 2].fY = firstPoint.fY;
   } else {
      dst[first + 1].fX = xMin;
      dst[first + 1].fY = firstPoint.fY;
      dst[first + 2].fX = xMax;
      dst[first + 2].fY = firstPoint.fY;
      dst[first + 3].fX = xLast;
      dst[first + 3].fY = firstPoint.fY;
      nMerged = 4;//Adjust the shift.
   }

   return nMerged;
}

////////////////////////////////////////////////////////////////////////////////
/// I'm using 'pad' pointer to get rid of this damned gPad.
/// Unfortunately, TPadPainter itself still has to use it.
/// But at least this code does not have to be fixed.

template<typename T>
void ConvertPointsAndMergePassX(TVirtualPad *pad, unsigned nPoints, const T *x, const T *y,
                                std::vector<TPoint> &dst)
{
   //The "first" pass along X axis.
   TPoint currentPoint;
   SCoord_t yMin = 0, yMax = 0, yLast = 0;
   unsigned nMerged = 0;

   //The first pass along X.
   for (unsigned i = 0; i < nPoints;) {
      currentPoint.fX = (SCoord_t)pad->XtoPixel(x[i]);
      currentPoint.fY = (SCoord_t)pad->YtoPixel(y[i]);

      yMin = currentPoint.fY;
      yMax = yMin;

      dst.push_back(currentPoint);
      bool merged = false;
      nMerged = 1;

      for (unsigned j = i + 1; j < nPoints; ++j) {
         const SCoord_t newX = pad->XtoPixel(x[j]);

         if (newX == currentPoint.fX) {
            yLast = pad->YtoPixel(y[j]);
            yMin = TMath::Min(yMin, yLast);
            yMax = TMath::Max(yMax, yLast);//We continue.
            ++nMerged;
         } else {
            if (nMerged > 1)
               MergePointsX(dst, nMerged, yMin, yMax, yLast);
            merged = true;
            break;
         }
      }

      if (!merged && nMerged > 1)
         MergePointsX(dst, nMerged, yMin, yMax, yLast);

      i += nMerged;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// This pass is a bit more complicated, since we have to 'compact' in-place.

void ConvertPointsAndMergeInplacePassY(std::vector<TPoint> &dst)
{
   size_type i = 0;
   for (size_type j = 1, nPoints = dst.size(); i < nPoints;) {
      //i is always less than j, so i is always valid here.
      const TPoint &currentPoint = dst[i];

      SCoord_t xMin = currentPoint.fX;
      SCoord_t xMax = xMin;
      SCoord_t xLast = 0;

      bool merged = false;
      size_type nMerged = 1;

      for (; j < nPoints; ++j) {
         const TPoint &nextPoint = dst[j];

         if (nextPoint.fY == currentPoint.fY) {
            xLast = nextPoint.fX;
            xMin = TMath::Min(xMin, xLast);
            xMax = TMath::Max(xMax, xLast);
            ++nMerged;//and we continue ...
         } else {
            if (nMerged > 1)
               nMerged = MergePointsInplaceY(dst, nMerged, xMin, xMax, xLast, i);
            merged = true;
            break;
         }
      }

      if (!merged && nMerged > 1)
         nMerged = MergePointsInplaceY(dst, nMerged, xMin, xMax, xLast, i);

      i += nMerged;

      if (j < nPoints) {
         dst[i] = dst[j];
         ++j;
      } else
        break;
   }

   dst.resize(i);
}

////////////////////////////////////////////////////////////////////////////////
/// This is a quite simple algorithm, using the fact, that after conversion many
/// subsequent vertices can have the same 'x' or 'y' coordinate and this part of
/// a polygon will look like a line on the screen.

template<typename T>
void ConvertPointsAndMerge(TVirtualPad *pad, unsigned threshold, unsigned nPoints, const T *x,
                           const T *y, std::vector<TPoint> &dst)
{
   //I'm using 'pad' pointer to get rid of this damned gPad.
   //Unfortunately, TPadPainter itself still has to use it.
   //But at least this code does not have to be fixed.

   if (!nPoints)
      return;

   dst.clear();
   dst.reserve(threshold);

   ConvertPointsAndMergePassX(pad, nPoints, x, y, dst);

   if (dst.size() < threshold)
      return;

   ConvertPointsAndMergeInplacePassY(dst);
}

}


/** \class TPadPainter
\ingroup gpad

Implement TVirtualPadPainter which abstracts painting operations.
*/

////////////////////////////////////////////////////////////////////////////////
///Empty ctor. We need it only because of explicit copy ctor.

TPadPainter::TPadPainter()
{
   fUsesDoubleBuffer = kTRUE;

   Int_t value = gEnv->GetValue("Canvas.UseDoubleBuffer", -1);
   if (value == 1)
      fUsesDoubleBuffer = kTRUE;
   else if (value == 0)
      fUsesDoubleBuffer = kFALSE;
}

/*
Line/fill/etc. attributes can be set inside TPad, but not only where:
many of them are set by base sub-objects of 2d primitives
(2d primitives usually inherit TAttLine or TAttFill etc.).  And these sub-objects
call gVirtualX->SetLineWidth ... etc. So, if I save some attributes in my painter,
it will be mess - at any moment I do not know, where to take line attribute - from
gVirtualX or from my own member. So! All attributed, _ALL_ go to/from gVirtualX.
*/


////////////////////////////////////////////////////////////////////////////////
/// Delegate to gVirtualX.

void TPadPainter::SetOpacity(Int_t percent)
{
   if (fDrawable)
      fDrawable->SetOpacity(percent);
}

////////////////////////////////////////////////////////////////////////////////
/// Delegate to gVirtualX.

Float_t TPadPainter::GetTextMagnitude() const
{
   return gVirtualX->GetTextMagnitude();
}

////////////////////////////////////////////////////////////////////////////////
/// Create a gVirtualX Pixmap.

Int_t TPadPainter::CreateDrawable(UInt_t w, UInt_t h)
{
   return gVirtualX->OpenPixmap(Int_t(w), Int_t(h));
}

////////////////////////////////////////////////////////////////////////////////
/// Resize a gVirtualX Pixmap.

Int_t TPadPainter::ResizeDrawable(Int_t device, UInt_t w, UInt_t h)
{
   return gVirtualX->ResizePixmap(device, w, h);
}

////////////////////////////////////////////////////////////////////////////////
/// Returns true when X11 backend is used

Bool_t TPadPainter::IsX11() const
{
   return gVirtualX->InheritsFrom("TGX11");
}

////////////////////////////////////////////////////////////////////////////////
/// Returns true when cocoa backend is used

Bool_t TPadPainter::IsCocoa() const
{
   return gVirtualX->InheritsFrom("TGCocoa");
}

////////////////////////////////////////////////////////////////////////////////
/// Returns true if transparent colors are supported

Bool_t TPadPainter::IsSupportAlpha() const
{
   return gVirtualX->InheritsFrom("TGQuartz");
}

////////////////////////////////////////////////////////////////////////////////
/// Clear the current gVirtualX window - calling gVirtualX->ClearWindowW

void TPadPainter::ClearDrawable()
{
   if (fDrawable)
      fDrawable->ClearWindow();
}

////////////////////////////////////////////////////////////////////////////////
/// Clear specified window - calling gVirtualX->ClearWindowW

void TPadPainter::ClearWindow(Int_t device)
{
   auto drawable = gVirtualX->GetDrawable(device);
   if (drawable)
      drawable->ClearWindow();
}

////////////////////////////////////////////////////////////////////////////////
/// Copy a gVirtualX pixmap.

void TPadPainter::CopyDrawable(Int_t device, Int_t px, Int_t py)
{
   if (fDrawable)
      fDrawable->CopyPixmap(device, px, py);
}

////////////////////////////////////////////////////////////////////////////////
/// Close the current gVirtualX pixmap.

void TPadPainter::DestroyDrawable(Int_t device)
{
   fDrawable = nullptr; // just forget
   gVirtualX->SelectWindow(device);
   gVirtualX->ClosePixmap();
}

////////////////////////////////////////////////////////////////////////////////
/// Select the window in which the graphics will go.

void TPadPainter::SelectDrawable(Int_t device)
{
   gVirtualX->SelectWindow(device);
   // if same drawable selected again - no need to request from virtualx interface
   if (!fDrawable || fDrawable->IsNull() || (fDrawable->GetId() != device))
      fDrawable = gVirtualX->GetDrawable(device);
}

////////////////////////////////////////////////////////////////////////////////
/// Call low-level update of selected drawable, redirect to gVirtualX.

void TPadPainter::UpdateDrawable(Int_t mode)
{
   if (fDrawable)
      fDrawable->UpdateWindow(mode);
}

////////////////////////////////////////////////////////////////////////////////
/// Set drawing mode for specified device

void TPadPainter::SetDrawMode(Int_t device, Int_t mode)
{
   auto drawable = gVirtualX->GetDrawable(device);
   if (drawable)
      drawable->SetDrawMode((TVirtualX::EDrawMode) mode);
}

////////////////////////////////////////////////////////////////////////////////
/// Set double buffer mode for specified device

void TPadPainter::SetDoubleBuffer(Int_t device, Int_t mode)
{
   // important flag - when disabled canvas pixmap used directly
   // so one need to use absolute coordinates
   fDoubleBuffer = mode;

   gVirtualX->SetDoubleBuffer(device, mode);
}

////////////////////////////////////////////////////////////////////////////////
/// Return true if TTF font can be used

Bool_t TPadPainter::HasTTFonts() const
{
   return gVirtualX->HasTTFonts();
}

////////////////////////////////////////////////////////////////////////////////
/// Draw image on the gVirtualX window

void TPadPainter::DrawImage(TImage *img, Int_t x, Int_t y, Int_t flags)
{
   Window_t wid = gVirtualX->GetWindowID(fPad->GetPixmapID());

   // use old API to draw image on gVirtualX window
   // img->PaintImage(wid, x, y, 0, 0, 0, 0, flags ? "" : "opaque");

   // new API invokes
   TASUtils::PaintImage(img, wid, x, y, !flags);
}

////////////////////////////////////////////////////////////////////////////////
///Noop, for non-gl pad TASImage calls gVirtualX->CopyArea.

void TPadPainter::DrawPixels(const unsigned char * /*pixelData*/, UInt_t /*width*/, UInt_t /*height*/,
                             Int_t /*dstX*/, Int_t /*dstY*/, Bool_t /*enableAlphaBlending*/)
{
}

////////////////////////////////////////////////////////////////////////////////
/// Set fill attributes

void TPadPainter::SetAttFill(const TAttFill &att)
{
   TPadPainterBase::SetAttFill(att);

   TAttFill fill = GetAttFillInternal(IsCocoa());

   if (fDrawable)
      fDrawable->SetAttFill(fill);
}

////////////////////////////////////////////////////////////////////////////////
/// Set line attributes

void TPadPainter::SetAttLine(const TAttLine &att)
{
   TPadPainterBase::SetAttLine(att);

   if (fDrawable)
      fDrawable->SetAttLine(att);
}

////////////////////////////////////////////////////////////////////////////////
/// Set marker attributes

void TPadPainter::SetAttMarker(const TAttMarker &att)
{
   TPadPainterBase::SetAttMarker(att);

   if (fDrawable)
      fDrawable->SetAttMarker(att);
}

////////////////////////////////////////////////////////////////////////////////
/// Set text attributes

void TPadPainter::SetAttText(const TAttText &att)
{
   TPadPainterBase::SetAttText(att);

   // TODO: in ROOT7 move text size handling directly to correspondent PS engine
   //       One not need to recalculate text size many time back and forth

   if (!fPad)
      Fatal("SetAttText", "Pad not specified");

   TAttText attm(att);
   attm.SetTextSize(att.GetTextSizePixels(*fPad));

   if (fDrawable)
      fDrawable->SetAttText(attm);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint a simple line.

void TPadPainter::DrawLine(Double_t x1, Double_t y1, Double_t x2, Double_t y2)
{
   if ((fAttLine.GetLineWidth() <= 0) || !fDrawable)
      return;

   const Int_t px1 = fDoubleBuffer ? gPad->XtoPixel(x1) : gPad->XtoAbsPixel(x1);
   const Int_t px2 = fDoubleBuffer ? gPad->XtoPixel(x2) : gPad->XtoAbsPixel(x2);
   const Int_t py1 = fDoubleBuffer ? gPad->YtoPixel(y1) : gPad->YtoAbsPixel(y1);
   const Int_t py2 = fDoubleBuffer ? gPad->YtoPixel(y2) : gPad->YtoAbsPixel(y2);
   fDrawable->DrawLine(px1, py1, px2, py2);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint a simple line in normalized coordinates.

void TPadPainter::DrawLineNDC(Double_t u1, Double_t v1, Double_t u2, Double_t v2)
{
   if ((fAttLine.GetLineWidth() <= 0) || !fDrawable)
      return;

   const Int_t px1 = fDoubleBuffer ? gPad->UtoPixel(u1) : gPad->UtoAbsPixel(u1);
   const Int_t py1 = fDoubleBuffer ? gPad->VtoPixel(v1) : gPad->VtoAbsPixel(v1);
   const Int_t px2 = fDoubleBuffer ? gPad->UtoPixel(u2) : gPad->UtoAbsPixel(u2);
   const Int_t py2 = fDoubleBuffer ? gPad->VtoPixel(v2) : gPad->VtoAbsPixel(v2);
   fDrawable->DrawLine(px1, py1, px2, py2);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint a simple box.

void TPadPainter::DrawBox(Double_t x1, Double_t y1, Double_t x2, Double_t y2, EBoxMode mode)
{
   if (fAttLine.GetLineWidth() <= 0 && mode == TVirtualPadPainter::kHollow)
      return;

   if (fFullyTransparent && mode == TVirtualPadPainter::kFilled)
      return;

   if (!fDrawable)
      return;

   Int_t px1 = fDoubleBuffer ? gPad->XtoPixel(x1) : gPad->XtoAbsPixel(x1);
   Int_t px2 = fDoubleBuffer ? gPad->XtoPixel(x2) : gPad->XtoAbsPixel(x2);
   Int_t py1 = fDoubleBuffer ? gPad->YtoPixel(y1) : gPad->YtoAbsPixel(y1);
   Int_t py2 = fDoubleBuffer ? gPad->YtoPixel(y2) : gPad->YtoAbsPixel(y2);

   // Box width must be at least one pixel (WTF is this code???)
   if (TMath::Abs(px2 - px1) < 1)
      px2 = px1 + 1;
   if (TMath::Abs(py1 - py2) < 1)
      py1 = py2 + 1;

   fDrawable->DrawBox(px1, py1, px2, py2, (TVirtualX::EBoxMode)mode);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint a frame border
/// Handle workaround for old graphics where active pad frame has
/// to be always painted in global coordinates

void TPadPainter::DrawBorder(Double_t x1, Double_t y1, Double_t x2, Double_t y2, Int_t bmode, Int_t bsize,
                             Option_t *option)
{
   auto old = fDoubleBuffer;
   if (option && strstr(option, "active"))
      fDoubleBuffer = false; // switch to global coordinates
   TPadPainterBase::DrawBorder(x1, y1, x2, y2, bmode, bsize, option);
   fDoubleBuffer = old;
}

////////////////////////////////////////////////////////////////////////////////
/// Paint filled area aux.

template<typename T>
void TPadPainter::DrawFillAreaAux(Int_t nPoints, const T *xs, const T *ys, Bool_t add_first_point)
{
   if (nPoints < 3) {
      ::Error("TPadPainter::DrawFillArea", "invalid number of points %d", nPoints);
      return;
   }

   if (!fDrawable)
      return;

   std::vector<TPoint> xy;

   const Int_t threshold = Int_t(TMath::Min(gPad->GetWw() * gPad->GetAbsWNDC(),
                                 gPad->GetWh() * gPad->GetAbsHNDC())) * 2;

   if (threshold <= 0) {
      //Ooops, pad is invisible or something really bad and stupid happened.
      ::Error("TPadPainter::DrawFillArea", "invalid pad's geometry");
      return;
   }

   if (!fDoubleBuffer || (nPoints < threshold))
      ConvertPoints(gPad, nPoints, xs, ys, xy, !fDoubleBuffer);
   else
      ConvertPointsAndMerge(gPad, threshold, nPoints, xs, ys, xy);

   //We close the 'polygon' so it can be rendered as a polyline by gVirtualX.
   if (add_first_point)
      xy.push_back(xy.front());

   if (xy.size() > 2)
      fDrawable->DrawFillArea(xy);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint filled area.

void TPadPainter::DrawFillArea(Int_t nPoints, const Double_t *xs, const Double_t *ys)
{
   // if fully transparent, add first point to draw line
   DrawFillAreaAux(nPoints, xs, ys, fFullyTransparent);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint filled area.

void TPadPainter::DrawFillArea(Int_t nPoints, const Float_t *xs, const Float_t *ys)
{
   // if fully transparent, add first point to draw line
   DrawFillAreaAux(nPoints, xs, ys, fFullyTransparent);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint Polyline auxiliry methoth.

template <typename T>
void TPadPainter::DrawPolyLineAux(unsigned nPoints, const T *xs, const T *ys)
{
   if (fAttLine.GetLineWidth() <= 0)
      return;

   if (nPoints < 2) {
      ::Error("TPadPainter::DrawPolyLine", "invalid number of points");
      return;
   }

   if (!fDrawable)
      return;

   std::vector<TPoint> xy;

   const UInt_t threshold = TMath::Min(gPad->GetPadWidth(), gPad->GetPadHeight()) * 2;

   if (threshold == 0) {//Ooops, pad is invisible or something really bad and stupid happened.
      ::Error("TPadPainter::DrawPolyLine", "invalid pad's geometry");
      return;
   }

   if (!fDoubleBuffer || (nPoints < threshold))
      ConvertPoints(gPad, nPoints, xs, ys, xy, !fDoubleBuffer);
   else
      ConvertPointsAndMerge(gPad, threshold, nPoints, xs, ys, xy);

   if (xy.size() > 1)
      fDrawable->DrawPolyLine(xy);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint Polyline.

void TPadPainter::DrawPolyLine(Int_t n, const Double_t *xs, const Double_t *ys)
{
   DrawPolyLineAux(n, xs, ys);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint polyline.

void TPadPainter::DrawPolyLine(Int_t n, const Float_t *xs, const Float_t *ys)
{
   DrawPolyLineAux(n, xs, ys);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint polyline in normalized coordinates.

void TPadPainter::DrawPolyLineNDC(Int_t n, const Double_t *u, const Double_t *v)
{
   if ((fAttLine.GetLineWidth() <= 0) || !fDrawable)
      return;

   if (n < 2) {
      ::Error("TPadPainter::DrawPolyLineNDC", "invalid number of points %d", n);
      return;
   }

   std::vector<TPoint> xy(n);

   for (Int_t i = 0; i < n; ++i) {
      xy[i].fX = (SCoord_t) (fDoubleBuffer ? gPad->UtoPixel(u[i]) : gPad->UtoAbsPixel(u[i]));
      xy[i].fY = (SCoord_t) (fDoubleBuffer ? gPad->VtoPixel(v[i]) : gPad->VtoAbsPixel(v[i]));
   }

   fDrawable->DrawPolyLine(xy);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint N segments on the pad

void TPadPainter::DrawSegments(Int_t n, Double_t *x, Double_t *y)
{
   if ((fAttLine.GetLineWidth() <= 0)|| !fDrawable)
      return;

   if (n < 1) {
      ::Error("TPadPainter::DrawSegments", "invalid number of segments %d", n);
      return;
   }

   std::vector<TPoint> xy(n*2);
   std::size_t cnt = 0;
   for (Int_t i = 0; i < n*2; ++i) {
      if ((i % 2 == 0) && (x[i] == x[i+1]) && (y[i] == y[i+1])) {
         // exclude empty segment
         i++;
         continue;
      }

      xy[cnt].fX = (SCoord_t) (fDoubleBuffer ? gPad->XtoPixel(x[i]) : gPad->XtoAbsPixel(x[i]));
      xy[cnt].fY = (SCoord_t) (fDoubleBuffer ? gPad->YtoPixel(y[i]) : gPad->YtoAbsPixel(y[i]));
      cnt++;
   }

   xy.resize(cnt);

   if (cnt > 1)
      fDrawable->DrawLinesSegments(xy);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint N segments in normalized coordinates on the pad

void TPadPainter::DrawSegmentsNDC(Int_t n, Double_t *u, Double_t *v)
{
   if ((fAttLine.GetLineWidth() <= 0) || !fDrawable)
      return;

   if (n < 1) {
      ::Error("TPadPainter::DrawSegmentsNDC", "invalid number of segments %d", n);
      return;
   }

   std::vector<TPoint> xy(n*2);
   std::size_t cnt = 0;
   for (Int_t i = 0; i < n*2; ++i) {
      if ((i % 2 == 0) && (u[i] == u[i+1]) && (v[i] == v[i+1])) {
         // exclude empty segment
         i++;
         continue;
      }

      xy[cnt].fX = (SCoord_t) (fDoubleBuffer ? gPad->UtoPixel(u[i]) : gPad->UtoAbsPixel(u[i]));
      xy[cnt].fY = (SCoord_t) (fDoubleBuffer ? gPad->VtoPixel(v[i]) : gPad->VtoAbsPixel(v[i]));
      cnt++;
   }
   xy.resize(cnt);

   if (cnt > 1)
      fDrawable->DrawLinesSegments(xy);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polymarker auxiliary method

template<typename T>
void TPadPainter::DrawPolyMarkerAux(unsigned nPoints, const T *xs, const T *ys)
{
   if (nPoints < 1) {
      ::Error("TPadPainter::DrawPolyMarker", "invalid number of points %d", nPoints);
      return;
   }

   if (!fDrawable)
      return;

   std::vector<TPoint> xy;

   ConvertPoints(gPad, nPoints, xs, ys, xy, !fDoubleBuffer);

   fDrawable->DrawPolyMarker(xy);
}


////////////////////////////////////////////////////////////////////////////////
/// Paint polymarker.

void TPadPainter::DrawPolyMarker(Int_t n, const Double_t *x, const Double_t *y)
{
   DrawPolyMarkerAux(n, x, y);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polymarker.

void TPadPainter::DrawPolyMarker(Int_t n, const Float_t *x, const Float_t *y)
{
   DrawPolyMarkerAux(n, x, y);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint TTF glyps on drawable

void TPadPainter::DrawTTFglyphs(Int_t x, Int_t y, TTFhandle &ttf, ETextMode mode)
{
   if (!fDoubleBuffer) {
      x += gPad->UtoAbsPixel(0);
      y += gPad->VtoAbsPixel(1);
   }

   if (fDrawable)
      fDrawable->DrawTTFglyphs(x, y, ttf, (TVirtualX::ETextMode) mode);
}

////////////////////////////////////////////////////////////////////////////////
/// Helper method to check if TImage is present in list of primitives

static Bool_t ContainsTImage(const TVirtualPad *pad)
{
   TIter next(pad->GetListOfPrimitives());

   while (auto obj = next()) {
      if (obj->InheritsFrom(TImage::Class()))
         return kTRUE;
      if (auto subpad = dynamic_cast<TPad *>(obj))
         if (ContainsTImage(subpad))
            return kTRUE;
   }
   return kFALSE;
}

////////////////////////////////////////////////////////////////////////////////
/// Save the image displayed in the canvas pointed by "pad" into a binary file.

TVirtualPadPainter::ESaveImageResult TPadPainter::SaveAsImage(TVirtualPad *pad, const char *fileName, Int_t type) const
{
   // for X11 and Winows there is special GIF, which works only with maximal 256-colors
   // Do not try to use it for pads with TImage inside - it most probably fails
   if ((type == TImage::kGif) && pad && !IsCocoa() && !ContainsTImage(pad)) {
      gVirtualX->Update(1);
      gSystem->Sleep(30);
      gSystem->ProcessEvents();

      Int_t wid = (pad == pad->GetCanvas()) ? pad->GetCanvasID() : pad->GetPixmapID();
      auto drawable = gVirtualX->GetDrawable(wid);
      Int_t res = 0;
      // TODO: GIF image is special, if fail - try use TImage functionality
      if (drawable)
         res = drawable->WriteGIF(fileName);
      if (res > 0)
         return kSaveOk;
   }

   return TPadPainterBase::SaveAsImage(pad, fileName, type);
}

////////////////////////////////////////////////////////////////////////////////
/// Fill image object with the pixel data from the pad
/// Use TASUtils::FillImageFromWindow method which provides native X11 handling

Bool_t TPadPainter::FillImageFromPad(TImage *image, TVirtualPad *pad) const
{
   if (!image || !pad)
      return kFALSE;

   auto width = pad->GetPadWidth();
   auto height = pad->GetPadHeight();

   Int_t wid = (pad == pad->GetCanvas()) ? pad->GetCanvasID() : pad->GetPixmapID();
   gVirtualX->SelectWindow(wid);

   Window_t wd = gVirtualX->GetCurrentWindow();
   return TASUtils::FillImageFromWindow(image, wd, width, height);
}

////////////////////////////////////////////////////////////////////////////////
/// Handle stage change during canvas/pad painting

void TPadPainter::PaintStage(TVirtualPad &pad, EPaintStage stage)
{
   switch(stage) {
      case kBeginCanvas:
         SetDoubleBuffer(pad.GetCanvasID(), kFALSE);
         SelectDrawable(pad.GetCanvasID());
         SetDrawMode(pad.GetCanvasID(), TVirtualX::kCopy);
         ClearDrawable();
         break;
      case kBeginPad:
         // switch to abs coordinates?
         break;
      case kBeginCanvasDbl:
         SetDoubleBuffer(pad.GetCanvasID(), kTRUE);
         SelectDrawable(pad.GetCanvasID());
         break;
      case kBeginPixamp:
         SelectDrawable(pad.GetPixmapID());
         SetDrawMode(pad.GetPixmapID(), TVirtualX::kCopy);
         ClearDrawable();
         break;
      case kBeginCopyPixmaps:
         // SetDoubleBuffer(pad.GetCanvasID(), kFALSE); // make flicking
         fDoubleBuffer = 0; // need to switch to global coordinates
         SelectDrawable(pad.GetCanvasID());
         SetDrawMode(pad.GetCanvasID(), TVirtualX::kCopy);
         break;
      case kEndCanvas:
         UpdateDrawable(1);
         break;
   }
}
