// Author:  Sergey Linev, GSI  12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "TGtk4PadPainter.h"
#include "TError.h"
#include "TSystem.h"
#include "TStyle.h"
#include "TEnv.h"
#include "TMath.h"
#include "TCanvas.h"
#include "TPoint.h"
#include "TROOT.h"
#include "TColor.h"
#include "RStipples.h"
#include "TTFhandle.h"
#include "TImage.h"

#include <memory>
#include <map>

#include "Gtk4DrawArea.h"

#include <cairomm/context.h>
#include <cairomm/surface.h>
#include <cairo.h>



using namespace ROOT::Experimental;

// to scale fonts to the same size as in the TTF
const Float_t kScale = 0.93376068;

/** \class TGtk4PadPainter
    \ingroup gtk4canvas
    \brief Implement TVirtualPadPainter for Gtk4 graphics

   Uses Gtk4 DrawArea which creates Cairo::Context during update.
*/

//////////////////////////////////////////////////////////////////////////
/// Create pixmap - used only when double buffer is configured

Int_t TGtk4PadPainter::CreateDrawable(UInt_t width, UInt_t height)
{
   if (!fUsesDoubleBuffer || !fDrawArea)
      return 0;

   return fDrawArea->CreatePixmap(width, height);
}

//////////////////////////////////////////////////////////////////////////
/// Resize pixmap - only after it was created before

Int_t TGtk4PadPainter::ResizeDrawable(Int_t id, UInt_t width, UInt_t height)
{
   if (!fUsesDoubleBuffer || !fDrawArea)
      return 0;

   return fDrawArea->ResizePixmap(id, width, height);
}

//////////////////////////////////////////////////////////////////////////
/// Select drawable

void TGtk4PadPainter::SelectDrawable(Int_t)
{
   // TODO: activate checks once TPad::cd() does not call SelectDrawable

   // if (id != kCanvasID)
   //    Error("SelectDrawable", "Only canvas id must be used, id = %d", id);
   // else if (!fUsesDoubleBuffer)
   //    Error("SelectDrawable", "Only use in double-buffer mode");
   // else
}


//////////////////////////////////////////////////////////////////////////
/// Copy pixmap to output drawable

void TGtk4PadPainter::CopyDrawable(Int_t id, Int_t x, Int_t y)
{
   if (fUsesDoubleBuffer && fDrawArea && fContext)
      fDrawArea->CopyPixmap(id, x, y);
}

//////////////////////////////////////////////////////////////////////////
/// Destroy pixmap

void TGtk4PadPainter::DestroyDrawable(Int_t id)
{
   if (fUsesDoubleBuffer && fDrawArea)
      fDrawArea->DestroyPixmap(id);
}

//////////////////////////////////////////////////////////////////////////
/// Set opacity - similar to TVirtualPS usecase

void TGtk4PadPainter::SetOpacity(Int_t percent)
{
   fAttFill.SetFillStyle(4000 + percent);
}

////////////////////////////////////////////////////////////////////////////////
///Noop, for non-gl pad TASImage calls gVirtualX->CopyArea.

void TGtk4PadPainter::DrawPixels(const unsigned char * /*pixelData*/, UInt_t /*width*/, UInt_t /*height*/,
                             Int_t /*dstX*/, Int_t /*dstY*/, Bool_t /*enableAlphaBlending*/)
{

}


////////////////////////////////////////////////////////////////////////////////
/// Assign color to cairo context

void TGtk4PadPainter::SetGtk4Color(Color_t id)
{
   if (!fContext)
      return;

   auto c = gROOT->GetColor(id);
   if (c)
      fContext->set_source_rgba(c->GetRed(), c->GetGreen(), c->GetBlue(), c->GetAlpha());
   else
      fContext->set_source_rgb(0, 0, 0);
}

////////////////////////////////////////////////////////////////////////////////
/// Asign pen attributes to draw line

Bool_t TGtk4PadPainter::SetLinePen()
{
   if (!fContext)
      return kFALSE;

   auto &att = GetAttLine();
   if (att.GetLineWidth() <= 0)
      return kFALSE;

   SetGtk4Color(att.GetLineColor());
   fContext->set_line_width(att.GetLineWidth());

   auto style = att.GetLineStyle();

   TString patt;
   std::vector<double> pattern;

   if (style > 1)
      patt = gStyle->GetLineStyleString(style);

   if (patt.Length() > 2) {
      std::unique_ptr<TObjArray> tokens(patt.Tokenize(" "));
      for (Int_t j = 0; j < tokens->GetEntries(); j++) {
         int it = std::stoi(tokens->At(j)->GetName());
         pattern.emplace_back(0.1 * it * att.GetLineWidth());
      }
   }

   if (pattern.size() > 1)
      fContext->set_dash(pattern, 0);
   else
      fContext->unset_dash();

   return kTRUE;
}


////////////////////////////////////////////////////////////////////////////////
/// Asign fill attributes before drawing shape

Bool_t TGtk4PadPainter::SetFillBrush()
{
   if (!fContext)
      return kFALSE;

   auto &att = GetAttFill();
   fCustomPattern = 0;

   Int_t style = att.GetFillStyle() / 1000;

   if (style == 1) {
      SetGtk4Color(att.GetFillColor());
      return kTRUE;
   }

   if (style != 3)
      return kFALSE;

   Int_t fasi = att.GetFillStyle() % 1000;
   fCustomPattern = (fasi >= 1 && fasi <=25) ? fasi : 2;

   fContext->save();
   SetGtk4Color(att.GetFillColor());
   return kTRUE;
}

////////////////////////////////////////////////////////////////////////////////
/// Complete fill operation - which may include custom pattern handling

void TGtk4PadPainter::ApplyFillBrush()
{
   if (!fContext)
      return;

   if (fCustomPattern > 0) {

      unsigned char *bitmask_bytes = (unsigned char *) gStipples[fCustomPattern];

      const int width = 16, height = 16;
      auto format = Cairo::Surface::Format::A1;
      auto stride = Cairo::ImageSurface::format_stride_for_width(format, width);

      std::vector<unsigned char> padded_bytes(stride * height, 0);
      for (int row = 0; row < height; ++row) {
         padded_bytes[row * stride] = bitmask_bytes[row * 2];
         padded_bytes[row * stride + 1] = bitmask_bytes[row * 2 + 1];
      }

      auto mask_surface = Cairo::ImageSurface::create(padded_bytes.data(), format, width, height, stride);

      auto pattern = Cairo::SurfacePattern::create(mask_surface);
      pattern->set_extend(Cairo::Pattern::Extend::REPEAT);

      fContext->clip();

      fContext->mask(pattern);

      fContext->restore();

      fCustomPattern = 0;
   } else {
      fContext->fill();
   }
}


////////////////////////////////////////////////////////////////////////////////
/// Paint a simple line.

void TGtk4PadPainter::DrawLine(Double_t x1, Double_t y1, Double_t x2, Double_t y2)
{
   if (!SetLinePen())
      return;

   const Int_t px1 = fPaintLocal ? fPaintPad->XtoPixel(x1) : fPaintPad->XtoAbsPixel(x1);
   const Int_t py1 = fPaintLocal ? fPaintPad->YtoPixel(y1) : fPaintPad->YtoAbsPixel(y1);
   const Int_t px2 = fPaintLocal ? fPaintPad->XtoPixel(x2) : fPaintPad->XtoAbsPixel(x2);
   const Int_t py2 = fPaintLocal ? fPaintPad->YtoPixel(y2) : fPaintPad->YtoAbsPixel(y2);

   fContext->move_to(px1, py1);
   fContext->line_to(px2, py2);
   fContext->stroke();
}


////////////////////////////////////////////////////////////////////////////////
/// Paint a simple line in normalized coordinates.

void TGtk4PadPainter::DrawLineNDC(Double_t u1, Double_t v1, Double_t u2, Double_t v2)
{
   if (!SetLinePen())
      return;

   const Int_t px1 = fPaintLocal ? fPaintPad->UtoPixel(u1) : fPaintPad->UtoAbsPixel(u1);
   const Int_t py1 = fPaintLocal ? fPaintPad->VtoPixel(v1) : fPaintPad->VtoAbsPixel(v1);
   const Int_t px2 = fPaintLocal ? fPaintPad->UtoPixel(u2) : fPaintPad->UtoAbsPixel(u2);
   const Int_t py2 = fPaintLocal ? fPaintPad->VtoPixel(v2) : fPaintPad->VtoAbsPixel(v2);

   fContext->move_to(px1, py1);
   fContext->line_to(px2, py2);
   fContext->stroke();
}

////////////////////////////////////////////////////////////////////////////////
/// Paint a simple box.

void TGtk4PadPainter::DrawBox(Double_t x1, Double_t y1, Double_t x2, Double_t y2, EBoxMode mode)
{
   const Int_t px1 = fPaintLocal ? fPaintPad->XtoPixel(x1) : fPaintPad->XtoAbsPixel(x1);
   const Int_t py1 = fPaintLocal ? fPaintPad->YtoPixel(y1) : fPaintPad->YtoAbsPixel(y1);
   const Int_t px2 = fPaintLocal ? fPaintPad->XtoPixel(x2) : fPaintPad->XtoAbsPixel(x2);
   const Int_t py2 = fPaintLocal ? fPaintPad->YtoPixel(y2) : fPaintPad->YtoAbsPixel(y2);

   if (!fContext)
      return;

   if (mode == TVirtualPadPainter::kHollow) {
      if (SetLinePen()) {
         fContext->rectangle(TMath::Min(px1, px2), TMath::Min(py1, py2), TMath::Abs(px2 - px1), TMath::Abs(py2 - py1));
         fContext->stroke();
      }
   } else {
      if (SetFillBrush()) {
         fContext->rectangle(TMath::Min(px1, px2), TMath::Min(py1, py2), TMath::Abs(px2 - px1), TMath::Abs(py2 - py1));
         ApplyFillBrush();
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Paint filled area.

void TGtk4PadPainter::DrawFillArea(Int_t nPoints, const Double_t *xs, const Double_t *ys)
{
   if ((nPoints < 3) || !SetFillBrush())
      return;

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->XtoPixel(xs[n]) : fPaintPad->XtoAbsPixel(xs[n]);
      auto py = fPaintLocal ? fPaintPad->YtoPixel(ys[n]) : fPaintPad->YtoAbsPixel(ys[n]);
      if (n == 0)
         fContext->move_to(px, py);
      else
         fContext->line_to(px, py);
   }

   fContext->close_path();

   ApplyFillBrush();
}

////////////////////////////////////////////////////////////////////////////////
/// Paint filled area.

void TGtk4PadPainter::DrawFillArea(Int_t nPoints, const Float_t *xs, const Float_t *ys)
{
   if ((nPoints < 3) || !SetFillBrush())
      return;

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->XtoPixel(xs[n]) : fPaintPad->XtoAbsPixel(xs[n]);
      auto py = fPaintLocal ? fPaintPad->YtoPixel(ys[n]) : fPaintPad->YtoAbsPixel(ys[n]);
      if (n == 0)
         fContext->move_to(px, py);
      else
         fContext->line_to(px, py);
   }

   fContext->close_path();

   ApplyFillBrush();
}

////////////////////////////////////////////////////////////////////////////////
/// Paint Polyline.

void TGtk4PadPainter::DrawPolyLine(Int_t nPoints, const Double_t *xs, const Double_t *ys)
{
   if ((nPoints < 2) || !SetLinePen())
      return;

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->XtoPixel(xs[n]) : fPaintPad->XtoAbsPixel(xs[n]);
      auto py = fPaintLocal ? fPaintPad->YtoPixel(ys[n]) : fPaintPad->YtoAbsPixel(ys[n]);
      if (n == 0)
         fContext->move_to(px, py);
      else
         fContext->line_to(px, py);
   }

   fContext->stroke();
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polyline.

void TGtk4PadPainter::DrawPolyLine(Int_t nPoints, const Float_t *xs, const Float_t *ys)
{
   if ((nPoints < 2) || !SetLinePen())
      return;

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->XtoPixel(xs[n]) : fPaintPad->XtoAbsPixel(xs[n]);
      auto py = fPaintLocal ? fPaintPad->YtoPixel(ys[n]) : fPaintPad->YtoAbsPixel(ys[n]);
      if (n == 0)
         fContext->move_to(px, py);
      else
         fContext->line_to(px, py);
   }

   fContext->stroke();
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polyline in normalized coordinates.

void TGtk4PadPainter::DrawPolyLineNDC(Int_t nPoints, const Double_t *u, const Double_t *v)
{
   if ((nPoints < 2) || !SetLinePen())
      return;

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->UtoPixel(u[n]) : fPaintPad->UtoAbsPixel(u[n]);
      auto py = fPaintLocal ? fPaintPad->VtoPixel(v[n]) : fPaintPad->VtoAbsPixel(v[n]);
      if (n == 0)
         fContext->move_to(px, py);
      else
         fContext->line_to(px, py);
   }

   fContext->stroke();
}

////////////////////////////////////////////////////////////////////////////////
/// Helper function to paint markers

template<typename T>
void TGtk4PadPainter::DrawMarkersHelper(Int_t nPoints, const T *x, const T *y)
{
   if (!fContext || nPoints < 1)
      return;

   SetGtk4Color(GetAttMarker().GetMarkerColor());

   auto markerLineWidth = TAttMarker::GetMarkerLineWidth(GetAttMarker().GetMarkerStyle());
   Int_t markerSize = 0;              ///< size of simple markers
   std::vector<TPoint> markerShape;   ///< marker shape points
   auto markerType = GetAttMarker().GetMarkerShape(markerSize, markerShape);

   if ((markerType == TAttMarker::kShapeDot) || (markerLineWidth > 0)) {
      fContext->set_line_width(markerLineWidth);
   }

   for (Int_t n = 0; n < nPoints; ++n) {
      auto px = fPaintLocal ? fPaintPad->XtoPixel(x[n]) : fPaintPad->XtoAbsPixel(x[n]);
      auto py = fPaintLocal ? fPaintPad->YtoPixel(y[n]) : fPaintPad->YtoAbsPixel(y[n]);
      Int_t cnt = 0;

      switch(markerType) {
         case TAttMarker::kShapeDot:
            fContext->rectangle(px + 0.5, py + 0.5, 1., 1.);
            fContext->fill();
            break;
         case TAttMarker::kShapeCircle:
            fContext->arc(px, py, markerSize / 2, 0.0, 2.0 * TMath::Pi());
            fContext->stroke();
            break;
         case TAttMarker::kShapeFilledCircle:
            // hollow or filled circle
            fContext->arc(px, py, markerSize / 2, 0.0, 2.0 * TMath::Pi());
            fContext->fill();
            break;
         case TAttMarker::kShapePolyLine:
            // hollow polygon
            for (auto &pnt : markerShape)
               if (cnt++)
                  fContext->line_to(px + pnt.fX, py + pnt.fY);
               else
                  fContext->move_to(px + pnt.fX, py + pnt.fY);
            fContext->stroke();
            break;
         case TAttMarker::kShapeFilledArea:
            // filled polygon
            for (auto &pnt : markerShape)
               if (cnt++)
                  fContext->line_to(px + pnt.fX, py + pnt.fY);
               else
                  fContext->move_to(px + pnt.fX, py + pnt.fY);
            fContext->close_path();
            fContext->fill();
            break;
         case TAttMarker::kShapeSegments:
            // segmented line
            for (size_t i = 0; i < markerShape.size() - 1; i += 2) {
               fContext->move_to(px + markerShape[i].fX, py + markerShape[i].fY);
               fContext->line_to(px + markerShape[i+1].fX, py + markerShape[i+1].fY);
               if (i == markerShape.size() - 2)
                  fContext->stroke();
               else
                  fContext->stroke_preserve();
            }
            break;
         case TAttMarker::kShapeTriangles:
            // filled triangles
            for (size_t i = 0; i < markerShape.size() - 2; i += 3) {
               fContext->move_to(px + markerShape[i].fX, py + markerShape[i].fY);
               fContext->line_to(px + markerShape[i+1].fX, py + markerShape[i+1].fY);
               fContext->line_to(px + markerShape[i+2].fX, py + markerShape[i+2].fY);
               fContext->close_path();
               if (i == markerShape.size() - 3)
                  fContext->fill();
               else
                  fContext->fill_preserve();
            }
            break;
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polymarker.

void TGtk4PadPainter::DrawPolyMarker(Int_t nPoints, const Double_t *x, const Double_t *y)
{
   DrawMarkersHelper<Double_t>(nPoints, x, y);
}

////////////////////////////////////////////////////////////////////////////////
/// Paint polymarker.

void TGtk4PadPainter::DrawPolyMarker(Int_t nPoints, const Float_t *x, const Float_t *y)
{
   DrawMarkersHelper<Float_t>(nPoints, x, y);
}

////////////////////////////////////////////////////////////////////////////////
/// Produce image

void TGtk4PadPainter::SaveImage(TVirtualPad * /* pad */, const char * /* fileName */, Int_t /* gtype */) const
{
}

////////////////////////////////////////////////////////////////////////////////
/// Render TTF glyphs on drawable area

void TGtk4PadPainter::DrawTTFglyphs(Int_t px, Int_t py, TTFhandle &ttf, ETextMode /* mode */)
{
   if (!fContext)
      return;

   // position inside the pad is provided, therefore shift it to global image
   if (!fPaintLocal) {
      px += fPad->UtoAbsPixel(0);
      py += fPad->VtoAbsPixel(1);
   }

   SetGtk4Color(GetAttText().GetTextColor());

   for (UInt_t nglyph = 0; nglyph < ttf.GetNumGlyphs(); nglyph++) {
      Int_t bx = 0, by = 0;
      UChar_t *buffer = nullptr;
      UInt_t width = 0, rows = 0, pitch = 0;
      if (!ttf.GetGlyphData(nglyph, bx, by, buffer, width, rows, pitch))
         continue;

      // Cairo's A1/A8 surfaces need their own row stride (padding), which
      // usually differs from FreeType's bmp.pitch
      auto format = ttf.GetSmoothing() ? Cairo::Surface::Format::A8 : Cairo::Surface::Format::A1;
      auto stride = Cairo::ImageSurface::format_stride_for_width(format, width);
      std::vector<unsigned char> data(stride * rows, 0);

      if (ttf.GetSmoothing()) {
         // here copy row by raw
         for (unsigned int row = 0; row < rows; ++row)
            std::memcpy(data.data() + row * stride, buffer + row * pitch, width);
      } else {
         auto reverse_bits = [](unsigned char b) {
            b = ((b & 0xF0) >> 4) | ((b & 0x0F) << 4); // Swap nibbles (4-bit halves)
            b = ((b & 0xCC) >> 2) | ((b & 0x33) << 2); // Swap bit pairs
            b = ((b & 0xAA) >> 1) | ((b & 0x55) << 1); // Swap adjacent bits
            return b;
         };

         const unsigned int row_bytes = (width + 7) / 8;

         for (unsigned int row = 0; row < rows; ++row) {
            const unsigned char* src = buffer + row * pitch;
            unsigned char* dst = data.data() + row * stride;

            // here copy row by raw and reverse bits
            for (unsigned int col = 0; col < row_bytes; ++col)
               dst[col] = reverse_bits(src[col]);
         }
      }

      auto surface =
         Cairo::ImageSurface::create(data.data(), format, width, rows, stride);

      fContext->mask(surface, px + bx, py + by);
   }
}


////////////////////////////////////////////////////////////////////////////////
/// Render image on drawable area

void TGtk4PadPainter::DrawImage(TImage *img, Int_t px, Int_t py, Int_t)
{
   // position inside the pad is provided, therefore shift it to global image
   if (!fPaintLocal) {
      px += fPad->UtoAbsPixel(0);
      py += fPad->VtoAbsPixel(1);
   }

   auto width = img->GetWidth();
   auto height = img->GetHeight();
   auto argbBuffer = (unsigned char*) img->GetArgbArray();

   int stride = Cairo::ImageSurface::format_stride_for_width(Cairo::Surface::Format::ARGB32, width);

   Cairo::RefPtr<Cairo::ImageSurface> surface =
      Cairo::ImageSurface::create(argbBuffer, Cairo::Surface::Format::ARGB32, width, height, stride);

   fContext->set_source(surface, px, py);

   fContext->paint();
}

////////////////////////////////////////////////////////////////////////////////
/// extract image from recent drawing

Bool_t TGtk4PadPainter::FillImageFromPad(TImage *image, TVirtualPad *pad) const
{
   auto canv = pad->GetCanvas();

   if (canv != fDrawArea->GetCanvas()) {
      ::Error("TGtk4PadPainter::FillImageFromPad", "Provided pad does not belong to the canvas");
      return kFALSE;
   }

   auto cache = fDrawArea->GetCache();
   if (!cache) {
      ::Error("TGtk4PadPainter::FillImageFromPad", "Canvas was not rendered yet");
      return kFALSE;
   }

   if (cache->get_format() != Cairo::Surface::Format::ARGB32) {
      ::Error("TGtk4PadPainter::FillImageFromPad", "Wrong internal format of cached image");
      return kFALSE;
   }

   int width = cache->get_width();
   int height = cache->get_height();
   int stride = cache->get_stride();
   const uint8_t* raw_data = cache->get_data();

   int x = 0, y = 0, w = width, h = height;

   if (pad != canv) {
      x = pad->UtoAbsPixel(0);
      y = pad->VtoAbsPixel(1);
      w = pad->GetPadWidth();
      h = pad->GetPadHeight();
   } else if (stride == width * 4) {
      // special case when raw data can be used as is
      image->FromBitmap((const UChar_t *) raw_data, width, height);
      return kTRUE;
   }

   std::vector<UChar_t> pixels(w * h * 4);

   for (int i = 0; i < h; ++i) {
      // Find the start of the current row in the Cairo surface
      const uint8_t* row_src = raw_data + (i + y) * stride + x * 4;

      // Find where to put it in our tightly packed output vector
      auto row_dest = pixels.data() + i * w * 4;

      std::copy(row_src, row_src + w * 4, row_dest);
    }

   image->FromBitmap(pixels.data(), w, h);

   return kTRUE;
}

////////////////////////////////////////////////////////////////////////////////
/// Handle paint stages

void TGtk4PadPainter::PaintStage(TVirtualPad &pad, EPaintStage stage)
{
   switch(stage) {
      case kBeginCanvas:
         fContext = fDrawArea->CreateCacheContext(0); // 0 is main context
         break;
      case kBeginPad:
         fPaintPad = &pad;
         fPaintLocal = kFALSE; // use global coordinates when pad selected for painting
         break;
      case kBeginCanvasDbl:
         fContext = nullptr;
         break;
      case kBeginPixamp: {
         Int_t id = pad.GetPixmapID();
         if (id <= 0)
            Fatal("PaintStage", "Wrong pixmap id");
         fContext = fDrawArea->CreateCacheContext(id);
         fPaintPad = &pad;
         fPaintLocal = kTRUE; // use local coordinates when paint inside pixmap
         break;
      }
      case kBeginCopyPixmaps:
         fContext = fDrawArea->CreateCacheContext(0); // select main canvas context
         break;
      case kEndCanvas:
         fContext = nullptr;
         fDrawArea->ResetCacheContext();
         fPaintPad = nullptr; // no output
         break;
   }
}
