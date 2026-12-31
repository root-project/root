// Author:  Sergey Linev, GSI  12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_TGtk4PadPainter
#define ROOT_TGtk4PadPainter

#include "TPadPainterBase.h"

class Gtk4DrawArea;
class TTFhandle;

namespace Cairo {
   class Context;
}

namespace ROOT {
namespace Experimental {

class TGtk4Canvas;

class TGtk4PadPainter : public TPadPainterBase {

friend class TGtk4Canvas;

protected:

   enum { kCanvasID = 111222333 };

   Gtk4DrawArea *fDrawArea = nullptr;

   Bool_t fUsesDoubleBuffer = kFALSE; ///< global flag set double-buffer usage

   int fCustomPattern = 0;

   Cairo::Context *fContext = nullptr; ///< current context during painting

   TVirtualPad *fPaintPad = nullptr; ///< current painting pad
   Bool_t fPaintLocal = kFALSE; ///< when current paint operations use local coordinates

   void SetGtk4Color(Color_t id);
   Bool_t SetLinePen();
   Bool_t SetFillBrush();
   void ApplyFillBrush();

   template<typename T>
   void DrawMarkersHelper(Int_t nPoints, const T *x, const T *y);

public:

   TGtk4PadPainter(Gtk4DrawArea *widget = nullptr, Bool_t dblbuffer = kFALSE)
   {
      fDrawArea = widget;
      fUsesDoubleBuffer = dblbuffer;
   }

   Gtk4DrawArea *GetDrawArea() const { return fDrawArea; }

   Bool_t   HasTTFonts() const override { return kTRUE; }

   Bool_t   IsNative() const override { return kTRUE; }

   void     SetOpacity(Int_t percent) override;

   //2. "Off-screen management" part.
   // return non-zero value to let execute painting code
   Int_t    CreateDrawable(UInt_t width, UInt_t height) override;
   Int_t    ResizeDrawable(Int_t id, UInt_t width, UInt_t height) override;
   void     SelectDrawable(Int_t id) override;
   void     ClearDrawable() override {}
   void     CopyDrawable(Int_t id, Int_t x, Int_t y) override;
   void     DestroyDrawable(Int_t id) override;
   void     SetDoubleBuffer(Int_t /* device */, Int_t /* mode */) override {}
   Bool_t   IsImplementDoubleBuffer() const override { return fUsesDoubleBuffer; }

   //jpg, png, bmp, gif output.
   void     SaveImage(TVirtualPad *, const char *, Int_t) const override;

   //TASImage support (noop for a non-gl pad).
   void     DrawPixels(const unsigned char *pixelData, UInt_t width, UInt_t height,
                       Int_t dstX, Int_t dstY, Bool_t enableAlphaBlending) override;

   void     DrawLine(Double_t x1, Double_t y1, Double_t x2, Double_t y2) override;
   void     DrawLineNDC(Double_t u1, Double_t v1, Double_t u2, Double_t v2) override;

   void     DrawBox(Double_t x1, Double_t y1, Double_t x2, Double_t y2, EBoxMode mode) override;
   //TPad needs double and float versions.
   void     DrawFillArea(Int_t n, const Double_t *x, const Double_t *y) override;
   void     DrawFillArea(Int_t n, const Float_t *x, const Float_t *y) override;

   //TPad needs both double and float versions of DrawPolyLine.
   void     DrawPolyLine(Int_t n, const Double_t *x, const Double_t *y) override;
   void     DrawPolyLine(Int_t n, const Float_t *x, const Float_t *y) override;
   void     DrawPolyLineNDC(Int_t n, const Double_t *u, const Double_t *v) override;

   //TPad needs both versions.
   void     DrawPolyMarker(Int_t n, const Double_t *x, const Double_t *y) override;
   void     DrawPolyMarker(Int_t n, const Float_t *x, const Float_t *y) override;

   void     DrawTTFglyphs(Int_t x, Int_t y, TTFhandle &ttf, ETextMode mode) override;

   void     DrawImage(TImage *img, Int_t x, Int_t y, Int_t flags = 0) override;

   Bool_t   FillImageFromPad(TImage *image, TVirtualPad *pad) const override;

   Bool_t   IsSupportAlpha() const override { return kTRUE; }

   void     PaintStage(TVirtualPad &pad, EPaintStage stage) override;

private:
   //Let's make this clear:
   TGtk4PadPainter(const TGtk4PadPainter &rhs) = delete;
   TGtk4PadPainter(TGtk4PadPainter && rhs) = delete;
   TGtk4PadPainter & operator = (const TGtk4PadPainter &rhs) = delete;
   TGtk4PadPainter & operator = (TGtk4PadPainter && rhs) = delete;

   ClassDefOverride(TGtk4PadPainter, 0) // Pad painter on Gtk4 canvas
};

} // namespace Experimental
} // namespace ROOT

#endif
