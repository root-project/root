// @(#)root/cocoa:$Id$
// Author: Sergey Linev   25/11/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_QuartzDrawable
#define ROOT_QuartzDrawable

#include "TVirtualX.h"

#include "X11Drawable.h"

class TGCocoa;

/// Description of a Quratz window or pixmap.

class QuartzDrawable : public TVirtualX::XDrawable {
friend class TGCocoa;
protected:
   QuartzView *GetDirectView(const char *calledFrom) const;
   NSObject<X11Drawable> *GetPixmapDrawable(const char *calledFrom) const;

   template<typename StringViewType>
   void DrawTextHelper(Int_t x, Int_t y, Float_t angle, Float_t mgn, StringViewType text, TVirtualX::ETextMode mode);

   void ClearDrawable();

public:
   TGCocoa  &fCocoa;                  ///< reference to TGCocoa instance
   NSObject<X11Drawable> *fDrawable = nullptr; ///< pointer on existing drawable class
   TVirtualX::EDrawMode fDrawMode = TVirtualX::kCopy;
   TAttLine  fAttLine = {-1, -1, -1};  ///< current line attributes
   TAttFill  fAttFill = {-1, -1};     ///< current fill attributes
   TAttMarker fAttMarker = { -1, -1, -1 }; ///< current marker attribute
   TAttText fAttText;                 ///< current text attribute

   QuartzDrawable(Int_t id, TGCocoa &cocoa, NSObject<X11Drawable> *drawable);
   ~QuartzDrawable() override;

   Bool_t    IsNull() const final;

   void      SetAttFill(const TAttFill &) final;
   void      SetAttLine(const TAttLine &) final;
   void      SetAttMarker(const TAttMarker &) final;
   void      SetAttText(const TAttText &) final;
   void      SetDrawMode(TVirtualX::EDrawMode) final;
   TVirtualX::EDrawMode GetDrawMode() final;
   void      ClearWindow() final;
   void      CloseWindow() final;
   void      UpdateWindow(Int_t) final;
   void      SetOpacity(Int_t) final;
   void      CopyPixmap(Int_t, Int_t, Int_t) final;

   void      DrawBox(Int_t, Int_t, Int_t, Int_t, TVirtualX::EBoxMode) final;
   void      DrawFillArea(std::span<TPoint>) final;
   void      DrawLine(Int_t, Int_t, Int_t, Int_t) final;
   void      DrawPolyLine(std::span<TPoint>) final;
   void      DrawLinesSegments(std::span<TPoint>) final;
   void      DrawPolyMarker(std::span<TPoint>) final;
   void      DrawText(Int_t, Int_t, Float_t, Float_t, std::string_view, TVirtualX::ETextMode) final;
   void      DrawText(Int_t, Int_t, Float_t, Float_t, std::wstring_view, TVirtualX::ETextMode) final;
   void      DrawTTFglyphs(Int_t, Int_t, TTFhandle &, TVirtualX::ETextMode) final;
   Int_t     WriteGIF(const char *) final;

};

#endif
