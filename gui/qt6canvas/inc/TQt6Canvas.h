// Author: Sergey Linev, GSI   26/06/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_TQt6Canvas
#define ROOT_TQt6Canvas

#include "TCanvasImp.h"

class QWidget;
class QCanvasWidget;
class QPaintWidget;

namespace ROOT {
namespace Experimental {


class TQt6Canvas : public TCanvasImp {

protected:

   QCanvasWidget *fCanvasWidget = nullptr;
   QPaintWidget *fPaintWidget = nullptr;

   Bool_t fFixedSize = kFALSE;      ///<! true when fixed-size canvas is configured
   UInt_t fClientBits = 0;          ///<! latest status bits from client like editor visible or not

   Bool_t PerformUpdate(Bool_t async) override;
   TVirtualPadPainter *CreatePadPainter() override;

   Bool_t IsUsesVirtualX() const override { return kFALSE; }

   void AssignStatusBits(UInt_t bits);


public:
   TQt6Canvas(TCanvas *c, const char *name, Int_t x, Int_t y, UInt_t width, UInt_t height);
   ~TQt6Canvas() override;

   QCanvasWidget *GetCanvasWidget() const { return fCanvasWidget; }
   QPaintWidget *GetPaintWidget() const { return fPaintWidget; }

   Int_t InitWindow() override;
   void Close() override;
   void Show() override;

   UInt_t GetWindowGeometry(Int_t &x, Int_t &y, UInt_t &w, UInt_t &h) override;
   void GetCanvasGeometry(Int_t wid, UInt_t &w, UInt_t &h) override;
   void ResizeCanvasWindow(Int_t) override {}
   void UpdateDisplay(Int_t = 0, Bool_t = kFALSE) override {}

   void ShowMenuBar(Bool_t = kTRUE) override { }
   void ShowStatusBar(Bool_t = kTRUE) override { }
   void ShowEditor(Bool_t = kTRUE) override {  }
   void ShowToolBar(Bool_t = kTRUE) override { }
   void ShowToolTips(Bool_t  = kTRUE) override { }

   void ForceUpdate() override;

   void SetWindowPosition(Int_t x, Int_t y) override;
   void SetWindowSize(UInt_t w, UInt_t h) override;
   void SetWindowTitle(const char *newTitle) override;
   void SetCanvasSize(UInt_t w, UInt_t h) override;
   void SetCursor(ECursor cursor) override;
   void Iconify() override;
   void RaiseWindow() override;

   Bool_t HasEditor() const override;
   Bool_t HasMenuBar() const override;
   Bool_t HasStatusBar() const override;
   Bool_t HasToolBar() const override { return kFALSE; }
   Bool_t HasToolTips() const override;

   static TCanvasImp *NewCanvas(TCanvas *c, const char *name, Int_t x, Int_t y, UInt_t width, UInt_t height);

   static TCanvas *EmbedQt6Canvas(class QWidget *parent, const char *name);

   ClassDefOverride(TQt6Canvas, 0) // Qt6 implementation for TCanvasImp
};

} // namespace Experimental
} // namespace ROOT

#endif
