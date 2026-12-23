// Author: Sergey Linev, GSI   12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "TGtk4Canvas.h"

#include "TGtk4PadPainter.h"
#include "TGtk4GuiFactory.h"

#include "TSystem.h"
#include "TStyle.h"
#include "TCanvas.h"
#include "TROOT.h"
#include "TClass.h"
#include "TError.h"
#include "TMath.h"
#include "TEnv.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>

#include <gtkmm.h>

#include "Gtk4Window.h"

using namespace ROOT::Experimental;

/** \class TGtk4Canvas
    \ingroup gtk4canvas
    \brief Basic TCanvasImp ABI implementation for Gtk4
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor

TGtk4Canvas::TGtk4Canvas(TCanvas *c, const char *name, Int_t x, Int_t y, UInt_t width, UInt_t height)
   : TCanvasImp(c, name, x, y, width, height)
{
   fUsesDoubleBuffer = kFALSE;

   Int_t value = gEnv->GetValue("Canvas.UseDoubleBuffer", -1);
   if (value == 1)
      fUsesDoubleBuffer = kTRUE;
   else if (value == 0)
      fUsesDoubleBuffer = kFALSE;
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor

TGtk4Canvas::~TGtk4Canvas()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Initialize window for the Gtk4 canvas

Int_t TGtk4Canvas::InitWindow()
{
   return TGtk4PadPainter::kCanvasID; // used only when select drawable
}

////////////////////////////////////////////////////////////////////////////////
/// Creates pad painter

TVirtualPadPainter *TGtk4Canvas::CreatePadPainter()
{
   return new TGtk4PadPainter(fDrawArea, fUsesDoubleBuffer);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Close canvas - not implemented

void TGtk4Canvas::Close()
{
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Show canvas

void TGtk4Canvas::Show()
{
   if (fWindow)
      fWindow->present();
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Show menu bar

void TGtk4Canvas::ShowMenuBar(Bool_t on)
{
   if (fContent)
      fContent->SetViewMenubar(on);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Show status bar

void TGtk4Canvas::ShowStatusBar(Bool_t on)
{
   if (fContent)
      fContent->SetViewEventStatus(on);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Show tool bar

void TGtk4Canvas::ShowToolBar(Bool_t on)
{
   if (fContent)
      fContent->SetViewToolbar(on);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Show tool tips

void TGtk4Canvas::ShowToolTips(Bool_t on)
{
   if (fContent)
      fContent->SetViewToolTip(on);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns kTRUE if canvas has toobar

Bool_t TGtk4Canvas::HasToolBar() const
{
   return fContent ? fContent->IsViewToolbar() : kFALSE;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns kTRUE if canvas has menu bar

Bool_t TGtk4Canvas::HasMenuBar() const
{
   return fContent ? fContent->IsViewMenubar() : kFALSE;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns kTRUE if canvas has status bar

Bool_t TGtk4Canvas::HasStatusBar() const
{
   return fContent ? fContent->IsViewEventStatus() : kFALSE;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns kTRUE if tooltips are activated

Bool_t TGtk4Canvas::HasToolTips() const
{
   return fContent ? fContent->IsViewToolTip() : kFALSE;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Set window position

void TGtk4Canvas::SetWindowPosition(Int_t, Int_t)
{
   // not directly possible in gtk4
   //if (fWindow)
   //   fWindow->move(x, y);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Set window size

void TGtk4Canvas::SetWindowSize(UInt_t w, UInt_t h)
{
   if (fWindow)
      fWindow->set_default_size(w, h);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Set window title

void TGtk4Canvas::SetWindowTitle(const char *newTitle)
{
   if (fWindow)
      fWindow->set_title(newTitle);
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Set fixed canvas size - not supported yet in gtk

void TGtk4Canvas::SetCanvasSize(UInt_t cw, UInt_t ch)
{
   fFixedSize = kTRUE;
   if ((cw > 0) && (ch > 0)) {
      // Canvas()->fCw = cw;
      // Canvas()->fCh = ch;
   } else {
      // temporary value, will be reported back from client
      // Canvas()->fCw = Canvas()->fWindowWidth;
      // Canvas()->fCh = Canvas()->fWindowHeight;
   }
}

//////////////////////////////////////////////////////////////////////////
/// Set cursor

void TGtk4Canvas::SetCursor(ECursor cursor)
{
   const char *id = nullptr;
   switch(cursor) {
      case kBottomLeft: id = "sw-resize"; break;
      case kBottomRight: id = "se-resize"; break;
      case kTopLeft: id = "nw-resize"; break;
      case kTopRight: id = "ne-resize"; break;
      case kBottomSide: id = "s-resize"; break;
      case kLeftSide: id = "w-resize"; break;
      case kTopSide: id = "n-resize"; break;
      case kRightSide: id = "r-resize"; break;
      case kMove: id = "move"; break;
      case kCross: id = "crosshair"; break;
      case kArrowHor: id = "ns-resize"; break;
      case kArrowVer: id = "ew-resize"; break;
      case kHand: id = "grab"; break;
      case kRotate: id = "grab"; break;
      case kPointer: id = "pointer"; break;
      case kArrowRight: id = "ew-resize"; break;
      case kCaret: id = "text"; break;
      case kWatch: id = "wait"; break;
      case kNoDrop: id = "no-drop"; break;
      default: id = "default"; break;
   }
   if (id && fDrawArea)
      fDrawArea->set_cursor(id);
}


//////////////////////////////////////////////////////////////////////////////////////////
/// Iconify browser window

void TGtk4Canvas::Iconify()
{
   if (fWindow)
      fWindow->minimize();
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Raise browser window

void TGtk4Canvas::RaiseWindow()
{
   if (fWindow)
      fWindow->present();
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns canvas geometry

void TGtk4Canvas::GetCanvasGeometry(Int_t wid, UInt_t &w, UInt_t &h)
{
   if (fDrawArea && (wid == TGtk4PadPainter::kCanvasID)) {
      w = TMath::Max(fDrawArea->get_width(), 20);
      h = TMath::Max(fDrawArea->get_height(), 20);
   } else {
      w = 780;
      h = 580;
   }
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Returns window geometry including borders and menus

UInt_t TGtk4Canvas::GetWindowGeometry(Int_t &x, Int_t &y, UInt_t &w, UInt_t &h)
{
   if (fWindow) {
      // gtk4 does not deliver position
      x = y = 0;
      w = fWindow->get_width();
      h = fWindow->get_height();
   } else {
      x = y = 0;
      w = 800;
      h = 600;
   }

   return 0;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// if canvas or any subpad was modified,
/// invoke gtk4 queue_draw() which will trigger redraw area

Bool_t TGtk4Canvas::PerformUpdate(Bool_t async)
{
   if (!Canvas()->IsAnyNeedRepaint() || !fDrawArea)
      return kTRUE;

   fDrawArea->queue_draw();

   if (!async) {
      if (auto display = fDrawArea->get_display()) {
         // Flushes all render requests and locks the local thread
         // until the windowing manager acknowledges processing complete.
         display->sync();
      }
   }

   return kTRUE;
}

//////////////////////////////////////////////////////////////////////////////////////////
/// Increment canvas version and force sending data to client - do not wait for reply

void TGtk4Canvas::ForceUpdate()
{
   if (fDrawArea)
      fDrawArea->queue_draw();
}


Glib::RefPtr<Glib::MainContext> gt4k_context;
Glib::RefPtr<Gtk::Application> gt4k_app;

namespace {

class TGtk4Timer : public TTimer {
public:
   TGtk4Timer(Long_t milliSec, Bool_t mode) :
      TTimer(milliSec, mode) {}

   void Timeout() override
   {
      // just flush all events,
      // false - do not wait/sleep for next mouse events, just exit
      while (gt4k_context->pending())
         gt4k_context->iteration(false);
   }

};

}


//////////////////////////////////////////////////////////////////////////////////////////////////
/// Static method to create TGtk4Canvas instance
/// Used by plugin manager to directly create TGtk4Canvas without gui factory

TCanvasImp *TGtk4Canvas::NewCanvas(TCanvas *c, const char *name, Int_t x, Int_t y, UInt_t width, UInt_t height)
{
   static TGtk4Timer *gtk4_timer = nullptr;

   if (!gtk4_timer) {
      Glib::init();

      gt4k_app = Gtk::Application::create("org.example.customloop");

      gt4k_context = Glib::MainContext::get_default();

      gtk4_timer = new TGtk4Timer(5, kTRUE);
      gtk4_timer->TurnOn();
   }

   auto widget = new Gtk4Window(c, width, height);

   auto content = widget->GetContent();

   auto draw_area = content->GetDrawArea();

   widget->present();

   // workaround to let gtk4 time for first rendering of the widget

   int cnt = 10;
   while (cnt-- > 0 && (draw_area->get_width() <= 0)) {
      while (gt4k_context->pending())
         gt4k_context->iteration(false);
   }

   auto imp = new TGtk4Canvas(c, name, x, y, width, height);

   imp->fWindow = widget;
   imp->fContent = content;
   imp->fDrawArea = draw_area;

   // now can set canvas
   draw_area->SetCanvas(c);

   content->ApplyCanvasStatusBits();

   draw_area->queue_draw(); // request to update painting

   return imp;
}


TCanvas *TGtk4Canvas::EmbedGtk4Canvas(Gtk::Window *window, Gtk::Box &place, const char *name)
{
   if (!window) {
      ::Error("TGtk4Canvas::EmbedGtk4Canvas", "Gtk::Window for canvas widget now specified");
      return nullptr;
   }

   // here we embed ROOT canvas in running Gtk4 application and therefore
   // need to provide way to run ROOT events
   static sigc::connection conn = Glib::signal_timeout().connect([]() -> bool {
      if (!gSystem)
         return false; // Return false to stop the timer
      gSystem->ProcessEvents();
      return true;
   }, 10);

   // force usage of qt6 gui factory
   if (!dynamic_cast<TGtk4GuiFactory *>(gGuiFactory)) {
      delete gGuiFactory;
      gGuiFactory = new TGtk4GuiFactory();
   }

   TCanvas *c = new TCanvas(false);
   c->SetName(name);
   c->SetTitle("embed gtk4 canvas");
   c->SetBatch(kFALSE);
   // all extra elements are disabled by default
   c->SetBit(TCanvas::kMenuBar, kFALSE);
   c->SetBit(TCanvas::kShowToolBar, kFALSE);
   c->SetBit(TCanvas::kShowEventStatus, kFALSE);

   auto content = new Gtk4CanvasContent(c);
   content->SetParentWindow(window); // need for dialogs
   auto draw_area = content->GetDrawArea();

   place.append(*content);

   int width = TMath::Max(20, place.get_width());
   int height = TMath::Max(20, place.get_height());

   auto imp = new TGtk4Canvas(c, name, 0, 0, width, height);

   imp->fWindow = nullptr; // not yet specified
   imp->fContent = content;
   imp->fDrawArea = draw_area;

   // now can set canvas
   draw_area->SetCanvas(c);
   draw_area->queue_draw(); // request to update painting

   content->ApplyCanvasStatusBits();

   c->SetCanvasImp(imp);

   return c;
}
