// Author: Sergey Linev, GSI   30/11/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_Gtk4Window
#define ROOT_Gtk4Window

#include <gtkmm.h>

#include "Gtk4DrawArea.h"
#include "Gtk4CanvasContent.h"
#include <vector>
#include <string>

class TCanvas;

class Gtk4Window : public Gtk::Window {
public:
   Gtk4Window(TCanvas *canv = nullptr, unsigned width = 400, unsigned height = 200);
   virtual ~Gtk4Window();

   Gtk4CanvasContent *GetContent() { return &m_Content; }

private:
   // Child widgets:
   Gtk4CanvasContent m_Content;
};

#endif
