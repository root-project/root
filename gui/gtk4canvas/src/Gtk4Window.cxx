// Author: Sergey Linev, GSI   30/11/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "Gtk4Window.h"


/** \class Gtk4Window
    \ingroup gtk4canvas
*/


Gtk4Window::Gtk4Window(TCanvas *canv, unsigned width, unsigned height)
: m_Content(canv)
{
  set_title("canvas widget");
  set_default_size(width, height);

  set_child(m_Content);

  m_Content.SetParentWindow(this);
}

Gtk4Window::~Gtk4Window()
{
}
