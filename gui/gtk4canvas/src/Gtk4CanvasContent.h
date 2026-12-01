// Author: Sergey Linev, GSI   12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_Gtk4CanvasContent
#define ROOT_Gtk4CanvasContent

#include <gtkmm.h>

#include "Gtk4DrawArea.h"
#include <vector>
#include <string>

class TCanvas;

class Gtk4CanvasContent : public Gtk::Box {
public:
   Gtk4CanvasContent(TCanvas *canv = nullptr);
   virtual ~Gtk4CanvasContent();

   void SetParentWindow(Gtk::Window *window) { fParentWindow = window; }

   Gtk4DrawArea *GetDrawArea() { return &m_DrawArea; }

   void ApplyCanvasStatusBits();

   void SetViewMenubar(bool);
   void SetViewToolbar(bool);
   void SetViewEventStatus(bool);
   void SetViewToolTip(bool);

   bool IsViewMenubar() const;
   bool IsViewToolbar() const;
   bool IsViewEventStatus() const;
   bool IsViewToolTip() const;

private:
   const std::vector<std::string> &GetSupportedFileFormats() const;

   // Signal handlers:

   void on_status_changed(const char *msg);
   void on_show_toolbar_changed(const Glib::VariantBase &);
   void on_show_eventstatus_changed(const Glib::VariantBase &);
   void on_show_tooltip_changed(const Glib::VariantBase &);
   void on_file_selected(const Glib::RefPtr<Gio::AsyncResult> &result);
   void on_save_selected(const Glib::RefPtr<Gio::AsyncResult> &result);
   void on_openRootFile();
   void on_saveCanvas(const std::string &fname, const std::string &opt);
   void on_saveCanvasAs();
   void on_printCanvas();

   void fillSaveMenu(TCanvas *canv);
   void fillMenuBar(TCanvas *canv);

   void fillToolBar();

   void clickToolButton(int id);

   Glib::RefPtr<Gio::SimpleActionGroup> m_action_group;
   std::string fCanvasFileName;
   Glib::RefPtr<Gio::Menu> fSaveMenu;

   Glib::RefPtr<Gtk::FileDialog> m_file_dialog;
   Glib::RefPtr<Gtk::FileDialog> m_save_dialog;

   // Child widgets:
   Gtk::PopoverMenuBar *m_MenuBar = nullptr;
   Gtk::Box m_ToolBar;
   Gtk4DrawArea m_DrawArea;
   Gtk::Statusbar m_StatusBar;
   unsigned int fContextId = 0;

   Gtk::Window *fParentWindow = nullptr;
};

#endif
