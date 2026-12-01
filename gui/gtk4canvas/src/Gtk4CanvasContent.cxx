// Author: Sergey Linev, GSI   12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/


#include "Gtk4CanvasContent.h"

#include <gtkmm.h>

#include <iostream>
#include <filesystem>

#include "TROOT.h"
#include "TTimer.h"
#include "TFile.h"
#include "TCanvas.h"
#include "TError.h"
#include "TApplication.h"


enum { kFileNewCanvas, kFileOpen, kFileSaveAs, kFilePrint, kOptionInterrupt, kOptionRefresh,
       kInspectRoot, kToolsBrowser, kToolModify, kToolArc, kToolLine, kToolArrow, kToolDiamond,
       kToolEllipse, kToolPad, kToolPave, kToolPLabel, kToolPText, kToolPsText, kToolGraph,
       kToolCurlyLine, kToolCurlyArc, kToolLatex, kToolMarker, kToolCutG };

struct ToolBarData_t {
   const char *fPixmap;
   const char *fTipText;
   Bool_t      fStayDown;
   Int_t       fId;
   void       *fButton;
};

static ToolBarData_t toolBarData[] = {
   // { filename,      tooltip,            staydown,  id,              button}
   { "newcanvas.xpm",  "New",              kFALSE,    kFileNewCanvas,  0 },
   { "open.xpm",       "Open",             kFALSE,    kFileOpen,       0 },
   { "save.xpm",       "Save As",          kFALSE,    kFileSaveAs,     0 },
   { "printer.xpm",    "Print",            kFALSE,    kFilePrint,      0 },
   { "",               "",                 kFALSE,    -1,              0 },
   { "interrupt.xpm",  "Interrupt",        kFALSE,    kOptionInterrupt,0 },
   { "refresh2.xpm",   "Refresh",          kFALSE,    kOptionRefresh,  0 },
   { "",               "",                 kFALSE,    -1,              0 },
   { "inspect.xpm",    "Inspect",          kFALSE,    kInspectRoot,    0 },
//   { "browser.xpm",    "Browser",          kFALSE,    kToolsBrowser,   0 },
   { "",                "",                kFALSE,    -1,              0 },
   { "pointer.xpm",    "Modify",           kFALSE,    kToolModify,     0 },
   { "arc.xpm",        "Arc",              kFALSE,    kToolArc,        0 },
   { "line.xpm",       "Line",             kFALSE,    kToolLine,       0 },
   { "arrow.xpm",      "Arrow",            kFALSE,    kToolArrow,      0 },
   { "diamond.xpm",    "Diamond",          kFALSE,    kToolDiamond,    0 },
   { "ellipse.xpm",    "Ellipse",          kFALSE,    kToolEllipse,    0 },
   { "pad.xpm",        "Pad",              kFALSE,    kToolPad,        0 },
   { "pave.xpm",       "Pave",             kFALSE,    kToolPave,       0 },
   { "pavelabel.xpm",  "Pave Label",       kFALSE,    kToolPLabel,     0 },
   { "pavetext.xpm",   "Pave Text",        kFALSE,    kToolPText,      0 },
   { "pavestext.xpm",  "Paves Text",       kFALSE,    kToolPsText,     0 },
   { "graph.xpm",      "Graph",            kFALSE,    kToolGraph,      0 },
   { "curlyline.xpm",  "Curly Line",       kFALSE,    kToolCurlyLine,  0 },
   { "curlyarc.xpm",   "Curly Arc",        kFALSE,    kToolCurlyArc,   0 },
   { "latex.xpm",      "Text/Latex",       kFALSE,    kToolLatex,      0 },
   { "marker.xpm",     "Marker",           kFALSE,    kToolMarker,     0 },
   { "cut.xpm",        "Graphical Cut",    kFALSE,    kToolCutG,       0 },
   { 0,                0,                  kFALSE,    0,               0 }
};



/** \class Gtk4CanvasContent
    \ingroup gtk4canvas
*/

Gtk4CanvasContent::Gtk4CanvasContent(TCanvas *canv)
: Gtk::Box(Gtk::Orientation::VERTICAL),
  m_ToolBar(Gtk::Orientation::HORIZONTAL, 4)
{

  fillMenuBar(canv);

  fillToolBar();

  m_ToolBar.set_visible(canv->TestBit(TCanvas::kShowToolBar));
  append(m_ToolBar);

  m_DrawArea.set_has_tooltip(canv->TestBit(TCanvas::kShowToolTips));
  m_DrawArea.set_hexpand(true);
  m_DrawArea.set_vexpand(true);
  append(m_DrawArea);

  m_DrawArea.status_changed().connect(sigc::mem_fun(*this, &Gtk4CanvasContent::on_status_changed));

  fContextId = m_StatusBar.get_context_id("main_status");
  m_StatusBar.push("Ready to draw", fContextId);
  m_StatusBar.set_visible(canv->TestBit(TCanvas::kShowEventStatus));
  append(m_StatusBar);
}

Gtk4CanvasContent::~Gtk4CanvasContent()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Fill or update canvas save menu
/// Only performed when canvas name is changed

void Gtk4CanvasContent::fillSaveMenu(TCanvas *canv)
{
   std::string name = canv ? canv->GetName() : "";
   if (name.empty())
      name = "c1";

   if (fCanvasFileName == name)
      return;

   fCanvasFileName = name;

   fSaveMenu->remove_all();

   auto &fmts = GetSupportedFileFormats();
   R__ASSERT(fmts.size() % 3 == 0);
   for (std::size_t p = 0; p < fmts.size(); p += 3) {
      std::string ext = fmts[p+1];
      // cannot define filters with same extension - cannot distinguish which was selected
      if ((ext != "C") && (ext != fmts[p + 2]))
         continue;
      fSaveMenu->append(fCanvasFileName + "." + ext, "canvas.save_" + ext);
   }
}

void Gtk4CanvasContent::fillMenuBar(TCanvas *canv)
{
  m_action_group = Gio::SimpleActionGroup::create();

  m_action_group->add_action("new", []() { std::cout << "New canvas Clicked!\n"; });
  m_action_group->add_action("open", [this]() { on_openRootFile(); });
  m_action_group->add_action("saveas", [this]() { on_saveCanvasAs(); });

  auto &fmts = GetSupportedFileFormats();
  R__ASSERT(fmts.size() % 3 == 0);
  for (std::size_t p = 0; p < fmts.size(); p += 3) {
      std::string ext = fmts[p+1];
      std::string opt = fmts[p+2];
      // cannot define filters with same extension - cannot distinguish which was selected
      if ((ext != "C") && (ext != opt))
         continue;
      m_action_group->add_action("save_" + ext, [this, ext, opt]() { on_saveCanvas(ext, opt); });
  }

  m_action_group->add_action("close", [this]() {
     if (fParentWindow)
        fParentWindow->close();
  });
  m_action_group->add_action("quit", []() {
     gROOT->SetInterrupt(kTRUE);

     if (gApplication)
        TTimer::SingleShot(100, "TApplication",  gApplication, "Terminate()");
  });

  bool isShowToolbar = canv->TestBit(TCanvas::kShowToolBar);

  bool isShowEventStatus = canv->TestBit(TCanvas::kShowEventStatus);

  bool isShowToolTips = canv->TestBit(TCanvas::kShowToolTips);

  bool isShowMenuBar = canv->TestBit(TCanvas::kMenuBar);

  auto toggle_toolbar = Gio::SimpleAction::create_bool("show-toolbar", isShowToolbar);
  toggle_toolbar->signal_change_state().connect(sigc::mem_fun(*this, &Gtk4CanvasContent::on_show_toolbar_changed));
  m_action_group->add_action(toggle_toolbar);

  auto toggle_statusbar = Gio::SimpleAction::create_bool("show-eventstatus", isShowEventStatus);
  toggle_statusbar->signal_change_state().connect(sigc::mem_fun(*this, &Gtk4CanvasContent::on_show_eventstatus_changed));
  m_action_group->add_action(toggle_statusbar);

  auto toggle_tooltip = Gio::SimpleAction::create_bool("show-tooltip", isShowToolTips);
  toggle_tooltip->signal_change_state().connect(sigc::mem_fun(*this, &Gtk4CanvasContent::on_show_tooltip_changed));
  m_action_group->add_action(toggle_tooltip);

  // Bind actions to an identifier prefix name string ("win.new", "win.copy", etc.)
  insert_action_group("canvas", m_action_group);

  // 3. Construct the Abstract Menu Tree Model
  auto menu_model = Gio::Menu::create();


  // --- SECTION "File"

  auto sec1 = Gio::Menu::create();
  sec1->append("New Canvas", "canvas.new");
  sec1->append("Open", "canvas.open");
  sec1->append("Close Canvas", "canvas.close");

  auto sec2 = Gio::Menu::create();

  fSaveMenu = Gio::Menu::create();
  fillSaveMenu(canv);
  sec2->append_submenu("Save", fSaveMenu);
  sec2->append("Save as...", "canvas.saveas");

  auto sec3 = Gio::Menu::create();
  sec3->append("Quit ROOT", "canvas.quit");

  auto file_menu = Gio::Menu::create();
  file_menu->append_section(sec1);
  file_menu->append_section(sec2);
  file_menu->append_section(sec3);

  // Attach File structure onto root Menu Model Bar
  menu_model->append_submenu("File", file_menu);

  // --- SECTION "Edit"
  auto edit_menu = Gio::Menu::create();
  edit_menu->append("Clear pad", "canvas.clearpad");
  edit_menu->append("Clear canvas", "canvas.clearcanvas");

  // CREATE A SUB-MENU ITEM (Nested Layer)
  auto special_paste_submenu = Gio::Menu::create();
  special_paste_submenu->append("Paste Text Only", "canvas.paste");
  special_paste_submenu->append("Paste with Formatting", "canvas.paste");

  // Nest the submenu inside the parent Edit menu container
  edit_menu->append_submenu("Paste Special...", special_paste_submenu);

  // Attach Edit structure onto root Menu Model Bar
  menu_model->append_submenu("Edit", edit_menu);


  // --- SECTION "View"
  auto view_menu = Gio::Menu::create();
  view_menu->append("Editor", "canvas.show-editor");
  view_menu->append("Toolbar", "canvas.show-toolbar");
  view_menu->append("Event Status", "canvas.show-eventstatus");
  view_menu->append("Tooltip", "canvas.show-tooltip");

  menu_model->append_submenu("View", view_menu);

  // 4. Instantiate the PopoverMenuBar from our structured menu tree
  // Gtk::PopoverMenuBar requires a Glib::RefPtr<Gio::MenuModel>
  m_MenuBar = Gtk::make_managed<Gtk::PopoverMenuBar>(menu_model);

  m_MenuBar->set_visible(isShowMenuBar);

  m_MenuBar->signal_state_flags_changed().connect([this](Gtk::StateFlags) {
     fillSaveMenu(m_DrawArea.GetCanvas());
  });

  append(*m_MenuBar);
}


Gtk::Image* create_resized_xpm_image(const char *filename)
{
    // 2. Initialize a pointer for our final texture image
    Glib::RefPtr<Gdk::Texture> texture;

    try {
        // Load the original XPM file safely into a Pixbuf
        auto original_pixbuf = Gdk::Pixbuf::create_from_file(filename);

        // Force-resize the XPM image to precisely 16x16 using Bilinear interpolation
        auto scaled_pixbuf = original_pixbuf->scale_simple(16, 16, Gdk::InterpType::BILINEAR);

        // Convert the scaled Pixbuf into a GTK4 Paintable Texture
        texture = Gdk::Texture::create_for_pixbuf(scaled_pixbuf);

    } catch (const Glib::FileError& e) {
        std::cerr << "File system error: " << e.what() << std::endl;
        return nullptr; // Returns an empty image
    } catch (const Gdk::PixbufError& e) {
        std::cerr << "Failed to parse XPM image format: " << e.what() << std::endl;
        return nullptr; // Returns an empty image
    }

    // 3. Create the GTK4 Image widget directly from the validated texture
    auto image = Gtk::make_managed<Gtk::Image>(texture);

    return image;
}


void Gtk4CanvasContent::fillToolBar()
{

   auto css_provider = Gtk::CssProvider::create();

   // Target the button widget structure to minimize interior padding spaces
   css_provider->load_from_data("button { padding: 2px 2px; min-width: 0; min-height: 0; }");

   for (int i = 0; toolBarData[i].fPixmap; i++) {
      auto btn = &(toolBarData[i]);
      if (strlen(btn->fPixmap) == 0) {
         // fToolBar->addSeparator();
         auto separator = Gtk::make_managed<Gtk::Separator>(Gtk::Orientation::VERTICAL);
         m_ToolBar.append(*separator);
         continue;
      }

      auto button = Gtk::make_managed<Gtk::Button>();

      TString iconname = TROOT::GetIconPath();
      iconname.Append("/");
      iconname.Append(btn->fPixmap);

      // 2. Load the icon from the file path
      auto image = create_resized_xpm_image(iconname.Data());

      if (image)
         button->set_child(*image);

      button->get_style_context()->add_provider(css_provider, GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);

      button->set_tooltip_text(btn->fTipText);

      button->signal_clicked().connect([this, btn]() {
         clickToolButton(btn->fId);
      });


      m_ToolBar.append(*button);
   }
}

void Gtk4CanvasContent::clickToolButton(int id)
{
   auto canv = m_DrawArea.GetCanvas();
   switch (id) {
   case kFileNewCanvas:
      gROOT->MakeDefCanvas();
      break;
   case kFileOpen:
      on_openRootFile();
      break;
   case kFileSaveAs:
      on_saveCanvasAs();
      break;
   case kFilePrint:
      on_printCanvas();
      break;
   case kOptionInterrupt: gROOT->SetInterrupt(); break;
   case kOptionRefresh:
      if (canv) {
         canv->Modified(kTRUE);
         // trigger update of the paint widget, paint will be called
         canv->Update();
      }
      break;
   case kInspectRoot:
      if (canv) {
         canv->cd();
         gROOT->Inspect();
         canv->Update();
      }
      break;

   case kToolsBrowser: break;
   case kToolModify: gROOT->SetEditorMode(); break;
   case kToolArc: gROOT->SetEditorMode("Arc"); break;
   case kToolLine: gROOT->SetEditorMode("Line"); break;
   case kToolArrow: gROOT->SetEditorMode("Arrow"); break;
   case kToolDiamond: gROOT->SetEditorMode("Diamond"); break;
   case kToolEllipse: gROOT->SetEditorMode("Ellipse"); break;
   case kToolPad: gROOT->SetEditorMode("Pad"); break;
   case kToolPave: gROOT->SetEditorMode("Pave"); break;
   case kToolPLabel: gROOT->SetEditorMode("PaveLabel"); break;
   case kToolPText: gROOT->SetEditorMode("PaveText"); break;
   case kToolPsText: gROOT->SetEditorMode("PavesText"); break;
   case kToolGraph: gROOT->SetEditorMode("PolyLine"); break;
   case kToolCurlyLine: gROOT->SetEditorMode("CurlyLine"); break;
   case kToolCurlyArc: gROOT->SetEditorMode("CurlyArc"); break;
   case kToolLatex: gROOT->SetEditorMode("Text"); break;
   case kToolMarker: gROOT->SetEditorMode("Marker"); break;
   case kToolCutG: gROOT->SetEditorMode("CutG"); break;
   }
}

void Gtk4CanvasContent::on_status_changed(const char *msg)
{
   m_StatusBar.remove_all_messages(fContextId);
   m_StatusBar.push(msg, fContextId);
}

void Gtk4CanvasContent::on_show_toolbar_changed(const Glib::VariantBase& value)
{
   bool is_checked = Glib::VariantBase::cast_dynamic<Glib::Variant<bool>>(value).get();

   SetViewToolbar(is_checked);

   if (auto canv = m_DrawArea.GetCanvas())
      canv->SetBit(TCanvas::kShowToolBar, is_checked);
}

void Gtk4CanvasContent::on_show_eventstatus_changed(const Glib::VariantBase &value)
{
   bool is_checked = Glib::VariantBase::cast_dynamic<Glib::Variant<bool>>(value).get();

   SetViewEventStatus(is_checked);

   if (auto canv = m_DrawArea.GetCanvas())
      canv->SetBit(TCanvas::kShowEventStatus, is_checked);
}

void Gtk4CanvasContent::on_show_tooltip_changed(const Glib::VariantBase &value)
{
   bool is_checked = Glib::VariantBase::cast_dynamic<Glib::Variant<bool>>(value).get();

   SetViewToolTip(is_checked);

   if (auto canv = m_DrawArea.GetCanvas())
      canv->SetBit(TCanvas::kShowToolTips, is_checked);
}

void Gtk4CanvasContent::on_openRootFile()
{
   if (!m_file_dialog) {
      m_file_dialog = Gtk::FileDialog::create();
      m_file_dialog->set_title("Select a ROOT File");
      m_file_dialog->set_modal(true);

      auto filter_root_files = Gtk::FileFilter::create();
      filter_root_files->set_name("ROOT files (*.root)");
      filter_root_files->add_pattern("*.root");

      auto filter_xml_files = Gtk::FileFilter::create();
      filter_xml_files->set_name("ROOT XML files (*.xml)");
      filter_xml_files->add_pattern("*.xml");

      auto filter_all_files = Gtk::FileFilter::create();
      filter_all_files->set_name("All files (*.*)");
      filter_all_files->add_pattern("*.*");

      auto filters_list = Gio::ListStore<Gtk::FileFilter>::create();
      filters_list->append(filter_root_files);
      filters_list->append(filter_xml_files);
      filters_list->append(filter_all_files);

      m_file_dialog->set_filters(filters_list);

      // Optional: Set which filter is selected by default (e.g., Images)
      m_file_dialog->set_default_filter(filter_root_files);
   }

   if (fParentWindow)
      m_file_dialog->open(*fParentWindow, sigc::mem_fun(*this, &Gtk4CanvasContent::on_file_selected));
}

////////////////////////////////////////////////////////////////////////////////
/// Signal handler when open file dialog select file

void Gtk4CanvasContent::on_file_selected(const Glib::RefPtr<Gio::AsyncResult> &result)
{
   try {
      // Retrieve the selected file reference
      Glib::RefPtr<Gio::File> file = m_file_dialog->open_finish(result);

      TFile::Open(file->get_path().c_str(), "update");

   } catch (const Gtk::DialogError &err) {
      // Triggers if the user cancels or closes the dialog window
      // std::cout << "Dialog closed or dismissed: " << err.what() << std::endl;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Return vector with supported file formats with description and print option
/// To be moved in base class

const std::vector<std::string> &Gtk4CanvasContent::GetSupportedFileFormats() const
{
   static std::vector<std::string> lst = {
      "Post Script", "ps", "ps",
      "Post Script Portrait", "ps", "Portrait",
      "Post Script Landscape", "ps", "Landscape",
      "Encapsulated Post Script", "eps", "eps",
      "Encapsulated Post Script preview", "eps", "Preview",
      "GIF format", "gif", "gif",
      "PDF format", "pdf", "pdf",
      "SVG format", "svg", "svg",
      "XPM format", "xpm", "xpm",
      "PNG format", "png", "png",
      "JPG format", "jpg", "jpg",
      "BMP format", "bmp", "bmp",
      "TIFF format", "tiff", "tiff",
      "C++ Macro", "C", "cxx",
      "json file", "json", "json",
      "html file", "html", "html",
      "root file", "root", "root"
   };
   return lst;
}


////////////////////////////////////////////////////////////////////////////////
/// Save canvas with specified format

void Gtk4CanvasContent::on_saveCanvas(const std::string &fmt, const std::string &opt)
{
   auto canv = m_DrawArea.GetCanvas();
   if (!canv)
      return;
   std::string fname = fCanvasFileName + "." + fmt;
   canv->Print(fname.c_str(), opt.c_str());
}


////////////////////////////////////////////////////////////////////////////////
/// Start Save as dialog

void Gtk4CanvasContent::on_saveCanvasAs()
{
   if (!m_save_dialog) {
      m_save_dialog = Gtk::FileDialog::create();
      m_save_dialog->set_title("Save canvas as");
      m_save_dialog->set_modal(true);

      auto filters_list = Gio::ListStore<Gtk::FileFilter>::create();

      auto &fmts = GetSupportedFileFormats();
      R__ASSERT(fmts.size() % 3 == 0);
      for (std::size_t p = 0; p < fmts.size(); p += 3) {
         std::string ext = fmts[p + 1];
         // cannot define filters with same extension - cannot distinguish which was selected
         if ((ext != "C") && (ext != fmts[p + 2]))
            continue;
         auto name = TString::Format("%s (*.%s)", fmts[p].c_str(), ext.c_str());
         auto pattern = TString::Format("(*.%s)", ext.c_str());

         auto filter = Gtk::FileFilter::create();
         filter->set_name(name.Data());
         filter->add_pattern(pattern.Data());
         filters_list->append(filter);

         if (fmts[p+1] == "png")
            m_save_dialog->set_default_filter(filter);
      }

      m_save_dialog->set_filters(filters_list);
   }

   auto canv = m_DrawArea.GetCanvas();
   if (canv) {
      std::string name = canv->GetName();
      m_save_dialog->set_initial_name(name + ".png");
   }

   if (fParentWindow)
      m_save_dialog->save(*fParentWindow, sigc::mem_fun(*this, &Gtk4CanvasContent::on_save_selected));
}

////////////////////////////////////////////////////////////////////////////////
/// Signal handler when save as dialog select file

void Gtk4CanvasContent::on_save_selected(const Glib::RefPtr<Gio::AsyncResult> &result)
{
   auto canv = m_DrawArea.GetCanvas();
   if (!canv)
      return;

   try {
      Glib::RefPtr<Gio::File> file = m_save_dialog->save_finish(result);

      std::string raw_path = file->get_path();
      std::filesystem::path sys_path(raw_path);
      std::string extension = sys_path.extension().string(); //
      std::string print_opt;

      auto &fmts = GetSupportedFileFormats();
      R__ASSERT(fmts.size() % 3 == 0);
      for (std::size_t p = 0; p < fmts.size(); p += 3) {
         if (extension == "." + fmts[p + 1]) {
            print_opt = fmts[p + 2];
            break;
         }
      }

      if (print_opt.empty())
         ::Error("Gtk4CanvasContent::on_save_selected", "Cannot detect file format from selected extension %s", extension.c_str());
      else
         canv->Print(raw_path.c_str(), print_opt.c_str());

   } catch (const Gtk::DialogError &err) {
   }
}


void Gtk4CanvasContent::on_printCanvas()
{
}

void Gtk4CanvasContent::ApplyCanvasStatusBits()
{
   if (auto canv = m_DrawArea.GetCanvas()) {
      SetViewMenubar(canv->TestBit(TCanvas::kMenuBar));
      SetViewToolbar(canv->TestBit(TCanvas::kShowToolBar));
      SetViewEventStatus(canv->TestBit(TCanvas::kShowEventStatus));
      SetViewToolTip(canv->TestBit(TCanvas::kShowToolTips));
   }
}

void Gtk4CanvasContent::SetViewMenubar(bool is_checked)
{
   if (m_MenuBar)
      m_MenuBar->set_visible(is_checked);
}

void Gtk4CanvasContent::SetViewToolbar(bool is_checked)
{
   m_ToolBar.set_visible(is_checked);

   // Remember to update the actual action state so the checkmark reflects visually
   auto action = m_action_group->lookup_action("show-toolbar");
   if (action) {
      auto simple_action = std::dynamic_pointer_cast<Gio::SimpleAction>(action);
      simple_action->set_state(Glib::Variant<bool>::create(is_checked));
   }
}

void Gtk4CanvasContent::SetViewEventStatus(bool is_checked)
{
   m_StatusBar.set_visible(is_checked);

   // Remember to update the actual action state so the checkmark reflects visually
   auto action = m_action_group->lookup_action("show-eventstatus");
   if (action) {
      auto simple_action = std::dynamic_pointer_cast<Gio::SimpleAction>(action);
      simple_action->set_state(Glib::Variant<bool>::create(is_checked));
   }
}

void Gtk4CanvasContent::SetViewToolTip(bool is_checked)
{
   m_DrawArea.set_has_tooltip(is_checked);

   // Remember to update the actual action state so the checkmark reflects visually
   auto action = m_action_group->lookup_action("show-tooltip");
   if (action) {
      auto simple_action = std::dynamic_pointer_cast<Gio::SimpleAction>(action);
      simple_action->set_state(Glib::Variant<bool>::create(is_checked));
   }
}

bool Gtk4CanvasContent::IsViewMenubar() const
{
   return m_MenuBar && m_MenuBar->get_visible();
}

bool Gtk4CanvasContent::IsViewToolbar() const
{
   return m_ToolBar.get_visible();
}

bool Gtk4CanvasContent::IsViewEventStatus() const
{
   return m_StatusBar.get_visible();
}

bool Gtk4CanvasContent::IsViewToolTip() const
{
   return m_DrawArea.get_has_tooltip();
}
