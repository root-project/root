// Author: Sergey Linev, GSI   12/08/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "Gtk4DrawArea.h"

#include <cmath>
#include <unordered_map>

#include "TGtk4PadPainter.h"
#include "TCanvas.h"
#include "KeySymbols.h" // ROOT header defining EKeySym
#include "TGtk4Canvas.h" // to access PerformUpdate()

#include <gtkmm.h>

/** \class Gtk4DrawArea
    \ingroup gtk4canvas
*/

////////////////////////////////////////////////////////////////////////////////////////////
/// constructor

Gtk4DrawArea::Gtk4DrawArea()
{
   set_focusable(true);
   set_focus_on_click(true);

   // Bind the member function as the draw function
   set_draw_func(sigc::mem_fun(*this, &Gtk4DrawArea::on_draw));

   // Connect to signal_resize()
   signal_resize().connect(sigc::mem_fun(*this, &Gtk4DrawArea::on_area_resized));

   set_expand(true);

   m_click_gesture = Gtk::GestureClick::create();
   m_click_gesture->set_button(0);
   m_click_gesture->signal_pressed().connect(
       sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_click)
   );
   m_click_gesture->signal_released().connect(
       sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_released)
   );
   add_controller(m_click_gesture);

   // 2. Create and attach the motion event controller
   m_motion_controller = Gtk::EventControllerMotion::create();
   m_motion_controller->signal_motion().connect(
      sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_move)
   );

   m_motion_controller->signal_enter().connect(
        sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_enter)
    );

    // 3. Connect the leave signal
    m_motion_controller->signal_leave().connect(
        sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_leave)
    );
   add_controller(m_motion_controller);

   m_scroll_controller = Gtk::EventControllerScroll::create();
   m_scroll_controller->set_flags(Gtk::EventControllerScroll::Flags::VERTICAL);

   m_scroll_controller->signal_scroll().connect(
      sigc::mem_fun(*this, &Gtk4DrawArea::on_mouse_scroll),
      false // Run during the capture phase? False means bubble phase (standard)
   );

   add_controller(m_scroll_controller);

   signal_query_tooltip().connect(sigc::mem_fun(*this, &Gtk4DrawArea::on_my_query_tooltip), true);

   m_key_controller = Gtk::EventControllerKey::create();

   m_key_controller->signal_key_pressed().connect(
      sigc::mem_fun(*this, &Gtk4DrawArea::on_key_pressed), false);

   //m_key_controller->signal_key_released().connect(
   //   sigc::mem_fun(*this, &Gtk4DrawArea::on_key_released));

   add_controller(m_key_controller);
}

////////////////////////////////////////////////////////////////////////////////////////////
/// resize handler

void Gtk4DrawArea::on_area_resized(int width, int height)
{
   if (!fCanvas || (width <= 0) || (height <= 0))
      return;

   // force canvas resize
   // canvas getting graphical dimensions via TCanvasImp methods
   if ((width != (int) fCanvas->GetPadWidth()) || (height != (int) fCanvas->GetPadHeight()))
      fCanvas->Resize();
}


////////////////////////////////////////////////////////////////////////////////////////////
/// Create main context (id == 0) or for existing pixmap

Cairo::Context *Gtk4DrawArea::CreateCacheContext(int id)
{
   if (id == 0) {
      fCacheContext = Cairo::Context::create(fDrawingCache);
   } else if ((id > 0) && (id <= (int) fPixmaps.size())) {
      fCacheContext = Cairo::Context::create(fPixmaps[id - 1]);
   } else {
      return nullptr;
   }

   fCacheContext->set_source_rgb(1., 1., 1.);
   fCacheContext->paint();

   return fCacheContext.get();
}

////////////////////////////////////////////////////////////////////////////////////////////
/// Release temporary context object

void Gtk4DrawArea::ResetCacheContext()
{
   fCacheContext.reset();
}

////////////////////////////////////////////////////////////////////////////////
/// draw handler
/// Invokes appropriate painting loop via TCanvas::PerformUpdate()

void Gtk4DrawArea::on_draw(const Cairo::RefPtr<Cairo::Context>& cr, int width, int height)
{
   if ((width <= 0) || (height <= 0))
      return;

   if (!fCanvas) {
      // only for debug purposes to see not empty widget
      cr->set_source_rgb(0.15, 0.15, 0.15);
      cr->paint();

      // 2. Draw a blue circle in the center that scales with the window
      double radius = std::min(width, height) / 4.0;
      cr->set_source_rgb(0.2, 0.5, 0.8);
      cr->arc(width / 2.0, height / 2.0, radius, 0.0, 2.0 * 3.1415927);
      cr->fill();
      return;
   }

   auto gtk4painter = dynamic_cast<ROOT::Experimental::TGtk4PadPainter *>(fCanvas->GetPainter());

   if (!gtk4painter || (gtk4painter->GetDrawArea() != this))
      return;

   if (!fDrawingCache || fDrawingCache->get_width() != width || fDrawingCache->get_height() != height)
      fDrawingCache = Cairo::ImageSurface::create(Cairo::Surface::Format::ARGB32, width, height);

   // call canvas update with complete logic iterating over sub-pads
   // and either complete painting or making full pixmap
   ROOT::Experimental::TGtk4Canvas::CallCanvasPerformUpdate<TCanvas>(*fCanvas);

   // and now copy image to real context
   cr->set_source(fDrawingCache, 0, 0);
   cr->paint();

}

////////////////////////////////////////////////////////////////////////////////
/// mouse click handler

void Gtk4DrawArea::on_mouse_click(int n_press, double x, double y)
{
   if (!fCanvas)
      return;

   // necessary to get key pressed events
   grab_focus();

   auto evnt = kNoEvent;

   switch(m_click_gesture->get_current_button()) {
      case GDK_BUTTON_PRIMARY:   // 1, usually left
         evnt = n_press > 1 ? kButton1Double : kButton1Down;
         break;
      case GDK_BUTTON_MIDDLE:    // 2
         evnt = n_press > 1 ? kButton2Double : kButton2Down;
         break;
      case GDK_BUTTON_SECONDARY: // 3, usually right
         evnt = n_press > 1 ? kButton3Double : kButton3Down;
         break;
      default:
         break;
   }

   if (evnt != kNoEvent)
      fCanvas->HandleInput(evnt, (int) x, (int) y);
}

////////////////////////////////////////////////////////////////////////////////
/// mouse released handler

void Gtk4DrawArea::on_mouse_released(int n_press, double x, double y)
{
   (void) n_press;

   if (!fCanvas)
      return;

   auto evnt = kNoEvent;

   switch(m_click_gesture->get_current_button()) {
      case GDK_BUTTON_PRIMARY:   // 1, usually left
         evnt = kButton1Up;
         break;
      case GDK_BUTTON_MIDDLE:    // 2
         evnt = kButton2Up;
         break;
      case GDK_BUTTON_SECONDARY: // 3, usually right
         evnt = kButton3Up;
         break;
      default:
         break;
   }

   if (evnt != kNoEvent)
      fCanvas->HandleInput(evnt, (int) x, (int) y);
}

////////////////////////////////////////////////////////////////////////////////
/// mouse enter handler

void Gtk4DrawArea::on_mouse_enter(double x, double y)
{
   fLastMouseX = x;
   fLastMouseY = y;

   if (fCanvas)
      fCanvas->HandleInput(kMouseEnter, (int) x, (int) y);
}

////////////////////////////////////////////////////////////////////////////////
/// mouse leave handler

void Gtk4DrawArea::on_mouse_leave()
{
   if (fCanvas)
      fCanvas->HandleInput(kMouseLeave, 0, 0);
}

////////////////////////////////////////////////////////////////////////////////
/// mouse move handler

void Gtk4DrawArea::on_mouse_move(double x, double y)
{
   if (!fCanvas)
      return;

   fLastMouseX = x;
   fLastMouseY = y;

   Gdk::ModifierType modifiers = m_motion_controller->get_current_event_state();

   auto evnt = kMouseMotion;
   if ((modifiers & Gdk::ModifierType::BUTTON1_MASK) == Gdk::ModifierType::BUTTON1_MASK) {
      evnt = kButton1Motion;
   } else if ((modifiers & Gdk::ModifierType::BUTTON3_MASK) == Gdk::ModifierType::BUTTON3_MASK) {
      evnt = kButton3Motion;
   }

   fCanvas->HandleInput(evnt, (int) x, (int) y);

   if (fShowEventStatus) {
      TObject *selected = fCanvas->GetSelected();
      Int_t px = fCanvas->GetEventX();
      Int_t py = fCanvas->GetEventY();
      TString buffer = "";
      if (selected) {
         buffer = selected->GetName();
         buffer.Append("  ");
         buffer.Append(selected->GetObjectInfo(px, py));
      } else {
         buffer.Form("No selected object x = %d y = %d", px, py);
      }

      m_status_changed.emit(buffer.Data());
   }
}

////////////////////////////////////////////////////////////////////////////////
/// special signal for status change


sigc::signal<void(const char *)> Gtk4DrawArea::status_changed()
{
   return m_status_changed;
}

////////////////////////////////////////////////////////////////////////////////
/// mouse scroll handler

bool Gtk4DrawArea::on_mouse_scroll(double dx, double dy)
{
   (void) dx;
   if (fCanvas)
      fCanvas->HandleInput(dy < 0 ? kWheelUp : kWheelDown, (int) fLastMouseX, (int) fLastMouseY);

   return true;
}

///////////////////////////////////////////////////////////////////////////////////////////
/// Shows context menu with provided items and title at specified position

void Gtk4DrawArea::ShowContextMenu(Glib::RefPtr<Gio::Menu> menu_model, const char *title, int x, int y)
{
   if (title && *title) {
      auto item = Gio::MenuItem::create("", "");
      item->set_attribute_value("custom", Glib::Variant<Glib::ustring>::create("header"));
      menu_model->prepend_item(item);
   }

   auto menu = Gtk::make_managed<Gtk::PopoverMenu>(menu_model);
   menu->set_parent(*this);
   menu->set_has_arrow(false); // Removes the little popover triangle point

   menu->add_css_class("compact-menu");

   static bool has_compact_style = false;
   if (!has_compact_style) {
      auto css_provider = Gtk::CssProvider::create();
      std::string css_data =
         "popover.compact-menu contents modelbutton, "
         "popover.compact-menu contents button.model { "
         "  padding-top: 1px; "
         "  padding-bottom: 0px; "
         "  margin-top: 0px; "
         "  margin-bottom: 0px; "
         "  min-height: 10px; "
         "}";

      css_provider->load_from_data(css_data);

      // 4. Inject into the display context
      Gtk::StyleContext::add_provider_for_display(
         Gdk::Display::get_default(),
         css_provider,
         GTK_STYLE_PROVIDER_PRIORITY_APPLICATION
      );

      has_compact_style = true;
   }

   if (title && *title) {
      auto label = Gtk::make_managed<Gtk::Label>(title);
      label->add_css_class("heading");
      menu->add_child(*label, "header");
   }

   Gdk::Rectangle rect(x, y, 1, 1);

   // 2. Snap the context menu anchor to this exact tiny point rectangle
   menu->set_pointing_to(rect);

   // 3. Open the popup menu smoothly on screen
   menu->popup();
}

bool Gtk4DrawArea::on_my_query_tooltip(int x, int y, bool keyboard_tooltip, const Glib::RefPtr<Gtk::Tooltip>& tooltip)
{
   if (keyboard_tooltip)
      return false; // Skip if triggered by keyboard focus

   auto canv = GetCanvas();
   if (!canv)
      return false;

   TObject *selected = canv->GetSelected();
   Int_t px = canv->GetEventX();
   Int_t py = canv->GetEventY();
   TString customText;
   if (selected)
      customText.Form("%s::%s\n%s\n%d, %d\n%s",selected->ClassName() ,selected->GetName(),
                       selected->GetTitle(), px, py, selected->GetObjectInfo(px, py));
   else
      customText.Form("No selected object\n%d, %d", x, y);

   tooltip->set_text(customText.Data());

   return true; // Return true to instruct GTK to show the tooltip
}

////////////////////////////////////////////////////////////////////////////////
/// Convert keyval to ROOT key code

EKeySym gdkKeyToRootKey(guint keyval)
{
    // 1. Printable 7-bit ASCII characters match 1-to-1 (including case & symbols)
    if (keyval >= 0x20 && keyval <= 0x7e) {
        return static_cast<EKeySym>(keyval);
    }

    // 2. Map non-printable GDK keysyms to ROOT EKeySym
    static const std::unordered_map<guint, EKeySym> keyMap = {
        // Misc keys
        {GDK_KEY_Escape,       kKey_Escape},
        {GDK_KEY_Tab,          kKey_Tab},
        {GDK_KEY_ISO_Left_Tab, kKey_Backtab},
        {GDK_KEY_BackSpace,    kKey_Backspace},
        {GDK_KEY_Return,       kKey_Return},
        {GDK_KEY_KP_Enter,     kKey_Enter},
        {GDK_KEY_Insert,       kKey_Insert},
        {GDK_KEY_Delete,       kKey_Delete},
        {GDK_KEY_Pause,        kKey_Pause},
        {GDK_KEY_Print,        kKey_Print},
        {GDK_KEY_Sys_Req,      kKey_SysReq},

        // Cursor movement
        {GDK_KEY_Home,         kKey_Home},
        {GDK_KEY_End,          kKey_End},
        {GDK_KEY_Left,         kKey_Left},
        {GDK_KEY_Up,           kKey_Up},
        {GDK_KEY_Right,        kKey_Right},
        {GDK_KEY_Down,         kKey_Down},
        {GDK_KEY_Page_Up,      kKey_PageUp},
        {GDK_KEY_Page_Down,    kKey_PageDown},

        // Modifiers (GDK distinguishes Left/Right; ROOT maps both to one code)
        {GDK_KEY_Shift_L,      kKey_Shift},
        {GDK_KEY_Shift_R,      kKey_Shift},
        {GDK_KEY_Control_L,    kKey_Control},
        {GDK_KEY_Control_R,    kKey_Control},
        {GDK_KEY_Meta_L,       kKey_Meta},
        {GDK_KEY_Meta_R,       kKey_Meta},
        {GDK_KEY_Super_L,      kKey_Meta},
        {GDK_KEY_Super_R,      kKey_Meta},
        {GDK_KEY_Alt_L,        kKey_Alt},
        {GDK_KEY_Alt_R,        kKey_Alt},
        {GDK_KEY_Caps_Lock,    kKey_CapsLock},
        {GDK_KEY_Num_Lock,     kKey_NumLock},
        {GDK_KEY_Scroll_Lock,  kKey_ScrollLock},

        // Function keys
        {GDK_KEY_F1,  kKey_F1},  {GDK_KEY_F2,  kKey_F2},  {GDK_KEY_F3,  kKey_F3},
        {GDK_KEY_F4,  kKey_F4},  {GDK_KEY_F5,  kKey_F5},  {GDK_KEY_F6,  kKey_F6},
        {GDK_KEY_F7,  kKey_F7},  {GDK_KEY_F8,  kKey_F8},  {GDK_KEY_F9,  kKey_F9},
        {GDK_KEY_F10, kKey_F10}, {GDK_KEY_F11, kKey_F11}, {GDK_KEY_F12, kKey_F12},
        {GDK_KEY_F13, kKey_F13}, {GDK_KEY_F14, kKey_F14}, {GDK_KEY_F15, kKey_F15},
        {GDK_KEY_F16, kKey_F16}, {GDK_KEY_F17, kKey_F17}, {GDK_KEY_F18, kKey_F18},
        {GDK_KEY_F19, kKey_F19}, {GDK_KEY_F20, kKey_F20}, {GDK_KEY_F21, kKey_F21},
        {GDK_KEY_F22, kKey_F22}, {GDK_KEY_F23, kKey_F23}, {GDK_KEY_F24, kKey_F24},
        {GDK_KEY_F25, kKey_F25}, {GDK_KEY_F26, kKey_F26}, {GDK_KEY_F27, kKey_F27},
        {GDK_KEY_F28, kKey_F28}, {GDK_KEY_F29, kKey_F29}, {GDK_KEY_F30, kKey_F30},
        {GDK_KEY_F31, kKey_F31}, {GDK_KEY_F32, kKey_F32}, {GDK_KEY_F33, kKey_F33},
        {GDK_KEY_F34, kKey_F34}, {GDK_KEY_F35, kKey_F35},

        // Optional: Numpad equivalents
        {GDK_KEY_KP_Space,     kKey_Space},
        {GDK_KEY_KP_Tab,       kKey_Tab},
        {GDK_KEY_KP_Home,      kKey_Home},
        {GDK_KEY_KP_Left,      kKey_Left},
        {GDK_KEY_KP_Up,        kKey_Up},
        {GDK_KEY_KP_Right,     kKey_Right},
        {GDK_KEY_KP_Down,      kKey_Down},
        {GDK_KEY_KP_Page_Up,   kKey_PageUp},
        {GDK_KEY_KP_Page_Down, kKey_PageDown},
        {GDK_KEY_KP_End,       kKey_End},
        {GDK_KEY_KP_Insert,    kKey_Insert},
        {GDK_KEY_KP_Delete,    kKey_Delete},
        {GDK_KEY_KP_0,         kKey_0}, {GDK_KEY_KP_1, kKey_1},
        {GDK_KEY_KP_2,         kKey_2}, {GDK_KEY_KP_3, kKey_3},
        {GDK_KEY_KP_4,         kKey_4}, {GDK_KEY_KP_5, kKey_5},
        {GDK_KEY_KP_6,         kKey_6}, {GDK_KEY_KP_7, kKey_7},
        {GDK_KEY_KP_8,         kKey_8}, {GDK_KEY_KP_9, kKey_9}
    };

    auto it = keyMap.find(keyval);
    if (it != keyMap.end()) {
        return it->second;
    }

    return kKey_Unknown;
}

////////////////////////////////////////////////////////////////////////////////
/// Handle key press event

bool Gtk4DrawArea::on_key_pressed(guint keyval, guint /* keycode */, Gdk::ModifierType /* state */)
{
   auto code = gdkKeyToRootKey(keyval);

   if (fCanvas)
      fCanvas->HandleInput(kKeyPress, 0, code);

   // Return true if you handled the key, false to let parent widgets handle it
   return false;
}

////////////////////////////////////////////////////////////////////////////////
/// Create pixmap for double-buffer logic

int Gtk4DrawArea::CreatePixmap(unsigned width, unsigned height)
{
   auto pixmap = Cairo::ImageSurface::create(Cairo::Surface::Format::ARGB32, width, height);

   fPixmaps.emplace_back(std::move(pixmap));

   return (int) fPixmaps.size(); // id is always positive and starts from 1
}

////////////////////////////////////////////////////////////////////////////////
/// Resize pixmap used for double-buffer logic

int Gtk4DrawArea::ResizePixmap(int id, unsigned width, unsigned height)
{
   if ((id < 1) || (id > (int) fPixmaps.size()))
      return 0;

   auto &pixmap = fPixmaps[id - 1];

   // do nothing - width and height did not changed
   if (pixmap && (pixmap->get_width() == (int) width) && (pixmap->get_height() == (int) height))
      return 0;

   fPixmaps[id - 1] = Cairo::ImageSurface::create(Cairo::Surface::Format::ARGB32, width, height);
   return 1; // indicate that size changed
}

////////////////////////////////////////////////////////////////////////////////
/// Resize pixmap used for double-buffer logic

void Gtk4DrawArea::CopyPixmap(int id, int x, int y)
{
   if ((id < 1) || (id > (int) fPixmaps.size()))
      return;

   auto &pixmap = fPixmaps[id - 1];

   fCacheContext->set_source(pixmap, x, y);
   fCacheContext->paint();
}

////////////////////////////////////////////////////////////////////////////////
/// Destroy pixmap

void Gtk4DrawArea::DestroyPixmap(int id)
{
   if ((id < 1) || (id > (int) fPixmaps.size()))
      return;

   fPixmaps[id - 1].reset();

   // todo - maybe shrink vector when all last handles are null
}
