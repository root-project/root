#include <gtkmm.h>
#include <cmath>

#include "TGtk4Canvas.h"

#include "TCanvas.h"
#include "TCanvasImp.h"
#include "TRandom.h"
#include "TMath.h"
#include "TLatex.h"
#include "TH1I.h"
#include "TH2I.h"
#include "TGraph.h"

enum class Shape { None, Circle, Rectangle, Triangle, Star };

class MainWindow : public Gtk::Window
{
private:
    Gtk::Box m_root;
    Gtk::Box m_buttons;
    Gtk::CheckButton m_check;
    sigc::connection m_timer_conn;
    Gtk::Box m_flexarea;
    Shape m_shape = Shape::None;
    TCanvas *m_canvas = nullptr;
    int m_counter = 0;
    int m_clicked_button = 0;

public:
    MainWindow();

private:
    void fill_canvas_object();
    void button_clicked(int index);
};

MainWindow::MainWindow()
{
    set_title("GTK4 drawing demo");
    set_default_size(640, 400);

    m_root.set_orientation(Gtk::Orientation::HORIZONTAL);
    m_root.set_spacing(6);
    m_root.set_margin(6);
    set_child(m_root);

    // Left panel with buttons
    m_buttons.set_orientation(Gtk::Orientation::VERTICAL);
    m_buttons.set_spacing(6);
    m_buttons.set_vexpand(true);
    m_root.append(m_buttons);

    const char *btns[7] = {"TLatex", "TH1", "TH2", "TGraph", "Toggle menu", "Toggle toobar", "Toggle statusbar"};

    for (int i = 0; i < 7; ++i) {
        auto b = Gtk::make_managed<Gtk::Button>(btns[i]);
        m_buttons.append(*b);
        b->signal_clicked().connect([this, i]() {
            button_clicked(i);
        });
    }

    m_check.set_label("Update drawing");
    m_check.set_active(false); // Checked by default

    m_check.signal_toggled().connect([this]() {
        bool is_checked = m_check.get_active();
        if (is_checked && !m_timer_conn.connected()) {
            m_timer_conn = Glib::signal_timeout().connect([this]() -> bool {
               m_counter++;
               fill_canvas_object();
               return true; // Keep repeating while checked
            }, 200);
        } else if (!is_checked && m_timer_conn.connected())
           m_timer_conn.disconnect();
    });
    m_buttons.append(m_check);

    // Spacer pushes Quit to the bottom (optional, remove if not wanted)
    auto spacer = Gtk::make_managed<Gtk::Box>();
    spacer->set_vexpand(true);
    m_buttons.append(*spacer);

    auto quit = Gtk::make_managed<Gtk::Button>("Quit");
    quit->signal_clicked().connect([this]() { close(); });
    m_buttons.append(*quit);

    m_flexarea.set_hexpand(true);
    m_flexarea.set_vexpand(true);
    m_root.append(m_flexarea);

    // Embed special ROOT widget and create TCanvas instance with the name "gtk4demo"
    // One separately provides `Gtk::Window` and `Gtk::Box` pointer to specify place for the canvas
    // After one can add primitives, call Update() and all other ROOT methods - but not Close()
    m_canvas = ROOT::Experimental::TGtk4Canvas::EmbedGtk4Canvas(this, m_flexarea, "gtk4demo");

    // create TLatex
    button_clicked(0);
}


void MainWindow::fill_canvas_object()
{
   if (!m_canvas)
      return;

   TObject *obj = nullptr;
   TIter iter(m_canvas->GetListOfPrimitives());
   while (obj = iter()) {
      // skip TFrame object
      if (!obj->InheritsFrom("TFrame"))
         break;
   }

   switch (m_clicked_button) {
   case 0:
      if (auto ltx = dynamic_cast<TLatex *>(obj))
         if (m_counter > 0) {
            ltx->SetTextAlign(12);
            ltx->SetX(0.2);
            ltx->SetTitle(TString::Format("TLatex : #color[%d]{%d}", 2 + m_counter % 7, m_counter));
            ltx->SetY(0.5 + 0.2*TMath::Sin(m_counter * 0.15));
         }
      break;
   case 1:
      if (auto h1 = dynamic_cast<TH1 *>(obj)) {
         h1->Reset();
         auto meanx = TMath::Sin(m_counter * 0.4);
         for (int n = 0; n < 300; ++n) {
            auto x = gRandom->Gaus(meanx);
            h1->Fill(x);
         }
         if (m_counter > 0)
            h1->SetTitle(TString::Format("TH1 example cnt: %d", m_counter));
      }
      break;
   case 2:
      if (auto h2 = dynamic_cast<TH2 *>(obj)) {
         h2->Reset();
         auto meanx = TMath::Sin(m_counter * 0.15);
         auto meany = -TMath::Sin(m_counter * 0.37);
         for (int n = 0; n < 300; ++n) {
            auto x = gRandom->Gaus(meanx);
            auto y = gRandom->Gaus(meany);
            h2->Fill(x, y);
         }
         if (m_counter > 0)
            h2->SetTitle(TString::Format("TH2 example cnt: %d", m_counter));
      }
      break;
   case 3:
      if (auto gr = dynamic_cast<TGraph *>(obj)) {
         for (int i = 0; i < 100; ++i)
            gr->SetPoint(i, i + 10, TMath::Sin((i + m_counter) * 0.2));
         if (m_counter > 0)
            gr->SetTitle(TString::Format("TGraph example cnt: %d", m_counter));
      }
      break;
   }
   m_canvas->Update();
}


void MainWindow::button_clicked(int index)
{
    if (!m_canvas)
        return;

    if (index == 4) {
        // there is no toggle method in TCanvas class, use TCanvasImp
        Bool_t flag = !m_canvas->TestBit(TCanvas::kMenuBar);
        m_canvas->SetBit(TCanvas::kMenuBar, flag);
        m_canvas->GetCanvasImp()->ShowMenuBar(flag);
        return;
    }
    if (index == 5) {
        m_canvas->ToggleToolBar();
        return;
    }
    if (index == 6) {
        m_canvas->ToggleEventStatus();
        return;
    }

    m_clicked_button = index;
    m_counter = 0;

    m_canvas->Clear();
    m_canvas->Resize();

    switch (index) {
    case 0: {
        auto ltx = new TLatex(0.5, 0.5, "TLatex");
        ltx->SetTextAlign(22);
        ltx->SetTextSize(0.2);
        ltx->SetBit(kCanDelete);
        m_canvas->Range(0, 0, 1, 1); // set default ranges
        m_canvas->Add(ltx);
        break;
    }
    case 1: {
        auto h1 = new TH1I("h1", "Example of TH1I", 100, -5, 5);
        h1->SetDirectory(nullptr);
        h1->SetBit(kCanDelete);
        m_canvas->Add(h1);
        break;
    }
    case 2: {
        auto h2 = new TH2I("h2", "Example of TH2I", 40, -5, 5, 40, -5, 5);
        h2->SetDirectory(nullptr);
        h2->SetBit(kCanDelete);
        m_canvas->Add(h2, "colz");
        break;
    }
    case 3: {
        auto gr = new TGraph(100);
        gr->SetName("gr1");
        gr->SetTitle("Example of TGraph");
        gr->SetLineColor(kGreen);
        gr->SetLineWidth(2);
        gr->SetBit(kCanDelete);
        m_canvas->Add(gr, "al");
        break;
    }
    default: break;
    }

    fill_canvas_object();
}


int main(int argc, char* argv[])
{
    auto app = Gtk::Application::create("org.example.root_gtk4canv_demo");
    return app->make_window_and_run<MainWindow>(argc, argv);
}
