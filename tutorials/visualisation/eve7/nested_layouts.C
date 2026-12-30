/// \file
/// \ingroup tutorial_eve_7
///  This example shows several nested viewer layouts made with REveWindowManager.
///  All four layouts ("grid", "spiral", "dashboard", "columns") are made; the
///  macro argument chooses the default one, and the "NextLayout" command makes
///  the next one the default at run time.
///
///  Usage: root 'nested_layouts.C("spiral")'
///
/// \macro_code
///
/// \author Alja Mrak-Tadel

#include "TRandom.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/REveWindowManager.hxx>
#include <ROOT/REvePointSet.hxx>
#include <ROOT/REveStraightLineSet.hxx>
#include <ROOT/REveProjectionManager.hxx>

namespace REX = ROOT::Experimental;

REX::REveManager *eveMng = nullptr;

// viewers, in order: 3D, RPhi, RhoZ, Front, Side, Top
std::vector<REX::REveViewer *> gViews;

//==============================================================================
// Content
//==============================================================================

REX::REvePointSet *makePoints(int npoints, float s, int color)
{
   TRandom &r = *gRandom;
   auto ps = new REX::REvePointSet("Hits", "", npoints);
   for (int i = 0; i < npoints; ++i)
      ps->SetNextPoint(r.Uniform(-s, s), r.Uniform(-s, s), r.Uniform(-2 * s, 2 * s));
   ps->SetMarkerColor(color);
   ps->SetMarkerSize(4);
   return ps;
}

REX::REveStraightLineSet *makeFrame(float a, float d, int color)
{
   auto ls = new REX::REveStraightLineSet("Frame");
   float x[2] = {-a, a}, z[2] = {-d, d};
   for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
         ls->AddLine(x[i], -a, z[j], x[i], a, z[j]);
         ls->AddLine(-a, x[i], z[j], a, x[i], z[j]);
         ls->AddLine(x[i], x[j], -d, x[i], x[j], d);
      }
   ls->SetMainColor(color);
   return ls;
}

REX::REveViewer *makeView(const char *name, REX::REveCamera::ECameraType cam)
{
   auto v = eveMng->SpawnNewViewer(name);
   v->AddScene(eveMng->GetGlobalScene());
   v->AddScene(eveMng->GetEventScene());
   v->SetCameraType(cam);
   return v;
}

REX::REveViewer *makeProjectedView(const char *name, REX::REveProjection::EPType_e type)
{
   auto geomScene = eveMng->SpawnNewScene(Form("%s Geom", name));
   auto eventScene = eveMng->SpawnNewScene(Form("%s Event", name));

   auto mng = new REX::REveProjectionManager(type);
   for (auto &ie : eveMng->GetGlobalScene()->RefChildren())
      mng->ImportElements(ie, geomScene);
   for (auto &ie : eveMng->GetEventScene()->RefChildren())
      mng->ImportElements(ie, eventScene);

   auto v = eveMng->SpawnNewViewer(name);
   v->AddScene(geomScene);
   v->AddScene(eventScene);
   v->SetCameraType(REX::REveViewer::kCameraOrthoXOY);
   return v;
}

//==============================================================================
// Layouts
//==============================================================================

// Show n viewers, from gViews[first] on, in the slots of pack p, adding slots as needed.
void show(REX::REveWindowPack *p, size_t first, size_t n)
{
   for (size_t i = 0; i < n; ++i) {
      auto slot = p->GetSlot(i) ? p->GetSlot(i) : p->NewSlot();
      slot->SetViewer(gViews[first + i]);
   }
}

// Two rows of three viewers: a vertical pack of horizontal packs.
//
//   +------+------+------+
//   |  3D  | RPhi | RhoZ |
//   +------+------+------+
//   | Front| Side | Top  |
//   +------+------+------+
void gridLayout(REX::REveWindowPack *layout)
{
   layout->SetVertical(true);
   for (int r = 0; r < 2; ++r)
      show(layout->NewSlot()->MakePack(false), 3 * r, 3);
}

// Each pack splits off one viewer and nests the rest in a pack of the
// other orientation, five levels deep.
//
//   +-----------+-----------+
//   |           |   RPhi    |
//   |           +-----+-----+
//   |    3D     |     |Front|
//   |           |RhoZ +--+--+
//   |           |     |Si|To|
//   +-----------+-----+--+--+
void spiralLayout(REX::REveWindowPack *layout)
{
   layout->NewSlot()->SetViewer(gViews[0]);
   auto slot = layout->NewSlot();
   bool vertical = layout->IsVertical();
   for (size_t i = 1; i + 1 < gViews.size(); ++i) {
      vertical = !vertical;
      auto pack = slot->MakePack(vertical);
      pack->GetSlot(0)->SetViewer(gViews[i]);
      slot = pack->GetSlot(1);
   }
   slot->SetViewer(gViews.back());
}

// Large 3D view on top, below it projections in a column next to a
// row of orthographic views.
//
//   +-----------------------+
//   |          3D           |
//   +------+----------------+
//   | RPhi |                |
//   +------+ Front|Side|Top |
//   | RhoZ |                |
//   +------+----------------+
void dashboardLayout(REX::REveWindowPack *layout)
{
   layout->SetVertical(true);
   layout->NewSlot(2)->SetViewer(gViews[0]);
   auto bottom = layout->NewSlot(1)->MakePack(false);
   show(bottom->GetSlot(0)->MakePack(true), 1, 2);
   bottom->GetSlot(1)->SetWeight(3);
   show(bottom->GetSlot(1)->MakePack(false), 3, 3);
}

// Three columns with different splits.
//
//   +------+------+------+
//   |      | RPhi | Front|
//   |  3D  +------+------+
//   |      | RhoZ | Side |
//   |      |      +------+
//   |      |      | Top  |
//   +------+------+------+
void columnsLayout(REX::REveWindowPack *layout)
{
   layout->NewSlot(1.5)->SetViewer(gViews[0]);
   show(layout->NewSlot()->MakePack(true), 1, 2);
   show(layout->NewSlot()->MakePack(true), 3, 3);
}

std::vector<std::pair<std::string, void (*)(REX::REveWindowPack *)>> layouts = {
   {"grid", gridLayout}, {"spiral", spiralLayout}, {"dashboard", dashboardLayout}, {"columns", columnsLayout}};

void setDefaultLayout(size_t idx)
{
   auto wm = eveMng->GetWindowManager();
   wm->SetDefaultLayout(wm->GetLayout(layouts[idx].first));
   printf("nested_layouts: default layout \"%s\"\n", layouts[idx].first.c_str());
}

class LayoutCycler : public REX::REveElement {
   size_t fIdx{0};

public:
   LayoutCycler(size_t idx) : REX::REveElement("LayoutCycler"), fIdx(idx) {}

   void NextLayout()
   {
      fIdx = (fIdx + 1) % layouts.size();
      setDefaultLayout(fIdx);
   }
};

//==============================================================================

void nested_layouts(const char *layout = "dashboard")
{
   eveMng = REX::REveManager::Create();

   eveMng->GetGlobalScene()->AddElement(makeFrame(50, 100, kBlue));
   eveMng->GetEventScene()->AddElement(makePoints(150, 45, kRed));

   gViews.push_back(eveMng->GetDefaultViewer());
   gViews.push_back(makeProjectedView("RPhi", REX::REveProjection::kPT_RPhi));
   gViews.push_back(makeProjectedView("RhoZ", REX::REveProjection::kPT_RhoZ));
   gViews.push_back(makeView("Front", REX::REveCamera::kCameraOrthoXOY));
   gViews.push_back(makeView("Side", REX::REveCamera::kCameraOrthoZOY));
   gViews.push_back(makeView("Top", REX::REveCamera::kCameraOrthoZOX));

   for (auto &l : layouts)
      l.second(eveMng->GetWindowManager()->NewLayout(l.first.c_str()));

   size_t idx = 0;
   while (idx < layouts.size() && layouts[idx].first != layout)
      ++idx;
   if (idx == layouts.size()) {
      printf("nested_layouts: unknown layout \"%s\", using \"%s\"\n", layout, layouts[0].first.c_str());
      idx = 0;
   }
   setDefaultLayout(idx);

   auto cycler = new LayoutCycler(idx);
   eveMng->GetWorld()->AddElement(cycler);
   eveMng->GetWorld()->AddCommand("NextLayout", "sap-icon://grid", cycler, "NextLayout()");

   eveMng->Show();
}
