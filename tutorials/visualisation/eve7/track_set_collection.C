/// \file
/// \ingroup tutorial_eve_7
/// A collection of tracks drawn as one REveTrackSet. The tracks are the items
/// of an REveDataCollection of TParticle, which the table view lists with
/// their pT, eta, phi and charge. A proxy builder makes the collection's
/// product, a single REveTrackSet with one stroke per item: stroke k is item
/// k, so a secondary index means the same in the set as in the collection.
///
/// The particles are charged pions from a beam spot 0.02 cm across and 5 cm
/// long in z. A third of them decay before reaching the barrel, at a
/// transverse distance from the vertex drawn from an exponential of mean
/// 60 cm, and their tracks end there. The tracks are coloured by pT, from blue
/// at 0.3 GeV to red at 5 GeV; with `color_by_charge = true`, positive ones are
/// red and negative ones cyan. The Regenerate button in the toolbar makes a new
/// set of particles with the next seed and rebuilds the set and the table.
///
/// The collection's filter expression, set below and editable in the
/// collection's editor, hides the items that fail it; the per-item
/// visibility and colour, from the table, do the same for one item. Each
/// reaches the set as a change of its strokes, which the client applies in
/// place, without rebuilding the set. Click a track to select its item, which
/// is then outlined and marked in the table; hover for its values.
///
/// The set has its own pT and eta selection, SelectByPt() and SelectByEta(),
/// also in the set's editor. A track is drawn when its item is visible and it
/// is inside both ranges, so the filter and the selection combine.
///
/// From the ROOT prompt, g_coll and g_ts are the collection and the set:
///
///     set_filter("i.Pt() > 2");
///     { ROOT::Experimental::REveManager::ChangeGuard ch; g_ts->SelectByPt(2, 5); }
///     regenerate();
///
/// \macro_code
///
/// \author Matevz Tadel

#include "TParticle.h"
#include "TRandom3.h"
#include "TMath.h"
#include <ROOT/REveDataCollection.hxx>
#include <ROOT/REveDataProxyBuilderBase.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveTableInfo.hxx>
#include <ROOT/REveTableProxyBuilder.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveTrackSet.hxx>
#include <ROOT/REveViewContext.hxx>
#include <ROOT/REveViewer.hxx>

#include <algorithm>
#include <cmath>
#include <vector>

namespace REX = ROOT::Experimental;

REX::REveDataCollection *g_coll = nullptr;
REX::REveTrackSet *g_ts = nullptr;

/// The particles, which are the collection's items, and where each decays:
/// fDecayR[i] is the transverse distance of the decay point fDecayV[i] from
/// the vertex, 0 for a particle that does not decay.
struct Event {
   std::vector<TParticle> fParticles;
   std::vector<double> fDecayR;
   std::vector<REX::REveVectorD> fDecayV;
};

/// Fill `ev` with `n` charged pions made from `seed`. The vertex is Gaussian,
/// 0.02 cm in x and y and 5 cm in z; pT is 0.3 GeV plus an exponential of mean
/// 1.2 GeV, capped at 5, so 44% of the tracks are below 1 GeV; eta is uniform
/// in [-2, 2]. A third of the pions decay, at a transverse distance from the
/// vertex drawn from an exponential of mean 60 cm, below 90% of `max_r` and
/// below 1.9 R, as the helix of radius R reaches at most 2R. The decay point is
/// on the helix: at turning angle a the transverse distance from the vertex is
/// 2R sin(a/2). A decay beyond `max_z` is dropped, as the track leaves through
/// the endcap first.
void generate(Event &ev, int n, unsigned seed, double B, double max_r, double max_z)
{
   ev.fParticles.clear();
   ev.fDecayR.clear();
   ev.fDecayV.clear();
   ev.fParticles.reserve(n);

   TRandom3 rnd(seed);
   for (int i = 0; i < n; ++i) {
      const int q = rnd.Integer(2) ? 1 : -1;
      const double pt = std::min(5.0, 0.3 + rnd.Exp(1.2)); // a falling spectrum
      const double eta = rnd.Uniform(-2, 2);
      const double phi = rnd.Uniform(0, TMath::TwoPi());
      const REX::REveVectorD v(rnd.Gaus(0, 0.02), rnd.Gaus(0, 0.02), rnd.Gaus(0, 5));
      const double px = pt * std::cos(phi), py = pt * std::sin(phi), pz = pt * std::sinh(eta);
      const double e = std::sqrt(px * px + py * py + pz * pz + 0.1396 * 0.1396);
      ev.fParticles.emplace_back(211 * q, 1, 0, 0, 0, 0, px, py, pz, e, v.fX, v.fY, v.fZ, 0);

      double r_dec = 0;
      REX::REveVectorD v_dec;
      if (rnd.Rndm() < 1. / 3) {
         const double R = pt / (REX::REveTrackPropagator::fgkB2C * B);
         const double r_cut = std::min(0.9 * max_r, 1.9 * R);
         double r;
         do
            r = rnd.Exp(60);
         while (r >= r_cut);
         const double a = 2 * std::asin(r / (2 * R));
         // As in track_set.C: e2 along pT, e3 towards where a charge q bends.
         const REX::REveVectorD e2(std::cos(phi), std::sin(phi), 0);
         const REX::REveVectorD e3(q * std::sin(phi), -q * std::cos(phi), 0);
         v_dec =
            v + e2 * (R * std::sin(a)) + e3 * (R * (1 - std::cos(a))) + REX::REveVectorD(0, 0, R * std::sinh(eta) * a);
         if (std::abs(v_dec.fZ) < max_z)
            r_dec = r;
      }
      ev.fDecayR.push_back(r_dec);
      ev.fDecayV.push_back(v_dec);
   }
}

/// The colour of pT on a gradient from blue at 0.3 GeV through cyan, green and
/// orange to red at 5 GeV, without the yellow that is lost on a white
/// background. It has 24 steps, so that TColor::GetColor() finds the colours it
/// made for the previous items instead of allocating new ones.
void pt_color(double pt, UChar_t rgb[3])
{
   // clang-format off
   static const double stops[5][3] = {{ 30,  70, 230},
                                      {  0, 165, 200},
                                      { 40, 165,  60},
                                      {240, 140,   0},
                                      {210,   0,   0}};
   // clang-format on
   const int n_steps = 24;
   double f = std::clamp((pt - 0.3) / (5 - 0.3), 0.0, 1.0);
   f = std::round(f * (n_steps - 1)) / (n_steps - 1);
   const int s = std::min(3, (int)(4 * f));
   const double t = 4 * f - s;
   for (int c = 0; c < 3; ++c)
      rgb[c] = (UChar_t)std::lround(stops[s][c] + t * (stops[s + 1][c] - stops[s][c]));
}

/// Set the collection's filter expression from the prompt; an empty one shows
/// every item.
void set_filter(const char *expr)
{
   REX::REveManager::ChangeGuard ch;
   g_coll->SetFilterExpr(expr);
}

//==============================================================================

/// Builds one REveTrackSet holding every item of a collection of TParticle,
/// propagated with the view context's propagator. A particle that decays gets
/// a kDecay path mark, where the propagator ends its track.
class TrackSetProxyBuilder : public REX::REveDataProxyBuilderBase {
   const Event &fEvent;
   REX::REveTrackSet *fTrackSet{nullptr};

public:
   TrackSetProxyBuilder(const Event &ev) : fEvent(ev) {}

   using REveDataProxyBuilderBase::Build;
   void BuildProduct(const REX::REveDataCollection *collection, REX::REveElement *product,
                     const REX::REveViewContext *context) override
   {
      fTrackSet = new REX::REveTrackSet(collection->GetName(), "", context->GetPropagator());
      fTrackSet->SetMainColor(collection->GetMainColor());
      // A picked stroke selects the item with the same index in the item list,
      // which also marks the table row; see FillImpliedSelected().
      fTrackSet->SetSelectionMaster(const_cast<REX::REveDataCollection *>(collection)->GetItemList());

      for (int i = 0; i < collection->GetNItems(); ++i) {
         auto p = (TParticle *)collection->GetDataPtr(i);
         const REX::REveDataItem *item = collection->GetDataItem(i);
         REX::REveTrack track(p, i, context->GetPropagator());
         const double r_dec = fEvent.fDecayR[i];
         if (r_dec > 0)
            track.AddPathMark(REX::REvePathMarkD(REX::REvePathMarkD::kDecay, fEvent.fDecayV[i]));
         const int k = fTrackSet->AddTrack(track);
         std::string title = Form("Track %d, pT %.2f, eta %.2f", i, p->Pt(), p->Eta());
         if (r_dec > 0)
            title += Form(", decays at %.0f cm", r_dec);
         fTrackSet->SetStrokeTitle(k, title);
         fTrackSet->SetStrokeColor(k, item->GetMainColor());
         fTrackSet->SetStrokeVisible(k, item->GetVisible());
      }
      product->AddElement(fTrackSet);
      g_ts = fTrackSet;
   }

   /// The filter, and the visibility and colour of single items, change only
   /// the strokes' flags and colours, which go to the client as an update of
   /// the set's tables.
   using REveDataProxyBuilderBase::ModelChanges;
   void ModelChanges(const REX::REveDataCollection::Ids_t &ids, Product *) override
   {
      if (!fTrackSet)
         return;
      for (int i : ids) {
         const REX::REveDataItem *item = Collection()->GetDataItem(i);
         fTrackSet->SetStrokeVisible(i, item->GetVisible());
         if (fTrackSet->GetStrokeRGBA(i) != REX::REveTrackSet::RGBA(item->GetMainColor()))
            fTrackSet->SetStrokeColor(i, item->GetMainColor());
      }
   }

   /// Selecting items, by a click on a stroke or on a table row, outlines the
   /// set; the selection's secondary indices are the items, which are also the
   /// strokes.
   using REveDataProxyBuilderBase::FillImpliedSelected;
   void FillImpliedSelected(REX::REveElement::Set_t &impSet, const std::set<int> &, Product *) override
   {
      if (fTrackSet)
         impSet.insert(fTrackSet);
   }
};

//==============================================================================

/// Makes the particles and fills the collection with them; the target of the
/// Regenerate button.
class EventGenerator : public REX::REveElement {
   Event fEvent;
   int fNTracks;
   bool fColorByCharge;
   double fB;
   unsigned fSeed{1};
   REX::REveTrackPropagator *fProp;
   REX::REveDataCollection *fColl{nullptr};
   REX::REveDataProxyBuilderBase *fGLBuilder{nullptr};
   REX::REveDataProxyBuilderBase *fTableBuilder{nullptr};

public:
   EventGenerator(int n_tracks, bool color_by_charge, double B, REX::REveTrackPropagator *prop)
      : REX::REveElement("EventGenerator"), fNTracks(n_tracks), fColorByCharge(color_by_charge), fB(B), fProp(prop)
   {
   }

   const Event &RefEvent() const { return fEvent; }

   void
   SetTargets(REX::REveDataCollection *coll, REX::REveDataProxyBuilderBase *gl, REX::REveDataProxyBuilderBase *table)
   {
      fColl = coll;
      fGLBuilder = gl;
      fTableBuilder = table;
   }

   /// Make the particles of the current seed, put them in the collection in
   /// place of the previous ones, and rebuild both products.
   void Fill()
   {
      fColl->ClearItems();
      generate(fEvent, fNTracks, fSeed, fB, fProp->GetMaxR(), fProp->GetMaxZ());
      for (int i = 0; i < fNTracks; ++i)
         fColl->AddItem(&fEvent.fParticles[i], Form("Track %d", i), "");

      // A new set, its strokes in the collection's colour. The item colours
      // reach the strokes through the items-change delegate, see
      // track_set_collection().
      fGLBuilder->Build();
      for (int i = 0; i < fNTracks; ++i) {
         const TParticle &p = fEvent.fParticles[i];
         UChar_t rgb[3] = {255, 0, 0};
         if (fColorByCharge) {
            if (p.GetPdgCode() < 0)
               rgb[0] = 0, rgb[1] = rgb[2] = 255;
         } else {
            pt_color(p.Pt(), rgb);
         }
         fColl->GetItemList()->SetItemColorRGB(i, rgb[0], rgb[1], rgb[2]);
      }
      fTableBuilder->Build();
      fColl->ApplyFilter();
   }

   /// Show the particles of the next seed. The button's MIR runs inside the
   /// manager's change cycle, so this takes no ChangeGuard; from the prompt,
   /// call regenerate().
   void Regenerate()
   {
      ++fSeed;
      Fill();
   }
};

EventGenerator *g_gen = nullptr;

/// Regenerate() from the prompt.
void regenerate()
{
   REX::REveManager::ChangeGuard ch;
   g_gen->Regenerate();
}

//==============================================================================

void track_set_collection(int n_tracks = 300, bool color_by_charge = false)
{
   auto eveMng = REX::REveManager::Create();
   eveMng->AllowMultipleRemoteConnections(false, false);

   // The propagator of track_set.C: 3.8 T, control points every 30 degrees.
   const double B = 3.8;
   auto prop = new REX::REveTrackPropagator("Propagator");
   prop->SetMagFieldObj(new REX::REveMagFieldConst(0, 0, B));
   prop->SetMaxAng(30);
   prop->SetDelta(1e9);
   prop->SetMaxStep(1e9);
   prop->SetMaxR(120);
   prop->SetMaxZ(300);
   prop->IncRefCount();

   auto gen = new EventGenerator(n_tracks, color_by_charge, B, prop);
   eveMng->GetWorld()->AddElement(gen);
   eveMng->GetWorld()->AddCommand("Regenerate", "sap-icon://refresh", gen, "Regenerate()");
   g_gen = gen;

   auto coll = new REX::REveDataCollection("Tracks");
   coll->SetItemClass(TParticle::Class());
   coll->SetMainColor(kGreen);
   g_coll = coll;
   auto collScene = eveMng->SpawnNewScene("Collections", "Collections");
   collScene->AddElement(coll);

   // The table view and what it shows of a TParticle.
   auto tableInfo = new REX::REveTableViewInfo();
   tableInfo->table("TParticle")
      .column("pt", 2, "i.Pt()")
      .column("eta", 2, "i.Eta()")
      .column("phi", 2, "i.Phi()")
      .column("charge", 0, "i.GetPDG()->Charge() / 3");

   auto context = new REX::REveViewContext();
   context->SetBarrel(120, 300);
   context->SetTrackPropagator(prop);
   context->SetTableViewInfo(tableInfo);

   auto tableScene = eveMng->SpawnNewScene("Tables", "Tables");
   tableScene->AddElement(tableInfo);
   auto tableView = eveMng->SpawnNewViewer("Table", "Table View");
   tableView->AddScene(tableScene);

   // The 3D product: one REveTrackSet in the event scene.
   auto glBuilder = new TrackSetProxyBuilder(gen->RefEvent());
   glBuilder->SetCollection(coll);
   glBuilder->SetHaveAWindow(true);
   eveMng->GetEventScene()->AddElement(glBuilder->CreateProduct("3D", context));

   // The table product.
   auto tableBuilder = new REX::REveTableProxyBuilder();
   tableBuilder->SetHaveAWindow(true);
   tableBuilder->SetCollection(coll);
   tableScene->AddElement(tableBuilder->CreateProduct("table-type", context));
   tableInfo->SetDisplayedCollection(coll->GetElementId());
   tableInfo->AddDelegate([=]() { tableBuilder->ConfigChanged(); });

   // The hover tooltip of an item: its table columns.
   for (auto &te : tableInfo->RefTableEntries("TParticle"))
      coll->GetItemList()->AddTooltipExpression(te.fName, te.fExpression);

   // Item changes, from the filter, the table or EventGenerator::Fill(), go
   // to both builders; a selection of items marks the set.
   coll->GetItemList()->SetItemsChangeDelegate([=](REX::REveDataItemList *, const REX::REveDataCollection::Ids_t &ids) {
      glBuilder->ModelChanges(ids);
      tableBuilder->ModelChanges(ids);
   });
   coll->GetItemList()->SetFillImpliedSelectedDelegate(
      [=](REX::REveDataItemList *, REX::REveElement::Set_t &impSet, const std::set<int> &sec_idcs) {
         glBuilder->FillImpliedSelected(impSet, sec_idcs);
      });

   gen->SetTargets(coll, glBuilder, tableBuilder);
   gen->Fill();

   // Everything is visible at the start; set_filter() and the collection's
   // editor narrow it, for example to "std::abs(i.Eta()) < 1".
   coll->SetFilterExpr("");

   eveMng->GetDefaultViewer()->SetAxesType(REX::REveViewer::kAxesEdge);

   eveMng->Show();
}
