// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The layouts of REveWindowManager: the slot operations and the refusals,
// read back from the elements' core JSON as the clients get it.
//
// A layout is written as a key, as EveWindowLayout.js does: "H(...)" for a
// pack of slots side by side, "V(...)" for one above the other. A slot is a
// viewer A to D, "-" when empty, or a sub-pack, followed by ":w" when its
// weight is not 1. For example "H(A:2,V(B,-))".

#include "gtest/gtest.h"

#include <ROOT/REveClient.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/REveWindowManager.hxx>

#include <nlohmann/json.hpp>

#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace REX = ROOT::Experimental;

namespace {

nlohmann::json Core(REX::REveElement *el)
{
   REX::REveJson rj;
   el->WriteCoreJson(rj, -1);
   return nlohmann::json::parse(rj.dump());
}

/// Element ids of the slots of `p` and of its sub-packs, depth first.
std::vector<REX::ElementId_t> SlotIds(REX::REveWindowPack *p)
{
   std::vector<REX::ElementId_t> ids;
   for (auto c : p->RefChildren()) {
      ids.push_back(c->GetElementId());
      if (auto sp = static_cast<REX::REveWindowSlot *>(c)->GetPack()) {
         auto sub = SlotIds(sp);
         ids.insert(ids.end(), sub.begin(), sub.end());
      }
   }
   return ids;
}

/// A change cycle in which the world accepts changes: the world gets a
/// subscriber under a connection id the web window does not have.
struct ChangeCycle {
   REX::REveManager *fEve = REX::REveManager::Create();
   ChangeCycle()
   {
      auto win = fEve->GetWebWindow();
      fEve->GetWorld()->AddSubscriber(std::make_unique<REX::REveClient>(999999u, win));
      fEve->BeginChange();
   }
   ~ChangeCycle()
   {
      fEve->EndChange();
      fEve->GetWorld()->RemoveSubscriber(999999u);
   }
};

/// Calls in this scope count as MIRs, as when a client sends them.
struct MirScope : REX::REveElement {
   MirScope(REX::REveElement *el) { SetMirContext(el); }
   ~MirScope() override { ClearMirContext(); }
};

} // namespace

/// The test fixture, not the class under test (REX::REveWindowManager): the
/// program's REveManager with four viewers, made once, and its window manager
/// without layouts.
class REveWindowManager : public ::testing::Test {
protected:
   REX::REveManager *fEve;
   REX::REveViewer *A, *B, *C, *D;
   REX::REveWindowManager *wm;

   REveWindowManager()
   {
      static REX::REveManager *eve = REX::REveManager::Create();
      static REX::REveViewer *viewers[] = {eve->SpawnNewViewer("WM A"), eve->SpawnNewViewer("WM B"),
                                           eve->SpawnNewViewer("WM C"), eve->SpawnNewViewer("WM D")};
      fEve = eve;
      A = viewers[0], B = viewers[1], C = viewers[2], D = viewers[3];
      wm = fEve->GetWindowManager();
      wm->DestroyElements();
   }

   std::string Letter(REX::ElementId_t id)
   {
      for (auto [l, v] : {std::pair{"A", A}, std::pair{"B", B}, std::pair{"C", C}, std::pair{"D", D}})
         if (id == v->GetElementId())
            return l;
      return id ? "?" + std::to_string(id) : "-";
   }

   /// The key of pack `p`, from the core JSON of its elements.
   std::string Key(REX::REveWindowPack *p)
   {
      std::string k = Core(p)["fVertical"].get<bool>() ? "V(" : "H(";
      for (auto c : p->RefChildren()) {
         auto s = static_cast<REX::REveWindowSlot *>(c);
         auto core = Core(s);
         if (k.size() > 2)
            k += ",";
         k += s->GetPack() ? Key(s->GetPack()) : Letter(core["fViewerId"]);
         if (float w = core["fWeight"]; w != 1) {
            std::ostringstream os;
            os << ":" << w;
            k += os.str();
         }
      }
      return k + ")";
   }

   /// Fill the empty pack `p` from `key`, with the slot operations.
   REX::REveWindowPack *Build(REX::REveWindowPack *p, const std::string &key)
   {
      size_t pos = 0;
      Fill(p, key, pos);
      return p;
   }

   /// A new layout, filled from `key`.
   REX::REveWindowPack *Layout(const std::string &key, const char *name = "Main")
   {
      return Build(wm->NewLayout(name), key);
   }

private:
   void Fill(REX::REveWindowPack *p, const std::string &k, size_t &pos)
   {
      p->SetVertical(k[pos] == 'V');
      pos += 2; // "H(" or "V("
      for (int i = 0;; ++i) {
         auto slot = i < p->NumChildren() ? p->GetSlot(i) : p->NewSlot();
         if (k[pos] == 'H' || k[pos] == 'V') {
            Fill(slot->MakePack(false), k, pos);
         } else {
            if (k[pos] != '-')
               slot->SetViewer(k[pos] == 'A' ? A : k[pos] == 'B' ? B : k[pos] == 'C' ? C : D);
            ++pos;
         }
         if (k[pos] == ':') {
            size_t n;
            slot->SetWeight(std::stof(k.substr(pos + 1), &n));
            pos += 1 + n;
         }
         if (k[pos++] == ')')
            return;
      }
   }
};

TEST_F(REveWindowManager, SlotContent)
{
   auto layout = wm->NewLayout("Main");
   auto s0 = layout->NewSlot(2), s1 = layout->NewSlot();
   EXPECT_EQ(Key(layout), "H(-:2,-)");
   EXPECT_TRUE(s0->IsEmpty());

   s0->SetViewerById(A->GetElementId());
   EXPECT_EQ(Key(layout), "H(A:2,-)");

   // Not a viewer: refused, the slot keeps its viewer.
   s0->SetViewerById(layout->GetElementId());
   EXPECT_EQ(s0->GetViewer(), A);

   // A viewer is shown once per layout: the other slot is emptied.
   s1->SetViewerById(A->GetElementId());
   EXPECT_EQ(s1->GetViewer(), A);
   EXPECT_EQ(Key(layout), "H(-:2,A)");

   // In another layout the same viewer is shown again.
   auto other = wm->NewLayout("Other")->NewSlot();
   other->SetViewerById(A->GetElementId());
   EXPECT_EQ(s1->GetViewer(), A);
   EXPECT_EQ(other->GetViewer(), A);

   s1->SetViewerById(0);
   EXPECT_TRUE(s1->IsEmpty());

   // ClearContent() keeps the viewer, and destroys a sub-pack with its slots.
   s0->SetViewer(A);
   s0->ClearContent();
   EXPECT_TRUE(s0->IsEmpty());
   EXPECT_EQ(A->GetMother(), fEve->GetViewers());

   auto sub = s0->MakePack(true);
   auto sub_id = sub->GetElementId(), inner_id = sub->GetSlot(0)->GetElementId();
   s0->ClearContent();
   EXPECT_TRUE(s0->IsEmpty());
   EXPECT_EQ(fEve->FindElementById(sub_id), nullptr);
   EXPECT_EQ(fEve->FindElementById(inner_id), nullptr);
}

TEST_F(REveWindowManager, MakePackMovesTheContentIntoTheFirstSlot)
{
   auto layout = Layout("H(A:1.5)");
   auto s0 = layout->GetSlot(0);
   auto id = s0->GetElementId();

   auto sub = s0->MakePack(true);
   ASSERT_NE(sub, nullptr);
   EXPECT_EQ(s0->GetPack(), sub);
   EXPECT_EQ(s0->GetElementId(), id);
   EXPECT_EQ(Key(layout), "H(V(A,-):1.5)");

   // A slot with a sub-pack: the sub-pack is copied one level down, with new ids.
   auto sub_id = sub->GetElementId();
   ASSERT_NE(s0->MakePack(false), nullptr);
   EXPECT_EQ(Key(layout), "H(H(V(A,-),-):1.5)");
   EXPECT_EQ(fEve->FindElementById(sub_id), nullptr);
}

TEST_F(REveWindowManager, DepthLimit)
{
   auto layout = wm->NewLayout("Deep");
   auto slot = layout->NewSlot();
   int depth = 1;
   while (auto sub = slot->MakePack(depth % 2)) {
      slot = sub->GetSlot(1);
      ++depth;
   }
   EXPECT_EQ(depth, REX::REveWindowManager::kMaxDepth);

   // Splitting a slot whose sub-pack would go below the limit is refused as well.
   auto top = layout->GetSlot(0);
   EXPECT_EQ(top->MakePack(true), nullptr);

   // A swap that would put a sub-pack below the deepest slot is refused.
   auto small = layout->NewSlot();
   small->MakePack(true);
   auto before = Key(layout);
   small->SwapContentWith(slot->GetElementId());
   EXPECT_EQ(Key(layout), before);
}

TEST_F(REveWindowManager, SwapContentWith)
{
   auto layout = Layout("H(A,V(B,-),C)");
   auto s0 = layout->GetSlot(0), s1 = layout->GetSlot(1), s2 = layout->GetSlot(2);

   // Two viewers: both slots are stamped, for the clients to exchange the views in place.
   {
      ChangeCycle cc;
      s0->SwapContentWith(s2->GetElementId());
      for (auto s : {s0, s2}) {
         EXPECT_TRUE(s->GetChangeBits() & REX::REveElement::kCBSwap);
         EXPECT_TRUE(s->GetChangeBits() & REX::REveElement::kCBCoreJson);
      }
   }
   EXPECT_EQ(s0->GetChangeBits(), 0);
   EXPECT_EQ(Key(layout), "H(C,V(B,-),A)");

   // The slots stay, the sub-pack is copied over with new ids.
   auto sub_id = s1->GetPack()->GetElementId();
   s0->SwapContentWith(s1->GetElementId());
   EXPECT_EQ(Key(layout), "H(V(B,-),C,A)");
   EXPECT_EQ(layout->GetSlot(0), s0);
   EXPECT_EQ(layout->GetSlot(1), s1);
   EXPECT_EQ(fEve->FindElementById(sub_id), nullptr);
   EXPECT_EQ(Core(s0)["fSwapPartner"], s1->GetElementId());
   EXPECT_EQ(Core(s1)["fSwapPartner"], s0->GetElementId());

   // A new content clears the partner.
   s1->ClearContent();
   EXPECT_EQ(Core(s1)["fSwapPartner"], 0);

   // Refused: a slot inside the other's sub-pack, a slot of another layout, not a slot.
   auto before = Key(layout);
   s0->SwapContentWith(s0->GetPack()->GetSlot(0)->GetElementId());
   auto foreign = Layout("H(D)", "Other")->GetSlot(0);
   s1->SwapContentWith(foreign->GetElementId());
   s1->SwapContentWith(layout->GetElementId());
   EXPECT_EQ(Key(layout), before);
   EXPECT_EQ(foreign->GetViewer(), D);
}

TEST_F(REveWindowManager, Dock)
{
   // Each case docks C beside A.
   struct Case {
      const char *fName;
      bool fVertical, fBefore;
      const char *fExpected;
   };
   const Case cases[] = {
      {"along, before", false, true, "H(C,A,B,-)"},
      {"along, after", false, false, "H(A,C,B,-)"},
      {"across, before", true, true, "H(V(C,A):2,B,-)"},
      {"across, after", true, false, "H(V(A,C):2,B,-)"},
   };
   for (auto &c : cases) {
      wm->DestroyElements();
      auto layout = Layout("H(A:2,B,C)");
      auto sa = layout->GetSlot(0);
      auto ids = SlotIds(layout);

      {
         ChangeCycle cc; // streams the stamps, which must not include an element the edit destroyed
         sa->Dock(C->GetElementId(), c.fVertical, c.fBefore);
      }

      EXPECT_EQ(Key(layout), c.fExpected) << c.fName;
      // The slots stay, the source slot is emptied.
      EXPECT_EQ(sa->GetMother(), layout) << c.fName;
      for (auto id : ids)
         EXPECT_NE(fEve->FindElementById(id), nullptr) << c.fName;
   }

   // Refused: not a viewer.
   wm->DestroyElements();
   auto layout = Layout("H(A)");
   layout->GetSlot(0)->Dock(layout->GetSlot(0)->GetElementId(), false, false);
   EXPECT_EQ(Key(layout), "H(A)");
}

TEST_F(REveWindowManager, DockAlongSendsTheOrder)
{
   auto layout = Layout("H(A,B)");
   auto s1 = layout->GetSlot(1);
   ChangeCycle cc;
   s1->Dock(A->GetElementId(), false, true);
   auto world = cc.fEve->GetWorld();
   world->EndAcceptingChanges();
   world->StreamRepresentationChanges();
   auto hdr = nlohmann::json::parse(world->GetOutputJson())["header"];
   ASSERT_EQ(hdr["containerRays"].size(), 1u);
   EXPECT_EQ(hdr["containerRays"][0]["mother"], layout->GetElementId());
   std::vector<REX::ElementId_t> ids;
   for (auto c : layout->RefChildren())
      ids.push_back(c->GetElementId());
   EXPECT_EQ(hdr["containerRays"][0]["ids"], nlohmann::json(ids));
   EXPECT_EQ(ids.back(), s1->GetElementId());
}

TEST_F(REveWindowManager, NewView)
{
   wm->AddViewCreator("WM test", [] { return REX::gEve->SpawnNewViewer("WM new"); });
   EXPECT_EQ(Core(wm)["fViewCreators"], nlohmann::json::parse(R"(["WM test"])"));
   auto layout = Layout("H(-,-)");
   auto s0 = layout->GetSlot(0), s1 = layout->GetSlot(1);
   auto n_viewers = fEve->GetViewers()->NumChildren();

   // Unknown name: refused, nothing made.
   s0->NewView("WM unknown");
   EXPECT_TRUE(s0->IsEmpty());
   EXPECT_EQ(fEve->GetViewers()->NumChildren(), n_viewers);

   {
      ChangeCycle cc;
      s0->NewView("WM test");
      s1->NewView("WM test");
   }
   ASSERT_NE(s0->GetViewer(), nullptr);
   ASSERT_NE(s1->GetViewer(), nullptr);
   EXPECT_EQ(fEve->GetViewers()->NumChildren(), n_viewers + 2);
   EXPECT_EQ(s0->GetViewer()->GetMother(), fEve->GetViewers());
   EXPECT_EQ(s0->GetViewer()->GetName(), "WM new");
   EXPECT_EQ(s1->GetViewer()->GetName(), "WM new 2");

   s0->GetViewer()->Destroy();
   s1->GetViewer()->Destroy();
   EXPECT_TRUE(s0->IsEmpty());
}

TEST_F(REveWindowManager, SetWeight)
{
   auto s = wm->NewLayout("Main")->NewSlot();
   s->SetWeight(2.5);
   EXPECT_EQ(Core(s)["fWeight"], 2.5);
   for (float w : {-5.f, 0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      s->SetWeight(2.5);
      s->SetWeight(w);
      EXPECT_EQ(s->GetWeight(), 1) << w;
   }
}

TEST_F(REveWindowManager, DestroyedViewerEmptiesItsSlots)
{
   auto v = fEve->SpawnNewViewer("WM doomed");
   auto s0 = wm->NewLayout("Main")->NewSlot();
   auto s1 = wm->NewLayout("Other")->NewSlot()->MakePack(true)->GetSlot(1);
   s0->SetViewer(v);
   s1->SetViewer(v);
   v->Destroy();
   EXPECT_TRUE(s0->IsEmpty());
   EXPECT_TRUE(s1->IsEmpty());
   EXPECT_EQ(Core(s1)["fViewerId"], 0);
}

TEST_F(REveWindowManager, SlotIdsStayThroughEdits)
{
   auto layout = Layout("H(-,-,-,-)");
   auto ids = SlotIds(layout);

   layout->GetSlot(0)->SetViewer(A);
   layout->GetSlot(1)->SetViewerById(B->GetElementId());
   layout->GetSlot(2)->MakePack(true)->GetSlot(1)->SetViewer(C);
   layout->GetSlot(0)->SwapContentWith(layout->GetSlot(2)->GetElementId());
   layout->GetSlot(3)->SetWeight(3);
   layout->GetSlot(1)->ClearContent();
   layout->SetVertical(true);

   std::vector<REX::ElementId_t> now;
   for (auto c : layout->RefChildren())
      now.push_back(c->GetElementId());
   EXPECT_EQ(now, ids);
   for (auto id : ids)
      EXPECT_NE(fEve->FindElementById(id), nullptr);
}

TEST_F(REveWindowManager, PublicModeRefusesClientEdits)
{
   auto layout = Layout("H(A,-)");
   auto s0 = layout->GetSlot(0), s1 = layout->GetSlot(1);

   fEve->SetHttpPublic(true);
   {
      MirScope mir(s0);
      EXPECT_EQ(layout->NewSlot(), nullptr);
      layout->SetVertical(true);
      s0->SetWeight(3);
      s1->SetViewerById(B->GetElementId());
      s0->ClearContent();
      EXPECT_EQ(s0->MakePack(true), nullptr);
      s0->SwapContentWith(s1->GetElementId());
      s0->Dock(B->GetElementId(), false, false);
      s1->NewView("WM test");
      wm->RemoveSlot(s1->GetElementId());
      EXPECT_EQ(wm->NewLayout("Mine"), nullptr);
      EXPECT_EQ(wm->DuplicateLayout(layout->GetElementId(), "Copy"), nullptr);
      wm->RemoveLayout(layout->GetElementId());
   }
   EXPECT_EQ(Key(layout), "H(A,-)");
   EXPECT_EQ(wm->NumChildren(), 1);

   // The program itself still edits.
   s1->SetViewer(B);
   EXPECT_EQ(s1->GetViewer(), B);
   fEve->SetHttpPublic(false);
}

TEST_F(REveWindowManager, SeveralLayoutsAndTheDefault)
{
   EXPECT_EQ(wm->GetDefaultLayout(), nullptr);
   EXPECT_EQ(Core(wm)["fDefaultLayoutId"], 0);

   auto main = wm->NewLayout("Main");
   auto tables = wm->NewLayout("Tables");
   EXPECT_EQ(wm->GetDefaultLayout(), main);
   EXPECT_EQ(wm->NewLayout("Main"), nullptr);
   EXPECT_EQ(wm->NewLayout(""), nullptr);
   EXPECT_EQ(wm->GetLayout("Tables"), tables);

   wm->SetDefaultLayout(tables);
   EXPECT_EQ(Core(wm)["fDefaultLayoutId"], tables->GetElementId());

   Build(main, "H(A:2,V(-,B))");
   auto copy = wm->DuplicateLayout(main->GetElementId(), "Copy");
   ASSERT_NE(copy, nullptr);
   EXPECT_EQ(Key(copy), "H(A:2,V(-,B))");
   EXPECT_EQ(wm->DuplicateLayout(main->GetElementId(), "Tables"), nullptr);
   EXPECT_EQ(wm->DuplicateLayout(copy->GetSlot(0)->GetElementId(), "Slot"), nullptr);

   // Editing the copy leaves the original.
   copy->GetSlot(0)->ClearContent();
   EXPECT_EQ(main->GetSlot(0)->GetViewer(), A);

   auto copy_id = copy->GetElementId();
   wm->RemoveLayout(copy->GetSlot(0)->GetElementId()); // not a layout
   EXPECT_EQ(wm->GetLayout("Copy"), copy);
   wm->RemoveLayout(copy_id);
   EXPECT_EQ(wm->GetLayout("Copy"), nullptr);
   EXPECT_EQ(fEve->FindElementById(copy_id), nullptr);

   // The default goes: the first remaining layout becomes the default.
   wm->RemoveLayout(tables->GetElementId());
   EXPECT_EQ(wm->GetDefaultLayout(), main);
   EXPECT_EQ(Core(wm)["fDefaultLayoutId"], main->GetElementId());
}

TEST_F(REveWindowManager, RemoveSlot)
{
   // Each case removes one slot, by its path of slot indices.
   struct Case {
      const char *fName;
      std::vector<int> fPath;
      const char *fExpected;
   };
   const Case cases[] = {
      {"from the layout", {0}, "H(V(B,H(C,H(D,-):2)):3)"},
      {"collapse, the row's slots replace the holder in a pack of the row's orientation", {1, 0}, "H(A:2,C,H(D,-):2)"},
      {"collapse, a sub-pack moves up into a pack of the other orientation", {1, 1, 0}, "H(A:2,V(B,H(D,-)):3)"},
      {"collapse, a viewer moves up", {1, 1, 1}, "H(A:2,V(B,C):3)"},
   };
   for (auto &cs : cases) {
      wm->DestroyElements();
      auto layout = Layout("H(A:2,V(B,H(C,H(D,-):2)):3)");
      auto column_id = layout->GetSlot(1)->GetPack()->GetElementId();

      REX::REveWindowSlot *slot = nullptr;
      REX::REveWindowPack *pack = layout;
      for (int i : cs.fPath) {
         slot = pack->GetSlot(i);
         pack = slot->GetPack();
      }
      {
         // The stamps are streamed at the end of the cycle; they must not
         // include an element that the removal destroyed.
         ChangeCycle cc;
         wm->RemoveSlot(slot->GetElementId());
      }
      EXPECT_EQ(Key(layout), cs.fExpected) << cs.fName;
      if (cs.fPath.size() == 2) {
         EXPECT_EQ(fEve->FindElementById(column_id), nullptr) << cs.fName;
      }
   }

   // Refused: the last slot of a layout, not a slot.
   wm->DestroyElements();
   auto layout = wm->NewLayout("Main");
   auto only = layout->NewSlot();
   wm->RemoveSlot(only->GetElementId());
   wm->RemoveSlot(layout->GetElementId());
   EXPECT_EQ(layout->GetSlot(0), only);
}
