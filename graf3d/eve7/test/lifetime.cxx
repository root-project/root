// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// Element lifetime: removal and destruction must leave no pointer to a
// deleted element in scenes, aunts and viewers. A failure here is often a read
// of freed memory, which valgrind reports even when the test passes.

#include "gtest/gtest.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveSceneInfo.hxx>
#include <ROOT/REveClient.hxx>
#include <ROOT/REvePointSet.hxx>
#include <ROOT/REveProjectionBases.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveSelection.hxx>
#include <ROOT/REveViewer.hxx>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <memory>

namespace REX = ROOT::Experimental;

namespace {

/// A scene that accepts changes, see test/change_cycle.cxx.
REX::REveScene *NewScene(const char *name)
{
   auto eve = REX::REveManager::Create();
   auto s = eve->SpawnNewScene(name);
   auto win = eve->GetWebWindow();
   s->AddSubscriber(std::make_unique<REX::REveClient>(999999u, win));
   return s;
}

REX::REvePointSet *MakePoints(const char *name, int n)
{
   auto ps = new REX::REvePointSet(name);
   for (int i = 0; i < n; ++i)
      ps->SetNextPoint(i, i, i);
   return ps;
}

bool Contains(const nlohmann::json &arr, REX::ElementId_t id)
{
   return std::find(arr.begin(), arr.end(), id) != arr.end();
}

/// Position of `id` in `arr`, the size of `arr` when absent.
long Pos(const nlohmann::json &arr, REX::ElementId_t id)
{
   return std::find(arr.begin(), arr.end(), id) - arr.begin();
}

/// The ids that the scene reports as removed in the current change cycle, in
/// the order of the report.
nlohmann::json StreamRemoved(REX::REveScene *s)
{
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   return nlohmann::json::parse(s->GetOutputJson())["header"]["removedElements"];
}

/// A point set with two point-set children in scene `src`, imported by a RhoZ
/// projection manager into scene `prj`.
struct Projected {
   REX::REveProjectionManager *fMng{nullptr};
   REX::REvePointSet *fTop{nullptr}, *fC1{nullptr}, *fC2{nullptr};
   REX::REveElement *fRTop{nullptr}, *fRC1{nullptr}, *fRC2{nullptr};

   Projected(REX::REveScene *src, REX::REveScene *prj)
   {
      fMng = new REX::REveProjectionManager(REX::REveProjection::kPT_RhoZ);
      fTop = MakePoints("top", 3);
      fC1 = MakePoints("c1", 3);
      fC2 = MakePoints("c2", 3);
      fTop->AddElement(fC1);
      fTop->AddElement(fC2);
      src->AddElement(fTop);
      fRTop = fMng->ImportElements(fTop, prj);
      if (fRTop && fRTop->NumChildren() == 2) {
         fRC1 = fRTop->FirstChild();
         fRC2 = fRTop->LastChild();
      }
   }

   /// The original that `replica` was projected from.
   static REX::REveProjectable *Original(REX::REveElement *replica)
   {
      return dynamic_cast<REX::REveProjected *>(replica)->GetProjectable();
   }
};

} // namespace

// An element outside any scene can be removed and destroyed with children.
TEST(REveLifetime, TreeOutsideSceneDestroyed)
{
   REX::REveManager::Create();
   auto a = new REX::REveElement("a");
   auto b = new REX::REveElement("b");
   auto c = new REX::REveElement("c");
   a->AddElement(b);
   a->AddElement(c);
   c->AddElement(new REX::REveElement("d"));
   ASSERT_EQ(a->GetScene(), nullptr);

   a->RemoveElement(b);
   EXPECT_EQ(a->NumChildren(), 1);
   a->Destroy();
}

// A removed element that survives takes its descendants out of the scene, and
// the scene is told about all of them.
TEST(REveLifetime, RemovedSubtreeLeavesScene)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("lt_subtree");
   auto holder = new REX::REveElement("holder");
   auto child = new REX::REveElement("child");
   auto grandchild = new REX::REveElement("grandchild");
   s->AddElement(holder);
   holder->AddElement(child);
   child->AddElement(grandchild);
   const auto holder_id = holder->GetElementId();
   const auto child_id = child->GetElementId();
   const auto grandchild_id = grandchild->GetElementId();

   eve->BeginChange();
   holder->IncDenyDestroy();
   s->RemoveElement(holder);
   EXPECT_EQ(holder->GetScene(), nullptr);
   EXPECT_EQ(child->GetScene(), nullptr);
   EXPECT_EQ(grandchild->GetScene(), nullptr);

   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto removed = nlohmann::json::parse(s->GetOutputJson())["header"]["removedElements"];
   ASSERT_TRUE(Contains(removed, holder_id));
   ASSERT_TRUE(Contains(removed, child_id));
   ASSERT_TRUE(Contains(removed, grandchild_id));
   // Every child comes before its mother, which the client still needs.
   auto pos = [&](REX::ElementId_t id) { return std::find(removed.begin(), removed.end(), id) - removed.begin(); };
   EXPECT_LT(pos(grandchild_id), pos(child_id));
   EXPECT_LT(pos(child_id), pos(holder_id));
   eve->EndChange();

   // A stamp on a removed descendant goes nowhere.
   eve->BeginChange();
   grandchild->StampObjProps();
   EXPECT_FALSE(s->IsChanged());
   eve->EndChange();

   holder->DecDenyDestroy();
}

// Removing a projected original from its scene takes the original's subtree out
// of that scene, children first. The replicas stay in the projected scene and
// keep their originals.
TEST(REveLifetime, ProjectedOriginalRemoved)
{
   auto eve = REX::REveManager::Create();
   auto src = NewScene("lt_proj_remove_src");
   auto prj = NewScene("lt_proj_remove_rhoz");
   Projected p(src, prj);
   ASSERT_NE(p.fRTop, nullptr);
   ASSERT_NE(p.fRC1, nullptr);
   ASSERT_EQ(prj->NumChildren(), 1);

   eve->BeginChange();
   p.fTop->IncDenyDestroy();
   src->RemoveElement(p.fTop);
   auto removed_src = StreamRemoved(src);
   auto removed_prj = StreamRemoved(prj);
   eve->EndChange();

   EXPECT_EQ(removed_src.size(), 3u);
   ASSERT_TRUE(Contains(removed_src, p.fTop->GetElementId()));
   ASSERT_TRUE(Contains(removed_src, p.fC1->GetElementId()));
   ASSERT_TRUE(Contains(removed_src, p.fC2->GetElementId()));
   EXPECT_LT(Pos(removed_src, p.fC1->GetElementId()), Pos(removed_src, p.fTop->GetElementId()));
   EXPECT_LT(Pos(removed_src, p.fC2->GetElementId()), Pos(removed_src, p.fTop->GetElementId()));
   EXPECT_TRUE(removed_prj.empty());

   ASSERT_EQ(prj->NumChildren(), 1);
   EXPECT_EQ(prj->FirstChild(), p.fRTop);
   EXPECT_EQ(p.fRTop->NumChildren(), 2);
   EXPECT_EQ(Projected::Original(p.fRTop), static_cast<REX::REveProjectable *>(p.fTop));
   EXPECT_EQ(Projected::Original(p.fRC1), static_cast<REX::REveProjectable *>(p.fC1));
   EXPECT_EQ(Projected::Original(p.fRC2), static_cast<REX::REveProjectable *>(p.fC2));

   // Deletes the original, and with the original the replicas.
   p.fTop->DecDenyDestroy();
   EXPECT_EQ(prj->NumChildren(), 0);
   EXPECT_FALSE(p.fMng->HasNieces());
   p.fMng->Destroy();
   src->Destroy();
   prj->Destroy();
}

// Destroying a projected original also destroys the replicas: each scene is told
// about its own subtree, children first, and the projection manager keeps no
// replica.
TEST(REveLifetime, ProjectedOriginalDestroyed)
{
   auto eve = REX::REveManager::Create();
   auto src = NewScene("lt_proj_destroy_src");
   auto prj = NewScene("lt_proj_destroy_rhoz");
   Projected p(src, prj);
   ASSERT_NE(p.fRTop, nullptr);
   ASSERT_NE(p.fRC1, nullptr);
   const auto top_id = p.fTop->GetElementId();
   const auto c1_id = p.fC1->GetElementId();
   const auto c2_id = p.fC2->GetElementId();
   const auto rtop_id = p.fRTop->GetElementId();
   const auto rc1_id = p.fRC1->GetElementId();
   const auto rc2_id = p.fRC2->GetElementId();

   eve->BeginChange();
   p.fTop->Destroy();
   auto removed_src = StreamRemoved(src);
   auto removed_prj = StreamRemoved(prj);
   eve->EndChange();

   EXPECT_EQ(removed_src.size(), 3u);
   ASSERT_TRUE(Contains(removed_src, top_id));
   ASSERT_TRUE(Contains(removed_src, c1_id));
   ASSERT_TRUE(Contains(removed_src, c2_id));
   EXPECT_LT(Pos(removed_src, c1_id), Pos(removed_src, top_id));
   EXPECT_LT(Pos(removed_src, c2_id), Pos(removed_src, top_id));

   EXPECT_EQ(removed_prj.size(), 3u);
   ASSERT_TRUE(Contains(removed_prj, rtop_id));
   ASSERT_TRUE(Contains(removed_prj, rc1_id));
   ASSERT_TRUE(Contains(removed_prj, rc2_id));
   EXPECT_LT(Pos(removed_prj, rc1_id), Pos(removed_prj, rtop_id));
   EXPECT_LT(Pos(removed_prj, rc2_id), Pos(removed_prj, rtop_id));

   EXPECT_EQ(prj->NumChildren(), 0);
   EXPECT_FALSE(p.fMng->HasNieces());
   // Reprojection reads every niece.
   p.fMng->BumpDistortion(1);
   p.fMng->Destroy();
   src->Destroy();
   prj->Destroy();
}

// A stamped element that is destroyed in the same change cycle is not streamed,
// whether it is destroyed directly, through RemoveElement() or as a descendant.
TEST(REveLifetime, DestroyedElementLeavesChangeList)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("lt_changed");
   auto holder = new REX::REveElement("holder");
   auto a = MakePoints("a", 2);
   auto b = MakePoints("b", 2);
   auto c = MakePoints("c", 2);
   s->AddElement(holder);
   holder->AddElement(a);
   holder->AddElement(b);
   b->AddElement(c);
   const auto a_id = a->GetElementId();
   const auto b_id = b->GetElementId();
   const auto c_id = c->GetElementId();

   eve->BeginChange();
   holder->StampObjProps();
   a->StampObjProps();
   b->StampObjProps();
   c->StampObjProps();
   a->Destroy();
   holder->RemoveElement(b);

   s->EndAcceptingChanges();
   REX::REveJson motion = REX::REveJson::array();
   s->StreamMotionChanges(motion);
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();

   ASSERT_EQ(j["arr"].size(), 1u);
   EXPECT_EQ(j["arr"][0]["fElementId"], holder->GetElementId());
   auto &removed = j["header"]["removedElements"];
   EXPECT_TRUE(Contains(removed, a_id));
   EXPECT_TRUE(Contains(removed, b_id));
   EXPECT_TRUE(Contains(removed, c_id));
}

// A scene destroyed with children reports them while its members still exist.
TEST(REveLifetime, SceneDestroyedWithChildren)
{
   auto eve = REX::REveManager::Create();
   auto s = eve->SpawnNewScene("lt_scene_children");
   auto a = new REX::REveElement("a");
   auto b = new REX::REveElement("b");
   s->AddElement(a);
   s->AddElement(b);
   b->AddElement(new REX::REveElement("c"));
   // Gives the list of removed ids an allocation for the destroyed scene to
   // write into.
   s->RemoveElement(a);
   const int n_scenes = eve->GetScenes()->NumChildren();

   s->Destroy();
   EXPECT_EQ(eve->GetScenes()->NumChildren(), n_scenes - 1);
}

// A scene that is not in the scene list can be destroyed.
TEST(REveLifetime, SceneOutsideSceneListDestroyed)
{
   REX::REveManager::Create();
   auto s = new REX::REveScene("lt_scene_outside");
   s->AddElement(new REX::REveElement("c"));
   s->Destroy();
}

// A scene annihilated as a child stays on the annihilate path and leaves the
// children of its mother, which the mother is iterating over, alone.
TEST(REveLifetime, SceneAnnihilatedAsChild)
{
   REX::REveManager::Create();
   auto holder = new REX::REveElement("holder");
   auto s = new REX::REveScene("lt_scene_annihilated");
   s->AddElement(new REX::REveElement("c"));
   holder->AddElement(s);
   holder->AddElement(new REX::REveElement("after"));
   holder->Annihilate();
}

// An annihilated element leaves its aunts: a selection and, for a replica
// imported into an external list, the projection manager.
TEST(REveLifetime, AnnihilateLeavesSelection)
{
   auto eve = REX::REveManager::Create();
   auto s = eve->SpawnNewScene("lt_annihilate_sel");
   auto el = MakePoints("el", 2);
   s->AddElement(el);
   auto sel = new REX::REveSelection("lt_selection", "", kRed, kViolet);
   sel->AddNiece(el);
   ASSERT_TRUE(sel->HasNieces());

   el->Annihilate();
   EXPECT_FALSE(sel->HasNieces());
   sel->Destroy();
   s->Destroy();
}

TEST(REveLifetime, AnnihilateLeavesProjectionManager)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("lt_annihilate_src");
   auto rphi = eve->SpawnNewScene("lt_annihilate_rphi");
   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi);
   auto ps = MakePoints("ps", 3);
   src->AddElement(ps);
   ASSERT_NE(mng->ImportElements(ps, rphi), nullptr);
   ASSERT_TRUE(mng->HasNieces());

   ps->Annihilate();
   EXPECT_FALSE(mng->HasNieces());
   EXPECT_EQ(rphi->NumChildren(), 0);
   mng->BumpDistortion(1);
   mng->Destroy();
   src->Destroy();
   rphi->Destroy();
}

// A destroyed scene is taken out of every viewer that shows it.
TEST(REveLifetime, SceneDestroyedLeavesViewer)
{
   auto eve = REX::REveManager::Create();
   auto v = eve->SpawnNewViewer("lt_viewer");
   auto s1 = eve->SpawnNewScene("lt_viewer_s1");
   auto s2 = eve->SpawnNewScene("lt_viewer_s2");
   auto s3 = eve->SpawnNewScene("lt_viewer_s3");
   v->AddScene(s1);
   v->AddScene(s2);
   v->AddScene(s3);

   s2->Destroy();
   ASSERT_EQ(v->NumChildren(), 2);
   EXPECT_EQ(static_cast<REX::REveSceneInfo *>(v->FirstChild())->GetScene(), s1);
   EXPECT_EQ(static_cast<REX::REveSceneInfo *>(v->LastChild())->GetScene(), s3);

   s1->Destroy();
   s3->Destroy();
   EXPECT_EQ(v->NumChildren(), 0);
   v->Destroy();
}
