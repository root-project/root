// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2006, 2007, 2018

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveScene.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveTrans.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveClient.hxx>
#include <ROOT/REveUtil.hxx>
#include <ROOT/RWebWindow.hxx>

#include <algorithm>
#include <cassert>
#include <map>
#include <set>
#include <string>

#include <ROOT/REveJson.hxx>

using namespace ROOT::Experimental;
namespace REX = ROOT::Experimental;

/** \class REveScene
\ingroup REve
Eve representation of TGLScene.
The GLScene is owned by this class - it is created on construction
time and deleted at destruction.

Normally all objects are positioned directly in global scene-space.
By setting the fHierarchical flag, positions of children get
calculated by multiplying the transformation matrices of all parents.
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor.

REveScene::REveScene(const std::string& n, const std::string& t) :
   REveElement(n, t)
{
   fScene = this;
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor. The children are removed here, as they report their removal to
/// this scene and ~REveElement() runs after the members of REveScene are
/// destroyed.

REveScene::~REveScene()
{
   if (fDestructing != kAnnihilate)
      fDestructing = kStandard;

   release_children();

   REX::gEve->GetViewers()->SceneDestructing(this);
}
//------------------------------------------------------------------------------

int REveScene::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   j["Mandatory"] = fMandatory;
   j["IsOverlay"] = fIsOverlay;

   return REveElement::WriteCoreJson(j, rnr_offset);
}

//------------------------------------------------------------------------------

void REveScene::AddSubscriber(std::unique_ptr<REveClient> &&sub)
{
   assert(sub.get() != nullptr && fAcceptingChanges == kFALSE);

   fSubscribers.emplace_back(std::move(sub));

   // XXX Here should send out the package to the new subscriber,
   // In principle can expect a new one in short time?
   // Keep streamed data until next begin change, maybe.
}

bool REveScene::HasSubscriber(unsigned id) const
{
   return std::any_of(fSubscribers.begin(), fSubscribers.end(), [id](auto &client) { return client->fId == id; });
}

void REveScene::RemoveSubscriber(unsigned id)
{
   auto pred = [&](std::unique_ptr<REveClient> &client) {
      return client->fId == id;
   };

   fSubscribers.erase(std::remove_if(fSubscribers.begin(), fSubscribers.end(), pred), fSubscribers.end());
}

// Add Button in client gui with this command
void REveScene::AddCommand(const std::string &name, const std::string &icon, const REveElement *element, const std::string &action)
{
   static const REveException eh("REveScene::AddCommand ");
   if (element->GetElementId() && element->IsA())
   {
      fCommands.emplace_back(name, icon, element, action);
   }
   else
   {
      throw eh + "Element id and dictionary has to be defined";
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Whether a command was added with this element and exactly this action.

bool REveScene::HasCommand(ElementId_t element_id, const std::string &action) const
{
   for (auto &cmd : fCommands)
      if (cmd.fElementId == element_id && cmd.fAction == action)
         return true;
   return false;
}

void REveScene::BeginAcceptingChanges()
{
   if (fAcceptingChanges) return;

   if (HasSubscribers()) {
      fAcceptingChanges = kTRUE;
      /*
      for (auto &&client : fSubscribers) {
         REX::gEve->SceneSubscriberProcessingChanges(client->fId);
      }
      */
   }
}

void REveScene::SceneElementChanged(REveElement* element)
{
   assert(fAcceptingChanges);

   fChangedElements.push_back(element);
}

////////////////////////////////////////////////////////////////////////////////
/// Record the removal of `element` from this scene for the scene changes. A
/// stamped element is also taken off the list of changed elements, as the
/// element can be deleted before the changes are streamed.

void REveScene::SceneElementRemoved(REveElement *element)
{
   fRemovedElements.push_back(element->GetElementId());

   if (element->GetChangeBits()) {
      auto i = std::find(fChangedElements.begin(), fChangedElements.end(), element);
      if (i != fChangedElements.end())
         fChangedElements.erase(i);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Stamp this scene, just added to the scene list, as an added element of the
/// scene `world`, whose changes then carry its core JSON. A scene is its own
/// scene, so InsertElement() stamps nothing in the world.

void REveScene::StampAddedIn(REveScene *world)
{
   auto &changed = world->fChangedElements;
   if (std::find(changed.begin(), changed.end(), this) == changed.end())
      world->SceneElementChanged(this);
   fChangeBits |= kCBElementAdded;
}

////////////////////////////////////////////////////////////////////////////////
/// Element `motherId` got a child at a position: the next scene changes send
/// the order of its children. The mother is looked up when they are streamed.

void REveScene::SceneChildOrderChanged(ElementId_t motherId)
{
   fOrderChanged.insert(motherId);
}

void REveScene::EndAcceptingChanges()
{
   if ( ! fAcceptingChanges) return;

   fAcceptingChanges = kFALSE;
}

void REveScene::StreamElements()
{
   fOutputJson.clear();
   fOutputBinary.clear();

   fElsWithBinaryData.clear();
   fTotalBinarySize = 0;

   REveJson jarr = REveJson::array();

   REveJson jhdr = {};
   jhdr["content"]  = "REveScene::StreamElements";
   jhdr["fSceneId"] = fElementId;

   if (!fCommands.empty()) {
      jhdr["commands"] = REveJson::array();
      for (auto &&cmd : fCommands) {
         REveJson jcmd = {};
         jcmd["name"]  = cmd.fName;
         jcmd["icon"] = cmd.fIcon;
         jcmd["elementid"] = cmd.fElementId;
         jcmd["elementclass"] = cmd.fElementClass;
         jcmd["func"] = cmd.fAction; // SL: may be not needed on client side, can use name
         jhdr["commands"].push_back(std::move(jcmd));
      }
   }

   jarr.push_back(std::move(jhdr));

   StreamJsonRecurse(this, jarr);
   // for (auto &c : fChildren)
   // {
   //    StreamJsonRecurse(c, jarr);
   // }

   fOutputBinary.resize(fTotalBinarySize);
   Int_t off = 0;

   for (auto &&e : fElsWithBinaryData)
   {
      auto rd_size = e->fRenderData->Write(&fOutputBinary[off], fOutputBinary.size() - off);
      off += rd_size;
   }
   assert(off == fTotalBinarySize);

   jarr.front()["fTotalBinarySize"] = fTotalBinarySize;

   fOutputJson = jarr.dump();
   REveUtil::AppendServerTime(fOutputJson); // stamped again just before each send
}

void REveScene::StreamJsonRecurse(REveElement *el, REveJson &jarr)
{
   REveJson jobj = {};
   Int_t rd_size = el->WriteCoreJson(jobj, fTotalBinarySize);
   jarr.push_back(std::move(jobj));

   // If this is another scene, do not stream additional details.
   // It should be requested / subscribed to independently.

   if (el->fScene == el && el != this)
   {
      return;
   }

   if (rd_size > 0)
   {
      assert(rd_size % REveRenderData::kAlign == 0);

      fTotalBinarySize += rd_size;
      fElsWithBinaryData.push_back(el);
   }

   for (auto &&c : el->fChildren)
   {
      // Stream only objects element el is a mother of.
      //
      // XXXX This is spooky side effect of multi-parenting.
      //
      // In particular screwed up for selection.
      // Selection now streams element ids and implied selected ids
      // and secondary-ids as part of core json.
      //
      // I wonder how this screws up REveProjectionManager (should
      // we hold a map of already streamed ids?).
      //
      // Do uncles and aunts and figure out a clean way for backrefs.

      if (c->GetMother() == el)
      {
         StreamJsonRecurse(c, jarr);
      }
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Move every element whose only pending change is kCBTrans from the change
/// list into `arr`, for REveManager::SendMotionChanges(). The remaining
/// elements are streamed as ordinary, acknowledged scene changes.

void REveScene::StreamMotionChanges(REveJson &arr)
{
   if (fChangedElements.empty())
      return;

   List_t keep;

   for (auto &el : fChangedElements) {
      if (el->GetChangeBits() != REveElement::kCBTrans) {
         keep.push_back(el);
         continue;
      }

      REveJson jobj = {};
      // clang-format off
      jobj["fElementId"] = el->GetElementId();
      jobj["fSceneId"]   = GetElementId();
      // clang-format on
      el->WriteTransJson(jobj);
      arr.push_back(std::move(jobj));

      el->ClearStamps();
   }

   fChangedElements.swap(keep);
}

////////////////////////////////////////////////////////////////////////////////
//
/// Prepare data for sending element changes
//
////////////////////////////////////////////////////////////////////////////////

void REveScene::StreamRepresentationChanges()
{
   fTotalBinarySize = 0;

   REveJson jarr = REveJson::array();

   REveJson jhdr = {};
   jhdr["content"]  = "ElementsRepresentaionChanges";
   jhdr["fSceneId"] = fElementId;

   jhdr["removedElements"] = REveJson::array();
   for (auto &re : fRemovedElements)
      jhdr["removedElements"].push_back(re);

   // Container rays: "order" gives the child ids of a mother in the server's
   // order. A mother destroyed in this change cycle is skipped.
   REveJson rays = REveJson::array();
   for (auto id : fOrderChanged) {
      if (auto m = REX::gEve->FindElementById(id)) {
         std::vector<ElementId_t> ids;
         for (auto c : m->fChildren)
            if (c->fMother == m)
               ids.push_back(c->fElementId);
         rays.push_back({{"op", "order"}, {"mother", id}, {"ids", ids}});
      }
   }
   if (!rays.empty())
      jhdr["containerRays"] = std::move(rays);
   fOrderChanged.clear();

   jhdr["numRepresentationChanged"] = fChangedElements.size();

   // The blocks of the binary message, in the order of their offsets: the
   // whole render data of an element, or, for kCBRenderEntries, the entries
   // named in the set.
   struct Block {
      REveElement *fEl;
      bool fFull;
      std::set<std::string> fTags;
   };
   std::vector<Block> blocks;

   auto writeFull = [&](REveElement *el, REveJson &jobj) {
      Int_t rd_size = el->WriteCoreJson(jobj, fTotalBinarySize);
      if (rd_size) {
         assert(rd_size % REveRenderData::kAlign == 0);
         fTotalBinarySize += rd_size;
         blocks.push_back({el, true, {}});
      }
   };

   // kCBRenderEntries: the stamped entries, rebuilt, described and reserved.
   // Returns false when their shapes changed or the element has no render
   // data yet, and the element needs a full update instead.
   auto writeEntries = [&](REveElement *el, REveJson &jobj) -> bool {
      const auto &tags = el->GetChangedEntryTags();
      const REveRenderData *old_rd = el->GetRenderData();
      if (!old_rd)
         return false;
      // The shape of an entry, see REveElement::BuildRenderEntries(). While it
      // holds, the client keeps the entry's texture or attribute and replaces
      // the contents only.
      struct Shape {
         REveRenderData::EType fType;
         int fItemSize;
         size_t fNElements;
         size_t fBytes;
         REveRenderData::ETexFormat fTex;
         int fW, fH;
         std::vector<std::pair<UInt_t, UInt_t>> fRanges;
         bool operator==(const Shape &o) const
         {
            return fType == o.fType && fItemSize == o.fItemSize && fNElements == o.fNElements && fBytes == o.fBytes &&
                   fTex == o.fTex && fW == o.fW && fH == o.fH && fRanges == o.fRanges;
         }
      };
      auto shapes = [&](const REveRenderData *rd) {
         std::map<std::string, Shape> m;
         for (auto &t : tags)
            if (auto e = rd->Find(t))
               m[t] = {e->GetType(),      e->GetItemSize(), e->NElements(), e->Bytes(),
                       e->GetTexFormat(), e->GetTexW(),     e->GetTexH(),   e->RefRanges()};
         return m;
      };
      const auto before = shapes(old_rd);
      const std::string rnr_func = old_rd->GetRnrFunc();
      el->BuildRenderEntries(tags);
      const REveRenderData *rd = el->GetRenderData();
      if (!rd || rd->GetRnrFunc() != rnr_func || shapes(rd) != before)
         return false;

      REveJson jrd = {};
      jrd["rnr_offset"] = fTotalBinarySize;
      jrd["rnr_func"] = rd->GetRnrFunc();
      rd->WriteJson(jrd, tags);
      jobj["render_data"] = std::move(jrd);

      Int_t rd_size = rd->GetBinarySize(tags);
      if (rd_size) {
         assert(rd_size % REveRenderData::kAlign == 0);
         fTotalBinarySize += rd_size;
         blocks.push_back({el, false, tags});
      }
      return true;
   };

   for (auto &el: fChangedElements)
   {
      UChar_t bits = el->GetChangeBits();

      REveJson jobj = {};
      jobj["fElementId"] = el->GetElementId();
      jobj["changeBit"]  = bits;

      if (bits & kCBElementAdded || bits & kCBObjProps)
      {
         if (gDebug > 0 && bits & kCBElementAdded)
         {
            Info("REveScene::StreamRepresentationChanges", "new element change %s %d\n",
                 el->GetCName(), bits);
         }

         writeFull(el, jobj);
      }
      else
      {
        if (bits & kCBVisibility)
        {
          jobj["fRnrSelf"]     = el->GetRnrSelf();
          jobj["fRnrChildren"] = el->GetRnrChildren();
        }

        if (bits & kCBCoreJson) {
           el->WriteCoreJson(jobj, -1);
        }

        if (bits & kCBTrans) {
           el->WriteTransJson(jobj);
        }

        if ((bits & kCBRenderEntries) && !writeEntries(el, jobj)) {
           // The shapes changed: send what kCBObjProps would. A stamped
           // kCBObjProps resets the bounding box in AddStamp(), so the
           // fallback resets it here.
           jobj["changeBit"] = bits | kCBObjProps;
           el->ResetBBox();
           writeFull(el, jobj);
        }
      }

      jarr.push_back(std::move(jobj));

      el->ClearStamps();
   }

   fChangedElements.clear();
   fRemovedElements.clear();

   // render data for total change
   fOutputBinary.resize(fTotalBinarySize);
   Int_t off = 0;

   for (auto &b : blocks) {
      const int left = fOutputBinary.size() - off;
      auto rd_size = b.fFull ? b.fEl->fRenderData->Write(&fOutputBinary[off], left)
                             : b.fEl->fRenderData->Write(&fOutputBinary[off], left, b.fTags);

      off += rd_size;
   }
   assert(off == fTotalBinarySize);

   jhdr["fTotalBinarySize"] = fTotalBinarySize;

   REveJson msg = {{"header", jhdr}, {"arr", jarr}};
   fOutputJson = msg.dump();
   REveUtil::AppendServerTime(fOutputJson); // stamped again just before each send

   if (gDebug > 0)
      Info("REveScene::StreamRepresentationChanges", "class: %s  changes %s ...", GetCName(),  msg.dump(1).c_str() );
}

void REveScene::SendChangesToSubscribers()
{
   for (auto && client : fSubscribers) {
      if (!fOutputJson.empty()) {
         REveUtil::StampServerTime(fOutputJson);
         if (gDebug > 0)
            printf("   sending json, len = %d --> to conn_id = %d\n", (int) fOutputJson.size(), client->fId);
         client->fWebWindow->Send(client->fId, fOutputJson);
      }
      if (fTotalBinarySize) {
         if (gDebug > 0)
            printf("   sending binary, len = %d --> to conn_id = %d\n", fTotalBinarySize, client->fId);
         client->fWebWindow->SendBinary(client->fId, &fOutputBinary[0], fTotalBinarySize);
      }
      REX::gEve->SceneSubscriberWaitingResponse(client->fId);
   }
   ClearOutput();
}

////////////////////////////////////////////////////////////////////////////////
/// Drop the output of the last StreamElements() or
/// StreamRepresentationChanges() once it has been sent, so that the next
/// SendChangesToSubscribers() does not send it again. REveManager calls this
/// after streaming a scene directly to one new connection.

void REveScene::ClearOutput()
{
   fOutputJson.clear();
   fOutputBinary.clear();
   fTotalBinarySize = 0;
}

Bool_t REveScene::IsChanged() const
{
   if (gDebug > 0)
     ::Info("REveScene::IsChanged","%s (changed_or_added=%d, removed=%d)", GetCName(),
          (int) fChangedElements.size(), (int) fRemovedElements.size());

   return !(fChangedElements.empty() && fRemovedElements.empty() && fOrderChanged.empty());
}


/** \class REveSceneList
\ingroup REve
List of Scenes providing common operations on REveScene collections.
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor.

REveSceneList::REveSceneList(const std::string& n, const std::string& t) :
   REveElement(n, t)
{
   SetChildClass(TClass::GetClass<REveScene>());
}

////////////////////////////////////////////////////////////////////////////////
/// Destroy all scenes and their contents.
/// The object with non-zero deny-destroy will still survive.

void REveSceneList::DestroyScenes()
{
   auto i = fChildren.begin();
   while (i != fChildren.end())
   {
      REveScene* s = (REveScene*) *(i++);
      s->DestroyElements();
      s->DestroyOrWarn();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Loop-wrapers over Scene children, element type checked on insertion.

void REveSceneList::BeginAcceptingChanges()
{
   for (auto &c: fChildren)
   {
      static_cast<REveScene*>(c)->BeginAcceptingChanges();
   }
}

void REveSceneList::EndAcceptingChanges()
{
   for (auto &c: fChildren)
   {
      static_cast<REveScene*>(c)->EndAcceptingChanges();
   }
}

bool REveSceneList::AnyChanges() const
{
   for (auto &el : fChildren)
   {
      if (((REveScene*) el)->IsChanged())
      return true;
   }
   return false;
}

////////////////////////////////////////////////////////////////////////////////
/// Remember a scene added while the world accepts changes, that is while
/// clients are connected. The connections learn of it at the end of the change
/// cycle, see AnnounceAddedScenes(). Virtual from REveElement.

void REveSceneList::OnAddElement(REveElement *el)
{
   if (REX::gEve && REX::gEve->GetWorld() && REX::gEve->GetWorld()->IsAcceptingChanges())
      fAddedScenes.push_back(el->GetElementId());
   REveElement::OnAddElement(el);
}

////////////////////////////////////////////////////////////////////////////////
/// Report the removal of scene `el` to the world, so that the connected clients
/// drop the scene element and, with it, the scene's contents. A scene added in
/// the same change cycle was not announced yet and is only forgotten. When the
/// world accepts no changes, the scene is only taken off the world's changed
/// elements, where held changes can keep it. Called before the scene is
/// detached, also from its destructor. Virtual from REveElement.

void REveSceneList::OnRemoveElement(REveElement *el)
{
   auto pending = std::find(fAddedScenes.begin(), fAddedScenes.end(), el->GetElementId());
   if (pending != fAddedScenes.end()) {
      fAddedScenes.erase(pending);
   } else if (auto world = REX::gEve ? REX::gEve->GetWorld() : nullptr) {
      if (world->IsAcceptingChanges() && el->GetElementId()) {
         world->SceneElementRemoved(el);
      } else {
         auto &changed = world->fChangedElements;
         changed.erase(std::remove(changed.begin(), changed.end(), el), changed.end());
      }
   }
   REveElement::OnRemoveElement(el);
}

////////////////////////////////////////////////////////////////////////////////
/// Report the removal of all scenes, see OnRemoveElement(). Virtual from
/// REveElement.

void REveSceneList::OnRemoveElements()
{
   for (auto &c : fChildren)
      OnRemoveElement(c);
   REveElement::OnRemoveElements();
}

////////////////////////////////////////////////////////////////////////////////
/// At the end of a change cycle, while `world` still accepts changes: announce
/// the scenes added in the cycle that are still in this list. A scene that is
/// not mandatory is stamped as added in the world, and its contents follow when
/// a client shows it, see REveManager::ConnectEveViewer(). The mandatory scenes
/// are returned: REveManager subscribes every connection to them and streams
/// them whole, as to a new connection, and that stream carries the scene
/// element too.

std::vector<REveScene *> REveSceneList::AnnounceAddedScenes(REveScene *world)
{
   std::vector<REveScene *> mandatory;
   for (auto id : fAddedScenes) {
      auto scene = dynamic_cast<REveScene *>(REX::gEve->FindElementById(id));
      if (!scene || scene->GetMother() != this)
         continue;
      if (scene->GetMandatory())
         mandatory.push_back(scene);
      else if (world->IsAcceptingChanges())
         scene->StampAddedIn(world);
   }
   fAddedScenes.clear();
   return mandatory;
}
