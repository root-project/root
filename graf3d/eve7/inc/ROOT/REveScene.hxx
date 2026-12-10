// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2006, 2007

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveScene
#define ROOT7_REveScene

#include <ROOT/REveElement.hxx>

#include "TClass.h"

#include <memory>
#include <set>
#include <vector>

namespace ROOT {
namespace Experimental {

class REveClient;
class REveManager;

/******************************************************************************/
// REveScene
// REve representation of TGLScene.
/******************************************************************************/

class REveScene : public REveElement
{
   friend class REveManager;
   friend class REveSceneList;

private:
   REveScene(const REveScene &) = delete;
   REveScene &operator=(const REveScene &) = delete;

   void StampAddedIn(REveScene *world);

protected:
   struct SceneCommand
   {
      std::string fName;
      std::string fIcon;
      std::string fElementClass;
      std::string fAction;
      ElementId_t fElementId{0};

      SceneCommand(const std::string& name, const std::string& icon,
                   const REveElement* element, const std::string& action) :
         fName(name),
         fIcon(icon),
         fElementClass(element->IsA()->GetName()),
         fAction(action),
         fElementId(element->GetElementId())
      {}
   };

   Bool_t fSmartRefresh{kTRUE};            ///<!
   Bool_t fHierarchical{kFALSE};           ///<!

   Bool_t fAcceptingChanges{kFALSE};       ///<!
   // XXXX can change to vector (element checks if already registered now).
   List_t  fChangedElements;               ///<!
   // For the following two have to re-think how the hierarchy will be handled.
   // If I remove a parent, i have to remove all the children.
   // So this has to be done right on both sides (on eve element and here).
   // I might need a set, so i can easily check if parent is in the removed / added list already.
   std::vector<ElementId_t> fRemovedElements; ///<!
   std::set<ElementId_t> fOrderChanged;       ///<! Mothers with a child inserted at a position, see InsertElement().

   std::vector<std::unique_ptr<REveClient>> fSubscribers; ///<!

   List_t fElsWithBinaryData;
   std::string fOutputJson;               ///<!
   std::vector<char> fOutputBinary;       ///<!
   Int_t fTotalBinarySize{0};             ///<!

   std::vector<SceneCommand> fCommands;   ///<!

   bool fMandatory{true};
   bool fIsOverlay{false};
   // void RetransHierarchicallyRecurse(REveElement* el, const REveTrans& tp);

   void SetHierarchical(Bool_t h) { fHierarchical = h; }

public:
   REveScene(const std::string &n = "REveScene", const std::string &t = "");
   ~REveScene() override;

   Int_t WriteCoreJson(REveJson &cj, Int_t rnr_offset) override;
   Bool_t SingleRnrState() const override { return kTRUE; }

   Bool_t GetHierarchical() const { return fHierarchical; }

   bool IsChanged() const;

   Bool_t IsAcceptingChanges() const { return fAcceptingChanges; }
   void BeginAcceptingChanges();
   void SceneElementChanged(REveElement *element);
   void SceneElementRemoved(REveElement *element);
   void SceneChildOrderChanged(ElementId_t motherId);
   void EndAcceptingChanges();

   void StreamElements();
   void StreamJsonRecurse(REveElement *el, REveJson &jobj);

   void StreamRepresentationChanges();

   void StreamMotionChanges(REveJson &arr);
   void SendChangesToSubscribers();
   void ClearOutput();

   /// Output of the last StreamElements() or StreamRepresentationChanges().
   const std::string &GetOutputJson() const { return fOutputJson; }
   const std::vector<char> &GetOutputBinary() const { return fOutputBinary; }

   Bool_t HasSubscribers() const { return !fSubscribers.empty(); }
   bool HasSubscriber(unsigned int id) const;
   void AddSubscriber(std::unique_ptr<REveClient> &&sub);
   void RemoveSubscriber(unsigned int);

   bool GetMandatory() { return fMandatory; }
   void SetMandatory(bool x) { fMandatory = x; } // MIR{refuse}

   bool GetIsOverlay() { return fIsOverlay; }
   void SetIsOverlay(bool x) { fIsOverlay = x; }

   void AddCommand(const std::string &name, const std::string &icon, const REveElement *element, const std::string &action);
   bool HasCommand(ElementId_t element_id, const std::string &action) const;
};

/******************************************************************************/
// REveSceneList
// List of Scenes providing common operations on REveScene collections.
/******************************************************************************/

class REveSceneList : public REveElement
{
private:
   REveSceneList(const REveSceneList &) = delete;
   REveSceneList &operator=(const REveSceneList &) = delete;

   std::vector<ElementId_t> fAddedScenes; ///<! Scenes added in this change cycle, see AnnounceAddedScenes().

protected:
   void OnAddElement(REveElement *el) override;
   void OnRemoveElement(REveElement *el) override;
   void OnRemoveElements() override;

public:
   REveSceneList(const std::string &n = "REveSceneList", const std::string &t = "");
   ~REveSceneList() override {}

   void DestroyScenes();

   void BeginAcceptingChanges();
   void EndAcceptingChanges();
   bool AnyChanges() const;

   std::vector<REveScene *> AnnounceAddedScenes(REveScene *world);
};

} // namespace Experimental
} // namespace ROOT

#endif
