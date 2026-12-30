// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveWindowManager
#define ROOT7_REveWindowManager

#include <ROOT/REveElement.hxx>

#include <functional>
#include <map>
#include <string>

namespace ROOT {
namespace Experimental {

class REveViewer;
class REveWindowPack;

////////////////////////////////////////////////////////////////////////////////
/// REveWindowSlot
/// Entry of a pack: a weight and one content, empty, a viewer or a sub-pack.
////////////////////////////////////////////////////////////////////////////////

class REveWindowSlot : public REveElement {
   friend class REveWindowPack;
   friend class REveWindowManager;

private:
   float fWeight{1};
   REveViewer *fViewer{nullptr}; ///<! Shown, not owned; REveWindowManager::RemoveViewer() clears it.
   ElementId_t fSwapPartner{0};  ///<! Slot of the last SwapContentWith(), until the content changes again.

   REveWindowSlot(float weight);

   void DropContent();
   void ContentChanged();
   REveWindowSlot *Copy(float weight) const;
   REveWindowPack *Split(bool vertical, bool contentSecond);

public:
   float GetWeight() const { return fWeight; }
   REveViewer *GetViewer() const { return fViewer; }
   REveWindowPack *GetPack() const;
   bool IsEmpty() const { return !fViewer && !HasChildren(); }

   void SetWeight(float w); // MIR{range=1e-4:1e4}
   void SetViewer(REveViewer *v);
   void SetViewerById(unsigned int id);
   void ClearContent();                                          // MIR{}
   REveWindowPack *MakePack(bool vertical);                      // MIR{}
   void SwapContentWith(unsigned int slotId);                    // MIR{}
   void Dock(unsigned int viewerId, bool vertical, bool before); // MIR{}
   void NewView(const char *creator);                            // MIR{}

   Bool_t AcceptElement(REveElement *el) override;
   Int_t WriteCoreJson(REveJson &j, Int_t rnr_offset) override;
};

////////////////////////////////////////////////////////////////////////////////
/// REveWindowPack
/// Slots arranged side by side or one above the other.
////////////////////////////////////////////////////////////////////////////////

class REveWindowPack : public REveElement {
   friend class REveWindowSlot;
   friend class REveWindowManager;

private:
   bool fVertical{false};

   REveWindowPack(const std::string &name, bool vertical);

   REveWindowSlot *AddSlot(float weight);
   REveWindowPack *Copy(const std::string &name) const;

public:
   bool IsVertical() const { return fVertical; }
   REveWindowSlot *GetSlot(int i) const;

   void SetVertical(bool v);
   REveWindowSlot *NewSlot(float weight = 1); // MIR{range=1e-4:1e4}

   Bool_t AcceptElement(REveElement *el) override;
   Int_t WriteCoreJson(REveJson &j, Int_t rnr_offset) override;
};

////////////////////////////////////////////////////////////////////////////////
/// REveWindowManager
/// Named layouts of the viewers in the main area of the web client.
////////////////////////////////////////////////////////////////////////////////

class REveWindowManager : public REveElement {
   friend class REveWindowSlot;
   friend class REveWindowPack;

private:
   REveWindowManager(const REveWindowManager &) = delete;
   REveWindowManager &operator=(const REveWindowManager &) = delete;

   REveWindowPack *fDefaultLayout{nullptr};                            ///<!
   std::map<std::string, std::function<REveViewer *()>> fViewCreators; ///<!

   static bool EditRefused(const char *what);
   REveWindowPack *AddLayout(REveWindowPack *layout);

protected:
   void OnRemoveElement(REveElement *el) override;
   void OnRemoveElements() override;

public:
   /// Packs nested deeper are refused; a layout is at depth 1.
   static constexpr int kMaxDepth = 16;

   REveWindowManager(const std::string &n = "WindowManager", const std::string &t = "");
   ~REveWindowManager() override;

   REveWindowPack *GetLayout(const std::string &name) const;
   REveWindowPack *GetDefaultLayout() const { return fDefaultLayout; }
   void SetDefaultLayout(REveWindowPack *layout);

   REveWindowPack *NewLayout(const char *name);                            // MIR{}
   REveWindowPack *DuplicateLayout(unsigned int packId, const char *name); // MIR{}
   void RemoveLayout(unsigned int packId);                                 // MIR{}
   void RemoveSlot(unsigned int slotId);                                   // MIR{}

   void RemoveViewer(REveViewer *v);
   void AddViewCreator(const std::string &name, std::function<REveViewer *()> creator);

   Bool_t AcceptElement(REveElement *el) override;
   Int_t WriteCoreJson(REveJson &j, Int_t rnr_offset) override;
};

} // namespace Experimental
} // namespace ROOT

#endif
