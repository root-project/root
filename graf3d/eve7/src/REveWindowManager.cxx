// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveWindowManager.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/RLogger.hxx>

#include <algorithm>
#include <iterator>
#include <limits>

using namespace ROOT::Experimental;

namespace {

/// A weight that a splitter can use: a finite number above 0, else 1.
float ValidWeight(double w)
{
   if (w > 0 && w <= std::numeric_limits<float>::max()) {
      float f = w;
      if (f > 0)
         return f;
   }
   return 1;
}

/// Packs from `el` up, `el` included: 1 for a layout.
int Depth(REveElement *el)
{
   int d = 0;
   for (; el; el = el->GetMother())
      d += dynamic_cast<REveWindowPack *>(el) != nullptr;
   return d;
}

/// Levels of packs in the subtree of pack `p`, `p` included; 0 for none.
int Height(REveWindowPack *p)
{
   int h = 0;
   if (p)
      for (auto c : p->RefChildren())
         h = std::max(h, Height(static_cast<REveWindowSlot *>(c)->GetPack()));
   return p ? h + 1 : 0;
}

/// The layout that `el` belongs to: the child of the window manager it descends from.
REveWindowPack *LayoutOf(REveElement *el)
{
   while (el && el->GetMother() && !dynamic_cast<REveWindowManager *>(el->GetMother()))
      el = el->GetMother();
   return el && el->GetMother() ? dynamic_cast<REveWindowPack *>(el) : nullptr;
}

/// True if `el` is `anc` or descends from it.
bool IsInside(REveElement *el, REveElement *anc)
{
   for (; el; el = el->GetMother())
      if (el == anc)
         return true;
   return false;
}

/// Calls `f` for every slot under `el`. `f` must not change the tree.
template <class F>
void ForEachSlot(REveElement *el, F f)
{
   for (auto c : el->RefChildren()) {
      if (auto s = dynamic_cast<REveWindowSlot *>(c))
         f(s);
      ForEachSlot(c, f);
   }
}

/// A viewer can be shown if it is in the viewer list.
bool CanShow(REveViewer *v)
{
   return v && v->GetMother() == gEve->GetViewers();
}

} // namespace

/** \class REveWindowSlot
\ingroup REve
Entry of an REveWindowPack. A slot has a weight, its share of the pack, and
one content: empty, a viewer, or a sub-pack, which is the slot's child element.
The slot shows the viewer, it does not own it; viewers stay in the viewer list.
A slot stays in place when its content changes, so its element id stays valid
until the slot is destroyed: with its layout or with the sub-pack it is in, or
by REveWindowManager::RemoveSlot(), as the removed slot or in the collapse of a
sub-pack. The slots of a sub-pack that moves to another slot are copies, with
new ids.
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor, used by REveWindowPack.

REveWindowSlot::REveWindowSlot(float weight) : REveElement("Slot"), fWeight(ValidWeight(weight)) {}

////////////////////////////////////////////////////////////////////////////////
/// The sub-pack shown in this slot, or nullptr.

REveWindowPack *REveWindowSlot::GetPack() const
{
   return fChildren.empty() ? nullptr : static_cast<REveWindowPack *>(fChildren.front());
}

////////////////////////////////////////////////////////////////////////////////
/// Empty the slot without stamping it: drop the viewer, destroy the sub-pack.

void REveWindowSlot::DropContent()
{
   fViewer = nullptr;
   if (auto p = GetPack())
      p->Destroy();
}

////////////////////////////////////////////////////////////////////////////////
/// A copy of this slot and its content with the given weight, not yet in the
/// element tree. A sub-pack is copied.

REveWindowSlot *REveWindowSlot::Copy(float weight) const
{
   auto s = new REveWindowSlot(weight);
   s->fViewer = fViewer;
   if (auto p = GetPack())
      s->AddElement(p->Copy(p->GetName()));
   return s;
}

////////////////////////////////////////////////////////////////////////////////
/// The content changed: forget the swap partner and stamp.

void REveWindowSlot::ContentChanged()
{
   fSwapPartner = 0;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Set the weight, the slot's share of its pack. A weight that is not finite
/// or not above 0 is set as 1. A MIR's weight is clamped into [1e-4, 1e4]:
/// the client compares weights rounded to 1e-4, and the ratio of two weights
/// is at most 1e8.

void REveWindowSlot::SetWeight(float w)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::SetWeight"))
      return;
   w = ValidWeight(w);
   if (w == fWeight)
      return;
   fWeight = w;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Show viewer `v` in this slot, replacing the content; nullptr empties the slot.
/// A viewer is shown once per layout, so another slot of the layout that shows
/// `v` is emptied. The viewer must be in the viewer list.

void REveWindowSlot::SetViewer(REveViewer *v)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::SetViewer"))
      return;
   if (!v) {
      ClearContent();
      return;
   }
   if (!CanShow(v)) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::SetViewer viewer '" << v->GetName() << "' is not in the viewer list";
      return;
   }
   if (v == fViewer)
      return;

   DropContent();
   if (auto layout = LayoutOf(this)) {
      ForEachSlot(layout, [v](REveWindowSlot *s) {
         if (s->fViewer == v) {
            s->fViewer = nullptr;
            s->ContentChanged();
         }
      });
   }
   fViewer = v;
   ContentChanged();
}

////////////////////////////////////////////////////////////////////////////////
/// Show the viewer with element id `id`, see SetViewer(); 0 empties the slot.

void REveWindowSlot::SetViewerById(unsigned int id)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::SetViewerById"))
      return;
   if (id == 0) {
      ClearContent();
      return;
   }
   auto v = dynamic_cast<REveViewer *>(gEve->FindElementById(id));
   if (!v) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::SetViewerById no viewer with id " << id;
      return;
   }
   SetViewer(v);
}

////////////////////////////////////////////////////////////////////////////////
/// Empty the slot. A sub-pack is destroyed, a viewer stays in the viewer list.

void REveWindowSlot::ClearContent()
{
   if (REveWindowManager::EditRefused("REveWindowSlot::ClearContent"))
      return;
   if (IsEmpty())
      return;
   DropContent();
   ContentChanged();
}

////////////////////////////////////////////////////////////////////////////////
/// Split the slot: a new sub-pack becomes its content. The slot's content
/// moves into the sub-pack's first slot, and an empty second slot is added.
/// A sub-pack in the slot is copied there, with new element ids. Returns the
/// new sub-pack, or nullptr when refused, as when packs would be nested deeper
/// than REveWindowManager::kMaxDepth.

REveWindowPack *REveWindowSlot::MakePack(bool vertical)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::MakePack"))
      return nullptr;
   return Split(vertical, false);
}

////////////////////////////////////////////////////////////////////////////////
/// MakePack(), with the slot's content in the second slot of the sub-pack
/// when `contentSecond`.

REveWindowPack *REveWindowSlot::Split(bool vertical, bool contentSecond)
{
   auto pack = dynamic_cast<REveWindowPack *>(GetMother());
   if (!pack) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::Split the slot is not in a pack";
      return nullptr;
   }
   auto old = GetPack();
   if (Depth(pack) + 1 + Height(old) > REveWindowManager::kMaxDepth) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::Split packs would be nested deeper than "
                              << REveWindowManager::kMaxDepth;
      return nullptr;
   }

   auto sub = new REveWindowPack("Pack", vertical);
   auto first = sub->AddSlot(1), second = sub->AddSlot(1);
   auto dest = contentSecond ? second : first;
   dest->fViewer = fViewer;
   if (old)
      dest->AddElement(old->Copy(old->GetName()));
   DropContent();
   AddElement(sub);
   ContentChanged();
   return sub;
}

////////////////////////////////////////////////////////////////////////////////
/// Exchange the contents of this slot and the slot with element id `slotId`.
/// Both slots must be in the same layout, and neither inside the other's
/// sub-pack. Both slots are stamped with kCBSwap and name each other in their
/// core JSON, so that the clients move the existing views. A sub-pack is
/// copied into the other slot, with new element ids.

void REveWindowSlot::SwapContentWith(unsigned int slotId)
{
   static const char *eh = "REveWindowSlot::SwapContentWith ";

   if (REveWindowManager::EditRefused("REveWindowSlot::SwapContentWith"))
      return;
   auto other = dynamic_cast<REveWindowSlot *>(gEve->FindElementById(slotId));
   if (!other) {
      R__LOG_ERROR(REveLog()) << eh << "no slot with id " << slotId;
      return;
   }
   if (other == this)
      return;
   auto layout = LayoutOf(this);
   if (!layout || layout != LayoutOf(other)) {
      R__LOG_ERROR(REveLog()) << eh << "the slots are not in the same layout";
      return;
   }
   if (IsInside(other, this) || IsInside(this, other)) {
      R__LOG_ERROR(REveLog()) << eh << "one slot is inside the other";
      return;
   }
   auto mine = GetPack(), theirs = other->GetPack();
   if (Depth(this) + Height(theirs) > REveWindowManager::kMaxDepth ||
       Depth(other) + Height(mine) > REveWindowManager::kMaxDepth) {
      R__LOG_ERROR(REveLog()) << eh << "packs would be nested deeper than " << REveWindowManager::kMaxDepth;
      return;
   }

   auto my_viewer = fViewer, their_viewer = other->fViewer;
   auto my_copy = mine ? mine->Copy(mine->GetName()) : nullptr;
   auto their_copy = theirs ? theirs->Copy(theirs->GetName()) : nullptr;
   DropContent();
   other->DropContent();
   fViewer = their_viewer;
   other->fViewer = my_viewer;
   if (their_copy)
      AddElement(their_copy);
   if (my_copy)
      other->AddElement(my_copy);

   fSwapPartner = other->GetElementId();
   other->fSwapPartner = GetElementId();
   AddStamp(kCBSwap | kCBCoreJson);
   other->AddStamp(kCBSwap | kCBCoreJson);
}

////////////////////////////////////////////////////////////////////////////////
/// Show the viewer with element id `viewerId` beside this slot, before it (left
/// or top) or after it. When the slot's pack has the orientation `vertical`, a
/// new slot is inserted next to this one and the two share this slot's weight;
/// otherwise this slot is split, see MakePack(). The slot that showed the
/// viewer in this layout is emptied and stays.

void REveWindowSlot::Dock(unsigned int viewerId, bool vertical, bool before)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::Dock"))
      return;
   auto v = dynamic_cast<REveViewer *>(gEve->FindElementById(viewerId));
   auto pack = dynamic_cast<REveWindowPack *>(GetMother());
   if (!CanShow(v) || !pack) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::Dock no viewer with id " << viewerId
                              << " in the viewer list, or the slot is not in a pack";
      return;
   }
   REveWindowSlot *dest;
   if (pack->fVertical == vertical) {
      fWeight /= 2;
      StampCoreJson();
      dest = new REveWindowSlot(fWeight);
      auto next = std::next(std::find(pack->RefChildren().begin(), pack->RefChildren().end(), this));
      pack->InsertElement(dest, before ? this : (next == pack->RefChildren().end() ? nullptr : *next));
   } else {
      auto sub = Split(vertical, before);
      if (!sub)
         return;
      dest = sub->GetSlot(before ? 0 : 1);
   }
   dest->SetViewer(v);
}

////////////////////////////////////////////////////////////////////////////////
/// Make a viewer with the view creator named `creator`, see
/// REveWindowManager::AddViewCreator(), and show it in this slot. The viewer
/// goes into the viewer list unless the creator put it there. When another
/// viewer has its name, a number is appended.

void REveWindowSlot::NewView(const char *creator)
{
   if (REveWindowManager::EditRefused("REveWindowSlot::NewView"))
      return;
   auto &creators = gEve->GetWindowManager()->fViewCreators;
   auto c = creators.find(creator ? creator : "");
   REveViewer *v = c != creators.end() ? c->second() : nullptr;
   if (!v) {
      R__LOG_ERROR(REveLog()) << "REveWindowSlot::NewView no view creator '" << (creator ? creator : "")
                              << "', or it made no viewer";
      return;
   }
   auto viewers = gEve->GetViewers();
   if (!v->GetMother())
      viewers->AddElement(v);
   const std::string name = v->GetName();
   for (int i = 2; v->GetMother() == viewers && viewers->FindChild(v->GetName()) != v; ++i)
      v->SetName(name + " " + std::to_string(i));
   SetViewer(v);
}

////////////////////////////////////////////////////////////////////////////////
/// A slot takes one sub-pack, when it shows nothing.

Bool_t REveWindowSlot::AcceptElement(REveElement *el)
{
   return dynamic_cast<REveWindowPack *>(el) && IsEmpty() && REveElement::AcceptElement(el);
}

////////////////////////////////////////////////////////////////////////////////
/// Write the weight, the shown viewer's id (0 for none), and the swap partner.
/// Virtual from REveElement.

Int_t REveWindowSlot::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   j["fWeight"] = fWeight;
   j["fViewerId"] = fViewer ? fViewer->GetElementId() : 0u;
   j["fSwapPartner"] = fSwapPartner;
   return REveElement::WriteCoreJson(j, rnr_offset);
}

/** \class REveWindowPack
\ingroup REve
Slots, REveWindowSlot children, arranged side by side or, when vertical, one
above the other. A pack is either a layout, a child of REveWindowManager, or
the content of a slot.
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor, used by REveWindowManager and REveWindowSlot.

REveWindowPack::REveWindowPack(const std::string &name, bool vertical) : REveElement(name), fVertical(vertical) {}

////////////////////////////////////////////////////////////////////////////////
/// Append an empty slot.

REveWindowSlot *REveWindowPack::AddSlot(float weight)
{
   auto s = new REveWindowSlot(weight);
   AddElement(s);
   return s;
}

////////////////////////////////////////////////////////////////////////////////
/// Slot `i`, or nullptr.

REveWindowSlot *REveWindowPack::GetSlot(int i) const
{
   if (i < 0 || i >= NumChildren())
      return nullptr;
   return static_cast<REveWindowSlot *>(*std::next(fChildren.begin(), i));
}

////////////////////////////////////////////////////////////////////////////////
/// A copy of this pack and its subtree, named `name`, not yet in the element tree.

REveWindowPack *REveWindowPack::Copy(const std::string &name) const
{
   auto p = new REveWindowPack(name, fVertical);
   for (auto c : fChildren) {
      auto s = static_cast<REveWindowSlot *>(c);
      p->AddElement(s->Copy(s->fWeight));
   }
   return p;
}

////////////////////////////////////////////////////////////////////////////////
/// Arrange the slots one above the other, or side by side.

void REveWindowPack::SetVertical(bool v)
{
   if (REveWindowManager::EditRefused("REveWindowPack::SetVertical"))
      return;
   if (v == fVertical)
      return;
   fVertical = v;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Append an empty slot with the given weight. A MIR's weight is clamped as
/// in REveWindowSlot::SetWeight().

REveWindowSlot *REveWindowPack::NewSlot(float weight)
{
   if (REveWindowManager::EditRefused("REveWindowPack::NewSlot"))
      return nullptr;
   return AddSlot(weight);
}

////////////////////////////////////////////////////////////////////////////////
/// A pack takes slots only.

Bool_t REveWindowPack::AcceptElement(REveElement *el)
{
   return dynamic_cast<REveWindowSlot *>(el) && REveElement::AcceptElement(el);
}

////////////////////////////////////////////////////////////////////////////////
/// Write the orientation. Virtual from REveElement.

Int_t REveWindowPack::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   j["fVertical"] = fVertical;
   return REveElement::WriteCoreJson(j, rnr_offset);
}

/** \class REveWindowManager
\ingroup REve
Layouts of the viewers in the main area of the web client, to the right of the
summary view. Each child is a layout, a named REveWindowPack; one of them is the
default. The layouts are shared by all clients, a client chooses which one it
shows. The client finds the window manager among the world's children by class.

Clients edit a layout with the operations of REveWindowPack and REveWindowSlot,
which they call as MIRs. In restricted public mode, see
REveManager::SetHttpPublic(), the edits that come as MIRs are refused.

The program registers named view creators, AddViewCreator(); a client makes a
new viewer with one of them in a slot, REveWindowSlot::NewView().

Example:
~~~ {.cpp}
   auto wm = eveMng->GetWindowManager();
   auto layout = wm->NewLayout("3D and projections"); // slots side by side
   layout->NewSlot(2)->SetViewer(view3D);
   auto column = layout->NewSlot(1)->MakePack(true);  // slots one above the other
   column->GetSlot(0)->SetViewer(rphiView);
   column->GetSlot(1)->SetViewer(rhoZView);
~~~
*/

////////////////////////////////////////////////////////////////////////////////
/// Constructor.

REveWindowManager::REveWindowManager(const std::string &n, const std::string &t) : REveElement(n, t) {}

////////////////////////////////////////////////////////////////////////////////
/// Destructor.

REveWindowManager::~REveWindowManager() {}

////////////////////////////////////////////////////////////////////////////////
/// Returns true, and logs, when an edit named `what` comes from a client in
/// restricted public mode. Calls from the program are not refused.

bool REveWindowManager::EditRefused(const char *what)
{
   if (!stlMirAlpha || !gEve || !gEve->GetHttpPublic())
      return false;
   R__LOG_INFO(REveLog()) << what << " is not allowed in restricted public mode";
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Append `layout`; the first one becomes the default.

REveWindowPack *REveWindowManager::AddLayout(REveWindowPack *layout)
{
   AddElement(layout);
   if (!fDefaultLayout) {
      fDefaultLayout = layout;
      StampCoreJson();
   }
   return layout;
}

////////////////////////////////////////////////////////////////////////////////
/// The layout named `name`, or nullptr.

REveWindowPack *REveWindowManager::GetLayout(const std::string &name) const
{
   for (auto c : fChildren)
      if (c->GetName() == name)
         return static_cast<REveWindowPack *>(c);
   return nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Make `layout`, a child of this window manager, the default layout.

void REveWindowManager::SetDefaultLayout(REveWindowPack *layout)
{
   if (EditRefused("REveWindowManager::SetDefaultLayout"))
      return;
   if (!layout || layout->GetMother() != this) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::SetDefaultLayout not a layout of this window manager";
      return;
   }
   if (layout == fDefaultLayout)
      return;
   fDefaultLayout = layout;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Append an empty layout named `name`, which must be new. Slots arranged
/// side by side. Returns nullptr when refused.

REveWindowPack *REveWindowManager::NewLayout(const char *name)
{
   if (EditRefused("REveWindowManager::NewLayout"))
      return nullptr;
   if (!name || !*name || GetLayout(name)) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::NewLayout the name '" << (name ? name : "")
                              << "' is empty or taken";
      return nullptr;
   }
   return AddLayout(new REveWindowPack(name, false));
}

////////////////////////////////////////////////////////////////////////////////
/// Append a copy of the layout with element id `packId`, named `name`, which
/// must be new. Returns the copy, or nullptr when refused.

REveWindowPack *REveWindowManager::DuplicateLayout(unsigned int packId, const char *name)
{
   if (EditRefused("REveWindowManager::DuplicateLayout"))
      return nullptr;
   auto src = dynamic_cast<REveWindowPack *>(gEve->FindElementById(packId));
   if (!src || src->GetMother() != this) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::DuplicateLayout no layout with id " << packId;
      return nullptr;
   }
   if (!name || !*name || GetLayout(name)) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::DuplicateLayout the name '" << (name ? name : "")
                              << "' is empty or taken";
      return nullptr;
   }

   return AddLayout(src->Copy(name));
}

////////////////////////////////////////////////////////////////////////////////
/// Destroy the layout with element id `packId`.

void REveWindowManager::RemoveLayout(unsigned int packId)
{
   if (EditRefused("REveWindowManager::RemoveLayout"))
      return;
   auto layout = dynamic_cast<REveWindowPack *>(gEve->FindElementById(packId));
   if (!layout || layout->GetMother() != this) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::RemoveLayout no layout with id " << packId;
      return;
   }
   layout->Destroy();
}

////////////////////////////////////////////////////////////////////////////////
/// Destroy the slot with element id `slotId` and its content; a viewer stays in
/// the viewer list. A sub-pack left with one slot goes, and that slot's content
/// moves up into the slot that held the sub-pack. When that content is a pack
/// with the orientation of the holder's pack, its slots replace the holder,
/// their weights scaled to the holder's weight. The last slot of a layout is
/// not removed.

void REveWindowManager::RemoveSlot(unsigned int slotId)
{
   if (EditRefused("REveWindowManager::RemoveSlot"))
      return;
   auto slot = dynamic_cast<REveWindowSlot *>(gEve->FindElementById(slotId));
   auto pack = slot ? dynamic_cast<REveWindowPack *>(slot->GetMother()) : nullptr;
   if (!pack || !IsInside(pack, this) || pack->NumChildren() < 2) {
      R__LOG_ERROR(REveLog()) << "REveWindowManager::RemoveSlot no slot with id " << slotId
                              << " in a layout, or the only slot of its pack";
      return;
   }
   auto holder = dynamic_cast<REveWindowSlot *>(pack->GetMother());
   if (!holder || pack->NumChildren() > 2) {
      slot->Destroy();
      return;
   }
   auto rest = static_cast<REveWindowSlot *>(pack->FirstChild() == slot ? pack->LastChild() : pack->FirstChild());
   auto rp = rest->GetPack();
   auto outer = dynamic_cast<REveWindowPack *>(holder->GetMother());
   if (rp && outer && rp->fVertical == outer->fVertical) {
      // The sub-pack's slots take the place of the holder, sharing its weight.
      float sum = 0;
      for (auto c : rp->RefChildren())
         sum += static_cast<REveWindowSlot *>(c)->fWeight;
      for (auto c : rp->RefChildren()) {
         auto s = static_cast<REveWindowSlot *>(c);
         outer->InsertElement(s->Copy(s->fWeight * holder->fWeight / sum), holder);
      }
      holder->Destroy();
      return;
   }
   auto viewer = rest->fViewer;
   auto sub = rp ? rp->Copy(rp->GetName()) : nullptr;
   holder->DropContent(); // destroys the pack
   holder->fViewer = viewer;
   if (sub)
      holder->AddElement(sub);
   holder->ContentChanged();
}

////////////////////////////////////////////////////////////////////////////////
/// Empty the slots that show viewer `v`. Called from the viewer's destructor.

void REveWindowManager::RemoveViewer(REveViewer *v)
{
   ForEachSlot(this, [v](REveWindowSlot *s) {
      if (s->fViewer == v) {
         s->fViewer = nullptr;
         s->ContentChanged();
      }
   });
}

////////////////////////////////////////////////////////////////////////////////
/// Register `creator` under `name`, replacing a creator of that name. The
/// creator makes a viewer with its scenes; clients list the names, sorted, and
/// call one with REveWindowSlot::NewView().

void REveWindowManager::AddViewCreator(const std::string &name, std::function<REveViewer *()> creator)
{
   fViewCreators[name] = std::move(creator);
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// The window manager takes layouts, packs, only.

Bool_t REveWindowManager::AcceptElement(REveElement *el)
{
   return dynamic_cast<REveWindowPack *>(el) && REveElement::AcceptElement(el);
}

////////////////////////////////////////////////////////////////////////////////
/// The first remaining layout becomes the default when the default goes.

void REveWindowManager::OnRemoveElement(REveElement *el)
{
   if (el != fDefaultLayout)
      return;
   fDefaultLayout = nullptr;
   for (auto c : fChildren) {
      if (c != el) {
         fDefaultLayout = static_cast<REveWindowPack *>(c);
         break;
      }
   }
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// No default layout without layouts.

void REveWindowManager::OnRemoveElements()
{
   fDefaultLayout = nullptr;
   StampCoreJson();
}

////////////////////////////////////////////////////////////////////////////////
/// Write the element id of the default layout, 0 for none, and the names of
/// the view creators. Virtual from REveElement.

Int_t REveWindowManager::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   j["fDefaultLayoutId"] = fDefaultLayout ? fDefaultLayout->GetElementId() : 0u;
   std::vector<std::string> names;
   for (auto &nc : fViewCreators)
      names.push_back(nc.first);
   j["fViewCreators"] = names;
   return REveElement::WriteCoreJson(j, rnr_offset);
}
