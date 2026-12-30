sap.ui.define([], function() {

   "use strict";

   /** The window layout of one browser, without controls: the layout tree built from the elements of
    *  REveWindowManager, its key, the drag-and-drop edits with the slot operation each one sends, and the choice
    *  of the layout with the viewers it needs.
    *  A layout tree is { Vertical, Items: [{ SlotId, Weight, ViewerId or Pack }] }; an item without ViewerId and
    *  Pack is an empty slot. */
   class EveWindowLayout {

      /** choice - name of the layout shown in this browser, null for the default layout of the server */
      constructor(mgr, choice)
      {
         this.mgr = mgr;
         this.choice = choice;
         this.shown = null;      // tree shown in this browser
         this.viewersKey = null; // shown layout and its viewers at the last subscriptions()
      }

      /** Element of the chosen layout, else of the default layout, or null */
      shownElement()
      {
         let wm = this.mgr.FindWindowManager();
         if (!wm || !wm.childs) return null;
         return wm.childs.find(l => l.fName === this.choice) ||
                wm.childs.find(l => l.fElementId == wm.fDefaultLayoutId) || null;
      }

      /** Tree of a pack element, items in the order of the slot elements */
      static packModel(pack)
      {
         return { Vertical: !!pack.fVertical, Items: (pack.childs || []).map(s => {
            let it = { SlotId: s.fElementId, Weight: s.fWeight };
            if (s.childs?.length) it.Pack = EveWindowLayout.packModel(s.childs[0]);
            else if (s.fViewerId) it.ViewerId = s.fViewerId;
            return it;
         }) };
      }

      /** Calls func(item, pack, index) for every item that shows a viewer */
      static forEachLeaf(pack, func)
      {
         pack.Items.forEach((it, i) => it.Pack ? EveWindowLayout.forEachLeaf(it.Pack, func) : (it.ViewerId && func(it, pack, i)));
      }

      /** The item showing viewer `id` as { item, pack, index }, or null */
      static findLeaf(layout, id)
      {
         let res = null;
         EveWindowLayout.forEachLeaf(layout, (item, pack, index) => { if (item.ViewerId == id) res = { item, pack, index }; });
         return res;
      }

      /** The item of slot `slotId`, or null */
      static findSlot(pack, slotId)
      {
         for (let it of pack.Items) {
            let res = (it.SlotId == slotId) ? it : (it.Pack && EveWindowLayout.findSlot(it.Pack, slotId));
            if (res) return res;
         }
         return null;
      }

      /** Key to compare trees; weights are rounded, the server keeps them as float */
      static key(layout, weights = true)
      {
         let w = it => weights ? ":" + Math.round((it.Weight > 0 ? it.Weight : 1) * 1e4) : "";
         let key = p => (p.Vertical ? "V(" : "H(") +
                        p.Items.map(it => (it.Pack ? key(it.Pack) : (it.ViewerId || "-")) + w(it)).join(",") + ")";
         return key(layout);
      }

      /** A viewer is shown when it is switched on and subscribed, its view exists, the shown layout has it and it
       *  is not in a separate window */
      static isShown(viewer)
      {
         return viewer && viewer.subscribed && viewer.ca && viewer.fRnrSelf && !viewer.undocked && !viewer.layoutOff;
      }

      /** Tree of the shown layout with the other shown viewers appended. Without slots, the first viewer is on the
       *  left and the rest are stacked vertically on the right. */
      effective()
      {
         let el = this.shownElement();
         let layout = el ? EveWindowLayout.packModel(el) : { Vertical: false, Items: [] };
         let placed = new Set();
         EveWindowLayout.forEachLeaf(layout, it => placed.add(it.ViewerId));

         let rest = this.mgr.FindViewers().filter(v => EveWindowLayout.isShown(v) && !placed.has(v.fElementId))
                                          .map(v => ({ Weight: 1, ViewerId: v.fElementId }));
         if (!layout.Items.length) {
            layout.Items = rest.slice(0, 1);
            if (rest.length > 1)
               layout.Items.push({ Weight: 0.5, Pack: { Vertical: true, Items: rest.slice(1) } });
         } else {
            layout.Items.push(...rest);
         }
         return layout;
      }

      //==============================================================================
      // Drag-and-drop edits. Each edits a copy of the shown tree and returns { layout, slotId, call }: the new tree
      // and the operation to send to slot `slotId`, which is empty when the edit has no slot to send to. null:
      // nothing to do.
      //==============================================================================

      copyShown()
      {
         return JSON.parse(JSON.stringify(this.shown));
      }

      /** Remove viewer `id` from `layout`: its slot is emptied, an appended viewer goes */
      static takeViewer(layout, id)
      {
         let src = EveWindowLayout.findLeaf(layout, id);
         if (src?.item.SlotId) delete src.item.ViewerId; // a viewer is shown once per layout
         else if (src) src.pack.Items.splice(src.index, 1);
      }

      /** Drop of viewer `id1` on the centre of viewer `id2`: the two exchange places, `exchange` names them */
      swap(id1, id2)
      {
         let layout = this.copyShown();
         let l1 = EveWindowLayout.findLeaf(layout, id1), l2 = EveWindowLayout.findLeaf(layout, id2);
         if (!l1 || !l2) return null;
         l1.item.ViewerId = id2;
         l2.item.ViewerId = id1;
         let both = l1.item.SlotId && l2.item.SlotId;
         return { layout, slotId: both && l1.item.SlotId, call: both && `SwapContentWith(${l2.item.SlotId})`,
                  exchange: [id1, id2] };
      }

      /** Drop of viewer `id` at the edge of viewer `targetId`, side is "left", "right", "top" or "bottom".
       *  Along the pack's direction a new slot next to the target takes half of its weight, across it the target
       *  is split; REveWindowSlot::Dock() does the same. */
      dock(id, targetId, side)
      {
         let layout = this.copyShown();
         EveWindowLayout.takeViewer(layout, id);
         let tgt = EveWindowLayout.findLeaf(layout, targetId);
         if (!tgt) return null;

         let vertical = (side == "top" || side == "bottom"), before = (side == "left" || side == "top");
         let it = tgt.item, added = { Weight: 1, ViewerId: id };
         if (!!tgt.pack.Vertical == vertical) {
            added.Weight = it.Weight /= 2;
            tgt.pack.Items.splice(before ? tgt.index : tgt.index + 1, 0, added);
         } else {
            let items = before ? [added, { Weight: 1, ViewerId: targetId }] : [{ Weight: 1, ViewerId: targetId }, added];
            delete it.ViewerId;
            it.Pack = { Vertical: vertical, Items: items };
         }
         return { layout, slotId: it.SlotId, call: `Dock(${id}, ${vertical}, ${before})` };
      }

      /** Drop of viewer `id` on the empty slot `slotId`: the viewer moves there, its old slot stays empty */
      move(id, slotId)
      {
         let layout = this.copyShown();
         EveWindowLayout.takeViewer(layout, id);
         let it = EveWindowLayout.findSlot(layout, slotId);
         if (!it) return null;
         it.ViewerId = id;
         return { layout, slotId, call: `SetViewerById(${id})` };
      }

      /** Divider moved: the weights of the items `idx` of the pack at `path` follow the relative `sizes`.
       *  Returns the items whose share changed. */
      resize(path, idx, sizes)
      {
         let pack = path.reduce((p, i) => p.Items[i].Pack, this.shown);
         let items = idx.map(i => pack.Items[i]);
         let wsum = items.reduce((a, it) => a + it.Weight, 0), ssum = sizes.reduce((a, s) => a + s, 0);
         let changed = items.filter((it, i) => Math.abs(it.Weight / wsum - sizes[i] / ssum) >= 0.001);
         if (changed.length)
            items.forEach((it, i) => it.Weight = Number((wsum * sizes[i] / ssum).toPrecision(5)));
         return changed;
      }

      /** Slot pairs that exchanged contents (kCBSwap) as pairs of viewer ids, when exchanging them in the shown
       *  tree gives the tree with `key`; else null */
      swapPairs(swaps, key)
      {
         let old = this.copyShown(), done = new Set(), pairs = [];
         for (let [a, b] of swaps) {
            if (done.has(a) || done.has(b)) continue; // both slots of a swap report it
            done.add(a).add(b);
            let sa = EveWindowLayout.findSlot(old, a), sb = EveWindowLayout.findSlot(old, b);
            if (!sa?.ViewerId || !sb?.ViewerId) return null;
            pairs.push([sa.ViewerId, sb.ViewerId]);
            [sa.ViewerId, sb.ViewerId] = [sb.ViewerId, sa.ViewerId];
         }
         return EveWindowLayout.key(old) === key ? pairs : null;
      }

      //==============================================================================
      // Viewers of the shown layout, per browser
      //==============================================================================

      static viewerScenes(viewer)
      {
         return (viewer.childs || []).map(si => si.fSceneId);
      }

      /** Viewers to connect and to disconnect for the shown layout, as { connect, disconnect }; null when the
       *  layout and its viewers are as at the last call. Marks the viewers outside the layout with layoutOff.
       *  A viewer outside stays connected when a viewer of the layout needs its scenes. A layout that shows no
       *  viewer connects the mandatory viewers. */
      subscriptions()
      {
         let el = this.shownElement(), viewers = this.mgr.FindViewers() || [];
         let wanted = new Set();
         if (el) EveWindowLayout.forEachLeaf(EveWindowLayout.packModel(el), it => wanted.add(it.ViewerId));
         if (!wanted.size) viewers.forEach(v => { if (v.Mandatory) wanted.add(v.fElementId); });
         let key = (el ? el.fElementId : 0) + ":" + [...wanted].sort().join(",");
         if (key === this.viewersKey) return null;
         this.viewersKey = key;

         let needed = new Set(), res = { connect: [], disconnect: [] };
         viewers.forEach(v => { if (wanted.has(v.fElementId)) EveWindowLayout.viewerScenes(v).forEach(s => needed.add(s)); });
         viewers.forEach(v => {
            if (wanted.has(v.fElementId)) {
               delete v.layoutOff;
               if (!v.subscribed) res.connect.push(v);
            } else {
               v.layoutOff = true;
               if (v.subscribed && !EveWindowLayout.viewerScenes(v).some(s => needed.has(s))) res.disconnect.push(v);
            }
         });
         return res;
      }
   }

   return EveWindowLayout;
});
