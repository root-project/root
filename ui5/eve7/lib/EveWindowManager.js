sap.ui.define(['sap/ui/layout/Splitter',
               'sap/ui/layout/SplitterLayoutData',
               'sap/m/Button',
               'sap/m/Menu',
               'sap/m/MenuItem',
               'sap/m/VBox',
               'sap/m/MessageToast',
               'rootui5/eve7/lib/EveWindowLayout'
], function(Splitter, SplitterLayoutData, mButton, mMenu, mMenuItem, mVBox, MessageToast, EveWindowLayout) {

   "use strict";

   const WL = EveWindowLayout;

   /** The window layout in the main area of the page, right of the summary view: splitters and panes built from
    *  an EveWindowLayout, drag and drop of views, empty-slot panes and the Layouts menu. A scene receiver of the
    *  world scene, where the elements of REveWindowManager are.
    *  main - the Main controller: mgr, primarySplitter, getView(), updateViewMenu() */
   class EveWindowManager {

      constructor(main, choice)
      {
         this.main = main;
         this.mgr = main.mgr;
         this.model = new EveWindowLayout(this.mgr, choice);
         this.splitters = [];  // splitters created for the layout
         this.panes = [];      // panes of the empty slots
         this.swaps = [];      // pairs of slots that exchanged contents in the current change set

         // A splitter of the layout sizes its areas when it is rendered, before the primary splitter gives the
         // layout its width, and corrects them only when the ResizeHandler polls next. A view would be drawn
         // narrow first, so resize the splitters, top first, as soon as the primary splitter has its sizes.
         main.primarySplitter.addEventDelegate({ onAfterRendering: () => this.resizeSplitters() });
      }

      /** Recalculate the sizes of the layout's splitters now, from the top pack down */
      resizeSplitters()
      {
         // buildItem() adds a splitter after the splitters inside it
         for (let i = this.splitters.length - 1; i >= 0; --i)
            this.splitters[i].triggerResize(true);
      }

      //==============================================================================
      // Scene receiver of the world scene: notes changes of the layout elements and applies them at the end of the
      // change set, so that the edits of one operation arrive together
      //==============================================================================

      isLayoutElement(el)
      {
         return el?._typename?.startsWith("ROOT::Experimental::REveWindow");
      }
      elementAdded(em)
      {
         if (this.isLayoutElement(em)) this.dirty = true;
      }
      elementsRemoved(ids)
      {
         if (ids.some(id => this.isLayoutElement(this.mgr.GetElement(id)))) this.dirty = true;
      }
      sceneElementChange(em)
      {
         if (!this.isLayoutElement(this.mgr.GetElement(em.fElementId))) return;
         this.dirty = true;
         if ((em.changeBit & this.mgr.EChangeBits.kCBSwap) && em.fSwapPartner)
            this.swaps.push([em.fElementId, em.fSwapPartner]);
      }
      endChanges()
      {
         if (!this.dirty) return;
         let swaps = this.swaps;
         this.dirty = false;
         this.swaps = [];
         this.update(swaps);
      }

      /** Layout elements changed, or the choice of the layout: show the new state with the least change of views */
      update(swaps = [])
      {
         this.updateLayoutMenu();
         // skip the echoes of all but the last of the weights sent one by one
         let hold = this.hold;
         if (hold && hold.n-- > 0 && Date.now() < hold.until) return;
         delete this.hold;

         this.applySubscriptions();
         let layout = this.model.effective(), key = WL.key(layout);
         if (key === this.shownKey) {
            this.model.shown = layout;
         } else if (WL.key(layout, false) === WL.key(this.model.shown, false)) {
            this.applyWeights(layout);
         } else if (!swaps.length || !this.swapViewsInPlace(swaps, layout, key)) {
            this.rebuild(layout);
         }
      }

      //==============================================================================
      // Splitters and panes
      //==============================================================================

      /** Control for a layout item, null when there is nothing to show.
       *  path - indices of the item's pack from the top of the tree */
      buildItem(item, path)
      {
         if (!item.Pack && !item.ViewerId) return this.emptySlotPane(item.SlotId);
         if (!item.Pack) {
            let viewer = this.mgr.GetElement(item.ViewerId);
            return WL.isShown(viewer) ? viewer.ca : null;
         }

         let parts = [];
         item.Pack.Items.forEach((it, idx) => {
            let ctrl = this.buildItem(it, path.concat(idx));
            if (!(it.Weight > 0)) it.Weight = 1;
            if (ctrl) parts.push({ ctrl, idx, weight: it.Weight });
         });

         if (parts.length == 0) return null;
         // The top pack is a splitter also with one part. A view placed directly in the primary splitter keeps its
         // DOM there, and ui5 inserts the next new splitter before that DOM; rendering the view into the new
         // splitter moves the DOM away first, the insert fails and the page stays blank.
         if (parts.length == 1 && path.length) return parts[0].ctrl;

         let splitter = new Splitter({ orientation: item.Pack.Vertical ? "Vertical" : "Horizontal",
                                       width: "100%", height: "100%" });
         splitter._evePath = path;
         splitter._eveIdx = parts.map(p => p.idx);
         this.setSplitterSizes(splitter, parts.map(p => p.weight), parts.map(p => p.ctrl));
         parts.forEach(p => splitter.addContentArea(p.ctrl));
         splitter.attachResize(evt => this.onSplitterResize(splitter, evt.getParameter("newSizes")));
         this.splitters.push(splitter);
         return splitter;
      }

      /** Sizes of the content areas from the weights, the last area takes the rest */
      setSplitterSizes(splitter, weights, ctrls)
      {
         let sum = weights.reduce((a, w) => a + w, 0);
         ctrls.forEach((c, i) => {
            let size = (i == ctrls.length - 1) ? "auto" : (100 * weights[i] / sum).toFixed(2) + "%";
            let ld = c.getLayoutData();
            if (ld && ld.setSize) ld.setSize(size);
            else c.setLayoutData(new SplitterLayoutData({ resizable: true, size }));
         });
      }

      /** Recreate the splitters right of the summary view, for `layout` or the effective layout. Views are reused. */
      rebuild(layout)
      {
         let primary = this.main.primarySplitter, areas = primary.getContentAreas();
         for (let i = areas.length - 1; i > 0; --i)
            primary.removeContentArea(areas[i]);
         // detach views before destroying splitters
         this.splitters.forEach(s => s.removeAllContentAreas());
         this.splitters.forEach(s => s.destroy());
         this.splitters = [];
         this.panes.forEach(p => p.destroy());
         this.panes = [];

         this.model.shown = layout || this.model.effective();
         this.shownKey = WL.key(this.model.shown);
         let root = this.buildItem({ Pack: this.model.shown }, []);
         if (root) {
            root.setLayoutData(new SplitterLayoutData({ resizable: true, size: "auto" }));
            primary.addContentArea(root);
         }
      }

      /** Only weights changed: resize the content areas of the existing splitters */
      applyWeights(layout)
      {
         this.splitters.forEach(s => {
            let pack = s._evePath.reduce((p, i) => p.Items[i].Pack, layout);
            this.setSplitterSizes(s, s._eveIdx.map(i => pack.Items[i].Weight), s.getContentAreas());
         });
         this.model.shown = layout;
         this.shownKey = WL.key(layout);
      }

      /** Slots exchanged contents, kCBSwap: exchange the views of two viewers in place when that gives the new layout */
      swapViewsInPlace(swaps, layout, key)
      {
         let pairs = this.model.swapPairs(swaps, key);
         if (!pairs || !pairs.every(([a, b]) => this.canExchangeViews(a, b))) return false;
         pairs.forEach(([a, b]) => this.exchangeViews(a, b));
         this.model.shown = layout;
         this.shownKey = key;
         return true;
      }

      canExchangeViews(id1, id2)
      {
         return [id1, id2].every(id => {
            let c = this.mgr.GetElement(id)?.ca, p = c?.getParent();
            return p?.indexOfContentArea && p.indexOfContentArea(c) >= 0;
         });
      }

      /** Exchange the places of the views of two shown viewers; the splitters stay, GL views keep their canvas */
      exchangeViews(id1, id2)
      {
         let c1 = this.mgr.GetElement(id1).ca, c2 = this.mgr.GetElement(id2).ca;
         let p1 = c1.getParent(), p2 = c2.getParent();
         let places = [[p1, p1.indexOfContentArea(c1), c2, c1.getLayoutData()?.getSize()],
                       [p2, p2.indexOfContentArea(c2), c1, c2.getLayoutData()?.getSize()]];
         p1.removeContentArea(c1);
         p2.removeContentArea(c2);
         places.sort((a, b) => a[1] - b[1]);
         for (let [p, i, c, size] of places) {
            c.getLayoutData()?.setSize(size);
            p.insertContentArea(c, i);
         }
      }

      /** Pane of an empty slot: takes a dropped viewer, offers New view with the view creators of the server, listed
       *  when the menu opens, and Close */
      emptySlotPane(slotId)
      {
         let menu = new mMenu();
         let newView = e => {
            menu.destroyItems();
            let names = this.mgr.FindWindowManager()?.fViewCreators || [];
            names.forEach(n => menu.addItem(new mMenuItem({ text: n,
               press: () => this.mgr.SendMIR(`NewView(${JSON.stringify(n)})`, slotId, "ROOT::Experimental::REveWindowSlot") })));
            if (!names.length) menu.addItem(new mMenuItem({ text: "No view creators", enabled: false }));
            menu.openBy(e.getSource());
         };
         let close = () => this.mgr.SendMIR(`RemoveSlot(${slotId})`, this.mgr.FindWindowManager().fElementId,
                                            "ROOT::Experimental::REveWindowManager");
         let pane = new mVBox({ height: "100%", justifyContent: "Center", alignItems: "Center", items: [
            new mButton({ text: "New view", icon: "sap-icon://slim-arrow-down", iconFirst: false, press: newView }),
            new mButton({ text: "Close", press: close }) ], dependents: [ menu ] });
         pane.addStyleClass("eveEmptySlot");
         this.setupDropTarget(pane, () => this.dragViewerId !== undefined && "center", id => this.edit(this.model.move(id, slotId)));
         this.panes.push(pane);
         return pane;
      }

      //==============================================================================
      // Edits
      //==============================================================================

      /** Show an edit of the model at once and send its operation; the server's state replaces a refused edit.
       *  The views of a swap exchange places in the existing splitters. */
      edit(e)
      {
         if (!e) return;
         if (e.exchange && this.canExchangeViews(...e.exchange)) {
            this.exchangeViews(...e.exchange);
            this.model.shown = e.layout;
            this.shownKey = WL.key(e.layout);
         } else {
            this.rebuild(e.layout);
         }
         if (e.slotId) this.mgr.SendMIR(e.call, e.slotId, "ROOT::Experimental::REveWindowSlot");
      }

      /** Divider moved: the weights follow the new sizes. A resize of the whole splitter, e.g. with the browser
       *  window, keeps the proportions and is ignored. */
      onSplitterResize(splitter, sizes)
      {
         if (!sizes || sizes.length != splitter._eveIdx.length || !sizes.every(s => s > 0)) return;
         let changed = this.model.resize(splitter._evePath, splitter._eveIdx, sizes);
         if (!changed.length) return;
         this.shownKey = WL.key(this.model.shown);

         // send once the divider stops moving
         clearTimeout(this.resizeTimer);
         this.resizeTimer = setTimeout(() => {
            let pack = splitter._evePath.reduce((p, i) => p.Items[i].Pack, this.model.shown);
            let items = splitter._eveIdx.map(i => pack.Items[i]);
            // relative sizes, so that later resize of the splitter keeps the proportions
            if (splitter.getContentAreas().length == items.length)
               this.setSplitterSizes(splitter, items.map(it => it.Weight), splitter.getContentAreas());
            let sent = changed.filter(it => it.SlotId);
            sent.forEach(it => this.mgr.SendMIR(`SetWeight(${it.Weight})`, it.SlotId, "ROOT::Experimental::REveWindowSlot"));
            // the server applies the weights one by one, the view waits for the last
            this.hold = { n: sent.length - 1, until: Date.now() + 2000 };
         }, 300);
      }

      //==============================================================================
      // Layout choice and the subscription of viewers, per browser
      //==============================================================================

      /** Connect the viewers of the shown layout and disconnect the others that no shown viewer needs */
      applySubscriptions()
      {
         let s = this.model.subscriptions();
         if (!s) return;
         s.connect.forEach(v => this.connectViewer(v));
         s.disconnect.forEach(v => this.disconnectViewer(v));
         this.main.updateViewMenu();
      }

      connectViewer(viewer)
      {
         viewer.subscribed = true;
         viewer.pendInstance = true; // the view is made when the server stamps the viewer
         this.mgr.SendMIR("ConnectClient()", viewer.fElementId, "ROOT::Experimental::REveViewer");
      }

      /** Unsubscribe viewer and destroy its view. Its scenes stay when another subscribed viewer shows them. */
      disconnectViewer(viewer)
      {
         viewer.subscribed = false;
         if (viewer.ca) {
            viewer.ca.destroy();
            delete viewer.ca;
         }
         let others = new Set();
         this.mgr.FindViewers().forEach(v => {
            if (v !== viewer && v.subscribed) WL.viewerScenes(v).forEach(s => others.add(s));
         });
         let scenes = WL.viewerScenes(viewer);
         if (scenes.some(s => others.has(s))) return;
         // the scene element stays, it belongs to the world scene; its contents come again on ConnectClient()
         scenes.forEach(s => {
            let scene = this.mgr.GetElement(s);
            (scene?.childs || []).forEach(c => this.mgr.recursiveDestroy(c));
            if (scene) scene.childs = [];
         });
         this.mgr.SendMIR("DisconnectClient()", viewer.fElementId, "ROOT::Experimental::REveViewer");
      }

      /** Menu of the layouts: choose one for this browser, duplicate the shown one, remove the shown one */
      updateLayoutMenu()
      {
         let menu = this.main.getView().byId("menuLayoutId"), wm = this.mgr.FindWindowManager();
         if (!menu || !wm) return;
         let shown = this.model.shownElement();
         menu.destroyItems();
         (wm.childs || []).forEach(l => menu.addItem(new mMenuItem({
            text: l.fName + (l.fElementId == wm.fDefaultLayoutId ? " (default)" : ""),
            icon: l === shown ? "sap-icon://accept" : "",
            press: () => this.chooseLayout(l.fName)
         })));
         menu.addItem(new mMenuItem({ text: "Duplicate", startsSection: true, enabled: !!shown,
                                      press: () => this.duplicateLayout(shown) }));
         menu.addItem(new mMenuItem({ text: "Remove", enabled: !!shown,
                                      press: () => this.mgr.SendMIR(`RemoveLayout(${shown.fElementId})`, wm.fElementId,
                                                                    "ROOT::Experimental::REveWindowManager") }));
      }

      /** Show layout `name` in this browser; the URL keeps the choice for a reload */
      chooseLayout(name)
      {
         this.model.choice = name;
         let u = new URL(window.location.href);
         u.searchParams.set("Layout", name);
         window.history.replaceState(window.history.state, "", u.href);
         this.update();
      }

      /** Copy the shown layout under a new name and show the copy, for a private arrangement */
      duplicateLayout(layout)
      {
         let wm = this.mgr.FindWindowManager(), names = new Set((wm.childs || []).map(l => l.fName));
         let name = layout.fName + " copy";
         for (let n = 2; names.has(name); ++n)
            name = layout.fName + " copy " + n;
         this.model.choice = name; // shown when it arrives
         // the stringify quotes the name as a string literal, escaping backslashes and quotes
         this.mgr.SendMIR(`DuplicateLayout(${layout.fElementId}, ${JSON.stringify(name)})`, wm.fElementId,
                          "ROOT::Experimental::REveWindowManager");
      }

      //==============================================================================
      // Drag and drop of viewers, the toolbar of the view is the drag handle
      //==============================================================================

      setupViewDragAndDrop(view, viewer)
      {
         let tbar = view.byId("tbar");
         if (!tbar) return;
         tbar.addStyleClass("eveViewDragHandle");
         tbar.setTooltip("Drag to another view: center to swap, edge to dock\nDrag to an empty slot: move\nDrag outside of the browser window: separate window");

         tbar.addEventDelegate({ onAfterRendering: () => {
            let dom = tbar.getDomRef();
            dom.draggable = true;
            dom.ondragstart = e => {
               this.dragViewerId = viewer.fElementId;
               e.dataTransfer.effectAllowed = "move";
               // own type, so that other applications do not accept the drop
               e.dataTransfer.setData("application/x-eve-viewer", viewer.fName);
               view.getDomRef()?.classList.add("eveViewDragSource");
               this.trackDragOutsideWindow();
            };
            dom.ondragend = e => {
               view.getDomRef()?.classList.remove("eveViewDragSource");
               delete this.dragViewerId;
               this.showDropIndicator(null);
               let outside = this.dragOutsideWindow || e.clientX < 0 || e.clientY < 0 ||
                             e.clientX > window.innerWidth || e.clientY > window.innerHeight;
               if (e.dataTransfer.dropEffect == "none" && outside)
                  this.openViewerWindow(viewer, e.screenX, e.screenY);
            };
         }});

         this.setupDropTarget(view, (e, dom) => this.getDropZone(e, dom, viewer), (id, zone) => {
            this.edit(zone == "center" ? this.model.swap(id, viewer.fElementId) : this.model.dock(id, viewer.fElementId, zone));
         });
      }

      /** Drop target of viewers: zone(e, dom) returns the drop zone or null, drop(id, zone) does the edit */
      setupDropTarget(ctrl, zone, drop)
      {
         ctrl.addEventDelegate({ onAfterRendering: () => {
            let dom = ctrl.getDomRef();
            dom.ondragover = e => {
               let z = zone(e, dom);
               if (!z) return;
               e.preventDefault();
               e.dataTransfer.dropEffect = "move";
               this.showDropIndicator(dom.getBoundingClientRect(), z);
            };
            dom.ondragleave = e => {
               if (!dom.contains(e.relatedTarget)) this.showDropIndicator(null);
            };
            dom.ondrop = e => {
               let z = zone(e, dom);
               this.showDropIndicator(null);
               if (!z) return;
               e.preventDefault();
               let id = this.dragViewerId;
               delete this.dragViewerId;
               drop(id, z);
            };
         }});
      }

      /** Keep this.dragOutsideWindow up to date, some browsers report no position at the end of a drag */
      trackDragOutsideWindow()
      {
         this.dragOutsideWindow = false;
         if (this.dragWindowListeners) return;
         this.dragWindowListeners = true;
         // leaving the page goes through its edge; relatedTarget alone is not enough, Safari never sets it
         document.addEventListener("dragleave", e => {
            if (!e.relatedTarget && (e.clientX < 5 || e.clientY < 5 || e.clientX > window.innerWidth - 5 ||
                                     e.clientY > window.innerHeight - 5))
               this.dragOutsideWindow = true;
         });
         document.addEventListener("dragenter", () => { this.dragOutsideWindow = false; });
      }

      /** Move viewer to a separate browser window at given screen position, as with the Single=name URL option.
       *  The viewer keeps its place in the layout and comes back there when the window is closed. */
      openViewerWindow(viewer, screenX, screenY)
      {
         let r = viewer.ca?.getDomRef()?.getBoundingClientRect();
         let w = Math.round(r?.width || 800), h = Math.round(r?.height || 600);
         // open now, popup blockers allow it only right after a user action, the address comes from the server
         let win = window.open("", "_blank", `popup,width=${w},height=${h},left=${screenX},top=${screenY}`);
         if (!win) {
            MessageToast.show("Allow pop-up windows for this page to show views in separate windows");
            return;
         }

         viewer.undocked = true;
         this.rebuild();
         let timer = setInterval(() => {
            if (!win.closed) return;
            clearInterval(timer);
            delete viewer.undocked;
            this.rebuild();
         }, 500);
         this.mgr.RequestNewWindowUrl(url => {
            if (!url) {
               win.close();
               MessageToast.show("Server does not allow new windows");
               return;
            }
            // address of this page with the query and hash of the server's URL, which carry the new key if there is
            // one; the server may know itself under a different host or port
            let srv = new URL(url, window.location.href), u = new URL(window.location.href);
            u.search = srv.search;
            u.hash = srv.hash;
            u.searchParams.set("Single", viewer.fName);
            // names may repeat, the id selects the viewer
            u.searchParams.set("SingleId", viewer.fElementId);
            // the new window got a copy of sessionStorage, with the reload key of this page JSROOT would
            // connect as this page and replace its connection
            try {
               win.sessionStorage.removeItem("RWebWindow_Key");
            } catch (e) {
               console.warn("openViewerWindow: cannot access sessionStorage of the new window", e);
            }
            win.location.href = u.href;
         });
      }

      /** Drop zone for the current drag position, null if the drop is not possible */
      getDropZone(e, dom, viewer)
      {
         if (this.dragViewerId === undefined || this.dragViewerId == viewer.fElementId) return null;
         let r = dom.getBoundingClientRect();
         let x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
         let edges = { left: x, right: 1 - x, top: y, bottom: 1 - y };
         let side = Object.keys(edges).reduce((a, b) => edges[a] <= edges[b] ? a : b);
         return edges[side] < 0.25 ? side : "center";
      }

      showDropIndicator(rect, zone)
      {
         if (!this.dropIndicator) {
            this.dropIndicator = document.createElement("div");
            this.dropIndicator.className = "eveViewDropIndicator";
            document.body.appendChild(this.dropIndicator);
         }
         let s = this.dropIndicator.style;
         if (!rect) { s.display = "none"; return; }

         let l = rect.left, t = rect.top, w = rect.width, h = rect.height;
         if (zone == "right") l += w / 2;
         if (zone == "bottom") t += h / 2;
         if (zone == "left" || zone == "right") w /= 2;
         if (zone == "top" || zone == "bottom") h /= 2;
         Object.assign(s, { display: "block", left: l + "px", top: t + "px", width: w + "px", height: h + "px" });
      }
   }

   return EveWindowManager;
});
