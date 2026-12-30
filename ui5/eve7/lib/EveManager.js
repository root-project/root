/// @file EveManager.js
/// used only together with OpenUI5

// TODO: add dependency from JSROOT components

sap.ui.define(['rootui5/eve7/lib/ElementMaker'], function(ElementMaker) {

   "use strict";

   class EveManager {

      /** An element's matrix as streamed by REveElement: base64 of its 16
        * doubles, column-major. Returns a Float64Array, or null for none. */
      static decodeMatrix(m) {
         if (!m) return null;
         const bin = atob(m), bytes = new Uint8Array(bin.length);
         for (let i = 0; i < bin.length; ++i)
            bytes[i] = bin.charCodeAt(i);
         return new Float64Array(bytes.buffer, 0, 16);
      }

      constructor()
      {
         this.map    = {}; // use object, not array
         this.server_time_offset = null; // performance.now() - server ms
         this.childs = [];
         this.last_json = null;
         this.scene_changes = null;

         this.hrecv = []; // array of receivers of highlight messages

         this.scenes = [];  // list of scene objects

         // Set through Update Trigger UT_Refresh_Selection_State and name match
         // upon arrival of EveWorld. See also comments there.
         this.global_selection_id = null;
         this.global_highlight_id = null;

         this.EChangeBits = { "kCBCoreJson": 1, "kCBTrans": 2, "kCBObjProps": 4, "kCBVisibility": 8,  "kCBAdded": 16,
                              "kCBRenderEntries": 32, "kCBSwap": 64 };

         this.controllers = [];
         this.gl_controllers = [];

         this.initialized = false;
         this.busyProcessingChanges = false;
      }

      /** Returns element with given ID */
      GetElement(id)
      {
         return this.map[id];
      }

      globExceptionHandler(msg, url, lineNo, columnNo, error) {
         // NOTE: currently NOT connected, see onWebsocketOpened() below.

         console.error("EveManager got global error", msg, url, lineNo, columnNo, error);

         let suppress_alert = false;
         return suppress_alert;
      }

      /** Attach websocket handle to manager, all communication runs through manager */
      UseConnection(handle)
      {
         this.handle = handle;

         handle.setReceiver(this);
         handle.connect();
      }

      /** For a router page (expanded view) of viewer viewName: the manager and
       * viewer element id of the main page in the same app, what switchSingle()
       * passes in EVE.$eve7tmp. Needed when the page is reached without it,
       * e.g. by browser forward. The name can be shortened at the first space
       * (Views menu), so a prefix also matches. Returns null when there is no
       * main page or no such viewer. */
      static FindMainPageViewer(view, viewName)
      {
         let app = view.getParent();
         let main = app?.getPages?.().find(p => p.getViewName?.() === "rootui5.eve7.view.Main");
         let mgr = main?.getController()?.mgr;
         let viewers = (viewName && mgr?.FindViewers()) || [];
         let viewer = viewers.find(v => v.fName === viewName) ||
                      viewers.find(v => v.fName.indexOf(viewName) === 0);
         return viewer ? { mgr: mgr, eveViewerId: viewer.fElementId } : null;
      }

      onWebsocketClosed() {
         this.controllers.forEach(ctrl => {
            if (typeof ctrl.onDisconnect === "function")
                ctrl.onDisconnect();
         });
      }

      /** Checks if number of credits on the connection below threshold */
      CheckSendThreshold() {
         if (!this.handle) return false;
         let value = this.handle.getRelCanSend();
         let below = (value <= 0.2);
         if (this.credits_below_threshold === undefined)
            this.credits_below_threshold = false;
         if (this.credits_below_threshold === below)
            return below;

         this.credits_below_threshold = below;
         this.controllers.forEach(ctrl => {
            if (typeof ctrl.onSendThresholdChanged === "function")
                ctrl.onSendThresholdChanged(below, value);
         });
      }


      onWebsocketOpened() {
         // console.log("EveManager web socket opened.");

         // Presumably not needed at this point - known places where issues
         // can cause server-client protocol breach are handled.

         // window.onerror = this.globExceptionHandler.bind(this);
         // console.log("EveManager registered global error handler in window.onerror");
      }

      RegisterController(c)
      {
         this.controllers.push(c);
      }

      RegisterGlController(c)
      {
         this.gl_controllers.push(c);
      }

      /** Called when data comes via the websocket */
      onWebsocketMsg(handle, msg, offset) {
         // if (this.ignore_all) return;

         try {
            if (typeof msg != "string") {
               // console.log('ArrayBuffer size ',
               // msg.byteLength, 'offset', offset);
               this.ImportSceneBinary(msg, offset);

               return;
            }

            if (EVE.gDebug)
               console.log("OnWebsocketMsg msg len=", msg.length, "txt:", (msg.length < 100) ? msg : (msg.substr(0, 500) + "..."));

            let resp = JSON.parse(msg);

            if (resp === undefined) {
               console.log("OnWebsocketMsg can't parse json: msg len=", msg.length, " txt:", msg.substr(0, 120), "...");
               return;
            }

            else if (resp[0] && resp[0].content == "REveScene::StreamElements") {
               // The last entry is a trailer with the server time, see
               // REveScene::AppendServerTime(); the rest are header and elements.
               this.noteServerTime(resp.pop().server_time);
               this.ImportSceneJson(resp);
            }
            else if (resp.header && resp.header.content == "ElementsRepresentaionChanges") {
               this.noteServerTime(resp.server_time);
               this.ImportSceneChangeJson(resp);
            }
            else if (resp.content == "BeginChanges") {
               this.listScenesToRedraw = [];
               this.busyProcessingChanges = true;
            }
            else if (resp.content == "EndChanges") {
               this.ServerEndRedrawCallback();
               if (resp.log) {
                  resp.log.forEach((item) => {
                     // use console error above warning serverity
                     if (item.lvl < 3)
                        console.error(item.msg);
                     else
                        console.log(item.msg);
                  });
               }
            }
            else if (resp.content == "Motion") {
               this.noteServerTime(resp.server_time);
               this.ImportMotion(resp);
            }
            else if (resp.content == "BrowseElement") {
               this.BrowseElement(resp.id);
            }
            else if (resp.content == "GrabImage") {
               this.GrabImages(resp);
            }
            else if (resp.content == "NewWindowUrl") {
               let callback = this.newWindowCallbacks?.[resp.tag];
               delete this.newWindowCallbacks?.[resp.tag];
               if (callback) callback(resp.url);
            } else {
               console.error("OnWebsocketMsg Unhandled message type: msg len=", msg.length, " txt:", msg.substr(0, 120), "...");
            }
         }
         catch (e) {
            console.error("OnWebsocketMsg ", e);
         }
      }

      /** Sending Method Invocation Request
       * Special handling for offline case - some methods can be tried to handle without server */
      SendMIR(mir_call, element_id, element_class)
      {
         if (!mir_call || !this.handle || !element_class) return;

         // if (EVE.gDebug)
            console.log('MIR', mir_call, element_id, element_class);

         if (this.InterceptMIR(mir_call, element_id, element_class))
            return;

         // Sergey: NextEvent() here just to handle data recording in event_demo.C

         if (!this.handle.isStandalone() || (mir_call == "NextEvent()")) {

            // The keys are the members of REveManager::MIR, read with TBufferJSON::FromJSON().
            let req = {
               "fMir" : mir_call,
               "fElementId" : element_id,
               "fClass" : element_class
            }

            this.handle.send(JSON.stringify(req));
         }
      }


      /** Configure receiver for scene-respective events. Following event used:
       * onSceneChanged */
      RegisterSceneReceiver(id, receiver, func_name) {

         let elem = this.GetElement(id);

         if (!elem) return;

         if (!elem.$receivers) elem.$receivers = [];

         if (elem.$receivers.indexOf(receiver)<0)
            elem.$receivers.push(receiver);
      }

      /** Disconnect scene from the updates */
      UnRegisterSceneReceiver(id, receiver){
         let elem = this.GetElement(id);

         if (!elem) return;
         let idx = elem.$receivers.indexOf(receiver);
         if (idx > -1) { // only splice array when item is found
            console.log("unregister scene receiver");
            elem.$receivers.splice(idx, 1); // 2nd parameter means remove one item only
          }
      }

      /** Returns list of scene elements */
      getSceneElements()
      {
         if (!this.childs) return [];
         return this.childs[0].childs[2].childs;
      }

      /** Dispatch an element change to the scene's receivers, skipping any whose
        * `changeBitMask` excludes its bits. Summary masks out kCBTrans, which
        * a moving element streams several times a second. */
      callSceneElementChange(scene, em) {
         if ( ! scene.$receivers) return;

         for (let i = 0; i < scene.$receivers.length; i++) {
            let receiver = scene.$receivers[i];
            if (typeof receiver.sceneElementChange != "function") continue;

            let mask = receiver.changeBitMask;
            if (mask !== undefined && !(em.changeBit & mask)) continue;

            receiver.sceneElementChange(em);
         }
      }

      /** Invoke `fname` on every receiver of `scene` that implements it; a receiver
        * may implement only some of the callbacks. */
      callSceneReceivers(scene, fname, ...args) {
         if (scene.$receivers) {
             for (let i=0; i < scene.$receivers.length; i++) {
                 let receiver = scene.$receivers[i];
                 if (typeof receiver[fname] == "function")
                    receiver[fname](...args);
             }
         }
     }

      //==============================================================================
      // The server clock, for motion
      //==============================================================================

      /** Feed one observation of the server clock: `t` is the server time, in
        * ms, at which the message carrying it was sent.
        *
        * A sample is performance.now() - t: the true offset plus the one-way
        * delay plus local processing delay. The additions are positive, so the
        * smallest sample is the best estimate, as in NTP. A sample above the
        * estimate pulls it up by 0.0005 of the difference, so one fast outlier
        * does not pin it low and clock drift is followed.
        *
        * The residual error is a constant lag of about the one-way latency. It
        * shifts every object equally, so objects do not jitter against each
        * other.
        */
      noteServerTime(t) {
         if (t === undefined) return;
         const s = performance.now() - t;

         if (this.server_time_offset === null || s < this.server_time_offset)
            this.server_time_offset = s;
         else
            this.server_time_offset += (s - this.server_time_offset) * 0.0005;
      }

      /** The server's time now, in ms; 0 before the first message. */
      serverNow() {
         return (this.server_time_offset === null) ? 0 : performance.now() - this.server_time_offset;
      }

      //==============================================================================

      ImportSceneJson(arr)
      {
         this.last_json = null;

         // remember commands in manager
         if (arr[0].commands && !this.commands)
            this.commands = arr[0].commands;

         if (arr[0].fTotalBinarySize)
            this.last_json = arr;

         for (let n = 1; n < arr.length; ++n)
         {
            let elem = arr[n];

            let obj = this.map[elem.fElementId];

            if ( ! obj) // YYYY isn't it an error if obj exists?
            {
               // element did not exist up to now
               let parent = null;
               if (elem.fMotherId !== 0) {
                  parent = this.map[elem.fMotherId];
               } else {
                  parent = this;
               }
               if (!parent) {
                  console.error('Parent object ' + elem.fMotherId + ' does not exists - why?');
                  return;
               }

               if (parent.childs === undefined)
                  parent.childs = [];

               parent.childs.push(elem);

               this.map[elem.fElementId] = elem;
            }

            this.ParseUpdateTriggersAndProcessPostStream(elem);

         }

         if (arr[0].fTotalBinarySize == 0) {
            this.sceneImportComplete(arr[0]);
         }
      }

      //______________________________________________________________________________

      removeElements(ids)
      {
         for (let i = 0; i < ids.length; ++i)
         {
            let elId = ids[i];
            let elem = this.GetElement(elId);
            if (!elem) {
               console.warn("EveManager.removeElements REveElement not found in map, id = ", elId);
               continue;
            }

            // remove from parent list of children
            let mother = this.GetElement(elem.fMotherId);
            if (mother && mother.childs) {
               let mc = mother.childs;
               for (let i = 0; i < mc.length; ++i) {

                  if (mc[i].fElementId === elId) {
                     mc.splice(i, 1);
                     i--; // ensure that next element checked
                  }
               }
            }
            else {
               console.warn("EveManager.removeElements can't remove child from mother, mother id = ", elem.fMotherId);
            }
            if (elem.render_data)
               ElementMaker.forRenderData(elem.render_data).release(elem.render_data);
            delete this.map[elId];
            // Descendants still here go too: the server reports a removed
            // scene alone, its contents came in the scene's own stream.
            this.dropDescendants(elem);
         }
      }

      /** Remove the descendants of `elem` from the element map and release their render data */
      dropDescendants(elem)
      {
         for (let c of elem.childs || []) {
            this.dropDescendants(c);
            if (c.render_data)
               ElementMaker.forRenderData(c.render_data).release(c.render_data);
            delete this.map[c.fElementId];
         }
         elem.childs = [];
      }

      recursiveDestroy(el) {
         if (el.childs) {
            let mc = el.childs;
            for (let i = 0; i < mc.length; ++i) {
               this.recursiveDestroy(mc[i]);
            }
         }
         // delete this.map[el.fElementId];
         delete this.map[el.fElementId];
      }

      //______________________________________________________________________________

      ImportSceneChangeJson(msg)
      {
         this.last_json = null;
         this.scene_changes = msg;

         let scene = this.GetElement(msg.header.fSceneId);
         // console.log("ImportSceneChange", scene.fName, msg);

         // notify scenes for beginning of changes and
         // notify for element removal
         let removedIds = msg.header["removedElements"];
         if (removedIds.length) {
            this.callSceneReceivers(scene, "elementsRemoved", removedIds);
            this.removeElements(removedIds);
         }

         // wait for binary if needed
         if (msg.header.fTotalBinarySize)
         {
             this.last_json = [1];
             for (let i = 0; i < msg.arr.length; ++i)
                 this.last_json.push(msg.arr[i]);

         } else {
            this.CompleteSceneChanges();
         }
      }

      //______________________________________________________________________________


      CompleteSceneChanges()
      {
         if (!this.scene_changes) return;

         let arr = this.scene_changes.arr;
         let header = this.scene_changes.header;
         let scene = this.GetElement(header.fSceneId);
         let nModified = header["numRepresentationChanged"];

         // first import new elements in element map
         for (let n=0; n<arr.length; ++n)
         {
            let em = arr[n];
            if (em.changeBit & this.EChangeBits.kCBAdded) {
               this.map[em.fElementId] = em;
            }
         }

         for (let n=0; n<arr.length; ++n)
         {
            let em = arr[n];

            em.tag = "changeBit";
            if (em.changeBit & this.EChangeBits.kCBAdded) {
                // create new
               let parent = this.map[em.fMotherId];
               if (!parent.childs) // YYYY do we really need to create arrays here? Can it really be undef?
                  parent.childs = [];
               parent.childs.push(em);

               this.ParseUpdateTriggersAndProcessPostStream(em);
               this.callSceneReceivers(scene, "elementAdded", em);
               continue;
            }

            // merge new and old element
            let obj = this.map[em.fElementId];
            if(!obj) {
               console.log("ERRROR can't find element in map ", em); continue;
            }


            if (em.changeBit & this.EChangeBits.kCBVisibility)
            {
               if (obj.fRnrSelf != em.fRnrSelf) {
                  obj.fRnrSelf = em.fRnrSelf;
                  em.rnr_self_changed = true;
                  if (obj._typename == "ROOT::Experimental::REveViewer")
                     this.controllers.forEach(ctrl => {
                        if (typeof ctrl.onViewerRnrSelfChanged === "function")
                           ctrl.onViewerRnrSelfChanged(obj);
                     });
               }
               if (obj.fRnrChildren != em.fRnrChildren) {
                  obj.fRnrChildren = em.fRnrChildren;
                  em.rnr_children_changed = true;
               }
            }

            // New contents of some render data entries: the element keeps its
            // render data and takes the new arrays; EveScene updates the GPU
            // resources the entries became.
            if ((em.changeBit & this.EChangeBits.kCBRenderEntries) && !(em.changeBit & this.EChangeBits.kCBObjProps)) {
               em.changed_entries = ElementMaker.forRenderData(obj.render_data).merge(obj.render_data, em.render_data);
               delete em.render_data;
            }

            if (em.changeBit & this.EChangeBits.kCBObjProps) {
               // Optional keys: clear the old values; the message brings the
               // current ones, if any.
               if (obj.render_data)
                  ElementMaker.forRenderData(obj.render_data).release(obj.render_data);
               delete obj.render_data;
               delete obj.bbox;
               delete obj.bbox_not_in_world;
               delete obj.sel_list;
               delete obj.matrix;
               delete obj.motion;
               jQuery.extend(obj, em);
               this.ParseUpdateTriggersAndProcessPostStream(obj);
            }
            else {
               if (em.changeBit & this.EChangeBits.kCBCoreJson) {
                  delete em.render_data;
                  Object.assign(obj, em);
               }
               if (em.changeBit & this.EChangeBits.kCBTrans) {
                  // Matrix and motion; EveScene sets them on the element's node.
                  delete obj.matrix;
                  Object.assign(obj, em);
               }
            }

            this.callSceneElementChange(scene, em);
         }

         // Container rays, after the additions and removals: "order" sorts the children as the server has them
         for (let ray of header.containerRays || []) {
            let mother = this.map[ray.mother];
            if (ray.op !== "order" || !mother?.childs) continue;
            let pos = new Map(ray.ids.map((id, i) => [id, i]));
            let at = c => pos.get(c.fElementId) ?? ray.ids.length;
            mother.childs.sort((a, b) => at(a) - at(b));
         }

         this.listScenesToRedraw.push(scene);
         this.scene_changes = null;
      }

      //______________________________________________________________________________

      FindViewers(chlds) {
         if (chlds === undefined) chlds = this.childs;

         for (let k=0;k<chlds.length;++k) {
            if (!chlds[k].childs) continue;
            if (chlds[k]._typename == "ROOT::Experimental::REveViewerList") return chlds[k].childs;
            let res = this.FindViewers(chlds[k].childs);
            if (res) return res;
         }
      }

      /** Ask server for URL of an additional browser window of this client, with a new connection key when the
       *  server requires keys. callback(url) gets undefined url when the server refuses. */
      RequestNewWindowUrl(callback) {
         if (!this.handle) return;
         if (!this.newWindowCallbacks) {
            this.newWindowCallbacks = {};
            this.newWindowTag = 0;
         }
         let tag = String(++this.newWindowTag);
         this.newWindowCallbacks[tag] = callback;
         this.handle.send("NEWWINDOWURL:" + tag);
      }

      /** Returns REveWindowManager element of the world scene */
      FindWindowManager() {
         let world = this.map[1];
         if (!world || !world.childs) return null;
         return world.childs.find(c => c._typename == "ROOT::Experimental::REveWindowManager") || null;
      }

      ImportSceneBinary(rawdata, offset) {

         if (!this.last_json || !rawdata || !rawdata.byteLength) return;

         let arr = this.last_json;
         this.last_json = null;

         let lastoff = offset;

         // Start at 1, EveScene does not have render data.
         for (let n = 1; n < arr.length; ++n)
         {
            let elem = arr[n];

            if (!elem.render_data) continue;

            // In a scene change only kCBElementAdded, kCBObjProps and kCBRenderEntries
            // carry binary data, see REveScene::StreamRepresentationChanges.
            if (this.scene_changes) {
               if (!(elem.changeBit & this.EChangeBits.kCBObjProps
                  || elem.changeBit & this.EChangeBits.kCBAdded
                  || elem.changeBit & this.EChangeBits.kCBRenderEntries))
                  continue;
            }

            let rd = elem.render_data,
                off = offset + rd.rnr_offset;

            if (off !== lastoff)
               console.error('Element ' + elem.fName + ' offset mismatch ' + off + ' != ' + lastoff);

            // Render data without entries has no block whose size is known:
            // the element is skipped, and the next element's offset check
            // reports the bytes it may have had.
            if (!rd.entries) {
               console.error('Element ' + elem.fName + ' (' + elem.fElementId + '): render_data without entries');
               continue;
            }

            // The tagged entries, read by the maker class of rnr_func; by
            // default each is a copy of its bytes, typed by the entry.
            try {
               lastoff = ElementMaker.forRenderData(rd).ingest(rd, rawdata, off);
            } catch (e) {
               console.error('Element ' + elem.fName + ':', e);
               lastoff = off + (rd.size || 0);
            }
         }

         if (lastoff !== rawdata.byteLength)
            console.error('Raw data decoding error - length mismatch', lastoff, rawdata.byteLength);

         if (this.scene_changes)
            this.CompleteSceneChanges();
         else
            this.sceneImportComplete(arr[0]);
      }


      /** A scene was imported whole. The initial load, the world and the mandatory scenes streamed at connect, ends
       *  with the last mandatory scene and calls onEveManagerInit() of the controllers. A scene streamed later, a
       *  new scene or the contents of a scene a viewer subscribes to, calls their onSceneArrived(scene). */
      sceneImportComplete(msg)
      {
         // the world comes first in a load, also after a reconnect
         if (msg.fSceneId == 1)
            this.initialLoadDone = false;

         if (this.initialLoadDone) {
            let scene = this.GetElement(msg.fSceneId);
            this.controllers.forEach(ctrl => {
               if (ctrl.onSceneArrived)
                  ctrl.onSceneArrived(scene);
            });
            return;
         }

         // call controllers when all the last scene is imported
         let world     = this.map[1];
         let scenes    = world.childs[2];
         let lastChild = 0;
         for (let i = 0; i < scenes.childs.length; ++i){
            if (scenes.childs[i].Mandatory)
            lastChild = i;
         }

         // AMT:: TODO rename nEveManagerInit in the controllers
         if (scenes.childs[lastChild].fElementId == msg.fSceneId) {
            this.initialLoadDone = true;
            this.controllers.forEach(ctrl => {
               if (ctrl.onEveManagerInit)
                  ctrl.onEveManagerInit();
            });
         }
      }

      //------------------------------------------------------------------------------
      // XXXX UT = UpdateTrigger functions. XXXX Can /should we place them
      // somewhere else?
      // ------------------------------------------------------------------------------

      ParseUpdateTriggersAndProcessPostStream(el)
      {
         // console.log("EveManager.ParseUpdateTriggersAndProcessPostStream", el.UT_PostStream, this[el.UT_PostStream]);

         if (el.UT_PostStream !== undefined && typeof this[el.UT_PostStream] == "function")
         {
            this[el.UT_PostStream](el);
            delete el.UT_PostStream
         }
         // XXXX This is called before renderdata. Do we really need post stream or is PostScene
         //      sufficient? Think.

         // XXXX MT check also for PostScene and PostUpdate, put them somewhere and delete them.
      }

      UT_Selection_Refresh_State(sel)
      {
         // sel - rep of a REveSelection object.

         // console.log("UpdateTrigger UT_Selection_Refresh_State called for ", sel.fName);

         // XXXX Hack to assign global selection / highlight ids.
         // This would be more properly done by having REveWorld : public REveScene and store
         // ids there. These will also be needed for viewers, scenes, cameras etc.
         // I somewhat dislike setting this through name match (and class::WriteCoreJson() as
         // it defines the UT function so we sort of know what kind of objects this function
         // will be called for.
         // We shall see -- but it would better be soon as things are getting messy :)
         //
         if (sel._is_registered === undefined)
         {
            if (sel.fName == "Global Selection") this.global_selection_id = sel.fElementId;
            if (sel.fName == "Global Highlight") this.global_highlight_id = sel.fElementId;
            sel._is_registered = true;
            sel.prev_sel_list  = sel.sel_list;
            return;
         }

         let oldMap = new Map();
         sel.prev_sel_list.forEach(function(rec) {
            let iset = new Set(rec.sec_idcs);
            let x    = { "valid": true, "implied": rec.implied, "set": iset, "extra": rec.extra };
            oldMap.set(rec.primary, x);
         });

         // XXXXX MT - make sure to not process elements that do not have a representation in this manager.
         // Both for select and unselect.
         // I probably can't just throw them out, especially not for the selection primary as it is used
         // as a key.

         let newMap = new Map();
         sel.sel_list.forEach(function(rec) {
            let iset = new Set(rec.sec_idcs);
            let x    = { "valid": true, "implied": rec.implied, "set": iset, "extra": rec.extra };
            newMap.set(rec.primary, x);
         });

         // remove identicals from old and new map
         for (let id in oldMap)
         {
            if (id in newMap)
            {
               let oldSet = oldMap[id].set;
               let newSet = newMap[id].set;

               let nm = 0;
               for (let elem of oldSet)
               {
                  if (newSet.delete(elem)) {
                     nm++;
                  }
               }

               // invalidate if sets are empty or identical
               if (nm == oldSet.length && newSet.length == 0)
               {
                  oldMap[id].valid = false;
                  newMap[id].valid = false;
                  // console.log("EveManager.UT_Selection_Refresh_State identical sets for primary", id);
               }
            }
         }

         let changedSet = new Set();
         for (let [id, value] of oldMap.entries())
         {
            if (EVE.DebugSelection)
               console.log("UnSel prim", id, this.GetElement(id), this.GetElement(id).fSceneId);

            let primEl = this.GetElement(id);
            if (primEl) {
               this.UnselectElement(sel, primEl);
               changedSet.add(primEl.fSceneId);
            }

            for (let imp of value.implied)
            {
               let impEl = this.GetElement(imp);
               if (impEl) {
                  if (EVE.DebugSelection)
                     console.log("UnSel impl", imp, impEl, impEl.fSceneId);

                  this.UnselectElement(sel, impEl);
                  changedSet.add(impEl.fSceneId);
               }
            }
         }

         for (let [id, value] of newMap.entries())
         {
            if (EVE.DebugSelection)
               console.log("Sel prim", id, this.GetElement(id), this.GetElement(id).fSceneId);

            let secIdcs = Array.from(value.set);
            let primEl = this.GetElement(id);
            if (primEl) {
               changedSet.add(primEl.fSceneId);
               this.SelectElement(sel, primEl, secIdcs, value.extra);
            }

            for (let impId of value.implied)
            {
               let impEl = this.GetElement(impId);
               if (impEl) {
                  if (EVE.DebugSelection)
                     console.log("Sel impl", impId, impEl, impEl.fSceneId);

                  this.SelectElement(sel, impEl, secIdcs, value.extra);
                  changedSet.add(impEl.fSceneId);
               }
            }
         }

         sel.prev_sel_list = sel.sel_list;
         sel.sel_list      = [];

         // redraw
         for (let item of changedSet)
         {
            let scene = this.GetElement(item);
            // this.callSceneReceivers(scene, "endChanges");
            this.listScenesToRedraw.push(scene);
         }

         // XXXX Oh, blimy, on first arrival, if selection is set, the selected
         // elements have not yet been received and so this will fail. Also true
         // for newly subscribed scenes, once we start supporting this.
         // So, we need something like reapply selections after new scenes arrive.
      }

      SelectElement(selection_obj, element, sec_idcs, extra)
      {
         let scene = this.GetElement(element.fSceneId);
         this.callSceneReceivers(scene, "SelectElement",
                                 selection_obj, element.fElementId, sec_idcs, extra);
      }

      UnselectElement(selection_obj, element)
      {
         let scene = this.GetElement(element.fSceneId);

         this.callSceneReceivers(scene, "UnselectElement",
                                 selection_obj, element.fElementId);
      }

      ServerEndRedrawCallback()
      {
         // console.log("ServerEndRedrawCallback ", this.listScenesToRedraw);
         let recs = new Set();
         let viewers = new Set();
         for ( let i =0; i < this.listScenesToRedraw.length; i++) {
            let scene = this.listScenesToRedraw[i];
            if (scene.$receivers) {
               for (let r=0; r < scene.$receivers.length; r++) {
                  let sr = scene.$receivers[r];
                  recs.add(sr);
                  if (sr.glctrl) { viewers.add(sr.glctrl.viewer)};
               }
            }
         }

         for (let v of viewers ) {
            v.timeStampAttributesAndTextures();
         }

         for (let item of recs) {
            // A receiver implements only the callbacks it needs;
            // Annotations, for one, has no endChanges().
            if (typeof item.endChanges !== "function") continue;
            try {
               item.endChanges();
            } catch (e) {
               console.error("EveManager: Exception caught during update processing", e);
               // XXXX We might want to send e.name, e.message, e.stack back to the server.
            }
         }

         for (let v of viewers ) {
            v.clearAttributesAndTextures();
         }


         if (!this.handle.isStandalone())
            this.handle.send("__REveDoneChanges");
         this.busyProcessingChanges = false;
      }

      /** Apply a "Motion" message: transformation-only updates sent outside the
        * BeginChanges/EndChanges cycle, with no acknowledgement.
        * Only EveScene implements sceneElementMotion, so the element tree and
        * the editor never see these. */
      ImportMotion(resp)
      {
         let els = resp.els;
         if (!els) return;

         for (let i = 0; i < els.length; ++i) {
            let em = els[i];
            let obj = this.map[em.fElementId];
            if (!obj) continue;   // removed, or not yet created

            // The element mirrors what the server sent; a view that is built
            // again, see EveScene.redrawScene(), places its node from it.
            if (em.matrix) obj.matrix = em.matrix; else delete obj.matrix;
            obj.motion = em.motion;

            let scene = this.GetElement(em.fSceneId);
            if (scene)
               this.callSceneReceivers(scene, "sceneElementMotion", em);
         }
      }

      /** Server-driven image capture: every GL viewer on this client, or those named
        * in `req.viewers`, grabs its frame and posts it to `req.url`. */
      GrabImages(req)
      {
         let want = (req.viewers && req.viewers.length) ? new Set(req.viewers) : null;
         let n = 0;

         for (let ctrl of this.gl_controllers)
         {
            let v = ctrl.viewer;
            if (!v || typeof v.grabAndPostImage !== "function")
               continue; // no viewer yet, or one without a capture path

            let eveView = this.GetElement(ctrl.eveViewerId);
            let name = eveView ? eveView.fName : "unknown_view";
            if (want && !want.has(name))
               continue;

            v.grabAndPostImage({ url:       req.url,
                                 event_id:  req.event_id,
                                 view_type: name,
                                 scale:     req.scale });
            ++n;
         }

         if (n === 0)
            console.warn("EveManager.GrabImages: no capable GL viewer matched", req);
      }

      /** Method invoked from server message to browse to element elid */
      BrowseElement(elid) {
         let scenes = this.getSceneElements();

         for (let i = 0; i < scenes.length; ++i) {
            let scene = this.GetElement(scenes[i].fElementId);
            this.callSceneReceivers(scene, "BrowseElement", elid);
            break; // normally default scene is enough
         }
      }

      /** Whether the selection `globalid` holds just `eve_el` with the
        * secondary indices `indx`: an index, an array of them, or none. An
        * index of 0 is an index, not none. */
      MatchSelection(globalid, eve_el, indx) {
         let so = this.GetElement(globalid);

         let a  = so ? so.prev_sel_list : null;
         if (a && (a.length == 1))
         {
            let h = a[0];
            if (h.primary == eve_el.fElementId || h.primary == eve_el.fMasterId) {
               let want = Array.isArray(indx) ? indx : (Number.isInteger(indx) ? [ indx ] : []);
               let have = h.sec_idcs || [];
               return want.length == have.length && want.every((v, i) => v == have[i]);
            }
         }
         return false;
      }

      UT_EveViewerUpdate(el) {
         if (el.hasOwnProperty('pendInstance')) {
            this.controllers[0].makeEveViewController(el);
            return;
         }

         // function can be called from import scene, or scene update
         if (el.changeBit === undefined || el.changeBit === 0)
            return;

         for (const evl of this.controllers) {
            // Controllers of views without viewer attributes, such as the Lego, do not define the method.
            if (typeof evl.eveViewerId !== 'undefined' && evl.eveViewerId == el.fElementId &&
                typeof evl.updateViewerAttributes === 'function')
            {
               evl.updateViewerAttributes();
            }
         }
      }

      //==============================================================================
      // Offline handling
      //==============================================================================


      /** find elements ids where fMasterId equal to provided */
      FindElemetsForMaster(elementId, collect_ids) {
         let res = [];

         for (let elid in this.map) {
            let el = this.map[elid];
            if ((el.fMasterId === elementId) && (el.fElementId !== elementId))
               res.push(collect_ids ? el.fElementId : el);
         }

         return res;
      }

      /** used to intercept NewElementPickedStr for hightlight and selection @private */
      _intercept_NewElementPickedStr(elementId) {

         let mirElem = this.GetElement(this._intercept_id);

         let msg1 = { content: "BeginChanges" }, msg3 = { content: "EndChanges" },
             msg2 = { arr: [ Object.assign({UT_PostStream:"UT_Selection_Refresh_State", changeBit: 4}, mirElem) ],
                      header:{ content:"ElementsRepresentaionChanges", fSceneId: mirElem.fSceneId, fTotalBinarySize:0, numRepresentationChanged:1, removedElements:[] }};

         msg2.arr[0].sel_list = elementId ? [{primary: elementId, implied: this.FindElemetsForMaster(elementId, true), sec_idcs:[]}] : [];

         msg2.arr[0].prev_sel_list = undefined;

         this.handle.inject([msg1, msg2, msg3]);
      }

      /** used to intercept BrowseElement call @private */
      _intercept_BrowseElement(elementId) {
         let msg1 = { content: "BrowseElement", id: elementId },
             msg2 = { content: "BeginChanges" },
             msg3 = { content: "EndChanges" };

         this.handle.inject([msg1, msg2, msg3]);
      }

      /** @summary used to intercept SetRnrSelf call
        * @private */
      _intercept_SetRnrSelf(flag) {
         let messages = [{ content: "BeginChanges" }];

         let mirElem = this.GetElement(this._intercept_id);
         let msg = { arr: [{ changeBit:8, fElementId: mirElem.fElementId, fRnrChildren: mirElem.fRnrChildren, fRnrSelf: flag }],
                     header:{ content: "ElementsRepresentaionChanges", fSceneId: mirElem.fSceneId, fTotalBinarySize:0, numRepresentationChanged:1, removedElements:[]}};

         messages.push(msg);

         this.FindElemetsForMaster(this._intercept_id).forEach(function(subElem) {
            msg = { arr: [{ changeBit:8, fElementId: subElem.fElementId, fRnrChildren: subElem.fRnrChildren, fRnrSelf: flag }],
                    header:{ content: "ElementsRepresentaionChanges", fSceneId: subElem.fSceneId, fTotalBinarySize:0, numRepresentationChanged:1, removedElements:[]}};
            messages.push(msg);
         });
         messages.push({ content: "EndChanges" });

         this.handle.inject(messages);
      }

      /** @summary used to intercept SetMainColorRGB
        * @private */
      _intercept_SetMainColorRGB(colr, colg, colb) {
         let messages = [{ content: "BeginChanges" }];

         let newColor = EVE.JSR.addColor("rgb(" + colr + "," + colg + "," + colb + ")");

         let mirElem = this.GetElement(this._intercept_id);
         let msg = { arr: [ Object.assign({changeBit:1}, mirElem) ],
                     header:{ content: "ElementsRepresentaionChanges", fSceneId: mirElem.fSceneId, fTotalBinarySize:0, numRepresentationChanged:1, removedElements:[]}};

         msg.arr[0].fMainColor = newColor;
         msg.arr[0].sel_list = msg.arr[0].prev_sel_list = msg.arr[0].render_data = undefined;

         messages.push(msg);

         this.FindElemetsForMaster(this._intercept_id).forEach(function(subElem) {
            let msg = { arr: [ Object.assign({changeBit:1}, subElem) ],
                  header: { content: "ElementsRepresentaionChanges", fSceneId: subElem.fSceneId, fTotalBinarySize:0, numRepresentationChanged:1, removedElements:[]}};
            msg.arr[0].fMainColor = newColor;
            msg.arr[0].sel_list = msg.arr[0].prev_sel_list = msg.arr[0].render_data = undefined;
            messages.push(msg);
         });
         messages.push({ content: "EndChanges" });

         this.handle.inject(messages);
      }

      /** Handling of MIR calls without sending data to the server.
       * Can be used for debugging or as offline app */
      InterceptMIR(mir_call, element_id, element_class) {

         if (!this.handle.isStandalone())
            return false;

         // just do not intercept
         let do_intercept = false;

         if (((mir_call.indexOf("NewElementPickedStr(") == 0) && ((element_id == this.global_highlight_id) || (element_id == this.global_selection_id))) ||
             ((mir_call.indexOf("BrowseElement(") == 0) && (element_id == 0)) ||
             (mir_call.indexOf("SetRnrSelf(") == 0) || (mir_call.indexOf("SetMainColorRGB(") == 0))
            do_intercept = true;

         if (!do_intercept)
            return false;

         this._intercept_id = element_id;
         this._intercept_class = element_class;

         globalThis.$eve7mir = this;

         if (mir_call.indexOf("SetMainColorRGB(") == 0)
            mir_call = mir_call.replace(/\(UChar_t\)/g, '');

         let func = new Function('globalThis.$eve7mir._intercept_' + mir_call);

         try {
            func();
         } catch {
            console.log("Fail to intercept MIR call:", mir_call);
         }

         delete globalThis.$eve7mir;

         return true;
      }

   } // class EveManager


   EVE.EveManager = EveManager;

   EVE.DebugSelection = 0;

   // EVE.gDebug = true;

   return EveManager;

});
