sap.ui.define(['sap/ui/core/Component',
               'sap/ui/core/UIComponent',
               'sap/ui/core/mvc/Controller',
               'sap/m/library',
               'sap/m/Button',
               'sap/m/MenuItem',
               'sap/m/MessageBox',
               'rootui5/eve7/lib/EveManager',
               'rootui5/eve7/lib/EveWindowLayout',
               'rootui5/eve7/lib/EveWindowManager',
               "sap/ui/core/mvc/XMLView",
               'sap/ui/model/json/JSONModel'
], function(Component, UIComponent, Controller, MobileLibrary, mButton, mMenuItem, MessageBox, EveManager, EveWindowLayout, EveWindowManager, XMLView, JSONModel) {

   "use strict";

   /** UI5 views and router targets of the viewer types, see REveViewer::SetViewType() */
   const viewerTypes = {
      GL:              { view: "rootui5.eve7.view.GL",              route: "View" },
      Table:           { view: "rootui5.eve7.view.EveTable",        route: "Table" },
      Lego:            { view: "rootui5.eve7.view.Lego",            route: "Lego" },
      GeoTable:        { view: "rootui5.eve7.view.GeoTable",        route: "GeoTable" },
      GeoOverlapTable: { view: "rootui5.eve7.view.GeoOverlapTable", route: "GeoOverlapTable" }
   };

   return Controller.extend("rootui5.eve7.controller.Main", {
      onInit: function () {
         this.mgr = new EveManager();
        // this.initClientLog();

         let conn_handle = Component.getOwnerComponentFor(this.getView()).getComponentData().conn_handle;
         this.mgr.UseConnection(conn_handle);
         // this.mgr.UseConnection(this.getView().getViewData().conn_handle);

         this.mgr.RegisterController(this);
         // method to found summary controller by ID and set manager to it
         let elem = this.byId("Summary");
         let ctrl = elem.getController();
         ctrl.SetMgr(this.mgr);

         this.primarySplitter = this.getView().byId("MainAreaSplitter");
         // the viewers right of the summary view, in the layout named by the Layout URL parameter
         this.wm = new EveWindowManager(this, new URLSearchParams(window.location.search).get("Layout"));
      },

      onDisconnect : function() {
         let t = this.byId("centerTitle");
         t.setHtmlText("<strong style=\"color: red;\">Client Disconnected !</strong>");
      },

      /** called when relative number of possible send operation below or over the threshold  */
      onSendThresholdChanged: function(below, value) {
         let t = this.byId("centerTitle");
         t.$().css('color', below ? 'yellow' : '')
      },

      initClientLog: function() {
         let consoleObj = {};
         consoleObj.data = [];

         consoleObj.model = new JSONModel();
         consoleObj.model.setData(consoleObj.data);

         consoleObj.cntInfo = 0;
         consoleObj.cntWarn = 0;
         consoleObj.cntErr = 0;

         consoleObj.stdlog = console.log.bind(console);
         console.log = function ()
         {
            consoleObj.data.push({ type: "Information", title: Array.from(arguments), counter: ++consoleObj.cntInfo });
            consoleObj.stdlog.apply(console, arguments);
            consoleObj.model.setData(consoleObj.data);
            consoleObj.model.refresh(true);
         };

         consoleObj.stdwarn = console.warn.bind(console);
         console.warn = function ()
         {
            consoleObj.data.push({ type: "Warning", title: Array.from(arguments), counter: ++consoleObj.cntWarn });
            consoleObj.stdwarn.apply(console, arguments);
            consoleObj.model.setData(consoleObj.data);
            consoleObj.model.refresh(true);
         };

         consoleObj.stderror = console.error.bind(console);
         console.error = function ()
         {
            consoleObj.data.push({ type: "Error", title: Array.from(arguments), counter: ++consoleObj.cntErr });
            consoleObj.stderror.apply(console, arguments);
            consoleObj.model.setData(consoleObj.data);
            consoleObj.model.refresh(true);
         };

         // create GUI ClientLog
         let pthis = this;
         XMLView.create({
            viewName: "rootui5.eve7.view.ClientLog",
         }).then(function (oView)
         {
            oView.setModel(consoleObj.model);
            oView.getController().oDialog.setModel(consoleObj.model);
            let logCtrl = oView.getController();
            let toolbar = pthis.byId("otb1");
            toolbar.addContentRight(logCtrl.getButton());
         });
      },

      UpdateCommandsButtons: function(cmds) {
         if (!cmds || this.commands) return;

         let toolbar = this.byId("otb1");

         this.commands = cmds;
         for (let k = cmds.length-1; k>=0; --k) {
            let btn = new mButton({
               icon: cmds[k].icon,
               text: cmds[k].name,
               press: this.executeCommand.bind(this, cmds[k])
            });
            toolbar.insertContentLeft(btn, 0);
         }
      },

      viewItemPressed: function (elem, oEvent) {
         // FIXME: one need better way to deliver parameters to the selected view
         EVE.$eve7tmp = { mgr: this.mgr, eveViewerId: elem.fElementId};
         UIComponent.getRouterFor(this).navTo(this.getViewerType(elem).route, { viewName: elem.fName });
      },

      /** Returns UI5 view and router target for the type of the viewer element */
      getViewerType: function(elem)
      {
         let t = viewerTypes[elem.ViewType || "GL"];
         if (!t) {
            console.error("Unknown type", elem.ViewType, "of viewer", elem.fName, ", showing it as GL view");
            t = viewerTypes.GL;
         }
         return t;
      },

      updateViewers: function(loading_done) {
         let staged = this.mgr.FindViewers().filter(el => {
            // at startup show only mandatory views
            if (typeof el.subscribed == 'undefined')
               el.subscribed = el.Mandatory;
            return !el.$view_created && el.fRnrSelf;
         });
         if (staged.length == 0) return;

         staged.forEach(el => {
            this.addViewMenuItem(el);
            if (el.subscribed) this.makeEveViewController(el, true);
         });
         this.wm.rebuild();
      },

      /** Entry of the viewer in the Views menu, made once */
      addViewMenuItem: function(viewer)
      {
         if (viewer.$view_created) return;
         viewer.$view_created = true;
         let vi = new mMenuItem({ text: viewer.fName, press: this.subscribeView.bind(this, viewer) });
         vi.setEnabled(!viewer.subscribed);
         vi.eveView = viewer;
         this.getView().byId("menuViewId").addItem(vi);
      },

      makeEveViewController: function(elem, skip_layout)
      {
         let viewid = "EveViewer" + elem.fElementId;
         let main = this;
         // create missing view
         console.log("Creating view", viewid);
 
         let vtype = this.getViewerType(elem).view;

         let oOwnerComponent = Component.getOwnerComponentFor(this.getView());
         let view = oOwnerComponent.runAsOwner(function() {
            return new sap.ui.xmlview({
               id: viewid,
               viewName: vtype,
               viewData: { mgr: main.mgr, eveViewerId: elem.fElementId },
            });
         });

         elem.ca = view;
         this.wm.setupViewDragAndDrop(view, elem);
         // a viewer made later, e.g. with New view, gets its entry here
         this.addViewMenuItem(elem);

         // reset flag needed by UT_PostStream callback
         delete elem.pendInstance;

         if (!skip_layout)
            this.wm.rebuild();
      },

      /** Viewer was switched on or off, e.g. in the summary view */
      onViewerRnrSelfChanged: function(viewer)
      {
         if (viewer.fRnrSelf && !viewer.$view_created)
            this.updateViewers(); // makes the menu entry and, when subscribed, the view; rebuilds the layout
         else
            this.wm?.rebuild();
      },

      // The window layout for controllers that extend Main: layout trees as in EveWindowLayout
      rebuildLayout: function(layout) { this.wm.rebuild(layout); },
      setupViewDragAndDrop: function(view, viewer) { this.wm.setupViewDragAndDrop(view, viewer); },
      isViewerShown: function(viewer) { return EveWindowLayout.isShown(viewer); },
      getEffectiveLayout: function() { return this.wm.model.effective(); },
      swapViewers: function(id1, id2) { this.wm.edit(this.wm.model.swap(id1, id2)); },

      updateViewMenu: function()
      {
         this.getView().byId("menuViewId")?.getItems().forEach(c => {
            if (c.eveView) c.setEnabled(!c.eveView.subscribed || !!c.eveView.layoutOff);
         });
      },

      /** View menu: show the viewer, also when the shown layout does not have it */
      subscribeView: function(viewer, e)
      {
         delete viewer.layoutOff;
         e.getSource().setEnabled(false);
         if (viewer.subscribed)
            this.wm.rebuild();
         else
            this.wm.connectViewer(viewer);
      },

      switchSingle: function (elem, oEvent) {
         let viewer = this.mgr.GetElement(elem.fElementId);
         // console.log('item pressed', item.getText(), elem);

         // FIXME: one need better way to deliver parameters to the selected view
         EVE.$eve7tmp = { mgr: this.mgr, eveViewerId: elem.fElementId};

         UIComponent.getRouterFor(this).navTo(this.getViewerType(viewer).route, { viewName: viewer.fName });
      },

      removeView: function(viewer) {
         if (viewer.fRnrSelf) {
            viewer.subscribed = false;
            this.wm.rebuild(); // detaches the view before it is destroyed
            this.wm.disconnectViewer(viewer);
            this.updateViewMenu();
         }
      },

      setToolbarExpandedAction(va) {
         let bar = va.byId("tbar");
         let ca = bar.getContent();
         while (bar.getContent().length > 1)
            bar.removeContent(bar.getContent().length - 1);

         var bb = new sap.m.Button({
            type: MobileLibrary.ButtonType.Default,
            text: "Back",
            enabled: true,
            press: function () {
               window.history.go(-1)
            }
         });
         bar.addContent(bb);
      },

      onEveManagerInit: function() {
         // console.log("manager updated");
         this.UpdateCommandsButtons(this.mgr.commands);
         this.updateViewers();
         // the layout elements are in the world scene
         if (!this.layoutReceiver) {
            this.layoutReceiver = true;
            this.mgr.RegisterSceneReceiver(1, this.wm);
         }
         this.wm.update();
      },

      /*
       * processWaitingMsg: function() { for ( let i = 0; i <
       * msgToWait.length; ++i ) {
       * this.onWebsocketMsg(handleToWait, msgToWait[i]); }
       * handleToWait = 0; msgToWait = []; },
       */
      event: function() {
         // this._event = lst;

      },

      /** Make the main splitter fill the page content, whatever bars the page has
       *  above it. */
      setMainVerticalSplitterHeight: function(){
         this.getView().byId("MainAreaSplitter")?.setHeight("100%");
      },

      onAfterRendering: function(){
         let me = this;
         setTimeout(
            function(){
               $(window).on("resize", function() {
                  me.setMainVerticalSplitterHeight();
               });
               me.setMainVerticalSplitterHeight();
            }, 100);
      },

      onToolsMenuAction : function (oEvent) {

         let item = oEvent.getParameter("item");

         switch (item.getText()) {
            case "GED Editor": this.getView().byId("Summary").getController().toggleEditor(); break;
          //  case "Event statusbar": this.toggleShowStatus(); break;
          //  case "Toolbar": this.toggleToolBar(); break;
          //  case "Tooltip info": this.toggleToolTip(); break;
         }
      },

      showHelp : function(oEvent) {
         alert("User support: root-webgui@cern.ch");
      },

      showUserURL : function(oEvent) {
         MobileLibrary.URLHelper.redirect("https://github.com/alja/jsroot/blob/dev/eve7.md", true);
      },

      executeCommand : function(cmd) {
         if (!cmd || !this.mgr.handle)
            return;

         // idealy toolbar shoulf be unactive, but thus is the role af web application
         if (this.mgr.busyProcessingChanges) {
            return;
         }

         this.mgr.SendMIR(cmd.func, cmd.elementid, cmd.elementclass);

         if ((cmd.name == "QuitRoot") && window) {
             window.close();
         }
      }

   });
});
