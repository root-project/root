sap.ui.define([
   "sap/ui/core/mvc/Controller",
   "sap/ui/model/json/JSONModel",
   "sap/m/Button",
   "sap/m/Input",
   "sap/m/StepInput",
   "sap/m/CheckBox",
   "sap/m/Text",
   "sap/m/ColorPalettePopover",
   "sap/ui/layout/HorizontalLayout"
], function (Controller, JSONModel, Button, mInput, mStepInput, mCheckBox, mText, ColorPalettePopover, HorizontalLayout) {
   "use strict";

   let UI5PopupColors = {
         aliceblue: 'f0f8ff',
         antiquewhite: 'faebd7',
         aqua: '00ffff',
         aquamarine: '7fffd4',
         azure: 'f0ffff',
         beige: 'f5f5dc',
         bisque: 'ffe4c4',
         black: '000000',
         blanchedalmond: 'ffebcd',
         blue: '0000ff',
         blueviolet: '8a2be2',
         brown: 'a52a2a',
         burlywood: 'deb887',
         cadetblue: '5f9ea0',
         chartreuse: '7fff00',
         chocolate: 'd2691e',
         coral: 'ff7f50',
         cornflowerblue: '6495ed',
         cornsilk: 'fff8dc',
         crimson: 'dc143c',
         cyan: '00ffff',
         darkblue: '00008b',
         darkcyan: '008b8b',
         darkgoldenrod: 'b8860b',
         darkgray: 'a9a9a9',
         darkgrey: 'a9a9a9',
         darkgreen: '006400',
         darkkhaki: 'bdb76b',
         darkmagenta: '8b008b',
         darkolivegreen: '556b2f',
         darkorange: 'ff8c00',
         darkorchid: '9932cc',
         darkred: '8b0000',
         darksalmon: 'e9967a',
         darkseagreen: '8fbc8f',
         darkslateblue: '483d8b',
         darkslategray: '2f4f4f',
         darkslategrey: '2f4f4f',
         darkturquoise: '00ced1',
         darkviolet: '9400d3',
         deeppink: 'ff1493',
         deepskyblue: '00bfff',
         dimgray: '696969',
         dimgrey: '696969',
         dodgerblue: '1e90ff',
         firebrick: 'b22222',
         floralwhite: 'fffaf0',
         forestgreen: '228b22',
         fuchsia: 'ff00ff',
         gainsboro: 'dcdcdc',
         ghostwhite: 'f8f8ff',
         gold: 'ffd700',
         goldenrod: 'daa520',
         gray: '808080',
         grey: '808080',
         green: '008000',
         greenyellow: 'adff2f',
         honeydew: 'f0fff0',
         hotpink: 'ff69b4',
         indianred: 'cd5c5c',
         indigo: '4b0082',
         ivory: 'fffff0',
         khaki: 'f0e68c',
         lavender: 'e6e6fa',
         lavenderblush: 'fff0f5',
         lawngreen: '7cfc00',
         lemonchiffon: 'fffacd',
         lightblue: 'add8e6',
         lightcoral: 'f08080',
         lightcyan: 'e0ffff',
         lightgoldenrodyellow: 'fafad2',
         lightgray: 'd3d3d3',
         lightgrey: 'd3d3d3',
         lightgreen: '90ee90',
         lightpink: 'ffb6c1',
         lightsalmon: 'ffa07a',
         lightseagreen: '20b2aa',
         lightskyblue: '87cefa',
         lightslategray: '778899',
         lightslategrey: '778899',
         lightsteelblue: 'b0c4de',
         lightyellow: 'ffffe0',
         lime: '00ff00',
         limegreen: '32cd32',
         linen: 'faf0e6',
         magenta: 'ff00ff',
         maroon: '800000',
         mediumaquamarine: '66cdaa',
         mediumblue: '0000cd',
         mediumorchid: 'ba55d3',
         mediumpurple: '9370db',
         mediumseagreen: '3cb371',
         mediumslateblue: '7b68ee',
         mediumspringgreen: '00fa9a',
         mediumturquoise: '48d1cc',
         mediumvioletred: 'c71585',
         midnightblue: '191970',
         mintcream: 'f5fffa',
         mistyrose: 'ffe4e1',
         moccasin: 'ffe4b5',
         navajowhite: 'ffdead',
         navy: '000080',
         oldlace: 'fdf5e6',
         olive: '808000',
         olivedrab: '6b8e23',
         orange: 'ffa500',
         orangered: 'ff4500',
         orchid: 'da70d6',
         palegoldenrod: 'eee8aa',
         palegreen: '98fb98',
         paleturquoise: 'afeeee',
         palevioletred: 'db7093',
         papayawhip: 'ffefd5',
         peachpuff: 'ffdab9',
         peru: 'cd853f',
         pink: 'ffc0cb',
         plum: 'dda0dd',
         powderblue: 'b0e0e6',
         purple: '800080',
         red: 'ff0000',
         rosybrown: 'bc8f8f',
         royalblue: '4169e1',
         saddlebrown: '8b4513',
         salmon: 'fa8072',
         sandybrown: 'f4a460',
         seagreen: '2e8b57',
         seashell: 'fff5ee',
         sienna: 'a0522d',
         silver: 'c0c0c0',
         skyblue: '87ceeb',
         slateblue: '6a5acd',
         slategray: '708090',
         slategrey: '708090',
         snow: 'fffafa',
         springgreen: '00ff7f',
         steelblue: '4682b4',
         tan: 'd2b48c',
         teal: '008080',
         thistle: 'd8bfd8',
         tomato: 'ff6347',
         turquoise: '40e0d0',
         violet: 'ee82ee',
         wheat: 'f5deb3',
         white: 'ffffff',
         whitesmoke: 'f5f5f5',
         yellow: 'ffff00',
         yellowgreen: '9acd32',
         transparent: '00000000'
   };// colorButton colors


   // TODO: move to separate file
   let EVEColorButton = Button.extend("rootui5.eve7.controller.EVEColorButton", {
      // when default value not specified - openui tries to load custom
      renderer: {}, // ButtonRenderer.render,

      metadata: {
         properties: {
            background: 'string'
         }
      },

      onAfterRendering: function() {
         this.$().children().css("background-color", this.getBackground());
      }

   });

    let EVEColorPopup = ColorPalettePopover.extend("rootui5.eve7.controller.EVEColorPopup", {
        // when default value not specified - openui tries to load custom
        defaultColors : ['gold','darkorange', 'indianred','rgb(102,51,0)', 'cyan',// 'magenta'
                             'blue', 'lime', 'gray','slategray','rgb(204, 198, 170)',
                             'white', 'black','red' , 'rgb(102,154,51)', 'rgb(200, 0, 200)'],

        parseRGB : function(val) {
            let rgb, regex = /rgb\((\d+)\,\s?(\d+)\,\s?(\d+)\)/,
                found = val.match(regex);
            if (found) {
                console.log("match color ", found);
                rgb = { r: found[1], g: found[2], b: found[3] };
            } else {
                let hex = UI5PopupColors[val];

                // Expand shorthand form (e.g. "03F") to full form (e.g. "0033FF")
                let shorthandRegex = /^#?([a-f\d])([a-f\d])([a-f\d])$/i;

                hex = hex.replace(shorthandRegex, function(m, r, g, b) {
                    return r + r + g + g + b + b;
                });

                rgb = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);

                rgb = rgb ? { r: parseInt(rgb[1], 16), g: parseInt(rgb[2], 16), b: parseInt(rgb[3], 16) } : null;
            }
            return rgb;
        }

    });

   let GedController = Controller.extend("rootui5.eve7.controller.Ged", {

      onInit : function() {
         this.oModel = new JSONModel({ title: "GED title", "widgetlist" : [] });
         this.getView().setModel(this.oModel, "ged");

         this.ged_visible = false;
         this.ged_id = -1;
      },

      onExit : function() {
      },

      setManager: function(mgr) {
         this.mgr = mgr;
      },

      isGedVisible : function() {
         return this.ged_visible;
      },

      closeGedEditor: function() {
         if (this.ged_visible) {
            let prnt = this.getView().getParent();
            if (prnt) prnt.removeItem(this.getView());
            this.ged_visible = false;
         }

         this.ged_id = -1;
         this.editorElement = null;
      },

      showGedEditor: function(sumSplitter, elementId) {

         if (this.ged_visible && (elementId == this.ged_id))
            return this.closeGedEditor();

         let editorElement = this.mgr ? this.mgr.GetElement(elementId) : null;
         if (!editorElement)
            return this.closeGedEditor();

         if (!this.ged_visible)
            sumSplitter.addItem(this.getView());

         this.ged_id = elementId;
         this.ged_visible = true;

         this.editorElement = editorElement;

         let title = this.editorElement.fName + " (" +  this.editorElement._typename.substring(20) + " )" ;
         this.oModel.setProperty("/title", title);
         this.buildEditor();
      },

      buildEditor: function() {
         let gedFrame =  this.getView().byId("GED");
         gedFrame.unbindElement();
         gedFrame.destroyContent();
         this.secSelectList = 0;

         let t = this.editorElement._typename;
         if (t.indexOf("ROOT::Experimental::")==0) t = t.substring(20);
         let fn = "build" + t + "Setter";
         if (typeof this[fn] === "function")
            this[fn](this.editorElement);
         else
            this.buildREveElementSetter(this.editorElement);
      },

      buildREveElementSetter : function(el)
      {
         this.makeBoolSetter(el.fRnrSelf, "RnrSelf");
         this.makeBoolSetter(el.fRnrChildren, "RnrChildren");
         this.makeColorSetter(el.fMainColor, "MainColor");
      },

      buildREveSelectionSetter : function(el)
      {
         this.makeColorSetter(el.fVisibleEdgeColor, "VisibleEdgeColor");
         this.makeColorSetter(el.fHiddenEdgeColor, "HiddenEdgeColor");
      },

      buildREveJetConeSetter : function(el)
      {
         this.makeBoolSetter(el.fRnrSelf, "RnrSelf");
         this.makeBoolSetter(el.fRnrChildren, "RnrChildren");
         this.makeColorSetter(el.fMainColor, "MainColor");
         this.makeNumberSetter(el.fNDiv, "NDiv");
      },

      buildREveTextSetter : function(el)
      {
         this.buildREveElementSetter(el);
         // write editor only for screen coordinates
         this.makeStringSetter(el.fText, "Text");
         if (el.fMode) {
            let gedFrame = this.getView().byId("GED");
            this.makeNumberSetter(el.fFont, "FontType", "SetFont");
            this.makeNumberSetter(el.fFontSize, "FontSize");
            this.makeNumberSetter(el.fPosX, "PosX", "SetPosX");
            this.makeNumberSetter(el.fPosY, "PosY", "SetPosY");
         }
      },

      // REveSMorph. The Tx, Cx, Rz ([-2, 2]) and extent ([0, 1]) sliders match
      // the clamps in the REveSMorph setters; the tessellation and texture
      // sliders cover less than their clamps. Keep them in step by hand.
      buildREveSMorphSetter : function(el)
      {
         this.buildREveElementSetter(el);

         this.makeSliderSetter(el.fTLevel, "TLevel", null, {min: 2, max: 100, step: 1});
         this.makeSliderSetter(el.fPLevel, "PLevel", null, {min: 3, max: 100, step: 1});

         this.makeSliderSetter(el.fTx, "Tx", null,
            {min: -2, max: 2, step: 0.01, tip: "Twist of phi, proportional to cos(theta)"});
         this.makeSliderSetter(el.fCx, "Cx", null,
            {min: -2, max: 2, step: 0.01, tip: "Radial convergence, proportional to cos(theta)"});
         this.makeSliderSetter(el.fRz, "Rz", null,
            {min: -2, max: 2, step: 0.01, tip: "Shear about z, proportional to the polar coordinate"});

         this.makeSliderSetter(el.fThetaMin,  "ThetaMin",  null, {min: 0, max: 1, step: 0.001});
         this.makeSliderSetter(el.fThetaMax,  "ThetaMax",  null, {min: 0, max: 1, step: 0.001});
         this.makeSliderSetter(el.fPhiMean,   "PhiMean",   null, {min: 0, max: 1, step: 0.001});
         this.makeSliderSetter(el.fPhiRange,  "PhiRange",  null, {min: 0, max: 1, step: 0.001,
            tip: "1 closes the seam; below that the surface is an open patch"});

         this.makeBoolSetter(el.fEquiSurf, "EquiSurf");

         this.makeSliderSetter(el.fTexXC, "TexXC", null,
            {min: -8, max: 8, step: 0.05, tip: "Texture wraps per turn in phi"});
         this.makeSliderSetter(el.fTexYC, "TexYC", null,
            {min: -8, max: 8, step: 0.05, tip: "Texture wraps per sweep in theta"});
         this.makeSliderSetter(el.fTexX0, "TexX0", null, {min: -2, max: 2, step: 0.01});
         this.makeSliderSetter(el.fTexY0, "TexY0", null, {min: -2, max: 2, step: 0.01});
         this.makeSliderSetter(el.fTexYOff, "TexYOff", null,
            {min: -1, max: 1, step: 0.01, tip: "Shift u per whole v, for a brick bond"});
      },

      buildREveTrackSetter : function(el)
      {
         this.buildREveElementSetter(el);
         this.makeNumberSetter(el.fLineWidth, "LineWidth");
      },

      buildREveTrackSetSetter : function(el)
      {
         this.buildREveElementSetter(el);
         this.makeNumberSetter(el.fLineWidth, "LineWidth");
         this.makeBoolSetter(el.fScreenWidth, "Width in pixels", "SetScreenWidth",
            { tip: "On, the line width is in screen pixels and stays the same "
                 + "at any distance. Off, it is in world units, and the lines "
                 + "get thinner with distance like the geometry." });
         this.makeNumberSetter(el.fSamples, "Samples");

         // The slider bounds are the set's limits over its strokes, fLimPt and
         // fLimEta, rounded outwards by REveTrackSet::WriteCoreJson().
         this.makeRangeSliderSetter(el.fMinPt, el.fMaxPt, "pT range", "SelectByPt",
            { min: 0, max: el.fLimPt, step: 0.1, tip: "Show the tracks with pT in this range, in GeV." });
         this.makeRangeSliderSetter(el.fMinEta, el.fMaxEta, "eta range", "SelectByEta",
            { min: -el.fLimEta, max: el.fLimEta, step: 0.05, tip: "Show the tracks with eta in this range." });
      },

      buildREveViewerSetter: function(el)
      {
         // AxesType is a three-value enum, REveViewer::EAxesType, so it gets a
         // selector rather than a checkbox.
         this.makeAxesTypeSelector(el);
         // Shown whatever AxesType is: the panel is built on viewer selection,
         // not on an AxesType change, so hidden rows would stay hidden after
         // the axes are switched on.
         //
         // The axis sliders cover less than the server clamps (SetAxesAtten takes
         // [-4, 8]), and their tooltips say where the useful values are.
         this.makeSliderSetter(el.AxesAtten, "AxesAtten", "SetAxesAtten",
                               { min: 0, max: 4, step: 0.2, tickmarks: false,
                                 tip: "Label shrink with distance. 0 = constant "
                                    + "pixel size, 1 = realistic (shrinks exactly "
                                    + "like geometry), above that exaggerates. The "
                                    + "setter clamps to [-4, 8], so inverse "
                                    + "perspective -- far labels largest -- is "
                                    + "reachable from a macro or a MIR, just not "
                                    + "from this slider." });
         this.makeSliderSetter(el.AxesFontSize, "AxesFontSize", "SetAxesFontSize",
                               { min: 0.004, max: 0.05, step: 0.001,
                                 tip: "Label height as a fraction of the viewport. "
                                    + "0.015 is the default and about the smallest "
                                    + "that stays crisp; by 0.05 the labels of a "
                                    + "box axis start to meet." });
         this.makeSliderSetter(el.TooltipFontSize, "TooltipFontSize",
                               "SetTooltipFontSize",
                               { min: 0.004, max: 0.05, step: 0.001,
                                 tip: "Hover-tooltip label height, as a fraction "
                                    + "of the viewport. Separate from the axis "
                                    + "size because a tooltip is read, where an "
                                    + "axis number is only glanced at." });
         this.makeSliderSetter(el.TooltipAlpha, "TooltipAlpha", "SetTooltipAlpha",
                               { min: 0, max: 1, step: 0.05,
                                 tip: "Opacity of the plate behind the tooltip "
                                    + "and kept annotations. 0 leaves the text "
                                    + "floating on the scene, 1 hides whatever "
                                    + "is behind it." });
         this.makeBoolSetter(el.BlackBg, "BlackBackground");

         // Motion settings, in a collapsed panel since they matter only while
         // something moves:
         //
         //   RenderMaxHz        how often the result is drawn
         //   ExtrapolateMotion  whether anything is drawn between updates
         let motion = new sap.m.Panel({
            headerText: "Motion",
            expandable: true,
            expanded: false,
            width: "100%"
         });
         this.getView().byId("GED").addContent(motion);

         this.makeSliderSetter(el.RenderMaxHz, "RenderMaxHz", null,
            {min: 0, max: 120, step: 1,
             tip: "Animation redraws per second. 0 is uncapped -- every display frame."},
            motion);
         this.makeBoolSetter(el.ExtrapolateMotion, "ExtrapolateMotion", null, null, motion);

         // camera type selector
         this.makeCameraTypeSelector(el);
      },

      buildREveDataCollectionSetter : function(el)
      {
         this.makeBoolSetter(el.fRnrSelf, "RnrSelf");
         this.makeColorSetter(el.fMainColor, "MainColor");
         this.makeStringSetter(el.fFilterExpr, "FilterExpr");
      },
      buildREveDataItemListSetter : function(el)
      {
         let pthis = this;
         let gedFrame =  this.getView().byId("GED");
         let list = new sap.m.List({});
         this.secSelectList = list;

         list.addStyleClass("eveSummaryItem");
	 list.setMode("MultiSelect");
	 list.setIncludeItemInSelection(true);
	 list.addStyleClass("eveNoSelectionCheckBox");
         let citems = el.items;

         // CAUTION! This state is only valid for the last click event.
	 // If the next itemPress is triggered by a keyboard or touch event, it will still
	 // read this outdated ctrlKeyPressed information!!
	 // So ALL events causing itemPress must clear/set ctrlKeyPressed
	 // or ctrlKeyPressed must be reset to false after a short timeout.
	 //
	 // Also, it is not tested whether for all types of events, the direct browser
	 // event is coming BEFORE the itemPress event handler invocation!
         let ctrlKeyPressed = false;
         list.attachBrowserEvent("click", function(e) {
	    ctrlKeyPressed = e.ctrlKey;
	 });

         let lastLabel = "item_"+ (citems.length -1)
         let makeItem = function(i) {
            let iid = "item_"+ i;
            let fout = citems[i].fFiltered;
	    let item  = new sap.m.CustomListItem( iid, {type:sap.m.ListType.Active});
	    item.addStyleClass("sapUiTinyMargin");

            // item info
	    let label = new sap.m.Label({text: iid});
            label.addStyleClass("sapUiTinyMarginBeginEnd");

            // rnr self
	    let rb = new mCheckBox({
               selected: citems[i].fRnrSelf,
               text: "RnrSelf",
               select: function(oEvent)
               {
                  let value = oEvent.getSource().getSelected();
                  let mir =  "SetItemVisible( " + i + ", " + value + " )";
                  pthis.mgr.SendMIR(mir, el.fElementId, el._typename );
               }
            });

            rb.addStyleClass("sapUiTinyMarginEnd");

            let col_widget = new EVEColorButton( {
               icon : "sap-icon://palette",
               background: EVE.JSR.getColor(citems[i].fColor),
               press: function () {
                  let oCPPop = new EVEColorPopup( {
                     colorSelect: function(event) {
                        let rgb = this.parseRGB(event.getParameters().value);
                        let mir = "SetItemColorRGB(" + i + ", " + rgb.r + ", " + rgb.g +  ", " + rgb.b + ")";
                        pthis.mgr.SendMIR(mir, el.fElementId, el._typename );
                        // console.log("color mir -  .... ", mir);
                     }
                  });
                  oCPPop.openBy(this);
               }
            });
            col_widget.addStyleClass("sapUiTinyMarginBeginEnd");
            if (fout){
               label.addStyleClass("eveTableCellUnfiltered");
               rb.setEnabled(false);
               col_widget.setEnabled(false);
            }

            let box = new sap.m.HBox({
               items : [ label, rb, col_widget ]
            });

            item.addContent(box);
            list.addItem(item);

         };

         for (let i = 0; i < citems.length; ++i ) {
            if (!citems[i].fFiltered)
               makeItem(i);
         }
         for (let i = 0; i < citems.length; ++i ) {
            if (citems[i].fFiltered)
               makeItem(i);
         }
         list.attachItemPress(function(oEvent) {
	    let p = oEvent.getParameters("item");
	    let idx = p.listItem.sId.substring(5);
            let secIdcs = [idx];
            let is_multi = false;

            if(!ctrlKeyPressed)
	    {
	       let selected = list.getSelectedItems();
	       console.log("selected items ", selected, "idx = ",  idx);
	       for (let s = 0; s < selected.length; s++) {
		  if (selected[s].sId !=  p.listItem.sId)
		     list.setSelectedItem(selected[s], false);
	       }
	    }
            let fcall = "ProcessSelectionStr(" + pthis.mgr.global_selection_id + `, ${is_multi}, true`;
                              fcall += ", \"" + secIdcs.join(", ")  + " \"";
                              fcall += ")";
                              pthis.mgr.SendMIR(fcall, el.fElementId, el._typename);

	 });
         gedFrame.addContent(list);
      },

      buildREveCaloDataHistSetter : function(el)
      {
         let si = el.sliceInfos;

         for (let i = 0; i < si.length; i++)
         {
            let pthis = this;
            let col_widget = new EVEColorButton( {
               background: EVE.JSR.getColor(si[i].color),
               press: function () {
                  let oCPPop = new EVEColorPopup( {
                     colorSelect: function(event) {
                        let rgb = this.parseRGB(event.getParameters().value);
                        let mir = "SetSliceColor(" + i + ", TColor::GetColor(" + rgb.r + ", " + rgb.g +  ", " + rgb.b + "))";
                        console.log("color mir -  .... ", mir);
                        pthis.mgr.SendMIR(mir, pthis.editorElement.fElementId, pthis.editorElement._typename);
                     }
                  });
                  oCPPop.openBy(this);
               }
            });

            let name = si[i].name;
            let label = new mText({ text:name });
            label.addStyleClass("sapUiTinyMargin");

            let cx = new mText({ text:"Color:"});
            cx.addStyleClass("sapUiTinyMargin");

            let fx = new mText({ text:"Threshold:"});
            fx.addStyleClass("sapUiTinyMargin");

            let in_widget = new mStepInput({
               displayValuePrecision: 3,
               min : 0,
               value:  si[i].threshold,
               step : 0.1,
               change: function (event)
               {
                  let mir =  "SetSliceThreshold( " + i + ", " + event.getParameter("value") + " )";
                  pthis.mgr.SendMIR(mir, pthis.editorElement.fElementId, pthis.editorElement._typename );
               }
            });
            in_widget.setWidth("100px");
            let frame = new HorizontalLayout({
               content : [label, cx, col_widget, fx, in_widget ]
            });
            let gedFrame =  this.getView().byId("GED");
            gedFrame.addContent(frame);
         }
      },

      buildREveBoxSetSetter : function(el)
      {
         this.buildREveElementSetter(el);
         this.makeBoolSetter(el.coneCap, "DrawConeCap");
      },
   
      buildREveRGBAPaletteSetter: function (el) {
         let  gedFrame =  this.getView().byId("GED");

         // fix color
         this.makeBoolSetter(el.fixRng, "FixColorRange");
         this.makeBoolSetter(el.interpolate, "Interpolate");

         // modes
         var sheetNames = { myList: [{ Name: "Cut", Key: 0 }, { Name: "Mark", Key: 1 },{ Name: "Clip", Key : 2 }, { Name: "Wrap", Key : 3 } ] };
         var sheets = new sap.ui.model.json.JSONModel(sheetNames);

         // underflow
         {
            let oa_label = new mText({ text: "UnderFlowAction" });
            gedFrame.addContent(oa_label);
            let comboBox = new sap.m.ComboBox({
               showSecondaryValues: true,
               items: {
                  path: "/myList",
                  template: new sap.ui.core.ListItem({ key: "{Key}", text: "{Name}" })
               },

               selectionChange: function (oControlEvent) {
                  var oSelectedItem = oControlEvent.getParameter("selectedItem");
                  oSelectedItem = oSelectedItem.getKey();
                  let mir = "SetUnderflowAction(" + oSelectedItem + ")";
                  gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename);
               }
            });
            comboBox.setModel(sheets);
            let ci = comboBox.getItems();
            comboBox.setSelectedItem(el.uAction, true);

            let tagg = sheetNames.myList[el.uAction].Name;
            comboBox.setPlaceholder(tagg);
            gedFrame.addContent(comboBox);
         }
         this.makeColorSetter(el.uColor, "UnderColor", "SetUnderColorRGBA");

         // overflow
         {
            let oa_label = new mText({ text: "OverFlowAction" });
            gedFrame.addContent(oa_label);
            let comboBox = new sap.m.ComboBox({
               showSecondaryValues: true,
               items: {
                  path: "/myList",
                  template: new sap.ui.core.ListItem({ key: "{Key}", text: "{Name}" })
               },

               selectionChange: function (oControlEvent) {
                  var oSelectedItem = oControlEvent.getParameter("selectedItem");
                  oSelectedItem = oSelectedItem.getKey();
                  let mir = "SetOverflowAction(" + oSelectedItem + ")";
                  gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename);
               }
            });
            comboBox.setModel(sheets);
            let ci = comboBox.getItems();
            let tagg = sheetNames.myList[el.oAction].Name;
                        comboBox.setPlaceholder(tagg);
            comboBox.setSelectedItem(el.oAction, true);

            gedFrame.addContent(comboBox);
         }
         this.makeColorSetter(el.oColor, "OverColor", "SetOverColorRGBA");

         // range
         let label = new mText({ text: "Range" });
         label.addStyleClass("sapUiTinyMargin");
         gedFrame.addContent(label);

         let gcm = this;
         let s = new sap.m.RangeSlider({
            min:el.lowLimit,
            max:el.highLimit,
            enableTickmarks: true,
            width: "80%",
            scale: new sap.m.ResponsiveScale({tickmarksBetweenLabels: 5}),
            range: [el.min, el.max],
            liveChange: function (oControlEvent) { // change range
               // AMT tmp workaround / event queue not enabled
               if (gcm.mgr.busyProcessingChanges)
                   return;
               
               let minv = this.getValue();
               let maxv = this.getValue2();
               let mir = "SetMinMax(" + minv + "," + maxv + ")";
               gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename );
            },
            change: function (oControlEvent) { // change only min or max side
               // AMT tmp workaround / event queue not enabled
               if (gcm.mgr.busyProcessingChanges)
               return;
               let minv = this.getValue();
               let maxv = this.getValue2();
               let mir = "SetMinMax(" + minv + "," + maxv + ")";
               gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename );
            }
         });

         gedFrame.addContent(s);
      },

      /** A checkbox, sent as funcName(true) or funcName(false). opts.tip goes on
       * the label and on the checkbox. */
      makeBoolSetter : function(val, labelName, funcName, opts, gedFrame)
      {
         if (!gedFrame)
            gedFrame =  this.getView().byId("GED");


         if (!funcName)
            funcName = "Set" + labelName;
         opts = opts || {};

         let gcm = this;
         let widget = new mCheckBox({
            selected: val,
            tooltip: opts.tip,

            select: function(oEvent)
            {
               console.log("Bool setter select event", oEvent.getSource());
               let value = oEvent.getSource().getSelected();
               let mir =  funcName + "( " + value + " )";
               gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename );
            }
         });

         this.makeGedRow(labelName, widget, opts.tip, gedFrame);
      },

      makeColorSetter : function(val, labelName, funcName, gedFrame)
      {
         if (!gedFrame)
            gedFrame =  this.getView().byId("GED");

         if (!funcName)
            funcName = "Set" + labelName + "RGB";


         let pthis = this;
         let widget = new EVEColorButton( {
            icon: "sap-icon://palette",
            background: EVE.JSR.getColor(val),
            press: function () {
               let oCPPop = new EVEColorPopup( {
                  colors: this.defaultColors,
                  colorSelect: function(event) {
                     let rgb = this.parseRGB(event.getParameters().value);
                     let mir =  funcName + "((UChar_t)" + rgb.r + ", (UChar_t)" + rgb.g +  ", (UChar_t)" + rgb.b + ")";
                     pthis.mgr.SendMIR(mir, pthis.editorElement.fElementId, pthis.editorElement._typename);
                  }
               });
               oCPPop.openBy(this);
            }
         });

         let label = new mText({ text: labelName });
         label.addStyleClass("sapUiTinyMargin");

         let frame = new HorizontalLayout({
            content : [widget, label]
         });
         gedFrame.addContent(frame);
      },

      /** One row of the editor: a label in a fixed 130px column, then the
       * control, both vertically centred. The width must fit the longest label
       * in use, currently "ExtrapolateMotion", or rows wrap and go ragged. */
      makeGedRow : function(labelText, widget, tip, gedFrame) {
         if (!gedFrame)
            gedFrame = this.getView().byId("GED");

         let label = new mText({ text: labelText, width: "130px" });
         if (tip) label.setTooltip(tip);
         label.addStyleClass("sapUiTinyMarginBegin");

         let row = new sap.m.HBox({
            alignItems: "Center",
            items: [label, widget]
         });
         row.addStyleClass("sapUiTinyMarginBottom");
         gedFrame.addContent(row);
         return row;
      },

      /** The pieces makeSliderSetter() and makeRangeSliderSetter() share: the
       * bounds and step from opts, the readout format, the MIR sends and the
       * wheel. The arguments of a send are the text between the parentheses
       * of funcName(...). */
      makeSliderKit : function(funcName, opts)
      {
         let gcm = this;

         // How long the drag must pause before the value is sent: the HTimeout
         // user arg, which also sets the hover-highlight delay. 250 ms if unset,
         // as in GL.controller.
         let idle = this.mgr?.handle?.getUserArgs?.("HTimeout");
         if (idle === undefined || !(idle > 0)) idle = 250;

         // The editor can be closed under a gesture, by a full scene import
         // that arrives before the release.
         let send = (args) => {
            if (gcm.editorElement)
               gcm.mgr.SendMIR(funcName + "(" + args + ")",
                               gcm.editorElement.fElementId,
                               gcm.editorElement._typename);
         };

         const step = (opts.step !== undefined) ? opts.step : 0.05;
         // The bounds are cut to the seven significant digits of a float, as
         // the slider shows them under its ends: a float bound written to JSON
         // as 5.900000095367432 would otherwise appear with all its digits.
         const tidy = (v) => Number(Number(v).toPrecision(7));
         const min  = tidy((opts.min  !== undefined) ? opts.min  : 0);
         const max  = tidy((opts.max  !== undefined) ? opts.max  : 1);

         // Decimals shown, derived from the step: 0.2 gives one, 0.001 three.
         const dec = Math.max(0, -Math.floor(Math.log10(step)));

         return {
            min, max, step,

            // The readout text, which is also what the MIRs send, so the float
            // error of the step arithmetic does not reach the server.
            format: (v) => Number(v).toFixed(dec),

            // A fixed readout beside the slider. The sliders keep
            // showAdvancedTooltip off because UI5 leaves its value chip over
            // the handle after the drag ends.
            makeReadout: (text, width) => {
               let readout = new mText({ text: text, width: width, textAlign: "End" });
               readout.addStyleClass("sapUiTinyMarginBegin");
               return readout;
            },

            // liveChange: send once the drag pauses for `idle` ms. Sending on
            // every liveChange would be a round trip per step, and a font-size
            // change rebuilds label geometry on every client of the viewer.
            sendWhenIdle: (sl, args) => {
               gcm.beginInteraction();
               if (sl._ged_idle) clearTimeout(sl._ged_idle);
               sl._ged_idle = setTimeout(() => { delete sl._ged_idle; send(args); }, idle);
            },

            // Release: send at once and drop any pending idle send, so the
            // final value cannot be overtaken by a stale one still in flight.
            sendNow: (sl, args) => {
               if (sl._ged_idle) { clearTimeout(sl._ged_idle); delete sl._ged_idle; }
               send(args);
               gcm.endInteraction();
            },

            // A wheel bump is a gesture of its own.
            sendBump: (args) => {
               gcm.beginInteraction();
               send(args);
               gcm.endInteraction();
            },

            // The wheel moves a slider by one step, ten with shift, a hundred
            // with ctrl+shift, for exact values a drag cannot hit. Returns v
            // moved by the steps of the wheel event, on the step grid and
            // within the bounds.
            wheelValue: (ev, v) => {
               let mult = 1;
               if (ev.shiftKey && ev.ctrlKey) mult = 100;
               else if (ev.shiftKey)          mult = 10;

               const dir = (ev.deltaY < 0) ? 1 : -1;
               v += dir * step * mult;

               // Snap to the step grid, or repeated bumps accumulate the float
               // error until the readout shows something the step cannot express.
               v = min + Math.round((v - min) / step) * step;
               return Math.max(min, Math.min(max, v));
            },

            listenWheel: (slider, onWheel) => {
               slider.addEventDelegate({
                  onAfterRendering: function() {
                     const dom = slider.getDomRef();
                     if (!dom || dom._ged_wheel) return;
                     dom._ged_wheel = true;
                     // Not passive: the handler has to preventDefault, or the
                     // page scrolls under the pointer at the same time.
                     dom.addEventListener("wheel", (ev) => { ev.preventDefault(); onWheel(ev); },
                                          { passive: false });
                  }
               });
            }
         };
      },

      /** A bounded continuous value, as a slider with a numeric readout. The
       * slider shows the range and cannot leave it, so a server-side clamp never
       * contradicts what was entered. The MIR is sent when the drag pauses for
       * the idle delay, and again on release. */
      makeSliderSetter : function(val, labelName, funcName, opts, gedFrame)
      {
         if (!gedFrame)
            gedFrame = this.getView().byId("GED");
         if (!funcName)
            funcName = "Set" + labelName;
         opts = opts || {};

         const kit = this.makeSliderKit(funcName, opts);
         let readout = kit.makeReadout(kit.format(val), "42px");

         let slider = new sap.m.Slider({
            width: "150px",
            tooltip: opts.tip,

            min: kit.min,
            max: kit.max,
            step: kit.step,
            value: val,
            enableTickmarks: !!opts.tickmarks,
            showAdvancedTooltip: false,

            liveChange: function(event) {
               const v = event.getParameter("value");
               // The readout follows the handle at once, ahead of the held-back MIR.
               readout.setText(kit.format(v));
               kit.sendWhenIdle(event.getSource(), kit.format(v));
            },

            change: function(event) {
               const v = event.getParameter("value");
               readout.setText(kit.format(v));
               kit.sendNow(event.getSource(), kit.format(v));
            }
         });

         kit.listenWheel(slider, function(ev) {
            const v = kit.wheelValue(ev, slider.getValue());
            if (v === slider.getValue()) return;
            slider.setValue(v);
            readout.setText(kit.format(v));
            kit.sendBump(kit.format(v));
         });

         // The tip goes on the label as well as on the slider.
         this.makeGedRow(labelName,
                         new sap.m.HBox({ alignItems: "Center",
                                          items: [slider, readout] }),
                         opts.tip, gedFrame);
      },

      /** A bounded range, as a slider with two handles and a readout of both
       * ends, sent as funcName(lo, hi). It behaves as makeSliderSetter(): the
       * MIR goes when a drag pauses and on release, and the wheel moves the
       * handle nearer the pointer. */
      makeRangeSliderSetter : function(minVal, maxVal, labelName, funcName, opts, gedFrame)
      {
         if (!gedFrame)
            gedFrame = this.getView().byId("GED");
         opts = opts || {};

         const kit = this.makeSliderKit(funcName, opts);
         const format = (r) => kit.format(r[0]) + " \u2013 " + kit.format(r[1]);
         // The handles may cross in a drag; the range sent is ordered.
         const ordered = (r) => [Math.min(r[0], r[1]), Math.max(r[0], r[1])];
         const args = (r) => kit.format(r[0]) + ", " + kit.format(r[1]);
         let readout = kit.makeReadout(format([minVal, maxVal]), "76px");

         let slider = new sap.m.RangeSlider({
            width: "150px",
            tooltip: opts.tip,

            min: kit.min,
            max: kit.max,
            step: kit.step,
            range: [minVal, maxVal],
            enableTickmarks: !!opts.tickmarks,
            showAdvancedTooltip: false,

            liveChange: function(event) {
               const r = ordered(event.getParameter("range"));
               readout.setText(format(r));
               kit.sendWhenIdle(event.getSource(), args(r));
            },

            change: function(event) {
               const r = ordered(event.getParameter("range"));
               readout.setText(format(r));
               kit.sendNow(event.getSource(), args(r));
            }
         });

         kit.listenWheel(slider, function(ev) {
            let r = ordered(slider.getRange());

            // The value under the pointer picks the handle. When the two
            // coincide, the one on the pointer's side moves.
            const inner = slider.getDomRef("inner") || slider.getDomRef();
            const box = inner.getBoundingClientRect();
            const at = kit.min + (ev.clientX - box.left) / box.width * (kit.max - kit.min);
            const k = (r[0] === r[1]) ? (at > r[1] ? 1 : 0)
                                      : (Math.abs(at - r[1]) < Math.abs(at - r[0]) ? 1 : 0);

            // A handle stops at the other one rather than passing it.
            let v = kit.wheelValue(ev, r[k]);
            v = (k === 0) ? Math.min(v, r[1]) : Math.max(v, r[0]);
            if (v === r[k]) return;
            r[k] = v;

            slider.setRange(r);
            readout.setText(format(r));
            kit.sendBump(args(r));
         });

         // The tip goes on the label as well as on the slider.
         this.makeGedRow(labelName,
                         new sap.m.HBox({ alignItems: "Center",
                                          items: [slider, readout] }),
                         opts.tip, gedFrame);
      },

      makeNumberSetter : function(val, labelName, funcName, gedFrame)
      {
         if (!gedFrame)
            gedFrame =  this.getView().byId("GED");

         if (!funcName)
            funcName = "Set" + labelName;

         let gcm = this;
         // The last value sent, which an emptied field returns to: the server
         // cannot parse a call without its argument.
         let last = val;
         let widget = new mInput({
            value: val,
            change: function (event)
            {
               let value = event.getParameter("value");
               if (String(value).trim() === "") {
                  event.getSource().setValue(last);
                  return;
               }
               last = value;
               let mir =  funcName + "(" + value + " )";
               gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename );
            }
         });
         widget.setType(sap.m.InputType.Number);
         widget.setWidth("160px");
         this.makeGedRow(labelName, widget, null, gedFrame);
         return widget;
      },

      makeStringSetter : function(val, labelName, funcName, gedFrame)
      {
         if (!gedFrame)
            gedFrame =  this.getView().byId("GED");

         if (!funcName)
            funcName = "Set" + labelName;

         let gcm = this;
         let widget = new mInput({
            value: val,
            change: function (event)
            {
               let value = event.getParameter("value");
               let mir =  funcName + "( \"" + value + "\" )";
               gcm.mgr.SendMIR(mir, gcm.editorElement.fElementId, gcm.editorElement._typename );
            }
         });
         widget.setType(sap.m.InputType.String);
         widget.setWidth("250px"); // AMT this should be handled differently

         let label = new mText({ text: labelName });
         label.addStyleClass("sapUiTinyMargin");

         let frame = new HorizontalLayout({
            content : [widget, label]
         });
         gedFrame.addContent(frame);
      },

      updateGED: function(elementId) {
         if ( ! (this.ged_visible && this.editorElement &&
                 this.editorElement.fElementId == elementId)) return;

         // buildEditor() destroys and recreates every control, so a rebuild
         // during a drag would reset the slider to the last streamed value.
         // Defer it until the gesture ends; see beginInteraction().
         if (this.interacting) { this.rebuild_pending = true; return; }

         this.buildEditor();
      },

      /** Hold off editor rebuilds for the duration of a gesture. */
      beginInteraction: function() {
         this.interacting = true;
         if (this._interaction_timer) {
            clearTimeout(this._interaction_timer);
            delete this._interaction_timer;
         }
      },

      /** End of gesture. The delay covers the server's echo of the last value,
        * which would otherwise arrive just after the guard lifted and rebuild
        * anyway. */
      endInteraction: function() {
         let gcm = this;
         if (this._interaction_timer) clearTimeout(this._interaction_timer);
         this._interaction_timer = setTimeout(function() {
            delete gcm._interaction_timer;
            gcm.interacting = false;
            if (gcm.rebuild_pending) {
               gcm.rebuild_pending = false;
               if (gcm.ged_visible && gcm.editorElement) gcm.buildEditor();
            }
         }, 400);
      },

      updateSecondarySelectionGED:function(elementId, sec_idcs) {
         if (this.secSelectList)
         {
            if (this.editorElement.fElementId == elementId){
               let selected = this.secSelectList.getSelectedItems();
               for (let s = 0; s < selected.length; s++)
                  this.secSelectList.setSelectedItem(selected[s], false);
      
               for (let i =0; i < sec_idcs.length; ++i) {
                  let sid = "item_"+sec_idcs[i];
                  this.secSelectList.setSelectedItemById(sid, true);
               }
            }
            else
               this.secSelectList.removeSelections();
         }
      }, 
      
      makeCameraTypeSelector: function(viewer) {
         let gedFrame = this.getView().byId("GED");
         let gcm = this;
         
         let cameraTypes = [
            { key: 0, text: "Perspective XOZ" },
            { key: 1, text: "Perspective YOZ" },
            { key: 2, text: "Perspective XOY" },
            { key: 3, text: "Orthographic XOY" },
            { key: 4, text: "Orthographic XOZ" },
            { key: 5, text: "Orthographic ZOY" },
            { key: 6, text: "Orthographic ZOX" },
            { key: 7, text: "Orthographic XnOY" },
            { key: 8, text: "Orthographic XnOZ" },
            { key: 9, text: "Orthographic ZnOY" },
            { key: 10, text: "Orthographic ZnOX" }
         ];
         
         let currentCamera = null;
         let currentType = 0;
         
         if (viewer.fCameraId) {
            currentCamera = this.mgr.GetElement(viewer.fCameraId);
            if (currentCamera && currentCamera.fType !== undefined) {
               currentType = currentCamera.fType;
            }
         }
         
         let cameraModel = new sap.ui.model.json.JSONModel({
            types: cameraTypes
         });
         
         let comboBox = new sap.m.ComboBox({
            width: "100%",
            selectedKey: currentType.toString(),
            items: {
               path: "/types",
               template: new sap.ui.core.ListItem({
                  key: "{key}",
                  text: "{text}"
               })
            },
            selectionChange: function(oEvent) {
               let selectedItem = oEvent.getParameter("selectedItem");
               if (selectedItem) {
                  let selectedType = parseInt(selectedItem.getKey());
                  gcm.onCameraTypeChange(viewer, selectedType);
               }
            }
         });
         
         comboBox.setModel(cameraModel);
         
         gcm.makeGedRow("Camera Type", comboBox, null, gedFrame);
      },
      
      /** Axis style: none, from the origin, or a box round the scene. Keys are
       * REveViewer::EAxesType values and go straight to SetAxesType(int). */
      makeAxesTypeSelector: function(viewer) {
         let gedFrame = this.getView().byId("GED");
         let gcm = this;

         let current = viewer.AxesType ? viewer.AxesType : 0;

         // sap.m.Select rather than sap.m.ComboBox: a closed set needs no text
         // field, and a ComboBox's editable value can disagree with selectedKey.
         // The items are a plain array, so there is no model binding to sync.
         let sel = new sap.m.Select({
            // Fixed width, enough for the longest item plus the arrow.
            width: "110px",
            items: [
               new sap.ui.core.Item({ key: "0", text: "None" }),
               new sap.ui.core.Item({ key: "1", text: "Origin" }),
               new sap.ui.core.Item({ key: "2", text: "Box" })
            ],
            selectedKey: current.toString(),
            change: function(oEvent) {
               let item = oEvent.getParameter("selectedItem");
               if (item)
                  gcm.mgr.SendMIR("SetAxesType(" + parseInt(item.getKey()) + ")",
                                  viewer.fElementId, viewer._typename);
            }
         });

         this.makeGedRow("Axes", sel,
                         "None, rays from the origin, or a box round the scene.",
                         gedFrame);
      },

      onCameraTypeChange: function(viewer, newCameraType) {
      let mir = "SetCameraType(" + newCameraType + ")";
      this.mgr.SendMIR(mir, viewer.fElementId, viewer._typename);
      },
      
      getCameraList: function() {
         let cameras = [];
         
         if (this.mgr && this.mgr.childs && this.mgr.childs.length > 0) {
            let world = this.mgr.childs[0];
            
            if (world.childs) {
               for (let child of world.childs) {
                  if (child.fName === "Cameras" && child.childs) {
                     cameras = child.childs;
                     break;
                  }
               }
            }
         }
         
         return cameras;
      }
      
   });
      
   GedController.canEditClass = function(typename) {
      return true;
   };

   /** Return method to toggle rendering self */
   GedController.GetRnrSelfMethod = function(typename) {
      let desc = this.canEditClass(typename);
      if (desc)
         for (let k=0;k<desc.length;++k)
            if ((desc[k].member == "fRnrSelf") && desc[k].name)
               return "Set" + desc[k].name;

      return "SetRnrSelf";
   }

   return GedController;

});
