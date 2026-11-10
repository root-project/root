/// @file ElementMaker.js
/// Maker classes: what the client does with an element's render data, one
/// class per `rnr_func`, the name the server sends in `render_data`.
///
/// A maker class has two halves. The static half is per element and shared by
/// every viewer: EveManager calls it to read the element's block from the
/// scene's binary message, to apply a kCBRenderEntries change and to let go of
/// the data when the element is removed. The instance half is per element and
/// viewer: EveScene constructs one for each drawing, and it builds the drawing,
/// updates it in place, and answers picking and selection as the control
/// object does.

sap.ui.define(['rootui5/eve7/lib/RenderData'], function(RenderData) {

   "use strict";

   // rnr_func -> maker class. A backend registers its classes when its module
   // loads.
   const kRegistry = new Map();

   class ElementMaker {

      //------------------------------------------------------------------------
      // Registry
      //------------------------------------------------------------------------

      /** Make `cls` the maker of elements whose render data names `name` as
        * rnr_func. */
      static register(name, cls) { kRegistry.set(name, cls); }

      /** The maker class registered for `name`, or undefined. */
      static get(name) { return kRegistry.get(name); }

      /** The class whose static half handles render data `rd`: the one
        * registered for its rnr_func, else ElementMaker. The registry is
        * filled when the backend's maker module loads, which is after the
        * first scene stream, since every scene streams on connect, before any
        * GL viewer exists. So the elements of that stream are read by the
        * defaults here, as is every rnr_func without a class. */
      static forRenderData(rd) {
         return (rd && kRegistry.get(rd.rnr_func)) || ElementMaker;
      }

      //------------------------------------------------------------------------
      // Static half: per element, the same for every viewer
      //------------------------------------------------------------------------

      /** Read the entries of render data `rd` from `rawdata`, the block that
        * starts at byte `base`, and set the old vtxBuff, nrmBuff and idxBuff
        * from them. Returns the block's end. The old fields are set even when
        * reading throws, for the entries read before the failure. */
      static ingest(rd, rawdata, base) {
         try {
            return RenderData.readEntries(rd, rawdata, base);
         } finally {
            RenderData.setCompatibilityArrays(rd);
         }
      }

      /** Apply `delta`, the render data of a kCBRenderEntries change, to the
        * element's render data `rd`. Returns the tags applied. */
      static merge(rd, delta) {
         return RenderData.mergeEntries(rd, delta);
      }

      /** The element that owns render data `rd` is removed, or its render
        * data is replaced. Each entry lets go of entry.gpu, the attribute or
        * texture it became, so the render data does not keep it alive. JS
        * arrays need nothing more; memory that is not garbage-collected
        * would be freed here. */
      static release(rd) {
         if (!rd || !rd.entries) return;
         for (const tag in rd.entries)
            delete rd.entries[tag].gpu;
      }

      //------------------------------------------------------------------------
      // Instance half: per element and viewer
      //------------------------------------------------------------------------

      /** The maker of element `el`'s drawing in EveScene `scene`. EveScene
        * sets `obj3d` once build() has returned the drawing. */
      constructor(scene, el) {
         this.scene = scene;
         this.el = el;
         this.obj3d = null;
      }

      /** Build the drawing from render data `rd`. Returns it, or null when
        * the element does not draw. */
      build(/* rd */) {
         return null;
      }

      /** The element's core JSON changed. Returns true when the drawing was
        * updated in place, false to have the scene rebuild it. */
      refresh() {
         return false;
      }

      /** The entries named in `tags` have new arrays, see merge(). Each goes
        * into the texture or attribute it became, entry.gpu, which re-uploads
        * it. Returns false, to have the scene rebuild the drawing from the
        * render data, when an entry became nothing. */
      updateEntries(tags) {
         const entries = this.el.render_data.entries;
         let ok = true;
         for (const tag of tags) {
            const e = entries[tag];
            const g = e && e.gpu;
            if (!g)
               ok = false;
            else if ('image' in g && !('divisor' in g))
               g.image = e.array;
            else
               g.array = e.array;
         }
         return ok;
      }

      /** The drawing is dropped: the element is removed, rebuilt or no longer
        * draws, or the scene is redrawn. */
      dispose() {
      }

      //------------------------------------------------------------------------
      // Control: picking and selection, as EveElemControl over the drawing.
      // A pickable drawing returns its maker from get_ctrl.
      //------------------------------------------------------------------------

      invokeSceneMethod(fname, arg, event) {
         if (!this.obj3d || !this.el) return false;

         const s = this.scene;
         if (s && (typeof s[fname] == "function"))
            return s[fname](this.el, arg, event);
         return false;
      }

      getTooltipText() {
         return this.el.fTitle || this.el.fName || "";
      }

      extractIndex(instance) {
         return instance;
      }

      /** The pointer is over the drawing: `indx` is the picked instance after
        * extractIndex(), `obj` the picked object. The default highlights the
        * element, with `indx` as the secondary index when there is one, and
        * does not read `obj`. */
      elementHighlighted(indx, event /*, obj */) {
         return this.invokeSceneMethod("processElementHighlighted", indx, event);
      }

      /** The drawing is clicked, with the arguments of elementHighlighted().
        * The default selects the element in the same way. */
      elementSelected(indx, event /*, obj */) {
         return this.invokeSceneMethod("processElementSelected", indx, event);
      }

      DrawForSelection(sec_idcs, res /*, extra */) {
         if (this.el.fSecondarySelect) {
            if (sec_idcs.length > 0) {
               res.instance_object = this.obj3d;
               res.instance_sec_idcs = sec_idcs;
            }
         } else {
            res.geom.push(this.obj3d);
         }
      }

   } // class ElementMaker


   /** The maker of an rnr_func that has no class yet: build() calls the
     * viewer's creator function of that name, makeXxx(el, rd). Everything
     * else is the default; the creator functions set get_ctrl themselves, to
     * their EveElemControl classes. Each class migration replaces one
     * creator function by a registered class. */
   class LegacyMaker extends ElementMaker {
      build(rd) {
         return this.scene.creator[rd.rnr_func](this.el, rd);
      }
   }

   ElementMaker.LegacyMaker = LegacyMaker;

   return ElementMaker;
});
