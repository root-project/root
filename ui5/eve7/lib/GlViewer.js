/// @file GlViewer.js
/// The interface of a GL viewer backend, what the rest of the client calls on
/// the viewer of a GL view. GlViewerRCore is the one implementation.

sap.ui.define([], function() {

   "use strict";

   /** Thrown by an interface method that the backend does not override. */
   function notImplemented(viewer, name) {
      throw new Error(viewer.get_name() + "." + name + "() not implemented");
   }

   /** Base class of a GL viewer backend.
     *
     * GL.controller makes a GlViewerRCore per GL view and calls init() on it.
     * Each method below that throws is part of the interface: a backend
     * overrides it, and the comment says who calls it and when.
     *
     * Fields, read by name from outside the viewer and so also part of the
     * interface, each with its readers. GlViewer.init() sets controller.
     * GlViewerRCore sets the others in its constructor or in bootstrap(), which
     * runs after init() has returned when RenderCore is first loaded.
     *  - controller, the GL.controller of the view: Annotations, Overlay.
     *  - creator, the element factory: EveScene calls GenerateTypeName() and,
     *    through LegacyMaker, its makeXxx functions; Axis3D calls
     *    RcMakeStripes().
     *  - motion: optional, a Motion with update(id, node, motion, scene),
     *    retarget(id, node), remove(id) and requestRender(); EveScene tests it
     *    for null before use.
     *  - canvas, camera, overlay_scene: Annotations, Overlay; camera also
     *    Axis3D.
     *  - overlay, bgCol: Annotations.
     *  - fgCol, tex_cache, top_path: Annotations, Axis3D, the creator.
     *  - controls: Overlay, GeoOverlapTable.controller, FireworksWeb's
     *    3DViewController.
     *  - scene, scene_bbox, centerMarker: GeoOverlapTable.controller;
     *    scene_bbox also FireworksWeb's RPZViewController.
     *  - _logLevel: Overlay, the creator.
     *  - eve_path: the creator.
     *
     * The makers of the drawings and their control methods are specified in
     * ElementMaker.js.
     *
     * Renderer-object contract. The object a maker builds is a node of the
     * viewer's scene graph, with children, add(), remove(), parent, visible,
     * matrix.elements and setMatrixFromArray(); a group node from
     * make_object() also has self and visibleChildren. EveScene stamps on the
     * drawing:
     *  - _typename, from creator.GenerateTypeName();
     *  - eve_el, the element; scene, the EveScene;
     *  - geo_object, the element's fMasterId or fElementId, and geo_name, its
     *    fName, which identify it for highlight;
     *  - maker, the maker that built it, whose obj3d is the drawing.
     * The maker or creator function sets:
     *  - get_ctrl(invoke_obj, top_obj), returning the control object
     *    for picking and selection; the pick walks up `parent` to find it;
     *  - pickable = true on the objects the pick pass draws.
     */

   class GlViewer {

      constructor(viewer_class)  {
         this.viewer_class = viewer_class;
      }

      //==============================================================================
      // Life cycle
      //==============================================================================

      /** Called by GL.controller.checkViewReady(), once, when the view has its
        * manager and viewer element. A backend calls this first, creates its
        * canvas in controller.getView().getDomRef(), then calls
        * controller.createScenes(), controller.redrawScenes() and, when ready,
        * controller.glViewerInitDone(). */
      init(controller)
      {
         if (this.controller) throw new Error(this.get_name() + "already initialized.");

         this.controller = controller;
      }

      /** Called by GL.controller.setupManagerAndViewType() before it drops the
        * viewer; forgets the controller. GlViewerRCore first removes the scenes
        * with controller.removeScenes(). */
      cleanup()
      {
         delete this.controller;
      }

      //==============================================================================
      // Helpers for the backends
      //==============================================================================

      get_name() { return "EVE.GlViewer" + this.viewer_class; }
      get_view() { return this.controller.getView(); }
      get_manager()  { return this.controller.mgr; }

      //==============================================================================
      // Scene graph
      //==============================================================================

      /** An empty group node, see "Renderer-object contract". Called by
        * GL.controller.getSceneContainer() for a scene's container and by
        * EveScene.makeNode() and EveScene.wrapInGroup() for an element's group
        * node. `name` is for debugging. */
      make_object(/* name */) { notImplemented(this, "make_object"); }

      /** The parent of the containers of normal scenes. Called by
        * GL.controller.getSceneContainer(). */
      get_top_scene() { notImplemented(this, "get_top_scene"); }

      /** The parent of the containers of overlay scenes, those with IsOverlay.
        * Called by GL.controller.getSceneContainer(). */
      get_overlay_scene() { notImplemented(this, "get_overlay_scene"); }

      //==============================================================================
      // Rendering
      //==============================================================================

      /** Schedule a frame; several requests before it is drawn make one.
        * `recalc_bbox` true means the extent of the scenes changed. Called by
        * EveScene, Motion, Axis3D, Annotations, Overlay, the creator,
        * GeoOverlapTable.controller and FireworksWeb's 3DViewController and
        * RPZViewController. */
      request_render(/* recalc_bbox = false */) { notImplemented(this, "request_render"); }

      /** Resize the canvas and camera to the view and render. Called by
        * GL.controller.onResizeTimeout(), 250 ms after the view was resized. */
      onResizeTimeout() { notImplemented(this, "onResizeTimeout"); }

      /** Read the REveViewer element again: background, axes, lights, camera,
        * motion caps, tooltip. Called by GL.controller.updateViewerAttributes(),
        * which EveManager.UT_EveViewerUpdate() calls when the element changes. */
      updateViewerAttributes() { notImplemented(this, "updateViewerAttributes"); }

      /** Frame the scenes. Called by GeoOverlapTable.controller after an
        * overlap was selected, and by FireworksWeb's RPZViewController. */
      resetCamera() { notImplemented(this, "resetCamera"); }

      /** Pick the overlay scene at canvas pixel (x, y); returns the pick state
        * or null. Called by Overlay for its drag and hover handling. */
      render_for_Overlay_picking(/* x, y, detect_depth */) { notImplemented(this, "render_for_Overlay_picking"); }

      /** Render and post the frame: cfg is {url, event_id, view_type, scale}.
        * Called by EveManager.GrabImages() on a server GrabImage message. */
      grabAndPostImage(/* cfg */) { notImplemented(this, "grabAndPostImage"); }

      //==============================================================================
      // GPU resources of a change set
      //==============================================================================

      /** EveManager.ServerEndRedrawCallback() calls this on EndChanges before
        * the scene receivers' endChanges(), and clearAttributesAndTextures()
        * after them. */
      timeStampAttributesAndTextures() { notImplemented(this, "timeStampAttributesAndTextures"); }

      /** Free the GPU resources that nothing in the viewer's scenes reaches any
        * more, hidden and culled elements included. */
      clearAttributesAndTextures() { notImplemented(this, "clearAttributesAndTextures"); }

      //==============================================================================
      // Selection and highlight
      //==============================================================================

      /** The selection store, selection_map[sel_id][element_id] = {sec_sel,
        * geom: [...], instance_object, instance_sec_idcs}. EveScene.SelectElement()
        * and EveScene.UnselectElement() write it. */
      get selection_map() { return notImplemented(this, "selection_map"); }

      /** Draw selection `sid` over the others. Called by EveScene.SelectElement(). */
      make_selection_last_in_list(/* sid */) { notImplemented(this, "make_selection_last_in_list"); }

      /** Selection `sid` has no elements left. Called by
        * EveScene.UnselectElement(). */
      remove_selection_from_list(/* sid */) { notImplemented(this, "remove_selection_from_list"); }

      /** Show `text` as the hover tooltip; the server's tooltip of the
        * highlighted element. Called by EveScene.SelectElement() for the
        * highlight. */
      remoteToolTip(/* text */) { notImplemented(this, "remoteToolTip"); }

   } // class GlViewer

   return GlViewer;

});
