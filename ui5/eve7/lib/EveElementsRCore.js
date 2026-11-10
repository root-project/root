sap.ui.define(['rootui5/eve7/lib/EveManager', 'rootui5/eve7/lib/RenderData', 'rootui5/eve7/lib/ElementMaker'],
              function (EveManager, RenderData, ElementMaker) {
   "use strict";

   // See also EveScene.js makeGLRepresentation(), there several members are
   // set for the top-level Object3D.

   //==============================================================================
   // EveElemControl
   //==============================================================================

   class EveElemControl {

      // Class notes:
      // invoke_obj is created in GLViewerRCore from RnrQutor pick state
      // invoke_obj == state.obj
      // top_obj is also derived from RnrQutor pick state
      // if the pick state does not have EveElement defined ti look up nto parent hierarchy


      constructor(iobj, tobj) {
         this.invoke_obj = iobj;
         this.top_obj = tobj ? tobj : iobj;
      }

      invokeSceneMethod(fname, arg, event) {
         if (!this.top_obj || !this.top_obj.eve_el) return false;

         let s = this.top_obj.scene;
         if (s && (typeof s[fname] == "function"))
            return s[fname](this.top_obj.eve_el, arg, event);
         return false;
      }

      getTooltipText() {
         let el = this.top_obj.eve_el;
         return el.fTitle || el.fName || "";
      }

      extractIndex(instance) {
         return instance;
      }

      elementHighlighted(indx, event) {
         // default is simple selection, we ignore the indx
         return this.invokeSceneMethod("processElementHighlighted", indx, event);
      }

      elementSelected(indx, event) {
         // default is simple selection, we ignore the indx
         return this.invokeSceneMethod("processElementSelected", indx, event);
      }

      DrawForSelection(sec_idcs, res) {
         // Note: one needs to apply _modelViewMatrix and _normalMatrix
         // on newly created objects
         if (this.top_obj.eve_el.fSecondarySelect) {
            if (sec_idcs.length > 0) {
               res.instance_object = this.top_obj;
               res.instance_sec_idcs = sec_idcs;
               // this.invoke_obj.outlineMaterial.outline_instances_setup(sec_idcs);
            } else {
               // this.invoke_obj.outlineMaterial.outline_instances_reset();
            }
         }
         else {
            res.geom.push(this.top_obj);
         }
      }

   } // class EveElemControl


   // ===================================================================================
   // Box set maker class
   // ===================================================================================

   /** The maker of an REveBoxSet. A kBT_Instanced* set is one RC.ZShape whose
     * instances read the entry `inst`, one item per digit in one, two or four
     * RGBA32F texels, see REveBoxSet; a kBT_Vertices set is one RC.Mesh of the
     * eight vertices of each digit, entry `pos`, coloured per digit from `col`
     * unless the set has a single colour. Either holds the visible digits
     * only, so a picked instance or box is the index of a visible digit.
     *
     * Picking: a kBT_Vertices set with secondary selection picks a box and
     * sends NewShapePicked(), which maps the visible-digit index to the
     * digit; every other set is picked as the default control does it. */
   class BoxSetMaker extends ElementMaker {

      build(rd) {
         const el = this.el;
         const mesh = (el.instanced === true) ? this.buildInstanced(rd) : this.buildVertices(rd);
         if (!mesh) return null;

         // Instanced boxes are placed from a texture, so only the server's box
         // bounds them; with it the object can be culled.
         if (this.scene.creator.RcSetElementBBox(mesh.geometry, el)) mesh.frustumCulled = true;
         return mesh;
      }

      buildInstanced(rd) {
         const el = this.el, creator = this.scene.creator;
         const inst = rd.entries && rd.entries.inst;
         if (!inst || !inst.array) return null;

         const shm = new RC.ZShapeBasicMaterial({
            ShapeSize: [el.defWidth, el.defHeight, el.defDepth],
            color: RcCol(el.fMainColor),
            emissive: new RC.Color(0.07, 0.07, 0.06),
            diffuse: new RC.Color(0, 0.6, 0.7),
            alpha: 0.5 // AMT, what is this used for ?
         });
         if (el.instanceFlag == "ScalePerDigit")
            shm.addSBFlag("SCALE_PER_INSTANCE");
         else if (el.instanceFlag == "Mat4Trans")
            shm.addSBFlag("MAT4_PER_INSTANCE");

         if (el.fMainTransparency) {
            shm.transparent = true;
            shm.opacity = (100 - el.fMainTransparency) / 100.0;
            shm.depthWrite = false;
         }
         shm.addInstanceData(RenderData.toTexture(inst));
         shm.instanceData[0].flipy = false;

         let geo;
         if (el.shapeType == 1)
            geo = RC.ZShape.makeHexagonGeometry();
         else if (el.shapeType == 2)
            geo = RC.ZShape.makeConeGeometry(el.coneCap);
         else
            geo = RC.ZShape.makeCubeGeometry();

         const zshape = new RC.ZShape(geo, shm);
         zshape.instanceCount = inst.count;
         zshape.frustumCulled = false;
         zshape.instanced = true;
         zshape.material.normalFlat = true;

         if (creator.RcPickable(el, zshape, true, null))
            zshape.get_ctrl = () => this;
         return zshape;
      }

      buildVertices(rd) {
         const el = this.el, creator = this.scene.creator;
         const pos = rd.entries && rd.entries.pos;
         if (!pos || !pos.array) return null;

         const vBuff = pos.array;
         const nBox = vBuff.length / 24;
         const protoSize = 6 * 2 * 3;
         const protoIdcs = [0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0, 1, 2, 3, 1, 3, 0, 4, 7, 6, 4, 6, 5];
         const idxBuff = new Uint32Array(nBox * protoSize);
         let iCnt = 0;
         for (let i = 0; i < nBox; ++i) {
            const off = i * 8;
            for (let c = 0; c < protoSize; c++)
               idxBuff[iCnt++] = protoIdcs[c] + off;
         }

         const body = new RC.Geometry();
         body.indices = new RC.BufferAttribute(idxBuff, 1);
         body.vertices = RenderData.toAttribute(pos);

         const mat = creator.RcFancyMaterial(creator.ColorBlack, 1.0, { side: RC.FRONT_SIDE });
         mat.normalFlat = true;
         const col = rd.entries.col;
         if (!el.fSingleColor && col && col.array) {
            // The colour of each digit on its eight vertices, opaque.
            const ci = col.array;
            const colBuff = new Float32Array(nBox * 8 * 4);
            let off = 0;
            for (let x = 0; x < nBox; ++x) {
               const r = ci[4 * x] / 255, g = ci[4 * x + 1] / 255, b = ci[4 * x + 2] / 255;
               for (let i = 0; i < 8; ++i) {
                  colBuff[off] = r;
                  colBuff[off + 1] = g;
                  colBuff[off + 2] = b;
                  colBuff[off + 3] = 1.0;
                  off += 4;
               }
            }
            body.vertColor = new RC.BufferAttribute(colBuff, 4);
            mat.useVertexColors = true;
         } else {
            mat.color = RcCol(el.fMainColor);
         }

         if (el.fMainTransparency) {
            mat.transparent = true;
            mat.opacity = (100 - el.fMainTransparency) / 100.0;
            mat.depthWrite = false;
         }
         const mesh = new RC.Mesh(body, mat);
         if (creator.RcPickable(el, mesh, false, null))
            mesh.get_ctrl = () => this;
         return mesh;
      }

      // Control

      /** A kBT_Vertices set with secondary selection picks single boxes. */
      picksBoxes() {
         return this.el.instanced !== true && !!this.el.fSecondarySelect;
      }

      /** The selected boxes, extra.shape_idcs, as a mesh of their triangles. */
      DrawForSelection(sec_idcs, res, extra) {
         if (!this.picksBoxes())
            return super.DrawForSelection(sec_idcs, res, extra);

         const shape_idcs = extra.shape_idcs;
         const o = this.obj3d;
         const body = new RC.Geometry();
         body._vertices = o.geometry._vertices;
         const origIndices = o.geometry._indices;

         const protoIdcsLen = 3 * 12;
         const verticesPerDigit = 8;
         const idxBuff = [];
         for (const idx of shape_idcs) {
            const idxOff = idx * verticesPerDigit;
            for (let i = 0; i < protoIdcsLen; i++)
               idxBuff.push(idxOff + origIndices.array[i]);
         }

         body.indices = RC.Uint32Attribute(idxBuff, 1);
         const mesh = new RC.Mesh(body, null);
         mesh._modelViewMatrix = o._modelViewMatrix;
         mesh._normalMatrix = o._normalMatrix;
         mesh._material = o._material;

         res.geom.push(mesh);
      }

      extractIndex(instance) {
         if (!this.picksBoxes())
            return super.extractIndex(instance);
         return Math.floor(instance / 8);
      }

      elementSelectedSendMIR(idx, selectionId, event) {
         const multi = event?.ctrlKey ? true : false;
         const fcall = "NewShapePicked(" + idx + ", " + selectionId + ", " + multi + ")";
         this.scene.mgr.SendMIR(fcall, this.el.fElementId, "ROOT::Experimental::REveDigitSet");
         return true;
      }

      elementSelected(idx, event) {
         if (!this.picksBoxes())
            return super.elementSelected(idx, event);
         return this.elementSelectedSendMIR(idx, this.scene.mgr.global_selection_id, event);
      }

      elementHighlighted(idx, event) {
         if (!this.picksBoxes())
            return super.elementHighlighted(idx, event);
         return this.elementSelectedSendMIR(idx, this.scene.mgr.global_highlight_id, event);
      }

   } // class BoxSetMaker

   ElementMaker.register("makeBoxSet", BoxSetMaker);


   // ===================================================================================
   // Hit maker class
   // ===================================================================================

   /** The maker of an REvePointSet, and of its projected copy: one RC.ZSprite
     * whose instances read the entry `pts`, one RGBA32F texel (x, y, z, 0) per
     * point, see REvePointSet. The marker style picks the sprite's image.
     * A picked instance is the point's index. Picking and selection are the
     * default control's: the set, or its points when it has secondary
     * selection. */
   class HitMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const pts = rd.entries && rd.entries.pts;
         if (!pts || !pts.array) return null;

         let txName;
         if (el.fMarkerStyle == 3)
            txName = "star5-32a.png";
         else if (el.fMarkerStyle == 2)
            txName = "square-32a.png";
         else
            txName = "dot-32a.png";

         const s = creator.RcMakeZSprite(el.fMarkerColor, el.fMarkerSize, pts.count,
                                         RenderData.toTexture(pts), txName);

         // The instances are placed from a texture, so only the server's box
         // bounds them; with it the object can be culled.
         if (creator.RcSetElementBBox(s.geometry, el)) s.frustumCulled = true;

         if (creator.RcPickable(el, s, true, null))
            s.get_ctrl = () => this;
         return s;
      }

   } // class HitMaker

   ElementMaker.register("makeHit", HitMaker);


   // ===================================================================================
   // Straight line set maker class
   // ===================================================================================

   /** The maker of an REveStraightLineSet, and of its projected copy: an
     * RC.Group holding the lines, one RC.Stripes over the entry `pos`, two
     * vertices per line, and, when the set has markers, one RC.ZSprite whose
     * instances read the entry `mrk`, one RGBA32F texel (x, y, z, 0) per
     * marker, see REveStraightLineSet. The entry `mline` holds each marker's
     * line id.
     *
     * Picking: a picked line gives its index, a picked marker its line id
     * from `mline`; either selects that line. The secondary selection, a list
     * of line indices, is outlined as those lines and the markers on them. */
   class LineSetMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator, en = rd.entries || {};

         const obj3d = new RC.Group();

         // A set of markers only has no `pos`; it gets an empty line object.
         const geom = new RC.Geometry();
         geom.vertices = en.pos && en.pos.array ? RenderData.toAttribute(en.pos)
                                                : new RC.BufferAttribute(new Float32Array(0), 3);

         const line_width = 2 * (el.fLineWidth || 1);
         const line = creator.RcMakeStripes(geom, line_width, RcCol(el.fMainColor));
         creator.RcApplyStripesMaterials(el, line, 2);
         obj3d.add(line);
         this.line = line;

         this.marker = null;
         if (en.mrk && en.mrk.array) {
            const marker = creator.RcMakeZSprite(el.fMarkerColor, el.fMarkerSize, en.mrk.count,
                                                 RenderData.toTexture(en.mrk), "star5-32a.png");
            obj3d.add(marker);
            // The marker is its own top object in a pick, so a picked marker
            // is told from a picked line.
            marker.pickable = true;
            marker.eve_el = el;
            this.marker = marker;
         }

         if (el.fPickable) {
            line.pickable = true;
            obj3d.get_ctrl = () => this;
         }
         return obj3d;
      }

      // Control

      /** The line index that `indx`, picked on `obj`, selects: a marker's
        * line id, or the line's own index. */
      lineIndex(indx, obj) {
         if (this.marker && obj === this.marker) {
            // The viewer clears the highlight through the top object's scene.
            this.marker.scene = this.scene;
            return this.el.render_data.entries.mline.array[indx];
         }
         return indx;
      }

      elementHighlighted(indx, event, obj) {
         return this.scene.processElementHighlighted(this.el, this.lineIndex(indx, obj), event);
      }

      elementSelected(indx, event, obj) {
         return this.scene.processElementSelected(this.el, this.lineIndex(indx, obj), event);
      }

      DrawForSelection(sec_idcs, res) {
         const el = this.el, creator = this.scene.creator;
         if (el.fSecondarySelect != true) {
            res.geom.push(...this.obj3d.children);
            return;
         }

         const en = el.render_data.entries;
         const vtx = en.pos ? en.pos.array : new Float32Array(0);
         const bufSS = new Float32Array(sec_idcs.length * 6);
         for (let i = 0; i < sec_idcs.length; ++i) {
            const off = sec_idcs[i] * 6;
            for (let k = 0; k < 6; ++k)
               bufSS[i * 6 + k] = vtx[off + k];
         }

         const geomSS = new RC.Geometry();
         geomSS.vertices = new RC.BufferAttribute(bufSS, 3);
         const lineSS = creator.RcMakeStripes(geomSS, 2 * (el.fLineWidth || 1), RcCol(el.fMainColor));
         creator.RCApplyAttrToOutlineObj(lineSS, this.line, false);
         creator.RcApplyStripesMaterials(el, lineSS, 2);
         res.geom.push(lineSS);

         if (!this.marker) return;

         // The markers on the selected lines, in a texture of the size of
         // `mrk`'s.
         const mrk = en.mrk.array, mline = en.mline.array;
         const tmpMarkers = [];
         for (const lineIdx of sec_idcs)
            for (let p = 0; p < mline.length; ++p)
               if (mline[p] == lineIdx)
                  tmpMarkers.push(p);
         const nPnts = tmpMarkers.length;
         const p_buf = new Float32Array(en.mrk.tex.w * en.mrk.tex.h * 4);
         for (let i = 0; i < nPnts; ++i) {
            const j = tmpMarkers[i] * 4, k = i * 4;
            p_buf[k] = mrk[j];
            p_buf[k + 1] = mrk[j + 1];
            p_buf[k + 2] = mrk[j + 2];
         }
         const tex = RenderData.toTexture({ array: p_buf, tex: en.mrk.tex, type: en.mrk.type });
         const markerSS = creator.RcMakeZSprite(el.fMarkerColor, el.fMarkerSize, nPnts, tex, "star5-32a.png");
         creator.RCApplyAttrToOutlineObj(markerSS, this.marker, false);
         res.geom.push(markerSS);
      }

   } // class LineSetMaker

   ElementMaker.register("makeStraightLineSet", LineSetMaker);


   // ===================================================================================
   // Box maker classes
   // ===================================================================================

   /** The maker of an REveBox: an RC.Mesh of the twelve face triangles over
     * the entry `pos`, the eight vertices, see REveBox, with an RC.Line child
     * drawing the edges of those triangles as the frame. Picking and selection
     * are the default control's. */
   class BoxMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const pos = rd.entries && rd.entries.pos;
         if (!pos || !pos.array) return null;

         const idxBuff = [0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0, 1, 2, 3, 1, 3, 0, 4, 7, 6, 4, 6, 5];

         const body = new RC.Geometry();
         body.indices = new RC.BufferAttribute(new Uint32Array(idxBuff), 1);
         body.vertices = RenderData.toAttribute(pos);

         const boxMaterial = creator.RcFancyMaterial(creator.ColorBlack, 1.0, { side: RC.FRONT_SIDE });
         boxMaterial.normalFlat = true;
         boxMaterial.color = RcCol(el.fMainColor);
         if (el.fMainTransparency) {
            boxMaterial.transparent = true;
            boxMaterial.opacity = (100 - el.fMainTransparency) / 100.0;
            boxMaterial.depthWrite = false;
         }

         const mesh = new RC.Mesh(body, boxMaterial);

         // The frame: each face triangle's three edges as line pairs, so the
         // face diagonals are drawn too.
         const geo_rim = new RC.Geometry();
         geo_rim.vertices = RenderData.toAttribute(pos);
         const nTrigs = 6 * 2;
         const idcs = new Uint16Array(nTrigs * 6);
         for (let i = 0; i < nTrigs; ++i) {
            const ibo = i * 3, sbo = i * 6;
            idcs[sbo] = idxBuff[ibo];
            idcs[sbo + 1] = idxBuff[ibo + 1];
            idcs[sbo + 2] = idxBuff[ibo + 1];
            idcs[sbo + 3] = idxBuff[ibo + 2];
            idcs[sbo + 4] = idxBuff[ibo + 2];
            idcs[sbo + 5] = idxBuff[ibo];
         }
         geo_rim.indices = new RC.BufferAttribute(idcs, 1);
         const line = new RC.Line(geo_rim, creator.RcLineMaterial(RcCol(el.fLineColor), 0.8, 1));
         mesh.add(line);

         if (creator.RcPickable(el, mesh, true, null))
            mesh.get_ctrl = () => this;
         return mesh;
      }

   } // class BoxMaker

   ElementMaker.register("makeBox", BoxMaker);


   /** The maker of an REveBoxProjected: an RC.Mesh fanning the convex hull of
     * the projected vertices, entry `pos`, see REveBoxProjected. When
     * fBreakIdx splits the points in two hulls, the second is a child mesh,
     * added only when it has an area. Each hull has a material of its own.
     *
     * The drawing is not pickable. Its control is the default one, which
     * outlines the box when it is selected in another view; the outline is
     * the first hull's. */
   class BoxProjectedMaker extends ElementMaker {

      build(rd) {
         const pos = rd.entries && rd.entries.pos;
         if (!pos || !pos.array) return null;

         const nPnts = pos.count;
         // Zero when there is one hull.
         const breakIdx = this.el.fBreakIdx || nPnts;

         const mesh = this.buildHull(pos, 0, breakIdx);
         if (nPnts - breakIdx >= 3)
            mesh.add(this.buildHull(pos, breakIdx, nPnts));

         mesh.get_ctrl = () => this;
         return mesh;
      }

      /** An RC.Mesh of the points [idxBegin, idxEnd) of the entry `pos` as a
        * triangle fan; fewer than three points give a mesh of no triangles. */
      buildHull(pos, idxBegin, idxEnd) {
         const creator = this.scene.creator;
         // the box's own transparency, as BoxMaker reads it; opaque when it is 0
         const opacity = (100 - (this.el.fMainTransparency || 0)) / 100.0;
         const boxMaterial = creator.RcFancyMaterial(RcCol(this.el.fMainColor), opacity, { side: RC.FRONT_AND_BACK_SIDE });

         const nTriang = Math.max(0, idxEnd - idxBegin - 2);
         const idxBuff = new Uint32Array(nTriang * 3);
         for (let t = 0; t < nTriang; ++t) {
            idxBuff[t * 3] = idxBegin;
            idxBuff[t * 3 + 1] = idxBegin + t + 1;
            idxBuff[t * 3 + 2] = idxBegin + t + 2;
         }

         const body = new RC.Geometry();
         body.vertices = RenderData.toAttribute(pos);
         body.indices = new RC.BufferAttribute(idxBuff, 1);
         return new RC.Mesh(body, boxMaterial);
      }

   } // class BoxProjectedMaker

   ElementMaker.register("makeBoxProjected", BoxProjectedMaker);


   // ===================================================================================
   // Jet cone maker classes
   // ===================================================================================

   /** The maker of an REveJetCone, and of a projected one in a projection
     * other than RPhi and RhoZ: an RC.Mesh fanning the triangles from the
     * apex over the entry `pos`, the apex and the base points, see
     * REveJetCone, with two RC.Line children, the base rim as a line loop and
     * every fourth base point joined to the apex. Picking and selection are
     * the default control's. */
   class JetMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const pos = rd.entries && rd.entries.pos;
         if (!pos || !pos.array) return null;

         const pos_ba = RenderData.toAttribute(pos);
         const N = pos.count;

         const geo_body = new RC.Geometry();
         geo_body.vertices = pos_ba;
         let idcs = new Uint32Array(3 + 3 * (N - 2));
         idcs[0] = 0; idcs[1] = N - 1; idcs[2] = 1;
         for (let i = 1; i < N - 1; ++i) {
            idcs[3 * i] = 0; idcs[3 * i + 1] = i; idcs[3 * i + 2] = i + 1;
         }
         geo_body.indices = new RC.BufferAttribute(idcs, 1);

         const geo_rim = new RC.Geometry();
         geo_rim.vertices = pos_ba;
         idcs = new Uint32Array(N - 1);
         for (let i = 1; i < N; ++i) idcs[i - 1] = i;
         geo_rim.indices = new RC.BufferAttribute(idcs, 1);

         // Sized for one ray more than it holds when fNDiv is a multiple of
         // four; the spare pair stays (0, 0), a ray of no length.
         const geo_rays = new RC.Geometry();
         geo_rays.vertices = pos_ba;
         idcs = new Uint32Array(2 * (1 + ((N - 1) / 4)));
         let p = 0;
         for (let i = 1; i < N; i += 4) {
            idcs[p++] = 0; idcs[p++] = i;
         }
         geo_rays.indices = new RC.BufferAttribute(idcs, 1);

         const mcol = RcCol(el.fMainColor);
         const lcol = RcCol(el.fLineColor);

         const mesh = new RC.Mesh(geo_body, creator.RcFancyMaterial(mcol, 0.5, { side: RC.FRONT_AND_BACK_SIDE }));
         mesh.material.normalFlat = true;

         const line1 = new RC.Line(geo_rim, creator.RcLineMaterial(lcol, 0.8, 4));
         line1.renderingPrimitive = RC.LINE_LOOP;

         const line2 = new RC.Line(geo_rays, creator.RcLineMaterial(lcol, 0.8, 1));
         line2.renderingPrimitive = RC.LINES;

         mesh.add(line1);
         mesh.add(line2);
         if (creator.RcPickable(el, mesh, false, null))
            mesh.get_ctrl = () => this;
         return mesh;
      }

   } // class JetMaker

   ElementMaker.register("makeJet", JetMaker);


   /** The maker of an REveJetConeProjected in RPhi and RhoZ: an RC.Mesh of
     * the entry `pos`, the apex and two rim points, or three in RhoZ across a
     * barrel / endcap transition, see REveJetConeProjected, with two
     * RC.Stripes children, the rim and the two outer rays. Picking and
     * selection are the default control's. */
   class JetProjectedMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const pos = rd.entries && rd.entries.pos;
         if (!pos || !pos.array) return null;

         const pos_ba = RenderData.toAttribute(pos);
         const N = pos.count;

         const geo_body = new RC.Geometry();
         geo_body.vertices = pos_ba;
         let idcs = new Uint32Array(N > 3 ? 6 : 3);
         idcs[0] = 0; idcs[1] = 1; idcs[2] = 2;
         if (N > 3) { idcs[3] = 0; idcs[4] = 2; idcs[5] = 3; }
         geo_body.indices = new RC.BufferAttribute(idcs, 1);

         const geo_rim = new RC.Geometry();
         geo_rim.vertices = pos_ba;
         idcs = new Uint32Array(N - 1);
         for (let i = 1; i < N; ++i) idcs[i - 1] = i;
         geo_rim.indices = new RC.BufferAttribute(idcs, 1);

         const geo_rays = new RC.Geometry();
         geo_rays.vertices = pos_ba;
         idcs = new Uint32Array(4);
         idcs[0] = 0; idcs[1] = 1; idcs[2] = 0; idcs[3] = N - 1;
         geo_rays.indices = new RC.BufferAttribute(idcs, 1);

         const fcol = RcCol(el.fFillColor);
         const lcol = RcCol(el.fLineColor);

         const mesh = new RC.Mesh(geo_body, creator.RcFlatMaterial(fcol, 0.5));
         mesh.material.normalFlat = true;

         const line1 = creator.RcMakeStripes(geo_rim, 2, lcol);
         const line2 = creator.RcMakeStripes(geo_rays, 1, lcol);
         mesh.add(line1);
         mesh.add(line2);
         if (creator.RcPickable(el, mesh, false, null))
            mesh.get_ctrl = () => this;
         return mesh;
      }

   } // class JetProjectedMaker

   ElementMaker.register("makeJetProjected", JetProjectedMaker);


   // ===================================================================================
   // Geo shape and projected polygon set maker classes
   // ===================================================================================

   /** The maker of an REveGeoShape: an RC.Mesh of the shape's triangles, the
     * entry `idx`, three indices per triangle into the entry `pos`, see
     * REveGeoPolyShape::FillRenderData(). The entry `nrm`, when present, holds
     * face normals and is not read: the material shades flat. Picking and
     * selection are the default control's. */
   class GeoShapeMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const pos = rd.entries && rd.entries.pos;
         const idx = rd.entries && rd.entries.idx;
         if (!pos || !pos.array || !idx || !idx.array) return null;

         const geo = new RC.Geometry();
         geo.vertices = RenderData.toAttribute(pos);
         // An index buffer is read one index per item; `idx` has a triangle
         // per item.
         geo.indices = new RC.BufferAttribute(idx.array, 1);

         const mat = creator.RcFancyMaterial(RcCol(el.fFillColor), 1 - el.fMainTransparency / 100);
         mat.side = RC.FRONT_SIDE;
         mat.shininess = 50;
         mat.normalFlat = true;

         const mesh = new RC.Mesh(geo, mat);
         if (creator.RcPickable(el, mesh, true, null))
            mesh.get_ctrl = () => this;
         return mesh;
      }

   } // class GeoShapeMaker

   ElementMaker.register("makeEveGeoShape", GeoShapeMaker);


   /** The maker of an REvePolygonSetProjected: an RC.Group holding an RC.Mesh
     * of the triangles, the entry `idx` over the points `pos`, and an RC.Line
     * per polygon drawing its outline as a line loop, one range of the entry
     * `outline` each, see REvePolygonSetProjected. Fill and outlines take the
     * main colour. The mesh is what is picked and what the selection
     * outlines; the outlines are neither. */
   class PolygonSetProjectedMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator;
         const en = rd.entries || {};
         if (!en.pos || !en.pos.array) return null;

         const group = new RC.Group();
         const pos_ba = RenderData.toAttribute(en.pos);

         const fcol = RcCol(el.fMainColor);
         const material = creator.RcFlatMaterial(fcol, Math.min(1, 1 - el.fMainTransparency / 100));
         material.side = RC.FRONT_AND_BACK_SIDE;
         const line_mat = creator.RcLineMaterial(fcol);

         // The server leaves out an entry with no items: idx when the
         // tessellation gave no triangles, outline when there are no polygons.
         this.meshes = [];
         if (en.idx && en.idx.array) {
            const n = en.idx.array.length;
            const geo = new RC.Geometry();
            geo.vertices = pos_ba;
            // An index buffer is read one index per item; `idx` has a
            // triangle per item.
            geo.indices = new RC.BufferAttribute(en.idx.array, 1);
            geo.setDrawRange(0, n);
            geo.computeVertexNormalsIdxRange(0, n);

            const mesh = new RC.Mesh(geo, material);
            creator.RcPickable(el, mesh, true, null);
            group.add(mesh);
            this.meshes.push(mesh);
         }

         if (en.outline && en.outline.array) {
            const out_ba = RenderData.toAttribute(en.outline);
            for (const [start, count] of en.outline.ranges || []) {
               const geo = new RC.Geometry();
               geo.vertices = pos_ba;
               geo.indices = out_ba;
               geo.setDrawRange(start, count);

               const ll = new RC.Line(geo, line_mat);
               ll.renderingPrimitive = RC.LINE_LOOP;
               group.add(ll);
            }
         }

         group.get_ctrl = () => this;
         return group;
      }

      DrawForSelection(sec_idcs, res) {
         res.geom.push(...this.meshes);
      }

   } // class PolygonSetProjectedMaker

   ElementMaker.register("makePolygonSetProjected", PolygonSetProjectedMaker);


   // ===================================================================================
   // Calorimeter control classes
   // ===================================================================================

   class Calo3DControl extends EveElemControl {
      DrawForSelection(sec_idcs, res, extra) {
         let eve_el = this.invoke_obj.eve_el;
         // locate REveCaloData cells for this object
         let cells;
         for (let i = 0; i < extra.length; i++) {
            if (extra[i].caloVizId == eve_el.fElementId) {
               cells = extra[i].cells;
               break;
            }
         }

         let rnr_data = eve_el.render_data;
         let ibuff = rnr_data.idxBuff;
         let nbox = ibuff.length / 2;
         let nBoxSelected = parseInt(cells.length);
         let boxIdcs = [];
         for (let i = 0; i < cells.length; i++) {
            let tower = cells[i].t;
            let slice = cells[i].s;

            for (let r = 0; r < nbox; r++) {
               if (ibuff[r * 2] == slice && ibuff[r * 2 + 1] == tower) {
                  boxIdcs.push(r);
                  break;
               }
            }
         }
         let protoIdcs = [0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0, 1, 2, 3, 1, 3, 0, 4, 7, 6, 4, 6, 5];
         let idxBuff = [];
         let vtxBuff = new Float32Array(nBoxSelected * 8 * 3);
         for (let i = 0; i < nBoxSelected; ++i) {
            let box_idx = boxIdcs[i];
            for (let c = 0; c < 8; c++) {
               let off = i * 24 + c * 3;
               let pos = box_idx * 24 + c * 3;
               vtxBuff[off] = rnr_data.vtxBuff[pos];
               vtxBuff[off + 1] = rnr_data.vtxBuff[pos + 1];
               vtxBuff[off + 2] = rnr_data.vtxBuff[pos + 2];
            }

            // fix top corners, select can be partial
            for (let c = 0; c < 4; c++) {
               // fix vertex 1
               let pos = box_idx * 24 + c * 3;
               let v1x = rnr_data.vtxBuff[pos];
               let v1y = rnr_data.vtxBuff[pos + 1];
               let v1z = rnr_data.vtxBuff[pos + 2];
               pos += 12;
               let v2x = rnr_data.vtxBuff[pos];
               let v2y = rnr_data.vtxBuff[pos + 1];
               let v2z = rnr_data.vtxBuff[pos + 2];

               let off = i * 24 + 12 + c * 3;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
               vtxBuff[off + 2] = v1z + cells[i].f * (v2z - v1z);
            }

            for (let c = 0; c < 36; c++) {
               let off = i * 8;
               idxBuff.push(protoIdcs[c] + off);
            }
         } // loop boxes

         let body = new RC.Geometry();
         body.indices = RC.Uint32Attribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(vtxBuff, 3); // this.invoke_obj.geometry.vertices;
         body.computeVertexNormals(); // XX should not need it when we have dFdx/y

         let mesh = new RC.Mesh(body, null);
         mesh._modelViewMatrix = this.invoke_obj._modelViewMatrix;
         mesh._normalMatrix = this.invoke_obj._normalMatrix;
         mesh._material = this.invoke_obj._material;

         res.geom.push(mesh);

         // console.log(body, mesh, res);
      }

      extractIndex(instance) {
         return Math.floor(instance / 8);
      }

      getTooltipText(idx) {
         // let t = this.obj3d.eve_el.fTitle || this.obj3d.eve_el.fName || "";
         let eve_el = this.top_obj.eve_el;
         let val = eve_el.render_data.nrmBuff[idx];
         let idxBuff = eve_el.render_data.idxBuff;
         let caloData = this.top_obj.scene.mgr.GetElement(eve_el.dataId);
         let slice = idxBuff[idx * 2];

         let vbuff = eve_el.render_data.vtxBuff;
         let p = idx * 24;
         let x = vbuff[p];
         let y = vbuff[p + 1];
         let z = vbuff[p + 2];

         let phi = Math.acos(x / Math.sqrt(x * x + y * y));
         let cosTheta = z / Math.sqrt(x * x + y * y + z * z);
         let eta = 0;
         if (cosTheta * cosTheta < 1) {
            eta = -0.5 * Math.log((1.0 - cosTheta) / (1.0 + cosTheta));
         }

         return caloData.sliceInfos[slice].name + "\n" + Math.floor(val * 100) / 100 +
            " (" + Math.floor(eta * 100) / 100 + ", " + Math.floor(phi * 100) / 100 + ")";
      }

      elementSelected(idx, event) {
         let calo = this.top_obj.eve_el;
         let idxBuff = calo.render_data.idxBuff;
         let scene = this.top_obj.scene;
         let selectionId = scene.mgr.global_selection_id;
         let multi = event?.ctrlKey ? true : false;
         let fcall = "NewTowerPicked(" + idxBuff[idx * 2 + 1] + ", " + idxBuff[idx * 2] + ", "
            + selectionId + ", " + multi + ")";
         scene.mgr.SendMIR(fcall, calo.fElementId, "ROOT::Experimental::REveCalo3D");
         return true;
      }

      elementHighlighted(idx, event) {
         let calo = this.top_obj.eve_el;
         let idxBuff = calo.render_data.idxBuff;
         let scene = this.top_obj.scene;
         let selectionId = scene.mgr.global_highlight_id;
         let fcall = "NewTowerPicked(" + idxBuff[idx * 2 + 1] + ", " + idxBuff[idx * 2] + ", " + selectionId + ", false)";
         scene.mgr.SendMIR(fcall, calo.fElementId, "ROOT::Experimental::REveCalo3D");
      }

      checkHighlightIndex(idx) {
         if (this.top_obj && this.top_obj.scene) {
            console.log("check highlight idx ?????? \n");
            return this.invokeSceneMethod("processCheckHighlight", idx);

         }

         return true; // means index is different
      }

   } // class Calo3DControl


   class Calo2DControl extends EveElemControl {
      DrawForSelection(sec_idcs, res, extra) {
         let eve_el = this.invoke_obj.eve_el;
         let cells;
         for (let i = 0; i < extra.length; i++) {
            if (extra[i].caloVizId == eve_el.fElementId) {
               cells = extra[i].cells;
               break;
            }
         }
         let rnr_data = eve_el.render_data;
         let ibuff = rnr_data.idxBuff;
         let vbuff = rnr_data.vtxBuff;
         let nbox = ibuff.length / 2;
         let nBoxSelected = cells.length;
         let boxIdcs = [];
         for (let i = 0; i < cells.length; i++) {
            let bin = cells[i].b;
            let slice = cells[i].s;
            // let fraction =  cells[i].f;
            for (let r = 0; r < nbox; r++) {
               if (ibuff[r * 2] == slice) {

                  if (bin > 0 && ibuff[r * 2 + 1] == bin) {
                     boxIdcs.push(r);
                     break;
                  } else if (bin < 0 && ibuff[r * 2 + 1] == Math.abs(bin) && vbuff[r * 12 + 1] < 0) {
                     boxIdcs.push(r);
                     break;
                  }
               }
            }
         }
         let idxBuff = [];
         let vtxBuff = new Float32Array(nBoxSelected * 4 * 3);
         let protoIdcs = [0, 1, 2, 2, 3, 0];
         for (let i = 0; i < nBoxSelected; ++i) {
            let BoxIdcs = boxIdcs[i];
            for (let v = 0; v < 4; v++) {
               let off = i * 12 + v * 3;
               let pos = BoxIdcs * 12 + v * 3;
               vtxBuff[off] = rnr_data.vtxBuff[pos];
               vtxBuff[off + 1] = rnr_data.vtxBuff[pos + 1];
               vtxBuff[off + 2] = rnr_data.vtxBuff[pos + 2];
            }
            {
               // fix vertex 1
               let pos = BoxIdcs * 12;
               let v1x = rnr_data.vtxBuff[pos];
               let v1y = rnr_data.vtxBuff[pos + 1];
               pos += 3;
               let v2x = rnr_data.vtxBuff[pos];
               let v2y = rnr_data.vtxBuff[pos + 1];
               let off = i * 12 + 3;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
            }

            {
               // fix vertex 2
               let pos = BoxIdcs * 12 + 3 * 3;
               let v1x = rnr_data.vtxBuff[pos];
               let v1y = rnr_data.vtxBuff[pos + 1];
               pos -= 3;
               let v2x = rnr_data.vtxBuff[pos];
               let v2y = rnr_data.vtxBuff[pos + 1];
               let off = i * 12 + 3 * 2;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
            }
            for (let c = 0; c < 6; c++) {
               let off = i * 4;
               idxBuff.push(protoIdcs[c] + off);
            }
         }

         let body = new RC.Geometry();
         body.indices = RC.Uint32Attribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(vtxBuff, 3);
         body.computeVertexNormals();

         let mesh = new RC.Mesh(body, null);
         mesh._modelViewMatrix = this.invoke_obj._modelViewMatrix;
         mesh._normalMatrix = this.invoke_obj._normalMatrix;
         mesh._material = this.invoke_obj._material;

         res.geom.push(mesh);
      }

      extractIndex(instance) {
         return Math.floor(instance / 4);
      }

      getTooltipText(idx) {
         let eve_el = this.top_obj.eve_el;
         let idxBuff = eve_el.render_data.idxBuff;
         // let bin =  idxBuff[idx*2 + 1];
         let val = eve_el.render_data.nrmBuff[idx];
         let slice = idxBuff[idx * 2];
         let sname = "Slice " + slice;

         let vbuff = eve_el.render_data.vtxBuff;
         let p = idx * 12;
         let x = vbuff[p];
         let y = vbuff[p + 1];
         // let z = vbuff[p+2];

         if (eve_el.isRPhi) {
            let phi = Math.acos(x / Math.sqrt(x * x + y * y)) * Math.sign(y);
            return sname + " " + Math.floor(val * 100) / 100 +
               " (" + Math.floor(phi * 100) / 100 + ")";
         }
         else {
            let cosTheta = x / Math.sqrt(x * x + y * y), eta = 0;
            if (cosTheta * cosTheta < 1) {
               eta = -0.5 * Math.log((1.0 - cosTheta) / (1.0 + cosTheta));
            }

            return sname + " " + Math.floor(val * 100) / 100 +
               " (" + Math.floor(eta * 100) / 100 + ")";
         }
      }

      elementSelectedSendMIR(idx, selectionId, event) {
         let calo = this.top_obj.eve_el;
         let idxBuff = calo.render_data.idxBuff;
         let scene = this.top_obj.scene;
         let multi = event?.ctrlKey ? true : false;
         let bin = idxBuff[idx * 2 + 1];
         let slice = idxBuff[idx * 2];
         // get sign for the case of RhoZ projection
         if (calo.render_data.vtxBuff[idx * 12 + 1] < 0) bin = -bin;

         let fcall = "NewBinPicked(" + bin + ", " + slice + ", " + selectionId + ", " + multi + ")"
         scene.mgr.SendMIR(fcall, calo.fElementId, "ROOT::Experimental::REveCalo2D");
         return true;
      }

      elementSelected(idx, event) {
         return this.elementSelectedSendMIR(idx, this.top_obj.scene.mgr.global_selection_id, event);
      }

      elementHighlighted(idx, event) {
         return this.elementSelectedSendMIR(idx, this.top_obj.scene.mgr.global_highlight_id, event);
      }

   } // class Calo2Control

   //==============================================================================
   //==============================================================================
   // EveElements
   //==============================================================================

   let RC;

   function RcCol(root_col) {
      return new RC.Color(EVE.JSR.getColor(root_col));
   }

   //------------------------------------------------------------------------------
   // Builder functions of this class are called by EveScene to create RCore
   // objects representing an EveElement. They can have children if multiple RCore
   // objects are required (e.g., mesh + lines + points).
   //
   // The top-level object returned by these builder functions will get additional
   // properties injected by EveScene:
   // - eve_el
   // - scene
   // - maker, the ElementMaker.LegacyMaker that called the builder function.
   //
   // A maker class registered with ElementMaker takes the place of a builder
   // function of the same name.
   //
   // Object picking functions in GlViewerRCore will navigate up the parent hierarchy
   // until an object with eve_el property is set.
   // If secondary selection is enabled on the eve_el, instance picking will be called
   // as well and the returned ID will be used as the index for secondary selection.
   // This can be overriden by setting get_ctrl property of any RCore object to a function
   // that takes a reference to the said argument and returns an instance of class
   // EveElemControl, or the drawing's maker, which has the same methods.
   // get_ctrl property needs to be set at least at the top-level object.

   class EveElements {
      constructor(rc, viewer) {
         if (viewer._logLevel >= 2)
            console.log("EveElements -- RCore instantiated.");

         RC = rc;
         RenderData.setRC(rc);
         this.viewer = viewer;
         this.tex_cache = viewer.tex_cache;

         this.POINT_SIZE_FAC = 1;
         this.LINE_WIDTH_FAC = 1;
         this.ColorWhite = new RC.Color(0xFFFFFF);
         this.ColorBlack = new RC.Color(0x000000);
      }

      //----------------------------------------------------------------------------
      // Helper functions
      //----------------------------------------------------------------------------

      GenerateTypeName(obj) { return "RC." + obj.type; }

      SetupPointLineFacs(ssaa, pf, lf) {
         this.SSAA = ssaa; // to scale down points / lines for picking and outlines
         this.POINT_SIZE_FAC = pf;
         this.LINE_WIDTH_FAC = lf;
      }

      UpdatePointPickingMaterial(obj) {
         let m = obj.material;
         let p = obj.pickingMaterial;
         p.usePoints = m.usePoints;
         p.pointSize = m.pointSize;
         p.pointsScale = m.pointsScale;
         p.drawCircles = m.drawCircles;
      }

      RcCol(root_col) {
         return RcCol(root_col);
      }

      RcPointMaterial(color, opacity, point_size, props) {
         let mat = new RC.PointBasicMaterial;
         mat._color = this.ColorBlack; // color;
         mat._emissive = color;
         if (opacity !== undefined && opacity < 1.0) {
            mat._opacity = opacity;
            mat._transparent = true;
            mat._depthWrite = false;
         }
         mat._pointSize = this.POINT_SIZE_FAC;
         if (point_size !== undefined) mat._pointSize *= point_size;
         if (props !== undefined) {
            mat.update(props);
         }
         return mat;
      }

      RcLineMaterial(color, opacity, line_width, props) {
         let mat = new RC.MeshBasicMaterial; // StripeBasicMaterial
         mat._color = this.ColorBlack;
         mat._emissive = color;
         if (opacity !== undefined && opacity < 1.0) {
            mat._opacity = opacity;
            mat._transparent = true;
            mat._depthWrite = false;
         }
         mat.lineWidth = this.LINE_WIDTH_FAC;
         if (line_width !== undefined) mat.lineWidth *= line_width;
         if (props !== undefined) {
            mat.update(props);
         }
         return mat;
      }

      RcFlatMaterial(color, opacity, props) {
         let mat = new RC.MeshBasicMaterial;
         mat._color = color;
         mat._emissive = color; // mat.emissive.offsetHSL(0, 0.1, 0);
         // Something is strange here. Tried also white (no change) / black (no fill -- ?).
         // mat._emissive = new RC.Color(color);
         // mat.emissive.multiplyScalar(0.1);
         // offsetHSL(0, -0.5, -0.5);

         if (opacity !== undefined && opacity < 1.0) {
            mat._opacity = opacity;
            mat._transparent = true;
            mat._depthWrite = false;
         }
         if (props !== undefined) {
            mat.update(props);
         }
         return mat;
      }

      RcFancyMaterial(color, opacity, props) {
         let mat = new RC.MeshPhongMaterial;
         // let mat = new RC.MeshBasicMaterial;

         mat._color = color;
         mat._specular = new RC.Color(0.3, 0.4, 0.3); // this.ColorWhite;
         mat._shininess = 64;

         if (opacity !== undefined && opacity < 1.0) {
            mat._opacity = opacity;
            mat._transparent = true;
            mat._depthWrite = false;
         }
         if (props !== undefined) {
            mat.update(props);
         }
         return mat;
      }

      /** Give `geo` the element's box, `el.bbox` (min, then max, in the
        * element's own frame, computed on the server). Returns false for an
        * element without one. */
      RcSetElementBBox(geo, el) {
         let bb = el.bbox;
         if (!bb || bb.length !== 6) return false;
         geo.setExternalBoundingBox(new RC.Box3(new RC.Vector3(bb[0], bb[1], bb[2]),
                                                new RC.Vector3(bb[3], bb[4], bb[5])));
         return true;
      }

      /** An RC.ZSprite of nInstance screen-space sprites of colour colIdx and
        * size sSize, with the image textureName. Instance i is placed at texel
        * i of `tex`, an RGBA32F RC.Texture of (x, y, z, w). */
      RcMakeZSprite(colIdx, sSize, nInstance, tex, textureName) {
         let col = RcCol(colIdx);
         sSize *= this.POINT_SIZE_FAC;
         let sm = new RC.ZSpriteBasicMaterial({
            SpriteMode: RC.SPRITE_SPACE_SCREEN, SpriteSize: [sSize, sSize],
            color: this.ColorBlack,
            emissive: col,
            diffuse: col.clone().multiplyScalar(0.5)
         });
         sm.transparent = true;

         sm.addInstanceData(tex);
         sm.instanceData[0].flipy = false;

         let s = new RC.ZSprite(null, sm);
         s.frustumCulled = false; // need a way to speciy bounding box/sphere !!!
         s.instanced = true;
         s.instanceCount = nInstance;

         // Now that outline and picking shaders are setup with final pixel-size,
         // scale up the main size to account for SSAA.
         sSize *= this.SSAA;
         sm.setUniform("SpriteSize", [sSize, sSize]);

         this.GetLumAlphaTexture(textureName, this.AddMapToAllMaterials.bind(this, s));

         return s;
      }

      RcMakeStripes(geom, line_width, line_color) {
         // Setup width for SSAA, scaled down for picking and outline materials.
         let s = new RC.Stripes(
            {
               geometry: new RC.StripesGeometry({ baseGeometry: geom }),
               material: new RC.StripesBasicMaterial({
                  baseGeometry: geom, mode: RC.STRIPE_SPACE_SCREEN,
                  lineWidth: line_width * this.LINE_WIDTH_FAC * this.SSAA,
                  color: this.ColorBlack,
                  emissive: line_color
               }),
               GBufferMaterial: null
            }
         );
         s.lights = false;
         return s;
      }

      RcApplyStripesMaterials(eve_el, stripes, pick_width_scale = 2) {
         if (eve_el.fPickable) {
            let m = stripes.material;
            stripes.pickingMaterial = new RC.StripesBasicMaterial(
               {
                  lineWidth: m.lineWidth * pick_width_scale / this.SSAA,
                  mode: m.mode, color: m.color
               });
            let pm = stripes.pickingMaterial;
            pm.programName = "custom_GBufferMini_stripes";
            pm.addSBFlag("PICK_MODE_UINT");
            pm.prevVertex = m.prevVertex;
            pm.nextVertex = m.nextVertex;
            pm.deltaOffset = m.deltaOffset;

            stripes.outlineMaterial = new RC.StripesBasicMaterial(
               { lineWidth: m.lineWidth / this.SSAA, mode: m.mode, color: m.color });
            let om = stripes.outlineMaterial;
            om.programName = "custom_GBufferMini_stripes";
            om.prevVertex = m.prevVertex;
            om.nextVertex = m.nextVertex;
            om.deltaOffset = m.deltaOffset;
         }
      }

      RcPickable(el, obj3d, do_children = true, ctrl_class = EveElemControl) {
         if (el.fPickable) {
            if (ctrl_class) {
               obj3d.get_ctrl = function (iobj, tobj) { return new ctrl_class(iobj, tobj); }
            }
            obj3d.pickable = true;
            if (do_children) {
               for (let i = 0; i < obj3d.children.length; ++i)
                  obj3d.children[i].pickable = true;
            }
            // using RCore auto-id to get Object3D that got picked.
            return true;
         } else {
            return false;
         }
      }

      RCApplyAttrToOutlineObj(outlineObj, origObj, setMaterial = true) {
         outlineObj._matrixWorld = origObj._matrixWorld;
         outlineObj._modelViewMatrix = origObj._modelViewMatrix;
         outlineObj._normalMatrix = origObj._normalMatrix;
         outlineObj._modelViewProjectionMatrix = origObj._modelViewProjectionMatrix;

         if (setMaterial) {
            outlineObj._material = origObj._material;
         }
      }

      TestRnr(name, obj, rnr_data) {
         if (obj && rnr_data && rnr_data.vtxBuff) {
            return false;
         }
         // console.log("test rnr failed for obj =  ", obj);
         // console.log("test rnr failed for rnr_data =  ", rnr_data);
         // console.log("test rnr failed for rnr_data vtcBuff =  ", rnr_data.vtxBuff);

         let cnt = this[name] || 0;
         if (cnt++ < 1) console.log(name, obj, rnr_data);
         this[name] = cnt;
         return true;
      }

      GetLumAlphaTexture(name, callback) {
         let url = this.viewer.eve_path + 'textures/' + name;

         this.tex_cache.deliver(url,
            callback,
            (image) => {
               return new RC.Texture
                  (image, RC.Texture.WRAPPING.ClampToEdgeWrapping, RC.Texture.WRAPPING.ClampToEdgeWrapping,
                     RC.Texture.FILTER.LinearFilter, RC.Texture.FILTER.LinearFilter,
                     RC.Texture.FORMAT.LUMINANCE_ALPHA, RC.Texture.FORMAT.LUMINANCE_ALPHA,
                     RC.Texture.TYPE.UNSIGNED_BYTE,
                     image.width, image.height);
            },
            () => { this.viewer.request_render() }
         );
      }

      // `repeat` selects RepeatWrapping instead of ClampToEdge, for tiling
      // coefficients such as REveSMorph's fTexXC.
      //
      // The texture cache is keyed on the URL. The "#repeat" fragment gives the
      // repeating variant its own key; the browser strips it, so both variants
      // fetch the same file.
      GetRgbaTexture(name, callback, repeat) {
         let url = this.viewer.eve_path + 'textures/' + name;
         let wrap = repeat ? RC.Texture.WRAPPING.RepeatWrapping
                           : RC.Texture.WRAPPING.ClampToEdgeWrapping;

         this.tex_cache.deliver(repeat ? url + '#repeat' : url,
            callback,
            (image) => {
               return new RC.Texture
                  (image, wrap, wrap,
                     RC.Texture.FILTER.LinearFilter, RC.Texture.FILTER.LinearFilter,
                     RC.Texture.FORMAT.RGBA, RC.Texture.FORMAT.RGBA,
                     RC.Texture.TYPE.UNSIGNED_BYTE,
                     image.width, image.height);
            },
            () => { this.viewer.request_render() }
         );
      }

      AddMapToAllMaterials(o3d, tex) {
         if (o3d.material) o3d.material.addMap(tex);
         if (o3d.pickingMaterial) o3d.pickingMaterial.addMap(tex);
         if (o3d.outlineMaterial) o3d.outlineMaterial.addMap(tex);
      }

      AddTextureToMaterialMap(o3d, tex) {
         if (o3d.material) {
            o3d.material.clearMaps();
            o3d.material.addMap(tex);
         }
      }

      //----------------------------------------------------------------------------
      // Builder functions
      //----------------------------------------------------------------------------

      //==============================================================================
      // makeTrack
      //==============================================================================

      makeTrack(track, rnr_data) {
         if (this.TestRnr("track", track, rnr_data)) return null;

         let N = rnr_data.vtxBuff.length / 3;
         let track_width = 2 * track.fLineWidth;
         let track_color = RcCol(track.fLineColor);

         // if (EVE.JSR.browser.isWin) track_width = 1;  // not supported on windows

         let buf = new Float32Array((N - 1) * 6), pos = 0;
         for (let k = 0; k < (N - 1); ++k) {
            buf[pos] = rnr_data.vtxBuff[k * 3];
            buf[pos + 1] = rnr_data.vtxBuff[k * 3 + 1];
            buf[pos + 2] = rnr_data.vtxBuff[k * 3 + 2];

            let breakTrack = false;
            if (rnr_data.idxBuff)
               for (let b = 0; b < rnr_data.idxBuff.length; b++) {
                  if ((k + 1) == rnr_data.idxBuff[b]) {
                     breakTrack = true;
                     break;
                  }
               }

            if (breakTrack) {
               buf[pos + 3] = rnr_data.vtxBuff[k * 3];
               buf[pos + 4] = rnr_data.vtxBuff[k * 3 + 1];
               buf[pos + 5] = rnr_data.vtxBuff[k * 3 + 2];
            }
            else {
               buf[pos + 3] = rnr_data.vtxBuff[k * 3 + 3];
               buf[pos + 4] = rnr_data.vtxBuff[k * 3 + 4];
               buf[pos + 5] = rnr_data.vtxBuff[k * 3 + 5];
            }

            pos += 6;
         }

         const geom = new RC.Geometry();
         geom.vertices = new RC.Float32Attribute(buf, 3);

         const line = this.RcMakeStripes(geom, track_width, track_color);
         this.RcApplyStripesMaterials(track, line, 2);
         this.RcPickable(track, line);

         return line;
      }

      //==============================================================================
      // makeZText
      //==============================================================================

      makeZText(el, rnr_data) {
         // if (this.TestRnr("jet", el, rnr_data)) return null;

         let text = new RC.ZText({
            text: el.fText,
            xPos: el.fPosX,
            yPos: el.fPosY,
            fontSize: el.fFontSize,
            mode: el.fMode,
            fontHinting: el.fFontHinting,
            fontWeight: el.fFontWeight || 0.0,
            color: RcCol(el.fTextColor),
            alignH: el.fAlignH || 0,
            alignV: el.fAlignV || 0,
         });
         let url_base = this.viewer.top_path + 'sdf-fonts/' + el.fFont;
         this.tex_cache.deliver_font(url_base,
            (texture, font_metrics) => {
               text.setupFrameStuff((100 - el.fMainTransparency) / 100.0, el.fDrawFrame,
                  RcCol(el.fFillColor), el.fFillAlpha / 255.0,
                  RcCol(el.fLineColor), el.fLineAlpha / 255.0,
                  el.fExtraBorder, el.fLineWidth);
               text.setTextureAndFont(texture, font_metrics);
               if (el.fMode == 0) text.material.side = RC.FRONT_AND_BACK_SIDE;
            },
            (img) => RC.ZText.createDefaultTexture(img),
            () => this.viewer.request_render()
         );

         // No position here: EveScene sets the element's matrix on its node.
         // Movable if pickable; resizable unless the element turns it off.
         text.resizable = (el.fResizable === undefined) ? true : !!el.fResizable;
         if (el.fPickable) this.RcPickable(el, text);
         return text;
      }

      //==============================================================================
      // makeLogo
      //
      // A screen-space image for an overlay scene, drawn as an RC.ZLogo (a
      // ZSprite): constant pixel size, shape from the image alpha. It implements
      // the ZText interaction interface, so Overlay moves and resizes it as is.
      //==============================================================================

      makeLogo(el, rnr_data)
      {
         let logo = new RC.ZLogo({
            x:         el.fPosX,
            y:         el.fPosY,
            size:      el.fSize,
            opacity:   el.fOpacity,
            resizable: el.fResizable
         });

         // fSource is REveLogo::EImageSource_e: kImageDir (0) is the directory
         // registered with REveLogo::SetImageDir, kTextures (1) is ui5/eve7/textures,
         // kRemote (2) is an absolute URL. See REveLogo::GetFile for CORS caveats.
         let url;
         switch (el.fSource) {
            case 2:  url = el.fFile; break;
            case 1:  url = this.viewer.eve_path + 'textures/' + el.fFile; break;
            default: url = this.viewer.top_path + 'eve-images/' + el.fFile;
         }
         let iw = 0, ih = 0;

         this.tex_cache.deliver(url,
            (texture) => { logo.setLogoTexture(texture, iw, ih); },
            (img) => {
               iw = img.width; ih = img.height;
               // RGBA, unlike ZText's single-channel SDF atlas: the logo carries
               // its own colour and its outline comes from the alpha.
               return new RC.Texture(img,
                  RC.Texture.WRAPPING.ClampToEdgeWrapping, RC.Texture.WRAPPING.ClampToEdgeWrapping,
                  RC.Texture.FILTER.LinearFilter, RC.Texture.FILTER.LinearFilter,
                  RC.Texture.FORMAT.RGBA, RC.Texture.FORMAT.RGBA,
                  RC.Texture.TYPE.UNSIGNED_BYTE, img.width, img.height);
            },
            () => this.viewer.request_render()
         );

         if (el.fPickable) this.RcPickable(el, logo);
         return logo;
      }

      //==============================================================================
      // makeSMorph
      //
      // Generates the REveSMorph surface from its parameters, at unit size; the
      // element's transformation carries size, position and orientation. See the
      // REveSMorph class doc for why the geometry is built on the client.
      //==============================================================================

      makeSMorph(el, rnr_data)
      {
         const TWO_PI = 2 * Math.PI;

         const tl = Math.max(2, el.fTLevel);
         const pl = Math.max(3, el.fPLevel);

         // A closed sweep repeats the first column at the seam, at phi + 2pi,
         // so the texture can run to its right-hand edge instead of wrapping
         // back across the last quad. Same position, different u.
         const full  = (el.fPhiRange >= 1);
         const nPhi  = pl + (full ? 1 : 0);
         const nRing = tl + 1;

         let pos = new Float32Array(nRing * nPhi * 3);
         let nrm = new Float32Array(nRing * nPhi * 3);
         let uv  = new Float32Array(nRing * nPhi * 2);

         const dt = Math.PI * (el.fThetaMax - el.fThetaMin) / tl;
         const phi0 = TWO_PI * (el.fPhiMean - 0.5 * el.fPhiRange);
         // As in the original: the step divides by pl even on an open sweep,
         // so a patch falls one step short of its nominal range. Kept for
         // parity rather than corrected, since the two must agree.
         const dphi = TWO_PI * el.fPhiRange / pl;

         let t = Math.PI * el.fThetaMin;
         let last_ct = Math.cos(t) + 2.0 / tl;
         let vi = 0, ui = 0;

         for (let i = 0; i < nRing; ++i) {
            let ct, st;
            if (el.fEquiSurf) {
               // Equal surface area per ring rather than equal angle: cos(theta)
               // steps uniformly, which stops the quads collapsing at the poles.
               ct = last_ct - 2.0 / tl;
               if (ct < -1) ct = -1;
               st = Math.sin(Math.acos(ct));
            } else {
               ct = Math.cos(t);
               st = Math.sin(t);
               t += dt;
            }

            const twist = ct * el.fTx;
            const conv  = ct * el.fCx;
            let phi = phi0;

            for (let j = 0; j < nPhi; ++j, phi += dphi) {
               const x = ct;
               const y = (1 + conv) * st * Math.cos(phi + twist);
               const z = (1 + conv) * st * Math.sin(phi + twist);

               // Rotate about z by an angle proportional to x, which is the
               // polar axis here, as in SMorph.
               const a = x * el.fRz, ca = Math.cos(a), sa = Math.sin(a);
               const X = x * ca - y * sa;
               const Y = x * sa + y * ca;
               const Z = z;

               pos[vi] = X; pos[vi + 1] = Y; pos[vi + 2] = Z;

               // The position doubles as the normal. Exact on the unmorphed
               // sphere and good enough for modest fTx / fCx / fRz; the original
               // made the same trade.
               const l = Math.sqrt(X * X + Y * Y + Z * Z) || 1;
               nrm[vi] = X / l; nrm[vi + 1] = Y / l; nrm[vi + 2] = Z / l;
               vi += 3;

               let u = el.fTexX0 + el.fTexXC * phi / TWO_PI;
               const v = el.fTexY0 + el.fTexYC * Math.acos(Math.max(-1, Math.min(1, ct))) / Math.PI;
               // Offset successive wraps against each other -- a brick bond.
               if (el.fTexYOff != 0) u += Math.trunc(v) * el.fTexYOff;
               uv[ui] = u; uv[ui + 1] = v; ui += 2;
            }
            last_ct = ct;
         }

         let idx = new Uint32Array(tl * (nPhi - 1) * 6);
         let ii = 0;
         for (let i = 0; i < tl; ++i) {
            for (let j = 0; j < nPhi - 1; ++j) {
               const a = i * nPhi + j, b = a + nPhi;
               idx[ii++] = a; idx[ii++] = b; idx[ii++] = a + 1;
               idx[ii++] = b; idx[ii++] = b + 1; idx[ii++] = a + 1;
            }
         }

         let geo = new RC.Geometry();
         geo.vertices = new RC.BufferAttribute(pos, 3);
         geo.normals  = new RC.BufferAttribute(nrm, 3);
         geo.uv       = new RC.BufferAttribute(uv, 2);
         geo.indices  = new RC.BufferAttribute(idx, 1);

         let mop = 1 - el.fMainTransparency / 100;
         let mat = this.RcFancyMaterial(RcCol(el.fMainColor), mop);
         // Two-sided: a partial sweep in theta or phi is an open shell.
         mat.side = RC.FRONT_AND_BACK_SIDE;

         // RcFancyMaterial's specular is a green-tinted (0.3, 0.4, 0.3), which
         // tints a texture. Use a weaker neutral one.
         mat._specular = new RC.Color(0.12, 0.12, 0.12);
         mat._shininess = 24;

         this.RcSetElementBBox(geo, el);

         let mesh = new RC.Mesh(geo, mat);

         if (el.fTexture) {
            this.GetRgbaTexture(el.fTexture,
                                (tex) => { this.AddMapToAllMaterials(mesh, tex); },
                                true);
         }

         this.RcPickable(el, mesh);
         return mesh;
      }

      //==============================================================================
      // makeProjectionAxis
      //
      // Ticks arrive in projected coordinates, over a wider range and at a finer
      // subdivision than any one view needs. Under the orthographic camera of a
      // 2D view the map to screen is affine, so Overlay.updateProjectionAxes()
      // re-lays them on zoom and pan without a round trip to the server.
      //==============================================================================

      makeProjectionAxis(el, rnr_data)
      {
         // Unless fUseFgColor is false, the axis takes the viewer's foreground
         // colour, so it stays legible when the background changes.
         let use_fg = (el.fUseFgColor === undefined) ? true : !!el.fUseFgColor;
         let txt_col = use_fg ? this.viewer.fgCol : RcCol(el.fTextColor);

         let axis = new RC.ZTextAxis({
            fontSize:  el.fFontSize,
            color:     txt_col,
            axesMode:  el.fAxesMode,
            fontHinting: el.fFontHinting,
            fontWeight:  el.fFontWeight
         });

         // Ticks use the frame line colour; no plate behind an axis.
         axis.setupFrameStuff(1.0, false,
                              RcCol(el.fFillColor), 0.0,
                              use_fg ? this.viewer.fgCol : RcCol(el.fLineColor),
                              1.0, 0.0, 0.0);
         axis.use_fg_color = use_fg;   // so a later background flip can recolour it

         axis.setTicks({ pos: el.fTickPosH, lab: el.fTickLabH, maj: el.fTickMajH },
                       { pos: el.fTickPosV, lab: el.fTickLabV, maj: el.fTickMajV },
                       el.fAxesMode);

         let url_base = this.viewer.top_path + 'sdf-fonts/' + el.fFont;
         this.tex_cache.deliver_font(url_base,
            (texture, font_metrics) => { axis.setTextureAndFont(texture, font_metrics); },
            (img) => RC.ZText.createDefaultTexture(img),
            () => this.viewer.request_render()
         );

         return axis;
      }

      //==============================================================================
      // make Calorimeters
      //==============================================================================

      makeCalo3D(calo3D, rnr_data) {
         if (this.TestRnr("calo3D", calo3D, rnr_data)) return null;
         let body = new RC.Geometry();
         let vBuff = rnr_data.vtxBuff;
         let protoSize = 6 * 2 * 3;
         let protoIdcs = [0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0, 1, 2, 3, 1, 3, 0, 4, 7, 6, 4, 6, 5];
         let nBox = vBuff.length / 24;
         let idxBuff = new Uint32Array(nBox * protoSize);
         let p = 0;
         for (let i = 0; i < nBox; ++i) {
            let off = i * 8;
            for (let c = 0; c < protoSize; c++) {
               idxBuff[p++] = protoIdcs[c] + off;
            }
         }

         body.indices = new RC.BufferAttribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(rnr_data.vtxBuff, 3);
         // body.computeVertexNormals();

         let ci = rnr_data.idxBuff;
         let off = 0
         let colBuff = new Float32Array(nBox * 8 * 4);
         for (let x = 0; x < nBox; ++x) {
            let slice = ci[x * 2];
            let sliceColor = calo3D.sliceColors[slice];
            let tc = RcCol(sliceColor);
            for (let i = 0; i < 8; ++i) {
               colBuff[off] = tc.r;
               colBuff[off + 1] = tc.g;
               colBuff[off + 2] = tc.b;
               colBuff[off + 3] = 1.0;
               off += 4;
            }
         }
         body.vertColor = new RC.BufferAttribute(colBuff, 4);

         let mat = this.RcFancyMaterial(this.ColorBlack, 1.0, { side: RC.FRONT_SIDE });
         mat.useVertexColors = true;
         mat.normalFlat = true;

         let mesh = new RC.Mesh(body, mat);

         this.RcPickable(calo3D, mesh, false, Calo3DControl);

         return mesh;
      }

      makeCalo2D(calo2D, rnrData) {
         if (this.TestRnr("calo2D", calo2D, rnrData)) return null;
         let body = new RC.Geometry();
         let nSquares = rnrData.vtxBuff.length / 12;
         let nTriang = 2 * nSquares;

         let idxBuff = new Uint32Array(nTriang * 3);
         for (let s = 0; s < nSquares; ++s) {
            let boff = s * 6;
            let ioff = s * 4;

            // first triangle
            idxBuff[boff] = ioff;
            idxBuff[boff + 1] = ioff + 1;
            idxBuff[boff + 2] = ioff + 2;

            // second triangle
            idxBuff[boff + 3] = ioff + 2;
            idxBuff[boff + 4] = ioff + 3;
            idxBuff[boff + 5] = ioff;
         }

         body.indices = new RC.BufferAttribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(rnrData.vtxBuff, 3);
         // body.computeVertexNormals();

         let ci = rnrData.idxBuff;
         let colBuff = new Float32Array(nSquares * 4 * 4);
         let off = 0;
         for (let x = 0; x < nSquares; ++x) {
            let slice = ci[x * 2];
            let sliceColor = calo2D.sliceColors[slice];
            let tc = RcCol(sliceColor);
            for (let i = 0; i < 4; ++i) {
               colBuff[off] = tc.r;
               colBuff[off + 1] = tc.g;
               colBuff[off + 2] = tc.b;
               colBuff[off + 3] = 1.0;
               off += 4;
            }
         }
         body.vertColor = new RC.BufferAttribute(colBuff, 4);

         let mat = this.RcFlatMaterial(this.ColorBlack, 1);
         mat.useVertexColors = true;
         let mesh = new RC.Mesh(body, mat);

         this.RcPickable(calo2D, mesh, false, Calo2DControl);

         return mesh;
      }

      //==============================================================================
      // makeGeoTopNode
      //==============================================================================

      makeGeoTopNode(topNode, rnr_data) {

         const buf = new ArrayBuffer(4);
         const f32 = new Float32Array(buf);
         const u8 = new Uint8Array(buf);

         // f32[0] = rnr_data.vtxBuff[0];   // write float bits little indian test
         // console.log(u8[0], u8[1], u8[2], u8[3]);

         let g = new RC.Geometry();

         this.RcSetElementBBox(g, topNode);

         // let vatt = new RC.BufferAttribute(topNode.shapeVertices, 3);
         // g.vertices = new RC.BufferAttribute(topNode.shapeVertices, 3);
         g.vertices = RC.Float32Attribute(topNode.shapeVertices, 3);
         // g.indices = new RC.BufferAttribute(topNode.shapeIndices,1);
         g.indices = RC.Uint32Attribute(topNode.shapeIndices, 1);

         let mm = new RC.ZMultiMesh(g);
         // nodes info
         mm.nodeShapeIds = topNode.nodeShapeIds;
         mm.nodeTrans = topNode.nodeTrans;
         mm.nodeVisibility = topNode.nodeVisibility;

         // shapes poly info
         mm.shapeIndices = topNode.shapeIndices; // already in RC.Geomtery
         mm.shapeIndicesOff = topNode.shapeIndicesOff;
         mm.shapeIndicesSize = topNode.shapeIndicesSize;

         // shape vertex info
         mm.shapeVertices = topNode.shapeVertices; // aready in RC.Geometry

         // color
         const floatBuffer = new Float32Array(rnr_data.vtxBuff);
         const bytes = new Uint8Array(floatBuffer.buffer);
         // console.log("color ", bytes);
         mm.nodeColors = bytes; // aready in RC.Geometry

         // picking Ids: is this needed ???
         mm.nodeIds = topNode.nodeIds;

         mm.pickable = true;
         let pick_children = false;
         this.RcPickable(topNode, mm, pick_children);

         return mm;
      }

   } // class EveElements

   //==============================================================================

   EVE.EveElements = EveElements;

   return EveElements;
});
