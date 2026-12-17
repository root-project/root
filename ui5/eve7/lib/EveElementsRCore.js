sap.ui.define(['rootui5/eve7/lib/EveManager', 'rootui5/eve7/lib/RenderData', 'rootui5/eve7/lib/ElementMaker'],
              function (EveManager, RenderData, ElementMaker) {
   "use strict";

   // See also EveScene.js makeGLRepresentation(), there several members are
   // set for the top-level Object3D.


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
     * Picking: a set with secondary selection picks a box and sends
     * NewShapePicked() with the index of the visible digit. The server maps
     * it to the digit, which is the secondary index of the selection. The
     * server sends the selected boxes back as visible-digit indices,
     * extra.shape_idcs, see REveDigitSet::FillExtraSelectionData(). A set
     * without secondary selection is picked as the default control does it. */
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

         if (creator.RcPickable(el, zshape, true))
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

         const mat = creator.RcFancyMaterial(creator.ColorWhite, 1.0, { side: RC.FRONT_SIDE });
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
         if (creator.RcPickable(el, mesh, false))
            mesh.get_ctrl = () => this;
         return mesh;
      }

      // Control

      /** A set with secondary selection picks single boxes. */
      picksBoxes() {
         return !!this.el.fSecondarySelect;
      }

      /** The selected boxes, extra.shape_idcs: the instances of an instanced
        * set, a mesh of their triangles for a kBT_Vertices set. sec_idcs are
        * digit indices, which differ from these when digits are hidden. */
      DrawForSelection(sec_idcs, res, extra) {
         if (!this.picksBoxes())
            return super.DrawForSelection(sec_idcs, res, extra);

         const shape_idcs = (extra && extra.shape_idcs) || [];
         if (this.el.instanced === true) {
            // An empty list would outline every instance.
            if (shape_idcs.length > 0) {
               res.instance_object = this.obj3d;
               res.instance_sec_idcs = shape_idcs;
            }
            return;
         }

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

      /** The visible-digit index: the instance of an instanced set, the box
        * of a picked vertex of a kBT_Vertices set. */
      extractIndex(instance) {
         if (!this.picksBoxes() || this.el.instanced === true)
            return super.extractIndex(instance);
         return Math.floor(instance / 8);
      }

      elementSelectedSendMIR(idx, selectionId, event) {
         if (!Number.isInteger(idx)) return false;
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

      /** The highlight is sent only when it changes. The server toggles a box
        * that is picked again, so a second hover on the highlighted box would
        * clear its highlight and its tooltip. The highlight record holds the
        * digit in sec_idcs and the visible-digit index in extra.shape_idcs,
        * and idx is a visible-digit index. */
      elementHighlighted(idx, event) {
         if (!this.picksBoxes())
            return super.elementHighlighted(idx, event);
         if (!Number.isInteger(idx)) return false;
         const mgr = this.scene.mgr;
         const hs = mgr.GetElement(mgr.global_highlight_id);
         const a = hs ? hs.prev_sel_list : null;
         const shown = (a && a.length === 1 && a[0].primary === this.el.fElementId && a[0].extra)
                     ? a[0].extra.shape_idcs : null;
         if (shown && shown.length === 1 && shown[0] === idx)
            return true;
         if (mgr.CheckSendThreshold())
            return true;
         return this.elementSelectedSendMIR(idx, mgr.global_highlight_id, event);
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

         if (creator.RcPickable(el, s, true))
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

         if (creator.RcPickable(el, mesh, true))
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
         if (creator.RcPickable(el, mesh, false))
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
         if (creator.RcPickable(el, mesh, false))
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
         if (creator.RcPickable(el, mesh, true))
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
            creator.RcPickable(el, mesh, true);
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
   // ZLines maker classes: tracks and lines
   // ===================================================================================

   /** The base of the makers whose drawing is one RC.ZLines over the entries
     * `pts` and `tbl`, both as textures; REveZLinesData on the server writes
     * them. The tables texture's image starts with the header texel
     * (nStrokes, nSegs, segBase, version), from which ZLines reads the counts;
     * stroke k at texel 1 + k is (firstSeg, nSeg, rgba, flags), segment s at
     * texel segBase + 2 s has its stroke in .w.
     *
     * A subclass gives the quads per segment, the width mode and the width,
     * samples(), screenWidth() and lineWidth(). */
   class ZLinesMaker extends ElementMaker {

      build(rd) {
         const el = this.el, en = rd.entries;
         if (!en || !en.pts || !en.tbl || !en.pts.array || !en.tbl.array) return null;

         const zl = new RC.ZLines(null, { samples: this.samples(), screenWidth: this.screenWidth() });
         zl.setTextures(RenderData.toTexture(en.pts), RenderData.toTexture(en.tbl));
         this.applyCoreJson(zl);

         const creator = this.scene.creator;
         zl.frustumCulled = false;
         if (creator.RcSetElementBBox(zl.geometry, el)) zl.frustumCulled = true;

         if (creator.RcPickable(el, zl, false))
            zl.get_ctrl = () => this;
         return zl;
      }

      /** Samples, the width mode and the line widths of the ZLines material's
        * passes, from the core JSON. In pixels the drawing pass runs
        * supersampled, picking and outline do not; picking takes twice the
        * width, as the Stripes of REveStraightLineSet do. */
      applyCoreJson(zl) {
         const creator = this.scene.creator;
         zl.samples = this.samples();
         zl.screenWidth = this.screenWidth();
         const w = this.lineWidth();
         if (zl.screenWidth) {
            const m = zl.material, MODE = RC.Material.MODE;
            m.lineWidth = w * creator.LINE_WIDTH_FAC * creator.SSAA;
            m.setLineWidth(2 * w * creator.LINE_WIDTH_FAC, MODE.PICK);
            m.setLineWidth(w * creator.LINE_WIDTH_FAC, MODE.OUTLINE);
         } else {
            zl.lineWidth = w;
         }
      }

      refresh() {
         this.applyCoreJson(this.obj3d);
         return true;
      }

      /** The planner walks the tables texture's image, so a new array for
        * `tbl` means a new draw plan. */
      updateEntries(tags) {
         const zl = this.obj3d;
         for (const tag of tags) {
            const e = this.el.render_data.entries[tag];
            if (!e || !e.gpu) continue;
            e.gpu.image = e.array;
            if (tag === "tbl") zl.tablesChanged();
            else if (tag === "pts") zl.pointsChanged();
         }
         return true;
      }

      /** Frees the ZLines' arena memory, the walk state and the mirrors of
        * the textures; the textures belong to the entries. */
      dispose() {
         if (this.obj3d && this.obj3d.dispose) this.obj3d.dispose();
      }

      tables() {
         const tex = this.obj3d ? this.obj3d.tablesTexture : null;
         return tex ? tex.image : null;
      }

   } // class ZLinesMaker


   /** The maker of an REveLine and an REveTrack, and of their projected
     * copies: one stroke of a ZLines, see REveLine. A line without
     * directions that is not smooth has the straight flag on every segment
     * and is drawn with straight segments, a smooth one as the Catmull-Rom
     * curve through its points. A line with directions is the curve with
     * those tangents, Catmull-Rom where a direction is zero. A track's points
     * have the unit momenta, and a projected track's stroke has no segment
     * across a break.
     *
     * The width is the line width in pixels. A segment has up to 32 quads,
     * fewer by the level of detail. The colour is
     * the stroke's, set from the main colour when the drawing is built and
     * written in place when the main colour changes. Picking and selection
     * are the default control's: a track has no secondary selection, so the
     * picked segment does not matter. The control does not support
     * fAlwaysSecSelect on a line or a track: it would send the picked segment
     * as the index of a point, which a kink or a break offsets. */
   class TrackMaker extends ZLinesMaker {

      samples() { return 32; }
      screenWidth() { return true; }
      lineWidth() { return this.el.fLineWidth || 1; }

      /** The main colour from the client's palette as the stroke's
        * 0xRRGGBBAA, as RcCol() gives it to the other makers. A component can
        * differ by one from the server's packing, REveZLinesData::RGBA(). */
      strokeRGBA() {
         const c = RcCol(this.el.fMainColor);
         const b = (v) => Math.max(0, Math.min(255, Math.round(255 * v)));
         return ((b(c.r) << 24) | (b(c.g) << 16) | (b(c.b) << 8) | 255) | 0;
      }

      /** The stroke takes the main colour before the drawing is made, so that
        * a drawing built from data cached before a colour change, in a viewer
        * opened later, has the new colour. refresh() then compares with the
        * colour written here and rewrites the tables only for a new colour. */
      build(rd) {
         const t = rd.entries && rd.entries.tbl && rd.entries.tbl.array;
         const rgba = this.strokeRGBA();
         const changed = t && t[0] === 1 && t[6] !== rgba;
         if (changed) t[6] = rgba;
         const zl = super.build(rd);
         if (zl && changed) zl.tablesChanged();
         this.applied_rgba = rgba;
         return zl;
      }

      /** A core JSON change, of the width or of the main colour: both are
        * applied in place, the colour into the stroke texel of the tables
        * image, which every viewer's drawing shares. */
      refresh() {
         super.refresh();
         const t = this.tables();
         if (t && t[0] === 1) {
            const rgba = this.strokeRGBA();
            if (rgba !== this.applied_rgba) {
               t[6] = rgba;
               this.applied_rgba = rgba;
               this.obj3d.tablesChanged();
            }
         }
         return true;
      }

   } // class TrackMaker

   ElementMaker.register("makeTrack", TrackMaker);


   /** The maker of an REveTrackSet, drawn by one RC.ZLines from the entries
     * `pts` and `tbl`, see ZLinesMaker.
     *
     * Picking and selection: the pick pass returns a segment; the server
     * selects strokes; the outline pass draws a list of segments. The tables
     * texture's image maps between the two. */
   class TrackSetMaker extends ZLinesMaker {

      samples() { return this.el.fSamples; }
      screenWidth() { return this.el.fScreenWidth; }
      lineWidth() { return this.el.fLineWidth; }

      // Control

      extractIndex(instance) {
         const t = this.tables();
         if (!t || !Number.isInteger(instance) || instance < 0 || instance >= t[1]) return undefined;
         return t[4 * (t[2] + 2 * instance) + 3];
      }

      /** The segments of the visible strokes among `strokes`; all visible
        * strokes when it is empty. */
      segmentsOfStrokes(strokes) {
         const t = this.tables();
         const segs = [];
         if (!t) return segs;
         const nst = t[0];
         const add = (k) => {
            if (k < 0 || k >= nst) return;
            const o = 4 * (1 + k);
            if ((t[o + 3] & 1) === 0) return;
            for (let s = t[o], e = t[o] + t[o + 1]; s < e; ++s) segs.push(s);
         };
         if (strokes.length > 0)
            for (const k of strokes) add(k);
         else
            for (let k = 0; k < nst; ++k) add(k);
         return segs;
      }

      DrawForSelection(sec_idcs, res) {
         // An empty list would make ZLines draw its whole plan.
         const segs = this.segmentsOfStrokes(sec_idcs);
         if (segs.length > 0) {
            res.instance_object = this.obj3d;
            res.instance_sec_idcs = segs;
         }
      }

      elementSelectedSendMIR(idx, selectionId, event) {
         if (idx === undefined) return false;
         const multi = event?.ctrlKey ? true : false;
         const fcall = "NewShapePicked(" + idx + ", " + selectionId + ", " + multi + ")";
         this.scene.mgr.SendMIR(fcall, this.el.fElementId, "ROOT::Experimental::REveTrackSet");
         return true;
      }

      elementSelected(idx, event) {
         return this.elementSelectedSendMIR(idx, this.scene.mgr.global_selection_id, event);
      }

      /** The highlight is sent only when it changes. The server toggles a
        * stroke that is picked again, so a second hover on the highlighted
        * stroke would clear its highlight and its tooltip. */
      elementHighlighted(idx, event) {
         if (idx === undefined) return false;
         const mgr = this.scene.mgr;
         const hs = mgr.GetElement(mgr.global_highlight_id);
         const a = hs ? hs.prev_sel_list : null;
         if (a && a.length === 1 && a[0].primary === this.el.fElementId &&
             a[0].sec_idcs && a[0].sec_idcs.length === 1 && a[0].sec_idcs[0] === idx)
            return true;
         if (mgr.CheckSendThreshold())
            return true;
         return this.elementSelectedSendMIR(idx, mgr.global_highlight_id, event);
      }

   } // class TrackSetMaker

   ElementMaker.register("makeTrackSet", TrackSetMaker);


   // ===================================================================================
   // Calorimeter maker classes
   // ===================================================================================

   // The twelve face triangles of a calorimeter box over its eight vertices,
   // see REveCalo3D.
   const kCaloBoxIdcs = [0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0, 1, 2, 3, 1, 3, 0, 4, 7, 6, 4, 6, 5];

   /** Per-vertex RGBA floats for the nCells cells of calorimeter `el`, nVert
     * vertices each: every vertex of a cell has the colour of the cell's
     * slice, the second component of `ids`, from the core JSON's
     * sliceColors. */
   function CaloVertexColors(el, ids, nCells, nVert) {
      const colBuff = new Float32Array(nCells * nVert * 4);
      const cols = [];
      let off = 0;
      for (let x = 0; x < nCells; ++x) {
         const slice = ids[x * 2 + 1];
         const tc = cols[slice] || (cols[slice] = RcCol(el.sliceColors[slice]));
         for (let i = 0; i < nVert; ++i) {
            colBuff[off] = tc.r;
            colBuff[off + 1] = tc.g;
            colBuff[off + 2] = tc.b;
            colBuff[off + 3] = 1.0;
            off += 4;
         }
      }
      return colBuff;
   }

   /** The cells of calorimeter `el` in `extra`, the per-calorimeter records
     * of a selection, see REveCaloViz::WriteCoreJsonSelection(). */
   function CaloSelectedCells(el, extra) {
      for (let i = 0; i < extra.length; i++)
         if (extra[i].caloVizId == el.fElementId)
            return extra[i].cells;
   }

   /** The maker of an REveCalo3D: an RC.Mesh of one box per cell, the eight
     * vertices of each in the entry `pos`, see REveCalo3D, with the twelve
     * face triangles indexed here and every vertex in the colour of its
     * cell's slice. The entry `cell` holds each box's (tower, slice), `val`
     * its value.
     *
     * Picking: a picked box sends NewTowerPicked(tower, slice). The server's
     * selection comes back as cells with the fraction of each that is
     * selected, and is outlined as those boxes with vertices 4 to 7 moved to
     * that fraction of the way from vertices 0 to 3. */
   class Calo3DMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator, en = rd.entries || {};
         if (!en.pos || !en.pos.array || !en.cell || !en.cell.array) return null;

         const protoSize = kCaloBoxIdcs.length;
         const nBox = en.pos.count / 8;
         const idxBuff = new Uint32Array(nBox * protoSize);
         let p = 0;
         for (let i = 0; i < nBox; ++i) {
            const off = i * 8;
            for (let c = 0; c < protoSize; c++)
               idxBuff[p++] = kCaloBoxIdcs[c] + off;
         }

         const body = new RC.Geometry();
         body.indices = new RC.BufferAttribute(idxBuff, 1);
         body.vertices = RenderData.toAttribute(en.pos);
         body.vertColor = new RC.BufferAttribute(CaloVertexColors(el, en.cell.array, nBox, 8), 4);

         const mat = creator.RcFancyMaterial(creator.ColorWhite, 1.0, { side: RC.FRONT_SIDE });
         mat.useVertexColors = true;
         mat.normalFlat = true;

         const mesh = new RC.Mesh(body, mat);
         if (creator.RcPickable(el, mesh, false))
            mesh.get_ctrl = () => this;
         return mesh;
      }

      // Control

      DrawForSelection(sec_idcs, res, extra) {
         const en = this.el.render_data.entries;
         const vtx = en.pos.array, ids = en.cell.array;
         const cells = CaloSelectedCells(this.el, extra);

         // The box of each selected cell, by its (tower, slice).
         const nbox = ids.length / 2;
         const nBoxSelected = parseInt(cells.length);
         const boxIdcs = [];
         for (let i = 0; i < cells.length; i++) {
            const tower = cells[i].t;
            const slice = cells[i].s;
            for (let r = 0; r < nbox; r++) {
               if (ids[r * 2] == tower && ids[r * 2 + 1] == slice) {
                  boxIdcs.push(r);
                  break;
               }
            }
         }

         const idxBuff = [];
         const vtxBuff = new Float32Array(nBoxSelected * 8 * 3);
         for (let i = 0; i < nBoxSelected; ++i) {
            const box_idx = boxIdcs[i];
            for (let c = 0; c < 8; c++) {
               const off = i * 24 + c * 3;
               const pos = box_idx * 24 + c * 3;
               vtxBuff[off] = vtx[pos];
               vtxBuff[off + 1] = vtx[pos + 1];
               vtxBuff[off + 2] = vtx[pos + 2];
            }

            // fix top corners, select can be partial
            for (let c = 0; c < 4; c++) {
               let pos = box_idx * 24 + c * 3;
               const v1x = vtx[pos];
               const v1y = vtx[pos + 1];
               const v1z = vtx[pos + 2];
               pos += 12;
               const v2x = vtx[pos];
               const v2y = vtx[pos + 1];
               const v2z = vtx[pos + 2];

               const off = i * 24 + 12 + c * 3;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
               vtxBuff[off + 2] = v1z + cells[i].f * (v2z - v1z);
            }

            for (let c = 0; c < 36; c++)
               idxBuff.push(kCaloBoxIdcs[c] + i * 8);
         }

         const body = new RC.Geometry();
         body.indices = RC.Uint32Attribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(vtxBuff, 3);
         body.computeVertexNormals(); // XX should not need it when we have dFdx/y

         const mesh = new RC.Mesh(body, null);
         mesh._modelViewMatrix = this.obj3d._modelViewMatrix;
         mesh._normalMatrix = this.obj3d._normalMatrix;
         mesh._material = this.obj3d._material;

         res.geom.push(mesh);
      }

      extractIndex(instance) {
         return Math.floor(instance / 8);
      }

      getTooltipText(idx) {
         const el = this.el, en = el.render_data.entries;
         const val = en.val.array[idx];
         const slice = en.cell.array[idx * 2 + 1];
         const caloData = this.scene.mgr.GetElement(el.dataId);

         const vbuff = en.pos.array;
         const p = idx * 24;
         const x = vbuff[p];
         const y = vbuff[p + 1];
         const z = vbuff[p + 2];

         const phi = Math.acos(x / Math.sqrt(x * x + y * y));
         const cosTheta = z / Math.sqrt(x * x + y * y + z * z);
         let eta = 0;
         if (cosTheta * cosTheta < 1) {
            eta = -0.5 * Math.log((1.0 - cosTheta) / (1.0 + cosTheta));
         }

         return caloData.sliceInfos[slice].name + "\n" + Math.floor(val * 100) / 100 +
            " (" + Math.floor(eta * 100) / 100 + ", " + Math.floor(phi * 100) / 100 + ")";
      }

      /** NewTowerPicked(tower, slice, selectionId, multi) for box idx. */
      towerPickedMIR(idx, selectionId, multi) {
         const ids = this.el.render_data.entries.cell.array;
         return "NewTowerPicked(" + ids[idx * 2] + ", " + ids[idx * 2 + 1] + ", " + selectionId + ", " + multi + ")";
      }

      elementSelected(idx, event) {
         const mgr = this.scene.mgr;
         const multi = event?.ctrlKey ? true : false;
         mgr.SendMIR(this.towerPickedMIR(idx, mgr.global_selection_id, multi), this.el.fElementId, "ROOT::Experimental::REveCalo3D");
         return true;
      }

      elementHighlighted(idx /*, event */) {
         const mgr = this.scene.mgr;
         mgr.SendMIR(this.towerPickedMIR(idx, mgr.global_highlight_id, false), this.el.fElementId, "ROOT::Experimental::REveCalo3D");
      }

   } // class Calo3DMaker

   ElementMaker.register("makeCalo3D", Calo3DMaker);


   /** The maker of an REveCalo2D: an RC.Mesh of one quad per slice and bin,
     * the four corners of each in the entry `pos`, see REveCalo2D, as two
     * triangles, every vertex in the colour of its quad's slice. The entry
     * `bin` holds each quad's (bin, slice), `val` its value.
     *
     * Picking: a picked quad sends NewBinPicked(bin, slice), the bin negated
     * when the quad's first corner has y < 0, which in RhoZ is a quad below
     * the axis. The selection is outlined as the selected quads cut at the
     * selected fraction of their height. */
   class Calo2DMaker extends ElementMaker {

      build(rd) {
         const el = this.el, creator = this.scene.creator, en = rd.entries || {};
         if (!en.pos || !en.pos.array || !en.bin || !en.bin.array) return null;

         const nSquares = en.pos.count / 4;
         const nTriang = 2 * nSquares;
         const idxBuff = new Uint32Array(nTriang * 3);
         for (let s = 0; s < nSquares; ++s) {
            const boff = s * 6;
            const ioff = s * 4;

            // first triangle
            idxBuff[boff] = ioff;
            idxBuff[boff + 1] = ioff + 1;
            idxBuff[boff + 2] = ioff + 2;

            // second triangle
            idxBuff[boff + 3] = ioff + 2;
            idxBuff[boff + 4] = ioff + 3;
            idxBuff[boff + 5] = ioff;
         }

         const body = new RC.Geometry();
         body.indices = new RC.BufferAttribute(idxBuff, 1);
         body.vertices = RenderData.toAttribute(en.pos);
         body.vertColor = new RC.BufferAttribute(CaloVertexColors(el, en.bin.array, nSquares, 4), 4);

         const mat = creator.RcFlatMaterial(creator.ColorWhite, 1);
         mat.useVertexColors = true;

         const mesh = new RC.Mesh(body, mat);
         if (creator.RcPickable(el, mesh, false))
            mesh.get_ctrl = () => this;
         return mesh;
      }

      // Control

      DrawForSelection(sec_idcs, res, extra) {
         const en = this.el.render_data.entries;
         const vtx = en.pos.array, ids = en.bin.array;
         const cells = CaloSelectedCells(this.el, extra);

         // The quad of each selected (bin, slice); a negative bin is the
         // quad below the axis.
         const nbox = ids.length / 2;
         const nBoxSelected = cells.length;
         const boxIdcs = [];
         for (let i = 0; i < cells.length; i++) {
            const bin = cells[i].b;
            const slice = cells[i].s;
            for (let r = 0; r < nbox; r++) {
               if (ids[r * 2 + 1] == slice) {
                  if (bin > 0 && ids[r * 2] == bin) {
                     boxIdcs.push(r);
                     break;
                  } else if (bin < 0 && ids[r * 2] == Math.abs(bin) && vtx[r * 12 + 1] < 0) {
                     boxIdcs.push(r);
                     break;
                  }
               }
            }
         }

         const idxBuff = [];
         const vtxBuff = new Float32Array(nBoxSelected * 4 * 3);
         const protoIdcs = [0, 1, 2, 2, 3, 0];
         for (let i = 0; i < nBoxSelected; ++i) {
            const BoxIdcs = boxIdcs[i];
            for (let v = 0; v < 4; v++) {
               const off = i * 12 + v * 3;
               const pos = BoxIdcs * 12 + v * 3;
               vtxBuff[off] = vtx[pos];
               vtxBuff[off + 1] = vtx[pos + 1];
               vtxBuff[off + 2] = vtx[pos + 2];
            }
            {
               // fix vertex 1
               let pos = BoxIdcs * 12;
               const v1x = vtx[pos];
               const v1y = vtx[pos + 1];
               pos += 3;
               const v2x = vtx[pos];
               const v2y = vtx[pos + 1];
               const off = i * 12 + 3;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
            }
            {
               // fix vertex 2
               let pos = BoxIdcs * 12 + 3 * 3;
               const v1x = vtx[pos];
               const v1y = vtx[pos + 1];
               pos -= 3;
               const v2x = vtx[pos];
               const v2y = vtx[pos + 1];
               const off = i * 12 + 3 * 2;
               vtxBuff[off] = v1x + cells[i].f * (v2x - v1x);
               vtxBuff[off + 1] = v1y + cells[i].f * (v2y - v1y);
            }
            for (let c = 0; c < 6; c++)
               idxBuff.push(protoIdcs[c] + i * 4);
         }

         const body = new RC.Geometry();
         body.indices = RC.Uint32Attribute(idxBuff, 1);
         body.vertices = new RC.BufferAttribute(vtxBuff, 3);
         body.computeVertexNormals();

         const mesh = new RC.Mesh(body, null);
         mesh._modelViewMatrix = this.obj3d._modelViewMatrix;
         mesh._normalMatrix = this.obj3d._normalMatrix;
         mesh._material = this.obj3d._material;

         res.geom.push(mesh);
      }

      extractIndex(instance) {
         return Math.floor(instance / 4);
      }

      getTooltipText(idx) {
         const el = this.el, en = el.render_data.entries;
         const val = en.val.array[idx];
         const slice = en.bin.array[idx * 2 + 1];
         const sname = "Slice " + slice;

         const vbuff = en.pos.array;
         const p = idx * 12;
         const x = vbuff[p];
         const y = vbuff[p + 1];

         if (el.isRPhi) {
            const phi = Math.acos(x / Math.sqrt(x * x + y * y)) * Math.sign(y);
            return sname + " " + Math.floor(val * 100) / 100 +
               " (" + Math.floor(phi * 100) / 100 + ")";
         }
         else {
            const cosTheta = x / Math.sqrt(x * x + y * y);
            let eta = 0;
            if (cosTheta * cosTheta < 1) {
               eta = -0.5 * Math.log((1.0 - cosTheta) / (1.0 + cosTheta));
            }

            return sname + " " + Math.floor(val * 100) / 100 +
               " (" + Math.floor(eta * 100) / 100 + ")";
         }
      }

      elementSelectedSendMIR(idx, selectionId, event) {
         const el = this.el, en = el.render_data.entries;
         const multi = event?.ctrlKey ? true : false;
         let bin = en.bin.array[idx * 2];
         const slice = en.bin.array[idx * 2 + 1];
         // The sign tells RhoZ quads below the axis from those above.
         if (en.pos.array[idx * 12 + 1] < 0) bin = -bin;

         const fcall = "NewBinPicked(" + bin + ", " + slice + ", " + selectionId + ", " + multi + ")";
         this.scene.mgr.SendMIR(fcall, el.fElementId, "ROOT::Experimental::REveCalo2D");
         return true;
      }

      elementSelected(idx, event) {
         return this.elementSelectedSendMIR(idx, this.scene.mgr.global_selection_id, event);
      }

      elementHighlighted(idx, event) {
         return this.elementSelectedSendMIR(idx, this.scene.mgr.global_highlight_id, event);
      }

   } // class Calo2DMaker

   ElementMaker.register("makeCalo2D", Calo2DMaker);


   // ===================================================================================
   // Text, logo, projection axis, SMorph and top node maker classes
   // ===================================================================================

   /** The maker of an REveText: an RC.ZText laid out from the core JSON; the
     * render data has no entries. The font, an SDF atlas and its metrics,
     * comes from the viewer's texture cache, at once when it is cached and
     * else when it has loaded: the cache calls back with it, the callback
     * gives the text its font and frame, and the cache then requests a
     * render. The drawing is not rebuilt. A pickable text is picked as the
     * default control does it. */
   class ZTextMaker extends ElementMaker {

      build() {
         const el = this.el, creator = this.scene.creator, viewer = creator.viewer;

         const text = new RC.ZText({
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
         const url_base = viewer.top_path + 'sdf-fonts/' + el.fFont;
         creator.tex_cache.deliver_font(url_base,
            (texture, font_metrics) => {
               text.setupFrameStuff((100 - el.fMainTransparency) / 100.0, el.fDrawFrame,
                  RcCol(el.fFillColor), el.fFillAlpha / 255.0,
                  RcCol(el.fLineColor), el.fLineAlpha / 255.0,
                  el.fExtraBorder, el.fLineWidth);
               text.setTextureAndFont(texture, font_metrics);
               if (el.fMode == 0) text.material.side = RC.FRONT_AND_BACK_SIDE;
            },
            (img) => RC.ZText.createDefaultTexture(img),
            () => viewer.request_render()
         );

         // No position here: EveScene sets the element's matrix on its node.
         // Movable if pickable; resizable unless the element turns it off.
         text.resizable = (el.fResizable === undefined) ? true : !!el.fResizable;
         if (creator.RcPickable(el, text, true))
            text.get_ctrl = () => this;
         return text;
      }

   } // class ZTextMaker

   ElementMaker.register("makeZText", ZTextMaker);


   /** The maker of an REveLogo: a screen-space image for an overlay scene,
     * drawn as an RC.ZLogo (a ZSprite), its shape from the image alpha. It
     * implements the ZText interaction interface, so Overlay moves and resizes
     * it. The render data has no entries; the image named in the core JSON
     * comes from the viewer's texture cache, as the text's font does. Picked
     * as the default control does it.
     *
     * ZLogo takes its position in the (0,1) overlay box, the image centred on
     * it, and its size in CSS pixels. The maker places it from the logo's
     * units, REveLogo::EUnits, whenever the view changes size, and keeps a
     * move or a resize in those units. In pixels the edge an offset counts
     * from stays the edge it counts from. A resize from the grip keeps the
     * opposite corner, the top left, where it is. */
   class LogoMaker extends ElementMaker {

      build() {
         const el = this.el, creator = this.scene.creator, viewer = creator.viewer;

         const logo = new RC.ZLogo({
            opacity:   el.fOpacity,
            resizable: el.fResizable
         });
         this.logo = logo;
         this.viewer = viewer;

         // The placement in the logo's units. In pixels, the edges the offsets
         // count from, and the offsets; an offset in (-1, 0) is flush.
         const px = (el.fUnits === 1);
         this.place_px = px;
         this.size = el.fSize;
         if (px) {
            this.from_right = el.fPosX < 0;
            this.from_top = el.fPosY < 0;
            const flush = (v) => (v > -1 ? 0 : -v);
            this.off_x = this.from_right ? flush(el.fPosX) : el.fPosX;
            this.off_y = this.from_top ? flush(el.fPosY) : el.fPosY;
         } else {
            this.x = el.fPosX;
            this.y = el.fPosY;
         }

         // The overlay is drawn into a target RQ_SSAA times the canvas. ZLogo
         // gives the shader its size, frame and grip in device pixels of the
         // canvas, from the view height of its pixel scale, so that height is
         // the target's.
         const ssaa = Number(viewer.RQ_SSAA) || 1;
         const proto = RC.ZLogo.prototype;
         logo.setPixelScale = (f, W, H) => proto.setPixelScale.call(logo, f, W, H * ssaa);
         logo.setPixelScale(logo._pxToScreen, 0, logo._vpH);

         // Overlay calls these on a move, a resize and a new view size; ZLogo's
         // own versions work in overlay fractions and CSS pixels.
         logo.ovlSetPos = (x, y) => { proto.ovlSetPos.call(logo, x, y); this.keepPos(x, y); };
         logo.ovlSetSize = (s) => this.resize(s);
         logo.ovlPlace = () => this.place();
         logo.setLogoTexture = (tex, w, h) => { proto.setLogoTexture.call(logo, tex, w, h); this.place(); };

         // The scale sets the logo's size in device pixels and its grip.
         viewer.overlay.givePixelScale(logo);
         this.place();

         // fSource is REveLogo::EImageSource_e: kImageDir (0) is the directory
         // registered with REveLogo::SetImageDir, kTextures (1) is ui5/eve7/textures,
         // kRemote (2) is an absolute URL. See REveLogo::GetFile for CORS caveats.
         let url;
         switch (el.fSource) {
            case 2:  url = el.fFile; break;
            case 1:  url = viewer.eve_path + 'textures/' + el.fFile; break;
            default: url = viewer.top_path + 'eve-images/' + el.fFile;
         }
         let iw = 0, ih = 0;

         creator.tex_cache.deliver(url,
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
            () => viewer.request_render()
         );

         if (creator.RcPickable(el, logo, true))
            logo.get_ctrl = () => this;
         // Overlay's click handler reads the element from the object it picked.
         logo.eve_el = el;

         // ZLogo's position is its own matrix, and EveScene sets the element's
         // matrix on the drawing it gets, so the logo goes into a group that
         // takes that matrix.
         const holder = new RC.Group();
         holder.add(logo);
         return holder;
      }

      /** The view's size in CSS pixels. */
      cssView() {
         const c = this.viewer.canvas, pr = c.pixelRatio || 1;
         return { w: Math.max(c.width / pr, 1), h: Math.max(c.height / pr, 1) };
      }

      /** The image's half width and half height, in overlay fractions. */
      halfExtent(view) {
         const l = this.logo;
         const hy = 0.5 * l.ovlGetSize() / view.h;
         return { hx: hy * l._aspect_wh * view.h / view.w, hy: hy };
      }

      /** Place the ZLogo from the logo's units and the view's size. The size
        * is capped at ten view heights. */
      place() {
         const l = this.logo, proto = RC.ZLogo.prototype, view = this.cssView();
         const css = Math.min(this.place_px ? this.size : this.size * view.h, 10 * view.h);
         proto.ovlSetSize.call(l, css);
         if (!this.place_px) {
            proto.ovlSetPos.call(l, this.x, this.y);
            return;
         }
         const e = this.halfExtent(view);
         const fx = this.off_x / view.w + e.hx, fy = this.off_y / view.h + e.hy;
         proto.ovlSetPos.call(l, this.from_right ? 1 - fx : fx, this.from_top ? 1 - fy : fy);
      }

      /** After a move: the position in the logo's units. */
      keepPos(x, y) {
         if (!this.place_px) { this.x = x; this.y = y; return; }
         const view = this.cssView(), e = this.halfExtent(view);
         this.off_x = (this.from_right ? 1 - x : x) * view.w - e.hx * view.w;
         this.off_y = (this.from_top ? 1 - y : y) * view.h - e.hy * view.h;
      }

      /** After a resize: the size in the logo's units. */
      keepSize() {
         const css = this.logo.ovlGetSize();
         this.size = this.place_px ? css : css / this.cssView().h;
      }

      /** Resize to `s` CSS pixels, capped as in place(), keeping the top-left
        * corner in place: Overlay resizes from the grip at the bottom right
        * and expects the grip to follow the pointer. The new size and
        * position are kept in the logo's units. */
      resize(s) {
         const l = this.logo, proto = RC.ZLogo.prototype, view = this.cssView();
         const [x, y] = l.ovlGetPos();
         const e0 = this.halfExtent(view);
         proto.ovlSetSize.call(l, Math.min(s, 10 * view.h));
         this.keepSize();
         const e1 = this.halfExtent(view);
         const nx = x - e0.hx + e1.hx, ny = y + e0.hy - e1.hy;
         proto.ovlSetPos.call(l, nx, ny);
         this.keepPos(nx, ny);
      }

   } // class LogoMaker

   ElementMaker.register("makeLogo", LogoMaker);


   /** The maker of an REveProjectionAxis: an RC.ZTextAxis with the ticks of
     * the core JSON. The render data has no entries.
     *
     * Ticks arrive in projected coordinates, over a wider range and at a finer
     * subdivision than any one view needs. Under the orthographic camera of a
     * 2D view the map to screen is affine, so Overlay.updateProjectionAxes()
     * re-lays them on zoom and pan without a round trip to the server. The
     * font loads as the text's does. The axis is not pickable. */
   class ProjectionAxisMaker extends ElementMaker {

      build() {
         const el = this.el, creator = this.scene.creator, viewer = creator.viewer;

         // Unless fUseFgColor is false, the axis takes the viewer's foreground
         // colour, so it stays legible when the background changes.
         const use_fg = (el.fUseFgColor === undefined) ? true : !!el.fUseFgColor;
         const txt_col = use_fg ? viewer.fgCol : RcCol(el.fTextColor);

         const axis = new RC.ZTextAxis({
            fontSize:  el.fFontSize,
            color:     txt_col,
            axesMode:  el.fAxesMode,
            fontHinting: el.fFontHinting,
            fontWeight:  el.fFontWeight
         });

         // Ticks use the frame line colour; no plate behind an axis.
         axis.setupFrameStuff(1.0, false,
                              RcCol(el.fFillColor), 0.0,
                              use_fg ? viewer.fgCol : RcCol(el.fLineColor),
                              1.0, 0.0, 0.0);
         axis.use_fg_color = use_fg;   // so a later background flip can recolour it

         axis.setTicks({ pos: el.fTickPosH, lab: el.fTickLabH, maj: el.fTickMajH },
                       { pos: el.fTickPosV, lab: el.fTickLabV, maj: el.fTickMajV },
                       el.fAxesMode);

         const url_base = viewer.top_path + 'sdf-fonts/' + el.fFont;
         creator.tex_cache.deliver_font(url_base,
            (texture, font_metrics) => { axis.setTextureAndFont(texture, font_metrics); },
            (img) => RC.ZText.createDefaultTexture(img),
            () => viewer.request_render()
         );

         return axis;
      }

   } // class ProjectionAxisMaker

   ElementMaker.register("makeProjectionAxis", ProjectionAxisMaker);


   /** The maker of an REveSMorph: an RC.Mesh of the surface generated from
     * the parameters in the core JSON, at unit size; the element's
     * transformation carries size, position and orientation. The render data
     * has no entries; see the REveSMorph class doc. Picked as the default
     * control does it. */
   class SMorphMaker extends ElementMaker {

      build() {
         const el = this.el, creator = this.scene.creator;
         const TWO_PI = 2 * Math.PI;

         const tl = Math.max(2, el.fTLevel);
         const pl = Math.max(3, el.fPLevel);

         // A closed sweep repeats the first column at the seam, at phi + 2pi,
         // so the texture can run to its right-hand edge instead of wrapping
         // back across the last quad. Same position, different u.
         const full  = (el.fPhiRange >= 1);
         const nPhi  = pl + (full ? 1 : 0);
         const nRing = tl + 1;

         const pos = new Float32Array(nRing * nPhi * 3);
         const nrm = new Float32Array(nRing * nPhi * 3);
         const uv  = new Float32Array(nRing * nPhi * 2);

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

         const idx = new Uint32Array(tl * (nPhi - 1) * 6);
         let ii = 0;
         for (let i = 0; i < tl; ++i) {
            for (let j = 0; j < nPhi - 1; ++j) {
               const a = i * nPhi + j, b = a + nPhi;
               idx[ii++] = a; idx[ii++] = b; idx[ii++] = a + 1;
               idx[ii++] = b; idx[ii++] = b + 1; idx[ii++] = a + 1;
            }
         }

         const geo = new RC.Geometry();
         geo.vertices = new RC.BufferAttribute(pos, 3);
         geo.normals  = new RC.BufferAttribute(nrm, 3);
         geo.uv       = new RC.BufferAttribute(uv, 2);
         geo.indices  = new RC.BufferAttribute(idx, 1);

         const mop = 1 - el.fMainTransparency / 100;
         const mat = creator.RcFancyMaterial(RcCol(el.fMainColor), mop);
         // Two-sided: a partial sweep in theta or phi is an open shell.
         mat.side = RC.FRONT_AND_BACK_SIDE;

         // RcFancyMaterial's specular is a green-tinted (0.3, 0.4, 0.3), which
         // tints a texture. Use a weaker neutral one.
         mat._specular = new RC.Color(0.12, 0.12, 0.12);
         mat._shininess = 24;

         creator.RcSetElementBBox(geo, el);

         const mesh = new RC.Mesh(geo, mat);

         if (el.fTexture) {
            creator.GetRgbaTexture(el.fTexture,
                                   (tex) => { creator.AddMapToAllMaterials(mesh, tex); },
                                   true);
         }

         if (creator.RcPickable(el, mesh, true))
            mesh.get_ctrl = () => this;
         return mesh;
      }

   } // class SMorphMaker

   ElementMaker.register("makeSMorph", SMorphMaker);


   /** The maker of an REveGeoTopNodeViz: an RC.ZMultiMesh that draws each
     * node as one shape under its own matrix. The shapes and the nodes'
     * shape ids, matrices and visibilities are in the core JSON; the node
     * colours are the entry `col`, RGBA u8 per node, see REveGeoTopNodeViz.
     *
     * The drawing is pickable whether or not the element is; a pickable
     * element is picked as the default control does it, a node being the
     * secondary index. */
   class GeoTopNodeMaker extends ElementMaker {

      build(rd) {
         const topNode = this.el, creator = this.scene.creator;

         const g = new RC.Geometry();

         creator.RcSetElementBBox(g, topNode);

         g.vertices = RC.Float32Attribute(topNode.shapeVertices, 3);
         g.indices = RC.Uint32Attribute(topNode.shapeIndices, 1);

         const mm = new RC.ZMultiMesh(g);
         // nodes info
         mm.nodeShapeIds = topNode.nodeShapeIds;
         mm.nodeTrans = topNode.nodeTrans;
         mm.nodeVisibility = topNode.nodeVisibility;

         // shapes poly info
         mm.shapeIndices = topNode.shapeIndices; // already in RC.Geometry
         mm.shapeIndicesOff = topNode.shapeIndicesOff;
         mm.shapeIndicesSize = topNode.shapeIndicesSize;

         // shape vertex info
         mm.shapeVertices = topNode.shapeVertices; // already in RC.Geometry

         // ZMultiMesh reads node i's colour as the bytes b, g, r at 4 i, so
         // the r, g, b, a bytes of the entry are reordered into that.
         const col = rd.entries && rd.entries.col;
         const n = col && col.array ? col.count : 0;
         const bgr = new Uint8Array(4 * n);
         for (let i = 0; i < n; ++i) {
            bgr[4 * i]     = col.array[4 * i + 2];
            bgr[4 * i + 1] = col.array[4 * i + 1];
            bgr[4 * i + 2] = col.array[4 * i];
         }
         mm.nodeColors = bgr;

         mm.pickable = true;
         if (creator.RcPickable(topNode, mm, false))
            mm.get_ctrl = () => this;
         return mm;
      }

   } // class GeoTopNodeMaker

   ElementMaker.register("makeGeoTopNode", GeoTopNodeMaker);


   //==============================================================================
   //==============================================================================
   // EveElements
   //==============================================================================

   let RC;

   function RcCol(root_col) {
      return new RC.Color(EVE.JSR.getColor(root_col));
   }

   //------------------------------------------------------------------------------
   // EveElements holds the helpers the maker classes above draw with:
   // materials, stripes, sprites, bounding boxes and picking. A maker class,
   // registered with ElementMaker under its rnr_func, builds the RCore objects
   // representing an EveElement. They can have children if multiple RCore
   // objects are required (e.g., mesh + lines + points).
   //
   // The top-level object a maker's build() returns gets additional properties
   // injected by EveScene:
   // - eve_el
   // - scene
   // - maker, the maker that built it.
   //
   // Object picking functions in GlViewerRCore will navigate up the parent hierarchy
   // until an object with eve_el property is set.
   // If secondary selection is enabled on the eve_el, instance picking will be called
   // as well and the returned ID will be used as the index for secondary selection.
   // The control object of a pick is what get_ctrl() returns, found on the
   // picked object or the nearest ancestor that has it: the drawing's maker,
   // whose control methods are specified in ElementMaker.js. A pickable
   // drawing sets get_ctrl at least on its top-level object.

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

      RcLineMaterial(color, opacity, line_width, props) {
         let mat = new RC.MeshBasicMaterial; // StripeBasicMaterial
         mat._color = color;
         mat._emissive = this.ColorBlack;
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
         mat._emissive = this.ColorBlack;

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

         // Picking and outline take the size in pixels, the drawing pass
         // scales it up to account for SSAA.
         sm.setUniform("SpriteSize", [sSize, sSize], RC.Material.MODE.PICK);
         sm.setUniform("SpriteSize", [sSize, sSize], RC.Material.MODE.OUTLINE);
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

      RcPickable(el, obj3d, do_children = true) {
         if (el.fPickable) {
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

   } // class EveElements

   //==============================================================================

   EVE.EveElements = EveElements;

   return EveElements;
});
