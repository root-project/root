/// @file RenderData.js
/// The client half of REveRenderData: reading an element's tagged entries from
/// the scene's binary message, applying the entries of an in-place update, and
/// helpers that wrap an entry in a RenderCore attribute or texture.

sap.ui.define([], function() {

   "use strict";

   // Entry "type" to the typed array that holds it.
   const kArrays = {
      f32: Float32Array,
      u32: Uint32Array,  i32: Int32Array,
      u16: Uint16Array,  i16: Int16Array,
      u8:  Uint8Array,   i8:  Int8Array
   };

   let RC = null;

   class RenderData {

      /** Give the module RenderCore; EveElementsRCore does, once it has it. */
      static setRC(rc) { RC = rc; }

      static arrayType(type) {
         const T = kArrays[type];
         if (!T) throw new Error("RenderData: unknown entry type " + type);
         return T;
      }

      /** Read the entries of render data `rd` from `rawdata`, the block
        * starting at byte `base`. Each entry gets `array`, a copy, so the
        * message's buffer is freed and an in-place update writes into an
        * array the entry owns. Returns the block's end. */
      static readEntries(rd, rawdata, base) {
         const end = base + (rd.size || 0);
         if (end > rawdata.byteLength)
            throw new Error(`RenderData: block [${base}, ${end}) beyond the message, ${rawdata.byteLength} bytes`);

         for (const tag in rd.entries) {
            const e = rd.entries[tag];
            const T = RenderData.arrayType(e.type);
            const n = e.bytes / T.BYTES_PER_ELEMENT;
            const want = e.count * e.item_size;
            // A texture entry is padded to its w x h texels; others are exact.
            if (!Number.isInteger(n) || (e.tex ? n < want : n !== want))
               console.error(`RenderData: entry ${tag} has ${e.bytes} bytes for ${e.count} x ${e.item_size} ${e.type}`);
            const off = base + e.offset;
            if (off % T.BYTES_PER_ELEMENT || off + e.bytes > end)
               throw new Error(`RenderData: entry ${tag} at ${e.offset}, ${e.bytes} bytes, outside its block of ${rd.size}`);
            e.array = new T(rawdata, off, n).slice();
         }
         return end;
      }

      /** The four fields the makers read before the entries: vtxBuff, nrmBuff
        * and idxBuff from the entries pos, nrm and idx. */
      static setCompatibilityArrays(rd) {
         const en = rd.entries;
         if (!en) return;
         if (en.pos && en.pos.array) rd.vtxBuff = en.pos.array;
         if (en.nrm && en.nrm.array) rd.nrmBuff = en.nrm.array;
         if (en.idx && en.idx.array) rd.idxBuff = en.idx.array;
      }

      /** Apply the entries of a kCBRenderEntries change, `delta`, to the
        * element's render data `rd`: each named entry takes the new array,
        * count and ranges. Returns the tags applied. */
      static mergeEntries(rd, delta) {
         const tags = [];
         if (!rd || !rd.entries || !delta || !delta.entries) return tags;
         for (const tag in delta.entries) {
            const ne = delta.entries[tag], e = rd.entries[tag];
            if (!e) {
               console.error("RenderData: change of entry " + tag + ", which the element does not have");
               continue;
            }
            if (!ne.array) continue;
            if (ne.bytes !== e.bytes || ne.type !== e.type || ne.item_size !== e.item_size) {
               console.error("RenderData: change of entry " + tag + " with another shape", e, ne);
               continue;
            }
            e.array = ne.array;
            e.count = ne.count;
            if (ne.ranges)
               e.ranges = ne.ranges;
            else
               delete e.ranges;
            tags.push(tag);
         }
         RenderData.setCompatibilityArrays(rd);
         return tags;
      }

      /** An RC.BufferAttribute holding entry.array, item_size elements per
        * vertex, divisor 1 for per-instance data. Recorded in entry.gpu; a
        * second call with the same divisor, from another viewer, returns the
        * same attribute. */
      static toAttribute(entry, divisor = 0) {
         const g = entry.gpu;
         if (g && g instanceof RC.BufferAttribute && g.array === entry.array && g.divisor === divisor)
            return g;
         const a = new RC.BufferAttribute(entry.array, entry.item_size, divisor);
         entry.gpu = a;
         return a;
      }

      /** RenderCore's internal format, format and type for an entry's tex.format. */
      static texFormat(entry) {
         const F = RC.Texture.FORMAT, T = RC.Texture.TYPE;
         switch (entry.tex.format) {
            case "rgba32f": return [F.RGBA32F, F.RGBA, T.FLOAT];
            case "rgba16f": return [F.RGBA16F, F.RGBA, T.FLOAT];
            case "r32f":    return [F.R32F, F.RED, T.FLOAT];
            case "rgba32i": return [F.RGBA32I, F.RGBA_INTEGER, T.INT];
            case "r32ui":   return [F.R32UI, F.RED_INTEGER, T.UNSIGNED_INT];
            case "rgba8":   return [F.RGBA, F.RGBA, T.UNSIGNED_BYTE];
            case "r8":      return [F.R8, F.RED, T.UNSIGNED_BYTE];
         }
         throw new Error("RenderData: no RenderCore texture for format " + entry.tex.format);
      }

      /** An RC.Texture of entry.tex.w x entry.tex.h holding the entry, nearest
        * filtering, not flipped. Recorded in entry.gpu; a second call, from
        * another viewer, returns the same texture. */
      static toTexture(entry) {
         if (!entry.tex) throw new Error("RenderData: entry is not a texture");
         const g = entry.gpu;
         if (g && g instanceof RC.Texture && g.image === entry.array)
            return g;
         const [ifmt, fmt, type] = RenderData.texFormat(entry);
         const t = new RC.Texture(entry.array,
            RC.Texture.WRAPPING.ClampToEdgeWrapping, RC.Texture.WRAPPING.ClampToEdgeWrapping,
            RC.Texture.FILTER.NearestFilter, RC.Texture.FILTER.NearestFilter,
            ifmt, fmt, type, entry.tex.w, entry.tex.h);
         t.flipy = false;
         entry.gpu = t;
         return t;
      }
   }

   return RenderData;
});
