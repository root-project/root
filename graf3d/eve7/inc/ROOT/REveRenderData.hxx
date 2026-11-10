// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2006, 2007, 2018

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT7_REveRenderData
#define ROOT7_REveRenderData

#include <ROOT/REveVector.hxx>
#include <ROOT/RSpan.hxx>

#include <cstddef>
#include <cstring>
#include <deque>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ROOT {
namespace Experimental {

////////////////////////////////////////////////////////////////////////////////
/// Render data of an element: a client maker name and a list of tagged
/// entries, each a typed array with metadata saying what the client does with
/// it. Entries are written into the scene's binary blob in creation order,
/// each starting on a kAlign byte boundary. The blob holds the host's bytes,
/// which the client reads as little-endian; REveRenderData.cxx does not
/// compile on a big-endian host.
///
/// The PushV / PushN / PushI family is a compatibility layer over the entries
/// `pos` (f32 x 3, vertex), `nrm` (f32 x 3, vertex) and `idx` (u32, index).
////////////////////////////////////////////////////////////////////////////////

class REveRenderData {
public:
   // If Primitive_e is changed, change also definition in EveElements.js.
   enum Primitive_e { GL_POINTS = 0, GL_LINES, GL_LINE_LOOP, GL_LINE_STRIP, GL_TRIANGLES };

   // clang-format off
   enum class EType : UChar_t { kF32, kU32, kI32, kU16, kI16, kU8, kI8 };
   enum class ERole : UChar_t { kVertex, kInstance, kIndex, kData };
   /// The primitive an entry is drawn as, a hint: the client's maker decides.
   enum class EPrim : UChar_t { kNone, kPoints, kLines, kLineStrip, kLineLoop, kTriangles };
   enum class ETexFormat : UChar_t { kNone, kR32F, kRGBA32F, kRGBA16F, kR32UI, kRGBA32I, kRGBA8, kR8 };
   // clang-format on

   static constexpr int kAlign = 16;

   static int SizeOf(EType t);
   static const char *Name(EType t);
   static const char *Name(ERole r);
   static const char *Name(EPrim p);
   static const char *Name(ETexFormat f);
   static int TexelComps(ETexFormat f);
   static size_t Aligned(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

   /// The EType of a C++ element type; the typed accessors check against it.
   template <typename T>
   static constexpr EType TypeOf()
   {
      // clang-format off
      if constexpr      (std::is_same_v<T, Float_t>)  return EType::kF32;
      else if constexpr (std::is_same_v<T, UInt_t>)   return EType::kU32;
      else if constexpr (std::is_same_v<T, Int_t>)    return EType::kI32;
      else if constexpr (std::is_same_v<T, UShort_t>) return EType::kU16;
      else if constexpr (std::is_same_v<T, Short_t>)  return EType::kI16;
      else if constexpr (std::is_same_v<T, UChar_t>)  return EType::kU8;
      else if constexpr (std::is_same_v<T, Char_t>)   return EType::kI8;
      else {
         static_assert(sizeof(T) == 0, "REveRenderData: no entry type for this C++ type");
         return EType::kF32;
      }
      // clang-format on
   }

   class Entry {
      friend class REveRenderData;

      std::string fTag;
      std::vector<std::byte> fData;
      size_t fNElements{0}; ///< elements pushed; fData can be longer after AsTexture() pads it
      std::vector<std::pair<UInt_t, UInt_t>> fRanges;
      /// Elements per item: 3 for xyz, 1 for an index, 4 for RGBA; Count() is NElements() / fItemSize.
      int fItemSize{1};
      int fTexW{0}, fTexH{0};
      EType fType{EType::kF32};
      ERole fRole{ERole::kVertex};
      EPrim fPrim{EPrim::kNone};
      ETexFormat fTexFormat{ETexFormat::kNone};
      bool fLooseComps{false}; ///< compatibility entries: the item size falls back to 1 when the size is not a multiple

      void CheckType(EType t) const;
      void CheckAppend() const;
      std::byte *Grow(size_t n_bytes);

   public:
      Entry() = default;
      Entry(std::string_view tag, EType type, int item_size) : fTag(tag), fItemSize(item_size), fType(type) {}

      Entry &Role(ERole r)
      {
         fRole = r;
         return *this;
      }
      Entry &Prim(EPrim p)
      {
         fPrim = p;
         return *this;
      }
      Entry &Reserve(size_t n_items);
      Entry &Range(UInt_t start, UInt_t count);

      /// Append one element; T must be the entry's type.
      template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
      Entry &Push(T v)
      {
         CheckType(TypeOf<T>());
         std::memcpy(Grow(sizeof(T)), &v, sizeof(T));
         return *this;
      }
      template <typename T, typename... Ts, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
      Entry &Push(T v, Ts... vs)
      {
         Push(v);
         return Push(vs...);
      }
      /// Append n elements, not items.
      template <typename T>
      Entry &Push(const T *v, size_t n)
      {
         CheckType(TypeOf<T>());
         if (n > 0)
            std::memcpy(Grow(n * sizeof(T)), v, n * sizeof(T));
         return *this;
      }
      Entry &Push(const REveVectorF &v) { return Push(v.fX, v.fY, v.fZ); }
      Entry &PushRGBA(UChar_t r, UChar_t g, UChar_t b, UChar_t a = 255) { return Push(r, g, b, a); }

      /// Resize to n items of the item size each, and return them for a bulk fill.
      /// New elements are zero.
      template <typename T>
      std::span<T> Alloc(size_t n_items)
      {
         CheckType(TypeOf<T>());
         ResizeElements(n_items * fItemSize);
         return std::span<T>(reinterpret_cast<T *>(fData.data()), fNElements);
      }

      /// Resize to n elements, not items. New elements are zero.
      Entry &ResizeElements(size_t n);

      /// Hold this entry in a texture of format f: picks w x h with
      /// CalcTextureSize(), the width a multiple of texels_per_item so that an
      /// item does not wrap a row, and zero-pads the data to w * h texels.
      /// The role becomes kInstance.
      /// Call it once the data is complete; nothing can be appended after it.
      Entry &AsTexture(ETexFormat f, int texels_per_item = 1);

      const std::string &Tag() const { return fTag; }
      EType GetType() const { return fType; }
      ERole GetRole() const { return fRole; }
      EPrim GetPrim() const { return fPrim; }
      int GetItemSize() const;
      int GetTexW() const { return fTexW; }
      int GetTexH() const { return fTexH; }
      ETexFormat GetTexFormat() const { return fTexFormat; }
      const std::vector<std::pair<UInt_t, UInt_t>> &RefRanges() const { return fRanges; }

      size_t NElements() const { return fNElements; }
      size_t Count() const { return fNElements / GetItemSize(); }
      /// Bytes of data, padding to the texture size included.
      size_t Bytes() const { return fData.size(); }
      /// Bytes this entry takes in the blob: Bytes() rounded up to kAlign.
      size_t AlignedBytes() const { return Aligned(Bytes()); }
      /// Takes the entry in the blob; empty entries are neither described nor written.
      bool InBlob() const { return Bytes() > 0; }

      const std::byte *RawData() const { return fData.data(); }
      template <typename T>
      T *DataAs()
      {
         CheckType(TypeOf<T>());
         return reinterpret_cast<T *>(fData.data());
      }

      /// Metadata for render_data.entries[tag]; offset is block-relative.
      /// Json is nlohmann::json, as below.
      template <class Json>
      void WriteJson(Json &j, size_t offset) const;
   };

   REveRenderData() = default;
   explicit REveRenderData(const std::string &func, int size_vert = 0, int size_norm = 0, int size_idx = 0);
   // Not copyable: the compatibility layer keeps pointers into fEntries.
   REveRenderData(const REveRenderData &) = delete;
   REveRenderData &operator=(const REveRenderData &) = delete;

   /// Create an entry. The reference stays valid for the life of this object.
   Entry &NewEntry(std::string_view tag, EType type = EType::kF32, int item_size = 1);
   Entry *Find(std::string_view tag);
   const Entry *Find(std::string_view tag) const;
   const std::deque<Entry> &RefEntries() const { return fEntries; }

   const std::string &GetRnrFunc() const { return fRnrFunc; }
   bool Empty() const { return fEntries.empty(); }

   /// render_data.size and render_data.entries; offsets are block-relative.
   /// Json is nlohmann::json, instantiated in REveRenderData.cxx, which keeps
   /// nlohmann/json.hpp out of this dictionary header.
   template <class Json>
   void WriteJson(Json &rd) const;
   /// The same for the entries named in tags only, as packed by the tagged Write().
   template <class Json>
   void WriteJson(Json &rd, const std::set<std::string> &tags) const;

   /// Size of the block in the scene blob, a multiple of kAlign.
   int GetBinarySize() const;
   int GetBinarySize(const std::set<std::string> &tags) const;

   /// Copy the block into msg; returns the bytes written, GetBinarySize().
   int Write(char *msg, int maxlen) const;
   int Write(char *msg, int maxlen, const std::set<std::string> &tags) const;

   static void CalcTextureSize(int nel, int align, int &sx, int &sy);

   // ---- Compatibility layer over the entries pos, nrm and idx ----

   void Reserve(int size_vert = 0, int size_norm = 0, int size_idx = 0);

   void PushV(float x) { Pos().Push(x); }
   void PushV(float x, float y, float z) { Pos().Push(x, y, z); }
   void PushV(const REveVectorF &v) { Pos().Push(v); }
   void PushV(float *v, int len) { Pos().Push((const float *)v, (size_t)len); }

   void PushN(float x) { Nrm().Push(x); }
   void PushN(float x, float y, float z) { Nrm().Push(x, y, z); }
   void PushN(const REveVectorF &v) { Nrm().Push(v); }

   void PushI(UInt_t i) { Idx().Push(i); }
   void PushI(UInt_t i, UInt_t j, UInt_t k) { Idx().Push(i, j, k); }
   void PushI(UInt_t *v, int len) { Idx().Push((const UInt_t *)v, (size_t)len); }
   void PushI(std::vector<UInt_t> &v) { Idx().Push(v.data(), v.size()); }

   void ResizeV(int s) { Pos().ResizeElements(s); }

   int SizeV() const { return SizeOfCompat("pos"); }
   int SizeN() const { return SizeOfCompat("nrm"); }
   int SizeI() const { return SizeOfCompat("idx"); }

private:
   std::string fRnrFunc;
   /// Creation order is the blob order. A deque, so that the reference NewEntry()
   /// returns stays valid when more entries are made.
   std::deque<Entry> fEntries;
   /// The compatibility entries, cached so a push does not look them up by name.
   Entry *fPos{nullptr}, *fNrm{nullptr}, *fIdx{nullptr};

   Entry &NewOrFind(std::string_view tag, EType type, int item_size, ERole role);
   Entry &Pos() { return fPos ? *fPos : *(fPos = &NewOrFind("pos", EType::kF32, 3, ERole::kVertex)); }
   Entry &Nrm() { return fNrm ? *fNrm : *(fNrm = &NewOrFind("nrm", EType::kF32, 3, ERole::kVertex)); }
   Entry &Idx() { return fIdx ? *fIdx : *(fIdx = &NewOrFind("idx", EType::kU32, 1, ERole::kIndex)); }
   int SizeOfCompat(std::string_view tag) const;
};

} // namespace Experimental
} // namespace ROOT

#endif
