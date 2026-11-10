// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2006, 2007, 2018

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveUtil.hxx>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>

// The blob holds the host's bytes and the client reads them as little-endian.
// A compiler that does not define __BYTE_ORDER__, as MSVC, targets
// little-endian hosts only.
#if defined(__BYTE_ORDER__)
static constexpr bool kLittleEndianHost = __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__;
#else
static constexpr bool kLittleEndianHost = true;
#endif
static_assert(kLittleEndianHost, "REveRenderData writes the host's bytes, which the client reads as little-endian");

using namespace ROOT::Experimental;

/** \class REveRenderData
\ingroup REve
Render data of an element: the name of the client function that makes its
renderer object, `rnr_func`, and a list of tagged entries.

An entry is a typed array of `count` items of `item_size` elements each, with
a role saying what the client does with it: a vertex attribute, a per-instance
array, an index buffer or opaque data. An entry may be held in a texture,
AsTexture().

The entries of an element form one block in the scene's binary message, in
the order they were created, each starting on a kAlign byte boundary and
padded with zeros. WriteJson() describes them in `render_data.entries`, keyed
by tag, with block-relative offsets.

The PushV(), PushN() and PushI() families fill the entries `pos`, `nrm` and
`idx`, as the three fixed channels this class used to have.
*/

namespace {

const REveException &RDException()
{
   static const REveException eh("REveRenderData ");
   return eh;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Size in bytes of one element of type t.

int REveRenderData::SizeOf(EType t)
{
   switch (t) {
   case EType::kF32:
   case EType::kU32:
   case EType::kI32: return 4;
   case EType::kU16:
   case EType::kI16: return 2;
   case EType::kU8:
   case EType::kI8: return 1;
   }
   return 0;
}

const char *REveRenderData::Name(EType t)
{
   switch (t) {
   case EType::kF32: return "f32";
   case EType::kU32: return "u32";
   case EType::kI32: return "i32";
   case EType::kU16: return "u16";
   case EType::kI16: return "i16";
   case EType::kU8: return "u8";
   case EType::kI8: return "i8";
   }
   return "";
}

const char *REveRenderData::Name(ERole r)
{
   switch (r) {
   case ERole::kVertex: return "vertex";
   case ERole::kInstance: return "instance";
   case ERole::kIndex: return "index";
   case ERole::kData: return "data";
   }
   return "";
}

const char *REveRenderData::Name(EPrim p)
{
   switch (p) {
   case EPrim::kNone: return "";
   case EPrim::kPoints: return "points";
   case EPrim::kLines: return "lines";
   case EPrim::kLineStrip: return "line_strip";
   case EPrim::kLineLoop: return "line_loop";
   case EPrim::kTriangles: return "triangles";
   }
   return "";
}

const char *REveRenderData::Name(ETexFormat f)
{
   switch (f) {
   case ETexFormat::kNone: return "";
   case ETexFormat::kR32F: return "r32f";
   case ETexFormat::kRGBA32F: return "rgba32f";
   case ETexFormat::kRGBA16F: return "rgba16f";
   case ETexFormat::kR32UI: return "r32ui";
   case ETexFormat::kRGBA32I: return "rgba32i";
   case ETexFormat::kRGBA8: return "rgba8";
   case ETexFormat::kR8: return "r8";
   }
   return "";
}

////////////////////////////////////////////////////////////////////////////////
/// Number of components of one texel of format f.

int REveRenderData::TexelComps(ETexFormat f)
{
   switch (f) {
   case ETexFormat::kR32F:
   case ETexFormat::kR32UI:
   case ETexFormat::kR8: return 1;
   case ETexFormat::kRGBA32F:
   case ETexFormat::kRGBA16F:
   case ETexFormat::kRGBA32I:
   case ETexFormat::kRGBA8: return 4;
   case ETexFormat::kNone: return 0;
   }
   return 0;
}

//==============================================================================
// REveRenderData::Entry
//==============================================================================

void REveRenderData::Entry::CheckType(EType t) const
{
   if (t != fType)
      throw RDException() + "entry '" + fTag + "' holds " + Name(fType) + ", not " + Name(t);
}

void REveRenderData::Entry::CheckAppend() const
{
   if (fTexFormat != ETexFormat::kNone)
      throw RDException() + "entry '" + fTag + "' is already a texture, it takes no more data";
}

////////////////////////////////////////////////////////////////////////////////
/// Append n_bytes of storage and return where they start.

std::byte *REveRenderData::Entry::Grow(size_t n_bytes)
{
   CheckAppend();
   const size_t old = fData.size();
   fData.resize(old + n_bytes);
   fNElements += n_bytes / SizeOf(fType);
   return fData.data() + old;
}

////////////////////////////////////////////////////////////////////////////////
/// Reserve storage for n_items items of the item size.

REveRenderData::Entry &REveRenderData::Entry::Reserve(size_t n_items)
{
   fData.reserve(n_items * fItemSize * SizeOf(fType));
   return *this;
}

////////////////////////////////////////////////////////////////////////////////
/// Add a draw range of count items from start.

REveRenderData::Entry &REveRenderData::Entry::Range(UInt_t start, UInt_t count)
{
   fRanges.emplace_back(start, count);
   return *this;
}

////////////////////////////////////////////////////////////////////////////////
/// Resize to n elements; new elements are zero.

REveRenderData::Entry &REveRenderData::Entry::ResizeElements(size_t n)
{
   CheckAppend();
   fData.resize(n * SizeOf(fType));
   fNElements = n;
   return *this;
}

////////////////////////////////////////////////////////////////////////////////
/// Elements per item. An entry filled through the compatibility layer counts
/// single elements when its size is not a multiple of the item size, as
/// REvePointSet's four floats per point in `pos`.

int REveRenderData::Entry::GetItemSize() const
{
   if (fLooseComps && fItemSize > 1 && fNElements % fItemSize != 0)
      return 1;
   return fItemSize;
}

////////////////////////////////////////////////////////////////////////////////
/// Hold the entry in a texture of format f. The texture is w x h texels from
/// CalcTextureSize(), the width a multiple of texels_per_item, and the data is
/// zero-padded to fill it. The role becomes kInstance.

REveRenderData::Entry &REveRenderData::Entry::AsTexture(ETexFormat f, int texels_per_item)
{
   const int tc = TexelComps(f);
   if (tc == 0)
      throw RDException() + "entry '" + fTag + "': AsTexture() needs a texture format";

   bool ok = false;
   switch (f) {
   case ETexFormat::kR32F:
   case ETexFormat::kRGBA32F: ok = fType == EType::kF32; break;
   case ETexFormat::kRGBA16F: ok = fType == EType::kF32; break;
   case ETexFormat::kR32UI: ok = fType == EType::kU32; break;
   case ETexFormat::kRGBA32I: ok = fType == EType::kI32; break;
   case ETexFormat::kRGBA8:
   case ETexFormat::kR8: ok = fType == EType::kU8; break;
   case ETexFormat::kNone: break;
   }
   if (!ok)
      throw RDException() + "entry '" + fTag + "': texture format " + Name(f) + " does not take " + Name(fType);
   if (texels_per_item < 1)
      texels_per_item = 1;

   const int n_texels = (int)((fNElements + tc - 1) / tc);
   CalcTextureSize(n_texels, texels_per_item, fTexW, fTexH);
   fTexFormat = f;
   fData.resize((size_t)fTexW * fTexH * tc * SizeOf(fType));
   fRole = ERole::kInstance;
   return *this;
}

////////////////////////////////////////////////////////////////////////////////
/// Write the entry's metadata into j. offset is block-relative.

template <class Json>
void REveRenderData::Entry::WriteJson(Json &j, size_t offset) const
{
   const int item_size = GetItemSize();
   if (!fLooseComps && fNElements % item_size != 0)
      throw RDException() + "entry '" + fTag + "' has " + std::to_string(fNElements) + " elements, not a multiple of " +
         "the item size " + std::to_string(item_size);

   j["role"] = Name(fRole);
   j["type"] = Name(fType);
   j["item_size"] = item_size;
   j["count"] = fNElements / item_size;
   j["bytes"] = Bytes();
   j["offset"] = offset;
   if (fPrim != EPrim::kNone)
      j["prim"] = Name(fPrim);
   if (!fRanges.empty()) {
      auto r = Json::array();
      for (auto &p : fRanges)
         r.push_back({p.first, p.second});
      j["ranges"] = r;
   }
   if (fTexFormat != ETexFormat::kNone)
      j["tex"] = {{"w", fTexW}, {"h", fTexH}, {"format", Name(fTexFormat)}};
}

//==============================================================================
// REveRenderData
//==============================================================================

////////////////////////////////////////////////////////////////////////////////
/// Constructor. The sizes reserve the compatibility entries, in elements.

REveRenderData::REveRenderData(const std::string &func, int size_vert, int size_norm, int size_idx) : fRnrFunc(func)
{
   Reserve(size_vert, size_norm, size_idx);
}

////////////////////////////////////////////////////////////////////////////////
/// Create an entry. Tags are unique per element.

REveRenderData::Entry &REveRenderData::NewEntry(std::string_view tag, EType type, int item_size)
{
   if (Find(tag))
      throw RDException() + "entry '" + std::string(tag) + "' exists already";
   if (item_size < 1)
      throw RDException() + "entry '" + std::string(tag) + "' needs an item size of at least one";
   return fEntries.emplace_back(tag, type, item_size);
}

REveRenderData::Entry *REveRenderData::Find(std::string_view tag)
{
   for (auto &e : fEntries)
      if (e.fTag == tag)
         return &e;
   return nullptr;
}

const REveRenderData::Entry *REveRenderData::Find(std::string_view tag) const
{
   for (auto &e : fEntries)
      if (e.fTag == tag)
         return &e;
   return nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// The compatibility entries: found, or created with the given type, item
/// size and role.

REveRenderData::Entry &REveRenderData::NewOrFind(std::string_view tag, EType type, int item_size, ERole role)
{
   if (auto e = Find(tag))
      return *e;
   auto &e = NewEntry(tag, type, item_size).Role(role);
   e.fLooseComps = true;
   return e;
}

int REveRenderData::SizeOfCompat(std::string_view tag) const
{
   auto e = Find(tag);
   return e ? (int)e->NElements() : 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Reserve the compatibility entries, sizes in elements.

void REveRenderData::Reserve(int size_vert, int size_norm, int size_idx)
{
   if (size_vert > 0)
      Pos().fData.reserve(size_vert * sizeof(float));
   if (size_norm > 0)
      Nrm().fData.reserve(size_norm * sizeof(float));
   if (size_idx > 0)
      Idx().fData.reserve(size_idx * sizeof(UInt_t));
}

////////////////////////////////////////////////////////////////////////////////
/// Size of the block in the scene blob: every entry with bytes, each rounded
/// up to kAlign.

int REveRenderData::GetBinarySize() const
{
   size_t s = 0;
   for (auto &e : fEntries)
      if (e.InBlob())
         s += e.AlignedBytes();
   return (int)s;
}

int REveRenderData::GetBinarySize(const std::set<std::string> &tags) const
{
   size_t s = 0;
   for (auto &e : fEntries)
      if (e.InBlob() && tags.count(e.fTag))
         s += e.AlignedBytes();
   return (int)s;
}

////////////////////////////////////////////////////////////////////////////////
/// Write render_data.size and render_data.entries, keyed by tag, offsets
/// relative to the element's block. Empty entries are left out.

template <class Json>
void REveRenderData::WriteJson(Json &rd) const
{
   auto entries = Json::object();
   size_t off = 0;
   for (auto &e : fEntries) {
      if (!e.InBlob())
         continue;
      e.WriteJson(entries[e.fTag], off);
      off += e.AlignedBytes();
   }
   rd["size"] = off;
   rd["entries"] = entries;
}

////////////////////////////////////////////////////////////////////////////////
/// Write render_data.size and render_data.entries for the entries named in
/// tags only, with offsets into the block that the tagged Write() packs.
/// Names of entries that do not exist are skipped.

template <class Json>
void REveRenderData::WriteJson(Json &rd, const std::set<std::string> &tags) const
{
   auto entries = Json::object();
   size_t off = 0;
   for (auto &e : fEntries) {
      if (!e.InBlob() || !tags.count(e.fTag))
         continue;
      e.WriteJson(entries[e.fTag], off);
      off += e.AlignedBytes();
   }
   rd["size"] = off;
   rd["entries"] = entries;
}

template void ROOT::Experimental::REveRenderData::WriteJson(nlohmann::json &) const;
template void ROOT::Experimental::REveRenderData::WriteJson(nlohmann::json &, const std::set<std::string> &) const;

namespace {

int WriteEntries(const std::deque<REveRenderData::Entry> &entries, const std::set<std::string> *tags, char *msg,
                 int maxlen)
{
   size_t off = 0;
   for (auto &e : entries) {
      if (!e.InBlob() || (tags && !tags->count(e.Tag())))
         continue;
      const size_t ab = e.AlignedBytes();
      if (off + ab > (size_t)maxlen)
         throw RDException() + "Write: output buffer does not have enough memory";
      std::memcpy(msg + off, e.RawData(), e.Bytes());
      std::memset(msg + off + e.Bytes(), 0, ab - e.Bytes());
      off += ab;
   }
   return (int)off;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Copy the block into msg: each entry at its offset, zero padding between.
/// Returns the bytes written, GetBinarySize().

int REveRenderData::Write(char *msg, int maxlen) const
{
   return WriteEntries(fEntries, nullptr, msg, maxlen);
}

////////////////////////////////////////////////////////////////////////////////
/// Copy only the entries named in tags, packed as WriteJson(rd, tags)
/// describes them. Returns GetBinarySize(tags).

int REveRenderData::Write(char *msg, int maxlen, const std::set<std::string> &tags) const
{
   return WriteEntries(fEntries, &tags, msg, maxlen);
}

/////////////////////////////////////////////////////////////////////////////////////////
/// Calculate texture dimensions to hold nel elements with given alignment on x axis.
/// Static function.
///
/// Implementation could be improved -- now it simply goes for near-square-root(size)
/// dimensions that satisfy the alignment requirement.

void REveRenderData::CalcTextureSize(int nel, int align, int &sx, int &sy)
{
   if (nel <= 0) { sx = sy = 0; return; }

   sx = (int) std::ceil(std::sqrt(nel));
   int rx = sx % align;
   if (rx > 0) sx += align - rx;
   sy = nel / sx;
   if (nel % sx > 0) sy += 1;
}
