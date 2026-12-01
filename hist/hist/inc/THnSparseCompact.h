// @(#)root/hist:$Id$
// Author: Giulio Eulisse, Nov 2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_THnSparseCompact
#define ROOT_THnSparseCompact

/** \class THnSparseCompact
 Sparse n-dimensional histogram with the THnBase interface and a fraction of
 the memory of THnSparse.

 THnSparse spends ~60 of its ~70 bytes per filled bin on a hash table from
 bin coordinates to bin index, and briefly needs about three times its size
 whenever that table grows. THnSparseCompactT keeps the filled bins in blocks
 of consecutive linear bin indices: sizeof(T) + 2 bytes per filled bin in
 sparse regions (+8 with Sumw2), dense arrays where the bins are dense.

 Bin indices are linear indices over all cells, under/overflow included, as in
 THn, so GetBinContent(bin) works for any bin; GetNbins() is the number of
 filled bins, as in THnSparse. Everything else (Fill, Add, Merge, Scale,
 projections, statistics) comes from THnBase. ToTHnSparse() gives the
 equivalent THnSparse, with the same bins, errors and statistics.

 It is meant to be filled and then converted or written out. Reading it back by
 bin number is where it differs from THnSparse, whose bin numbers count the
 filled bins: loops over i < GetNbins() with GetBinContent(i, coord) visit
 cells, not filled bins (use THnIter instead), and the THnBase functions built
 on that numbering (ComputeIntegral, GetRandom, PrintEntries, Print("c"), Fit)
 throw std::runtime_error here.

 THnSparseCompact is not a THnSparse: it derives from THnBase.
*/

#include "THnBase.h"
#include "THnSparse.h"
#include "THnSparse_Internal.h"
#include "TArrayD.h"
#include "TArrayF.h"
#include "TAxis.h"
#include "TBuffer.h"
#include "TString.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ROOT {
namespace Internal {

/// Sparse storage of histogram bin contents (and optionally sum of squared
/// weights), keyed by a linear bin index.
///
/// The key space is cut into blocks of 2^blockBits consecutive keys. A block
/// keeps its filled bins either
///   - sparse: sorted 16-bit offsets with the contents (and sumw2) alongside, or
///   - dense:  the full arrays of the block plus a bitmap of filled bins.
/// A block turns dense once that costs at most `denseFactor` times its sparse
/// form, which bounds the memory per filled bin in both regimes. The blocks in
/// use are found through an open-addressing hash table of block ids, so there
/// is no per-bin hash table: a filled bin in a sparse block costs sizeof(T) + 2
/// bytes (+8 with sumw2), plus ~32 bytes per block in use for its descriptor.
template <typename T>
class BlockSparseArray {
public:
   /// Pointers to the content and sumw2 (nullptr without sumw2) of one bin.
   /// Valid until the next insertion of a bin.
   struct Ref {
      T *v = nullptr;
      double *s = nullptr;
      explicit operator bool() const { return v != nullptr; }
   };

   /// Position of an iteration over the filled bins (see Next()).
   struct Cursor {
      std::vector<uint64_t> ids; // block ids in use, sorted
      size_t index = 0;
      uint32_t pos = 0;
      bool started = false;
   };

   /// The default block size, 2^12 keys, keeps the shift of a sorted block on inserting a
   /// new bin short (at most ~700 bins before the block turns dense), so filling in random
   /// order stays within ~1.5x of THnSparse; larger blocks save little memory.
   static constexpr int kDefaultBlockBits = 12;

   /// keyBits: keys are < 2^keyBits. blockBits in [6, 16].
   explicit BlockSparseArray(int keyBits, int blockBits = kDefaultBlockBits, bool sumw2 = false,
                             double denseFactor = 4.)
      : fKeyBits(keyBits),
        fBlockBits(blockBits),
        fBlockSize(1u << blockBits),
        fMask((1u << blockBits) - 1),
        fSumw2(sumw2),
        fDenseFactor(denseFactor)
   {
      if (blockBits < 6 || blockBits > 16) {
         throw std::invalid_argument("BlockSparseArray: blockBits must be in [6, 16]");
      }
      if (keyBits < 0 || keyBits > 64) {
         throw std::invalid_argument("BlockSparseArray: keys must fit in 64 bits");
      }
      fPerBin = sizeof(T) + sizeof(uint16_t) + (fSumw2 ? sizeof(double) : 0);
      fDenseBytes = size_t(fBlockSize) * (sizeof(T) + (fSumw2 ? sizeof(double) : 0)) + fBlockSize / 8;
      fDenseAt = uint32_t(fDenseBytes / (denseFactor * fPerBin)) + 1;
      fDenseAt = std::min<uint32_t>(std::max<uint32_t>(fDenseAt, 8), fBlockSize);
   }
   BlockSparseArray(const BlockSparseArray &) = delete;
   BlockSparseArray &operator=(const BlockSparseArray &) = delete;
   ~BlockSparseArray() { Clear(); }

   /// content[key] += w, sumw2[key] += w2 (if kept). Keys out of range are ignored.
   void Add(uint64_t key, T w, double w2)
   {
      if (Ref r = GetRef(key, true)) {
         *r.v += w;
         if (r.s) {
            *r.s += w2;
         }
      }
   }

   /// The bin `key`: inserted (zero) if `create`, otherwise an empty Ref when not
   /// filled. Always an empty Ref for a key out of range.
   Ref GetRef(uint64_t key, bool create)
   {
      if (!InRange(key)) {
         return {};
      }
      Block *b = create ? &GetBlock(key >> fBlockBits) : FindBlock(key >> fBlockBits);
      if (!b) {
         return {};
      }
      uint32_t off = uint32_t(key & fMask);
      if (b->cap == kDense) {
         uint64_t *bits = DenseBits(*b);
         uint64_t m = uint64_t(1) << (off & 63);
         if (!(bits[off >> 6] & m)) {
            if (!create) {
               return {};
            }
            bits[off >> 6] |= m;
            ++b->n;
            ++fFilled;
         }
         return {Vals(*b) + off, fSumw2 ? Sw2(*b) + off : nullptr};
      }
      uint32_t i = b->n ? uint32_t(std::lower_bound(Offs(*b), Offs(*b) + b->n, uint16_t(off)) - Offs(*b)) : 0;
      if (i < b->n && Offs(*b)[i] == off) {
         return {Vals(*b) + i, fSumw2 ? Sw2(*b) + i : nullptr};
      }
      if (!create) {
         return {};
      }
      if (b->n == b->cap) {
         if (b->n + 1 >= fDenseAt) {
            Densify(*b);
            return GetRef(key, true);
         }
         Grow(*b);
      }
      uint16_t *o = Offs(*b);
      T *v = Vals(*b);
      std::memmove(o + i + 1, o + i, (b->n - i) * sizeof(uint16_t));
      std::memmove(v + i + 1, v + i, (b->n - i) * sizeof(T));
      o[i] = uint16_t(off);
      v[i] = T(0);
      double *s = nullptr;
      if (fSumw2) {
         s = Sw2(*b);
         std::memmove(s + i + 1, s + i, (b->n - i) * sizeof(double));
         s[i] = 0.;
         s += i;
      }
      ++b->n;
      ++fFilled;
      return {v + i, s};
   }

   /// Content of a bin (0 if not filled or out of range).
   T Get(uint64_t key) const
   {
      Ref r = const_cast<BlockSparseArray *>(this)->GetRef(key, false);
      return r ? *r.v : T(0);
   }
   /// Sum of squared weights of a bin (0 if not filled, not kept or out of range).
   double GetSumw2(uint64_t key) const
   {
      Ref r = const_cast<BlockSparseArray *>(this)->GetRef(key, false);
      return r.s ? *r.s : 0.;
   }

   /// Next filled bin after `c`, in increasing key order. False at the end.
   /// No bin may be inserted while iterating.
   bool Next(Cursor &c, uint64_t &key, T &v, double &s) const
   {
      if (!c.started) {
         c.ids.reserve(fUsed);
         for (const auto &slot : fSlots) {
            if (slot.id != kEmpty) {
               c.ids.push_back(slot.id);
            }
         }
         std::sort(c.ids.begin(), c.ids.end());
         c.started = true;
      }
      for (; c.index < c.ids.size(); ++c.index, c.pos = 0) {
         uint64_t id = c.ids[c.index];
         const Block *b = const_cast<BlockSparseArray *>(this)->FindBlock(id);
         if (b->cap == kDense) {
            const uint64_t *bits = DenseBits(*b);
            for (uint32_t off = c.pos; off < fBlockSize;) {
               uint64_t m = bits[off >> 6] >> (off & 63);
               if (!m) {
                  off = (off | 63) + 1;
                  continue;
               }
               off += CountTrailingZeros(m);
               key = (id << fBlockBits) + off;
               v = Vals(*b)[off];
               s = fSumw2 ? Sw2(*b)[off] : double(v);
               c.pos = off + 1;
               return true;
            }
         } else if (c.pos < b->n) {
            key = (id << fBlockBits) + Offs(*b)[c.pos];
            v = Vals(*b)[c.pos];
            s = fSumw2 ? Sw2(*b)[c.pos] : double(v);
            ++c.pos;
            return true;
         }
      }
      return false;
   }

   /// f(key, content, sumw2) for every filled bin, in increasing key order.
   /// Without sumw2 the content is passed as sumw2 (Poisson errors).
   template <class F>
   void ForEach(F &&f) const
   {
      Cursor c;
      uint64_t k;
      T v;
      double s;
      while (Next(c, k, v, s)) {
         f(k, v, s);
      }
   }

   /// Start keeping sum of squared weights, initialised to the contents (as THnSparse::Sumw2()).
   void EnableSumw2()
   {
      if (fSumw2) {
         return;
      }
      BlockSparseArray tmp(fKeyBits, fBlockBits, true, fDenseFactor);
      ForEach([&tmp](uint64_t k, T v, double) { tmp.Add(k, v, double(v)); });
      Swap(tmp);
   }

   bool HasSumw2() const { return fSumw2; }
   bool InRange(uint64_t key) const { return fKeyBits >= 64 || (key >> fKeyBits) == 0; }
   uint64_t GetNFilled() const { return fFilled; }
   /// Bytes allocated (blocks and block table), excluding malloc overhead.
   size_t GetBytes() const { return fBytes + fSlots.capacity() * sizeof(Slot); }
   size_t GetNDenseBlocks() const { return fDenseBlocks; }

   void Clear()
   {
      for (auto &slot : fSlots) {
         if (slot.id != kEmpty) {
            std::free(slot.b.buf);
         }
      }
      fSlots.clear();
      fSlots.shrink_to_fit();
      fUsed = 0;
      fFilled = fBytes = fDenseBlocks = 0;
   }

   void Swap(BlockSparseArray &o) noexcept
   {
      std::swap(fKeyBits, o.fKeyBits);
      std::swap(fBlockBits, o.fBlockBits);
      std::swap(fBlockSize, o.fBlockSize);
      std::swap(fMask, o.fMask);
      std::swap(fSumw2, o.fSumw2);
      std::swap(fDenseFactor, o.fDenseFactor);
      std::swap(fPerBin, o.fPerBin);
      std::swap(fDenseBytes, o.fDenseBytes);
      std::swap(fDenseAt, o.fDenseAt);
      fSlots.swap(o.fSlots);
      std::swap(fUsed, o.fUsed);
      std::swap(fFilled, o.fFilled);
      std::swap(fBytes, o.fBytes);
      std::swap(fDenseBlocks, o.fDenseBlocks);
   }

private:
   static constexpr uint32_t kDense = 0xffffffffu;
   static constexpr uint64_t kEmpty = ~uint64_t(0); // no block id reaches it: ids are < 2^(64 - blockBits)

   // Layout of buf: sparse [sumw2 (double) x cap][contents (T) x cap][offsets (uint16) x cap]
   //                dense  [sumw2 (double) x S  ][contents (T) x S  ][bitmap (uint64) x S/64]
   struct Block {
      void *buf = nullptr;
      uint32_t n = 0;   // filled bins
      uint32_t cap = 0; // capacity in bins, kDense when dense
   };
   struct Slot {
      uint64_t id = kEmpty;
      Block b;
   };

   static uint32_t CountTrailingZeros(uint64_t m) // m != 0
   {
#if defined(__GNUC__) || defined(__clang__)
      return uint32_t(__builtin_ctzll(m));
#else
      uint32_t n = 0;
      while (!(m & 1)) {
         m >>= 1;
         ++n;
      }
      return n;
#endif
   }

   uint32_t Slots(const Block &b) const { return b.cap == kDense ? fBlockSize : b.cap; }
   double *Sw2(const Block &b) const { return static_cast<double *>(b.buf); }
   T *Vals(const Block &b) const
   {
      return reinterpret_cast<T *>(static_cast<char *>(b.buf) + (fSumw2 ? Slots(b) * sizeof(double) : 0));
   }
   uint16_t *Offs(const Block &b) const { return reinterpret_cast<uint16_t *>(Vals(b) + b.cap); }
   // 2^blockBits T's (a multiple of 64 of them) keep the bitmap 8-byte aligned
   uint64_t *DenseBits(const Block &b) const { return reinterpret_cast<uint64_t *>(Vals(b) + fBlockSize); }

   static size_t Hash(uint64_t x)
   {
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdULL;
      x ^= x >> 33;
      return size_t(x);
   }
   Block *FindBlock(uint64_t id)
   {
      if (fSlots.empty()) {
         return nullptr;
      }
      size_t mask = fSlots.size() - 1;
      for (size_t i = Hash(id) & mask;; i = (i + 1) & mask) {
         if (fSlots[i].id == id) {
            return &fSlots[i].b;
         }
         if (fSlots[i].id == kEmpty) {
            return nullptr;
         }
      }
   }
   /// The block `id`, created empty if needed. Rehashing moves descriptors, so
   /// a Block reference is valid only until the next block is created.
   Block &GetBlock(uint64_t id)
   {
      if (Block *b = FindBlock(id)) {
         return *b;
      }
      if ((fUsed + 1) * 4 > fSlots.size() * 3) {
         Rehash(fSlots.empty() ? 16 : 2 * fSlots.size());
      }
      size_t mask = fSlots.size() - 1;
      size_t i = Hash(id) & mask;
      while (fSlots[i].id != kEmpty) {
         i = (i + 1) & mask;
      }
      fSlots[i].id = id;
      ++fUsed;
      return fSlots[i].b;
   }
   void Rehash(size_t size)
   {
      std::vector<Slot> old(size);
      old.swap(fSlots);
      size_t mask = size - 1;
      for (const auto &slot : old) {
         if (slot.id != kEmpty) {
            size_t i = Hash(slot.id) & mask;
            while (fSlots[i].id != kEmpty) {
               i = (i + 1) & mask;
            }
            fSlots[i] = slot;
         }
      }
   }

   void *Allocate(size_t bytes)
   {
      void *p = std::calloc(1, bytes);
      if (!p) {
         throw std::bad_alloc();
      }
      fBytes += bytes;
      return p;
   }
   void Release(Block &b, size_t bytes)
   {
      std::free(b.buf);
      fBytes -= bytes;
   }
   size_t SparseBytes(uint32_t cap) const { return size_t(cap) * fPerBin; }

   // Capacity grows 1, 2, 3, 4, 6, 9, ...: a block with a single bin (bins
   // scattered over many blocks) costs one bin, not a minimum chunk.
   void Grow(Block &b)
   {
      uint32_t cap = std::min(std::max(b.cap + b.cap / 2, b.cap + 1), fDenseAt);
      Block nb;
      nb.cap = cap;
      nb.n = b.n;
      nb.buf = Allocate(SparseBytes(cap));
      if (b.n) {
         std::memcpy(Vals(nb), Vals(b), b.n * sizeof(T));
         std::memcpy(Offs(nb), Offs(b), b.n * sizeof(uint16_t));
         if (fSumw2) {
            std::memcpy(Sw2(nb), Sw2(b), b.n * sizeof(double));
         }
      }
      if (b.buf) {
         Release(b, SparseBytes(b.cap));
      }
      b = nb;
   }

   void Densify(Block &b)
   {
      Block nb;
      nb.cap = kDense;
      nb.n = b.n;
      nb.buf = Allocate(fDenseBytes);
      T *v = Vals(nb);
      double *s = fSumw2 ? Sw2(nb) : nullptr;
      uint64_t *bits = DenseBits(nb);
      const uint16_t *o = Offs(b);
      for (uint32_t i = 0; i < b.n; ++i) {
         v[o[i]] = Vals(b)[i];
         if (s) {
            s[o[i]] = Sw2(b)[i];
         }
         bits[o[i] >> 6] |= uint64_t(1) << (o[i] & 63);
      }
      Release(b, SparseBytes(b.cap));
      b = nb;
      ++fDenseBlocks;
   }

   int fKeyBits;
   int fBlockBits;
   uint32_t fBlockSize;
   uint32_t fMask;
   bool fSumw2;
   double fDenseFactor;
   size_t fPerBin = 0;
   size_t fDenseBytes = 0;
   uint32_t fDenseAt = 0;
   std::vector<Slot> fSlots; // open addressing, size a power of 2, load <= 3/4
   size_t fUsed = 0;
   uint64_t fFilled = 0;
   size_t fBytes = 0;
   size_t fDenseBlocks = 0;
};

} // namespace Internal
} // namespace ROOT

/// Type-independent interface of THnSparseCompactT
class THnSparseCompact : public THnBase {
public:
   /// The equivalent THnSparse (THnSparseF for float contents, THnSparseD for double), owned by the caller.
   virtual THnSparse *ToTHnSparse(const char *name = nullptr) const = 0;
   /// Bytes of bin storage (blocks and block tables, excluding malloc overhead)
   virtual size_t GetStorageBytes() const = 0;
   /// Size of one bin content in bytes
   virtual Int_t GetContentSize() const = 0;

   // THnBase implements these (non-virtual) with THnSparse's numbering of the filled bins
   // 0..GetNbins()-1, which is not the bin numbering here: they would use the wrong bins
   // (ComputeIntegral would write out of bounds). Use ToTHnSparse() instead.
   Double_t ComputeIntegral() { Unsupported("ComputeIntegral"); }
   void GetRandom(Double_t *, Bool_t = kTRUE) { Unsupported("GetRandom"); }
   void PrintEntries(Long64_t = 0, Long64_t = -1, Option_t * = nullptr) const { Unsupported("PrintEntries"); }
   TFitResultPtr Fit(TF1 *, Option_t * = "", Option_t * = "") { Unsupported("Fit"); }
   void Print(Option_t *option = "") const override
   {
      if (option && (std::strchr(option, 'c') || std::strchr(option, 'C'))) {
         Unsupported("Print with the bin contents");
      }
      THnBase::Print(option);
   }

protected:
   THnSparseCompact() = default;
   using THnBase::THnBase;

private:
   [[noreturn]] void Unsupported(const char *what) const
   {
      throw std::runtime_error(TString::Format("%s is not supported by %s (%s): convert it with ToTHnSparse() first",
                                               what, IsA()->GetName(), GetName())
                                  .Data());
   }

   ClassDefOverride(THnSparseCompact, 1); // Interface of the sparse n-dimensional histograms with compact bin storage
};

template <typename T>
class THnSparseCompactT : public THnSparseCompact {
public:
   using Storage_t = ROOT::Internal::BlockSparseArray<T>;

   THnSparseCompactT() = default;
   THnSparseCompactT(const char *name, const char *title, Int_t dim, const Int_t *nbins, const Double_t *xmin = nullptr,
                     const Double_t *xmax = nullptr, Int_t blockBits = Storage_t::kDefaultBlockBits)
      : THnSparseCompact(name, title, dim, nbins, xmin, xmax), fBlockBits(blockBits)
   {
      InitStorage(const_cast<Int_t *>(nbins), 0);
   }
   THnSparseCompactT(const char *name, const char *title, const std::vector<TAxis> &axes,
                     Int_t blockBits = Storage_t::kDefaultBlockBits)
      : THnSparseCompact(name, title, axes), fBlockBits(blockBits)
   {
      std::vector<Int_t> nbins;
      for (auto &a : axes) {
         nbins.push_back(a.GetNbins());
      }
      InitStorage(nbins.data(), 0);
   }
   ~THnSparseCompactT() override = default;

   ROOT::Internal::THnBaseBinIter *CreateIter(Bool_t respectAxisRange) const override;
   /// Number of filled bins
   Long64_t GetNbins() const override { return fStore ? Long64_t(fStore->GetNFilled()) : 0; }

   /// Linear bin index of the bin coordinates, -1 if one is outside [0, nbins + 1]
   Long64_t GetBin(const Int_t *idx) const override
   {
      Long64_t bin = 0;
      for (Int_t d = 0; d < fNdimensions; ++d) {
         if (idx[d] < 0 || idx[d] > GetAxis(d)->GetNbins() + 1) {
            return -1;
         }
         bin += Long64_t(idx[d]) * fStride[d];
      }
      return bin;
   }
   Long64_t GetBin(const Double_t *x) const override
   {
      Long64_t bin = 0; // FindBin of a value is always in [0, nbins + 1]
      for (Int_t d = 0; d < fNdimensions; ++d) {
         bin += Long64_t(GetAxis(d)->FindBin(x[d])) * fStride[d];
      }
      return bin;
   }
   Long64_t GetBin(const char *name[]) const override
   {
      Long64_t bin = 0;
      for (Int_t d = 0; d < fNdimensions; ++d) {
         Int_t i = GetAxis(d)->FindBin(name[d]);
         if (i < 0) {
            return -1; // unknown label
         }
         bin += Long64_t(i) * fStride[d];
      }
      return bin;
   }
   Long64_t GetBin(const Int_t *idx, Bool_t /*allocate*/ = kTRUE) override { return std::as_const(*this).GetBin(idx); }
   Long64_t GetBin(const Double_t *x, Bool_t /*allocate*/ = kTRUE) override { return std::as_const(*this).GetBin(x); }
   Long64_t GetBin(const char *name[], Bool_t /*allocate*/ = kTRUE) override
   {
      return std::as_const(*this).GetBin(name);
   }

   // Contents are summed in double and stored as T, as THnSparse does, so both give identical bins
   void FillBin(Long64_t bin, Double_t w) override
   {
      if (!IsValidBin(bin)) {
         return;
      }
      auto r = fStore->GetRef(uint64_t(bin), true);
      *r.v = T(Double_t(*r.v) + w);
      if (r.s) {
         *r.s += w * w;
      }
      FillBinBase(w);
   }

   using THnBase::SetBinContent;
   void SetBinContent(Long64_t bin, Double_t v) override
   {
      if (IsValidBin(bin)) {
         *fStore->GetRef(uint64_t(bin), true).v = T(v);
      }
   }
   void SetBinError2(Long64_t bin, Double_t e2) override
   {
      if (!IsValidBin(bin)) {
         return;
      }
      if (!GetCalculateErrors()) {
         Sumw2();
      }
      *fStore->GetRef(uint64_t(bin), true).s = e2;
   }
   using THnBase::AddBinContent;
   void AddBinContent(Long64_t bin, Double_t v = 1.) override
   {
      if (!IsValidBin(bin)) {
         return;
      }
      if (auto r = fStore->GetRef(uint64_t(bin), v != 0.)) { // adding 0 does not make a bin filled
         *r.v = T(Double_t(*r.v) + v);
      }
   }
   void AddBinError2(Long64_t bin, Double_t e2) override
   {
      if (!IsValidBin(bin)) {
         return;
      }
      if (!GetCalculateErrors()) {
         Sumw2();
      }
      if (auto r = fStore->GetRef(uint64_t(bin), e2 != 0.)) {
         *r.s += e2;
      }
   }
   using THnBase::GetBinContent;
   /// Content of the bin with linear index `bin`; its coordinates in `idx` if given
   Double_t GetBinContent(Long64_t bin, Int_t *idx = nullptr) const override
   {
      if (!IsValidBin(bin)) {
         return 0.;
      }
      if (idx) {
         GetCoordinates(bin, idx);
      }
      return fStore->Get(uint64_t(bin));
   }
   Double_t GetBinError2(Long64_t bin) const override
   {
      if (!IsValidBin(bin)) {
         return 0.;
      }
      return GetCalculateErrors() ? fStore->GetSumw2(uint64_t(bin)) : fStore->Get(uint64_t(bin));
   }

   void Sumw2() override
   {
      if (GetCalculateErrors()) {
         return;
      }
      fTsumw2 = 0.;
      fStore->EnableSumw2();
   }
   void Reset(Option_t *option = "") override
   {
      ResetBase(option);
      MakeStore();
   }

   /// Whether `bin` is a linear bin index of this histogram (0 <= bin < number of cells)
   Bool_t IsValidBin(Long64_t bin) const { return fStore && bin >= 0 && bin < fNCells; }
   /// Coordinates (bin numbers per axis) of the linear bin index `bin`
   void GetCoordinates(Long64_t bin, Int_t *idx) const
   {
      for (Int_t d = 0; d < fNdimensions; ++d) {
         idx[d] = Int_t(bin / fStride[d]);
         bin %= fStride[d];
      }
   }

   THnSparse *ToTHnSparse(const char *name = nullptr) const override;
   size_t GetStorageBytes() const override { return fStore ? fStore->GetBytes() : 0; }
   Int_t GetContentSize() const override { return sizeof(T); }
   const Storage_t &GetStorage() const { return *fStore; }

protected:
   void InitStorage(Int_t *nbins, Int_t /*chunkSize*/) override;

private:
   void MakeStore();

   Int_t fBlockBits = Storage_t::kDefaultBlockBits; ///< log2 of the number of bins per storage block
   std::vector<Long64_t> fStride;                   ///<! Linear index stride per axis
   Long64_t fNCells = 0;                            ///<! Number of cells, under/overflow included
   Int_t fKeyBits = 0;                              ///<! Bits of the linear bin index
   std::unique_ptr<Storage_t> fStore;               ///<! The filled bins

   ClassDefOverride(THnSparseCompactT, 1); // Sparse n-dimensional histogram with compact bin storage
};

typedef THnSparseCompactT<Float_t> THnSparseCompactF;
typedef THnSparseCompactT<Double_t> THnSparseCompactD;

namespace ROOT {
namespace Internal {

/// Iterates over the filled bins of a THnSparseCompactT in increasing bin index
template <typename T>
class THnSparseCompactIter : public THnBaseBinIter {
public:
   THnSparseCompactIter(Bool_t respectAxisRange, const THnSparseCompactT<T> *hist)
      : THnBaseBinIter(respectAxisRange), fHist(hist), fCoord(hist->GetNdimensions(), -1)
   {
   }

   Int_t GetCoord(Int_t dim) const override { return fCoord[dim]; }
   Long64_t Next(Int_t *coord = nullptr) override
   {
      uint64_t key;
      T v;
      double s;
      while (fHist && fHist->GetStorage().Next(fCursor, key, v, s)) {
         fHist->GetCoordinates(Long64_t(key), fCoord.data());
         if (RespectsAxisRange() && !fHist->IsInRange(fCoord.data())) {
            fHaveSkippedBin = kTRUE;
            continue;
         }
         if (coord) {
            std::copy(fCoord.begin(), fCoord.end(), coord);
         }
         return Long64_t(key);
      }
      fHist = nullptr;
      return -1;
   }

private:
   const THnSparseCompactT<T> *fHist;
   std::vector<Int_t> fCoord;
   typename BlockSparseArray<T>::Cursor fCursor;
};

/// Builds a THnSparse from bins given in any order without its hash table from coordinates to
/// bin index, which takes ~85 of THnSparse's ~95 bytes per bin here and is never written out:
/// THnSparse rebuilds it from the bin chunks on the first lookup (FillExMap), as for a
/// THnSparse read from a file. A subclass only to reach THnSparse's protected chunk functions
/// and THnBase's statistics; it adds no members and no ClassDef, so IsA() and what is written
/// out are those of THnSparseT<A>.
template <typename A>
class THnSparseCompactBuilder : public THnSparseT<A> {
public:
   THnSparseCompactBuilder(const char *name, const char *title, const std::vector<TAxis> &axes, const THnBase &source)
      : THnSparseT<A>(name, title, axes)
   {
      // THnSparse's compact coordinates: per axis the bits of nbins + 2, packed from the first
      // axis up (THnSparseCoordCompression in THnSparse.cxx; the format of fCoordinates on file)
      Int_t shift = 0;
      for (Int_t d = 0; d < this->fNdimensions; ++d) {
         fBitOffsets.push_back(shift);
         shift += NumBits(this->GetAxis(d)->GetNbins() + 2);
      }
      fBufferSize = (shift + 7) / 8;
      fBuffer.assign(std::max(fBufferSize, Int_t(sizeof(ULong64_t))), 0);
      if (source.GetCalculateErrors()) {
         this->Sumw2();
      }
   }

   /// Appends the bin with these (per-axis) coordinates; each bin must be appended only once
   void Append(const Int_t *coord, Double_t content, Double_t error2)
   {
      Pack(coord);
      THnSparseArrayChunk *chunk = this->GetNChunks() ? this->GetChunk(this->GetNChunks() - 1) : nullptr;
      if (!chunk || chunk->GetEntries() == this->GetChunkSize()) {
         chunk = this->AddChunk();
         if (chunk->fSingleCoordinateSize != fBufferSize) {
            throw std::runtime_error(TString::Format("THnSparseCompactBuilder: coordinate size %d, THnSparse's is %d",
                                                     fBufferSize, chunk->fSingleCoordinateSize)
                                        .Data());
         }
      }
      Int_t i = chunk->GetEntries();
      chunk->AddBin(i, fBuffer.data());
      chunk->fContent->SetAt(content, i);
      if (chunk->fSumw2) {
         chunk->fSumw2->SetAt(error2, i);
      }
      this->SetFilledBins(this->GetNbins() + 1);
   }

   void CopyStatistics(const THnBase &source)
   {
      this->fEntries = source.GetEntries();
      this->fTsumw = source.GetSumw();
      this->fTsumw2 = source.GetSumw2();
      for (Int_t d = 0; d < this->fNdimensions; ++d) {
         this->fTsumwx[d] = source.GetSumwx(d);
         this->fTsumwx2[d] = source.GetSumwx2(d);
      }
   }

private:
   static Int_t NumBits(Int_t n)
   {
      Int_t r = (n > 0);
      while (n /= 2) {
         ++r;
      }
      return r;
   }

   // as THnSparseCoordCompression::SetBufferFromCoord
   void Pack(const Int_t *coord)
   {
      if (fBufferSize <= 8) {
         ULong64_t l64buf = 0;
         for (Int_t d = 0; d < this->fNdimensions; ++d) {
            l64buf += ((ULong64_t)((UInt_t)coord[d])) << fBitOffsets[d];
         }
         std::memcpy(fBuffer.data(), &l64buf, sizeof(ULong64_t));
         return;
      }
      std::memset(fBuffer.data(), 0, fBufferSize);
      for (Int_t d = 0; d < this->fNdimensions; ++d) {
         ULong64_t val = coord[d];
         Char_t *pbuf = fBuffer.data() + fBitOffsets[d] / 8;
         const Int_t bitShift = fBitOffsets[d] % 8;
         *pbuf += 0xff & (val << bitShift);
         val = val >> (8 - bitShift);
         while (val) {
            ++pbuf;
            *pbuf += 0xff & val;
            val = val >> 8;
         }
      }
   }

   std::vector<Int_t> fBitOffsets;
   Int_t fBufferSize = 0;
   std::vector<Char_t> fBuffer;
};

// TBuffer's array functions take an Int_t count
template <typename V>
void THnSparseCompactReadArray(TBuffer &b, V *p, Long64_t n)
{
   for (Long64_t done = 0; done < n;) {
      Int_t k = Int_t(std::min<Long64_t>(n - done, std::numeric_limits<Int_t>::max()));
      b.ReadFastArray(p + done, k);
      done += k;
   }
}
template <typename V>
void THnSparseCompactWriteArray(TBuffer &b, const V *p, Long64_t n)
{
   for (Long64_t done = 0; done < n;) {
      Int_t k = Int_t(std::min<Long64_t>(n - done, std::numeric_limits<Int_t>::max()));
      b.WriteFastArray(p + done, k);
      done += k;
   }
}

} // namespace Internal
} // namespace ROOT

template <typename T>
ROOT::Internal::THnBaseBinIter *THnSparseCompactT<T>::CreateIter(Bool_t respectAxisRange) const
{
   return new ROOT::Internal::THnSparseCompactIter<T>(respectAxisRange, this);
}

template <typename T>
void THnSparseCompactT<T>::InitStorage(Int_t *nbins, Int_t /*chunkSize*/)
{
   // last axis fastest, as in THn
   constexpr uint64_t maxCells = uint64_t(1) << 62;
   fStride.assign(fNdimensions, 1);
   uint64_t cells = 1;
   for (Int_t d = fNdimensions - 1; d >= 0; --d) {
      fStride[d] = Long64_t(cells);
      uint64_t n = uint64_t(nbins[d]) + 2;
      if (cells > maxCells / n) {
         Fatal("InitStorage",
               "%s: the %d axes have more than 2^62 cells (under/overflow included), which do not fit a 64-bit bin "
               "index; use THnSparse",
               GetName(), fNdimensions);
      }
      cells *= n;
   }
   fNCells = Long64_t(cells);
   fKeyBits = 0;
   while (fKeyBits < 64 && (uint64_t(1) << fKeyBits) < cells) {
      ++fKeyBits;
   }
   MakeStore();
}

template <typename T>
void THnSparseCompactT<T>::MakeStore()
{
   fStore = std::make_unique<Storage_t>(fKeyBits, fBlockBits, GetCalculateErrors());
}

template <typename T>
THnSparse *THnSparseCompactT<T>::ToTHnSparse(const char *name) const
{
   std::vector<TAxis> axes;
   for (Int_t d = 0; d < fNdimensions; ++d) {
      axes.push_back(*GetAxis(d));
   }
   using Array_t = std::conditional_t<std::is_same<T, Float_t>::value, TArrayF, TArrayD>;
   auto h = std::make_unique<ROOT::Internal::THnSparseCompactBuilder<Array_t>>(name ? name : GetName(), GetTitle(),
                                                                               axes, *this);
   // every stored bin, zero-content ones included: THnSparse keeps those once allocated too
   std::vector<Int_t> idx(fNdimensions);
   fStore->ForEach([&](uint64_t k, T v, double s) {
      GetCoordinates(Long64_t(k), idx.data());
      h->Append(idx.data(), v, s);
   });
   h->CopyStatistics(*this);
   return h.release();
}

/// The filled bins are written as (bin index, content[, sumw2]) arrays after the THnBase part.
template <typename T>
void THnSparseCompactT<T>::Streamer(TBuffer &b)
{
   using namespace ROOT::Internal;
   if (b.IsReading()) {
      UInt_t start, count;
      b.ReadVersion(&start, &count);
      THnBase::Streamer(b);
      b >> fBlockBits;
      if (fBlockBits < 6 || fBlockBits > 16) {
         Error("Streamer", "invalid block size 2^%d, using 2^%d", fBlockBits, Storage_t::kDefaultBlockBits);
         fBlockBits = Storage_t::kDefaultBlockBits;
      }
      std::vector<Int_t> nbins(fNdimensions);
      for (Int_t d = 0; d < fNdimensions; ++d) {
         nbins[d] = GetAxis(d)->GetNbins();
      }
      InitStorage(nbins.data(), 0);
      Long64_t n;
      b >> n;
      if (n < 0 || n > fNCells) {
         Error("Streamer", "%s: invalid number of filled bins %lld", GetName(), n);
         b.CheckByteCount(start, count, IsA());
         return;
      }
      std::vector<Long64_t> keys(n);
      std::vector<T> vals(n);
      std::vector<Double_t> sumw2;
      THnSparseCompactReadArray(b, keys.data(), n);
      THnSparseCompactReadArray(b, vals.data(), n);
      if (GetCalculateErrors()) {
         sumw2.resize(n);
         THnSparseCompactReadArray(b, sumw2.data(), n);
      }
      Long64_t bad = 0;
      for (Long64_t i = 0; i < n; ++i) {
         if (!IsValidBin(keys[i])) {
            ++bad;
            continue;
         }
         fStore->Add(uint64_t(keys[i]), vals[i], sumw2.empty() ? 0. : sumw2[i]);
      }
      if (bad) {
         Error("Streamer", "%s: %lld bin indices out of range were dropped", GetName(), bad);
      }
      b.CheckByteCount(start, count, IsA());
   } else {
      UInt_t count = b.WriteVersion(IsA(), kTRUE);
      THnBase::Streamer(b);
      b << fBlockBits;
      Long64_t n = GetNbins();
      std::vector<Long64_t> keys;
      std::vector<T> vals;
      std::vector<Double_t> sumw2;
      keys.reserve(n);
      vals.reserve(n);
      if (GetCalculateErrors()) {
         sumw2.reserve(n);
      }
      if (fStore) {
         fStore->ForEach([&](uint64_t k, T v, double s) {
            keys.push_back(Long64_t(k));
            vals.push_back(v);
            if (GetCalculateErrors()) {
               sumw2.push_back(s);
            }
         });
      }
      b << n;
      THnSparseCompactWriteArray(b, keys.data(), n);
      THnSparseCompactWriteArray(b, vals.data(), n);
      if (GetCalculateErrors()) {
         THnSparseCompactWriteArray(b, sumw2.data(), n);
      }
      b.SetByteCount(count, kTRUE);
   }
}

#endif // ROOT_THnSparseCompact
