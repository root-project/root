#include "THnSparseCompact.h"

#include "TBufferFile.h"
#include "TClass.h"
#include "TH1D.h"
#include "THnSparse.h"
#include "TList.h"
#include "TMemFile.h"
#include "TRandom3.h"

#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr int kDim = 5;
// a variable-width axis, a fine axis that makes dense regions, out-of-range fills (under/overflow)
const Int_t kBins[kDim] = {8, 20, 16, 9, 110};
const Double_t kMin[kDim] = {0., -2., -1.6, 0., -1.05};
const Double_t kMax[kDim] = {8., 2., 4.8, 9., 1.05};
const Double_t kEdges0[9] = {0., 0.2, 0.5, 1., 2., 3., 5., 10., 100.};

void SetAxes(THnBase &h)
{
   h.SetBinEdges(0, kEdges0);
   h.GetAxis(1)->SetTitle("#Delta#eta");
}

// Correlated values, so some cells are dense and most of the space stays empty
void Draw(TRandom3 &r, Double_t *x)
{
   Double_t c = r.Gaus(0., 1.);
   x[0] = std::abs(r.Exp(1.5));
   x[1] = 0.8 * c + r.Gaus(0., 0.3);
   x[2] = r.Uniform(-1.6, 4.8);
   x[3] = r.Uniform(-0.5, 9.5); // under- and overflow
   x[4] = 0.6 * c + r.Gaus(0., 0.4);
}

bool Near(Double_t a, Double_t b, Double_t eps)
{
   return std::abs(a - b) <= eps * std::max(std::abs(a), std::abs(b));
}

// Every filled bin of `ref` has the same content and error in `h`, and the statistics agree.
// Errors are compared to 1e-14: where the compiler fuses w * w + sumw2 into one FMA in one of
// the two fill paths but not the other (GCC on aarch64), they differ in the last bit.
void Compare(const THnSparse &ref, const THnBase &h)
{
   ASSERT_EQ(h.GetNbins(), ref.GetNbins());
   EXPECT_EQ(h.GetEntries(), ref.GetEntries());
   EXPECT_EQ(h.GetCalculateErrors(), ref.GetCalculateErrors());
   EXPECT_TRUE(Near(h.GetSumw(), ref.GetSumw(), 1e-12));
   EXPECT_TRUE(Near(h.GetSumw2(), ref.GetSumw2(), 1e-12));
   for (int d = 0; d < kDim; ++d) {
      EXPECT_TRUE(Near(h.GetSumwx(d), ref.GetSumwx(d), 1e-12));
      EXPECT_TRUE(Near(h.GetSumwx2(d), ref.GetSumwx2(d), 1e-12));
      EXPECT_EQ(h.GetAxis(d)->GetNbins(), ref.GetAxis(d)->GetNbins());
      EXPECT_EQ(h.GetAxis(d)->GetXmin(), ref.GetAxis(d)->GetXmin());
      EXPECT_EQ(h.GetAxis(d)->GetXmax(), ref.GetAxis(d)->GetXmax());
   }
   Int_t coord[kDim];
   long bad = 0;
   for (Long64_t i = 0; i < ref.GetNbins(); ++i) {
      Double_t v = ref.GetBinContent(i, coord);
      Long64_t b = h.GetBin(coord);
      bad += h.GetBinContent(b) != v || !Near(h.GetBinError2(b), ref.GetBinError2(i), 1e-14);
   }
   EXPECT_EQ(bad, 0);
}

struct Pair {
   THnSparseF ref{"ref", "ref", kDim, kBins, kMin, kMax};
   THnSparseCompactF h{"h", "h", kDim, kBins, kMin, kMax};
   Pair()
   {
      SetAxes(ref);
      SetAxes(h);
   }
   void Fill(TRandom3 &r, int n, bool weighted)
   {
      Double_t x[kDim];
      for (int i = 0; i < n; ++i) {
         Draw(r, x);
         Double_t w = weighted ? r.Uniform(0.1, 3.) : 1.;
         ref.Fill(x, w);
         h.Fill(x, w);
      }
   }
};
} // namespace

TEST(THnSparseCompact, FillLikeTHnSparse)
{
   TRandom3 r(1);
   Pair p;
   p.Fill(r, 200000, false);
   Compare(p.ref, p.h);
   EXPECT_GT(p.h.GetStorage().GetNDenseBlocks(), 0u); // both block layouts are exercised

   // Errors switched on part way: earlier bins get sumw2 = content, as in THnSparse
   p.ref.Sumw2();
   p.h.Sumw2();
   p.Fill(r, 100000, true);
   Compare(p.ref, p.h);

   // Variadic fill from THnBase
   p.ref.Fill(0.3, 0.1, 0.2, 4.5, 0.01, 2.5);
   p.h.Fill(0.3, 0.1, 0.2, 4.5, 0.01, 2.5);
   Compare(p.ref, p.h);

   // Far less memory than THnSparse needs for its hash table alone
   EXPECT_LT(p.h.GetStorageBytes(), 30 * size_t(p.h.GetNbins()));
}

TEST(THnSparseCompact, ToTHnSparse)
{
   TRandom3 r(2);
   Pair p;
   p.ref.Sumw2();
   p.h.Sumw2();
   p.Fill(r, 100000, true);
   std::unique_ptr<THnSparse> s(p.h.ToTHnSparse("converted"));
   EXPECT_EQ(s->IsA(), THnSparseF::Class());
   EXPECT_EQ(std::string(s->GetName()), "converted");
   EXPECT_EQ(s->GetAxis(0)->GetXbins()->GetSize(), 9);
   EXPECT_EQ(std::string(s->GetAxis(1)->GetTitle()), "#Delta#eta");
   Compare(p.ref, *s);
}

TEST(THnSparseCompact, MergeAndAdd)
{
   TRandom3 r(3);
   Pair all;
   THnSparseCompactF h1("h1", "h1", kDim, kBins, kMin, kMax);
   THnSparseCompactF h2("h2", "h2", kDim, kBins, kMin, kMax);
   SetAxes(h1);
   SetAxes(h2);
   Double_t x[kDim];
   for (int i = 0; i < 100000; ++i) {
      Draw(r, x);
      all.ref.Fill(x);
      (i % 2 ? h1 : h2).Fill(x);
   }
   THnSparseCompactF sum("sum", "sum", kDim, kBins, kMin, kMax);
   SetAxes(sum);
   sum.Add(&h1);
   sum.Add(&h2);

   TList l;
   l.Add(&h2);
   h1.Merge(&l);
   l.Clear("nodelete");
   Compare(all.ref, h1);
   Compare(all.ref, sum);
}

TEST(THnSparseCompact, Streamer)
{
   TRandom3 r(4);
   Pair p;
   p.ref.Sumw2();
   p.h.Sumw2();
   p.Fill(r, 50000, true);

   TBufferFile buf(TBuffer::kWrite);
   buf.WriteObjectAny(&p.h, THnSparseCompactF::Class());
   buf.SetReadMode();
   buf.SetBufferOffset(0);
   std::unique_ptr<THnSparseCompactF> back(
      static_cast<THnSparseCompactF *>(buf.ReadObjectAny(THnSparseCompactF::Class())));
   ASSERT_TRUE(back);
   Compare(p.ref, *back);

   // Clone goes through the streamer too
   std::unique_ptr<THnSparseCompactF> clone(static_cast<THnSparseCompactF *>(p.h.Clone("clone")));
   Compare(p.ref, *clone);

   // and through a file
   TMemFile f("mem.root", "RECREATE");
   f.WriteObject(&p.h, "h");
   std::unique_ptr<THnSparseCompactF> fromFile(f.Get<THnSparseCompactF>("h"));
   ASSERT_TRUE(fromFile);
   Compare(p.ref, *fromFile);
}

TEST(THnSparseCompact, ProjectionAndRange)
{
   TRandom3 r(5);
   Pair p;
   p.Fill(r, 50000, false);
   std::unique_ptr<TH1D> pr(p.ref.Projection(4));
   std::unique_ptr<TH1D> ph(p.h.Projection(4));
   ASSERT_EQ(ph->GetNbinsX(), pr->GetNbinsX());
   for (int b = 0; b <= pr->GetNbinsX() + 1; ++b) {
      EXPECT_EQ(ph->GetBinContent(b), pr->GetBinContent(b));
   }
   // Axis ranges are respected by projections (through the bin iterator)
   p.ref.GetAxis(3)->SetRange(2, 5);
   p.h.GetAxis(3)->SetRange(2, 5);
   pr.reset(p.ref.Projection(1));
   ph.reset(p.h.Projection(1));
   EXPECT_EQ(ph->GetEntries(), pr->GetEntries());
   for (int b = 0; b <= pr->GetNbinsX() + 1; ++b) {
      EXPECT_EQ(ph->GetBinContent(b), pr->GetBinContent(b));
   }
}

TEST(THnSparseCompact, Reset)
{
   TRandom3 r(6);
   Pair p;
   p.Fill(r, 1000, true);
   p.h.Reset();
   EXPECT_EQ(p.h.GetNbins(), 0);
   EXPECT_EQ(p.h.GetEntries(), 0);
   Int_t c[kDim] = {1, 1, 1, 1, 1};
   EXPECT_EQ(p.h.GetBinContent(p.h.GetBin(c)), 0);
}

TEST(THnSparseCompact, OutOfRange)
{
   Pair p;
   Int_t bad[kDim] = {1, 1, 1, 1, kBins[4] + 2}; // past the overflow bin of the last axis
   EXPECT_EQ(p.h.GetBin(bad), -1);
   Int_t neg[kDim] = {-1, 1, 1, 1, 1};
   EXPECT_EQ(p.h.GetBin(neg), -1);
   for (Long64_t bin : {Long64_t(-1), Long64_t(1) << 40, std::numeric_limits<Long64_t>::max()}) {
      p.h.FillBin(bin, 1.);
      p.h.SetBinContent(bin, 2.);
      p.h.AddBinContent(bin, 3.);
      p.h.SetBinError2(bin, 4.);
      EXPECT_EQ(p.h.GetBinContent(bin), 0.);
      EXPECT_EQ(p.h.GetBinError2(bin), 0.);
   }
   EXPECT_EQ(p.h.GetNbins(), 0);

   THnSparseCompactF empty; // as created by ROOT I/O before reading
   EXPECT_EQ(empty.GetBinContent(Long64_t(0)), 0.);
   EXPECT_EQ(empty.GetNbins(), 0);
}

TEST(THnSparseCompact, ToTHnSparseWideCoordinates)
{
   // 6 axes of 1030 bins: 66 bits of THnSparse coordinates (11 per axis), more than 8 bytes, yet
   // ~1.2e18 cells, which fit THnSparseCompact's 64-bit bin index; and more bins than one
   // THnSparse chunk. The converted histogram has no hash table until its first lookup; it must
   // find every bin, survive streaming and take further fills like THnSparse.
   constexpr int nd = 6;
   Int_t nbins[nd];
   Double_t lo[nd], hi[nd];
   for (int d = 0; d < nd; ++d) {
      nbins[d] = 1030;
      lo[d] = -1.;
      hi[d] = 1.;
   }
   THnSparseD ref("ref", "ref", nd, nbins, lo, hi);
   THnSparseCompactD h("h", "h", nd, nbins, lo, hi);
   ref.Sumw2();
   h.Sumw2();
   TRandom3 r(11);
   Double_t x[nd];
   auto fill = [&](THnBase &a, THnBase &b, int n) {
      for (int i = 0; i < n; ++i) {
         for (int d = 0; d < nd; ++d) {
            x[d] = r.Gaus(0., 0.6); // some under/overflow
         }
         Double_t w = r.Uniform(0.5, 2.);
         a.Fill(x, w);
         b.Fill(x, w);
      }
   };
   fill(ref, h, 50000);
   auto check = [&](const THnSparse &s) {
      ASSERT_EQ(s.GetNbins(), ref.GetNbins());
      EXPECT_EQ(s.GetEntries(), ref.GetEntries());
      EXPECT_TRUE(Near(s.GetSumw(), ref.GetSumw(), 1e-12));
      EXPECT_TRUE(Near(s.GetSumw2(), ref.GetSumw2(), 1e-12));
      Int_t coord[nd];
      long bad = 0;
      for (Long64_t i = 0; i < ref.GetNbins(); ++i) {
         Double_t v = ref.GetBinContent(i, coord);
         Long64_t b = s.GetBin(coord);
         bad += b < 0 || s.GetBinContent(b) != v || s.GetBinError2(b) != ref.GetBinError2(i);
      }
      EXPECT_EQ(bad, 0);
   };
   std::unique_ptr<THnSparse> s(h.ToTHnSparse());
   EXPECT_EQ(s->IsA(), THnSparseD::Class());
   EXPECT_GT(s->GetNChunks(), 1);
   check(*s);

   TBufferFile buf(TBuffer::kWrite);
   buf.WriteObject(s.get());
   buf.SetReadMode();
   buf.SetBufferOffset(0);
   std::unique_ptr<THnSparse> back(static_cast<THnSparse *>(buf.ReadObject(THnSparseD::Class())));
   ASSERT_TRUE(back);
   EXPECT_EQ(back->IsA(), THnSparseD::Class());
   check(*back);

   // further fills of the converted histogram: new bins and existing ones
   fill(ref, *s, 20000);
   check(*s);
}

TEST(THnSparseCompact, ZeroWeightFills)
{
   // THnSparse keeps a bin allocated by a fill of weight 0; the conversion must too
   for (bool errors : {false, true}) {
      TRandom3 r(8);
      Pair p;
      if (errors) {
         p.ref.Sumw2();
         p.h.Sumw2();
      }
      p.Fill(r, 1000, true);
      Double_t x[kDim];
      for (int i = 0; i < 100; ++i) {
         Draw(r, x);
         p.ref.Fill(x, 0.);
         p.h.Fill(x, 0.);
      }
      std::unique_ptr<THnSparse> s(p.h.ToTHnSparse());
      Compare(p.ref, *s);
   }
}

TEST(THnSparseCompact, BlockSparseArrayScatteredKeys)
{
   // Bins scattered over the whole key space, one per block (the worst case): the block
   // table must stay proportional to the bins filled, whatever the size of the key space,
   // and below THnSparse's ~70 B per filled bin (8-20 B when bins cluster)
   for (int keyBits : {30, 40, 50, 62}) {
      ROOT::Internal::BlockSparseArray<float> a(keyBits);
      TRandom3 r(9);
      const int n = 100000;
      for (int i = 0; i < n; ++i) {
         uint64_t k = (uint64_t(r.Integer(0xffffffff)) << 32 | r.Integer(0xffffffff)) >> (64 - keyBits);
         a.Add(k, 1.f, 1.);
      }
      EXPECT_GT(a.GetNFilled(), 0.99 * n);
      EXPECT_LT(a.GetBytes(), 80 * a.GetNFilled());
      uint64_t count = 0, last = 0;
      bool ordered = true;
      a.ForEach([&](uint64_t k, float, double) {
         ordered = ordered && (count == 0 || k > last);
         last = k;
         ++count;
      });
      EXPECT_EQ(count, a.GetNFilled());
      EXPECT_TRUE(ordered);
   }
}

TEST(THnSparseCompact, ReadByBinNumberUnsupported)
{
   // THnBase functions built on THnSparse's numbering of filled bins throw instead of using wrong bins
   TRandom3 r(10);
   Pair p;
   p.Fill(r, 1000, false);
   Double_t x[kDim];
   EXPECT_THROW(p.h.ComputeIntegral(), std::runtime_error);
   EXPECT_THROW(p.h.GetRandom(x), std::runtime_error);
   EXPECT_THROW(p.h.PrintEntries(), std::runtime_error);
   EXPECT_THROW(p.h.Print("c"), std::runtime_error);
   EXPECT_THROW(p.h.Fit(nullptr), std::runtime_error);
   EXPECT_NO_THROW(p.h.Print("as"));
   // the same through the interface type
   THnSparseCompact &base = p.h;
   EXPECT_THROW(base.GetRandom(x), std::runtime_error);
   // reading the converted THnSparse works
   std::unique_ptr<THnSparse> s(p.h.ToTHnSparse());
   EXPECT_GT(s->ComputeIntegral(), 0.);
}
