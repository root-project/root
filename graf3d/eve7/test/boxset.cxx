// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REveBoxSet render data: the entry of each box type, `inst` or `pos` with
// `col`, holding the visible digits in plex order.

#include "gtest/gtest.h"

#include <ROOT/REveBoxSet.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveRGBAPalette.hxx>
#include <ROOT/REveUtil.hxx>

#include "TColor.h"

#include <climits>
#include <cstring>
#include <vector>

namespace REX = ROOT::Experimental;
using BS = REX::REveBoxSet;

namespace {

/// The colour of the `inst` entry: 0xRRGGBB, its bits read as a float.
float PackedColour(UChar_t r, UChar_t g, UChar_t b)
{
   UInt_t u = (UInt_t(r) << 16) + (UInt_t(g) << 8) + b;
   float f;
   std::memcpy(&f, &u, 4);
   return f;
}

UInt_t Bits(float f)
{
   UInt_t u;
   std::memcpy(&u, &f, 4);
   return u;
}

/// A palette over [0, 100] that cuts values at or below 0.
REX::REveRGBAPalette *Palette()
{
   auto pal = new REX::REveRGBAPalette(0, 100);
   pal->SetUnderflowAction(REX::REveRGBAPalette::kLA_Cut);
   return pal;
}

/// The eight vertices of digit i, distinct per digit and vertex.
std::vector<float> Verts(int i)
{
   std::vector<float> v(24);
   for (int k = 0; k < 24; ++k)
      v[k] = 100.f * i + k;
   return v;
}

} // namespace

// kBT_Vertices with a palette: `pos` holds the eight vertices of each visible
// digit and `col` its colour; a digit cut by the palette is in neither.
TEST(REveBoxSet, VerticesPalette)
{
   auto &bs = *new BS("v"); // owned by nobody, as elements in the other tests
   auto pal = Palette();
   bs.SetPalette(pal);
   bs.Reset(BS::kBT_Vertices, kFALSE, 8);
   const int values[] = {50, -10, 70, 99};
   for (int i = 0; i < 4; ++i) {
      bs.AddVertices(Verts(i).data());
      bs.DigitValue(values[i]);
   }
   bs.BuildRenderData();

   auto rd = bs.GetRenderData();
   ASSERT_NE(rd, nullptr);
   auto pos = rd->Find("pos");
   auto col = rd->Find("col");
   ASSERT_NE(pos, nullptr);
   ASSERT_NE(col, nullptr);
   ASSERT_EQ(pos->Count(), 3u * 8);
   ASSERT_EQ(col->Count(), 3u);

   // Visible are digits 0, 2 and 3, in that order. AddVertices() may reorder
   // the vertices to fix the box's orientation; the entry has the digit's.
   const float *p = pos->DataAs<float>();
   const UChar_t *c = col->DataAs<UChar_t>();
   const int visible[] = {0, 2, 3};
   for (int k = 0; k < 3; ++k) {
      const int i = visible[k];
      const float *v = &((BS::Vertices_t *)bs.GetDigit(i))->fVertices[0][0];
      for (int e = 0; e < 24; ++e)
         EXPECT_FLOAT_EQ(p[24 * k + e], v[e]) << "digit " << i << " element " << e;
      EXPECT_FLOAT_EQ(v[0], 100.f * i) << "digit " << i; // the digit's own vertices
      UChar_t want[4] = {0, 0, 0, 0};
      pal->ColorFromValue(values[i], INT_MIN, want);
      for (int e = 0; e < 4; ++e)
         EXPECT_EQ(c[4 * k + e], want[e]) << "digit " << i << " byte " << e;
   }
}

// kBT_Vertices with the value as colour: `col` takes the bytes of the value;
// a zero value hides the digit.
TEST(REveBoxSet, VerticesValueIsColour)
{
   auto &bs = *new BS("v"); // owned by nobody, as elements in the other tests
   bs.Reset(BS::kBT_Vertices, kTRUE, 8);
   bs.AddVertices(Verts(0).data());
   bs.DigitColor(10, 20, 30, 40);
   bs.AddVertices(Verts(1).data());
   bs.DigitColor(0, 0, 0, 0);
   bs.AddVertices(Verts(2).data());
   bs.DigitColor(200, 150, 100);
   bs.BuildRenderData();

   auto rd = bs.GetRenderData();
   auto pos = rd->Find("pos");
   auto col = rd->Find("col");
   ASSERT_NE(pos, nullptr);
   ASSERT_NE(col, nullptr);
   EXPECT_EQ(pos->Count(), 2u * 8);
   ASSERT_EQ(col->Count(), 2u);
   const UChar_t *c = col->DataAs<UChar_t>();
   const UChar_t want[] = {10, 20, 30, 40, 200, 150, 100, 255};
   for (int e = 0; e < 8; ++e)
      EXPECT_EQ(c[e], want[e]) << e;
   EXPECT_FLOAT_EQ(pos->DataAs<float>()[24], ((BS::Vertices_t *)bs.GetDigit(2))->fVertices[0][0]);
}

// kBT_Instanced: one item of four floats per digit, one texel, centre and the
// main colour.
TEST(REveBoxSet, InstancedOneTexel)
{
   auto &bs = *new BS("i"); // owned by nobody, as elements in the other tests
   bs.UseSingleColor();
   bs.SetMainColorPtr(new Color_t);
   bs.SetMainColor(kRed);
   bs.Reset(BS::kBT_Instanced, kFALSE, 8);
   const int n = 5;
   for (int i = 0; i < n; ++i)
      bs.AddInstance(i, 10 + i, 20 + i);
   bs.BuildRenderData();

   auto inst = bs.GetRenderData()->Find("inst");
   ASSERT_NE(inst, nullptr);
   ASSERT_EQ(inst->Count(), size_t(n));
   const int w = inst->GetTexW(), h = inst->GetTexH();

   UChar_t rgba[4];
   REX::REveUtil::ColorFromIdx(kRed, rgba);
   const float *t = inst->DataAs<float>();
   for (int i = 0; i < n; ++i) {
      EXPECT_FLOAT_EQ(t[4 * i], i);
      EXPECT_FLOAT_EQ(t[4 * i + 1], 10 + i);
      EXPECT_FLOAT_EQ(t[4 * i + 2], 20 + i);
      EXPECT_EQ(Bits(t[4 * i + 3]), Bits(PackedColour(rgba[0], rgba[1], rgba[2]))) << i;
   }
   for (size_t e = 4 * n; e < size_t(4 * w * h); ++e)
      EXPECT_EQ(t[e], 0.f) << e;
}

// kBT_InstancedScaled with the value as colour: one item of eight floats per
// visible digit, two texels, centre and colour, then half size and 2; the
// texture width is even.
TEST(REveBoxSet, InstancedScaledTwoTexels)
{
   auto &bs = *new BS("s"); // owned by nobody, as elements in the other tests
   bs.Reset(BS::kBT_InstancedScaled, kTRUE, 8);
   const int n = 7;
   for (int i = 0; i < n; ++i) {
      bs.AddInstanceScaled(i, 2 * i, 3 * i, 0.5f + i, 1.5f + i, 2.5f + i);
      if (i == 3)
         bs.DigitColor(0, 0, 0, 0); // hidden
      else
         bs.DigitColor(UChar_t(10 * i), UChar_t(20 + i), UChar_t(30 + i));
   }
   bs.BuildRenderData();

   auto inst = bs.GetRenderData()->Find("inst");
   ASSERT_NE(inst, nullptr);
   EXPECT_EQ(inst->GetItemSize(), 8);
   ASSERT_EQ(inst->Count(), size_t(n - 1));
   EXPECT_EQ(inst->GetTexW() % 2, 0);

   const float *t = inst->DataAs<float>();
   int k = 0;
   for (int i = 0; i < n; ++i) {
      if (i == 3)
         continue;
      const float *d = t + 8 * k;
      EXPECT_FLOAT_EQ(d[0], i);
      EXPECT_FLOAT_EQ(d[1], 2 * i);
      EXPECT_FLOAT_EQ(d[2], 3 * i);
      EXPECT_EQ(Bits(d[3]), Bits(PackedColour(UChar_t(10 * i), UChar_t(20 + i), UChar_t(30 + i)))) << i;
      EXPECT_FLOAT_EQ(d[4], 0.5f + i);
      EXPECT_FLOAT_EQ(d[5], 1.5f + i);
      EXPECT_FLOAT_EQ(d[6], 2.5f + i);
      EXPECT_FLOAT_EQ(d[7], 2.f);
      ++k;
   }
}

// kBT_InstancedScaledRotated with a palette: one item of sixteen floats per
// visible digit, four texels, translation and colour, then the first three
// matrix columns; the texture width is a multiple of four.
TEST(REveBoxSet, InstancedRotatedFourTexels)
{
   auto &bs = *new BS("r"); // owned by nobody, as elements in the other tests
   auto pal = Palette();
   bs.SetPalette(pal);
   bs.Reset(BS::kBT_InstancedScaledRotated, kFALSE, 8);
   const int values[] = {10, 0, 60, 90, -5, 30};
   const int n = 6;
   for (int i = 0; i < n; ++i) {
      float m[16];
      for (int e = 0; e < 16; ++e)
         m[e] = 100.f * i + e;
      bs.AddInstanceMat4(m);
      bs.DigitValue(values[i]);
   }
   bs.BuildRenderData();

   auto inst = bs.GetRenderData()->Find("inst");
   ASSERT_NE(inst, nullptr);
   const int nvis = 4; // values 0 and -5 are cut
   EXPECT_EQ(inst->GetItemSize(), 16);
   ASSERT_EQ(inst->Count(), size_t(nvis));
   EXPECT_EQ(inst->GetTexW() % 4, 0);

   const float *t = inst->DataAs<float>();
   int k = 0;
   for (int i = 0; i < n; ++i) {
      if (values[i] <= 0)
         continue;
      const float *d = t + 16 * k;
      const float b = 100.f * i;
      EXPECT_FLOAT_EQ(d[0], b + 12);
      EXPECT_FLOAT_EQ(d[1], b + 13);
      EXPECT_FLOAT_EQ(d[2], b + 14);
      UChar_t c[4] = {0, 0, 0, 0};
      pal->ColorFromValue(values[i], INT_MIN, c);
      EXPECT_EQ(Bits(d[3]), Bits(PackedColour(c[0], c[1], c[2]))) << i;
      for (int e = 0; e < 12; ++e)
         EXPECT_FLOAT_EQ(d[4 + e], b + e) << "digit " << i << " element " << e;
      ++k;
   }
}
