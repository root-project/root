// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The render data of every element class that writes entries, one table row
// per class or per branch of its BuildRenderData(): the core JSON describes
// the binary consistently, and the entries are those the client maker in
// EveElementsRCore.js reads.

#include "gtest/gtest.h"

#include <ROOT/REveBox.hxx>
#include <ROOT/REveBoxSet.hxx>
#include <ROOT/REveCalo.hxx>
#include <ROOT/REveCaloData.hxx>
#include <ROOT/REveGeoPolyShape.hxx>
#include <ROOT/REveGeoShape.hxx>
#include <ROOT/REveGeoTopNode.hxx>
#include <ROOT/REveJetCone.hxx>
#include <ROOT/REveLine.hxx>
#include <ROOT/REveLogo.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REvePointSet.hxx>
#include <ROOT/REveProjectionAxis.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveRGBAPalette.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveSMorph.hxx>
#include <ROOT/REveStraightLineSet.hxx>
#include <ROOT/REveText.hxx>
#include <ROOT/REveTrack.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveTrackSet.hxx>
#include <ROOT/REveUtil.hxx>
#include <ROOT/REveVSDStructs.hxx>

#include "TAxis.h"
#include "TGeoBBox.h"
#include "TGeoManager.h"
#include "TGeoMaterial.h"
#include "TGeoMatrix.h"
#include "TGeoMedium.h"
#include "TGeoTube.h"
#include "TGeoVolume.h"
#include "TSystem.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;
using BS = REX::REveBoxSet;

namespace {

/// The projection of `model` by a new manager of type t. A model in no scene
/// is added to a scene of its own.
REX::REveElement *Projected(REX::REveElement *model, REX::REveProjection::EPType_e t)
{
   if (model->GetElementId() == 0)
      REX::gEve->SpawnNewScene("entries_src")->AddElement(model);
   auto mng = new REX::REveProjectionManager(t);
   return mng->ImportElements(model, REX::gEve->SpawnNewScene("entries_dst"));
}

REX::REvePointSet *Points(int n)
{
   auto ps = new REX::REvePointSet("points");
   for (int i = 0; i < n; ++i)
      ps->SetNextPoint(i, 2 * i, -3 * i);
   return ps;
}

REX::REveBox *Box()
{
   auto b = new REX::REveBox("box");
   const float v[8][3] = {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}, {1, 0, 1}};
   for (int i = 0; i < 8; ++i)
      b->SetVertex(i, v[i][0] + 10, v[i][1] - 5, v[i][2]);
   return b;
}

/// A box set of type bt with three digits, the second hidden: a zero colour
/// with the value as colour, a value cut by the palette otherwise. A single
/// colour set shows all three.
BS *BoxSet(BS::EBoxType_e bt, bool value_is_colour, bool single_colour = false)
{
   auto bs = new BS("boxset");
   if (single_colour) {
      bs->UseSingleColor();
      bs->SetMainColorPtr(new Color_t(kRed));
   } else if (!value_is_colour) {
      auto pal = new REX::REveRGBAPalette(0, 100);
      pal->SetUnderflowAction(REX::REveRGBAPalette::kLA_Cut);
      bs->SetPalette(pal);
   }
   bs->Reset(bt, value_is_colour, 8);
   for (int i = 0; i < 3; ++i) {
      // AddVertices() reads eight vertices, AddInstanceMat4() the first 16.
      float m[24];
      for (int e = 0; e < 24; ++e)
         m[e] = 10.f * i + e;
      switch (bt) {
      case BS::kBT_Vertices: bs->AddVertices(m); break;
      case BS::kBT_Instanced: bs->AddInstance(i, 0, 0); break;
      case BS::kBT_InstancedScaled: bs->AddInstanceScaled(i, 0, 0, 1, 2, 3); break;
      default: bs->AddInstanceMat4(m);
      }
      if (single_colour)
         continue;
      if (value_is_colour)
         bs->DigitColor(UChar_t(i == 1 ? 0 : 100), 0, 0, UChar_t(i == 1 ? 0 : 255));
      else
         bs->DigitValue(i == 1 ? -5 : 50);
   }
   return bs;
}

REX::REveJetCone *Jet()
{
   auto jet = new REX::REveJetCone("jet");
   jet->SetCylinder(250, 300);
   jet->AddEllipticCone(0.5, 1.0, 0.1, 0.2);
   return jet;
}

REX::REveStraightLineSet *LineSet(bool lines, bool markers)
{
   auto ls = new REX::REveStraightLineSet("lines");
   if (lines) {
      ls->AddLine(0, 0, 0, 1, 2, 3);
      ls->AddLine(1, -5, 4, 1, 5, 6);
   }
   if (markers) {
      if (lines)
         ls->AddMarker(1, 0.5f);
      ls->AddMarker(7, 8, 9);
   }
   return ls;
}

REX::REveGeoShape *GeoShape(TGeoShape *shape)
{
   auto gs = new REX::REveGeoShape("geo");
   REX::REveGeoManagerHolder gmgr(REX::REveGeoShape::GetGeoManager());
   gs->SetShape(shape);
   return gs;
}

/// A calorimeter of two slices over three towers, one of them in the end cap;
/// a threshold above every value lists no cells.
REX::REveCalo3D *Calo3D(float threshold = 0)
{
   auto data = new REX::REveCaloDataVec(2);
   data->RefSliceInfo(0).Setup("ECAL", threshold, kBlue);
   data->RefSliceInfo(1).Setup("HCAL", threshold, kRed);
   const float towers[3][6] = {
      {0.0f, 0.5f, 0.0f, 0.5f, 3, 1}, {0.0f, 0.5f, -1.0f, -0.5f, 1, 4}, {2.0f, 2.5f, 1.0f, 1.5f, 5, 0}};
   for (auto &t : towers) {
      data->AddTower(t[0], t[1], t[2], t[3]);
      data->FillSlice(0, t[4]);
      data->FillSlice(1, t[5]);
   }
   const double eta_edges[] = {0, 0.5, 2, 2.5};
   const double phi_edges[] = {-1, -0.5, 0, 0.5, 1, 1.5};
   data->SetEtaBins(std::make_unique<TAxis>(3, eta_edges));
   data->SetPhiBins(std::make_unique<TAxis>(5, phi_edges));
   data->DataChanged();

   auto scene = REX::gEve->SpawnNewScene("entries_calo");
   scene->AddElement(data);
   auto calo = new REX::REveCalo3D(data, "calo3d");
   calo->SetBarrelRadius(100);
   calo->SetEndCapPos(200);
   scene->AddElement(calo);
   return calo;
}

REX::REveProjectionAxis *Axis()
{
   REX::REveProjectionManager *mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi);
   auto ps = Points(2);
   REX::gEve->SpawnNewScene("entries_axis_src")->AddElement(ps);
   auto dst = REX::gEve->SpawnNewScene("entries_axis_dst");
   mng->ImportElements(ps, dst);
   auto axis = new REX::REveProjectionAxis(mng);
   dst->AddElement(axis);
   axis->UpdateTicks();
   return axis;
}

/// The top node of a small geometry, TOP holding TRK_1, which holds two red
/// boxes and a blue tube, shown down to `vis_level`.
REX::REveGeoTopNodeViz *TopNode(int vis_level)
{
   const std::string fname =
      std::string(gSystem->TempDirectory()) + "/eve7_entries_" + std::to_string(gSystem->GetPid()) + ".root";
   {
      auto gm = new TGeoManager("small", "small geometry");
      auto med = new TGeoMedium("vacuum", 1, new TGeoMaterial("vacuum", 0, 0, 0));
      auto top = gm->MakeBox("TOP", med, 100, 100, 100);
      gm->SetTopVolume(top);
      auto trk = gm->MakeBox("TRK", med, 50, 50, 50);
      auto a = gm->MakeBox("A", med, 10, 10, 10);
      a->SetLineColor(kRed);
      auto b = gm->MakeTube("B", med, 0, 5, 20);
      b->SetLineColor(kBlue);
      trk->AddNode(a, 1, new TGeoTranslation(-20, 0, 0));
      trk->AddNode(a, 2, new TGeoTranslation(20, 0, 0));
      trk->AddNode(b, 1);
      top->AddNode(trk, 1);
      gm->CloseGeometry();
      gm->Export(fname.c_str());
      delete gm;
   }
   auto data = new REX::REveGeoTopNodeData(fname.c_str());
   std::remove(fname.c_str());
   data->InitPath("/TRK_1");
   data->RefDescription().SetVisLevel(vis_level);
   auto viz = new REX::REveGeoTopNodeViz();
   viz->SetGeoData(data);
   return viz;
}

REX::REveLine *Line(int n)
{
   auto line = new REX::REveLine("line");
   for (int i = 0; i < n; ++i)
      line->SetNextPoint(i, i * i, -i);
   return line;
}

/// A positive track from (5, -10, 0) going up through y = 0 in 3.8 T.
REX::REveTrack *Track()
{
   auto prop = new REX::REveTrackPropagator("prop");
   prop->SetMagFieldObj(new REX::REveMagFieldConst(0, 0, 3.8));
   prop->SetMaxR(120);
   prop->SetMaxZ(300);
   REX::REveRecTrackD rt;
   rt.fSign = 1;
   rt.fV = {5, -10, 0};
   rt.fP = {0.0, 2.0, 1.0};
   auto track = new REX::REveTrack(&rt, prop);
   track->MakeTrack();
   return track;
}

/// A track set with one polyline of three points, or none.
REX::REveTrackSet *TrackSet(bool polyline)
{
   auto ts = new REX::REveTrackSet("track_set");
   if (polyline)
      ts->AddPolyline({{0, 0, 0}, {1, 0, 0}, {2, 1, 0}});
   return ts;
}

/// An entry that the client maker reads: its tag, type, item size and, when
/// the maker reads it as a texture, the texture format.
struct Tag {
   std::string fTag, fType;
   int fItemSize;
   std::string fTex;

   Tag(const char *tag, const char *type, int item_size, const char *tex = "")
      : fTag(tag), fType(type), fItemSize(item_size), fTex(tex)
   {
   }
};

struct Case {
   const char *fName;
   std::function<REX::REveElement *()> fMake;
   const char *fRnrFunc;   ///< nullptr: the element has no render data
   std::vector<Tag> fTags; ///< every entry the core JSON describes
};

int TypeSize(const std::string &t)
{
   static const std::map<std::string, int> sizes = {{"f32", 4}, {"u32", 4}, {"i32", 4}, {"u16", 2},
                                                    {"i16", 2}, {"u8", 1},  {"i8", 1}};
   auto i = sizes.find(t);
   return i == sizes.end() ? 0 : i->second;
}

int TexelSize(const std::string &f)
{
   static const std::map<std::string, int> sizes = {{"rgba32f", 16}, {"rgba32i", 16}, {"rgba16f", 8}, {"r32f", 4},
                                                    {"r32ui", 4},    {"rgba8", 4},    {"r8", 1}};
   auto i = sizes.find(f);
   return i == sizes.end() ? 0 : i->second;
}

std::vector<Case> Cases()
{
   using P = REX::REveProjection;
   // clang-format off
   return {
      {"REvePointSet", [] { return Points(5); }, "makeHit", {{"pts", "f32", 4, "rgba32f"}}},
      {"REvePointSet, empty", [] { return Points(0); }, nullptr, {}},
      {"REvePointSetProjected", [] { return Projected(Points(5), P::kPT_RhoZ); }, "makeHit",
       {{"pts", "f32", 4, "rgba32f"}}},
      {"REveBox", [] { return Box(); }, "makeBox", {{"pos", "f32", 3}}},
      {"REveBoxProjected", [] { return Projected(Box(), P::kPT_RhoZ); }, "makeBoxProjected", {{"pos", "f32", 3}}},
      {"REveBoxSet, vertices, palette", [] { return BoxSet(BS::kBT_Vertices, false); }, "makeBoxSet",
       {{"pos", "f32", 3}, {"col", "u8", 4}}},
      {"REveBoxSet, vertices, value is colour", [] { return BoxSet(BS::kBT_Vertices, true); }, "makeBoxSet",
       {{"pos", "f32", 3}, {"col", "u8", 4}}},
      {"REveBoxSet, vertices, single colour", [] { return BoxSet(BS::kBT_Vertices, false, true); }, "makeBoxSet",
       {{"pos", "f32", 3}}},
      {"REveBoxSet, instanced", [] { return BoxSet(BS::kBT_Instanced, false, true); }, "makeBoxSet",
       {{"inst", "f32", 4, "rgba32f"}}},
      {"REveBoxSet, instanced scaled", [] { return BoxSet(BS::kBT_InstancedScaled, true); }, "makeBoxSet",
       {{"inst", "f32", 8, "rgba32f"}}},
      {"REveBoxSet, instanced rotated", [] { return BoxSet(BS::kBT_InstancedScaledRotated, false); }, "makeBoxSet",
       {{"inst", "f32", 16, "rgba32f"}}},
      {"REveBoxSet, all hidden",
       [] {
          auto bs = new BS("hidden");
          bs->Reset(BS::kBT_InstancedScaled, kTRUE, 8);
          bs->AddInstanceScaled(0, 0, 0, 1, 1, 1);
          bs->DigitColor(0, 0, 0, 0);
          return bs;
       },
       "makeBoxSet", {}},
      {"REveBoxSet, empty",
       [] {
          auto bs = new BS("empty");
          bs->Reset(BS::kBT_Vertices, kFALSE, 8);
          return bs;
       },
       nullptr, {}},
      {"REveJetCone", [] { return Jet(); }, "makeJet", {{"pos", "f32", 3}}},
      {"REveJetConeProjected, RPhi", [] { return Projected(Jet(), P::kPT_RPhi); }, "makeJetProjected",
       {{"pos", "f32", 3}}},
      {"REveJetConeProjected, XZ", [] { return Projected(Jet(), P::kPT_XZ); }, "makeJet", {{"pos", "f32", 3}}},
      {"REveStraightLineSet", [] { return LineSet(true, true); }, "makeStraightLineSet",
       {{"pos", "f32", 3}, {"mrk", "f32", 4, "rgba32f"}, {"mline", "i32", 1}}},
      {"REveStraightLineSet, lines only", [] { return LineSet(true, false); }, "makeStraightLineSet",
       {{"pos", "f32", 3}}},
      {"REveStraightLineSet, markers only", [] { return LineSet(false, true); }, "makeStraightLineSet",
       {{"mrk", "f32", 4, "rgba32f"}, {"mline", "i32", 1}}},
      {"REveStraightLineSet, empty", [] { return LineSet(false, false); }, nullptr, {}},
      {"REveStraightLineSetProjected", [] { return Projected(LineSet(true, true), P::kPT_RhoZ); },
       "makeStraightLineSet", {{"pos", "f32", 3}, {"mrk", "f32", 4, "rgba32f"}, {"mline", "i32", 1}}},
      {"REveGeoShape", [] { return GeoShape(new TGeoBBox(5, 6, 7)); }, "makeEveGeoShape",
       {{"pos", "f32", 3}, {"idx", "u32", 3}}},
      {"REvePolygonSetProjected", [] { return Projected(GeoShape(new TGeoTube(20, 30, 40)), P::kPT_RhoZ); },
       "makePolygonSetProjected", {{"pos", "f32", 3}, {"idx", "u32", 3}, {"outline", "u32", 1}}},
      {"REveCalo3D", [] { return Calo3D(); }, "makeCalo3D",
       {{"pos", "f32", 3}, {"cell", "i32", 2}, {"val", "f32", 1}}},
      {"REveCalo3D, no cells", [] { return Calo3D(10); }, "makeCalo3D", {}},
      {"REveCalo2D, RPhi", [] { return Projected(Calo3D(), P::kPT_RPhi); }, "makeCalo2D",
       {{"pos", "f32", 3}, {"bin", "i32", 2}, {"val", "f32", 1}}},
      {"REveCalo2D, RhoZ", [] { return Projected(Calo3D(), P::kPT_RhoZ); }, "makeCalo2D",
       {{"pos", "f32", 3}, {"bin", "i32", 2}, {"val", "f32", 1}}},
      {"REveText", [] { return new REX::REveText("text"); }, "makeZText", {}},
      {"REveLogo", [] { return new REX::REveLogo("logo.png", "logo"); }, "makeLogo", {}},
      {"REveSMorph", [] { return new REX::REveSMorph("morph"); }, "makeSMorph", {}},
      {"REveProjectionAxis", [] { return Axis(); }, "makeProjectionAxis", {}},
      {"REveGeoTopNodeViz", [] { return TopNode(2); }, "makeGeoTopNode", {{"col", "u8", 4}}},
      {"REveGeoTopNodeViz, no nodes", [] { return TopNode(0); }, "makeGeoTopNode", {}},
      {"REveLine", [] { return Line(4); }, "makeTrack", {{"pts", "f32", 4, "rgba32f"}, {"tbl", "i32", 4, "rgba32i"}}},
      {"REveLine, empty", [] { return Line(0); }, nullptr, {}},
      {"REveTrack", [] { return Track(); }, "makeTrack", {{"pts", "f32", 4, "rgba32f"}, {"tbl", "i32", 4, "rgba32i"}}},
      {"REveTrackProjected", [] { return Projected(Track(), P::kPT_RhoZ); }, "makeTrack",
       {{"pts", "f32", 4, "rgba32f"}, {"tbl", "i32", 4, "rgba32i"}}},
      {"REveTrackSet", [] { return TrackSet(true); }, "makeTrackSet",
       {{"pts", "f32", 4, "rgba32f"}, {"tbl", "i32", 4, "rgba32i"}}},
      {"REveTrackSet, empty", [] { return TrackSet(false); }, nullptr, {}},
   };
   // clang-format on
}

} // namespace

// For each element: the core JSON's render data names the maker and describes
// exactly the listed entries, of the listed type, item size and texture
// format. Each entry is count x item size elements, or a texture of whole
// texel rows that holds them; the entries are 16-byte aligned, in the block
// and apart; the bytes at their offsets are the entries'; the block's size is
// the binary size WriteCoreJson() returns. Without render data the element
// writes no bytes.
TEST(REveRenderData, EntriesOfEveryClass)
{
   REX::REveManager::Create();

   for (auto &c : Cases()) {
      SCOPED_TRACE(c.fName);
      REX::REveElement *el = c.fMake();
      ASSERT_NE(el, nullptr);

      REX::REveJson rj;
      const Int_t bin = el->WriteCoreJson(rj, 0);
      auto j = nlohmann::json::parse(rj.dump());
      if (!c.fRnrFunc) {
         EXPECT_EQ(bin, 0);
         EXPECT_EQ(el->GetRenderData(), nullptr);
         EXPECT_FALSE(j.contains("render_data"));
         continue;
      }

      const RD *rd = el->GetRenderData();
      ASSERT_NE(rd, nullptr);
      ASSERT_TRUE(j.contains("render_data"));
      auto &jrd = j["render_data"];
      EXPECT_EQ(jrd["rnr_func"], std::string(c.fRnrFunc));
      EXPECT_EQ(jrd["size"], bin);
      EXPECT_EQ(bin, rd->GetBinarySize());

      std::set<std::string> tags, want;
      for (auto &e : rd->RefEntries())
         EXPECT_TRUE(tags.insert(e.Tag()).second) << "a second entry " << e.Tag();
      tags.clear();
      for (auto &[tag, e] : jrd["entries"].items())
         tags.insert(tag);
      for (auto &t : c.fTags)
         want.insert(t.fTag);
      EXPECT_EQ(tags, want);

      std::vector<char> buf(bin);
      EXPECT_EQ(rd->Write(buf.data(), bin), bin);

      // (offset, aligned end) of each entry, to check that they are apart.
      std::vector<std::pair<int, int>> spans;
      int total = 0;
      for (auto &t : c.fTags) {
         SCOPED_TRACE(t.fTag);
         if (!jrd["entries"].contains(t.fTag))
            continue;
         auto &e = jrd["entries"][t.fTag];
         EXPECT_EQ(e["type"], t.fType);
         EXPECT_EQ(e["item_size"], t.fItemSize);
         EXPECT_EQ(e.contains("tex"), !t.fTex.empty());

         const int count = e["count"], bytes = e["bytes"], offset = e["offset"];
         const int data_bytes = count * t.fItemSize * TypeSize(t.fType);
         EXPECT_GT(count, 0);
         if (t.fTex.empty()) {
            EXPECT_EQ(bytes, data_bytes);
         } else {
            EXPECT_EQ(e["tex"]["format"], t.fTex);
            const int w = e["tex"]["w"], h = e["tex"]["h"], texel = TexelSize(t.fTex);
            EXPECT_EQ(bytes, w * h * texel);
            EXPECT_LE(data_bytes, bytes);
            // An item's texels are in one row.
            const int texels_per_item = t.fItemSize * TypeSize(t.fType) / texel;
            ASSERT_GT(texels_per_item, 0);
            EXPECT_EQ(w % texels_per_item, 0);
         }
         if (e.contains("ranges")) {
            for (auto &r : e["ranges"])
               EXPECT_LE(r[0].get<int>() + r[1].get<int>(), count);
         }

         EXPECT_EQ(offset % RD::kAlign, 0);
         ASSERT_LE(offset + bytes, bin);
         auto entry = rd->Find(t.fTag);
         ASSERT_NE(entry, nullptr);
         ASSERT_EQ(entry->Bytes(), size_t(bytes));
         EXPECT_EQ(std::memcmp(buf.data() + offset, entry->RawData(), bytes), 0);
         spans.emplace_back(offset, offset + (int)RD::Aligned(bytes));
         total += RD::Aligned(bytes);
      }
      std::sort(spans.begin(), spans.end());
      for (size_t k = 1; k < spans.size(); ++k)
         EXPECT_LE(spans[k - 1].second, spans[k].first);
      EXPECT_EQ(total, bin);
   }
}

// The top node's `col` holds the RGBA of each node's volume line colour, in
// the order of the node arrays of the core JSON: A_1 and A_2 share the red
// box, B_1 has the blue tube. The client reorders the bytes for its shader.
TEST(REveGeoTopNodeViz, NodeColours)
{
   REX::REveManager::Create();
   auto viz = TopNode(2);

   REX::REveJson rj;
   viz->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   std::vector<int> sid = j["nodeShapeIds"];
   ASSERT_EQ(sid.size(), 3u);
   EXPECT_EQ(sid[0], sid[1]);
   EXPECT_NE(sid[0], sid[2]);

   auto col = viz->GetRenderData()->Find("col");
   ASSERT_NE(col, nullptr);
   ASSERT_EQ(col->Count(), 3u);
   UChar_t red[4], blue[4];
   REX::REveUtil::ColorFromIdx(kRed, red);
   REX::REveUtil::ColorFromIdx(kBlue, blue);
   const UChar_t *c = col->DataAs<UChar_t>();
   for (int k = 0; k < 4; ++k) {
      EXPECT_EQ(c[k], red[k]) << k;
      EXPECT_EQ(c[4 + k], red[k]) << k;
      EXPECT_EQ(c[8 + k], blue[k]) << k;
   }
}
