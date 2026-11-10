// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REveRenderData: tagged entries, their layout in the binary block, their
// description in JSON, the compatibility layer, and the kCBRenderEntries
// update through a scene.

#include "gtest/gtest.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveClient.hxx>
#include <ROOT/REveRenderData.hxx>

#include <nlohmann/json.hpp>

#include <cstring>
#include <memory>
#include <vector>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

namespace {

/// A scene accepts changes only while it has a subscriber; this one is
/// subscribed under a connection id the web window does not have.
REX::REveScene *NewScene(const char *name)
{
   auto eve = REX::REveManager::Create();
   auto s = eve->SpawnNewScene(name);
   auto win = eve->GetWebWindow();
   s->AddSubscriber(std::make_unique<REX::REveClient>(999998u, win));
   return s;
}

template <typename T>
T At(const std::vector<char> &buf, size_t byte_off)
{
   T v;
   std::memcpy(&v, buf.data() + byte_off, sizeof(T));
   return v;
}

/// An element with two texture entries in the layout of the track set: `pts`,
/// f32 x 4, three texels per point, and `tbl`, i32 x 4, whose first texel
/// holds the number of strokes and whose stroke texels hold a colour.
class EntryElement : public REX::REveElement {
public:
   int fNPoints{5};
   int fNStrokes{3};
   int fColour{0x112233ff};
   float fBBoxHalf{1};

   EntryElement() : REX::REveElement("entries") {}

   void BuildRenderData() override
   {
      fRenderData = std::make_unique<RD>("makeEntryTest");

      auto &pts = fRenderData->NewEntry("pts", RD::EType::kF32, 4);
      auto p = pts.Alloc<float>(3 * fNPoints);
      for (size_t i = 0; i < p.size(); ++i)
         p[i] = i;
      pts.AsTexture(RD::ETexFormat::kRGBA32F, 3);

      auto &tbl = fRenderData->NewEntry("tbl", RD::EType::kI32, 4);
      auto t = tbl.Alloc<Int_t>(1 + fNStrokes);
      t[0] = fNStrokes;
      for (int k = 0; k < fNStrokes; ++k)
         t[4 * (1 + k) + 2] = fColour;
      tbl.AsTexture(RD::ETexFormat::kRGBA32I);
   }

   void ComputeBBox() override { BBoxZero(fBBoxHalf); }
};

} // namespace

// Typed entries: counts, bytes, 16-byte offsets in the JSON, the bytes at
// those offsets, zero padding.
TEST(REveRenderData, Entries)
{
   RD rd("makeTest");
   auto &pos = rd.NewEntry("pos", RD::EType::kF32, 3);
   pos.Push(REX::REveVectorF(1, 2, 3)).Push(4.f, 5.f, 6.f).Push(7.f, 8.f, 9.f);
   auto &col = rd.NewEntry("col", RD::EType::kU8, 4);
   col.PushRGBA(10, 20, 30).PushRGBA(40, 50, 60, 70);
   auto &idx = rd.NewEntry("idx", RD::EType::kU16).Role(RD::ERole::kIndex).Prim(RD::EPrim::kTriangles);
   idx.Push(UShort_t(0), UShort_t(1), UShort_t(2));

   EXPECT_EQ(pos.Count(), 3u);
   EXPECT_EQ(pos.Bytes(), 36u);
   EXPECT_EQ(pos.AlignedBytes(), 48u);
   EXPECT_EQ(col.Count(), 2u);
   EXPECT_EQ(col.Bytes(), 8u);
   EXPECT_EQ(idx.Count(), 3u);
   EXPECT_EQ(idx.Bytes(), 6u);
   EXPECT_EQ(rd.GetBinarySize(), 48 + 16 + 16);
   EXPECT_EQ(rd.Find("col"), &col);
   EXPECT_EQ(rd.Find("nope"), nullptr);

   nlohmann::json j;
   rd.WriteJson(j);
   EXPECT_EQ(j["size"], 80);
   auto &e = j["entries"];
   ASSERT_EQ(e.size(), 3u);
   EXPECT_EQ(e["pos"],
             nlohmann::json(
                {{"role", "vertex"}, {"type", "f32"}, {"item_size", 3}, {"count", 3}, {"offset", 0}, {"bytes", 36}}));
   EXPECT_EQ(e["col"]["type"], "u8");
   EXPECT_EQ(e["col"]["item_size"], 4);
   EXPECT_EQ(e["col"]["offset"], 48);
   EXPECT_EQ(e["idx"]["role"], "index");
   EXPECT_EQ(e["idx"]["type"], "u16");
   EXPECT_EQ(e["idx"]["prim"], "triangles");
   EXPECT_EQ(e["idx"]["offset"], 64);
   EXPECT_EQ(e["idx"]["bytes"], 6);
   for (auto &[tag, en] : e.items())
      EXPECT_EQ(en["offset"].get<int>() % RD::kAlign, 0) << tag;

   std::vector<char> buf(80, char(0xab));
   EXPECT_EQ(rd.Write(buf.data(), buf.size()), 80);
   EXPECT_FLOAT_EQ(At<float>(buf, 0), 1.f);
   EXPECT_FLOAT_EQ(At<float>(buf, 32), 9.f);
   for (int i = 36; i < 48; ++i)
      EXPECT_EQ(buf[i], 0) << i;
   EXPECT_EQ(At<UChar_t>(buf, 48 + 4 + 3), 70);
   EXPECT_EQ(At<UChar_t>(buf, 48 + 3), 255);
   EXPECT_EQ(At<UShort_t>(buf, 64 + 4), 2);
   for (int i = 70; i < 80; ++i)
      EXPECT_EQ(buf[i], 0) << i;

   // Too small a buffer is refused.
   EXPECT_THROW(rd.Write(buf.data(), 79), REX::REveException);
}

// A push of another type than the entry's is refused, as is a second entry
// of the same tag.
TEST(REveRenderData, TypeChecks)
{
   RD rd("makeTest");
   auto &f = rd.NewEntry("f", RD::EType::kF32, 1);
   EXPECT_THROW(f.Push(1), REX::REveException);
   EXPECT_THROW(f.Alloc<Int_t>(2), REX::REveException);
   EXPECT_NO_THROW(f.Push(1.f));
   EXPECT_THROW(rd.NewEntry("f", RD::EType::kU8, 1), REX::REveException);

   auto &i = rd.NewEntry("i", RD::EType::kI32, 4);
   EXPECT_THROW(i.AsTexture(RD::ETexFormat::kRGBA32F), REX::REveException);
   i.Push(1, 2, 3); // not a whole item
   nlohmann::json j;
   EXPECT_THROW(rd.WriteJson(j), REX::REveException);
}

// AsTexture() sizes the texture as CalcTextureSize() does, the width a
// multiple of the texels per item, and pads the data with zeros.
TEST(REveRenderData, TextureShape)
{
   RD rd("makeTest");
   auto &mat = rd.NewEntry("mat", RD::EType::kF32, 16);
   auto m = mat.Alloc<float>(1000);
   ASSERT_EQ(m.size(), 16000u);
   for (auto &v : m)
      v = 1.f;
   mat.AsTexture(RD::ETexFormat::kRGBA32F, 4);

   int w, h;
   RD::CalcTextureSize(4000, 4, w, h);
   EXPECT_EQ(mat.GetTexW(), w);
   EXPECT_EQ(mat.GetTexH(), h);
   EXPECT_GE(w * h, 4000);
   EXPECT_EQ(w % 4, 0);
   EXPECT_EQ(mat.Bytes(), size_t(w * h * 16));
   EXPECT_EQ(mat.Count(), 1000u);
   EXPECT_EQ(mat.GetRole(), RD::ERole::kInstance);

   nlohmann::json j;
   rd.WriteJson(j);
   auto &e = j["entries"]["mat"];
   EXPECT_EQ(e["role"], "instance");
   EXPECT_EQ(e["count"], 1000);
   EXPECT_EQ(e["bytes"], w * h * 16);
   EXPECT_EQ(e["tex"], nlohmann::json({{"w", w}, {"h", h}, {"format", "rgba32f"}}));

   std::vector<char> buf(rd.GetBinarySize());
   rd.Write(buf.data(), buf.size());
   EXPECT_FLOAT_EQ(At<float>(buf, 4 * 15999), 1.f);
   for (size_t o = 4 * 16000; o < buf.size(); o += 4)
      EXPECT_FLOAT_EQ(At<float>(buf, o), 0.f) << o;
}

// An i32 x 4 entry held in an rgba32i texture, the track set's table.
TEST(REveRenderData, IntTexture)
{
   RD rd("makeTest");
   auto &tbl = rd.NewEntry("tbl", RD::EType::kI32, 4);
   auto t = tbl.Alloc<Int_t>(7);
   for (size_t i = 0; i < t.size(); ++i)
      t[i] = -int(i);
   tbl.AsTexture(RD::ETexFormat::kRGBA32I);
   EXPECT_THROW(tbl.Push(1), REX::REveException);

   int w, h;
   RD::CalcTextureSize(7, 1, w, h);
   EXPECT_EQ(tbl.GetTexW(), w);
   EXPECT_EQ(tbl.GetTexH(), h);
   EXPECT_EQ(tbl.Bytes(), size_t(w * h * 16));
   EXPECT_EQ(tbl.Count(), 7u);

   nlohmann::json j;
   rd.WriteJson(j);
   auto &e = j["entries"]["tbl"];
   EXPECT_EQ(e["type"], "i32");
   EXPECT_EQ(e["item_size"], 4);
   EXPECT_EQ(e["tex"]["format"], "rgba32i");

   std::vector<char> buf(rd.GetBinarySize());
   rd.Write(buf.data(), buf.size());
   EXPECT_EQ(At<Int_t>(buf, 4 * 27), -27);
   EXPECT_EQ(At<Int_t>(buf, 4 * 28), 0);
}

// The compatibility layer: PushV / PushN / PushI fill pos, nrm and idx.
TEST(REveRenderData, Compatibility)
{
   RD rd("makeTest", 9, 0, 3);
   rd.PushV(0, 1, 2);
   rd.PushV(REX::REveVectorF(3, 4, 5));
   float v[3] = {6, 7, 8};
   rd.PushV(v, 3);
   rd.PushN(0, 0, 1);
   rd.PushI(1, 2, 3);
   std::vector<UInt_t> more{4, 5};
   rd.PushI(more);

   EXPECT_EQ(rd.SizeV(), 9);
   EXPECT_EQ(rd.SizeN(), 3);
   EXPECT_EQ(rd.SizeI(), 5);
   ASSERT_NE(rd.Find("pos"), nullptr);
   EXPECT_EQ(rd.Find("pos")->Count(), 3u);
   EXPECT_EQ(rd.Find("pos")->GetItemSize(), 3);
   EXPECT_EQ(rd.Find("idx")->GetType(), RD::EType::kU32);

   nlohmann::json j;
   rd.WriteJson(j);
   auto &e = j["entries"];
   EXPECT_EQ(e["pos"]["count"], 3);
   EXPECT_EQ(e["pos"]["offset"], 0);
   EXPECT_EQ(e["idx"]["role"], "index");
   EXPECT_EQ(e["idx"]["count"], 5);
   EXPECT_EQ(e["nrm"]["count"], 1);
   // Reserve() created pos and idx before nrm.
   EXPECT_EQ(e["idx"]["offset"], 48);
   EXPECT_EQ(e["nrm"]["offset"], 48 + 32);

   std::vector<char> buf(rd.GetBinarySize());
   rd.Write(buf.data(), buf.size());
   EXPECT_FLOAT_EQ(At<float>(buf, 0), 0.f);
   EXPECT_FLOAT_EQ(At<float>(buf, 4 * 8), 8.f);
   EXPECT_EQ(At<UInt_t>(buf, 48 + 4 * 4), 5u);
   EXPECT_FLOAT_EQ(At<float>(buf, 80 + 8), 1.f);

   // Four floats per point, as REvePointSet packs them, and a resize: pos
   // counts single floats when the size is not a multiple of three.
   RD hits("makeHit");
   for (int i = 0; i < 2; ++i) {
      hits.PushV(&v[0], 3);
      hits.PushV(0);
   }
   hits.ResizeV(16);
   nlohmann::json jh;
   hits.WriteJson(jh);
   EXPECT_EQ(jh["entries"]["pos"]["item_size"], 1);
   EXPECT_EQ(jh["entries"]["pos"]["count"], 16);
   EXPECT_EQ(hits.SizeV(), 16);
   // Entries that Reserve() made and nothing filled are left out.
   RD reserved("makeTest", 3, 3, 3);
   reserved.PushV(1, 2, 3);
   nlohmann::json jr;
   reserved.WriteJson(jr);
   EXPECT_EQ(jr["entries"].size(), 1u);
   EXPECT_EQ(reserved.GetBinarySize(), 16);
}

// The tagged variants describe and write the named entries only, packed from
// offset zero.
TEST(REveRenderData, TaggedDelta)
{
   REX::REveManager::Create();
   auto el = new EntryElement;
   el->BuildRenderData();
   const RD &rd = *el->GetRenderData();
   const RD::Entry &tbl = *rd.Find("tbl");

   nlohmann::json j;
   rd.WriteJson(j, {"tbl"});
   ASSERT_EQ(j["entries"].size(), 1u);
   EXPECT_EQ(j["entries"]["tbl"]["offset"], 0);
   EXPECT_EQ(j["size"], tbl.AlignedBytes());
   EXPECT_EQ(rd.GetBinarySize({"tbl"}), (int)tbl.AlignedBytes());

   std::vector<char> buf(rd.GetBinarySize({"tbl"}));
   EXPECT_EQ(rd.Write(buf.data(), buf.size(), {"tbl"}), (int)buf.size());
   EXPECT_EQ(std::memcmp(buf.data(), tbl.RawData(), tbl.Bytes()), 0);
   EXPECT_EQ(At<Int_t>(buf, 0), 3);

   nlohmann::json jnone;
   rd.WriteJson(jnone, {"nope"});
   EXPECT_TRUE(jnone["entries"].empty());
   EXPECT_EQ(jnone["size"], 0);

   delete el;
}

// kCBRenderEntries through a scene: the change carries the stamped entry
// only, in this message's blob; a change of shape becomes a full update.
TEST(REveRenderData, SceneRenderEntries)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("rd_entries");
   auto el = new EntryElement;
   s->AddElement(el);
   s->StreamElements(); // as for a new client; builds the render data

   // The full stream describes both entries, 16-byte aligned.
   {
      auto j = nlohmann::json::parse(s->GetOutputJson());
      auto &rd = j[2]["render_data"];
      EXPECT_EQ(rd["entries"].size(), 2u);
      EXPECT_EQ(rd["rnr_offset"].get<int>() % RD::kAlign, 0);
      EXPECT_EQ(rd["size"], el->GetRenderData()->GetBinarySize());
   }

   // A stamp outside a change is not recorded.
   el->StampRenderEntry("tbl");
   EXPECT_EQ(el->GetChangeBits(), 0);
   EXPECT_TRUE(el->GetChangedEntryTags().empty());

   eve->BeginChange();
   el->fColour = 0x445566ff;
   el->StampRenderEntry("tbl");
   EXPECT_EQ(el->GetChangeBits(), REX::REveElement::kCBRenderEntries);
   EXPECT_EQ(el->GetChangedEntryTags(), std::set<std::string>({"tbl"}));
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   std::vector<char> bin = s->GetOutputBinary();
   eve->EndChange();
   EXPECT_TRUE(el->GetChangedEntryTags().empty());

   ASSERT_EQ(j["arr"].size(), 1u);
   auto &e = j["arr"][0];
   EXPECT_EQ(e["changeBit"], REX::REveElement::kCBRenderEntries);
   ASSERT_TRUE(e.contains("render_data"));
   auto &rd = e["render_data"];
   EXPECT_EQ(rd["rnr_func"], "makeEntryTest");
   EXPECT_EQ(rd["rnr_offset"], 0);
   ASSERT_EQ(rd["entries"].size(), 1u);
   ASSERT_TRUE(rd["entries"].contains("tbl"));
   EXPECT_EQ(rd["entries"]["tbl"]["offset"], 0);
   const size_t tbl_bytes = el->GetRenderData()->Find("tbl")->AlignedBytes();
   EXPECT_EQ(rd["size"], tbl_bytes);
   EXPECT_EQ(j["header"]["fTotalBinarySize"], tbl_bytes);
   ASSERT_EQ(bin.size(), tbl_bytes);
   EXPECT_EQ(At<Int_t>(bin, 0), 3);
   EXPECT_EQ(At<Int_t>(bin, 4 * (4 + 2)), 0x445566ff);
   EXPECT_FALSE(e.contains("bbox"));

   // More strokes change the shape of tbl: the change goes out as kCBObjProps,
   // with the bounding box computed anew.
   eve->BeginChange();
   el->fNStrokes = 40;
   el->fBBoxHalf = 2;
   el->StampRenderEntry("tbl");
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j2 = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();
   ASSERT_EQ(j2["arr"].size(), 1u);
   auto &e2 = j2["arr"][0];
   EXPECT_TRUE(e2["changeBit"].get<int>() & REX::REveElement::kCBObjProps);
   EXPECT_EQ(e2["render_data"]["entries"].size(), 2u);
   EXPECT_EQ(j2["header"]["fTotalBinarySize"], el->GetRenderData()->GetBinarySize());
   EXPECT_EQ(e2["bbox"], nlohmann::json({-2, -2, -2, 2, 2, 2}));

   // kCBObjProps wins when both are stamped.
   eve->BeginChange();
   el->StampRenderEntry("tbl");
   el->StampObjProps();
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j3 = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();
   EXPECT_EQ(j3["arr"][0]["render_data"]["entries"].size(), 2u);
}

// A count change that keeps the texture and its bytes is a change of shape:
// tbl holds 1 + 3 texels in a 2 x 2 texture, then 1 + 2 in the same one.
TEST(REveRenderData, SceneRenderEntriesCount)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("rd_entries_count");
   auto el = new EntryElement;
   s->AddElement(el);
   s->StreamElements();
   const RD::Entry &tbl = *el->GetRenderData()->Find("tbl");
   const size_t bytes = tbl.Bytes();
   const int w = tbl.GetTexW(), h = tbl.GetTexH();
   EXPECT_EQ(tbl.Count(), 4u);

   eve->BeginChange();
   el->fNStrokes = 2;
   el->StampRenderEntry("tbl");
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();

   const RD::Entry &tbl2 = *el->GetRenderData()->Find("tbl");
   EXPECT_EQ(tbl2.Bytes(), bytes);
   EXPECT_EQ(tbl2.GetTexW(), w);
   EXPECT_EQ(tbl2.GetTexH(), h);
   ASSERT_EQ(j["arr"].size(), 1u);
   auto &e = j["arr"][0];
   EXPECT_TRUE(e["changeBit"].get<int>() & REX::REveElement::kCBObjProps);
   EXPECT_EQ(e["render_data"]["entries"].size(), 2u);
   EXPECT_EQ(e["render_data"]["entries"]["tbl"]["count"], 3);
}

// A stamped tag that names no entry sends render data without entries and
// no bytes.
TEST(REveRenderData, SceneRenderEntriesUnknownTag)
{
   auto eve = REX::REveManager::Create();
   auto s = NewScene("rd_entries_unknown");
   auto el = new EntryElement;
   s->AddElement(el);
   s->StreamElements();

   eve->BeginChange();
   el->StampRenderEntry("nope");
   s->EndAcceptingChanges();
   s->StreamRepresentationChanges();
   auto j = nlohmann::json::parse(s->GetOutputJson());
   eve->EndChange();

   ASSERT_EQ(j["arr"].size(), 1u);
   auto &e = j["arr"][0];
   EXPECT_EQ(e["changeBit"], REX::REveElement::kCBRenderEntries);
   ASSERT_TRUE(e.contains("render_data"));
   EXPECT_TRUE(e["render_data"]["entries"].empty());
   EXPECT_EQ(e["render_data"]["size"], 0);
   EXPECT_EQ(j["header"]["fTotalBinarySize"], 0);
   EXPECT_TRUE(s->GetOutputBinary().empty());
}
