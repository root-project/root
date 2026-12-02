/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The cells of REveCalo3D and the quads of REveCalo2D in their render data.

#include "gtest/gtest.h"

#include <ROOT/REveCalo.hxx>
#include <ROOT/REveCaloData.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveScene.hxx>

#include "TAxis.h"
#include "TMath.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

namespace {

const float kR = 100; ///< barrel radius
const float kZ = 200; ///< end-cap position, the transition at eta 1.44

/// One tower of the test data: its eta and phi range and the ECAL and HCAL
/// values. The towers sit on the axis bins, so every cell lies in one bin
/// whole and the 2D sums carry no fractions.
struct Tower {
   float fEtaMin, fEtaMax, fPhiMin, fPhiMax;
   float fVal[2];
};

const std::vector<Tower> kTowers = {
   {0.0f, 0.5f, 0.0f, 0.5f, {3, 1}},   // barrel, upper half in RhoZ
   {0.5f, 1.0f, 0.0f, 0.5f, {2, 0}},   // barrel, ECAL only
   {0.0f, 0.5f, -1.0f, -0.5f, {1, 4}}, // barrel, lower half in RhoZ
   {2.0f, 2.5f, 1.0f, 1.5f, {5, 2}},   // end cap
};

/// Two slices, ECAL in blue and HCAL in red, over kTowers, with eta bins
/// [0, 0.5, 1, 2, 2.5] and phi bins [-1, -0.5, 0, 0.5, 1, 1.5].
REX::REveCaloDataVec *MakeData()
{
   auto data = new REX::REveCaloDataVec(2);
   data->RefSliceInfo(0).Setup("ECAL", 0.f, kBlue);
   data->RefSliceInfo(1).Setup("HCAL", 0.f, kRed);
   for (auto &t : kTowers) {
      data->AddTower(t.fEtaMin, t.fEtaMax, t.fPhiMin, t.fPhiMax);
      data->FillSlice(0, t.fVal[0]);
      data->FillSlice(1, t.fVal[1]);
   }
   const double eta_edges[] = {0, 0.5, 1, 2, 2.5};
   const double phi_edges[] = {-1, -0.5, 0, 0.5, 1, 1.5};
   data->SetEtaBins(std::make_unique<TAxis>(4, eta_edges));
   data->SetPhiBins(std::make_unique<TAxis>(5, phi_edges));
   data->DataChanged();
   return data;
}

/// The data and an REveCalo3D over it, both in scene `scene`.
REX::REveCalo3D *MakeCalo3D(REX::REveScene *scene)
{
   auto data = MakeData();
   scene->AddElement(data);
   auto calo = new REX::REveCalo3D(data, "calo3d");
   calo->SetBarrelRadius(kR);
   calo->SetEndCapPos(kZ);
   scene->AddElement(calo);
   return calo;
}

/// The cells REveCaloDataVec lists, (tower, slice) with a value above the
/// threshold 0, towers in order and slices in order within a tower.
std::vector<std::pair<int, int>> ExpectedCells()
{
   std::vector<std::pair<int, int>> cells;
   for (int t = 0; t < (int)kTowers.size(); ++t)
      for (int s = 0; s < 2; ++s)
         if (kTowers[t].fVal[s] > 0)
            cells.emplace_back(t, s);
   return cells;
}

float Rho(const float *p)
{
   return std::hypot(p[0], p[1]);
}

/// The number of cells in the three entries of a calorimeter: `pos` has vpc
/// vertices per cell, the id entry `ids` and `val` one item per cell.
size_t NCells(const RD &rd, const char *ids, int vpc)
{
   auto pos = rd.Find("pos");
   auto idn = rd.Find(ids);
   auto val = rd.Find("val");
   if (!pos || !idn || !val) {
      ADD_FAILURE() << "missing entry";
      return 0;
   }
   const size_t n = val->Count();
   EXPECT_EQ(pos->Count(), vpc * n);
   EXPECT_EQ(idn->Count(), n);
   return n;
}

} // namespace

// The 3D calorimeter writes a box per listed cell, in the cell list's order:
// (tower, slice) in `cell`, which the client sends back on a pick and looks
// the slice colour up by, the value in `val`, and eight vertices in `pos`
// inside the cell's phi range.
// SetAxisFromBins() makes both axes from the towers' edges: eta from 0 to
// 2.5, phi from -1 to 1.5.
TEST(REveCaloDataVec, SetAxisFromBins)
{
   auto eve = REX::REveManager::Create();
   auto scene = eve->SpawnNewScene("calo_axes");
   auto data = MakeData();
   scene->AddElement(data);
   data->SetAxisFromBins();
   ASSERT_NE(data->GetPhiBins(), nullptr);
   EXPECT_DOUBLE_EQ(data->GetEtaBins()->GetXmin(), 0);
   EXPECT_DOUBLE_EQ(data->GetEtaBins()->GetXmax(), 2.5);
   EXPECT_DOUBLE_EQ(data->GetPhiBins()->GetXmin(), -1);
   EXPECT_DOUBLE_EQ(data->GetPhiBins()->GetXmax(), 1.5);
}

TEST(REveCalo3D, CellIds)
{
   auto eve = REX::REveManager::Create();
   auto scene = eve->SpawnNewScene("calo3d_entries");
   auto calo = MakeCalo3D(scene);
   auto data = calo->GetData();
   calo->BuildRenderData();

   auto rd = calo->GetRenderData();
   ASSERT_NE(rd, nullptr);
   const size_t n = NCells(*rd, "cell", 8);

   const auto cells = ExpectedCells();
   ASSERT_EQ(n, cells.size());
   const float *pos = rd->Find("pos")->DataAs<float>();
   const Int_t *ids = rd->Find("cell")->DataAs<Int_t>();
   const float *val = rd->Find("val")->DataAs<float>();

   for (size_t k = 0; k < n; ++k) {
      const int tower = ids[2 * k], slice = ids[2 * k + 1];
      EXPECT_EQ(tower, cells[k].first) << "box " << k;
      EXPECT_EQ(slice, cells[k].second) << "box " << k;
      ASSERT_TRUE(tower >= 0 && tower < (int)kTowers.size() && slice >= 0 && slice < 2) << "box " << k;
      EXPECT_FLOAT_EQ(val[k], kTowers[tower].fVal[slice]) << "box " << k;

      REX::REveCaloData::CellData_t cd;
      data->GetCellData(REX::REveCaloData::CellId_t(tower, slice), cd);
      const float *p = pos + 24 * k;
      for (int v = 0; v < 8; ++v) {
         const float phi = std::atan2(p[3 * v + 1], p[3 * v]);
         EXPECT_GE(phi, cd.PhiMin() - 1e-5f) << "box " << k << " vertex " << v;
         EXPECT_LE(phi, cd.PhiMax() + 1e-5f) << "box " << k << " vertex " << v;
      }
   }
}

namespace {

/// The REveCalo2D of `calo3d` in a projection of type t, in a scene of its own.
REX::REveCalo2D *Project(REX::REveCalo3D *calo3d, REX::REveProjection::EPType_e t, const char *scene_name)
{
   auto dst = REX::gEve->SpawnNewScene(scene_name);
   auto mng = new REX::REveProjectionManager(t);
   return dynamic_cast<REX::REveCalo2D *>(mng->ImportElements(calo3d, dst));
}

/// The quads of a 2D calorimeter, as (bin, slice, upper) in order.
using Quads = std::vector<std::tuple<int, int, bool>>;

/// Checks of every 2D quad: the four corners at the projection depth; the
/// distance from the origin of corner 1 beyond corner 0 proportional to the
/// value, the same height per value for every quad; quads of one bin and
/// half stacked in slice order. Returns (bin, slice, first corner's y >= 0).
Quads Check2DQuads(REX::REveCalo2D *calo, size_t n)
{
   auto rd = calo->GetRenderData();
   const float *pos = rd->Find("pos")->DataAs<float>();
   const Int_t *ids = rd->Find("bin")->DataAs<Int_t>();
   const float *val = rd->Find("val")->DataAs<float>();

   Quads quads;
   float h_per_val = -1;
   std::map<std::pair<int, bool>, float> top; // (bin, upper) -> outer radius
   for (size_t k = 0; k < n; ++k) {
      const float *p = pos + 12 * k;
      for (int v = 0; v < 4; ++v)
         EXPECT_FLOAT_EQ(p[3 * v + 2], calo->GetDepth()) << "quad " << k << " corner " << v;

      const bool upper = p[1] >= 0;
      quads.emplace_back(ids[2 * k], ids[2 * k + 1], upper);

      const float r0 = Rho(p), r1 = Rho(p + 3);
      EXPECT_GE(r1, r0) << "quad " << k;
      if (val[k] > 0) {
         if (h_per_val < 0)
            h_per_val = (r1 - r0) / val[k];
         EXPECT_NEAR((r1 - r0) / val[k], h_per_val, 1e-4f) << "quad " << k;
      }
      auto key = std::make_pair(ids[2 * k], upper);
      if (top.count(key)) {
         EXPECT_NEAR(r0, top[key], 1e-3f) << "quad " << k;
      }
      top[key] = r1;
   }
   return quads;
}

} // namespace

// In RPhi every phi bin with cells has one quad per slice, zero-valued ones
// too, the value the slice's sum over the bin's towers.
TEST(REveCalo2D, RPhi)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("calo2d_rphi_src");
   auto calo3d = MakeCalo3D(src);
   auto calo = Project(calo3d, REX::REveProjection::kPT_RPhi, "calo2d_rphi_dst");
   ASSERT_NE(calo, nullptr);

   nlohmann::json j;
   calo->WriteCoreJson(j, 0);
   auto rd = calo->GetRenderData();
   ASSERT_NE(rd, nullptr);
   const size_t n = NCells(*rd, "bin", 4);

   // Phi bins 1, 3 and 5 have towers: -1..-0.5, 0..0.5 and 1..1.5.
   const std::vector<std::pair<int, int>> want_ids = {{1, 0}, {1, 1}, {3, 0}, {3, 1}, {5, 0}, {5, 1}};
   const std::vector<float> want_val = {1, 4, 3 + 2, 1 + 0, 5, 2};
   ASSERT_EQ(n, want_ids.size());

   auto quads = Check2DQuads(calo, n);
   const float *pos = rd->Find("pos")->DataAs<float>();
   const float *val = rd->Find("val")->DataAs<float>();
   auto phi_axis = calo->GetData()->GetPhiBins();
   for (size_t k = 0; k < n; ++k) {
      EXPECT_EQ(std::get<0>(quads[k]), want_ids[k].first) << "quad " << k;
      EXPECT_EQ(std::get<1>(quads[k]), want_ids[k].second) << "quad " << k;
      EXPECT_FLOAT_EQ(val[k], want_val[k]) << "quad " << k;

      // Corners 0 and 1 on the bin's low phi edge, 2 and 3 on its high one.
      const float *p = pos + 12 * k;
      const int b = want_ids[k].first;
      EXPECT_NEAR(std::atan2(p[1], p[0]), phi_axis->GetBinLowEdge(b), 1e-5) << "quad " << k;
      EXPECT_NEAR(std::atan2(p[10], p[9]), phi_axis->GetBinUpEdge(b), 1e-5) << "quad " << k;
   }
   // The first slice of a bin starts on the barrel.
   EXPECT_NEAR(Rho(pos), kR, 1e-3f);
}

// In RhoZ an eta bin has a quad per slice with a value above the axis and one
// per slice with a value below it; the bin is the axis bin either way, and
// the first corner's y is negative exactly for the lower quads, which is how
// the client tells NewBinPicked() the half.
TEST(REveCalo2D, RhoZ)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("calo2d_rhoz_src");
   auto calo3d = MakeCalo3D(src);
   auto calo = Project(calo3d, REX::REveProjection::kPT_RhoZ, "calo2d_rhoz_dst");
   ASSERT_NE(calo, nullptr);

   nlohmann::json j;
   calo->WriteCoreJson(j, 0);
   auto rd = calo->GetRenderData();
   ASSERT_NE(rd, nullptr);
   const size_t n = NCells(*rd, "bin", 4);

   // Eta bin 1 has tower 0 above and tower 2 below, bin 2 tower 1 above with
   // ECAL only, bin 4 tower 3 above; per slice the upper quad comes first.
   const Quads want = {{1, 0, true}, {1, 0, false}, {1, 1, true}, {1, 1, false},
                       {2, 0, true}, {4, 0, true},  {4, 1, true}};
   const std::vector<float> want_val = {3, 1, 1, 4, 2, 5, 2};
   ASSERT_EQ(n, want.size());

   auto quads = Check2DQuads(calo, n);
   const float *val = rd->Find("val")->DataAs<float>();
   for (size_t k = 0; k < n; ++k) {
      EXPECT_EQ(quads[k], want[k]) << "quad " << k;
      EXPECT_FLOAT_EQ(val[k], want_val[k]) << "quad " << k;
   }
}
