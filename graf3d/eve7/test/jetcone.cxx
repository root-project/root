/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The render data of REveJetConeProjected in RPhi, RhoZ and other projections.

#include "gtest/gtest.h"

#include <ROOT/REveJetCone.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveProjections.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/REveScene.hxx>

#include <nlohmann/json.hpp>

#include <cmath>

namespace REX = ROOT::Experimental;
using RD = REX::REveRenderData;

namespace {

constexpr float kR = 100; // SetRadius(): the base is on a sphere of this radius
constexpr float kEta = 0.5, kPhi = 1.0, kDEta = 0.1, kDPhi = 0.2;

/// A cone from the origin to a sphere of radius kR, so that a base point is
/// kR times the unit vector of its eta and phi.
REX::REveJetCone *MakeSphereJet(const char *name)
{
   auto jet = new REX::REveJetCone(name);
   jet->SetRadius(kR);
   jet->AddEllipticCone(kEta, kPhi, kDEta, kDPhi);
   return jet;
}

/// The point at kR in the direction (eta, phi).
REX::REveVector OnSphere(float eta, float phi)
{
   return REX::REveVector(kR * std::cos(phi) / std::cosh(eta), kR * std::sin(phi) / std::cosh(eta),
                          kR * std::tanh(eta));
}

/// A cone cut by the barrel cylinder r = 250, |z| = 300.
REX::REveJetCone *MakeCylinderJet(const char *name, float eta, float deta)
{
   auto jet = new REX::REveJetCone(name);
   jet->SetCylinder(250, 300);
   jet->AddEllipticCone(eta, 1.0, deta, 0.2);
   return jet;
}

/// The render data of `model` projected by a new manager of `type` into `dst`.
REX::REveJetConeProjected *Project(REX::REveJetCone *model, REX::REveScene *dst, REX::REveProjection::EPType_e type,
                                   REX::REveProjectionManager **mng_out = nullptr)
{
   auto mng = new REX::REveProjectionManager(type);
   auto pr = dynamic_cast<REX::REveJetConeProjected *>(mng->ImportElements(model, dst));
   if (pr)
      pr->BuildRenderData();
   if (mng_out)
      *mng_out = mng;
   return pr;
}

RD::Entry *PosOf(REX::REveElement *el)
{
   auto rd = el->GetRenderData();
   return rd ? rd->Find("pos") : nullptr;
}

} // namespace

// In RPhi the projected cone is a triangle: the apex and the base points at
// the extremes of phi, projected, at the projection depth.
TEST(REveJetConeProjected, RPhi)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("jet_rphi_src");
   auto dst = eve->SpawnNewScene("jet_rphi_dst");
   auto jet = MakeSphereJet("model");
   src->AddElement(jet);

   const float depth = -7.f;
   auto mng = new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi);
   mng->SetCurrentDepth(depth);
   auto pr = dynamic_cast<REX::REveJetConeProjected *>(mng->ImportElements(jet, dst));
   ASSERT_NE(pr, nullptr);

   REX::REveJson rj;
   Int_t bin = pr->WriteCoreJson(rj, 0);
   auto j = nlohmann::json::parse(rj.dump());
   EXPECT_EQ(j["render_data"]["rnr_func"], "makeJetProjected");
   EXPECT_EQ(j["render_data"]["entries"]["pos"]["count"], 3);
   EXPECT_EQ(j["render_data"]["entries"]["pos"]["prim"], "triangles");
   EXPECT_FALSE(j.contains("fNDiv"));
   EXPECT_EQ(bin, pr->GetRenderData()->GetBinarySize());

   auto pos = PosOf(pr);
   ASSERT_NE(pos, nullptr);
   ASSERT_EQ(pos->Count(), 3u);
   const float *p = pos->DataAs<float>();

   REX::REveVector want[3] = {REX::REveVector(0, 0, 0), OnSphere(kEta, kPhi - kDPhi), OnSphere(kEta, kPhi + kDPhi)};
   for (int k = 0; k < 3; ++k) {
      mng->GetProjection()->ProjectVector(want[k], depth);
      EXPECT_NEAR(p[3 * k], want[k].fX, 1e-3) << "point " << k;
      EXPECT_NEAR(p[3 * k + 1], want[k].fY, 1e-3) << "point " << k;
      EXPECT_FLOAT_EQ(p[3 * k + 2], depth) << "point " << k;
   }
}

// In RhoZ the projected cone is a triangle, or four points when the cone
// crosses the barrel / endcap transition, on either side; the apex first.
TEST(REveJetConeProjected, RhoZ)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("jet_rhoz_src");
   auto dst = eve->SpawnNewScene("jet_rhoz_dst");

   // The transition is at theta = atan(250 / 300), eta 1.02.
   struct {
      const char *name;
      float eta, deta;
      size_t count;
   } cases[] = {{"barrel", 0.3f, 0.1f, 3}, {"forward", 1.0f, 0.2f, 4}, {"backward", -1.0f, 0.2f, 4}};

   for (auto &c : cases) {
      auto jet = MakeCylinderJet(c.name, c.eta, c.deta);
      jet->SetApex(REX::REveVector(0, 0, 5));
      src->AddElement(jet);
      auto pr = Project(jet, dst, REX::REveProjection::kPT_RhoZ);
      ASSERT_NE(pr, nullptr) << c.name;
      EXPECT_EQ(pr->GetRenderData()->GetRnrFunc(), "makeJetProjected") << c.name;
      auto pos = PosOf(pr);
      ASSERT_NE(pos, nullptr) << c.name;
      ASSERT_EQ(pos->Count(), c.count) << c.name;
      // RhoZ puts z on the x axis: the apex projects to (5, 0).
      const float *p = pos->DataAs<float>();
      EXPECT_NEAR(p[0], 5.f, 1e-4) << c.name;
      EXPECT_NEAR(p[1], 0.f, 1e-4) << c.name;
   }
}

// In a projection other than RPhi and RhoZ the projected cone is drawn as the
// cone itself: makeJet, the apex and fNDiv base points.
TEST(REveJetConeProjected, OtherProjection)
{
   auto eve = REX::REveManager::Create();
   auto src = eve->SpawnNewScene("jet_xz_src");
   auto dst = eve->SpawnNewScene("jet_xz_dst");
   auto jet = MakeSphereJet("model");
   jet->SetNDiv(12);
   src->AddElement(jet);

   REX::REveProjectionManager *mng = nullptr;
   auto pr = Project(jet, dst, REX::REveProjection::kPT_XZ, &mng);
   ASSERT_NE(pr, nullptr);
   EXPECT_EQ(pr->GetRenderData()->GetRnrFunc(), "makeJet");
   auto pos = PosOf(pr);
   ASSERT_NE(pos, nullptr);
   EXPECT_EQ(pos->GetPrim(), RD::EPrim::kTriangles);
   ASSERT_EQ(pos->Count(), 13u);

   // The first base point is at the maximum eta, projected.
   const float *p = pos->DataAs<float>();
   auto want = OnSphere(kEta + kDEta, kPhi);
   mng->GetProjection()->ProjectVector(want, pr->GetDepth());
   EXPECT_NEAR(p[3], want.fX, 1e-3);
   EXPECT_NEAR(p[4], want.fY, 1e-3);
   EXPECT_NEAR(p[5], want.fZ, 1e-3);
}
