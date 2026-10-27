#include "TCanvas.h"
#include "TCutG.h"
#include "TH2F.h"
#include "TH3F.h"
#include "TProfile.h"   // ProjectionX
#include "TProfile2D.h" // ProjectionX
#include "THashList.h"  // GetLabels
#include "TROOT.h"

#include <memory>

#include "gtest/gtest.h"

template <typename V1, typename V2>
void expect_list_eq_names(const V1 &v1, const V2 &v2)
{
   ASSERT_EQ(v1.GetEntries(), v2.GetEntries());
   for (decltype(v1.GetEntries()) i = 0; i < v1.GetEntries(); ++i) {
      EXPECT_STREQ(v1.At(i)->GetName(), v2.At(i)->GetName());
   }
}

// Test projection from 2D hist for labels/nbins
TEST(Projections, Issue_6658_2D)
{
   TH2F hist2d("hist", "", 2, 0, 2, 2, 0, 2);
   auto xaxis_2d = hist2d.GetXaxis();
   xaxis_2d->SetBinLabel(1, "A");
   xaxis_2d->SetBinLabel(2, "B");
   auto xaxis_2d_nbins = xaxis_2d->GetNbins();
   auto *labels_2d = xaxis_2d->GetLabels();

   auto *hist_px = hist2d.ProjectionX();
   auto xaxis_px = hist_px->GetXaxis();
   auto xaxis_px_nbins = xaxis_px->GetNbins();
   auto *labels_px = xaxis_px->GetLabels();

   EXPECT_EQ(xaxis_2d_nbins, xaxis_px_nbins);
   hist_px->LabelsDeflate();
   EXPECT_EQ(xaxis_2d_nbins, xaxis_px_nbins);
   expect_list_eq_names(*labels_2d, *labels_px);

   auto prof_px = hist2d.ProfileX();
   auto prof_px_xaxis = prof_px->GetXaxis();
   auto prof_px_nbins = prof_px_xaxis->GetNbins();
   auto *prof_px_labels = prof_px_xaxis->GetLabels();
   EXPECT_EQ(xaxis_2d_nbins, prof_px_nbins);
   expect_list_eq_names(*labels_2d, *prof_px_labels);
}

// Test projection from 3D hist for labels/nbins
TEST(Projections, Issue_6658_3D)
{
   TH3F hist3d("hist3", "", 2, 0, 2, 2, 0, 3, 2, 0, 4);
   auto *xaxis_3d = hist3d.GetXaxis();
   xaxis_3d->SetBinLabel(1, "A");
   xaxis_3d->SetBinLabel(2, "B");
   auto xaxis_3d_nbins = xaxis_3d->GetNbins();
   auto *labels_3d = xaxis_3d->GetLabels();

   auto *hist_px = hist3d.ProjectionX("x");
   auto *xaxis_px = hist_px->GetXaxis();
   auto xaxis_px_nbins = xaxis_px->GetNbins();
   auto *labels_px = xaxis_px->GetLabels();
   EXPECT_EQ(xaxis_3d_nbins, xaxis_px_nbins);
   expect_list_eq_names(*labels_3d, *labels_px);

   auto *prof2_px = hist3d.Project3DProfile("yx");
   auto *xaxis_prof2_px = prof2_px->GetXaxis();
   auto prof2_px_nbins = xaxis_prof2_px->GetNbins();
   auto *labels_prof2_px = xaxis_prof2_px->GetLabels();
   EXPECT_EQ(xaxis_3d_nbins, prof2_px_nbins);
   expect_list_eq_names(*labels_3d, *labels_prof2_px);
}

namespace {
class ProjectionBatchMode {
   bool fWasBatch = gROOT->IsBatch();

public:
   ProjectionBatchMode() { gROOT->SetBatch(true); }
   ~ProjectionBatchMode() { gROOT->SetBatch(fWasBatch); }
};
} // namespace

TEST(Projections, WidthOptionForTH2)
{
   ProjectionBatchMode batchMode;
   TVirtualPad::TContext padContext;
   TCanvas canvas("th2_width_canvas", "", 200, 200);
   const double yBins[] = {0., 1., 4.};
   TH2D hist("th2_width", "", 1, 0., 2., 2, yBins);
   hist.Fill(1., 0.5);
   hist.Fill(1., 2.5);

   std::unique_ptr<TH1D> projection(hist.ProjectionX("width_th2_px", 1, 2, "width"));
   ASSERT_NE(projection, nullptr);
   EXPECT_EQ(canvas.FindObject(projection.get()), nullptr);
   EXPECT_DOUBLE_EQ(projection->GetBinContent(1), 4.);

   std::unique_ptr<TProfile> profile(hist.ProfileX("width_th2_pfx", 1, 2, "WIDTH"));
   ASSERT_NE(profile, nullptr);
   EXPECT_EQ(canvas.FindObject(profile.get()), nullptr);
   EXPECT_DOUBLE_EQ(profile->GetBinContent(1), 2.);
   EXPECT_STREQ(profile->GetErrorOption(), "");

   std::unique_ptr<TProfile> spread(hist.ProfileX("width_th2_spread", 1, 2, "width s"));
   ASSERT_NE(spread, nullptr);
   EXPECT_DOUBLE_EQ(spread->GetBinContent(1), 2.);
   EXPECT_STREQ(spread->GetErrorOption(), "s");

   std::unique_ptr<TH1D> drawn(hist.ProjectionX("width_th2_draw", 1, 2, "width d"));
   ASSERT_NE(drawn, nullptr);
   EXPECT_EQ(canvas.FindObject(drawn.get()), drawn.get());
   canvas.cd();
   EXPECT_STREQ(drawn->GetDrawOption(), "");
   EXPECT_DOUBLE_EQ(drawn->GetBinContent(1), 4.);

   std::unique_ptr<TProfile> drawnProfile(hist.ProfileX("width_th2_pdraw", 1, 2, "d width i"));
   ASSERT_NE(drawnProfile, nullptr);
   EXPECT_EQ(canvas.FindObject(drawnProfile.get()), drawnProfile.get());
   EXPECT_DOUBLE_EQ(drawnProfile->GetBinContent(1), 2.);
   EXPECT_STREQ(drawnProfile->GetErrorOption(), "i");
}

TEST(Projections, WidthInCutName)
{
   ProjectionBatchMode batchMode;
   TVirtualPad::TContext padContext;
   TCanvas canvas("th2_cut_canvas", "", 200, 200);
   const double yBins[] = {0., 1., 4.};
   TH2D hist("th2_cut", "", 1, 0., 2., 2, yBins);
   hist.Fill(1., 0.5);
   hist.Fill(1., 2.5);
   const double cutX[] = {0., 2., 2., 0., 0.};
   const double cutY[] = {1., 1., 4., 4., 1.};
   TCutG cut("width", 5, cutX, cutY);

   std::unique_ptr<TH1D> cutOnly(hist.ProjectionX("width_cut_only", 1, 2, "[width]"));
   ASSERT_NE(cutOnly, nullptr);
   EXPECT_DOUBLE_EQ(cutOnly->GetBinContent(1), 1.);
   EXPECT_EQ(canvas.FindObject(cutOnly.get()), nullptr);

   std::unique_ptr<TH1D> weightedCut(hist.ProjectionX("width_weighted_cut", 1, 2, "[width] width"));
   ASSERT_NE(weightedCut, nullptr);
   EXPECT_DOUBLE_EQ(weightedCut->GetBinContent(1), 3.);
   EXPECT_EQ(canvas.FindObject(weightedCut.get()), nullptr);

   std::unique_ptr<TProfile> cutProfile(hist.ProfileX("width_cut_profile", 1, 2, "][ [width] width"));
   ASSERT_NE(cutProfile, nullptr);
   EXPECT_DOUBLE_EQ(cutProfile->GetBinEntries(1), 3.);
   EXPECT_DOUBLE_EQ(cutProfile->GetBinContent(1), 2.5);
   EXPECT_STREQ(cutProfile->GetErrorOption(), "");
   EXPECT_EQ(canvas.FindObject(cutProfile.get()), nullptr);
}

TEST(Projections, CutNameIsNotAnErrorOption)
{
   const double yBins[] = {0., 1., 4.};
   TH2D hist("th2_cutg", "", 1, 0., 2., 2, yBins);
   hist.Fill(1., 0.5);
   hist.Fill(1., 2.5);
   const double cutX[] = {0., 2., 2., 0., 0.};
   const double cutY[] = {1., 1., 4., 4., 1.};
   TCutG cut("cutg", 5, cutX, cutY);

   std::unique_ptr<TProfile> profile(hist.ProfileX("cutg_profile", 1, 2, "[cutg]"));
   ASSERT_NE(profile, nullptr);
   EXPECT_DOUBLE_EQ(profile->GetBinEntries(1), 1.);
   EXPECT_DOUBLE_EQ(profile->GetBinContent(1), 2.5);
   EXPECT_STREQ(profile->GetErrorOption(), "");

   std::unique_ptr<TProfile> spread(hist.ProfileX("cutg_spread", 1, 2, "[cutg] s"));
   ASSERT_NE(spread, nullptr);
   EXPECT_DOUBLE_EQ(spread->GetBinEntries(1), 1.);
   EXPECT_STREQ(spread->GetErrorOption(), "s");
}

TEST(Projections, WidthOptionForTH3)
{
   ProjectionBatchMode batchMode;
   TVirtualPad::TContext padContext;
   TCanvas canvas("th3_width_canvas", "", 200, 200);
   TH3D hist("th3_width", "", 2, 0., 4., 2, 0., 6., 2, 0., 8.);
   hist.Fill(1., 1.5, 2.);

   std::unique_ptr<TH1D> projection(hist.ProjectionX("width_th3_px", 1, 2, 1, 2, "width"));
   ASSERT_NE(projection, nullptr);
   EXPECT_EQ(canvas.FindObject(projection.get()), nullptr);
   EXPECT_DOUBLE_EQ(projection->GetBinContent(1), 12.);

   std::unique_ptr<TH1> plane(hist.Project3D("yz width"));
   ASSERT_NE(plane, nullptr);
   EXPECT_EQ(canvas.FindObject(plane.get()), nullptr);
   EXPECT_STREQ(plane->GetName(), "th3_width_yz width");
   EXPECT_DOUBLE_EQ(plane->GetBinContent(plane->FindBin(2., 1.5)), 2.);

   std::unique_ptr<TH1> line(hist.Project3D("x width"));
   ASSERT_NE(line, nullptr);
   EXPECT_EQ(canvas.FindObject(line.get()), nullptr);
   EXPECT_STREQ(line->GetName(), "th3_width_x width");
   EXPECT_DOUBLE_EQ(line->GetBinContent(1), 12.);

   std::unique_ptr<TH1D> drawn(hist.ProjectionX("width_th3_draw", 1, 2, 1, 2, "width d"));
   ASSERT_NE(drawn, nullptr);
   EXPECT_EQ(canvas.FindObject(drawn.get()), drawn.get());
   canvas.cd();
   EXPECT_STREQ(drawn->GetDrawOption(), "");
   EXPECT_DOUBLE_EQ(drawn->GetBinContent(1), 12.);

   std::unique_ptr<TH1> drawnLine(hist.Project3D("x width d"));
   ASSERT_NE(drawnLine, nullptr);
   EXPECT_EQ(canvas.FindObject(drawnLine.get()), drawnLine.get());
   EXPECT_STREQ(drawnLine->GetName(), "th3_width_x width d");
   EXPECT_STREQ(drawnLine->GetDrawOption(), "");
   EXPECT_DOUBLE_EQ(drawnLine->GetBinContent(1), 12.);

   std::unique_ptr<TH1> drawnPlane(hist.Project3D("yz width d"));
   ASSERT_NE(drawnPlane, nullptr);
   EXPECT_EQ(canvas.FindObject(drawnPlane.get()), drawnPlane.get());
   EXPECT_STREQ(drawnPlane->GetName(), "th3_width_yz width d");
   EXPECT_STREQ(drawnPlane->GetDrawOption(), "");
   EXPECT_DOUBLE_EQ(drawnPlane->GetBinContent(drawnPlane->FindBin(2., 1.5)), 2.);

   std::unique_ptr<TH1> drawnUnweighted(hist.Project3D("x d"));
   ASSERT_NE(drawnUnweighted, nullptr);
   EXPECT_EQ(canvas.FindObject(drawnUnweighted.get()), drawnUnweighted.get());
   EXPECT_STREQ(drawnUnweighted->GetName(), "th3_width_x d");
   EXPECT_STREQ(drawnUnweighted->GetDrawOption(), "");
   EXPECT_DOUBLE_EQ(drawnUnweighted->GetBinContent(1), 1.);
}

// Test projection from Profile2D hist for labels/nbins
TEST(Projections, Issue_6658_Profile2D)
{
   TProfile2D prof2d("prof2d", "", 2, 0, 2, 2, 0, 3);
   auto *xaxis_2d = prof2d.GetXaxis();
   xaxis_2d->SetBinLabel(1, "A");
   xaxis_2d->SetBinLabel(2, "B");
   auto xaxis_2d_nbins = xaxis_2d->GetNbins();
   auto *labels_2d = xaxis_2d->GetLabels();

   auto *hist_pxy = prof2d.ProjectionXY("xy");
   auto *xaxis_pxy = hist_pxy->GetXaxis();
   auto xaxis_pxy_nbins = xaxis_pxy->GetNbins();
   auto *labels_pxy = xaxis_pxy->GetLabels();
   EXPECT_EQ(xaxis_2d_nbins, xaxis_pxy_nbins);
   expect_list_eq_names(*labels_2d, *labels_pxy);
}

TEST(Projections, WidthWeightedTH2Statistics)
{
   double edges[] = {0., 1., 4.};
   TH2D x("width_x", "", 2, 0., 2., 2, edges);
   x.Fill(0.5, 0.5);
   x.Fill(1.5, 2.);
   auto px = x.ProjectionX("width_px", 1, 2, "width");
   EXPECT_DOUBLE_EQ(px->GetBinContent(1), 1.);
   EXPECT_DOUBLE_EQ(px->GetBinContent(2), 3.);
   EXPECT_DOUBLE_EQ(px->GetMean(), 1.25);
   TH2D y("width_y", "", 2, edges, 2, 0., 2.);
   y.Fill(0.5, 0.5);
   y.Fill(2., 1.5);
   auto py = y.ProjectionY("width_py", 1, 2, "width");
   EXPECT_DOUBLE_EQ(py->GetMean(), 1.25);
   delete px;
   delete py;
}

TEST(Projections, WidthWeightedTH3Statistics)
{
   double x[] = {0., 1., 2.}, y[] = {0., 0.5, 2.}, z[] = {0., 1.};
   TH3D h("width_h3", "", 2, x, 2, y, 1, z);
   h.Fill(0.5, 0.25, 0.5);
   h.Fill(1.5, 1., 0.5);
   auto px = h.ProjectionX("width_px3", 1, 2, 1, 1, "width");
   auto p2 = static_cast<TH2D *>(h.Project3D("zxwidth"));
   EXPECT_DOUBLE_EQ(px->GetBinContent(1), 0.5);
   EXPECT_DOUBLE_EQ(px->GetBinContent(2), 1.5);
   EXPECT_DOUBLE_EQ(px->GetMean(), 1.25);
   EXPECT_DOUBLE_EQ(p2->GetMean(1), 1.25);
   delete px;
   delete p2;
}
