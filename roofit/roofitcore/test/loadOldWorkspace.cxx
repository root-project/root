#include <TFile.h>
#include <RooWorkspace.h>
#include <RooAddPdf.h>
#include <RooDataSet.h>

#include "gtest/gtest.h"

struct WorkspaceReference {
   const char *file;
   double a1;
   double first;
   double second;
};

class LoadOldWorkspace : public testing::TestWithParam<WorkspaceReference> {};

TEST_P(LoadOldWorkspace, DifferentVersions)
{
   auto const &ref = GetParam();
   TFile file(ref.file);
   ASSERT_TRUE(file.IsOpen());

   RooWorkspace *w = nullptr;
   file.GetObject("w", w);
   ASSERT_NE(w, nullptr);

   RooAddPdf *model = dynamic_cast<RooAddPdf *>(w->pdf("model"));
   ASSERT_NE(model, nullptr);
   EXPECT_STREQ(model->GetName(), "model");
   EXPECT_STREQ(model->GetTitle(), "g1+g2+a");

   RooDataSet *data = dynamic_cast<RooDataSet *>(w->data("modelData"));
   ASSERT_NE(data, nullptr);

   std::unique_ptr<RooArgSet> observables(model->getObservables(*data));
   std::unique_ptr<RooArgSet> parameters(model->getParameters(*data));
   EXPECT_DOUBLE_EQ(parameters->getRealValue("a1"), ref.a1);

   *observables = *data->get(0);
   EXPECT_NEAR(model->getVal(*observables), ref.first, 1.E-6);

   *observables = *data->get(1);
   EXPECT_NEAR(model->getVal(*observables), ref.second, 1.E-6);
}

// The ROOT 5.34 file stores a1 = -0.2, the value in the rf502 tutorial until
// 2016, whereas the ROOT 6 files store 0.2. The generated datasets share only
// their first two events, with different densities.
INSTANTIATE_TEST_SUITE_P(
   ROOT6, LoadOldWorkspace,
   testing::Values(WorkspaceReference{"rf502_workspace_v6.14.root", 0.2, 0.393976465, 0.344877248},
                   WorkspaceReference{"rf502_workspace_v6.04.root", 0.2, 0.393976465, 0.344877248}));

// Keep ROOT5 after ROOT6: once the 5.34 file has been read, the next ROOT 6 file
// emits StreamerInfo checksum warnings for RooVectorDataStore, failing its test.
INSTANTIATE_TEST_SUITE_P(ROOT5, LoadOldWorkspace,
                         testing::Values(WorkspaceReference{"rf502_workspace_v5.34.root", -0.2, 0.407271335,
                                                            0.357902594}));
