// Tests for the RooKeysPdf and friends
// Authors: Jonas Rembser, CERN  07/2022

#include <Math/QuantFuncMathCore.h>
#include <RooGenericPdf.h>
#include <RooKeysPdf.h>
#include <RooNDKeysPdf.h>
#include <RooPlot.h>
#include <RooRealVar.h>

#include "gtest/gtest.h"

// Test the support of RooKeysPdf and RooNDKeysPdf for weighted datasets.
TEST(RooKeysPdf, WeightedDataset)
{
   // We create data with 100 events at x = 5 and 400 events at x = 15. One
   // version will have 500 unweighted entries, the other will have only 2
   // entries with the weights 100 and 400 to represent the same data. The
   // resulting RooKeysPdfs should be identical for both datasets. Checking
   // this validates that dataset weights are correctly dealt with.

   RooRealVar x("x", "x", 0, 20);

   const std::size_t nEvents0 = 100;
   const std::size_t nEvents1 = 400;

   RooDataSet data1{"data1", "data1", x};
   RooDataSet data2{"data2", "data2", x, RooFit::WeightVar()};

   x.setVal(5);
   for (std::size_t i = 0; i < nEvents0; ++i) {
      data1.add(x, 1.0);
   }
   data2.add(x, double(nEvents0));
   x.setVal(15);
   for (std::size_t i = 0; i < nEvents1; ++i) {
      data1.add(x, 1.0);
   }
   data2.add(x, double(nEvents1));

   // Creating RooKeysPdf and RooNDKeysPdf with adaptive kernel and no
   // mirroring for both weighted and unweighted datasets.
   RooKeysPdf kest1("kest1", "kest1", x, data1, RooKeysPdf::NoMirror);
   RooKeysPdf kest2("kest2", "kest2", x, data2, RooKeysPdf::NoMirror);
   RooNDKeysPdf kestND1("kestND1", "kestND1", x, data1, "a");
   RooNDKeysPdf kestND2("kestND2", "kestND2", x, data2, "a");

   RooArgSet normSet{x};

   // Check if values for the unweighted and weighted datasets are the same
   double xVal = x.getMin();
   while (xVal < x.getMax()) {
      EXPECT_FLOAT_EQ(kest1.getVal(normSet), kest2.getVal(normSet));
      EXPECT_FLOAT_EQ(kestND1.getVal(normSet), kestND2.getVal(normSet));
      x.setVal(xVal);
      xVal += 0.1;
   }
}

// Test generation with proto data, covering GitHub issue #12286.
TEST(RooKeysPdf, GenerationWithProtoData)
{
   using namespace RooFit;

   RooRealVar x{"x", "", 0, 1};
   RooGenericPdf pdfX{"pdf_x", "x", {x}};

   std::unique_ptr<RooDataSet> dtBase{pdfX.generate(x, 10000)};

   RooKeysPdf pdfKeys{"pdf_keys", "", x, *dtBase, RooKeysPdf::MirrorBoth};

   RooRealVar y{"y", "", 0, 1};
   RooDataSet proto{"proto_y", "", y};
   proto.add(y);

   std::unique_ptr<RooDataSet> dtKeysWithProto{pdfKeys.generate(x, NumEvents(10000), ProtoData(proto))};

   std::unique_ptr<RooPlot> frame{x.frame()};
   dtKeysWithProto->plotOn(frame.get());
   pdfKeys.plotOn(frame.get());

   // If the dataset generation worked, the chi-square is not too terrible
   EXPECT_LE(frame->chiSquare(), 2.0);
}

// Lookup-table filling must match evaluate() grid points and apply asymmetric mirroring (#24690).
TEST(RooKeysPdf, LookupTableTranslationAndAsymMirror)
{
   const double lo = 0.;
   const double hi = 100.;
   const double binWidth = (hi - lo) / 999.;
   const double translation = 800 * binWidth;
   const double center = 100 * binWidth;
   const int nEvents = 200;

   RooRealVar x{"x", "x", lo, hi};
   RooDataSet dataLow{"dataLow", "dataLow", x};
   RooDataSet dataHigh{"dataHigh", "dataHigh", x};
   for (int i = 0; i < nEvents; ++i) {
      const double offset = ROOT::Math::normal_quantile((i + 0.5) / nEvents, 1.0);
      x.setVal(center + offset);
      dataLow.add(x);
      x.setVal(center + translation + offset);
      dataHigh.add(x);
   }

   RooKeysPdf keysLow{"keysLow", "keysLow", x, dataLow, RooKeysPdf::NoMirror};
   RooKeysPdf keysHigh{"keysHigh", "keysHigh", x, dataHigh, RooKeysPdf::NoMirror};
   RooArgSet normSet{x};
   for (int k = -40; k <= 40; ++k) {
      x.setVal(center + k * binWidth);
      const double low = keysLow.getVal(normSet);
      x.setVal(center + translation + k * binWidth);
      const double high = keysHigh.getVal(normSet);
      EXPECT_NEAR(low, high, 1e-12 * std::max(low, high));
   }

   RooDataSet dataEdge{"dataEdge", "dataEdge", x};
   for (int i = 0; i < 100; ++i) {
      x.setVal(lo + 0.05 * (i % 10));
      dataEdge.add(x);
   }
   RooKeysPdf keysNoMirror{"keysNoMirror", "keysNoMirror", x, dataEdge, RooKeysPdf::NoMirror};
   RooKeysPdf keysAsymLeft{"keysAsymLeft", "keysAsymLeft", x, dataEdge, RooKeysPdf::MirrorAsymLeft};
   x.setVal(lo + 0.1);
   EXPECT_NE(keysNoMirror.getVal(normSet), keysAsymLeft.getVal(normSet));
}
