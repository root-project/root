// Tests for the batched RooBMixDecay

#include "VectorisedPDFTests.h"

#include "RooAbsReal.h"
#include "RooBMixDecay.h"
#include "RooCategory.h"
#include "RooDataSet.h"
#include "RooRealVar.h"
#include "RooTruthModel.h"

#include <cmath>
#include <memory>
#include <vector>

// A RooBMixDecay whose mistag rate and delta mistag rate are observables that change from event to event.
class BMixDecayPerEventMistag : public testing::Test {
protected:
   BMixDecayPerEventMistag()
   {
      const double times[] = {-2.5, -0.7, 0.3, 1.1, 4.0};
      for (int i = 0; i < 5; ++i) {
         t.setVal(times[i]);
         w.setVal(0.05 + 0.1 * i);
         dw.setVal(0.02 * (i - 2));
         mix.setIndex(i % 2 ? -1 : 1);
         tag.setIndex(i % 3 ? 1 : -1);
         data.add(observables);
      }
   }

   RooRealVar t{"t", "t", -10, 10};
   RooRealVar tau{"tau", "tau", 1.5};
   RooRealVar dm{"dm", "dm", 0.5};
   RooRealVar w{"w", "w", 0.2, 0., 0.5};
   RooRealVar dw{"dw", "dw", 0., -0.1, 0.1};
   RooCategory mix{"mix", "mix", {{"mixed", -1}, {"unmixed", 1}}};
   RooCategory tag{"tag", "tag", {{"B0", 1}, {"B0bar", -1}}};
   RooTruthModel truth{"truth", "truth", t};
   RooBMixDecay pdf{"pdf", "pdf", t, mix, tag, tau, dm, w, dw, truth, RooBMixDecay::DoubleSided};
   RooArgSet observables{t, mix, tag, w, dw};
   RooDataSet data{"data", "data", observables};
};

// The batched code must use each event's rates like RooBMixDecay::evaluate(). It used the rates of the first event
// for all events.
TEST_F(BMixDecayPerEventMistag, Batched)
{
   const RooArgSet noNormSet{};
   std::vector<double> batched = getValues(pdf, data, &noNormSet);
   ASSERT_EQ(batched.size(), static_cast<std::size_t>(data.numEntries()));
   for (int i = 0; i < data.numEntries(); ++i) {
      observables.assign(*data.get(i));
      EXPECT_NEAR(batched[i], pdf.getVal(), 1e-12 * std::abs(pdf.getVal())) << "event " << i;
   }
}

// The likelihood with the rates as conditional observables, as in a fit, must be the sum over the events of the
// scalar values normalized over the other observables.
TEST_F(BMixDecayPerEventMistag, NLL)
{
   const RooArgSet normSet{t, mix, tag};
   double expected = 0.;
   for (int i = 0; i < data.numEntries(); ++i) {
      observables.assign(*data.get(i));
      expected -= std::log(pdf.getVal(normSet));
   }
   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(data, RooFit::ConditionalObservables(w, dw))};
   EXPECT_NEAR(nll->getVal(), expected, 1e-10 * std::abs(expected));
}
