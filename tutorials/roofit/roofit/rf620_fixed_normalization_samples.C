/// \file
/// \ingroup tutorial_roofit_main
/// Normalize a two-body decay model using fixed, weighted phase-space points.
///
/// Each sampled row supplies two complete lab-frame four-vectors. For each
/// row the normalizer integrates over the decay time, then takes the
/// weighted mean across rows.

#include "RooArgList.h"
#include "RooArgSet.h"
#include "RooDataSet.h"
#include "RooGenericPdf.h"
#include "RooGlobalFunc.h"
#include "RooRealVar.h"

#include <array>
#include <iostream>
#include <memory>

void rf620_fixed_normalization_samples()
{
   RooRealVar Ea{"Ea", "Energy of daughter a", 0., 3.};
   RooRealVar pxa{"pxa", "x momentum of daughter a", -3., 3.};
   RooRealVar pya{"pya", "y momentum of daughter a", -3., 3.};
   RooRealVar pza{"pza", "z momentum of daughter a", -3., 3.};
   RooRealVar Eb{"Eb", "Energy of daughter b", 0., 3.};
   RooRealVar pxb{"pxb", "x momentum of daughter b", -3., 3.};
   RooRealVar pyb{"pyb", "y momentum of daughter b", -3., 3.};
   RooRealVar pzb{"pzb", "z momentum of daughter b", -3., 3.};
   RooRealVar t{"t", "Decay time", 0., 2.};
   RooRealVar theta{"theta", "Shape parameter", 1., 0., 2.};
   RooArgList kinematics{Ea, pxa, pya, pza, Eb, pxb, pyb, pzb};
   RooArgSet sampleColumns{kinematics};
   RooArgSet observables{sampleColumns};
   observables.add(t);

   RooGenericPdf pdf{"decay_model",
                     "(1 + theta*((Ea-Eb)^2 + (pxa+pxb)^2 + (pya+pyb)^2 + (pza+pzb)^2)/4)*(1+t)",
                     {Ea, pxa, pya, pza, Eb, pxb, pyb, pzb, t, theta}};

   auto setKinematics = [&](const std::array<double, 8> &row) {
      for (std::size_t i = 0; i < row.size(); ++i) {
         static_cast<RooRealVar &>(kinematics[i]).setVal(row[i]);
      }
   };

   // Both rows have massless daughters and a parent of mass 2. The second
   // row has nonzero lab-frame parent momentum.
   RooRealVar weight{"weight", "Phase-space weight", 1.};
   RooArgSet weightedColumns{sampleColumns};
   weightedColumns.add(weight);
   RooDataSet phaseSpace{"phase_space_mc", "Fixed phase-space points", weightedColumns, RooFit::WeightVar(weight)};
   setKinematics({1., 1., 0., 0., 1., -1., 0., 0.});
   phaseSpace.add(sampleColumns, 1.);
   setKinematics({2., 0., 0., 2., 0.5, 0., 0., -0.5});
   phaseSpace.add(sampleColumns, 3.);
   pdf.setNormRangeSamples(&phaseSpace);

   RooDataSet observed{"observed_decays", "Observed decays", observables};
   setKinematics({1., 0., 1., 0., 1., 0., -1., 0.});
   t = 1.;
   observed.add(observables);

   std::unique_ptr<RooAbsReal> nll{pdf.createNLL(observed, RooFit::EvalBackend::Cpu())};
   for (double value : {0., 1.}) {
      theta = value;
      const double normalization = pdf.getNorm(&observables);
      const double nllValue = nll->getVal();
      std::cout << "theta = " << value << ", normalization = " << normalization << ", NLL = " << nllValue << '\n';
   }
   // At theta = 1 the normalizer is (1*4 + 3*8.5)/4 = 59/8. The observed
   // density is 2 / (59/8) = 16/59.
}
