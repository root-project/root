/*
 * Project: RooFit
 * Authors:
 *   Jonas Rembser, CERN 2026
 *
 * Copyright (c) 2026, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#ifndef RooFit_MomentMorphHelpers_h
#define RooFit_MomentMorphHelpers_h

#include <RooAbsMoment.h>
#include <RooArgList.h>
#include <RooArgSet.h>
#include <RooConstVar.h>
#include <RooRealVar.h>

#include <memory>
#include <tuple>
#include <utility>

namespace RooFit::Detail {

/// Returns the standard deviation and the mean of a template in one of its
/// observables, which define the linear transformation of the observable in
/// the moment morphing. They are added to `ownedComps`.
///
/// The moments are numeric integrals, which are evaluated again at every
/// evaluation of their clients, e.g. also when the range of a transformed
/// observable is queried. If the template doesn't depend on any parameters,
/// which is the case for histogram templates, the moments are constant. Then
/// they are only computed once here.
inline std::pair<RooAbsReal *, RooAbsReal *>
momentMorphSigmaAndMean(RooAbsReal &pdf, RooRealVar &obs, RooArgList const &obsList, RooArgSet &ownedComps)
{
   RooAbsMoment *mom = obsList.size() == 1 ? pdf.sigma(obs) : pdf.sigma(obs, obsList);

   RooArgSet params;
   RooArgSet obsSet{obsList};
   pdf.getParameters(&obsSet, params);
   if (!params.empty()) {
      ownedComps.add(*mom);
      return {mom, mom->mean()};
   }

   std::unique_ptr<RooAbsMoment> momOwner{mom};
   RooAbsReal &mean = *mom->mean();
   auto *sigmaVal = new RooConstVar(mom->GetName(), mom->GetTitle(), mom->getVal());
   auto *meanVal = new RooConstVar(mean.GetName(), mean.GetTitle(), mean.getVal());
   ownedComps.add(*sigmaVal);
   ownedComps.add(*meanVal);
   return {sigmaVal, meanVal};
}

} // namespace RooFit::Detail

#endif
