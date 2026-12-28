/// \cond ROOFIT_INTERNAL

/*
 * Project: RooFit
 *
 * Copyright (c) 2022, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include "RooAddHelpers.h"

#include <RooAbsPdf.h>
#include <RooAbsRealLValue.h>
#include <RooAddPdf.h>
#include <RooArgSet.h>
#include <RooConstVar.h>
#include <RooFit/Detail/RooNormalizedPdf.h>
#include <RooFormulaVar.h>
#include <RooNaNPacker.h>
#include <RooProduct.h>
#include <RooRatio.h>
#include <RooRealConstant.h>
#include <RooRealIntegral.h>
#include <RooRealVar.h>

#include <algorithm>
#include <string>

using RooFit::Detail::RooNormalizedPdf;

////////////////////////////////////////////////////////////////////////////////
/// Create a RooAddPdf cache element for a given normalization set and
/// projection configuration.

AddCacheElem::AddCacheElem(RooAbsPdf const &addPdf, RooArgList const &pdfList, RooArgList const &coefList,
                           const RooArgSet *nset, const RooArgSet *iset, RooArgSet const &refCoefNormSet,
                           std::string const &refCoefNormRange, int verboseEval)
{
   // Projection integrals are always over all pdf components. Overriding the
   // global component selection temporarily makes all RooRealIntegrals created
   // during that time always include all components.
   RooAbsReal::GlobalSelectComponentRAII compRAII(true);

   // We put the normRange into a std::string to not have to deal with
   // nullptr vs. "" ambiguities
   const std::string normRange = addPdf.normRange() ? addPdf.normRange() : "";

   _suppNormList.reserve(pdfList.size());

   // *** PART 1 : Create supplemental normalization list ***

   // Retrieve the combined set of dependents of this PDF ;
   RooArgSet fullDepList;
   addPdf.getObservables(nset, fullDepList);
   if (iset) {
      fullDepList.remove(*iset, true, true);
   }

   // Reduce iset/nset to actual dependents of this PDF
   RooArgSet nset2;
   addPdf.getObservables(nset, nset2);

   if (nset2.empty() && !refCoefNormSet.empty()) {
      // Evaluating RooAddPdf without normalization, but have reference normalization for coefficient definition
      nset2.add(refCoefNormSet);
   }

   bool hasPdfWithDifferentRange = false;

   // Fill with dummy unit RRVs for now
   for (std::size_t i = 0; i < pdfList.size(); ++i) {
      auto pdf = static_cast<const RooAbsPdf *>(pdfList.at(i));
      auto coef = static_cast<const RooAbsReal *>(coefList.at(i));

      const std::string normRangeComponent = pdf->normRange() ? pdf->normRange() : "";
      const bool componentHasDifferentNormRange = normRangeComponent != normRange;

      hasPdfWithDifferentRange |= componentHasDifferentNormRange;

      // Start with full list of dependents
      RooArgSet supNSet(fullDepList);

      // Remove PDF dependents
      if (auto pdfDeps = std::unique_ptr<RooArgSet>{pdf->getObservables(nset)}) {
         supNSet.remove(*pdfDeps, true, true);
      }

      // Remove coef dependents
      if (auto coefDeps = std::unique_ptr<RooArgSet>{coef ? coef->getObservables(nset) : nullptr}) {
         supNSet.remove(*coefDeps, true, true);
      }

      std::unique_ptr<RooAbsReal> snorm;
      auto name = std::string(addPdf.GetName()) + "_" + pdf->GetName() + "_SupNorm";
      if (!supNSet.empty()) {
         snorm = std::make_unique<RooRealIntegral>(name.c_str(), "Supplemental normalization integral",
                                                   RooRealConstant::value(1.0), supNSet);
         oocxcoutD(&addPdf, Caching) << addPdf.ClassName() << " " << addPdf.GetName()
                                     << " making supplemental normalization set " << supNSet << " for pdf component "
                                     << pdf->GetName() << std::endl;
      }

      if (componentHasDifferentNormRange) {
         auto snormTerm = std::unique_ptr<RooAbsReal>(pdf->createIntegral(nset2, nset2, normRange.c_str()));
         if (snorm) {
            auto oldSnorm = std::move(snorm);
            snorm = std::make_unique<RooProduct>("snorm", "snorm", *oldSnorm.get(), *snormTerm);
            snorm->addOwnedComponents(std::move(snormTerm), std::move(oldSnorm));
         } else {
            snorm = std::move(snormTerm);
         }
      }
      _suppNormList.emplace_back(std::move(snorm));
   }

   if (verboseEval > 1) {
      oocxcoutD(&addPdf, Caching) << addPdf.ClassName() << "::syncSuppNormList(" << addPdf.GetName()
                                  << ") synching supplemental normalization list for norm"
                                  << (nset ? *nset : RooArgSet()) << std::endl;
   }

   // *** PART 2 : Create projection coefficients ***

   const bool projectCoefsForRangeReasons = !refCoefNormRange.empty() || !normRange.empty() || hasPdfWithDifferentRange;

   // If no projections required stop here
   if (refCoefNormSet.empty() && !projectCoefsForRangeReasons) {
      return;
   }

   if (!nset2.equals(refCoefNormSet) || projectCoefsForRangeReasons) {

      // Recalculate projection integrals of PDFs
      for (auto *pdf : static_range_cast<const RooAbsPdf *>(pdfList)) {

         // Calculate projection integral
         std::unique_ptr<RooAbsReal> pdfProj;
         if (!refCoefNormSet.empty() && !nset2.equals(refCoefNormSet)) {
            pdfProj = std::unique_ptr<RooAbsReal>{pdf->createIntegral(nset2, refCoefNormSet, normRange.c_str())};
            pdfProj->setOperMode(addPdf.operMode());
            oocxcoutD(&addPdf, Caching) << addPdf.ClassName() << "(" << addPdf.GetName() << ")::getPC nset2(" << nset2
                                        << ")!=_refCoefNormSet(" << refCoefNormSet
                                        << ") --> pdfProj = " << pdfProj->GetName() << std::endl;
            oocxcoutD(&addPdf, Caching) << " " << addPdf.ClassName() << "::syncCoefProjList(" << addPdf.GetName()
                                        << ") PP = " << pdfProj->GetName() << std::endl;
         }

         _projList.emplace_back(std::move(pdfProj));

         // Calculation optional supplemental normalization term
         RooArgSet supNormSet(refCoefNormSet);
         auto deps = std::unique_ptr<RooArgSet>{pdf->getParameters(RooArgSet())};
         supNormSet.remove(*deps, true, true);

         std::unique_ptr<RooAbsReal> snorm;
         auto name = std::string(addPdf.GetName()) + "_" + pdf->GetName() + "_ProjSupNorm";
         if (!supNormSet.empty() && !nset2.equals(refCoefNormSet)) {
            snorm = std::make_unique<RooRealIntegral>(name.c_str(), "Projection Supplemental normalization integral",
                                                      RooRealConstant::value(1.0), supNormSet);
            oocxcoutD(&addPdf, Caching) << " " << addPdf.ClassName() << "::syncCoefProjList(" << addPdf.GetName()
                                        << ") SN = " << snorm->GetName() << std::endl;
         }
         _suppProjList.emplace_back(std::move(snorm));

         // Calculate range adjusted projection integral
         std::unique_ptr<RooAbsReal> rangeProj2;
         if (normRange != refCoefNormRange) {
            RooArgSet tmp;
            pdf->getObservables(refCoefNormSet.empty() ? nset : &refCoefNormSet, tmp);
            auto int1 = std::unique_ptr<RooAbsReal>{pdf->createIntegral(tmp, tmp, normRange.c_str())};
            auto int2 = std::unique_ptr<RooAbsReal>{pdf->createIntegral(tmp, tmp, refCoefNormRange.c_str())};
            rangeProj2 = std::make_unique<RooRatio>("rangeProj", "rangeProj", *int1, *int2);
            rangeProj2->addOwnedComponents(std::move(int1), std::move(int2));
         }

         _rangeProjList.emplace_back(std::move(rangeProj2));
      }
   }
}

void AddCacheElem::print() const
{
   auto printVector = [](auto const &vec, const char *name) {
      std::cout << "+++ " << name << ":" << std::endl;
      for (auto const &arg : vec) {
         std::cout << "    ";
         if (arg) {
            arg->Print();
         } else {
            std::cout << "nullptr" << std::endl;
         }
      }
   };

   printVector(_suppNormList, "_suppNormList");
   printVector(_projList, "_projList");
   printVector(_suppProjList, "_suppProjList");
   printVector(_rangeProjList, "_rangeProjList");
}

////////////////////////////////////////////////////////////////////////////////
/// List all RooAbsArg derived contents in this cache element

RooArgList AddCacheElem::containedArgs(Action)
{
   RooArgList allNodes;
   // need to iterate manually because _suppProjList can contain nullptr
   for (auto const &arg : _projList) {
      if (arg)
         allNodes.add(*arg);
   }
   for (auto const &arg : _suppProjList) {
      if (arg)
         allNodes.add(*arg);
   }
   for (auto const &arg : _rangeProjList) {
      if (arg)
         allNodes.add(*arg);
   }

   return allNodes;
}

////////////////////////////////////////////////////////////////////////////////
/// Update the RooAddPdf coefficients for a given normalization set and
/// projection configuration. The `coefCache` argument should have the same
/// size as `pdfList`. It needs to be initialized with the raw values of the
/// coefficients, as obtained from the `_coefList` proxy in the RooAddPdf. If
/// the last coefficient is not given, the initial value of the last element of
/// `_coefCache` does not matter. After this function, the `_coefCache` will be
/// filled with the correctly scaled coefficients for each pdf.

void RooAddHelpers::updateCoefficients(RooAbsPdf const &addPdf, std::size_t nPdfs, std::vector<double> &coefCache,
                                       bool haveLastCoef, AddCacheElem &cache, int &coefErrCount)
{
   // Straight coefficients
   if (haveLastCoef) {

      // coef[i] = coef[i] / SUM(coef)
      double coefSum = std::accumulate(coefCache.begin(), coefCache.end(), 0.0);
      if (coefSum == 0.) {
         oocoutW(&addPdf, Eval) << addPdf.ClassName() << "::updateCoefCache(" << addPdf.GetName()
                                << ") WARNING: sum of coefficients is zero 0" << std::endl;
      } else {
         const double invCoefSum = 1. / coefSum;
         for (std::size_t j = 0; j < coefCache.size(); j++) {
            coefCache[j] *= invCoefSum;
         }
      }
   } else {

      // coef[i] = coef[i] ; coef[n] = 1-SUM(coef[0...n-1])
      double lastCoef = 1.0 - std::accumulate(coefCache.begin(), coefCache.end() - 1, 0.0);
      coefCache.back() = lastCoef;

      // Treat coefficient degeneration
      const float coefDegen = lastCoef < 0. ? -lastCoef : (lastCoef > 1. ? lastCoef - 1. : 0.);
      if (coefDegen > 1.E-5) {
         coefCache.back() = RooNaNPacker::packFloatIntoNaN(100.f * coefDegen);

         std::stringstream msg;
         if (coefErrCount-- > 0) {
            msg << "RooAddPdf::updateCoefCache(" << addPdf.GetName()
                << " WARNING: sum of PDF coefficients not in range [0-1], value=" << 1 - lastCoef;
            if (coefErrCount == 0) {
               msg << " (no more will be printed)";
            }
            oocoutW(&addPdf, Eval) << msg.str() << std::endl;
         }
      }
   }

   // Stop here if not projection is required or needed
   if (!cache.doProjection()) {
      return;
   }

   // Adjust coefficients for given projection
   double coefSum(0);
   for (std::size_t i = 0; i < nPdfs; i++) {
      coefCache[i] *= cache.coefProjectionFactor(i);
      coefSum += coefCache[i];
   }

   if ((RooMsgService::_debugCount > 0) &&
       RooMsgService::instance().isActive(&addPdf, RooFit::Caching, RooFit::DEBUG)) {
      for (std::size_t i = 0; i < nPdfs; ++i) {
         ooccoutD(&addPdf, Caching) << " ALEX:   POST-SYNC coef[" << i << "] = " << coefCache[i]
                                    << " ( _coefCache[i]/coefSum = " << coefCache[i] * coefSum << "/" << coefSum
                                    << " ) " << std::endl;
      }
   }

   if (coefSum == 0.) {
      oocoutE(&addPdf, Eval) << addPdf.ClassName() << "::updateCoefCache(" << addPdf.GetName()
                             << ") sum of coefficients is zero." << std::endl;
   }

   for (std::size_t i = 0; i < nPdfs; i++) {
      coefCache[i] /= coefSum;
   }
}

namespace {

/// Check if two ranges have the same limits for all observables. An empty name
/// means the full range.
bool rangesAreEqual(RooArgSet const &observables, std::string const &range1, std::string const &range2)
{
   if (range1 == range2)
      return true;
   auto isMultiRange = [](std::string const &range) { return range.find(',') != std::string::npos; };
   if (isMultiRange(range1) || isMultiRange(range2))
      return false;
   const char *name1 = range1.empty() ? nullptr : range1.c_str();
   const char *name2 = range2.empty() ? nullptr : range2.c_str();
   return std::all_of(observables.begin(), observables.end(), [&](RooAbsArg const *arg) {
      auto const *obs = dynamic_cast<RooAbsRealLValue const *>(arg);
      // The limits of parameterized ranges can change later.
      return obs && !obs->getBinning(name1).isParameterized() && !obs->getBinning(name2).isParameterized() &&
             obs->getMin(name1) == obs->getMin(name2) && obs->getMax(name1) == obs->getMax(name2);
   });
}

/// Check if a compiled pdf is a RooAddPdf with a unit integral over the
/// `normSet` in its normalization range. This is not the case if some of its
/// components don't depend on all observables.
bool isNormalizedAddPdf(RooAbsPdf const &pdf, RooArgSet const &normSet)
{
   auto const *addPdf = dynamic_cast<RooAddPdf const *>(&pdf);
   if (!addPdf)
      return false;
   return std::all_of(addPdf->pdfList().begin(), addPdf->pdfList().end(), [&](RooAbsArg const *arg) {
      RooArgSet obs;
      arg->getObservables(&normSet, obs);
      if (!obs.equals(normSet))
         return false;
      return dynamic_cast<RooNormalizedPdf const *>(arg) ||
             isNormalizedAddPdf(static_cast<RooAbsPdf const &>(*arg), normSet);
   });
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// If the coefficients are defined in another range than the normalization
/// range, they have to be scaled by the fraction of each component in the
/// normalization range. The AddCacheElem does this with one factor per
/// component, which is wrong if the component shapes depend on conditional
/// observables: the factors are then different for each event.
///
/// This function puts the factors in the computation graph instead, as part of
/// the coefficients of the compiled `addPdf`. The new coefficients are defined
/// in the normalization range, so the AddCacheElem has nothing left to scale.
/// Nothing is done if no factor depends on the `conditionalObs`.

void RooAddHelpers::applyRangeProjectionPerEvent(RooAddPdf &addPdf, RooArgSet const &conditionalObs)
{
   const std::string normRange = addPdf.normRange() ? addPdf.normRange() : "";
   const std::string coefRange = addPdf.getCoefRange();
   RooArgSet const &normSet = addPdf.getCoefNormalization();

   if (normSet.empty())
      return;

   RooListProxy &pdfs = addPdf._pdfList;

   // Compiled RooProdPdfs have no normalization range set, and they are not
   // normalized in it if it consists of multiple ranges.
   auto hasOtherNormRange = [&](RooAbsArg const *arg) {
      const char *pdfNormRange = static_cast<RooAbsPdf const *>(arg)->normRange();
      return normRange != (pdfNormRange ? pdfNormRange : "");
   };
   const bool scaleCoefs = !rangesAreEqual(normSet, normRange, coefRange);
   const bool normalizePdfs =
      normRange.find(',') != std::string::npos && std::any_of(pdfs.begin(), pdfs.end(), hasOtherNormRange);
   if (!scaleCoefs && !normalizePdfs)
      return;

   auto dependsOnConditionalObs = [&](RooAbsArg const *pdf) {
      RooArgSet obs;
      pdf->getObservables(&conditionalObs, obs);
      obs.remove(normSet, true, true);
      return !obs.empty();
   };
   if (std::none_of(pdfs.begin(), pdfs.end(), dependsOnConditionalObs))
      return;

   const std::string prefix = std::string(addPdf.GetName()) + "_rangeProj_";
   auto makeName = [&](const char *what, std::size_t i) { return prefix + what + "_" + std::to_string(i); };

   // The ratio of the integrals of each component over the two ranges
   RooArgList factors;
   RooArgList newPdfs;
   for (std::size_t i = 0; i < pdfs.size(); ++i) {
      auto *pdf = static_cast<RooAbsPdf *>(&pdfs[i]);
      RooArgSet obs;
      pdf->getObservables(&normSet, obs);

      // The AddCacheElem corrects for a different normalization range with a
      // single factor for all events too, so normalize the component here
      // instead. The name is unique because the same component can be used
      // several times, also in other RooAddPdfs.
      if (hasOtherNormRange(pdf)) {
         const std::string pdfNormRange = pdf->normRange() ? pdf->normRange() : "";
         pdf->setNormRange(normRange.c_str());
         auto normalizedPdf = std::make_unique<RooNormalizedPdf>(*pdf, normSet);
         pdf->setNormRange(pdfNormRange.c_str());
         normalizedPdf->SetName(makeName("pdf", i).c_str());
         pdf = normalizedPdf.get();
         addPdf.addOwnedComponents(std::move(normalizedPdf));
      }
      newPdfs.add(*pdf);
      if (!scaleCoefs)
         continue;

      // Both integrals have to be over the observables of this component only.
      // The normalization integral can be reused if that is the case. It is not
      // if the component doesn't depend on all observables of the RooAddPdf.
      std::unique_ptr<RooAbsReal> ownedIntegral;
      RooAbsReal *integral = nullptr;
      const std::string integralName = makeName("normIntegral", i);
      if (auto const *normalizedPdf = dynamic_cast<RooNormalizedPdf const *>(pdf)) {
         pdf = const_cast<RooAbsPdf *>(&normalizedPdf->pdf());
         if (normalizedPdf->normSet().equals(obs)) {
            integral = const_cast<RooAbsReal *>(&normalizedPdf->normIntegral());
         }
      } else if (isNormalizedAddPdf(*pdf, normSet)) {
         // Avoid the expensive integral. Don't use RooRealConstant: that is
         // shared with the graphs of other likelihoods.
         ownedIntegral = std::make_unique<RooConstVar>(integralName.c_str(), integralName.c_str(), 1.0);
      }
      if (!integral && !ownedIntegral) {
         ownedIntegral = std::unique_ptr<RooAbsReal>{pdf->createIntegral(obs, normRange.c_str())};
         ownedIntegral->SetName(integralName.c_str());
      }
      if (ownedIntegral) {
         integral = ownedIntegral.get();
      }
      std::unique_ptr<RooAbsReal> coefRangeIntegral{pdf->createIntegral(obs, coefRange.c_str())};
      coefRangeIntegral->SetName(makeName("integral", i).c_str());

      const std::string name = makeName("factor", i);
      auto factor = std::make_unique<RooRatio>(name.c_str(), name.c_str(), *integral, *coefRangeIntegral);
      factor->addOwnedComponents(std::move(coefRangeIntegral));
      if (ownedIntegral) {
         factor->addOwnedComponents(std::move(ownedIntegral));
      }
      factors.addOwned(std::move(factor));
   }

   // Don't use RooListProxy::replace(), which doesn't register the new element
   // as a value server.
   pdfs.removeAll();
   pdfs.add(newPdfs);
   if (!scaleCoefs)
      return;

   RooArgList newCoefs;
   RooListProxy &coefs = addPdf._coefList;
   const std::size_t nCoefs = coefs.size();

   if (nCoefs == pdfs.size()) {
      // The RooAddPdf divides by the sum of the coefficients.
      for (std::size_t i = 0; i < nCoefs; ++i) {
         const std::string name = makeName("coef", i);
         newCoefs.addOwned(std::make_unique<RooProduct>(name.c_str(), name.c_str(), RooArgList{coefs[i], factors[i]}));
      }
   } else {
      // Keep the last coefficient implicit, such that the RooAddPdf still
      // notices if the fractions are not in the range [0, 1].
      RooArgList vars{coefs};
      vars.add(factors);
      auto var = [](std::size_t i) { return "x[" + std::to_string(i) + "]"; };
      std::string sum;
      std::string lastCoef = "1";
      for (std::size_t i = 0; i < nCoefs; ++i) {
         sum += var(i) + "*" + var(nCoefs + i) + "+";
         lastCoef += "-" + var(i);
      }
      sum += "(" + lastCoef + ")*" + var(2 * nCoefs);
      const std::string sumName = prefix + "sum";
      auto sumVar = std::make_unique<RooFormulaVar>(sumName.c_str(), sumName.c_str(), sum.c_str(), vars);
      for (std::size_t i = 0; i < nCoefs; ++i) {
         const std::string name = makeName("coef", i);
         newCoefs.addOwned(std::make_unique<RooFormulaVar>(name.c_str(), name.c_str(), "x[0]*x[1]/x[2]",
                                                           RooArgList{coefs[i], factors[i], *sumVar}));
      }
      addPdf.addOwnedComponents(std::move(sumVar));
   }

   coefs.removeAll();
   coefs.add(newCoefs);
   addPdf.fixCoefRange(normRange.c_str());
   addPdf.addOwnedComponents(std::move(factors));
   addPdf.addOwnedComponents(std::move(newCoefs));
}

/// \endcond
