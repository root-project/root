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

#ifndef RooFit_RooFitCore_RooAddHelpers_h
#define RooFit_RooFitCore_RooAddHelpers_h

#include <RooAbsCacheElement.h>
#include <RooArgList.h>
#include <RooAbsReal.h>

class RooAbsPdf;
class RooArgSet;

class AddCacheElem : public RooAbsCacheElement {
public:
   AddCacheElem(RooAbsPdf const &addPdf, RooArgList const &pdfList, RooArgList const &coefList, const RooArgSet *nset,
                const RooArgSet *iset, RooArgSet const &refCoefNormSet, std::string const &refCoefNormRange,
                int verboseEval);

   RooArgList containedArgs(Action) override;

   inline double suppNormVal(std::size_t idx) const { return _suppNormList[idx] ? _suppNormList[idx]->getVal() : 1.0; }
   double supplementalVolume(std::size_t idx, const char *rangeName) const;

   inline bool doProjection() const { return !_projList.empty(); }

   /// Factor that transforms a coefficient defined in the reference
   /// normalization set to the current normalization set.
   inline double coefProjectionFactor(std::size_t idx) const
   {
      return projVal(idx) / projSuppNormVal(idx) * rangeProjScaleFactor(idx);
   }

   void print() const;

private:
   inline double projVal(std::size_t idx) const { return _projList[idx] ? _projList[idx]->getVal() : 1.0; }

   inline double projSuppNormVal(std::size_t idx) const
   {
      return _suppProjList[idx] ? _suppProjList[idx]->getVal() : 1.0;
   }

   inline double rangeProjScaleFactor(std::size_t idx) const
   {
      return _rangeProjList[idx] ? _rangeProjList[idx]->getVal() : 1.0;
   }

   using OwningArgVector = std::vector<std::unique_ptr<RooAbsReal>>;

   OwningArgVector _suppNormList; ///< Supplemental normalization list
   std::vector<std::vector<RooAbsArg const *>> _suppIntDeps; ///< Integrated observables absent from each component
   OwningArgVector _projList;     ///< Projection integrals to be multiplied with coefficients
   OwningArgVector _suppProjList; ///< Projection integrals to multiply with coefficients for supplemental normalization
   OwningArgVector _rangeProjList; ///< Range integrals to be multiplied with coefficients (reference to target range)
};

class RooAddHelpers {
public:
   static void updateCoefficients(RooAbsPdf const &addPdf, std::size_t nPdfs, std::vector<double> &coefCache,
                                  bool haveLastCoef, AddCacheElem &cache, int &coefErrCount);
};

#endif

/// \endcond
