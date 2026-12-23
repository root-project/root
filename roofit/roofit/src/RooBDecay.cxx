/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitModels                                                     *
 * @(#)root/roofit:$Id$
 * Authors:                                                                  *
 *   PL, Parker C Lund,   UC Irvine                                          *
 *   DK, David Kirkby,    UC Irvine,         dkirkby@uci.edu                 *
 *   WV, Wouter Verkerke, UC Santa Barbara, verkerke@slac.stanford.edu       *
 *                                                                           *
 * Copyright (c) 2000-2005, Regents of the University of California          *
 *                          and Stanford University. All rights reserved.    *
 *                                                                           *
 * Redistribution and use in source and binary forms,                        *
 * with or without modification, are permitted according to the terms        *
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)             *
 *****************************************************************************/


/** \class RooBDecay
    \ingroup Roofit

Most general description of B decay time distribution with effects
of CP violation, mixing and life time differences. This function can
be analytically convolved with any RooResolutionModel implementation.
**/

#include "RooBDecay.h"
#include "RooAbsPdf.h"
#include "RooProduct.h"
#include "RooRealIntegral.h"
#include "RooRealVar.h"
#include "RooRandom.h"

#include "TError.h"

#include <memory>

/// \brief Constructor for RooBDecay.
///
/// Creates an instance of RooBDecay with the specified parameters.
///
/// \param[in] name      The name of the PDF.
/// \param[in] title     The title of the PDF.
/// \param[in] t         The time variable.
/// \param[in] tau       The average decay time parameter.
/// \param[in] dgamma    The Delta Gamma parameter.
/// \param[in] f0        The Cosh Coefficient.
/// \param[in] f1        The Sinh Coefficient.
/// \param[in] f2        The Cos Coefficient.
/// \param[in] f3        The Sin Coefficient.
/// \param[in] dm        The Delta Mass parameter.
/// \param[in] model     The resolution model.
/// \param[in] type      The decay type.

RooBDecay::RooBDecay(const char *name, const char* title,
          RooRealVar& t, RooAbsReal& tau, RooAbsReal& dgamma,
          RooAbsReal& f0, RooAbsReal& f1, RooAbsReal& f2, RooAbsReal& f3,
          RooAbsReal& dm, const RooResolutionModel& model, DecayType type) :
  RooAbsAnaConvPdf(name, title, model, t),
  _t("t", "time", this, t),
  _tau("tau", "Average Decay Time", this, tau),
  _dgamma("dgamma", "Delta Gamma", this, dgamma),
  _f0("f0", "Cosh Coefficient", this, f0),
  _f1("f1", "Sinh Coefficient", this, f1),
  _f2("f2", "Cos Coefficient", this, f2),
  _f3("f3", "Sin Coefficient", this, f3),
  _dm("dm", "Delta Mass", this, dm),
  _type(type)

{
  //Constructor
  switch(type)
    {
    case SingleSided:
      _basisCosh = declareBasis("exp(-@0/@1)*cosh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisSinh = declareBasis("exp(-@0/@1)*sinh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisCos = declareBasis("exp(-@0/@1)*cos(@0*@2)",RooArgList(tau, dm));
      _basisSin = declareBasis("exp(-@0/@1)*sin(@0*@2)",RooArgList(tau, dm));
      break;
    case Flipped:
      _basisCosh = declareBasis("exp(@0/@1)*cosh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisSinh = declareBasis("exp(@0/@1)*sinh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisCos = declareBasis("exp(@0/@1)*cos(@0*@2)",RooArgList(tau, dm));
      _basisSin = declareBasis("exp(@0/@1)*sin(@0*@2)",RooArgList(tau, dm));
      break;
    case DoubleSided:
      _basisCosh = declareBasis("exp(-abs(@0)/@1)*cosh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisSinh = declareBasis("exp(-abs(@0)/@1)*sinh(@0*@2/2)", RooArgList(tau,dgamma));
      _basisCos = declareBasis("exp(-abs(@0)/@1)*cos(@0*@2)",RooArgList(tau, dm));
      _basisSin = declareBasis("exp(-abs(@0)/@1)*sin(@0*@2)",RooArgList(tau, dm));
      break;
    }
}

////////////////////////////////////////////////////////////////////////////////
///Copy constructor

RooBDecay::RooBDecay(const RooBDecay& other, const char* name) :
  RooAbsAnaConvPdf(other, name),
  _t("t", this, other._t),
  _tau("tau", this, other._tau),
  _dgamma("dgamma", this, other._dgamma),
  _f0("f0", this, other._f0),
  _f1("f1", this, other._f1),
  _f2("f2", this, other._f2),
  _f3("f3", this, other._f3),
  _dm("dm", this, other._dm),
  _basisCosh(other._basisCosh),
  _basisSinh(other._basisSinh),
  _basisCos(other._basisCos),
  _basisSin(other._basisSin),
  _type(other._type)
{
}

////////////////////////////////////////////////////////////////////////////////

const RooRealProxy *RooBDecay::coefficientProxy(Int_t basisIndex) const
{
   if (basisIndex == _basisCosh)
      return &_f0;
   if (basisIndex == _basisSinh)
      return &_f1;
   if (basisIndex == _basisCos)
      return &_f2;
   if (basisIndex == _basisSin)
      return &_f3;
   return nullptr;
}

double RooBDecay::coefficient(Int_t basisIndex) const
{
   const auto *proxy = coefficientProxy(basisIndex);
   return proxy ? static_cast<double>(*proxy) : 0.;
}

RooFit::OwningPtr<RooArgSet> RooBDecay::coefVars(Int_t basisIndex) const
{
   // Batch evaluation can update a derived input without changing its leaves.
   const auto *proxy = coefficientProxy(basisIndex);
   return proxy ? RooFit::makeOwningPtr(std::make_unique<RooArgSet>(proxy->arg())) : nullptr;
}

namespace {

/// RooConvCoefVar offers every coefficient the same integration variables,
/// without a normalization set. Only opt into RooProduct factorization when
/// that is also a valid integration request for the product.
bool canFactorize(const RooProduct &product, const RooArgSet &allVars)
{
   // A variable used only by another coefficient contributes a volume, but
   // has no factor in this product and is absent from its integral cache key.
   RooArgSet observables;
   product.getObservables(&allVars, observables, false);
   if (!observables.equals(allVars))
      return false;

   RooArgSet nodes;
   product.branchNodeServerList(&nodes);
   for (auto *node : nodes) {
      // A PDF needs its normalization context; an existing integral needs
      // its own range. Neither is preserved by integrating the factor anew.
      if (dynamic_cast<RooAbsPdf *>(node) || dynamic_cast<RooRealIntegral *>(node))
         return false;
      if (auto *prod = dynamic_cast<RooProduct *>(node)) {
         // Partial products omit category factors and cannot integrate an
         // observable directly as a function of itself.
         if (!prod->categoricalComponents().empty())
            return false;
         for (auto *factor : prod->realComponents()) {
            if (dynamic_cast<RooAbsRealLValue *>(factor) && factor->dependsOn(allVars))
               return false;
         }
      } else if (auto *real = dynamic_cast<RooAbsReal *>(node)) {
         // A forced integral (e.g. a cached function) can require a
         // normalization set or take over the requested range.
         for (auto *var : allVars) {
            if (real->dependsOn(*var) && real->forceAnalyticalInt(*var))
               return false;
         }
      }
   }
   return true;
}

} // namespace

Int_t RooBDecay::getCoefAnalyticalIntegral(Int_t coef, RooArgSet &allVars, RooArgSet &analVars,
                                           const char *rangeName) const
{
   const auto *proxy = coefficientProxy(coef);
   if (!proxy)
      return 0;
   const auto &arg = proxy->arg();
   if (auto *product = dynamic_cast<const RooProduct *>(&arg); product && canFactorize(*product, allVars))
      return product->getAnalyticalIntegralWN(allVars, analVars, nullptr, rangeName);
   return arg.getAnalyticalIntegral(allVars, analVars, rangeName);
}

double RooBDecay::coefAnalyticalIntegral(Int_t coef, Int_t code, const char *rangeName) const
{
   const auto *proxy = coefficientProxy(coef);
   return proxy ? proxy->arg().analyticalIntegral(code, rangeName) : 0.;
}

////////////////////////////////////////////////////////////////////////////////

Int_t RooBDecay::getGenerator(const RooArgSet& directVars, RooArgSet &generateVars, bool /*staticInitOK*/) const
{
  if (matchArgs(directVars, generateVars, _t)) return 1;
  return 0;
}

////////////////////////////////////////////////////////////////////////////////

void RooBDecay::generateEvent(Int_t code)
{
  R__ASSERT(code==1);
  double gammamin = 1/_tau-std::abs(_dgamma)/2;
  while(true) {
    double t = -log(RooRandom::uniform())/gammamin;
    if (_type == Flipped || (_type == DoubleSided && RooRandom::uniform() <0.5) ) t *= -1;
    if ( t<_t.min() || t>_t.max() ) continue;

    double dgt = _dgamma*t/2;
    double dmt = _dm*t;
    double ft = std::abs(t);
    double f = exp(-ft/_tau)*(_f0*cosh(dgt)+_f1*sinh(dgt)+_f2*cos(dmt)+_f3*sin(dmt));
    if(f < 0) {
      std::cout << "RooBDecay::generateEvent(" << GetName() << ") ERROR: PDF value less than zero" << std::endl;
      ::abort();
    }
    double w = 1.001*exp(-ft*gammamin)*(std::abs(_f0)+std::abs(_f1)+sqrt(_f2*_f2+_f3*_f3));
    if(w < f) {
      std::cout << "RooBDecay::generateEvent(" << GetName() << ") ERROR: Envelope function less than p.d.f. " << std::endl;
      std::cout << _f0 << std::endl;
      std::cout << _f1 << std::endl;
      std::cout << _f2 << std::endl;
      std::cout << _f3 << std::endl;
      ::abort();
    }
    if(w*RooRandom::uniform() > f) continue;
    _t = t;
    break;
  }
}
