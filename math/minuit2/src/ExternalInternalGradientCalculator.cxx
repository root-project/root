// @(#)root/minuit2:$Id$
// Authors: M. Winkler, F. James, L. Moneta, A. Zsenei, E.G.P. Bos   2003-2017

/**********************************************************************
 *                                                                    *
 * Copyright (c) 2005 LCG ROOT Math team,  CERN/PH-SFT                *
 *                                                                    *
 **********************************************************************/

#include <vector>
#include "Minuit2/ExternalInternalGradientCalculator.h"
#include "Minuit2/FCNBase.h"
#include "Minuit2/MnUserTransformation.h"
#include "Minuit2/FunctionGradient.h"
#include "Minuit2/MinimumParameters.h"
#include "Minuit2/MnPrint.h"

namespace ROOT {
namespace Minuit2 {

namespace {

// The FCN gets and returns one entry per parameter, in the order of the external parameters. The values are in
// internal coordinates, also for the parameters that are fixed or constant.
std::vector<double> AllInternalValues(const MinimumParameters &par, const MnUserTransformation &trafo)
{
   const unsigned int npar = trafo.Parameters().size();
   std::vector<double> x(npar);
   for (unsigned int ext = 0; ext < npar; ext++) {
      const MinuitParameter &parameter = trafo.Parameter(ext);
      if (parameter.IsFixed() || parameter.IsConst())
         x[ext] = trafo.Ext2int(ext, trafo.InitialParValues()[ext]);
   }
   for (unsigned int i = 0; i < par.Vec().size(); i++)
      x[trafo.ExtOfInt(i)] = par.Vec()(i);
   return x;
}

// One entry per parameter, zero for the ones that are fixed or constant, or if there is no previous result.
std::vector<double> AllParameters(const MnAlgebraicVector &free, const MnUserTransformation &trafo)
{
   std::vector<double> all(trafo.Parameters().size());
   if (free.size() == trafo.VariableParameters()) {
      for (unsigned int i = 0; i < free.size(); i++)
         all[trafo.ExtOfInt(i)] = free(i);
   }
   return all;
}

} // namespace

FunctionGradient ExternalInternalGradientCalculator::operator()(const MinimumParameters &par) const
{
   std::vector<double> grad = fGradFunc.Gradient(AllInternalValues(par, fTransformation));
   assert(grad.size() == fTransformation.Parameters().size());

   MnAlgebraicVector v(par.Vec().size());
   for (unsigned int i = 0; i < par.Vec().size(); i++) {
      unsigned int ext = fTransformation.ExtOfInt(i);
      v(i) = grad[ext];
   }

   MnPrint print("ExternalInternalGradientCalculator");
   print.Debug("User given gradient in Minuit2", v);

   return FunctionGradient(v);
}

FunctionGradient
ExternalInternalGradientCalculator::operator()(const MinimumParameters &par, const FunctionGradient &functionGradient) const
{
   std::vector<double> previous_grad = AllParameters(functionGradient.Grad(), fTransformation);
   std::vector<double> previous_g2 = AllParameters(functionGradient.G2(), fTransformation);
   std::vector<double> previous_gstep = AllParameters(functionGradient.Gstep(), fTransformation);

   std::vector<double> grad =
      fGradFunc.GradientWithPrevResult(AllInternalValues(par, fTransformation), previous_grad.data(),
                                       previous_g2.data(), previous_gstep.data(), par.Fval());
   assert(grad.size() == fTransformation.Parameters().size());

   MnAlgebraicVector v(par.Vec().size());
   MnAlgebraicVector v_g2(par.Vec().size());
   MnAlgebraicVector v_gstep(par.Vec().size());
   for (unsigned int i = 0; i < par.Vec().size(); i++) {
      unsigned int ext = fTransformation.ExtOfInt(i);
      v(i) = grad[ext];
      v_g2(i) = previous_g2[ext];
      v_gstep(i) = previous_gstep[ext];
   }

   MnPrint print("ExternalInternalGradientCalculator");
   print.Debug("User given gradient in Minuit2", v, "g2", v_g2, "step size", v_gstep);

   return FunctionGradient(v, v_g2, v_gstep);
}

} // namespace Minuit2
} // namespace ROOT
