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

#include "RooEvaluatorBinding.h"

#include <RooAbsCachedPdf.h>
#include <RooAbsCachedReal.h>
#include <RooAbsCategoryLValue.h>
#include <RooAbsRealLValue.h>
#include <RooDerivative.h>
#include <RooEvaluatorWrapper.h>
#include <RooFit/Detail/NormalizationHelpers.h>
#include <RooFit/Evaluator.h>
#include <RooProfileLL.h>
#include <RooRealVar.h>

#include <cmath>

namespace RooFit::Detail {

namespace {

/// Nodes that need to be evaluated with getVal():
///   * Nodes that evaluate their servers again with other inputs, which
///     doesn't work in the RooFit::Evaluator: it hands them the values of
///     their servers that it computed itself.
///   * Nodes that wrap their own Evaluator, as there is nothing to gain.
///   * Nodes that cache their values for the current parameters already. The
///     compiled copy would have to fill its cache again.
bool needsGetVal(RooAbsArg const &arg)
{
   return dynamic_cast<RooDerivative const *>(&arg) || dynamic_cast<RooProfileLL const *>(&arg) ||
          dynamic_cast<RooFit::Experimental::RooEvaluatorWrapper const *>(&arg) ||
          dynamic_cast<RooAbsCachedPdf const *>(&arg) || dynamic_cast<RooAbsCachedReal const *>(&arg);
}

} // namespace

/// Returns a ScalarEvaluator for `func` normalized over `normSet`, or a
/// nullptr if the function can't be evaluated with the RooFit::Evaluator.
std::unique_ptr<ScalarEvaluator> ScalarEvaluator::create(RooAbsReal const &func, RooArgSet const &normSet)
{
   RooArgSet origNodes;
   func.treeNodeServerList(&origNodes);
   for (RooAbsArg *node : origNodes) {
      // Nodes that are already compiled would not be cloned by the
      // compilation, and the Evaluator would modify them.
      if (needsGetVal(*node) || node->getAttribute("_COMPILED")) {
         return nullptr;
      }
   }

   // Compile such that the RooRealVars are shared with the original function,
   // so the compiled function sees the values that are set to them. The
   // categories are cloned, because they get a data token from the Evaluator,
   // which would collide with other Evaluators that use the same categories.
   // They are synchronized before each evaluation.
   //
   // Like getVal(), only normalize over the variables in the normalization
   // set that the function depends on.
   RooArgSet funcNormSet;
   func.getObservables(&normSet, funcNormSet);
   RooFit::Detail::CompileContext ctx{funcNormSet};
   ctx.setShareVariables(true);
   std::unique_ptr<ScalarEvaluator> out{new ScalarEvaluator};
   out->_compiled.reset(static_cast<RooAbsReal *>(func.compileForNormSet(funcNormSet, ctx).release()));

   RooArgSet origLeaves;
   func.leafNodeServerList(&origLeaves);
   RooArgSet compiledLeaves;
   out->_compiled->leafNodeServerList(&compiledLeaves);
   for (RooAbsArg *leaf : compiledLeaves) {
      if (!leaf->isFundamental()) {
         continue;
      }
      const bool isVariable = dynamic_cast<RooRealVar const *>(leaf);
      // Private copies of variables that are only shape servers are fine,
      // like the factorizing variables of a RooRealIntegral, of which only
      // the range is used.
      if (isVariable && (origLeaves.containsInstance(*leaf) || leaf->valueClients().empty())) {
         continue;
      }
      auto *cat = dynamic_cast<RooAbsCategoryLValue *>(leaf);
      auto *origCat = dynamic_cast<RooAbsCategoryLValue const *>(origLeaves.find(leaf->GetName()));
      if (!isVariable && cat && origCat && origCat != cat) {
         out->_categories.emplace_back(origCat, cat);
         continue;
      }
      // A leaf that would not follow the original function, like the renamed
      // channel observables of a RooSimultaneous that is compiled with its
      // index category as an observable.
      return nullptr;
   }

   out->_evaluator = std::make_unique<RooFit::Evaluator>(*out->_compiled);

   return out;
}

ScalarEvaluator::~ScalarEvaluator() = default;

/// Evaluate the function at the current values of its variables.
double ScalarEvaluator::eval()
{
   for (auto &[orig, copy] : _categories) {
      if (copy->getCurrentIndex() != orig->getCurrentIndex()) {
         copy->setIndex(orig->getCurrentIndex(), false);
      }
   }
   const double value = _evaluator->run()[0];
   // Like RooAbsReal::traceEval(), which is not called by the Evaluator.
   if (std::isnan(value)) {
      _compiled->logEvalError("function value is NAN");
   }
   return value;
}

std::unique_ptr<RooRealBinding> EvaluatorBinding::create(const RooAbsReal &func, const RooArgSet &vars,
                                                         const RooArgSet *nset, bool clipInvalid,
                                                         const TNamed *rangeName)
{
   if (auto evaluator = ScalarEvaluator::create(func, nset ? *nset : RooArgSet{})) {
      return std::unique_ptr<RooRealBinding>{
         new EvaluatorBinding(func, vars, nset, clipInvalid, rangeName, std::move(evaluator))};
   }
   return std::make_unique<RooRealBinding>(func, vars, nset, clipInvalid, rangeName);
}

std::unique_ptr<RooRealBinding> EvaluatorBinding::copy(const RooRealBinding &other, const RooArgSet *nset)
{
   if (auto *otherEval = dynamic_cast<EvaluatorBinding const *>(&other)) {
      RooArgSet vars;
      for (RooAbsRealLValue *var : otherEval->_vars) {
         vars.add(*var);
      }
      return create(*otherEval->_func, vars, nset ? nset : otherEval->_nset, otherEval->_clipInvalid,
                    otherEval->_rangeName);
   }
   return std::make_unique<RooRealBinding>(other, nset);
}

EvaluatorBinding::EvaluatorBinding(const RooAbsReal &func, const RooArgSet &vars, const RooArgSet *nset,
                                   bool clipInvalid, const TNamed *rangeName,
                                   std::unique_ptr<ScalarEvaluator> evaluator)
   : RooRealBinding(func, vars, nset, clipInvalid, rangeName), _evaluator(std::move(evaluator))
{
}

EvaluatorBinding::~EvaluatorBinding() = default;

double EvaluatorBinding::operator()(const double xvector[]) const
{
   _ncall++;
   loadValues(xvector);
   return _xvecValid ? _evaluator->eval() : 0.;
}

} // namespace RooFit::Detail
