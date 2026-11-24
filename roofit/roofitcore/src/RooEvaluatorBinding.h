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

#ifndef RooFit_RooEvaluatorBinding_h
#define RooFit_RooEvaluatorBinding_h

#include <RooArgSet.h>
#include <RooRealBinding.h>

#include <memory>
#include <utility>
#include <vector>

class RooAbsCategoryLValue;

namespace RooFit {

class Evaluator;

namespace Detail {

/// Evaluates a function at the current values of its variables with the
/// RooFit::Evaluator, on a copy of the function that is compiled for a
/// normalization set. Unlike repeated getVal() calls, this doesn't recompute
/// nodes whose inputs didn't change since the last call, like normalization
/// integrals when only the observables change.
class ScalarEvaluator {
public:
   static std::unique_ptr<ScalarEvaluator> create(RooAbsReal const &func, RooArgSet const &normSet);

   ~ScalarEvaluator();

   double eval();
   RooAbsReal const &compiled() const { return *_compiled; }

private:
   ScalarEvaluator() = default;

   std::unique_ptr<RooAbsReal> _compiled;
   std::unique_ptr<RooFit::Evaluator> _evaluator;
   // Categories of the original function and their private copies in the
   // compiled function. A category can only be used by one Evaluator at a time.
   std::vector<std::pair<RooAbsCategoryLValue const *, RooAbsCategoryLValue *>> _categories;
};

/// A RooRealBinding that evaluates the function with a ScalarEvaluator.
class EvaluatorBinding : public RooRealBinding {
public:
   /// Returns an EvaluatorBinding, or a RooRealBinding for functions that the
   /// ScalarEvaluator doesn't support.
   static std::unique_ptr<RooRealBinding> create(const RooAbsReal &func, const RooArgSet &vars,
                                                 const RooArgSet *nset = nullptr, bool clipInvalid = false,
                                                 const TNamed *rangeName = nullptr);
   /// Returns a copy of `other` for another normalization set, which is an
   /// EvaluatorBinding again if `other` is one.
   static std::unique_ptr<RooRealBinding> copy(const RooRealBinding &other, const RooArgSet *nset);

   ~EvaluatorBinding() override;

   double operator()(const double xvector[]) const override;

private:
   EvaluatorBinding(const RooAbsReal &func, const RooArgSet &vars, const RooArgSet *nset, bool clipInvalid,
                    const TNamed *rangeName, std::unique_ptr<ScalarEvaluator> evaluator);

   std::unique_ptr<ScalarEvaluator> _evaluator;
};

} // namespace Detail
} // namespace RooFit

#endif
