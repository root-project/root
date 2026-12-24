/// \cond ROOFIT_INTERNAL

/*
 * Project: RooFit
 * Authors:
 *   Jonas Rembser, CERN 2022
 *
 * Copyright (c) 2022, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#ifndef RooFit_BatchModeDataHelpers_h
#define RooFit_BatchModeDataHelpers_h

#include <RooFit/EvalContext.h>

#include <ROOT/RSpan.hxx>

#include <functional>
#include <map>
#include <stack>
#include <vector>

class RooAbsData;
class RooAbsReal;

namespace RooFit::BatchModeDataHelpers {

std::map<RooFit::Detail::DataKey, std::span<const double>>
getDataSpans(RooAbsData const &data, std::string const &rangeName, RooAbsReal const *model, bool skipZeroWeights,
             bool takeGlobalObservablesFromData, std::stack<std::vector<double>> &buffers);

// Return a mask in the original dataset's row order. An empty mask means there was no fit range.
std::vector<bool>
getRangeSelection(RooAbsData const &data, std::string const &rangeName, RooAbsReal const *model, bool skipZeroWeights);

std::map<RooFit::Detail::DataKey, std::size_t>
determineOutputSizes(RooAbsArg const &topNode, std::function<int(RooFit::Detail::DataKey)> const &inputSizeFunc);

} // namespace RooFit::BatchModeDataHelpers

#endif

/// \endcond
