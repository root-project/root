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

#include "RooFit/BatchModeDataHelpers.h"

#include <RooAbsData.h>
#include <RooCategory.h>
#include <RooDataHist.h>
#include <RooRealVar.h>
#include <RooSimultaneous.h>

#include "RooFitImplHelpers.h"
#include "RooFit/Detail/RooNLLVarNew.h"

#include <ROOT/StringUtils.hxx>

#include <algorithm>
#include <numeric>

namespace {

// To avoid deleted move assignment.
template <class T>
void assignSpan(std::span<T> &to, std::span<T> const &from)
{
   to = from;
}

using ChannelData = std::vector<std::pair<std::string, RooAbsData const *>>;

std::map<RooFit::Detail::DataKey, std::span<const double>>
getSingleDataSpans(RooAbsData const &data, std::string_view rangeName, RooArgSet const &modelVars,
                   std::string const &prefix, ChannelData const &datasets, std::stack<std::vector<double>> &buffers,
                   bool skipZeroWeights, std::vector<bool> *selectedRows)
{
   std::map<RooFit::Detail::DataKey, std::span<const double>> dataSpans; // output variable

   auto &nameReg = RooNameReg::instance();

   auto insert = [&](const char *key, std::span<const double> span) {
      const TNamed *namePtr = nameReg.constPtr((prefix + key).c_str());
      dataSpans[namePtr] = span;
   };

   std::size_t nEvents = static_cast<size_t>(data.numEntries());

   auto weight = data.getWeightBatch(0, nEvents, /*sumW2=*/false);
   auto weightSumW2 = data.getWeightBatch(0, nEvents, /*sumW2=*/true);

   std::vector<bool> hasZeroWeight;
   hasZeroWeight.resize(nEvents);
   std::size_t nNonZeroWeight = 0;

   // Add weights to the datamap. They should have the names expected by the
   // RooNLLVarNew. We also add the sumW2 weights here under a different name,
   // so we can apply the sumW2 correction by easily swapping the spans.
   {
      buffers.emplace();
      auto &buffer = buffers.top();
      buffers.emplace();
      auto &bufferSumW2 = buffers.top();
      buffer.reserve(nEvents);
      bufferSumW2.reserve(nEvents);
      for (std::size_t i = 0; i < nEvents; ++i) {
         if (weight.empty()) {
            // No weights in the dataset imply a constant weight of one
            buffer.push_back(1.0);
            bufferSumW2.push_back(1.0);
            ++nNonZeroWeight;
         } else if (!skipZeroWeights || weight[i] != 0) {
            buffer.push_back(weight[i]);
            bufferSumW2.push_back(weightSumW2[i]);
            ++nNonZeroWeight;
         } else {
            hasZeroWeight[i] = true;
         }
      }
      assignSpan(weight, {buffer.data(), nNonZeroWeight});
      assignSpan(weightSumW2, {bufferSumW2.data(), nNonZeroWeight});
      insert(RooFit::Detail::RooNLLVarNew::weightVarName, weight);
      insert(RooFit::Detail::RooNLLVarNew::weightVarNameSumW2, weightSumW2);
   }

   // For RooDataHist datasets, also publish per-bin volumes and asymmetric
   // Poisson errors. These are consumed by the chi2 evaluation path in
   // RooNLLVarNew.
   if (auto const *dataHist = dynamic_cast<RooDataHist const *>(&data)) {
      auto binVolumes = dataHist->binVolumes(0, static_cast<std::size_t>(data.numEntries()));
      buffers.emplace();
      auto &bufferBinVol = buffers.top();
      bufferBinVol.reserve(nNonZeroWeight);
      buffers.emplace();
      auto &bufferErrLo = buffers.top();
      bufferErrLo.reserve(nNonZeroWeight);
      buffers.emplace();
      auto &bufferErrHi = buffers.top();
      bufferErrHi.reserve(nNonZeroWeight);

      auto *dataHistMutable = const_cast<RooDataHist *>(dataHist);
      for (std::size_t i = 0; i < binVolumes.size(); ++i) {
         if (hasZeroWeight[i]) {
            continue;
         }
         bufferBinVol.push_back(binVolumes[i]);
         dataHistMutable->get(static_cast<int>(i));
         double lo = 0.0;
         double hi = 0.0;
         dataHistMutable->weightError(lo, hi, RooAbsData::Poisson);
         bufferErrLo.push_back(lo);
         bufferErrHi.push_back(hi);
      }
      insert(RooFit::Detail::RooNLLVarNew::binVolumeVarName, {bufferBinVol.data(), bufferBinVol.size()});
      insert(RooFit::Detail::RooNLLVarNew::weightErrorLoVarName, {bufferErrLo.data(), bufferErrLo.size()});
      insert(RooFit::Detail::RooNLLVarNew::weightErrorHiVarName, {bufferErrHi.data(), bufferErrHi.size()});
   }

   // Get the real-valued batches and cast the also to double branches to put in
   // the data map
   for (auto const &item : data.getBatches(0, nEvents)) {

      std::span<const double> span{item.second};

      buffers.emplace();
      auto &buffer = buffers.top();
      buffer.reserve(nNonZeroWeight);

      for (std::size_t i = 0; i < nEvents; ++i) {
         if (!hasZeroWeight[i]) {
            buffer.push_back(span[i]);
         }
      }
      insert(item.first->GetName(), {buffer.data(), buffer.size()});
   }

   // Get the category batches and cast the also to double branches to put in
   // the data map
   for (auto const &item : data.getCategoryBatches(0, nEvents)) {

      std::span<const RooAbsCategory::value_type> intSpan{item.second};

      buffers.emplace();
      auto &buffer = buffers.top();
      buffer.reserve(nNonZeroWeight);

      for (std::size_t i = 0; i < nEvents; ++i) {
         if (!hasZeroWeight[i]) {
            buffer.push_back(static_cast<double>(intSpan[i]));
         }
      }
      insert(item.first->GetName(), {buffer.data(), buffer.size()});
   }

   nEvents = nNonZeroWeight;

   // Select events using the same ranges as the model normalization. A dataset
   // created independently can have different ranges on a same-named column.
   if (!rangeName.empty()) {
      // figure out which events are in the range
      std::vector<bool> isInRange(nEvents, false);
      for (auto const &range : ROOT::Split(rangeName, ",")) {
         std::vector<bool> isInSubRange(nEvents, true);
         for (auto *column : dynamic_range_cast<RooAbsRealLValue *>(*data.get())) {
            if (!column)
               continue;
            const std::string name = prefix + column->GetName();
            auto *observable = dynamic_cast<RooAbsRealLValue *>(modelVars.find(name.c_str()));
            if (!observable) {
               // Other channels' observables contain placeholders in this channel.
               // A column used by no channel can still define a cut on the data.
               if (std::any_of(datasets.begin(), datasets.end(), [&](auto const &channel) {
                      return modelVars.find((channel.first + column->GetName()).c_str()) != nullptr;
                   }))
                  continue;
               observable = column;
            }
            observable->inRange(dataSpans.at(nameReg.constPtr(name.c_str())), range, isInSubRange);
         }
         for (std::size_t i = 0; i < isInSubRange.size(); ++i) {
            isInRange[i] = isInRange[i] || isInSubRange[i];
         }
      }

      if (selectedRows) {
         selectedRows->assign(hasZeroWeight.size(), false);
         std::size_t filteredIndex = 0;
         for (std::size_t i = 0; i < hasZeroWeight.size(); ++i) {
            if (!hasZeroWeight[i])
               (*selectedRows)[i] = isInRange[filteredIndex++];
         }
         return {};
      }

      // reset the number of events
      nEvents = std::accumulate(isInRange.begin(), isInRange.end(), 0);

      // All spans here are per-event, even for a single entry. Global
      // observables are added after range selection.
      for (auto const &item : dataSpans) {
         auto const &allValues = item.second;
         buffers.emplace(nEvents);
         double *buffer = buffers.top().data();
         std::size_t j = 0;
         for (std::size_t i = 0; i < isInRange.size(); ++i) {
            if (isInRange[i]) {
               buffer[j] = allValues[i];
               ++j;
            }
         }
         assignSpan(dataSpans[item.first], {buffer, nEvents});
      }
   }

   return dataSpans;
}

} // namespace

static std::map<RooFit::Detail::DataKey, std::span<const double>>
getDataSpansImpl(RooAbsData const &data, std::string const &rangeName, RooAbsReal const *model, bool skipZeroWeights,
                 bool takeGlobalObservablesFromData, std::stack<std::vector<double>> &buffers,
                 std::vector<bool> *selectedRows);

////////////////////////////////////////////////////////////////////////////////
/// Extract all content from a RooFit datasets as a map of spans.
/// Spans with the weights and squared weights will be also stored in the map,
/// keyed with the names `_weight` and the `_weight_sumW2`. If the dataset is
/// unweighted, both weight spans contain `1.0` for each selected entry.
///
/// \return A `std::map` with spans keyed to name pointers.
/// \param[in] data The input dataset.
/// \param[in] rangeName Select only entries from the data in a given range
///            (empty string for no range).
/// \param[in] model The model defining the fit ranges. For simultaneous PDFs,
///            split the dataset and prefix the spans with the channel name.
/// \param[in] skipZeroWeights Skip entries with zero weight when filling the
///            data spans. Be very careful with enabling it, because the user
///            might not expect that the batch results are not aligned with the
///            original dataset anymore!
/// \param[in] takeGlobalObservablesFromData Take also the global observables
///            stored in the dataset.
/// \param[in] buffers Pass here an empty stack of `double` vectors, which will
///            be used as memory for the data if the memory in the dataset
///            object can't be used directly (e.g. because you used the range
///            selection or the splitting by categories).
std::map<RooFit::Detail::DataKey, std::span<const double>>
RooFit::BatchModeDataHelpers::getDataSpans(RooAbsData const &data, std::string const &rangeName,
                                           RooAbsReal const *model, bool skipZeroWeights,
                                           bool takeGlobalObservablesFromData, std::stack<std::vector<double>> &buffers)
{
   return getDataSpansImpl(data, rangeName, model, skipZeroWeights, takeGlobalObservablesFromData, buffers, nullptr);
}

static std::map<RooFit::Detail::DataKey, std::span<const double>>
getDataSpansImpl(RooAbsData const &data, std::string const &rangeName, RooAbsReal const *model, bool skipZeroWeights,
                 bool takeGlobalObservablesFromData, std::stack<std::vector<double>> &buffers,
                 std::vector<bool> *selectedRows)
{
   RooArgSet modelVars;
   if (model && !rangeName.empty())
      model->leafNodeServerList(&modelVars);

   auto const *simPdf = dynamic_cast<RooSimultaneous const *>(model);
   // If the index category is not among the data columns, the RooSimultaneous
   // doesn't split the data into channels but acts as a "switch" selecting the
   // component given by the current index state (analogous to RooMultiPdf).
   // The data is then loaded like for any ordinary pdf.
   if (simPdf && !simPdf->indexCatIsObservable(*data.get())) {
      simPdf = nullptr;
   }

   ChannelData datasets;
   std::vector<bool> isBinnedL;
   bool splitRange = false;

   // The split datasets need to be kept alive because the datamap points to their content
   std::vector<std::unique_ptr<RooAbsData>> splitDataSets;

   RooHelpers::SplitDataRows splitRows;
   if (simPdf) {
      if (selectedRows)
         selectedRows->assign(data.numEntries(), false);
      splitDataSets = RooHelpers::splitData(data, *simPdf, true, selectedRows ? &splitRows : nullptr);
      for (auto const &d : splitDataSets) {
         RooAbsPdf *simComponent = simPdf->getPdf(d->GetName());
         // If there is no PDF for that component, we also don't need to fill the data
         if (!simComponent) {
            continue;
         }
         datasets.emplace_back(std::string("_") + d->GetName() + "_", d.get());
         isBinnedL.emplace_back(simComponent->getAttribute("BinnedLikelihoodActive"));
      }
      splitRange = simPdf->getAttribute("SplitRange");
   } else {
      datasets.emplace_back("", &data);
      isBinnedL.emplace_back(false);
   }

   std::map<RooFit::Detail::DataKey, std::span<const double>> dataSpans; // output variable

   for (std::size_t iData = 0; iData < datasets.size(); ++iData) {
      auto const &toAdd = datasets[iData];
      std::vector<bool> selectedSubsetRows;
      std::stack<std::vector<double>> selectionBuffers;
      auto spans = getSingleDataSpans(
         *toAdd.second, RooHelpers::getRangeNameForSimComponent(rangeName, splitRange, toAdd.second->GetName()),
         modelVars, toAdd.first, datasets, selectedRows ? selectionBuffers : buffers,
         skipZeroWeights && !isBinnedL[iData], selectedRows && simPdf ? &selectedSubsetRows : selectedRows);
      if (selectedRows && simPdf) {
         // The likelihood has no term for channels excluded by a category range.
         const auto *category = dynamic_cast<RooCategory const *>(&simPdf->indexCat());
         const char *label = toAdd.second->GetName();
         if (!category || category->isStateInRange(rangeName.c_str(), category->lookupIndex(label))) {
            auto rows = splitRows.find(toAdd.second);
            if (rows != splitRows.end()) {
               for (auto const &row : rows->second)
                  (*selectedRows)[row.originalIndex] = selectedSubsetRows[row.subsetIndex];
            }
         }
      }
      for (auto const &item : spans) {
         dataSpans.insert(item);
      }
   }

   if (takeGlobalObservablesFromData && data.getGlobalObservables()) {
      buffers.emplace();
      auto &buffer = buffers.top();
      buffer.reserve(data.getGlobalObservables()->size());
      for (auto *arg : static_range_cast<RooRealVar const *>(*data.getGlobalObservables())) {
         buffer.push_back(arg->getVal());
         assignSpan(dataSpans[arg], {&buffer.back(), 1});
      }
   }

   return dataSpans;
}

std::vector<bool> RooFit::BatchModeDataHelpers::getRangeSelection(RooAbsData const &data, std::string const &rangeName,
                                                                  RooAbsReal const *model, bool skipZeroWeights)
{
   std::vector<bool> selectedRows;
   if (!rangeName.empty()) {
      std::stack<std::vector<double>> buffers;
      getDataSpansImpl(data, rangeName, model, skipZeroWeights, false, buffers, &selectedRows);
   }
   return selectedRows;
}

////////////////////////////////////////////////////////////////////////////////
/// Figure out the output size for each node in the computation graph that
/// leads up to the top node, given some vector data as an input. The input
/// data spans are in general not of the same size, for example in the case of
/// a simultaneous fit.
///
/// \return A `std::map` with output sizes for each node in the computation graph.
/// \param[in] topNode The top node of the computation graph.
/// \param[in] inputSizeFunc A function to get the input sizes.
std::map<RooFit::Detail::DataKey, std::size_t>
RooFit::BatchModeDataHelpers::determineOutputSizes(RooAbsArg const &topNode,
                                                   std::function<int(RooFit::Detail::DataKey)> const &inputSizeFunc)
{
   std::map<RooFit::Detail::DataKey, std::size_t> output;

   RooArgSet serverSet;
   RooHelpers::getSortedComputationGraph(topNode, serverSet);

   for (RooAbsArg *arg : serverSet) {
      int inputSize = inputSizeFunc(arg);
      // The size == -1 encodes that the input doesn't come from an array
      // input.
      if (inputSize != -1) {
         output[arg] = inputSize;
      }
   }

   for (RooAbsArg *arg : serverSet) {
      std::size_t size = 1;
      if (output.find(arg) != output.end()) {
         continue;
      }
      if (!arg->isReducerNode()) {
         for (RooAbsArg *server : arg->servers()) {
            if (server->isValueServer(*arg)) {
               std::size_t inputSize = output.at(server);
               if (inputSize != 1) {
                  // If the input if from an external array, the output will
                  // adopt its size and we can stop the checking of other
                  // servers.
                  size = inputSize;
                  break;
               }
            }
         }
      }
      output[arg] = size;
   }

   return output;
}

/// \endcond
