// Author: Enrico Guiraud, CERN 10/2021

/*************************************************************************
 * Copyright (C) 1995-2021, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_RDF_RVARIATION
#define ROOT_RDF_RVARIATION

#include "ColumnReaderUtils.hxx"
#include "RColumnReaderBase.hxx"
#include "RLoopManager.hxx"
#include "RVariationBase.hxx"

#include <string_view>
#include <ROOT/TypeTraits.hxx>
#include <Rtypes.h> // R__CLING_PTRCHECK, Long64_t

#include <array>
#include <deque>
#include <map>
#include <string>
#include <type_traits> // std::is_same, std::conditional_t
#include <utility>     // std::index_sequence
#include <vector>

class TTreeReader;

namespace ROOT {

namespace RDF {
class RDataSource;
}

namespace Internal {
namespace RDF {

using namespace ROOT::TypeTraits;

/// @name Helper functions for the case of a single column being varied.
///@{
template <typename T>
bool ResultsSizeEq(const T &results, std::size_t expected, std::size_t nColumns, std::true_type /*isSingleColumn*/)
{
   assert(nColumns == 1);
   (void)nColumns;

   return results.size() == expected;
}

template <typename T>
std::size_t GetNVariations(const RVec<T> &results)
{
   return results.size();
}

template <typename T>
void ResizeResults(ROOT::RVec<ROOT::RVec<T>> &results, std::size_t /*nCols*/, std::size_t nVariations,
                   std::size_t maxBulkSize)
{
   results.resize(nVariations);
   for (auto &bulkValues : results)
      bulkValues.resize(maxBulkSize);
}

/// Assign into fLastResults[slot] without changing the addresses of its elements (we gave those addresses away in
/// GetBulkBeginPtrAndContentSize). The callee is responsible of making sure that `resStorage` has the correct size.
template <typename T>
void AssignResults(ROOT::RVec<ROOT::RVec<T>> &resStorage, ROOT::RVec<T> &&tmpResults, std::size_t entryInBulk)
{
   const auto nVariations = resStorage.size(); // we have already checked that tmpResults has the same size

   for (auto i = 0u; i < nVariations; ++i)
      resStorage[i][entryInBulk] = std::move(tmpResults[i]);
}

template <typename T>
std::pair<void *, std::size_t>
GetBulkBeginPtrAndContentSizeHelper(ROOT::RVec<ROOT::RVec<T>> &v, std::size_t /*colIdx*/, std::size_t varIdx)
{
   return std::make_pair(static_cast<void *>(v[varIdx].data()), sizeof(T));
}
///@}

/// @name Helper functions for the case of multiple columns being varied simultaneously.
///@{
template <typename T>
bool ResultsSizeEq(const T &results, std::size_t expected, std::size_t /*nColumns*/, std::false_type /*isSingleColumn*/)
{
   return std::all_of(results.begin(), results.end(),
                      [expected](const auto &inner) { return inner.size() == expected; });
}

template <typename T>
std::size_t GetNVariations(const std::vector<ROOT::RVec<T>> &results)
{
   assert(!results.empty());
   return results[0].size();
}

template <typename T>
void ResizeResults(std::vector<ROOT::RVec<ROOT::RVec<T>>> &results, std::size_t nCols, std::size_t nVariations,
                   std::size_t maxBulkSize)
{
   results.resize(nCols);
   for (auto &rvecOverVariations : results) {
      rvecOverVariations.resize(nVariations);
      for (auto &bulkValues : rvecOverVariations)
         bulkValues.resize(maxBulkSize);
   }
}

// The callee is responsible of making sure that `resStorage` has the correct outer and inner sizes.
template <typename T>
void AssignResults(std::vector<ROOT::RVec<ROOT::RVec<T>>> &resStorage, ROOT::RVec<ROOT::RVec<T>> &&tmpResults,
                   std::size_t entryInBulk)
{
   const auto nCols = resStorage.size();
   const auto nVariations = resStorage[0].size();
   for (auto colIdx = 0u; colIdx < nCols; ++colIdx)
      for (auto varIdx = 0u; varIdx < nVariations; ++varIdx)
         resStorage[colIdx][varIdx][entryInBulk] = std::move(tmpResults[colIdx][varIdx]);
}

template <typename T>
std::pair<void *, std::size_t>
GetBulkBeginPtrAndContentSizeHelper(std::vector<ROOT::RVec<ROOT::RVec<T>>> &v, std::size_t colIdx, std::size_t varIdx)
{
   return std::make_pair(static_cast<void *>(v[colIdx][varIdx].data()), sizeof(T));
}
///@}

template <typename VaryExpressionRet_t, bool IsSingleColumn>
struct ColumnType {
};

template <typename T>
struct ColumnType<ROOT::RVec<T>, true> {
   using type = T;
};

template <typename T>
struct ColumnType<ROOT::RVec<ROOT::RVec<T>>, false> {
   using type = T;
};

/// When varying a single column, Ret_t is RVec<T> and ColumnType_t is T.
/// When varying multiple columns, Ret_t is RVec<RVec<T>> and ColumnType_t is T.
template <bool IsSingleColumn, typename Ret_t>
using ColumnType_t = typename ColumnType<Ret_t, IsSingleColumn>::type;

template <typename F, bool IsSingleColumn>
class R__CLING_PTRCHECK(off) RVariation final : public RVariationBase {
   using ColumnTypes_t = typename CallableTraits<F>::arg_types;
   using TypeInd_t = std::make_index_sequence<ColumnTypes_t::list_size>;
   using Ret_t = typename CallableTraits<F>::ret_type;
   using VariedCol_t = ColumnType_t<IsSingleColumn, Ret_t>;
   using BulkValues_t = std::conditional_t<IsSingleColumn, ROOT::RVec<ROOT::RVec<VariedCol_t>>,
                                           std::vector<ROOT::RVec<ROOT::RVec<VariedCol_t>>>>;
   using ValuesPerSlot_t = std::vector<BulkValues_t>;

   F fExpression;
   /// Per-slot storage for varied column values (for one or multiple columns depending on IsSingleColumn).
   /// Dimensions from inner to outer: bulk idx, variation idx[, column idx], slot idx.
   ValuesPerSlot_t fCachedResultsPerSlot;

   /// Column readers per slot and per input column
   std::vector<std::array<RColumnReaderBase *, ColumnTypes_t::list_size>> fValues;

   template <typename ColType>
   auto GetValueChecked(unsigned int slot, std::size_t readerIdx, std::uint64_t bulkBeginEntry, std::size_t entryInBulk)
      -> ColType &
   {
      if (auto *val = fValues[slot][readerIdx]->template TryGet<ColType>(entryInBulk))
         return *val;
      ROOT::Internal::RDF::ThrowMissingValueError("Variation", fColNames[readerIdx],
                                                  std::to_string(bulkBeginEntry + entryInBulk));
   }

   template <typename... ColTypes, std::size_t... S>
   void UpdateHelper(unsigned int slot, std::uint64_t bulkBeginEntry, std::size_t entryInBulk, TypeList<ColTypes...>,
                     std::index_sequence<S...>)
   {
      // fExpression must return an RVec<T>
      auto &&results = fExpression(GetValueChecked<ColTypes>(slot, S, bulkBeginEntry, entryInBulk)...);
      (void)entryInBulk; // avoid unused parameter warnings (gcc 12.1)
      (void)bulkBeginEntry;

      if (!ResultsSizeEq(results, fVariationNames.size(), fColNames.size(),
                         std::integral_constant<bool, IsSingleColumn>{})) {
         std::string variationName = fVariationNames[0].substr(0, fVariationNames[0].find_first_of(':'));
         throw std::runtime_error("The evaluation of the expression for variation \"" + variationName +
                                  "\" resulted in " + std::to_string(GetNVariations(results)) + " values, but " +
                                  std::to_string(fVariationNames.size()) + " were expected.");
      }

      AssignResults(fCachedResultsPerSlot[slot * RDFInternal::CacheLineStep<BulkValues_t>()], std::move(results),
                    entryInBulk);
   }

public:
   RVariation(const std::vector<std::string> &colNames, std::string_view variationName, F expression,
              const std::vector<std::string> &variationTags, std::string_view type, const RColumnRegister &defines,
              RLoopManager &lm, const ColumnNames_t &inputColNames)
      : RVariationBase(colNames, variationName, variationTags, type, defines, lm, inputColNames),
        fExpression(std::move(expression)),
        fCachedResultsPerSlot(lm.GetNSlots() * RDFInternal::CacheLineStep<BulkValues_t>()),
        fValues(lm.GetNSlots())
   {
      fLoopManager->Register(this);

      auto nSlots = lm.GetNSlots();
      for (decltype(nSlots) i = 0; i < nSlots; ++i) {
         auto &cachedResultsForThisSlot = fCachedResultsPerSlot[i * RDFInternal::CacheLineStep<BulkValues_t>()];
         ResizeResults(cachedResultsForThisSlot, colNames.size(), variationTags.size(), lm.GetMaxBulkSize());
      }
   }

   RVariation(const RVariation &) = delete;
   RVariation &operator=(const RVariation &) = delete;
   ~RVariation() { fLoopManager->Deregister(this); }

   void InitSlot(TTreeReader *r, unsigned int slot) final
   {
      RColumnReadersInfo info{fInputColumns, fColumnRegister, fIsDefine.data(), *fLoopManager};
      fValues[slot] = GetColumnReaders(slot, r, ColumnTypes_t{}, info);
      fMaskPerSlot[slot * RDFInternal::CacheLineStep<RDFInternal::RMaskedEntryRange>()] =
         ROOT::Internal::RDF::RMaskedEntryRange{0, false, std::numeric_limits<std::uint64_t>::max()};
   }

   /// Return the (type-erased) address of the beginning of the bulk of values for one variation of one column, as well
   /// as the size of each value. The pointer can be safely cast back to a T*, and using the size readers can move to
   /// the correct location of the type-erased array, i.e. static_cast<T *>(ret.first + N * ret.second) will give a
   /// pointer of the correct type to the value of the specific variation for the column at position N in the bulk
   std::pair<void *, std::size_t>
   GetBulkBeginPtrAndContentSize(unsigned int slot, const std::string &column, const std::string &variation) final
   {
      const auto colIt = std::find(fColNames.begin(), fColNames.end(), column);
      assert(colIt != fColNames.end());
      const auto colIdx = std::distance(fColNames.begin(), colIt);

      const auto varIt = std::find(fVariationNames.begin(), fVariationNames.end(), variation);
      assert(varIt != fVariationNames.end());
      const auto varIdx = std::distance(fVariationNames.begin(), varIt);

      return GetBulkBeginPtrAndContentSizeHelper(
         fCachedResultsPerSlot[slot * RDFInternal::CacheLineStep<BulkValues_t>()], colIdx, varIdx);
   }

   /// Update the value at the address returned by GetBulkBeginPtrAndContentSize with the content corresponding to the
   /// given mask
   void Update(unsigned int slot, const ROOT::Internal::RDF::RMaskedEntryRange &mask) final
   {
      auto &thisNodeMask = fMaskPerSlot[slot * RDFInternal::CacheLineStep<RDFInternal::RMaskedEntryRange>()];
      // New bulk of entries
      if (thisNodeMask.GetFirstEntry() != mask.GetFirstEntry()) {
         thisNodeMask.SetFirstEntry(mask.GetFirstEntry());
         thisNodeMask.AdoptNewMask(ROOT::RVec<bool>(mask.GetBulkSize(), false));
      }

      // Early return if this node has loaded all values contained in the input mask
      if (thisNodeMask.Mismatch(mask) == std::numeric_limits<std::size_t>::max())
         return;

      auto bulkSize = mask.GetBulkSize();
      const auto bulkBeginEntry = thisNodeMask.GetFirstEntry();
      std::for_each(fValues[slot].begin(), fValues[slot].end(), [&mask](auto *v) { v->Load(mask); });
      for (decltype(bulkSize) i = 0; i < bulkSize; ++i)
         if (mask[i] && !thisNodeMask[i])
            UpdateHelper(slot, bulkBeginEntry, i, ColumnTypes_t{}, TypeInd_t{});
      thisNodeMask.Union(mask);
   }

   const std::type_info &GetTypeId() const final { return typeid(VariedCol_t); }

   /// Clean-up operations to be performed at the end of a task.
   void FinalizeSlot(unsigned int slot) final { fValues[slot].fill(nullptr); }
};

} // namespace RDF
} // namespace Internal
} // namespace ROOT

#endif // ROOT_RDF_RVARIATION
