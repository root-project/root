/// \file ROOT/RNTupleMerger.hxx
/// \author Jakob Blomer <jblomer@cern.ch>, Max Orok <maxwellorok@gmail.com>, Alaettin Serhan Mete <amete@anl.gov>
/// \date 2020-07-08
/// \warning This is part of the ROOT 7 prototype! It will change without notice. It might trigger earthquakes. Feedback
/// is welcome!

/*************************************************************************
 * Copyright (C) 1995-2020, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_RNTupleMerger
#define ROOT_RNTupleMerger

#include <ROOT/RError.hxx>
#include <ROOT/RNTupleDescriptor.hxx>
#include <ROOT/RNTupleTypes.hxx>
#include <ROOT/RPageStorage.hxx>
#include <ROOT/TTaskGroup.hxx>
#include <Compression.h>

#include <memory>
#include <optional>

namespace ROOT {

class REntry;
class RNTuple;
class RNTupleAttrRange;

namespace Internal {

class RPageSource;
class RNTupleMergeStrategySlow;
class RNTupleAttrMergeActionsDefault;
struct RNTupleSlowMergeData;

enum class ENTupleMergingMode {
   /// The merger will discard all columns that aren't present in the prototype model (i.e. the model of the first
   /// source); also all subsequent RNTuples must contain at least all the columns that are present in the prototype
   /// model
   kFilter,
   /// The merger will refuse to merge any 2 RNTuples whose schema doesn't match exactly
   kStrict,
   /// The merger will update the output model to include all columns from all sources. Entries corresponding to columns
   /// that are not present in a source will be set to the default value of the type.
   kUnion
};

inline const char *ToString(ENTupleMergingMode mode)
{
   static const char *const kMergingModeStr[] = {"Filter", "Strict", "Union"};
   return kMergingModeStr[static_cast<int>(mode)];
}

enum class ENTupleMergeErrBehavior {
   /// The merger will abort merging as soon as an error is encountered
   kAbort,
   /// Upon errors, the merger will skip the current source and continue
   kSkip
};

enum class ENTupleMergeVersionBehavior {
   /// The merger will emit a warning when merging RNTuples with higher version than the latest supported by this
   /// ROOT version, but merging will work. Some optional features present in the source(s) may be missing from the
   /// merged RNTuple.
   kWarnOnHigherVersion,
   /// The merger will refuse to merge RNTuples with higher versions than the latest supported by this ROOT version.
   /// The merging process will abort as soon as one such source is encountered.
   kAbortOnHigherVersion
};

class RNTupleAttrMergeActions;

using RNTupleAttrMergeActionsFactory = std::function<std::unique_ptr<RNTupleAttrMergeActions>()>;

/// Set of merging options to pass to RNTupleMerger.
/// If you're using the merger through TFileMerger you need to give it string-based options instead.
/// Here is the mapping for the TFileMerger options:
///   - `"rntuple.MergingMode=(Filter|Union|...)"` -> sets fMergingMode
///   - `"rntuple.ErrBehavior=(Abort|Skip|...)"`   -> sets fErrBehavior
///   - `"rntuple.VersionBehavior=(WarnOnHigherVersion|AbortOnHigherVersion|...)"` -> sets fVersionBehavior
///   - `"rntuple.ExtraVerbose"`                   -> sets fExtraVerbose to true
/// Rules about the string-based options:
///   1. there must be no space between the separators (i.e. `.` and `=`)
///   2. all string matching is case insensitive
struct RNTupleMergeOptions {
private:
   friend class RNTupleMerger;

   // Maps { attrSetName => userMergeActions }.
   // We store factories rather than instances because we want to keep the Options struct copyable and for every
   // call to Merge() to receive a fresh instance of the Actions class.
   std::unordered_map<std::string_view, RNTupleAttrMergeActionsFactory> fUserAttrMergeActions;

public:
   /// If fCompressionSettings is empty (the default), the merger will not change the
   /// compression of any of its sources (fast merging). Otherwise, all sources will be converted to the specified
   /// compression algorithm and level.
   std::optional<std::uint32_t> fCompressionSettings;
   /// Determines how the merging treats sources with different models (\see ENTupleMergingMode).
   ENTupleMergingMode fMergingMode = ENTupleMergingMode::kFilter;
   /// Determines how the Merge function behaves upon merging errors
   ENTupleMergeErrBehavior fErrBehavior = ENTupleMergeErrBehavior::kAbort;
   /// Determines how the Merge function behaves depending on the RNTuple sources' version.
   ENTupleMergeVersionBehavior fVersionBehavior = ENTupleMergeVersionBehavior::kWarnOnHigherVersion;
   /// If true, the merger will emit further diagnostics and information.
   bool fExtraVerbose = false;

   /// Sets the user-defined merge actions associated to attribute set `attrSetName` to the type returned by `factory`.
   /// This will replace any existing actions associated to that attribute set.
   /// You can call `SetAttributeMergeActions(attrSetName, nullptr)` to remove any associated actions from the
   /// given attribute set.
   /// \return true if the attribute set already had actions that were replaced by this call, false otherwise.
   template <typename T>
   bool SetAttributeMergeActions(
      std::string_view attrSetName,
      RNTupleAttrMergeActionsFactory factory = [] { return std::unique_ptr<RNTupleAttrMergeActions>(new T()); })
   {
      static_assert(std::is_base_of_v<RNTupleAttrMergeActions, T>,
                    "actions' class must inherit from RNTupleAttrMergeActions!");
      auto [_it, noPreviousActionsExisted] = fUserAttrMergeActions.insert_or_assign(attrSetName, factory);
      return !noPreviousActionsExisted;
   }
};

/// Information regarding the current slow merge process that gets passed to the RNTupleMergeActions
struct RNTupleMergeActionContext {
   ROOT::NTupleSize_t fSourceEntryIndex = 0;
   ROOT::NTupleSize_t fDestinationEntryIndex = 0;

private:
   friend class ROOT::Internal::RNTupleMergeStrategySlow;
   friend class ROOT::Internal::RNTupleAttrMergeActionsDefault;

   // Only used internally
   ROOT::RNTupleModel *fDstModel = nullptr;
};

enum class ENTupleMergeActionResult {
   /// Don't emit this entry
   kDrop,
   /// Emit this entry, then continue
   kEmit,
   /// Emit this entry, then call the function again. The entry passed to subsequent calls will retain all
   /// the values it had during the previous call.
   kEmitMulti,
};

// clang-format off
/**
 * \class ROOT::Internal::RNTupleMergeActions
 * \ingroup NTuple
 * \brief Container for callbacks that are invoked during the "slow merge" process.
 *        This allows customizing how the merging happens entry-by-entry, enabling things like dropping individual
 *        entries from the destination RNTuple, modifying their values on the fly or creating new entries artificially.
 */
// clang-format on
class RNTupleMergeActions {
public:
   RNTupleMergeActions() = default;
   virtual ~RNTupleMergeActions() = default;

   RNTupleMergeActions(const RNTupleMergeActions &) = delete;
   RNTupleMergeActions &operator=(const RNTupleMergeActions &) = delete;
   RNTupleMergeActions(RNTupleMergeActions &&) = default;
   RNTupleMergeActions &operator=(RNTupleMergeActions &&) = default;

   /// Invoked every time an entry is merged from a source RNTuple to the destination RNTuple.
   virtual ENTupleMergeActionResult OnFill(ROOT::REntry &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kEmit;
   }

   /// Invoked at the start of each sources's merging process.
   virtual void OnSourceBegin(ROOT::REntry &, const RNTupleMergeActionContext &) {}

   /// Invoked at the end of each source's merging process.
   /// The first time this function is invoked per source the given entry contains the value of the latest entry read
   /// (which may be undefined if this source had no entries).
   /// During subsequent calls (caused by kEmitMulti), the entry will contain the previously-emitted values.
   virtual ENTupleMergeActionResult OnSourceEnd(ROOT::REntry &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kDrop;
   }

   /// Invoked at the end of the merge process, right before committing the dataset.
   /// The first time this function is invoked the given entry contains unspecified values.
   /// During subsequent calls (caused by kEmitMulti), the entry will contain the previously-emitted values.
   /// This allows appending more entries at the end of the merge.
   virtual ENTupleMergeActionResult BeforeCommit(ROOT::REntry &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kDrop;
   }
};

/// Like RNTupleMergeActions, but performed specifically on attributes.
/// The main difference is that all methods also receive an in/out Range parameter, which
/// may be modified to point the emitted entries to that range in the main RNTuple.
class RNTupleAttrMergeActions {
public:
   RNTupleAttrMergeActions() = default;
   virtual ~RNTupleAttrMergeActions() = default;

   RNTupleAttrMergeActions(const RNTupleAttrMergeActions &) = delete;
   RNTupleAttrMergeActions &operator=(const RNTupleAttrMergeActions &) = delete;
   RNTupleAttrMergeActions(RNTupleAttrMergeActions &&) = default;
   RNTupleAttrMergeActions &operator=(RNTupleAttrMergeActions &&) = default;

   /// Invoked every time an entry is merged from a source RNTuple to the destination RNTuple.
   /// The first time this function is invoked per entry, the entry and range parameters contain the values of the
   /// currently-loaded entry.
   /// When invoked multiple times in a row due to kEmitMulti, both the range and the entry parameters will contain
   /// the same values as the previous invocation.
   virtual ENTupleMergeActionResult OnFill(ROOT::REntry &, ROOT::RNTupleAttrRange &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kEmit;
   }

   /// Invoked at the end of each source's merging process.
   /// The first time this function is invoked per source the given entry and range contain the value of the latest
   /// attribute entry read and its range (both of which may be undefined if this source had no attribute entries).
   /// During subsequent calls (caused by kEmitMulti), the entry and the range will contain the previously-emitted
   /// values.
   virtual ENTupleMergeActionResult
   OnSourceEnd(ROOT::REntry &, ROOT::RNTupleAttrRange &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kDrop;
   }

   /// Invoked at the end of the merge process, right before committing the dataset.
   /// The first time this function is invoked the given entry contains unspecified values.
   /// During subsequent calls (caused by kEmitMulti), the entry will contain the previously-emitted values.
   /// This allows appending more entries at the end of the merge.
   virtual ENTupleMergeActionResult
   BeforeCommit(ROOT::REntry &, ROOT::RNTupleAttrRange &, const RNTupleMergeActionContext &)
   {
      return ENTupleMergeActionResult::kDrop;
   }
};

// clang-format off
/**
 * \class ROOT::Internal::RNTupleMerger
 * \ingroup NTuple
 * \brief Given a set of RPageSources merge them into an RPagePersistentSink, optionally changing their compression.
 *        This can also be used to change the compression of a single RNTuple by just passing a single source.
 */
// clang-format on
class RNTupleMerger final {
   friend class ROOT::RNTuple;

   std::unique_ptr<ROOT::Internal::RPagePersistentSink> fDestination;
   std::unique_ptr<ROOT::RNTupleModel> fModel;

   /// Creates a RNTupleMerger with the given destination.
   /// The model must be given if and only if `destination` has been initialized with that model
   /// (i.e. in case of incremental merging).
   RNTupleMerger(std::unique_ptr<ROOT::Internal::RPagePersistentSink> destination,
                 std::unique_ptr<ROOT::RNTupleModel> model);

public:
   /// Creates a RNTupleMerger with the given destination.
   explicit RNTupleMerger(std::unique_ptr<ROOT::Internal::RPagePersistentSink> destination);
   // NOTE: outlined to avoid including RNTupleModel.hxx
   ~RNTupleMerger();

   /// Merge a given set of sources into the destination.
   /// Note that sources with an empty schema (i.e. created from a Model that had no fields added to it) are in
   /// general valid (depending on the merging mode) but add no entries to the destination.
   RResult<void> Merge(std::span<ROOT::Internal::RPageSource *> sources,
                       const RNTupleMergeOptions &mergeOpts = RNTupleMergeOptions());

}; // end of class RNTupleMerger

} // namespace Internal
} // namespace ROOT

#endif
