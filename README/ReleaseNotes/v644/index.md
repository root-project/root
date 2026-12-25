% ROOT Version 6.44 Release Notes
% 2027-05-15
<a name="TopOfPage"></a>

## Introduction

ROOT version 6.44.00 is scheduled for release in May 2027.

For more information, see:

[http://root.cern](http://root.cern)

The following people have contributed to this new version:

## Deprecation and Removal

* As announced in the 6.42 release notes, the `rmkdepend` executable has been removed from ROOT 6.44. Use instead `CMake` for dependency tracking, or `makedepend` from system packages. If you need manual inspection, on `g++` or `clang`, a similar result can be achieved by using e.g. `-std=c++17 -MM -MF file.d -MT -I incs defines -x c++-header`; on Windows with  `/std:c++17 /nologo /E /showIncludes /I incs defines /TP`.
* `TClassEdit::ESTLType`, `TDictionary::ESTLType`, `TStreamerElement::ESTLType` were redundant enums and have been removed. Please use `ROOT::ESTLType` instead.
* The `ROOT.SetHeuristicMemoryPolicy` method has been removed. This was introduced in 6.40 as a temporary debugging tool to aid users in addressing the changes in memory ownership heuristics.
* `strlcpy.h` and `strtok.h`, that were deprecated in ROOT 6.42, are no longer part of ROOT installed headers in ROOT 6.44.
* A `RooArgSet` cannot be constructed with an implicit conversion from Python `set` anymore. The problem is that Python sets are unordered while RooArgSets are ordered, and this mismatch can lead to subtle problems later on. Prefer conversion from Python lists or tuples, which are ordered too.
* The `RooFit::BatchMode` command argument has been removed, use `RooFit::EvalBackend` instead.
* The legacy evaluation backend of RooFit was deprecated in ROOT 6.42 and is now removed. See the RooFit section below for details.
* The `RooTrace` class was untested and is now removed. For memory debugging, please use general-purpose tools such as AddressSanitizer or Valgrind instead.
* The `RooLinkedListElem` class is removed. It was an implementation detail of `RooLinkedList`, which now stores its elements in a `std::vector`.
* The `RooFit::MultiProcess::HeatmapAnalyzer` class is removed without deprecation period. It visualized the output of the experimental `RooFit::TimingAnalysis()` fit option for one use case and required the nlohmann-json library. The new timing output is described in the RooFit section below.
* Flattening nested **RooSimultaneous** in the constructor, deprecated in ROOT 6.42, is removed. RooSimultaneous components are now kept as they are, which also allows adding them with `RooSimultaneous::addPdf()`. They are only supported if their index category is a parameter ("switch mode"), which now also works for toy generation and for plotting slices of the outer RooSimultaneous. If the index category of a nested RooSimultaneous is in the dataset, creating the likelihood fails with a clear error for all evaluation backends. To combine channels, use one RooSimultaneous over a **RooCategory** with one state per channel, or over a **RooSuperCategory** if the channels span the full product of several categories. RooSimultaneous objects that were flattened by previous ROOT versions and are read from files are not affected. The internal `RooSimultaneous::InitializationOutput` struct and `RooSimultaneous::initialize()` function are removed as well.
* The PyMVA library and the associated `tmva-pymva` build option that were deprecated in ROOT 6.42 have been removed
* The `RooParamHistFunc` and `RooHistConstraint` classes are deprecated and will be removed in ROOT 6.46. Their functionality is too close to the HistFactory classes, which has repeatedly caused confusion about which classes to use and how they differ. Please use the HistFactory class `ParamHistFunc` instead, multiplied with a `RooHistFunc` and constrained by one `RooPoisson` per bin, like the models built by HistFactory. The [rf709_BarlowBeeston](https://root.cern/doc/v644/rf709__BarlowBeeston_8C.html) tutorial was rewritten to show how this works. We are aware that these classes might have been used in RooWorkspaces that were written to disk. If you face problems because of that, please reach out to the RooFit developers by opening a [GitHub issue](https://github.com/root-project/root/issues) or posting on the [ROOT forum](https://root-forum.cern.ch/).
* The **TMPIFile** class and the associated `mpi` build option (not to be confused with `minuit2_mpi`, which is unaffected) have been removed.
* `TDirectory::Get()` and `TDirectoryFile::Get()` which return `TObject*` will warn if the underlying object is not a TObject. Use `TDirectory::Get<T>("<name>")` instead.
* The TMVA deep learning methods `MethodDL` (`TMVA::Types::kDL`) and `MethodDNN` (`TMVA::Types::kDNN`), together with all classes in the `TMVA::DNN` namespace and their helper classes `TMVA::Monitoring` and `Pattern`, are deprecated and will be removed in ROOT 6.46. Neural networks are nowadays trained with dedicated machine learning libraries, so maintaining a separate implementation with its own CPU, CUDA and cuDNN backends is no longer justified. Users are encouraged to train their models directly with these libraries, which integrate well with ROOT via the `ROOT.Experimental.ML.RDataLoader`, and to use SOFIE for inference in C++. The `TMVA_CNN_Classification` and `TMVA_RNN_Classification` tutorials are removed already, and the other TMVA tutorials do not use these methods anymore.
  We are aware that models trained with these methods may be stored in TMVA XML weight files and still be evaluated via `TMVA::Reader` in production workflows. If you need to keep running such models after ROOT 6.46, please reach out to the ROOT team by opening a [GitHub issue](https://github.com/root-project/root/issues) or posting on the [ROOT forum](https://root-forum.cern.ch/), so that a migration path to SOFIE can be provided.
* The build options `tmva-cpu`, `tmva-gpu`, `tmva-cudnn` and `use_gsl_cblas` only affect the deprecated TMVA deep learning methods, so they are deprecated as well and will be removed in ROOT 6.46. The `tmva-cpu` option is now `OFF` by default, also with `-Dall=ON`, so `MethodDL` runs on a single thread without BLAS and `MethodDNN` cannot be trained, unless ROOT is configured with `-Dtmva-cpu=ON`. Evaluating existing weight files with `TMVA::Reader` works in both cases.
* The `TMVA::Experimental::RSofieReader` class has been removed, as it was not general enough to accomodate for arbitrary model input tensor arguments and their shapes. The preferred alternative is to use the emitted C++ code directly.
* The `RooHistFunc::cloneAndOwnDataHist()` and `RooHistPdf::cloneAndOwnDataHist()` were removed without deprecation period. They were only introduced in ROOT 6.28 and are redundant with the `RooHistFunc` and `RooHistPdf` constructors that take a `std::unique_ptr<RooDataHist>`, introduced also in 6.28.
* The `ROOTIGNOREPREFIX` environment variable has no effect anymore. It was needed to run a ROOT that was configured with fixed installation directories (e.g. with `gnuinstall=ON`) from its build tree. ROOT now finds out by itself if it runs from the build tree or from the installation.
* `RConfigure.h` doesn't define `R__HAVE_CONFIG` and the macros with the installation directories anymore: `ROOTPREFIX`, `ROOTBINDIR`, `ROOTLIBDIR`, `ROOTETCDIR`, `ROOTDATADIR`, `ROOTDOCDIR`, `ROOTMACRODIR`, `ROOTTUTDIR`, `ROOTSRCDIR`, `ROOTICONPATH` and `TTFFONTDIR`. Use the static functions of `TROOT` instead, like `TROOT::GetEtcDir()`.

## Dictionary generation

* If classes are selected in the `std` namespace for which ROOT does not support I/O an error is prompted. Examples are the content of the `std::chrono` namespace, the `std::type_info` or the `std::ostream` classes. Selection of some of those classes could be still present in selection files, however they are not even necessary for interactivity since years.

## Build system

### CMake version

As announced in the 6.42 release notes, the minimum CMake version required for building ROOT 6.44 rose to 3.26. It is the version shipped with RHEL 8.10, which is the oldest Linux distribution supported by this release.
After ROOT 6.44, the minimum may rise to 3.31 if an upgrade to LLVM 24 or later is performed, see the [minimum version of CMake required by LLVM](https://discourse.llvm.org/t/rfc-raising-minimum-required-cmake-version-to-3-31/91086), a warning will be emitted at configure time if your CMake version is older than this.

### RenderCore

RenderCore, the WebGL engine of the REve client, is fetched at build time as the tarball of its release, from [SPI](https://spi.web.cern.ch)'s [website](https://lcgpackages.web.cern.ch/) first and from its GitHub release second, instead of being bundled in `builtins/rendercore/`. A build without a network takes the tarball from `ROOT_DOWNLOAD_DIR`, as for every builtin. The build option `builtin_rendercore`, ON by default, controls the download. REve has no web location of RenderCore to fall back to, so the option can be OFF only when REve is not built, that is with `root7` or `webgui` OFF; otherwise the configuration stops with an error.

### The `forbid_downloads` option

The new build option `forbid_downloads` is OFF by default. If enabled, the configuration fails instead of letting the build download anything. Every source archive the build needs, for the builtins, clad, AdaptiveCpp (`experimental_adaptivecpp`) and the HS3 test suite (`test_roofit_hs3testsuite`), must then be in `ROOT_DOWNLOAD_DIR` with the expected hash; the error lists the missing archives with the URLs they are downloaded from. Packagers who provide the archives themselves are so told when a new ROOT version needs a new archive. AdaptiveCpp and the HS3 test suite are now also downloaded as archives into `ROOT_DOWNLOAD_DIR`, AdaptiveCpp instead of being cloned with git. This is useful, for example, in the context of preparing a tarball for offline building, such as for Conda or Debian packaging containers that have a capped Internet connection due to security policies.

## Python Interface

## I/O

## Core

* ROOT finds its directories, like the ones with the headers, the configuration files or the tutorials, relative to the location of the `libCore` library, both in the build tree and in the installation. It doesn't use directories that were fixed when it was configured, or the `ROOTSYS` environment variable.
* On Windows, ROOT doesn't prepend its `bin` directory to the `PATH` of the process anymore when it starts.
* Fixed Y2038 overflow in TTimeStamp. Seconds since epoch are now stored as 64 bit integers. Schema evolution ensures backwards and forwards compatibility of serialized TTimeStamp instances. Dates past the old overflow point are (silently) read incorrectly in older releases.

## Histograms

* `TH2::ProjectionX()`, `ProjectionY()`, `ProfileX()` and `ProfileY()` no longer read the letters of a graphical cut name given as `[name]` in the option string as options. For example, `ProfileX("p", 1, 2, "[cutg]")` used to select the `g` error option because the cut name contains a `g`, which also affected cuts created with the mouse, named `CUTG`, and a cut given as `[mycode]` drew the projection (`d`) over the original axis range (`o`), also in the slices made by `FitSlicesX()` and `FitSlicesY()`. Such profiles now get the default error option; pass the error option explicitly if you relied on this, as in `"[cutg] g"`.

## Math

* In Minuit2, HESSE no longer turns a minimum that did not converge into a valid one. `MnHesse` on a `FunctionMinimum`, and with it `Minuit2Minimizer::Hesse()`, used to reset the status, so MINOS and contours could run on a point that is not a minimum. This is visible for fits that end above the maximum EDM: MINOS and contours after HESSE are now refused. For example, `fitTo(..., Minos(true))` in RooFit then returns no MINOS errors. Run MIGRAD again to get a valid minimum.

## RooFit

### Removal of the legacy evaluation backend

The `legacy` evaluation backend for likelihood and chi-square fits is removed.
It was superseded by the vectorized `cpu` backend, which is the default since
ROOT 6.32. After the removal of the legacy constant term optimization in ROOT 6.42, the
legacy backend also had no performance-relevant feature left that would justify
its continued maintenance.

Concretely, this means:

  * `RooFit::EvalBackend::Legacy()` and the corresponding enum value are
    removed, and `RooFit::EvalBackend("legacy")` now throws an exception.
  * The implementation classes of the legacy test statistics are removed:
    **RooNLLVar**, **RooChi2Var**, **RooAbsOptTestStatistic** and
    **RooAbsTestStatistic**. Their headers were not installed anymore
    since ROOT 6.34.
  * The old multiprocessing mechanism of the legacy backend is removed as well,
    consisting of the **RooRealMPFE** class and the underlying
    **BidirMMapPipe**. The `RooFit::NumCPU()` command argument no longer forks
    off one `RooRealMPFE` process per CPU: it now selects the number of worker
    threads for the multi-threaded batch evaluation in the RooBatchCompute
    library, and its interleaving strategy argument is ignored. For fits with a
    parallelized gradient, there is also the `RooFit::Parallelize()` argument,
    based on the `RooFit::MultiProcess` framework.
  * The `nll::name[pdf,data]` and `chi2::name[pdf,data]` expressions in the
    `RooWorkspace::factory()` language are removed, since they instantiated the
    removed classes directly. Use `RooAbsPdf::createNLL()` or
    `RooAbsReal::createChi2()` instead.
  * The `RooFit::TestStatistics::RooUnbinnedL` class now always evaluates with
    the `RooFit::Evaluator`. The default evaluation backend of `RooUnbinnedL`
    and of `RooFit::TestStatistics::NLLFactory`, which is used by
    `buildLikelihood()`, changes from `legacy` to `cpu`.
  * A `RooFormulaVar` that wraps a likelihood now also reports the error level
    of the likelihood for the `cpu` backend, like `RooAddition`. Before, it only
    did this for the legacy backend, so minimizing such a `RooFormulaVar` with
    the `cpu` backend overestimated the parameter uncertainties by a factor
    of sqrt(2).

### Getting and setting all values of a collection at once

The new `RooAbsCollection::getRealValues()` and `RooAbsCollection::setRealValues()`
read and write the values of all elements of a collection in one call, in the
order of the collection, and `RooAbsCollection::getRanges()` gets the limits of
their ranges. In Python, `getRealValues()` returns a NumPy array,
`setRealValues()` takes any sequence of numbers, and `getRanges()` returns the
lower and upper limits as two NumPy arrays. This makes it easy to use RooFit
likelihoods with external minimizers like the ones in SciPy.

### Gradients and Hessians of likelihoods from automatic differentiation

The new functions `RooFit::Experimental::generateGradient()` and
`RooFit::Experimental::generateHessian()` generate the code for the gradient
and the Hessian of a function created with `createNLL()` or `createChi2()`,
using automatic differentiation with Clad. After that, `RooAbsReal::gradient()`
and `RooAbsReal::hessian()` evaluate the exact derivatives, while the function
value is still computed by the chosen evaluation backend. This makes the
derivatives available to minimizers outside of ROOT. The interface is
experimental and might change.

`RooAbsReal::gradient()` and `RooAbsReal::hessian()` now take a
`std::span<double>` instead of a `double *` for the output, and throw if it
doesn't have the right size. Code that calls or overrides them has to be
adapted. In Python, the output can still be a NumPy array.

The new tutorial `rf621_scipy_minimization.py` uses these functions and the
ones of `RooAbsCollection` above to minimize likelihoods with SciPy.

### Timing output of `RooFit::MultiProcess`

The experimental `RooFit::TimingAnalysis()` fit option now writes the timings
to a single file, `roofit_multiprocess_trace.json`, in the Chrome Trace Event
Format instead of one json file per process. It can be opened in
[Perfetto](https://ui.perfetto.dev), and its content is documented in the
[developer notes](https://github.com/root-project/root/blob/master/roofit/doc/developers/test_statistics.md).
The section names lost their `master:` and `worker:` prefixes, since every
process is its own track in the trace, and the task sections include the job
ID, as in `eval_task:<job>:<task>`.

### No more value caching and dirty flags in RooFit computation graphs

The nodes of a RooFit computation graph used to cache their values, and to
track with "dirty flags" which of them had to be recomputed when
`RooAbsReal::getVal()` was called. Likelihood fits don't use this mechanism
anymore: the `RooFit::Evaluator` keeps track of what needs to be recomputed
itself. To simplify RooFit, the caching in the nodes is removed, and
`getVal()` now evaluates the node and all nodes it depends on at every call.

Fits are not affected. Plotting, filling histograms with `createHistogram()`
and `generateBinned()`, the numeric event generators and the **RooFunctor**
also evaluate with the `RooFit::Evaluator` now. Your own code that calls
`getVal()` in a loop can get much slower though, in particular for pdfs with
numeric normalization integrals, because `pdf.getVal(normSet)` computes the
integral at every call.

The following interfaces are removed without replacement:

  * In **RooAbsArg**: the `OperMode` enum with `operMode()`, `setOperMode()`
    and `operModeHook()`; `setValueDirty()`, `setShapeDirty()`,
    `isValueDirty()`, `isShapeDirty()`, `isValueDirtyAndClear()`,
    `isValueOrShapeDirtyAndClear()`, `clearValueDirty()`, `clearShapeDirty()`
    and `clearValueAndShapeDirty()`; `setDirtyInhibit()`,
    `setLocalNoDirtyInhibit()`, `localNoDirtyInhibit()`, `verboseDirty()` and
    `printDirty()`; `optimizeCacheMode()`, `optimizeDirtyHook()` and
    `wireAllCaches()`.
  * The `setValDirty` argument of `RooAbsArg::copyCache()`,
    `RooAbsCollection::assignFast()` and `RooRealVar::copyCacheFast()`, and the
    `notifyClients` argument of `RooAbsArg::setCachedValue()`.
  * `RooAbsCache::operModeHook()`, `optimizeCacheMode()` and `wireCache()`,
    `RooAbsCacheElement::operModeHook()`, `optimizeCacheMode()` and
    `containedArgs()`, and `RooObjCacheManager::doClearObsList()` and
    `clearObsList()`.
  * `RooAbsData::setDirtyProp()`, `RooAbsDataStore::setDirtyProp()` and
    `RooAbsDataStore::dirtyProp()`.
  * The `checkValues` constructor argument of **RooChangeTracker**, which now
    always compares the tracked values with its reference values.

Classes that depend on the states of other categories, like
**RooMultiCategory** and **RooSuperCategory**, now find out by comparison
whether their states need to be updated.

### Removal of `RooExpensiveObjectCache`

The **RooExpensiveObjectCache** is removed, as no RooFit class stored objects
in it anymore. `RooAbsArg::expensiveObjectCache()`,
`RooAbsArg::setExpensiveObjectCache()` and
`RooWorkspace::expensiveObjectCache()` are removed with it. Workspaces written
by older ROOT versions can still be read; the cache they contain is ignored.
For this purpose, the class remains as an empty shell in
`RooFitLegacy/RooExpensiveObjectCache.h`.

### Fixes in the `cpu` evaluation backend

The following models could give wrong likelihoods with the default `cpu` backend:

  * A **RooAddPdf** with a **RooProdPdf** component that doesn't depend on all
    observables: the component was not divided by the volume of the missing
    observables.
  * Integrals of pdfs over their own observables, like a yield created with
    `pdf.createIntegral(x)`, used in a pdf with other observables: the
    integrated pdf was also normalized over these observables.
  * Integrals with a normalization set that contains other variables than the
    integrated ones, like `pdf.createIntegral(x, NormSet(x, y))`.
  * A **RooJeffreysPrior**, whose model was normalized over the parameters.
  * A **RooChiSquarePdf** with less than two degrees of freedom at x = 0.

Python functions bound with `RooFit.bindFunction()` or `RooFit.bindPdf()` can
now also be evaluated for more values than in their first evaluation, e.g. for
a likelihood with more events.

## Graphics and GUI

### REve

* The server now sends the render data of an element as named, typed arrays, described in the element's JSON, and each element class has its own drawing class on the client.
* RenderCore is now the only viewer backend. The three.js and JSRoot backends, which no longer ran, have been removed, and the option `WebEve.GLViewer` is ignored.
* The new `REveTrackSet` draws many tracks as one object, each a smooth curve through its propagated points. It selects tracks by pT and eta, sets the color and the visibility of single tracks, and picks and selects single tracks. The tutorials `track_set.C` and `track_set_collection.C` show it, the second fed by an `REveDataCollection`.
* `REveLine` and `REveTrack` are now drawn the same way, so a track follows the curve it was propagated on instead of the chords between its points.
* `REveLine` now takes a direction at each point, with `SetNextPoint(p, dir)`, and is then drawn as the curve through its points with those directions. A path given by points is an `REveLine`: `REveTrack::SetLockPoints()` and `GetLockPoints()` have been removed, and only `REveTrack::MakeTrack()` fills the points of a track.
* `REveTrackPropagator` now keeps the momentum and the path length of every point, and ends a track at the bound it crosses first.
* A method invocation request (MIR) from a client now calls only the methods that a class declares for clients: number setters of the REve classes, methods marked with `MIR{...}` in their trailing comment, and scene commands. Applications need to mark the methods that their clients call on their own classes; the rules are at the top of `REveMirProcessing.cxx`.
* MIR arguments are read as literals and passed as typed values, so a call with a floating-point or string argument takes microseconds instead of milliseconds.
* Filter, column and tooltip expressions no longer accept assignments, `++`, `--` or the address-of `&`, and casts are written as `(double)x`.
* `REveManager::ScheduleCallAsMIR()` runs a call from server code on the MIR thread.
* `REveSelection` gets its role in the constructor, and `SetIsMaster()` and `SetIsHighlight()` are removed. Setters that only the class itself uses are now protected in `REveElement`, `REveTrack`, `REveCamera`, `REveScene`, `REveDigitSet`, `REveBoxSet` and `REvePointSetArray`.
* `REveLogo::SetUnits()` selects the units of a logo's position and size: fractions of the view, the default, or CSS pixels from an edge of the view, for a logo that keeps its size and margin. In 6.42 the position was a fraction and the size was in pixels; such a logo now needs `SetUnits(REveLogo::kPixels)` and a position in pixels.
* `REveViewer::SetAxesColor()` sets the colour of the 3D axes.
* `REveElement::AddElement()`, `RemoveElement()` and `RemoveElements()` are no longer virtual. A subclass acts on a new or removed child in the protected hooks `OnAddElement()`, which is new, `OnRemoveElement()` and `OnRemoveElements()`. The last two were `RemoveElementLocal()` and `RemoveElementsLocal()`, and an override of an old name is no longer called.

## Geometry

## Documentation and Examples

## Build, Configuration and Testing

* The configuration stops with an error if one of the `CMAKE_INSTALL_<dir>` directories that ROOT needs at run time is an absolute path outside of `CMAKE_INSTALL_PREFIX`, like `-DCMAKE_INSTALL_SYSCONFDIR=/etc/root` with the prefix `/usr`. ROOT finds its directories relative to the location of its libraries, so that an installation can be moved, and a directory outside of the prefix would not move along.
