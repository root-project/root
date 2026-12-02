% ROOT Version 6.44 Release Notes
% 2027-05-15
<a name="TopOfPage"></a>

## Introduction

ROOT version 6.44.00 is scheduled for release in May 2027.

For more information, see:

[http://root.cern](http://root.cern)

The following people have contributed to this new version:

## Deprecation and Removal

* `TClassEdit::ESTLType`, `TDictionary::ESTLType`, `TStreamerElement::ESTLType` were redundant enums and have been removed. Please use `ROOT::ESTLType` instead.
* The `ROOT.SetHeuristicMemoryPolicy` method has been removed. This was introduced in 6.40 as a temporary debugging tool to aid users in addressing the changes in memory ownership heuristics.
* A `RooArgSet` cannot be constructed with an implicit conversion from Python `set` anymore. The problem is that Python sets are unordered while RooArgSets are ordered, and this mismatch can lead to subtle problems later on. Prefer conversion from Python lists or tuples, which are ordered too.
* The `RooFit::BatchMode` command argument has been removed, use `RooFit::EvalBackend` instead.
* The legacy evaluation backend of RooFit was deprecated in ROOT 6.42 and is now removed. See the RooFit section below for details.
* The `RooTrace` class was untested and is now removed. For memory debugging, please use general-purpose tools such as AddressSanitizer or Valgrind instead.
* The `RooLinkedListElem` class is removed. It was an implementation detail of `RooLinkedList`, which now stores its elements in a `std::vector`.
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

## Build system

### CMake version

As announced in the 6.42 release notes, the minimum CMake version required for building ROOT 6.44 rose to 3.26. It is the version shipped with RHEL 8.10, which is the oldest Linux distribution supported by this release.
After ROOT 6.44, the minimum may rise to 3.31 if an upgrade to LLVM 24 or later is performed, see the [minimum version of CMake required by LLVM](https://discourse.llvm.org/t/rfc-raising-minimum-required-cmake-version-to-3-31/91086), a warning will be emitted at configure time if your CMake version is older than this.

### RenderCore

RenderCore, the WebGL engine of the REve client, is fetched at build time as the tarball of its release, from [SPI](https://spi.web.cern.ch)'s [website](https://lcgpackages.web.cern.ch/) first and from its GitHub release second, instead of being bundled in `builtins/rendercore/`. A build without a network takes the tarball from `ROOT_DOWNLOAD_DIR`, as for every builtin. The build option `builtin_rendercore`, ON by default, controls the download. REve has no web location of RenderCore to fall back to, so the option can be OFF only when REve is not built, that is with `root7` or `webgui` OFF; otherwise the configuration stops with an error.

## Python Interface

### Equality comparisons of C++ objects follow C++ semantics

**This is a behavior change that can affect existing code.** Comparing two
Python proxies of C++ objects with `==` or `!=` now requires the C++ class to
provide the corresponding operator (if only one of `operator==` and
`operator!=` is defined, the other one is still derived from it by negation).
When there is no C++ equality operator for the operands, a `TypeError` is
raised:

```python
ROOT.gInterpreter.Declare("class MyClass {};")

a = ROOT.MyClass()
b = ROOT.MyClass()

a == b  # raises TypeError in ROOT 6.44, was False before
a == a  # raises TypeError in ROOT 6.44, was True before
```

Previously, such comparisons silently fell back to comparing the type and the
address of the wrapped C++ object. That fallback was misleading, since `a == b`
looked like a comparison by value even though the C++ class did not define one.
It also produced inconsistent results for classes that define only one of the
two operators: for example, `v1 == v2` for two **RooRealVar** objects with the
same value returned `True` via `RooAbsReal::operator==`, while `v1 != v2`
returned `True` as well, because `!=` fell back to comparing addresses.

If you relied on the old behavior to check whether two proxies refer to the
same C++ object, compare the addresses explicitly with
`ROOT.addressof(a) == ROOT.addressof(b)`. If a comparison by value is
meaningful for your class, define an `operator==` for it in C++, or implement
`__eq__` and `__ne__` from Python with a custom pythonization.

Two exceptions to the new rule are kept, to avoid changing behavior where the
old semantics were unambiguous:

  * Proxies of the *same* type are still compared by address if at least one of
    them wraps a `nullptr`, because a comparison by value is not possible then.
  * Comparisons with objects that are not C++ proxies are left to Python, so
    `a == 1` is still `False` and `a != 1` is still `True`.

Related to this, the undocumented `__eq__`/`__ne__` pythonization of
**TObject**, which forwarded to `TObject::IsEqual()`, is gone. Classes
inheriting from `TObject` that override `IsEqual()` need to call it explicitly,
or define a C++ `operator==`. More details can be found in the
[pythonizations documentation](https://root.cern/doc/master/group__Pythonizations.html).

## I/O

## Core

## Histograms

## Math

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

## Graphics and GUI

## Geometry

## Documentation and Examples

## Build, Configuration and Testing


