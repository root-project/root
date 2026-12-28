/*
 * Project: RooFit
 * Authors:
 *   Jonas Rembser, CERN 2021
 *   Emmanouil Michalainas, CERN 2021
 *
 * Copyright (c) 2021, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

/**
\file Evaluator.cxx
\class RooFit::Evaluator
\ingroup Roofitcore

Evaluates a RooAbsReal object in other ways than recursive graph
traversal. Currently, it is being used for evaluating a RooAbsReal object and
supplying the value to the minimizer, during a fit. The class scans the
dependencies and schedules the computations in a secure and efficient way. The
computations take place in the RooBatchCompute library and can be carried off
by either the CPU or a CUDA-supporting GPU. The Evaluator class takes care
of data transfers. An instance of this class is created every time
RooAbsPdf::fitTo() is called and gets destroyed when the fitting ends.
**/

#include <RooFit/Evaluator.h>

#include <RooAbsCategory.h>
#include <RooAbsData.h>
#include <RooAbsReal.h>
#include <RooRealVar.h>
#include <RooBatchCompute.h>
#include <RooMsgService.h>
#include <RooNameReg.h>


#include "BatchModeDataHelpers.h"
#include "RooFitImplHelpers.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <set>
#include <unordered_set>

namespace RooFit {

namespace {

// To avoid deleted move assignment.
template <class T>
void assignSpan(std::span<T> &to, std::span<T> const &from)
{
   to = from;
}

void logArchitectureInfo(bool useGPU)
{
   // We have to exit early if the message stream is not active. Otherwise it's
   // possible that this function skips logging because it thinks it has
   // already logged, but actually it didn't.
   if (!RooMsgService::instance().isActive(nullptr, RooFit::Fitting, RooFit::INFO)) {
      return;
   }

   // Don't repeat logging architecture info if the useGPU option didn't change
   {
      // Second element of pair tracks whether this function has already been called
      static std::pair<bool, bool> lastUseGPU;
      if (lastUseGPU.second && lastUseGPU.first == useGPU)
         return;
      lastUseGPU = {useGPU, true};
   }

   auto log = [](std::string_view message) {
      oocxcoutI(static_cast<RooAbsArg *>(nullptr), Fitting) << message << std::endl;
   };

   if (RooBatchCompute::cpuArchitecture() == RooBatchCompute::Architecture::GENERIC) {
      log("using generic CPU library compiled with no vectorizations");
   } else {
      log(std::string("using CPU computation library compiled with -m") + RooBatchCompute::cpuArchitectureName());
   }
   if (useGPU) {
      log("using CUDA computation library");
   }
}

/// Advise the user to implement CUDA support for a class that had to be
/// evaluated on the CPU even though the CUDA backend was requested. Just like
/// for the analogous message about the missing batch evaluation interface in
/// RooAbsReal::doEval(), the message is only printed once per class, because
/// the computation graph is evaluated many times, e.g. in every minimizer
/// iteration.
void logMissingCudaSupport(RooAbsArg const &arg)
{
   if (!RooMsgService::instance().isActive(&arg, RooFit::FastEvaluations, RooFit::INFO)) {
      return;
   }
   static std::set<std::string> warnedClasses;
   static std::mutex warnedClassesMutex;
   std::scoped_lock guard{warnedClassesMutex};
   if (warnedClasses.insert(arg.ClassName()).second) {
      oocoutI(&arg, FastEvaluations) << "The class " << arg.ClassName()
                                     << " could not be evaluated on the GPU because it doesn't support it."
                                     << " Consider requesting or implementing it to benefit from a speed up."
                                     << std::endl;
   }
}

/// Returns the position of the first dirty node at or after the position
/// `iNode` in the ordered computation graph, or the number of nodes if there
/// is none. In a minimization, most evaluations change only one or two
/// parameters, so most of the nodes are clean. The flags are therefore kept in
/// an array of their own instead of the NodeInfo structs, such that the
/// stretches of clean nodes can be skipped quickly.
std::size_t nextDirtyNode(std::vector<unsigned char> const &isDirty, std::size_t iNode)
{
   const std::size_t nNodes = isDirty.size();
   // No need to search if the node is dirty itself, like all nodes are in
   // the first evaluation.
   if (iNode >= nNodes || isDirty[iNode]) {
      return iNode;
   }
   const unsigned char *flags = isDirty.data();
   // The flags are only set to true or false, so a set flag is the byte 1.
   auto found = static_cast<const unsigned char *>(std::memchr(flags + iNode, static_cast<int>(true), nNodes - iNode));
   return found ? static_cast<std::size_t>(found - flags) : nNodes;
}

} // namespace

/// A struct used by the Evaluator to store information on the RooAbsArgs in
/// the computation graph.
struct NodeInfo {

   bool isScalar() const { return outputSize == 1; }

   RooAbsArg *absArg = nullptr;
   RooAbsArg::OperMode originalOperMode = RooAbsArg::Auto;

   std::shared_ptr<RooBatchCompute::AbsBuffer> buffer;
   std::size_t iNode = 0;
   bool copyAfterEvaluation = false;
   bool fromArrayInput = false;
   bool isVariable = false;
   bool isCategory = false;
   bool hasLogged = false;
   bool computeInGPU = false;
   bool isValueServer = false; // if this node is a value server to the top node
   std::size_t outputSize = 1;
   double scalarBuffer = 0.0;
   std::vector<NodeInfo *> serverInfos;
   std::vector<NodeInfo *> clientInfos;
};

/// What the Evaluator needs to know to check if a variable changed its value
/// since the last evaluation. The variables are the only nodes that have to
/// be checked in every evaluation, so this information is kept in a compact
/// list and not in the NodeInfo structs. The pointer is only read for
/// variables that are computed: setInput() removes array inputs from the
/// list. The Evaluator is not registered for variables, so the pointer in
/// the NodeInfo is not reset for them either. A variable has one entry for each
/// instance that the clients read its value from.
struct VariableInfo {
   RooRealVar const *var = nullptr;
   std::size_t iNode = 0;
   std::size_t lastSetValCount = std::numeric_limits<std::size_t>::max();
};

/// Same as the VariableInfo, but for categories. The category is read from
/// the NodeInfo, where unregisterNode() resets it.
struct CategoryInfo {
   std::size_t iNode = 0;
   int lastCatVal = std::numeric_limits<int>::max();
};

/// Construct a new Evaluator. The constructor analyzes and saves metadata about the graph,
/// useful for the evaluation of it that will be done later. In case the CUDA mode is selected,
/// there's also some CUDA-related initialization.
///
/// \param[in] absReal The RooAbsReal object that sits on top of the
///            computation graph that we want to evaluate.
/// \param[in] useGPU Whether the evaluation should be preferably done on the GPU.
Evaluator::Evaluator(const RooAbsReal &absReal, bool useGPU)
   : _topNode{const_cast<RooAbsReal &>(absReal)}, _useGPU{useGPU}
{
   RooBatchCompute::initCPU();
   if (useGPU && RooBatchCompute::initCUDA() != 0) {
      throw std::runtime_error("Can't create Evaluator in CUDA mode because RooBatchCompute CUDA could not be loaded!");
   }
   // Some checks and logging of used architectures
   logArchitectureInfo(_useGPU);

   _bufferManager = _useGPU ? RooBatchCompute::dispatchCUDA->createBufferManager()
                            : RooBatchCompute::dispatchCPU->createBufferManager();

   RooArgSet serverSet;
   ::RooHelpers::getSortedComputationGraph(_topNode, serverSet);

   _evalContextCPU.resize(serverSet.size());
   if (useGPU) {
      _evalContextCUDA.resize(serverSet.size());
   }

   std::map<RooFit::Detail::DataKey, NodeInfo *> nodeInfos;

   // Fill the ordered nodes list and initialize the node info structs.
   _nodes.reserve(serverSet.size());
   std::size_t iNode = 0;
   for (RooAbsArg *arg : serverSet) {

      _nodes.emplace_back();
      auto &nodeInfo = _nodes.back();
      _nodesMap[arg->namePtr()] = &nodeInfo;

      nodeInfo.absArg = arg;
      nodeInfo.originalOperMode = arg->operMode();
      nodeInfo.iNode = iNode;
      nodeInfos[arg] = &nodeInfo;

      if (auto *var = dynamic_cast<RooRealVar const *>(arg)) {
         nodeInfo.isVariable = true;
         _variables.push_back({var, iNode});
      } else {
         arg->setDataToken(iNode, this);
      }
      if (dynamic_cast<RooAbsCategory const *>(arg)) {
         nodeInfo.isCategory = true;
         _categories.push_back({iNode});
      }

      ++iNode;
   }

   // The clients read the value of a variable from their own server, which can
   // be another instance than the one in the node list: a RooRealIntegral, for
   // example, owns copies of the integration variables that its integrand
   // doesn't depend on. These instances are checked for changed values too.
   std::unordered_set<RooAbsArg const *> checkedVariables;
   for (VariableInfo const &info : _variables) {
      checkedVariables.insert(info.var);
   }

   for (NodeInfo &info : _nodes) {
      info.serverInfos.reserve(info.absArg->servers().size());
      for (RooAbsArg *server : info.absArg->servers()) {
         if (server->isValueServer(*info.absArg)) {
            auto *serverInfo = nodeInfos.at(server);
            info.serverInfos.emplace_back(serverInfo);
            serverInfo->clientInfos.emplace_back(&info);
            if (serverInfo->isVariable && checkedVariables.insert(server).second) {
               if (auto *var = dynamic_cast<RooRealVar const *>(server)) {
                  _variables.push_back({var, serverInfo->iNode});
               }
            }
         }
      }
   }

   // Figure out which nodes are value servers to the top node
   _nodes.back().isValueServer = true; // the top node itself
   for (auto iter = _nodes.rbegin(); iter != _nodes.rend(); ++iter) {
      if (!iter->isValueServer)
         continue;
      for (auto &serverInfo : iter->serverInfos) {
         serverInfo->isValueServer = true;
      }
   }

   syncDataTokens();

   // All nodes need to be computed in the first evaluation.
   _isDirty.assign(_nodes.size(), true);

   if (_useGPU) {
      // Create the single CUDA stream on which all GPU computations and data
      // transfers of this Evaluator are enqueued. The graph is evaluated in
      // topological order, so ordering the operations by the stream is enough
      // to guarantee correct results.
      _cudaStream = RooBatchCompute::dispatchCUDA->newCudaStream();
      RooBatchCompute::Config cfg;
      cfg.setCudaStream(_cudaStream);
      for (auto &info : _nodes) {
         _evalContextCUDA.setConfig(info.absArg, cfg);
      }
   }

   setupLogEvaluation();
}

/// If there are servers with the same name that got de-duplicated in the
/// `_nodes` list, we need to set their data tokens too. We find such nodes by
/// visiting the servers of every known node.
void Evaluator::syncDataTokens()
{
   for (NodeInfo &info : _nodes) {
      std::size_t iValueServer = 0;
      for (RooAbsArg *server : info.absArg->servers()) {
         if (server->isValueServer(*info.absArg)) {
            auto *knownServer = info.serverInfos[iValueServer]->absArg;
            if (knownServer->hasDataToken()) {
               server->setDataToken(knownServer->dataToken());
            }
            ++iValueServer;
         }
      }
   }
}

/// Request nodes to output their logarithms if their only value client takes
/// the logarithm anyway, like the RooNLLVarNew and RooConstraintSum do. This
/// avoids exp() -> log() roundtrips, e.g. for Gaussian constraints, and the
/// underflow of products with many factors. Nodes that output their
/// logarithms can request the same from their servers, e.g. the factors of a
/// product.
void Evaluator::setupLogEvaluation()
{
   // Visit clients before their servers, because whether a client can use a
   // logarithm can depend on its own output mode.
   for (auto iter = _nodes.rbegin(); iter != _nodes.rend(); ++iter) {
      NodeInfo &info = *iter;
      bool outputsLogarithm = false;
      if (info.clientInfos.size() == 1 && !info.fromArrayInput && info.absArg->canOutputLogarithm()) {
         NodeInfo const &client = *info.clientInfos[0];
         outputsLogarithm =
            client.absArg->canUseLogarithmOf(*info.absArg, _evalContextCPU._outputsLogarithm[client.iNode]);
      }
      // The output of a node can be read on both devices.
      _evalContextCPU._outputsLogarithm[info.iNode] = outputsLogarithm;
      if (_useGPU) {
         _evalContextCUDA._outputsLogarithm[info.iNode] = outputsLogarithm;
      }
   }
}

void Evaluator::setInput(std::string const &name, std::span<const double> inputArray, bool isOnDevice)
{
   if (isOnDevice && !_useGPU) {
      throw std::runtime_error("Evaluator can only take device array as input in CUDA mode!");
   }

   // Check if "name" is used in the computation graph. If yes, add the span to
   // the data map and set the node info accordingly.

   auto found = _nodesMap.find(RooNameReg::ptr(name.c_str()));

   if (found == _nodesMap.end())
      return;

   _needToUpdateOutputSizes = true;

   // Invalidate the caches that reducer nodes key on the input data, like the
   // cached sum of event weights in RooNLLVarNew. The counter is global so
   // that generation values can never alias between different Evaluators.
   {
      static std::atomic<std::size_t> nextInputGeneration{1};
      const std::size_t gen = ++nextInputGeneration;
      _evalContextCPU._inputGeneration = gen;
      _evalContextCUDA._inputGeneration = gen;
   }

   NodeInfo &info = *found->second;

   info.fromArrayInput = true;
   info.absArg->setDataToken(info.iNode);
   // An array input is never computed, so it is not checked for changed values anymore.
   auto isThisNode = [&](auto const &entry) { return entry.iNode == info.iNode; };
   _variables.erase(std::remove_if(_variables.begin(), _variables.end(), isThisNode), _variables.end());
   _categories.erase(std::remove_if(_categories.begin(), _categories.end(), isThisNode), _categories.end());
   info.outputSize = inputArray.size();

   if (!_useGPU) {
      _evalContextCPU.set(info.absArg, inputArray);
      return;
   }

   if (info.outputSize <= 1) {
      // Empty or scalar observables from the data don't need to be
      // copied to the GPU.
      _evalContextCPU.set(info.absArg, inputArray);
      _evalContextCUDA.set(info.absArg, inputArray);
      return;
   }

   // For simplicity, we put the data on both host and device for
   // now. This could be optimized by inspecting the clients of the
   // variable.
   if (isOnDevice) {
      _evalContextCUDA.set(info.absArg, inputArray);
      auto gpuSpan = _evalContextCUDA.at(info.absArg);
      info.buffer = _bufferManager->makeCpuBuffer(gpuSpan.size());
      info.buffer->assignFromDevice(gpuSpan);
      _evalContextCPU.set(info.absArg, {info.buffer->hostReadPtr(), gpuSpan.size()});
   } else {
      _evalContextCPU.set(info.absArg, inputArray);
      auto cpuSpan = _evalContextCPU.at(info.absArg);
      info.buffer = _bufferManager->makeGpuBuffer(cpuSpan.size());
      info.buffer->assignFromHost(cpuSpan);
      _evalContextCUDA.set(info.absArg, {info.buffer->deviceReadPtr(), cpuSpan.size()});
   }
}

void Evaluator::updateOutputSizes()
{
   // The variables that are array inputs got their data tokens in setInput(),
   // so other instances with the same name need them now too.
   syncDataTokens();

   std::map<RooFit::Detail::DataKey, std::size_t> sizeMap;
   for (auto &info : _nodes) {
      if (info.fromArrayInput) {
         sizeMap[info.absArg] = info.outputSize;
      } else {
         // any buffer for temporary results is invalidated by resetting the output sizes
         info.buffer.reset();
      }
   }

   auto outputSizeMap =
      RooFit::BatchModeDataHelpers::determineOutputSizes(_topNode, [&](RooFit::Detail::DataKey key) -> int {
         auto found = sizeMap.find(key);
         return found != sizeMap.end() ? found->second : -1;
      });

   for (auto &info : _nodes) {
      info.outputSize = outputSizeMap.at(info.absArg);
      // Variables and categories are only recomputed if they changed.
      if (!info.isVariable && !info.isCategory) {
         _isDirty[info.iNode] = true;
      }
   }

   if (_useGPU) {
      markGPUNodes();
   }

   // Which nodes are array inputs might have changed.
   setupLogEvaluation();

   _needToUpdateOutputSizes = false;
}

Evaluator::~Evaluator()
{
   for (auto &info : _nodes) {
      // Nodes that were deleted before the Evaluator were unregistered
      if (!info.isVariable && info.absArg) {
         info.absArg->resetDataToken();
      }
   }
   if (_cudaStream) {
      RooBatchCompute::dispatchCUDA->deleteCudaStream(_cudaStream);
   }
}

/// Called from RooAbsArg::~RooAbsArg() when a node of the computation graph is
/// deleted while this Evaluator is still alive. The Evaluator can't be used
/// anymore after that, but its destructor must not touch the deleted node.
/// For internal use only.
void Evaluator::unregisterNode(RooAbsArg const &arg)
{
   auto found = _nodesMap.find(arg.namePtr());
   if (found != _nodesMap.end() && found->second->absArg == &arg) {
      found->second->absArg = nullptr;
   }
}

void Evaluator::computeCPUNode(const RooAbsArg *node, NodeInfo &info)
{
   using namespace Detail;

   const std::size_t nOut = info.outputSize;

   double *buffer = nullptr;
   if (nOut == 1) {
      buffer = &info.scalarBuffer;
      if (_useGPU) {
         _evalContextCUDA.set(node, {buffer, nOut});
      }
   } else {
      // Advising to implement the CUDA evaluation makes only sense if the batch was not a scalar.
      // Otherwise, there would be no speedup benefit.
      if (!info.hasLogged && _useGPU) {
         logMissingCudaSupport(*info.absArg);
         info.hasLogged = true;
      }
      if (!info.buffer) {
         info.buffer = info.copyAfterEvaluation ? _bufferManager->makePinnedBuffer(nOut, _cudaStream)
                                                : _bufferManager->makeCpuBuffer(nOut);
      }
      buffer = info.buffer->hostWritePtr();
   }
   assignSpan(_evalContextCPU._currentOutput, {buffer, nOut});
   _evalContextCPU.set(node, {buffer, nOut});
   if (nOut > 1) {
      _evalContextCPU.enableVectorBuffers(true);
   }
   if (info.isCategory) {
      auto nodeAbsCategory = static_cast<RooAbsCategory const *>(node);
      if (nOut == 1) {
         buffer[0] = nodeAbsCategory->getCurrentIndex();
      } else {
         throw std::runtime_error("RooFit::Evaluator - non-scalar category values are not supported!");
      }
   } else {
      auto nodeAbsReal = static_cast<RooAbsReal const *>(node);
      nodeAbsReal->doEval(_evalContextCPU);
   }
   _evalContextCPU.resetVectorBuffers();
   _evalContextCPU.enableVectorBuffers(false);
   if (info.copyAfterEvaluation) {
      // The deviceReadPtr() call triggers the copy of the result to the GPU.
      // The copy is ordered by the CUDA stream, so GPU clients enqueued later
      // will see the result without any further synchronization.
      _evalContextCUDA.set(node, {info.buffer->deviceReadPtr(), nOut});
   }
}

/// Flag the variables that changed their value since the last evaluation as
/// dirty. This is a separate non-inlined function such that we can see in
/// performance profiles how long this takes.
void Evaluator::processVariables()
{
   for (VariableInfo &info : _variables) {
      const std::size_t setValCount = info.var->valueResetCounter();
      if (info.lastSetValCount != setValCount) {
         info.lastSetValCount = setValCount;
         _isDirty[info.iNode] = true;
      }
   }
}

/// Flag the categories that changed their value since the last evaluation as
/// dirty. This is a separate non-inlined function such that we can see in
/// performance profiles how long this takes.
void Evaluator::processCategories()
{
   for (CategoryInfo &info : _categories) {
      auto *cat = static_cast<RooAbsCategory const *>(_nodes[info.iNode].absArg);
      const int catVal = cat->getCurrentIndex();
      if (info.lastCatVal != catVal) {
         info.lastCatVal = catVal;
         _isDirty[info.iNode] = true;
      }
   }
}

/// Flags all the clients of a given node dirty. This is a separate non-inlined
/// function such that we can see in performance profiles how long this takes.
void Evaluator::setClientsDirty(NodeInfo &nodeInfo)
{
   for (NodeInfo *clientInfo : nodeInfo.clientInfos) {
      // A category is only recomputed if its index changed, which is
      // checked in processCategories().
      if (!clientInfo->isCategory) {
         _isDirty[clientInfo->iNode] = true;
      }
   }
}

/// Returns the value of the top node in the computation graph
std::span<const double> Evaluator::run()
{
   if (_needToUpdateOutputSizes)
      updateOutputSizes();

   ++_nEvaluations;

   // Discard leftover deferred actions in case a previous evaluation was
   // aborted by an exception.
   _evalContextCPU._deferredActions.clear();
   _evalContextCUDA._deferredActions.clear();

   if (_useGPU) {
      return getValHeterogeneous();
   }

   // The variables and categories are the nodes that can change their value
   // between two evaluations. A change during run() is seen in the next run.
   processVariables();
   processCategories();

   // Recompute the dirty nodes in topological order. A node is dirty if it is
   // a variable or category that changed its value, or if one of its value
   // servers was recomputed in this evaluation. Nodes that get their values
   // from an array input are never computed.
   const std::size_t nNodes = _nodes.size();
   for (std::size_t iNode = nextDirtyNode(_isDirty, 0); iNode < nNodes; iNode = nextDirtyNode(_isDirty, iNode + 1)) {
      NodeInfo &nodeInfo = _nodes[iNode];
      if (!nodeInfo.fromArrayInput) {
         setClientsDirty(nodeInfo);
         computeCPUNode(nodeInfo.absArg, nodeInfo);
      }
      _isDirty[iNode] = false;
   }

   for (auto &action : _evalContextCPU._deferredActions) {
      action();
   }
   _evalContextCPU._deferredActions.clear();

   // return the final output
   return _evalContextCPU.at(&_topNode);
}

/// Returns the value of the top node in the computation graph
std::span<const double> Evaluator::getValHeterogeneous()
{
   // Iterate over the nodes in topological order. Like in the CPU-only path
   // in run(), only dirty nodes are recomputed: a node is dirty if one of its
   // value servers was recomputed in this evaluation, or if a variable
   // changed its value since the last evaluation. Clean nodes keep the output
   // buffers from their last evaluation, which is why the buffers persist
   // across evaluations in this mode instead of being released as soon as
   // the clients of a node are computed. During a minimization, most
   // likelihood evaluations change only one or two parameters (e.g. for the
   // numeric gradient and the Hessian), so skipping the clean nodes saves
   // most of the GPU work and the kernel launches. The price is the device
   // memory for the intermediate results of the whole computation graph,
   // which is small compared to the input data for the usual graphs where
   // most nodes are scalars.
   //
   // Nodes that are computed on the GPU only enqueue their computation on the
   // single CUDA stream and return immediately, so independent CPU nodes that
   // come later in the ordering naturally overlap with the GPU computations.
   // Ordering by the stream guarantees that GPU nodes see the results of
   // their GPU servers, and host-side reads of GPU results synchronize on the
   // stream in the buffer implementation. Since no buffer is recycled within
   // an evaluation, the results of clean nodes can't be overwritten by
   // enqueued work either.
   try {
      processVariables();
      processCategories();

      for (auto &info : _nodes) {
         if (info.fromArrayInput) {
            continue;
         }
         if (_isDirty[info.iNode]) {
            setClientsDirty(info);
            if (info.computeInGPU) {
               assignToGPU(info);
            } else {
               computeCPUNode(info.absArg, info);
            }
            _isDirty[info.iNode] = false;
         }
      }
   } catch (...) {
      // The evaluation was aborted, but readbacks that compute() calls
      // deferred may still be armed. Deliver them now, while the destination
      // memory in the nodes of the computation graph is guaranteed to be
      // alive, so that no armed readback survives into a later evaluation.
      // The node that threw stays dirty and gets recomputed in the next
      // evaluation, together with its clients that were already flagged.
      try {
         RooBatchCompute::dispatchCUDA->synchronizeCudaStream(_cudaStream);
      } catch (...) {
         // The stream is in an unrecoverable error state. The deferred
         // readbacks are dropped together with the scratch memory when the
         // stream gets deleted.
      }
      _evalContextCUDA._deferredActions.clear();
      _evalContextCPU._deferredActions.clear();
      throw;
   }

   // Ensure that all enqueued GPU work has completed when run() returns. For
   // the usual likelihood evaluations this is mostly a no-op, because the
   // final reduction has synchronized the stream already. It also delivers
   // the deferred readbacks like the evaluation error counters.
   RooBatchCompute::dispatchCUDA->synchronizeCudaStream(_cudaStream);

   // Run the deferred actions now that all results have arrived on the host,
   // e.g. the logging of evaluation errors that were counted on the GPU.
   // Nodes evaluated on the CPU register their actions in the CPU context,
   // so both contexts are drained.
   for (auto *ctx : {&_evalContextCUDA, &_evalContextCPU}) {
      for (auto &action : ctx->_deferredActions) {
         action();
      }
      ctx->_deferredActions.clear();
   }

   // return the final value
   return _evalContextCUDA.at(&_topNode);
}

/// Enqueue the computation of a node on the GPU.
void Evaluator::assignToGPU(NodeInfo &info)
{
   using namespace Detail;

   auto node = static_cast<RooAbsReal const *>(info.absArg);

   const std::size_t nOut = info.outputSize;

   double *buffer = nullptr;
   if (nOut == 1) {
      buffer = &info.scalarBuffer;
      _evalContextCPU.set(node, {buffer, nOut});
   } else {
      if (!info.buffer) {
         info.buffer = info.copyAfterEvaluation ? _bufferManager->makePinnedBuffer(nOut, _cudaStream)
                                                : _bufferManager->makeGpuBuffer(nOut);
      }
      buffer = info.buffer->deviceWritePtr();
   }
   assignSpan(_evalContextCUDA._currentOutput, {buffer, nOut});
   _evalContextCUDA.set(node, {buffer, nOut});
   node->doEval(_evalContextCUDA);
   if (info.copyAfterEvaluation) {
      // The hostReadPtr() call triggers the copy of the result to the host,
      // which waits for the enqueued computation via the CUDA stream.
      _evalContextCPU.set(node, {info.buffer->hostReadPtr(), nOut});
   }
}

/// Decides which nodes are assigned to the GPU in a CUDA fit.
void Evaluator::markGPUNodes()
{
   // Decide which nodes get evaluated on the GPU: we select nodes that support
   // CUDA evaluation and have at least one input of size greater than one.
   for (auto &info : _nodes) {
      info.computeInGPU = false;
      if (!info.absArg->canComputeBatchWithCuda()) {
         continue;
      }
      for (NodeInfo const *serverInfo : info.serverInfos) {
         if (serverInfo->outputSize > 1) {
            info.computeInGPU = true;
            break;
         }
      }
   }

   // In a second pass, figure out which nodes need to copy over their results.
   for (auto &info : _nodes) {
      info.copyAfterEvaluation = false;
      // scalar nodes don't need copying
      if (!info.isScalar()) {
         for (auto *clientInfo : info.clientInfos) {
            if (info.computeInGPU != clientInfo->computeInGPU) {
               info.copyAfterEvaluation = true;
               break;
            }
         }
      }
   }
}

/// \brief Sets the number of threads to use for the evaluation of a single node.
///
/// With a value greater than one, the computation functions and reductions of
/// the CPU backend process large batches multi-threaded, using up to the
/// given number of threads. Nodes evaluated on the CPU with fewer events than
/// an internal threshold are still evaluated single-threaded, so requesting
/// multiple threads never introduces scheduling overhead for small fits.
void Evaluator::setNThreads(int nThreads)
{
   for (auto &info : _nodes) {
      if (info.isVariable) {
         continue;
      }
      RooBatchCompute::Config cfg = _evalContextCPU.config(info.absArg);
      cfg.setNThreads(nThreads);
      _evalContextCPU.setConfig(info.absArg, cfg);
   }
}

/// Temporarily change the operation mode of a RooAbsArg until the
/// Evaluator gets deleted.
void Evaluator::setOperMode(RooAbsArg *arg, RooAbsArg::OperMode opMode)
{
   if (!_operModeChanges)
      _operModeChanges = std::make_unique<ChangeOperModeRAII>();
   _operModeChanges->change(arg, opMode);
}

// Change the operation modes of all RooAbsArgs in the computation graph.
// The changes are reset when the returned RAII object goes out of scope.
//
// We also walk transitively through value clients of the nodes to cover any
// node that RooAbsReal::doEval (the fallback scalar implementation) might
// inadvertently propagate the ADirty mode to via its recursive restore: that
// helper sets servers temporarily to AClean and then calls
// setOperMode(oldOperMode) to restore, which recurses to value clients when
// oldOperMode is ADirty. If we did not protect those clients here, any node
// outside the computation graph that shares a fundamental (e.g. a parameter
// like a RooRealVar) would be left permanently in ADirty after the first
// minimization, dramatically slowing down later scalar evaluations.
std::unique_ptr<ChangeOperModeRAII> Evaluator::setOperModes(RooAbsArg::OperMode opMode)
{
   auto out = std::make_unique<ChangeOperModeRAII>();
   std::unordered_set<RooAbsArg *> visited;

   std::vector<RooAbsArg *> queue;
   queue.reserve(_nodes.size());
   for (auto &info : _nodes) {
      queue.push_back(info.absArg);
   }

   while (!queue.empty()) {
      RooAbsArg *node = queue.back();
      queue.pop_back();
      if (!visited.insert(node).second)
         continue;

      out->change(node, opMode);

      // Only follow value-client links: that is exactly the propagation path
      // used by RooAbsArg::setOperMode with mode==ADirty.
      if (opMode == RooAbsArg::ADirty) {
         for (auto *client : node->valueClients()) {
            queue.push_back(client);
         }
      }
   }
   return out;
}

void Evaluator::print(std::ostream &os)
{
   std::cout << "--- RooFit BatchMode evaluation ---\n";

   std::vector<int> widths{9, 37, 20, 9, 10, 4, 20};

   auto printElement = [&](int iCol, auto const &t) {
      const char separator = ' ';
      os << separator << std::left << std::setw(widths[iCol]) << std::setfill(separator) << t;
      os << "|";
   };

   auto printHorizontalRow = [&]() {
      int n = 0;
      for (int w : widths) {
         n += w + 2;
      }
      for (int i = 0; i < n; i++) {
         os << '-';
      }
      os << "|\n";
   };

   printHorizontalRow();

   os << "|";
   printElement(0, "Index");
   printElement(1, "Name");
   printElement(2, "Class");
   printElement(3, "Size");
   printElement(4, "From Data");
   printElement(5, "Log");
   printElement(6, "1st value");
   std::cout << "\n";

   printHorizontalRow();

   for (std::size_t iNode = 0; iNode < _nodes.size(); ++iNode) {
      auto &nodeInfo = _nodes[iNode];
      RooAbsArg *node = nodeInfo.absArg;

      auto span = _evalContextCPU.at(node);

      os << "|";
      printElement(0, iNode);
      printElement(1, node->GetName());
      printElement(2, node->ClassName());
      printElement(3, nodeInfo.outputSize);
      printElement(4, nodeInfo.fromArrayInput);
      printElement(5, _evalContextCPU.outputsLogarithm(node));
      printElement(6, span[0]);

      std::cout << "\n";
   }

   printHorizontalRow();
}

/// Gets all the parameters of the RooAbsReal. This is in principle not
/// necessary, because we can always ask the RooAbsReal itself, but the
/// Evaluator has the cached information to get the answer quicker.
/// Therefore, this is not meant to be used in general, just where it matters.
/// \warning If we find another solution to get the parameters efficiently,
/// this function might be removed without notice.
RooArgSet Evaluator::getParameters() const
{
   RooArgSet parameters;
   for (auto &nodeInfo : _nodes) {
      if (nodeInfo.isValueServer && nodeInfo.absArg->isFundamental()) {
         parameters.add(*nodeInfo.absArg);
      }
   }
   // Just like in RooAbsArg::getParameters(), we sort the parameters alphabetically.
   parameters.sort();
   return parameters;
}

/// \brief Sets the offset mode for evaluation.
///
/// This function sets the offset mode for evaluation to the specified mode.
/// It updates the offset mode for both CPU and CUDA evaluation contexts.
///
/// \param mode The offset mode to be set.
///
/// \note This function marks reducer nodes as dirty if the offset mode is
///       changed, because only reducer nodes can use offsetting.
void Evaluator::setOffsetMode(RooFit::EvalContext::OffsetMode mode)
{
   if (mode == _evalContextCPU._offsetMode)
      return;

   _evalContextCPU._offsetMode = mode;
   _evalContextCUDA._offsetMode = mode;

   for (auto &nodeInfo : _nodes) {
      if (nodeInfo.absArg->isReducerNode()) {
         _isDirty[nodeInfo.iNode] = true;
      }
   }
}

} // namespace RooFit
