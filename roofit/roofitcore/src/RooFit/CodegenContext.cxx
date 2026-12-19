/*
 * Project: RooFit
 * Authors:
 *   Garima Singh, CERN 2023
 *   Jonas Rembser, CERN 2023
 *
 * Copyright (c) 2023, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include <RooFit/CodegenContext.h>
#include <RooAbsArg.h>

#include "RooFitImplHelpers.h"

#include <TInterpreter.h>

#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

bool startsWith(std::string_view str, std::string_view prefix)
{
   return str.size() >= prefix.size() && 0 == str.compare(0, prefix.size(), prefix);
}

} // namespace

namespace RooFit {
namespace Experimental {

/// @brief Adds (or overwrites) the string representing the result of a node.
/// @param key The name of the node to add the result for.
/// @param value The new name to assign/overwrite.
void CodegenContext::addResult(const char *key, std::string const &value)
{
   const TNamed *namePtr = RooNameReg::known(key);
   if (namePtr)
      addResult(namePtr, value);
}

void CodegenContext::addResult(TNamed const *key, std::string const &value)
{
   _nodeNames[key] = value;
}

/// @brief Gets the result for the given node using the node name. This node also performs the necessary
/// code generation through recursive calls to 'translate'. A call to this function modifies the already
/// existing code body.
/// @param key The node to get the result string for.
/// @return String representing the result of this node.
std::string const &CodegenContext::getResult(RooAbsArg const &arg)
{
   // If the result has already been recorded, just return the result.
   // It is usually the responsibility of each translate function to assign
   // the proper result to its class. Hence, if a result has already been recorded
   // for a particular node, it means the node has already been 'translate'd and we
   // dont need to visit it again.
   auto found = _nodeNames.find(arg.namePtr());
   if (found != _nodeNames.end())
      return found->second;

   // The result for vector observables should already be in the map if you
   // opened the loop scope. This is just to check if we did not request the
   // result of a vector-valued observable outside of the scope of a loop.
   auto foundVecObs = _vecObsIndices.find(arg.namePtr());
   if (foundVecObs != _vecObsIndices.end()) {
      throw std::runtime_error("You requested the result of a vector observable outside a loop scope for it!");
   }

   // Now, recursively call translate into the current argument to load the correct result.
   codegen(const_cast<RooAbsArg &>(arg), *this);

   return _nodeNames.at(arg.namePtr());
}

/// @brief Adds the given string to the string block that will be emitted at the top of the squashed function. Useful
/// for variable declarations.
/// @param str The string to add to the global scope.
void CodegenContext::addToGlobalScope(std::string const &str)
{
   // Introduce proper indentation for multiline strings.
   _code[0] += str;
}

/// @brief Since the squashed code represents all observables as a single flattened array, it is important
/// to keep track of the start index for a vector valued observable which can later be expanded to access the correct
/// element. For example, a vector valued variable x with 10 entries will be squashed to obs[start_idx + i].
/// @param key The name of the node representing the vector valued observable.
/// @param idx The start index (or relative position of the observable in the set of all observables).
void CodegenContext::addVecObs(const char *key, int idx)
{
   const TNamed *namePtr = RooNameReg::known(key);
   if (namePtr)
      _vecObsIndices[namePtr] = idx;
}

int CodegenContext::observableIndexOf(RooAbsArg const &arg) const
{
   auto it = _vecObsIndices.find(arg.namePtr());
   if (it != _vecObsIndices.end()) {
      return it->second;
   }

   return -1; // Not found
}
/// @brief Adds the input string to the squashed code body. If a class implements a translate function that wants to
/// emit something to the squashed code body, it must call this function with the code it wants to emit. In case of
/// loops, automatically determines if code needs to be stored inside or outside loop scope.
/// @param klass The class requesting this addition, usually 'this'.
/// @param in String to add to the squashed code.
void CodegenContext::addToCodeBody(RooAbsArg const *klass, std::string const &in)
{
   // If we are in a loop and the value is scope independent, save it at the top of the loop.
   // else, just save it in the current scope.
   addToCodeBody(in, isScopeIndependent(klass));
}

/// @brief A variation of the previous addToCodeBody that takes in a bool value that determines
/// if input is independent. This overload exists because there might other ways to determine if
/// a value/collection of values is scope independent.
/// @param in String to add to the squashed code.
/// @param isScopeIndep The value determining if the input is scope dependent.
void CodegenContext::addToCodeBody(std::string const &in, bool isScopeIndep /* = false */)
{
   TString trimmed = in;
   trimmed = trimmed.Strip(TString::kBoth);
   // Always end the line, so that the code can't affect what is added next,
   // like a preprocessor directive that has to start a line.
   if (!trimmed.EndsWith("\n")) {
      trimmed += "\n";
   }

   // If we are in a loop and the value is scope independent, save it at the top of the loop.
   // else, just save it in the current scope.
   if (_code.size() > 2 && isScopeIndep) {
      _code[_code.size() - 2] += trimmed;
   } else {
      _code.back() += trimmed;
   }
}

/// @brief Create a RAII scope for iterating over vector observables. You can't use the result of vector observables
/// outside these loop scopes.
/// @param in A pointer to the calling class, used to determine the loop dependent variables.
std::unique_ptr<CodegenContext::LoopScope> CodegenContext::beginLoop(RooAbsArg const *in)
{
   pushScope();
   unsigned loopLevel = _code.size() - 2; // subtract global + function scope.
   std::string idx = "loopIdx" + std::to_string(loopLevel);

   std::vector<TNamed const *> vars;

   // Figure out which vector observables are in the server tree of "in" with
   // a single depth-first traversal that visits each node only once. This is
   // equivalent to calling RooAbsArg::dependsOn() for each vector observable,
   // but much faster for large computation graphs: dependsOn() doesn't
   // deduplicate the visited nodes, so its cost scales with the number of
   // paths in the graph instead of the number of nodes.
   std::unordered_set<TNamed const *> reachableVecObs;
   {
      std::unordered_set<RooAbsArg const *> visited;
      std::vector<RooAbsArg const *> stack{in};
      while (!stack.empty()) {
         RooAbsArg const *arg = stack.back();
         stack.pop_back();
         if (!visited.insert(arg).second)
            continue;
         if (_vecObsIndices.find(arg->namePtr()) != _vecObsIndices.end())
            reachableVecObs.insert(arg->namePtr());
         for (RooAbsArg const *server : arg->servers())
            stack.push_back(server);
      }
   }

   // Set the results of the vector observables.
   // TODO: we are using the size of the first loop variable to the the number
   // of iterations, but it should be made sure that all loop vars are either
   // scalar or have the same size.
   int firstObsIdx = -1;
   for (auto const &it : _vecObsIndices) {
      if (reachableVecObs.find(it.first) == reachableVecObs.end())
         continue;

      vars.push_back(it.first);
      _nodeNames[it.first] = "obs[static_cast<int>(obs[" + std::to_string(2 * it.second) + "]) + " + idx + "]";
      if (firstObsIdx == -1) {
         firstObsIdx = it.second;
      }
   }

   if (firstObsIdx == -1) {
      throw std::runtime_error("Trying to loop over variables that are not observables!");
   }

   // Make sure that the name of this variable doesn't clash with other stuff
   addToCodeBody(in, "#pragma clad checkpoint loop\n");
   addToCodeBody(in, "for(int " + idx + " = 0; " + idx + " < obs[" + std::to_string(2 * firstObsIdx + 1) + "]; " + idx +
                        "++) {\n");

   return std::make_unique<LoopScope>(*this, std::move(vars));
}

void CodegenContext::endLoop(LoopScope const &scope)
{
   addToCodeBody("}\n");

   // clear the results of the loop variables if they were vector observables
   for (auto const &ptr : scope.vars()) {
      if (_vecObsIndices.find(ptr) != _vecObsIndices.end())
         _nodeNames.erase(ptr);
   }
   popScope();
}

/// @brief Get a unique variable name to be used in the generated code.
std::string CodegenContext::getTmpVarName() const
{
   return "t" + std::to_string(_tmpVarIdx++);
}

/// @brief A function to save an expression that includes/depends on the result of the input node.
/// @param in The node on which the valueToSave depends on/belongs to.
/// @param valueToSave The actual string value to save as a temporary.
void CodegenContext::addResult(RooAbsArg const *in, std::string const &valueToSave)
{
   addResult(in->namePtr(), saveResult(in, valueToSave));
}

/// @brief Save an expression that depends on the input node in a temporary if it is worth it.
/// @return The name of the temporary, or the expression itself.
std::string CodegenContext::saveResult(RooAbsArg const *in, std::string const &valueToSave)
{
   // std::string savedName = RooFit::Detail::makeValidVarName(in->GetName());
   std::string savedName = getTmpVarName();

   // Only save values if they contain operations or they are numerals. Otherwise, we can use them directly.

   // Check if string is numeric.
   char *end;
   std::strtod(valueToSave.c_str(), &end);
   bool isNumeric = (*end == '\0');

   const bool hasOperations = valueToSave.find_first_of(":-+/*") != std::string::npos;

   // If the name is not empty and this value is worth saving, save it to the correct scope.
   // otherwise, just return the actual value itself
   if (hasOperations || isNumeric) {
      std::string outVarDecl = "const double " + savedName + " = " + valueToSave + ";\n";
      addToCodeBody(in, outVarDecl);
   } else {
      savedName = valueToSave;
   }

   return savedName;
}

/// @brief Function to save a RooListProxy as an array in the squashed code.
/// @param in The list to convert to array.
/// @return Name of the array that stores the input list in the squashed code.
std::string CodegenContext::buildArg(RooAbsCollection const &in, std::string const &arrayType)
{
   if (in.empty()) {
      return "nullptr";
   }

   auto it = _listNames.find(in.uniqueId().value());
   if (it != _listNames.end())
      return it->second;

   std::string savedName = getTmpVarName();
   bool canSaveOutside = true;

   std::stringstream declStrm;
   declStrm << arrayType << " " << savedName << "[]{";
   for (const auto arg : in) {
      declStrm << getResult(*arg) << ",";
      canSaveOutside = canSaveOutside && isScopeIndependent(arg);
   }
   declStrm.seekp(-1, declStrm.cur);
   declStrm << "};\n";

   addToCodeBody(declStrm.str(), canSaveOutside);

   _listNames.insert({in.uniqueId().value(), savedName});
   return savedName;
}

std::string CodegenContext::buildArg(std::span<const double> arr)
{
   std::string offset = std::to_string(_xlArr.size());
   // No reserve() of the exact new size here: it would defeat the geometric growth of the vector, so that every call
   // copies the whole array, which is quadratic in the number of calls for large models.
   _xlArr.insert(_xlArr.end(), arr.begin(), arr.end());
   return "xlArr + " + offset;
}

void CodegenContext::pushScope()
{
   _code.push_back("");
}

void CodegenContext::popScope()
{
   std::string active_scope = _code.back();
   _code.pop_back();
   _code.back() += active_scope;
}

bool CodegenContext::isScopeIndependent(RooAbsArg const *in) const
{
   return !in->isReducerNode() && _dependsOnData.find(in) == _dependsOnData.end();
}

/// @brief Register a function that is only know to the interpreter to the context.
/// This is useful to dump the standalone C++ code for the computation graph.
void CodegenContext::collectFunction(std::string const &name)
{
   _collectedFunctions.emplace_back(name);
}

/// @brief Assemble and return the final code with the return expression and global statements.
/// @param returnExpr The string representation of what the squashed function should return, usually the head node.
/// @return The name of the declared function.
std::string
CodegenContext::buildFunction(RooAbsArg const &arg, std::unordered_set<RooFit::Detail::DataKey> const &dependsOnData)
{
   CodegenContext ctx;
   std::string dispatchError;
   ctx._dispatchError = _dispatchError ? _dispatchError : &dispatchError;
   ctx.pushScope(); // push our global scope.
   ctx._dependsOnData = dependsOnData;
   ctx._vecObsIndices = _vecObsIndices;
   // We only want to take over parameters and observables
   for (auto const &item : _nodeNames) {
      if (startsWith(item.second, "params[") || startsWith(item.second, "obs[")) {
         ctx._nodeNames.insert(item);
      }
   }
   ctx._xlArr = _xlArr;
   ctx._collectedFunctions = _collectedFunctions;
   ctx._collectedCode = _collectedCode;

   static int iCodegen = 0;
   auto funcName = "roo_codegen_" + std::to_string(iCodegen++);

   ctx.pushScope();
   std::string funcBody = ctx.getResult(arg);
   if (!dispatchError.empty())
      throw std::runtime_error(dispatchError);
   ctx.popScope();
   funcBody = ctx._code[0] + "\n return " + funcBody + ";\n";

   // Declare the function
   std::stringstream bodyWithSigStrm;
   bodyWithSigStrm << "double " << funcName << "(double* params, double const* obs, double const* xlArr) {\n"
                   << "constexpr double inf = std::numeric_limits<double>::infinity();\n"
                   << funcBody << "\n}\n\n";
   ctx._collectedFunctions.emplace_back(funcName);
   ctx._collectedCode += bodyWithSigStrm.str();

   _xlArr = ctx._xlArr;
   _collectedFunctions = ctx._collectedFunctions;
   _collectedCode = ctx._collectedCode;

   return funcName;
}

void declareDispatcherCode(std::string const &funcName)
{
   std::string dispatcherCode = R"(
namespace RooFit {
namespace Experimental {

template <class Arg_t, int P>
auto FUNC_NAME(Arg_t &arg, CodegenContext &ctx, Prio<P> p)
{
   if constexpr (std::is_same<Prio<P>, PrioLowest>::value) {
      return FUNC_NAME(arg, ctx);
   } else {
      return FUNC_NAME(arg, ctx, p.next());
   }
}

template <class Arg_t>
struct Caller_FUNC_NAME {

   static auto call(RooAbsArg &arg, CodegenContext &ctx)
   {
      return FUNC_NAME(static_cast<Arg_t &>(arg), ctx, PrioHighest{});
   }
};

} // namespace Experimental
} // namespace RooFit
   )";

   RooFit::Detail::replaceAll(dispatcherCode, "FUNC_NAME", funcName);
   gInterpreter->Declare(dispatcherCode.c_str());
}

// On Windows, exceptions cannot reliably unwind through Cling-generated callers.
// Discard the temporary code and throw once the outermost dispatch has returned.
void CodegenContext::reportDispatchError(std::string const &message)
{
   if (!_dispatchError)
      throw std::runtime_error(message);
   if (_dispatchError->empty())
      *_dispatchError = message;
}

namespace {

/// Get the overload of the function `funcName` for the class of the given
/// argument, as resolved by the interpreter.
template <class Func>
Func getDispatchedFunc(std::string const &funcName, RooAbsArg const &arg)
{
   // Cache the overload resolutions
   static std::unordered_map<std::string, std::unordered_map<TClass *, Func>> dispatchMaps;

   auto [entry, isNew] = dispatchMaps.try_emplace(funcName);
   if (isNew) {
      declareDispatcherCode(funcName);
   }
   auto &dispatchMap = entry->second;

   TClass *tclass = arg.IsA();
   auto found = dispatchMap.find(tclass);
   if (found != dispatchMap.end()) {
      return found->second;
   }

   // Can probably done with CppInterop in the future to avoid string manipulation.
   std::stringstream cmd;
   cmd << "&RooFit::Experimental::Caller_" << funcName << "<" << tclass->GetName() << ">::call;";
   TInterpreter::EErrorCode error = TInterpreter::kNoError;
   auto func = reinterpret_cast<Func>(gInterpreter->ProcessLine(cmd.str().c_str(), &error));
   if (error != TInterpreter::kNoError || !func)
      return nullptr;
   dispatchMap[tclass] = func;
   return func;
}

} // namespace

void codegen(RooAbsArg &arg, CodegenContext &ctx)
{
   auto func = getDispatchedFunc<void (*)(RooAbsArg &, CodegenContext &)>("codegenImpl", arg);
   if (!func) {
      ctx.reportDispatchError(std::string{"Failed to resolve codegenImpl for "} + arg.IsA()->GetName());
      ctx.addResult(&arg, "0.0");
      return;
   }
   func(arg, ctx);
}

std::string const &CodegenContext::getLogResult(RooAbsArg const &arg)
{
   auto found = _logNodeNames.find(arg.namePtr());
   if (found != _logNodeNames.end())
      return found->second;

   using Func = std::string (*)(RooAbsArg &, CodegenContext &);
   auto func = getDispatchedFunc<Func>("codegenLogImpl", arg);
   if (!func) {
      reportDispatchError(std::string{"Failed to resolve codegenLogImpl for "} + arg.IsA()->GetName());
      return _logNodeNames[arg.namePtr()] = "0.0";
   }
   const std::string logValue = func(const_cast<RooAbsArg &>(arg), *this);
   return _logNodeNames[arg.namePtr()] = saveResult(&arg, logValue);
}

} // namespace Experimental
} // namespace RooFit
