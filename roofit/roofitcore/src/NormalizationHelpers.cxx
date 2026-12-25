/*
 * Project: RooFit
 * Authors:
 *   Jonas Rembser, CERN 2023
 *
 * Copyright (c) 2023, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include <RooFit/Detail/NormalizationHelpers.h>

#include <RooAbsArg.h>
#include <RooArgList.h>
#include <RooAbsReal.h>
#include <RooArgSet.h>
#include <RooRealVar.h>

RooFit::Detail::CompileContext::CompileContext(RooArgSet const &topLevelNormSet) : _topLevelNormSet{topLevelNormSet} {}

RooFit::Detail::CompileContext::~CompileContext() {}

void RooFit::Detail::CompileContext::add(RooAbsArg &arg)
{
   _clonedArgsSet.emplace(arg.namePtr(), &arg);
}

RooAbsArg *RooFit::Detail::CompileContext::find(RooAbsArg &arg) const
{
   auto existingServerClone = _clonedArgsSet.find(arg.namePtr());
   if (existingServerClone != _clonedArgsSet.end()) {
      return existingServerClone->second;
   }
   return nullptr;
}

void RooFit::Detail::CompileContext::compileServers(RooAbsArg &arg, RooArgSet const &normSet)
{
   for (RooAbsArg *server : arg.servers()) {
      this->compile(*server, arg, normSet);
   }
   arg.redirectServers(_replacements);
}

void RooFit::Detail::CompileContext::compileServer(RooAbsArg &server, RooAbsArg &arg, RooArgSet const &normSet)
{
   this->compile(server, arg, normSet);
   arg.redirectServers(_replacements);
}

/// Return a copy of `args` where each element is replaced by its compiled
/// counterpart in this context, if there is one. Compiled objects that need to
/// remember a normalization set must store the compiled args: the original
/// args are not part of the compiled computation graph, so they are not
/// affected by later transformations of that graph (for example the renaming
/// of the channel observables in RooSimultaneous::compileForNormSet()).
RooArgSet RooFit::Detail::CompileContext::mapToCompiled(RooArgSet const &args) const
{
   RooArgSet out;
   for (RooAbsArg *arg : args) {
      RooAbsArg *compiled = find(*arg);
      out.add(compiled ? *compiled : *arg);
   }
   return out;
}

RooAbsArg *RooFit::Detail::CompileContext::compileImpl(RooAbsArg &arg, RooAbsArg &owner, RooArgSet const &normSet)
{
   if (auto existingServerClone = this->find(arg)) {
      // The clone lookup is by name, but redirectServers() needs a mapping
      // for each distinct instance of the same server.
      if (existingServerClone != &arg)
         _replacements.try_emplace(&arg, existingServerClone);
      return existingServerClone;
   }
   if (arg.isFundamental()) {
      const bool doClone =
         _shareVariables ? !dynamic_cast<RooRealVar const *>(&arg) : static_cast<bool>(_topLevelNormSet.find(arg));
      if (!doClone) {
         return nullptr;
      }
   }
   if (isMarkedAsCompiled(arg)) {
      return nullptr;
   }

   std::unique_ptr<RooAbsArg> newArg = arg.compileForNormSet(normSet, *this);
   markAsCompiled(*newArg);
   // The compiled arg takes the place of the original one, also among the
   // components of a RooAddPdf, which might only include some selected
   // components in the evaluation, e.g. for plotting.
   if (auto *newReal = dynamic_cast<RooAbsReal *>(newArg.get())) {
      newReal->selectComp(static_cast<RooAbsReal &>(arg).isSelectedComp());
   }
   _replacements[&arg] = newArg.get();
   this->add(*newArg);
   RooAbsArg *out = newArg.get();
   owner.addOwnedComponents(std::move(newArg));
   return out;
}

void RooFit::Detail::CompileContext::markAsCompiled(RooAbsArg &arg) const
{
   arg.setAttribute("_COMPILED");
}

/// Mark `arg` and every branch node reachable through its server tree as
/// already compiled. Use this after assembling or cloning a sub-graph
/// yourself inside `compileForNormSet`: it prevents a follow-up
/// `compileServers` call from re-cloning any of those internal nodes, while
/// still letting the recursive descent reach the genuine leaves
/// (fundamental observables and parameters) at the bottom of the tree.
void RooFit::Detail::CompileContext::markSubtreeAsCompiled(RooAbsArg &arg) const
{
   RooArgSet branches;
   arg.branchNodeServerList(&branches);
   for (RooAbsArg *b : branches) {
      markAsCompiled(*b);
   }
}

bool RooFit::Detail::CompileContext::isMarkedAsCompiled(RooAbsArg const &arg) const
{
   return arg.getAttribute("_COMPILED");
}
