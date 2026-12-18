//--------------------------------------------------------------------*- C++ -*-
// CLING - the C++ LLVM-based InterpreterG :)
// author:  Vassil Vassilev <vvasilev@cern.ch>
//
// This file is dual-licensed: you can choose to license it under the University
// of Illinois Open Source License or the GNU Lesser General Public License. See
// LICENSE.TXT for details.
//------------------------------------------------------------------------------

#include "CppInterOp/CppInterOp.h"
#include "Unwrap.h"
#include "CppInterOp/Error.h"

// Generated at configure time; defines CPPINTEROP_BAKED_INTERPRETER_ARGS
// and CPPINTEROP_CLANG_RESOURCE_DIR when the build baked them in.
#include "BakedArgs.h"
#include "Compatibility.h"
#include "ErrorInternal.h"
#include "InterpreterInfo.h"
#include "Sins.h" // for access to private members
#include "Tracing.h"

// MSan workaround for clang-repl <= 23: __clang_Interpreter_SetValueNoAlloc
// receives JIT-emitted values through varargs, and MSan cannot track shadow
// across that JIT/native boundary -- the returned Value carries correct bits
// but an uninit shadow, which trips downstream reads (convertTo, ~Value).
// Waiting for llvm/llvm-project#196894; unpoison locally until it lands.
#if defined(__has_feature)
#if __has_feature(memory_sanitizer) && LLVM_VERSION_MAJOR <= 23
#include <sanitizer/msan_interface.h>
#define CPPINTEROP_MSAN_UNPOISON_VALUE(v) __msan_unpoison(&(v), sizeof(v))
#else
#define CPPINTEROP_MSAN_UNPOISON_VALUE(v) ((void)0)
#endif
#else
#define CPPINTEROP_MSAN_UNPOISON_VALUE(v) ((void)0)
#endif

#include "clang/AST/Attrs.inc"
#include "clang/AST/CXXInheritance.h"
#include "clang/AST/Comment.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclAccessPair.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/GlobalDecl.h"
#include "clang/AST/Mangle.h"
#include "clang/AST/NestedNameSpecifier.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/QualTypeNames.h"
#include "clang/AST/RawCommentList.h"
#include "clang/AST/RecordLayout.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/Type.h"
#include "clang/AST/VTableBuilder.h"
#include "clang/Basic/Builtins.h"
#include "clang/Basic/CharInfo.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/LangStandard.h"
#include "clang/Basic/Linkage.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Interpreter/Interpreter.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Overload.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/Redeclaration.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/TemplateDeduction.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/ExecutionEngine/JITSymbol.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/CoreContainers.h"
#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <sys/types.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <unordered_map>
#include <utility>
// Stream redirect.
#ifdef _WIN32
#include <io.h>
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
// For exec().
#include <stdio.h>
#define popen(x, y) (_popen(x, y))
#define pclose (_pclose)
#endif
#else
#include <dlfcn.h>
#include <unistd.h>
#endif // WIN32
#include <vector>

//  Runtime symbols required if the library using JIT (Cpp::Evaluate) does
//  not link to llvm
#if !defined(CPPINTEROP_USE_CLING) && !defined(EMSCRIPTEN)
struct __clang_Interpreter_NewTag {
} __ci_newtag;
#if CLANG_VERSION_MAJOR > 21
extern "C" void* __clang_Interpreter_SetValueWithAlloc(void* This, void* OutVal,
                                                       void* OpaqueType);
#else
void* __clang_Interpreter_SetValueWithAlloc(void* This, void* OutVal,
                                            void* OpaqueType);
#endif

extern "C" void __clang_Interpreter_SetValueNoAlloc(void* This, void* OutVal,
                                                    void* OpaqueType, ...);
#endif // CPPINTEROP_USE_CLING

// LSan ships as part of ASan only on Linux and macOS. MSVC and
// Emscripten set the ASan feature macros but do not provide
// __lsan_ignore_object, so emitting the hook there would fail to
// JIT-link the wrapper.
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) &&                            \
    (defined(__SANITIZE_ADDRESS__) ||                                          \
     (defined(__has_feature) && __has_feature(address_sanitizer)))
#define CPPINTEROP_ASAN_BUILD 1
#endif

namespace Cpp {

using namespace clang;
using namespace llvm;

static void DefaultProcessCrashHandler(void*);

/// Set by UseExternalInterpreter to suppress llvm_shutdown at process exit
/// -- the client owns LLVM in that case.
static bool SkipShutDown = false;

/// RAII guard whose dtor calls llvm_shutdown for the owned-interpreter case.
/// Constructed as a function-local static AFTER sInterpreters, so its dtor
/// fires FIRST (reverse-of-construction); llvm_shutdown then drains the
/// ManagedStatic registry, including sInterpreters, deterministically.
/// The llvm_shutdown call itself is gated on LLVM 24+. Waiting for
/// Platform::lookupResolvedInitSymbols (llvm/llvm-project#196874) which makes
/// ~Interpreter's JIT deinit skip lazy materialization. On older LLVM
/// the same chain SEGFAULTs in cleanUp against destroyed function-local
/// statics, so the dtor is a no-op and sInterpreters leaks instead.
struct InterpreterShutdown {
  ~InterpreterShutdown() {
    if (!SkipShutDown) {
#if LLVM_VERSION_MAJOR > 23
      llvm::llvm_shutdown();
#endif
    }
  }
};

// Function-static storage for interpreters
static std::deque<InterpreterInfo>&
GetInterpreters(bool SetCrashHandler = true) {
  static llvm::ManagedStatic<std::deque<InterpreterInfo>> sInterpreters;
  static std::once_flag ProcessInitialized;
  std::call_once(ProcessInitialized, [SetCrashHandler]() {
    if (SetCrashHandler)
      llvm::sys::PrintStackTraceOnErrorSignal("CppInterOp");

    if (getenv("CPPINTEROP_LOG") != nullptr)
      CppInterOp::Tracing::InitTracing();

    // Initialize all targets (required for device offloading)
    llvm::InitializeAllTargetInfos();
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmParsers();
    llvm::InitializeAllAsmPrinters();

    // Pipe / OOM / crash handlers replicate what InitLLVM did before it was
    // dropped. Skipped when the host owns LLVM -- they're its decision.
    if (SetCrashHandler) {
      llvm::sys::SetOneShotPipeSignalFunction(
          llvm::sys::DefaultOneShotPipeSignalHandler);
      llvm::sys::AddSignalHandler(DefaultProcessCrashHandler,
                                  /*Cookie=*/nullptr);
      llvm::install_out_of_memory_new_handler();
    }
  });

  // Constructed after sInterpreters above, so its dtor fires first at
  // process exit; see InterpreterShutdown.
  static InterpreterShutdown Shutdown;

  return *sInterpreters;
}

// Global crash handler for the entire process
static void DefaultProcessCrashHandler(void*) {
  // Access the static deque via the getter
  std::deque<InterpreterInfo>& Interps = GetInterpreters();

  llvm::errs() << "\n**************************************************\n";
  llvm::errs() << "  CppInterOp CRASH DETECTED\n";
  if (CppInterOp::Tracing::TheTraceInfo) {
    std::string Path = CppInterOp::Tracing::TheTraceInfo->writeToFile();
    if (!Path.empty())
      llvm::errs() << "  Reproducer saved to: " << Path << "\n";
    else
      llvm::errs() << "  Failed to write reproducer file.\n";
  } else {
    llvm::errs() << "  Re-run with CPPINTEROP_LOG=1 for a crash reproducer\n";
  }

  if (!Interps.empty()) {
    llvm::errs() << "  Active Interpreters:\n";
    for (const auto& Info : Interps) {
      if (Info.Interpreter)
        llvm::errs() << "    - " << Info.Interpreter << "\n";
    }
  }

  llvm::errs() << "**************************************************\n";
  llvm::errs().flush();

  // Print backtrace (includes JIT symbols if registered)
  llvm::sys::PrintStackTrace(llvm::errs());

  llvm::errs() << "**************************************************\n";
  llvm::errs().flush();

  // The process must actually terminate for EXPECT_DEATH to pass.
  // We use _exit to avoid calling atexit() handlers which might be corrupted.
  llvm::sys::Process::Exit(/*RetCode=*/1, /*NoCleanup=*/false);
}

static void RegisterInterpreter(compat::Interpreter* I, bool Owned,
                                std::vector<std::string> ArgvStorage = {}) {
  std::deque<InterpreterInfo>& Interps = GetInterpreters(Owned);
  Interps.emplace_back(I, Owned, std::move(ArgvStorage));
  InstallDiagConsumer(&Interps.back());
}

static InterpreterInfo& getInterpInfo(compat::Interpreter* I = nullptr) {
  auto& Interps = GetInterpreters();
  assert(!Interps.empty() &&
         "Interpreter instance must be set before calling this!");
  if (I) {
    for (auto& Info : Interps)
      if (Info.Interpreter == I)
        return Info;
  }
  return Interps.back();
}

static compat::Interpreter& getInterp(InterpRef I = nullptr) {
  if (I)
    return *unwrap<compat::Interpreter>(I);
  return *getInterpInfo().Interpreter;
}

CPPINTEROP_API InterpreterInfo* GetInterpInfo(InterpRef I) {
  return &getInterpInfo(I ? unwrap<compat::Interpreter>(I) : nullptr);
}

InterpRef GetInterpreter() {
  INTEROP_TRACE();
  std::deque<InterpreterInfo>& Interps = GetInterpreters();
  if (Interps.empty())
    return INTEROP_RETURN(nullptr);
  return INTEROP_RETURN(Interps.back().Interpreter);
}

void UseExternalInterpreter(InterpRef I) {
  INTEROP_TRACE(I);
  assert(GetInterpreters(false).empty() && "sInterpreter already in use!");
  SkipShutDown = true;
  RegisterInterpreter(unwrap<compat::Interpreter>(I), /*Owned=*/false);
  return INTEROP_VOID_RETURN();
}

bool ActivateInterpreter(InterpRef I) {
  INTEROP_TRACE(I);
  if (!I)
    return INTEROP_RETURN(false);

  std::deque<InterpreterInfo>& Interps = GetInterpreters();
  auto* Interp = unwrap<compat::Interpreter>(I);
  auto found =
      std::find_if(Interps.begin(), Interps.end(), [Interp](const auto& Info) {
        return Info.Interpreter == Interp;
      });
  if (found == Interps.end())
    return INTEROP_RETURN(false);

  if (std::next(found) != Interps.end()) // if not already last element.
    std::rotate(found, found + 1, Interps.end());

  return INTEROP_RETURN(true); // success
}

bool DeleteInterpreter(InterpRef I /*=nullptr*/) {
  INTEROP_TRACE(I);
  std::deque<InterpreterInfo>& Interps = GetInterpreters();
  if (Interps.empty())
    return INTEROP_RETURN(false);

  if (!I) {
    Interps.pop_back(); // Triggers ~InterpreterInfo() and potential delete
    return INTEROP_RETURN(true);
  }

  auto* Interp = unwrap<compat::Interpreter>(I);
  auto found =
      std::find_if(Interps.begin(), Interps.end(), [Interp](const auto& Info) {
        return Info.Interpreter == Interp;
      });
  if (found == Interps.end())
    return INTEROP_RETURN(false); // failure

  Interps.erase(found);
  return INTEROP_RETURN(true);
}

static clang::Sema& getSema() { return getInterp().getCI()->getSema(); }
static clang::ASTContext& getASTContext() { return getSema().getASTContext(); }

static void ForceCodeGen(Decl* D, compat::Interpreter& I) {
  // The decl was deferred by CodeGen. Force its emission.
  // FIXME: In ASTContext::DeclMustBeEmitted we should check if the
  // Decl::isUsed is set or we should be able to access CodeGen's
  // addCompilerUsedGlobal.
  ASTContext& C = I.getSema().getASTContext();

  D->addAttr(UsedAttr::CreateImplicit(C));
#ifdef CPPINTEROP_USE_CLING
  cling::Interpreter::PushTransactionRAII RAII(&I);
  I.getCI()->getASTConsumer().HandleTopLevelDecl(DeclGroupRef(D));
#else // CLANG_REPL
  I.getCI()->getASTConsumer().HandleTopLevelDecl(DeclGroupRef(D));
  // Take the newest llvm::Module produced by CodeGen and send it to JIT.
  auto GeneratedPTU = I.Parse("");
  if (!GeneratedPTU)
    llvm::logAllUnhandledErrors(GeneratedPTU.takeError(), llvm::errs(),
                                "[ForceCodeGen] Failed to generate PTU:");

  // From cling's BackendPasses.cpp
  // FIXME: We need to upstream this code in IncrementalExecutor::addModule
  for (auto& GV : GeneratedPTU->TheModule->globals()) {
    llvm::GlobalValue::LinkageTypes LT = GV.getLinkage();
    if (GV.isDeclaration() || !GV.hasName() ||
        GV.getName().starts_with(".str") ||
        !llvm::GlobalVariable::isDiscardableIfUnused(LT) ||
        LT != llvm::GlobalValue::InternalLinkage)
      continue; // nothing to do
    GV.setLinkage(llvm::GlobalValue::WeakAnyLinkage);
  }
  if (auto Err = I.Execute(*GeneratedPTU))
    llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(),
                                "[ForceCodeGen] Failed to execute PTU:");
#endif
}

// Force emission of a variable's definition by synthesizing an odr-use of
// it, instead of ForceCodeGen's UsedAttr route. The UsedAttr route records
// the emitted global in codegen's llvm.used list as a weak handle; the
// handle can go null (global deleted) before a later incremental PTU's
// emitUsed runs, and release-built clang dereferences it without checking —
// a process crash that accumulates with interpreter state rather than
// tracing to any one declaration. The odr-use anchor is a dummy global
// initialized with the variable's address, built directly through Sema (the
// AST that parsing "&var" would produce — no source-text round-trip), so
// the definition flows through the regular deferred-decl path and leaves no
// used-list residue. Returns false when the odr-use cannot be built — the
// caller falls back to ForceCodeGen.
// FIXME: Remove the synthesized-anchor mechanism once clang grows a direct
// interpreter emission API for a GlobalDecl (the emitUsed hardening it
// depends on landed via llvm/llvm-project#210959):
#if CLANG_VERSION_MAJOR >= 24
#warning "Revisit EmitVariableViaOdrUse: a direct-emission API may exist now"
#endif
static bool EmitVariableViaOdrUse(compat::Interpreter& I, VarDecl* VD) {
  // A reference cannot conjure a definition that does not exist: the dummy
  // would carry an unresolvable symbol into the JIT (Emscripten's dynamic
  // loader rejects the whole module over it, and the stale entry then
  // breaks every later load in the process). The UsedAttr fallback defers
  // harmlessly for definition-less declarations.
  VarDecl* Def = VD->getDefinition();
  if (!Def)
    return false;

  Sema& S = I.getCI()->getSema();
  ASTContext& C = S.getASTContext();

  // Open the synthesizing region before ANY Sema work: odr-use marking in
  // BuildDeclRefExpr can trigger an immediate static-member instantiation,
  // and cling's DeclCollector aborts on instantiation callbacks that arrive
  // outside an active transaction. (Inert under clang-repl — TODO destructor
  // in Compatibility.h.)
  compat::SynthesizingCodeRAII RAII(&I);

  // Build '&VD' the way the parser would; the address-of marks Def
  // odr-used, which is what schedules the deferred definition.
  ExprResult Ref = S.BuildDeclRefExpr(Def, Def->getType().getNonReferenceType(),
                                      VK_LValue, SourceLocation());
  if (Ref.isInvalid())
    return false;
  ExprResult AddrOf =
      S.CreateBuiltinUnaryOp(SourceLocation(), UO_AddrOf, Ref.get());
  if (AddrOf.isInvalid())
    return false;

  // Anchor the odr-use in an external-linkage dummy the JIT must emit; the
  // initializer's implicit conversion to 'const void*' is Sema-checked, so
  // exotic types fail over to the fallback instead of asserting.
  // FIXME: The synthesized nodes are parked in the TU for the rest of the
  // session; move them under a scratch area whose AST nodes get deallocated
  // after emission.
  std::string DummyName = "__cppinterop_odr_use_v" +
                          std::to_string(getInterpInfo(&I).OdrUseCounter++);
  QualType Ty = C.getPointerType(C.VoidTy.withConst());
  TranslationUnitDecl* TU = C.getTranslationUnitDecl();
  VarDecl* Dummy = VarDecl::Create(C, TU, SourceLocation(), SourceLocation(),
                                   &C.Idents.get(DummyName), Ty,
                                   C.getTrivialTypeSourceInfo(Ty), SC_None);
  S.AddInitializerToDecl(Dummy, AddrOf.get(), /*DirectInit=*/false);
  if (Dummy->isInvalidDecl())
    return false;
  TU->addDecl(Dummy);

  // Under cling the RAII's transaction commit (at scope exit) triggers
  // emission of everything collected above plus this dummy.
  I.getCI()->getASTConsumer().HandleTopLevelDecl(DeclGroupRef(Dummy));
#ifndef CPPINTEROP_USE_CLING
  // FIXME: Parsing an empty string is the only way to flush incremental
  // CodeGen for a decl handed straight to the consumer — the state-reset
  // bug SynthesizingCodeRAII's clang-repl destructor should eventually
  // own. Drop this when it does.
  auto GeneratedPTU = I.Parse("");
  if (llvm::Error Err =
          !GeneratedPTU ? GeneratedPTU.takeError() : I.Execute(*GeneratedPTU)) {
    llvm::consumeError(std::move(Err));
    return false;
  }
#endif
  return true;
}

#define DEBUG_TYPE "jitcall"
bool JitCall::AreArgumentsValid(void* result, ArgList args, void* self,
                                size_t nary) const {
  bool Valid = true;
  if (Cpp::IsConstructor(m_FD)) {
    assert(result && "Must pass the location of the created object!");
    Valid &= (bool)result;
  }
  if (Cpp::GetFunctionRequiredArgs(m_FD) > args.m_ArgSize) {
    assert(0 && "Must pass at least the minimal number of args!");
    Valid = false;
  }
  if (args.m_ArgSize) {
    assert(args.m_Args != nullptr && "Must pass an argument list!");
    Valid &= (bool)args.m_Args;
  }
  if (!Cpp::IsConstructor(m_FD) && !Cpp::IsDestructor(m_FD) &&
      Cpp::IsMethod(m_FD) && !Cpp::IsStaticMethod(m_FD)) {
    assert(self && "Must pass the pointer to object");
    Valid &= (bool)self;
  }
  const auto* FD = cast<FunctionDecl>(unwrap<Decl>(m_FD));
  if (!FD->getReturnType()->isVoidType() && !result) {
    assert(0 && "We are discarding the return TyRef of the function!");
    Valid = false;
  }
  if (Cpp::IsConstructor(m_FD) && nary == 0UL) {
    assert(0 && "Number of objects to construct should be atleast 1");
    Valid = false;
  }
  if (Cpp::IsConstructor(m_FD)) {
    const auto* CD = cast<CXXConstructorDecl>(unwrap<Decl>(m_FD));
    if (CD->getMinRequiredArguments() != 0 && nary > 1) {
      assert(0 &&
             "Cannot pass initialization parameters to array new construction");
      Valid = false;
    }
  }
  assert(m_Kind != kDestructorCall && "Wrong overload!");
  Valid &= m_Kind != kDestructorCall;
  return Valid;
}

// Trace-hook impls reached via DispatchRaw from JitCall's inline body.
// Off-trace the slot is nullptr and these never run.
void CppInterOpTraceJitCallInvokeImpl(const JitCall* JC, void* result,
                                      void** args, std::size_t nargs,
                                      void* self) {
  auto* TI = CppInterOp::Tracing::TheTraceInfo;
  if (!TI)
    return;
  std::string Name;
  llvm::raw_string_ostream OS(Name);
  const auto* FD = unwrap<FunctionDecl>(JC->m_FD);
  FD->getNameForDiagnostic(OS, FD->getASTContext().getPrintingPolicy(),
                           /*Qualified=*/true);
  LLVM_DEBUG(dbgs() << "Run '" << Name << "', compiled at: "
                    << (void*)JC->m_GenericCall << " with result at: " << result
                    << " , args at: " << args << " , arg count: " << nargs
                    << " , self at: " << self << "\n";);
  std::string SelfPart = self ? TI->lookupHandle(self) : "";
  TI->appendToLog(llvm::formatv("  // JitCall::Invoke {0}(nargs={1}, self={2})",
                                Name, nargs,
                                SelfPart.empty() ? "nullptr" : SelfPart));
}

void CppInterOpTraceJitCallInvokeDestructorImpl(const JitCall* JC, void* object,
                                                unsigned long nary,
                                                int withFree) {
  auto* TI = CppInterOp::Tracing::TheTraceInfo;
  if (!TI)
    return;
  std::string Name;
  llvm::raw_string_ostream OS(Name);
  const auto* FD = unwrap<FunctionDecl>(JC->m_FD);
  FD->getNameForDiagnostic(OS, FD->getASTContext().getPrintingPolicy(),
                           /*Qualified=*/true);
  LLVM_DEBUG(dbgs() << "Finish '" << Name
                    << "', compiled at: " << (void*)JC->m_DestructorCall);
  std::string ObjPart = object ? TI->lookupHandle(object) : "nullptr";
  TI->appendToLog(
      llvm::formatv("  // JitCall::InvokeDestructor {0}(object={1}, nary={2}, "
                    "withFree={3})",
                    Name, ObjPart, nary, withFree));
}

// Post-invoke trace hook reached via DispatchRaw. Constructors and
// pointer/reference returns deposit a fresh T* at *result; registering
// it as vN lets later trace lines render the name instead of
// `nullptr /*unknown*/`. No-op for value or void returns.
void CppInterOpTraceJitCallInvokeReturnImpl(const JitCall* JC, void* result) {
  auto* TI = CppInterOp::Tracing::TheTraceInfo;
  if (!TI || !result)
    return;
  const auto* FD = unwrap<FunctionDecl>(JC->m_FD);
  bool RegisterPtr = isa<CXXConstructorDecl>(FD);
  if (!RegisterPtr) {
    QualType RT = FD->getReturnType();
    RegisterPtr = RT->isPointerType() || RT->isReferenceType();
  }
  if (!RegisterPtr)
    return;
  if (void* p = *static_cast<void* const*>(result))
    TI->getOrRegisterHandle(p);
}

#undef DEBUG_TYPE

std::string GetVersion() {
  INTEROP_TRACE();
  const char* const VERSION = CPPINTEROP_VERSION;
  std::string fullVersion = "CppInterOp version";
  fullVersion += VERSION;
  fullVersion += "\n (based on "
#ifdef CPPINTEROP_USE_CLING
                 "cling ";
#else
                 "clang-repl";
#endif // CPPINTEROP_USE_CLING
  return INTEROP_RETURN(fullVersion + "[" + clang::getClangFullVersion() +
                        "])\n");
}

std::string GetBuildInfo() {
  INTEROP_TRACE();
  // The right-hand side is a raw-string literal expression generated from
  // BuildInfo.inc.in via configure_file at CMake-configure time; it carries
  // the filtered CACHE_VARIABLES snapshot. Kept out of the INTEROP_RETURN
  // macro call so the preprocessor is not asked to expand a directive
  // inside macro arguments.
  std::string Info =
#include "CppInterOp/BuildInfo.inc"
      ;
  return INTEROP_RETURN(Info);
}

std::string Demangle(const std::string& mangled_name) {
  INTEROP_TRACE(mangled_name);
  // Both itaniumDemangle and microsoftDemangle return a malloc'd buffer
  // that the caller owns; the implicit std::string conversion copies the
  // bytes but never frees the original. See llvm/Demangle/Demangle.h.
#ifdef _WIN32
  char* Raw = microsoftDemangle(mangled_name, nullptr, nullptr);
#else
  char* Raw = llvm::itaniumDemangle(mangled_name);
#endif
  std::string demangle = Raw ? Raw : "";
  std::free(Raw);
  return INTEROP_RETURN(demangle);
}

void EnableDebugOutput(bool value /* =true*/) {
  INTEROP_TRACE(value);
  llvm::DebugFlag = value;
  return INTEROP_VOID_RETURN();
}

bool IsDebugOutputEnabled() {
  INTEROP_TRACE();
  return INTEROP_RETURN(llvm::DebugFlag);
}

static void InstantiateFunctionDefinition(Decl* D) {
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D)) {
    getSema().InstantiateFunctionDefinition(SourceLocation(), FD,
                                            /*Recursive=*/true,
                                            /*DefinitionRequired=*/true);
    compat::DiagnosticsEngineRAII diagsRAII(getSema().getDiagnostics(),
                                            !FD->isDefined());
  }
}

bool IsAggregate(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);

  // Aggregates are only arrays or tag decls.
  if (const auto* ValD = dyn_cast<ValueDecl>(D))
    if (ValD->getType()->isArrayType())
      return INTEROP_RETURN(true);

  // struct, class, union
  if (const auto* CXXRD = dyn_cast<CXXRecordDecl>(D))
    return INTEROP_RETURN(CXXRD->isAggregate());

  return INTEROP_RETURN(false);
}

bool IsNamespace(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);
  return INTEROP_RETURN(isa<NamespaceDecl>(D));
}

bool IsClass(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);
  return INTEROP_RETURN(isa<CXXRecordDecl>(D));
}

bool IsFunction(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);
  return INTEROP_RETURN(isa<FunctionDecl>(D));
}

bool IsFunctionPointerType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isFunctionPointerType());
}

bool IsClassPolymorphic(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);
  if (const auto* CXXRD = llvm::dyn_cast<CXXRecordDecl>(D))
    if (const auto* CXXRDD = CXXRD->getDefinition())
      return INTEROP_RETURN(CXXRDD->isPolymorphic());
  return INTEROP_RETURN(false);
}

static SourceLocation GetValidSLoc(Sema& semaRef) {
  auto& SM = semaRef.getSourceManager();
  return SM.getLocForStartOfFile(SM.getMainFileID());
}

namespace {
class clangSilent {
public:
  clangSilent(clang::DiagnosticsEngine& diag)
#if LLVM_VERSION_MAJOR < 23
      : fDiagEngine(diag),
        fOldDiagValue(fDiagEngine.getSuppressAllDiagnostics()) {
#else
      : fDiagEngine(diag), fOldClient(diag.getClient()),
        fOldOwnedClient(diag.takeClient()) {
#endif
#if LLVM_VERSION_MAJOR < 23
    fDiagEngine.setSuppressAllDiagnostics(true);
#else
    fDiagEngine.setClient(&fIgnoringClient, /*ShouldOwnClient=*/false);
#endif
  }

  ~clangSilent() {
#if LLVM_VERSION_MAJOR < 23
    fDiagEngine.setSuppressAllDiagnostics(fOldDiagValue);
#else
    if (fOldOwnedClient)
      fDiagEngine.setClient(fOldOwnedClient.release(),
                            /*ShouldOwnClient=*/true);
    else
      fDiagEngine.setClient(fOldClient, /*ShouldOwnClient=*/false);
#endif
  }

protected:
  clang::DiagnosticsEngine& fDiagEngine;
#if LLVM_VERSION_MAJOR < 23
  bool fOldDiagValue;
#else
  clang::DiagnosticConsumer* fOldClient;
  std::unique_ptr<clang::DiagnosticConsumer> fOldOwnedClient;
  clang::IgnoringDiagConsumer fIgnoringClient;
#endif
};

/// Renders the diagnostics emitted during its lifetime into a string, formatted
/// as clang prints them (with source snippets and instantiation notes), instead
/// of passing them to the installed consumer. Like clangSilent this keeps
/// probing operations quiet, but the diagnostics remain available to report
/// where appropriate.
class clangCapture {
public:
  clangCapture(clang::DiagnosticsEngine& diag, const clang::LangOptions& LO,
               const clang::Preprocessor* PP)
      : fDiagEngine(diag), fOldClient(diag.getClient()),
        fOldOwnedClient(diag.takeClient()), fStream(fText),
        fPrinter(fStream, diag.getDiagnosticOptions()) {
    // required to initialize the printer's internal clang::TextDiagnostic
    fPrinter.BeginSourceFile(LO, PP);
    fDiagEngine.setClient(&fPrinter, /*ShouldOwnClient=*/false);
  }

  ~clangCapture() {
    fPrinter.EndSourceFile();
    if (fOldOwnedClient)
      fDiagEngine.setClient(fOldOwnedClient.release(),
                            /*ShouldOwnClient=*/true);
    else
      fDiagEngine.setClient(fOldClient, /*ShouldOwnClient=*/false);
  }

  const std::string& str() {
    fStream.flush();
    return fText;
  }

private:
  clang::DiagnosticsEngine& fDiagEngine;
  clang::DiagnosticConsumer* fOldClient;
  std::unique_ptr<clang::DiagnosticConsumer> fOldOwnedClient;
  std::string fText;
  llvm::raw_string_ostream fStream;
  clang::TextDiagnosticPrinter fPrinter;
};
} // namespace

// See TClingClassInfo::IsLoaded
bool IsComplete(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  if (!DRef)
    return INTEROP_RETURN(false);

  const auto* D = unwrap<Decl>(DRef);

  if (isa<ClassTemplateSpecializationDecl>(D)) {
    QualType QT = QualType::getFromOpaquePtr(GetTypeFromScope(DRef).data);
    clang::Sema& S = getSema();
    SourceLocation fakeLoc = GetValidSLoc(S);
    compat::SynthesizingCodeRAII RAII(&getInterp());
    // Query only: attempting the implicit instantiation of a specialization
    // that can never be defined (its template is only declared) must neither
    // print an error nor leave the diagnostics engine in an error state that
    // poisons the next translation unit. Suppressed diagnostics still bump
    // the engine's trap counters (DiagnosticsEngine::ProcessDiag increments
    // TrapNumErrorsOccurred before the suppression check), and a prior
    // operation may already have flagged an error, so carry a trap over the
    // query and reset on any sign of diagnostics.
    clangSilent Silence(S.getDiagnostics());
    bool HadError = S.getDiagnostics().hasErrorOccurred();
    clang::DiagnosticErrorTrap Trap(S.getDiagnostics());
    bool complete = S.isCompleteType(fakeLoc, QT);
    if (HadError || Trap.hasErrorOccurred())
      S.getDiagnostics().Reset(/*soft=*/true);
    return INTEROP_RETURN(complete);
  }

  if (const auto* CXXRD = dyn_cast<CXXRecordDecl>(D))
    return INTEROP_RETURN(CXXRD->hasDefinition());
  else if (const auto* TD = dyn_cast<TagDecl>(D))
    return INTEROP_RETURN(TD->getDefinition());

  // Everything else is considered complete.
  return INTEROP_RETURN(true);
}

DeclRef GetOrForceDefinition(DeclRef DRef) {
  INTEROP_TRACE(DRef);
  if (!DRef)
    return INTEROP_RETURN(nullptr);

  auto* D = unwrap<clang::Decl>(DRef);

  if (auto* TD = dyn_cast<TagDecl>(D)) {
    if (!TD->getDefinition()) {
      clang::Sema& S = getSema();
      QualType QT = QualType::getFromOpaquePtr(GetTypeFromScope(DRef).data);
      SourceLocation fakeLoc = GetValidSLoc(S);
      compat::SynthesizingCodeRAII RAII(&getInterp());
      S.isCompleteType(fakeLoc, QT);
    }
    return INTEROP_RETURN(TD->getDefinition());
  }

  if (auto* FD = dyn_cast<FunctionDecl>(D)) {
    if (!FD->getDefinition() && FD->getTemplateInstantiationPattern())
      InstantiateFunctionDefinition(D);
    return INTEROP_RETURN(FD->getDefinition());
  }

  if (auto* VD = dyn_cast<VarDecl>(D))
    return INTEROP_RETURN(VD->getDefinition());

  return INTEROP_RETURN(nullptr);
}

// The definition of D if D is a class, forced into the AST if only a
// declaration is loaded (e.g. an autoload-annotated forward declaration
// injected by a runtime ROOT dictionary, which hasDefinition() does not
// complete). const_cast: completing the definition mutates the AST, but the
// definition is logically a read-only property of the class. Taking a mutable
// DeclRef in the public API would make unqualified calls in downstream
// wrappers ambiguous via ADL.
static CXXRecordDecl* GetCXXRecordDefinition(const Decl* D) {
  if (!isa_and_nonnull<CXXRecordDecl>(D))
    return nullptr;
  return dyn_cast_or_null<CXXRecordDecl>(unwrap<Decl>(
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      GetOrForceDefinition(DeclRef(const_cast<Decl*>(D)))));
}

size_t SizeOf(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  assert(DRef);
  if (!IsComplete(DRef))
    return INTEROP_RETURN(0);

  if (const auto* RD = dyn_cast<RecordDecl>(unwrap<Decl>(DRef))) {
    ASTContext& Context = RD->getASTContext();
    compat::SynthesizingCodeRAII RAII(&getInterp());
    const ASTRecordLayout& Layout = Context.getASTRecordLayout(RD);
    return INTEROP_RETURN(Layout.getSize().getQuantity());
  }

  return INTEROP_RETURN(0);
}

bool IsBuiltin(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType Ty = QualType::getFromOpaquePtr(TyRef.data);
  if (Ty->isBuiltinType() || Ty->isAnyComplexType())
    return INTEROP_RETURN(true);
  // Check for std::complex<T> specializations.
  if (const auto* RD = Ty->getAsCXXRecordDecl()) {
    if (const auto* CTSD = dyn_cast<ClassTemplateSpecializationDecl>(RD)) {
      IdentifierInfo* II = CTSD->getSpecializedTemplate()->getIdentifier();
      if (II && II->isStr("complex") &&
          CTSD->getDeclContext()->isStdNamespace())
        return INTEROP_RETURN(true);
    }
  }
  return INTEROP_RETURN(false);
}

bool IsTemplate(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::TemplateDecl>(D));
}

bool IsTemplateSpecialization(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(
      llvm::isa_and_nonnull<clang::ClassTemplateSpecializationDecl>(D));
}

bool IsTypedefed(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::TypedefNameDecl>(D));
}

bool IsAbstract(DeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* Def = GetCXXRecordDefinition(unwrap<clang::Decl>(DRef));
  return INTEROP_RETURN(Def && Def->isAbstract());
}

bool IsEnumScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::EnumDecl>(D));
}

bool IsEnumConstant(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::EnumConstantDecl>(D));
}

bool IsEnumType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isEnumeralType());
}

static bool isSmartPointer(const RecordType* RT) {
  auto IsUseCountPresent = [](const RecordDecl* Record) {
    ASTContext& C = Record->getASTContext();
    return !Record->lookup(&C.Idents.get("use_count")).empty();
  };
  auto IsOverloadedOperatorPresent = [](const RecordDecl* Record,
                                        OverloadedOperatorKind Op) {
    ASTContext& C = Record->getASTContext();
    DeclContextLookupResult Result =
        Record->lookup(C.DeclarationNames.getCXXOperatorName(Op));
    return !Result.empty();
  };

  const RecordDecl* Record = RT->getDecl();
  if (IsUseCountPresent(Record))
    return true;

  bool foundStarOperator = IsOverloadedOperatorPresent(Record, OO_Star);
  bool foundArrowOperator = IsOverloadedOperatorPresent(Record, OO_Arrow);
  if (foundStarOperator && foundArrowOperator)
    return true;

  const auto* CXXRecord = dyn_cast<CXXRecordDecl>(Record);
  if (!CXXRecord)
    return false;

  auto FindOverloadedOperators = [&](const CXXRecordDecl* Base) {
    // If we find use_count, we are done.
    if (IsUseCountPresent(Base))
      return false; // success.
    if (!foundStarOperator)
      foundStarOperator = IsOverloadedOperatorPresent(Base, OO_Star);
    if (!foundArrowOperator)
      foundArrowOperator = IsOverloadedOperatorPresent(Base, OO_Arrow);
    if (foundStarOperator && foundArrowOperator)
      return false; // success.
    return true;
  };

  return !CXXRecord->forallBases(FindOverloadedOperators);
}

bool IsSmartPtrType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (const RecordType* RT = QT->getAs<RecordType>()) {
    // Add quick checks for the std smart prts to cover most of the cases.
    std::string typeString = GetTypeAsString(TyRef);
    llvm::StringRef tsRef(typeString);
    if (tsRef.starts_with("std::unique_ptr") ||
        tsRef.starts_with("std::shared_ptr") ||
        tsRef.starts_with("std::weak_ptr"))
      return INTEROP_RETURN(true);
    return INTEROP_RETURN(isSmartPointer(RT));
  }
  return INTEROP_RETURN(false);
}

TypeRef GetIntegerTypeFromEnumScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  if (const auto* ED = llvm::dyn_cast_or_null<clang::EnumDecl>(D)) {
    return INTEROP_RETURN(ED->getIntegerType().getAsOpaquePtr());
  }

  return INTEROP_RETURN(nullptr);
}

TypeRef GetIntegerTypeFromEnumType(ConstTypeRef enum_type) {
  INTEROP_TRACE(enum_type);
  if (!enum_type)
    return INTEROP_RETURN(nullptr);

  QualType QT = QualType::getFromOpaquePtr(enum_type.data);
  if (const auto* ET = QT->getAs<EnumType>())
    return INTEROP_RETURN(ET->getDecl()->getIntegerType().getAsOpaquePtr());

  return INTEROP_RETURN(nullptr);
}

std::vector<DeclRef> GetEnumConstants(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);

  if (const auto* ED = llvm::dyn_cast_or_null<clang::EnumDecl>(D)) {
    std::vector<DeclRef> enum_constants;
    for (auto* ECD : ED->enumerators()) {
      enum_constants.push_back(ECD);
    }

    return INTEROP_RETURN(enum_constants);
  }

  return INTEROP_RETURN(std::vector<DeclRef>{});
}

TypeRef GetEnumConstantType(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  if (!DRef)
    return INTEROP_RETURN(nullptr);

  const auto* D = unwrap<clang::Decl>(DRef);
  if (const auto* ECD = llvm::dyn_cast<clang::EnumConstantDecl>(D))
    return INTEROP_RETURN(ECD->getType().getAsOpaquePtr());

  return INTEROP_RETURN(nullptr);
}

int64_t GetEnumConstantValue(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  if (const auto* ECD = llvm::dyn_cast_or_null<clang::EnumConstantDecl>(D)) {
    const llvm::APSInt& Val = ECD->getInitVal();
    if (Val.isRepresentableByInt64())
      return INTEROP_RETURN(Val.getExtValue());
    // Do not round-trip through a string and std::stoul: unsigned long is
    // 32 bit on LLP64/ILP32 and throws out_of_range for these values.
    return INTEROP_RETURN((int64_t)Val.getZExtValue());
  }
  return INTEROP_RETURN(0);
}

size_t GetSizeOfType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (const TagType* TT = QT->getAs<TagType>())
    return INTEROP_RETURN(SizeOf(TT->getDecl()));

  // FIXME: Can we get the size of a non-tag TyRef?
  auto TI = getSema().getASTContext().getTypeInfo(QT);
  size_t TypeSize = TI.Width;
  return INTEROP_RETURN(TypeSize / 8);
}

bool IsVariable(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::VarDecl>(D));
}

std::string GetName(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::NamedDecl>(DRef);

  if (llvm::isa_and_nonnull<TranslationUnitDecl>(D)) {
    return INTEROP_RETURN("");
  }

  if (const auto* ND = llvm::dyn_cast_or_null<NamedDecl>(D)) {
    return INTEROP_RETURN(ND->getNameAsString());
  }

  return INTEROP_RETURN("<unnamed>");
}

static std::string GetCompleteNameImpl(ConstDeclRef DRef, bool qualified) {
  auto& C = getSema().getASTContext();
  const auto* D = unwrap<Decl>(DRef);

  if (const auto* ND = llvm::dyn_cast_or_null<NamedDecl>(D)) {
    PrintingPolicy Policy = C.getPrintingPolicy();
    Policy.SuppressUnwrittenScope = true;
    // Keep scope and type names platform-independent: always drop inline
    // namespaces (libc++'s std::__1, libstdc++'s std::__cxx11) instead of
    // relying on the lookup-based "redundant qualifier" heuristic, and do
    // not substitute preferred names (libc++ tags basic_string<char> with
    // preferred_name(string)). cppyy matches these names against string
    // keys and uses them as Python scope paths.
    Policy.SuppressInlineNamespace =
        llvm::to_underlying(PrintingPolicy::SuppressInlineNamespaceMode::All);
    Policy.UsePreferredNames = false;
    if (qualified) {
      Policy.FullyQualifiedName = true;
      Policy.Suppress_Elab = true;
    } else {
      Policy.SuppressScope = true;
      compat::SuppressAnonymousTagLocations(Policy);
      Policy.SuppressTemplateArgsInCXXConstructors = false;
      Policy.SuppressDefaultTemplateArgs = false;
      Policy.AlwaysIncludeTypeForTemplateArgument = true;
    }

    if (const auto* TD = llvm::dyn_cast<TagDecl>(ND)) {
      std::string type_name;
      if (!qualified && TD->getIdentifier()) {
        // The name must be unqualified only for the tag itself; template
        // arguments have to keep their scopes (SuppressScope would strip
        // those too). getNameForDiagnostic prints the bare name and the
        // template arguments under the policy, dropping defaulted ones.
        Policy.SuppressScope = false;
        Policy.FullyQualifiedName = true;
        Policy.Suppress_Elab = true;
        Policy.SuppressDefaultTemplateArgs = true;
        // no literal suffixes on non-type arguments ("array<unsigned int,3>",
        // not "...3UL>"), matching the names ROOT and cppyy always exposed
        Policy.AlwaysIncludeTypeForTemplateArgument = false;
        llvm::raw_string_ostream name_stream(type_name);
        TD->getNameForDiagnostic(name_stream, Policy, /*Qualified=*/false);
        name_stream.flush();
        return type_name;
      }
      QualType QT = compat::GetTypeFromDecl(TD);
      QT.getAsStringInternal(type_name, Policy);
      return type_name;
    }
    if (const auto* FD = llvm::dyn_cast<FunctionDecl>(ND)) {
      std::string func_name;
      llvm::raw_string_ostream name_stream(func_name);
      FD->getNameForDiagnostic(name_stream, Policy, qualified);
      name_stream.flush();
      return func_name;
    }

    if (qualified) {
      std::string qual_name;
      llvm::raw_string_ostream OS(qual_name);
      ND->printQualifiedName(OS, Policy);
      OS.flush();
      return qual_name;
    }
    return ND->getNameAsString();
  }

  if (llvm::isa_and_nonnull<TranslationUnitDecl>(D)) {
    return "";
  }

  return "<unnamed>";
}

std::string GetCompleteName(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  return INTEROP_RETURN(GetCompleteNameImpl(DRef, /*qualified=*/false));
}

std::string GetQualifiedName(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);
  if (const auto* ND = llvm::dyn_cast_or_null<NamedDecl>(D)) {
    return INTEROP_RETURN(ND->getQualifiedNameAsString());
  }

  if (llvm::isa_and_nonnull<TranslationUnitDecl>(D)) {
    return INTEROP_RETURN("");
  }

  return INTEROP_RETURN("<unnamed>");
}

std::string GetQualifiedCompleteName(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  return INTEROP_RETURN(GetCompleteNameImpl(DRef, /*qualified=*/true));
}

std::string GetDoxygenComment(ConstDeclRef DRef, bool strip_comment_markers) {
  INTEROP_TRACE(DRef, strip_comment_markers);
  const auto* D = unwrap<Decl>(DRef);
  if (!D)
    return INTEROP_RETURN("");

  D = D->getCanonicalDecl();
  ASTContext& C = D->getASTContext();

  const RawComment* RC = C.getRawCommentForAnyRedecl(D);
  if (!RC)
    return INTEROP_RETURN("");

  (void)C.getCommentForDecl(D, /*PP=*/nullptr);

  const SourceManager& SM = C.getSourceManager();

  if (!strip_comment_markers)
    return INTEROP_RETURN(RC->getRawText(SM).str());

  return INTEROP_RETURN(RC->getFormattedText(SM, C.getDiagnostics()));
}

std::vector<DeclRef> GetUsingNamespaces(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);

  if (const auto* DC = llvm::dyn_cast_or_null<clang::DeclContext>(D)) {
    std::vector<DeclRef> namespaces;
    for (auto UD : DC->using_directives()) {
      namespaces.push_back(UD->getNominatedNamespace());
    }
    return INTEROP_RETURN(namespaces);
  }

  return INTEROP_RETURN(std::vector<DeclRef>{});
}

DeclRef GetGlobalScope() {
  INTEROP_TRACE();
  return INTEROP_RETURN(
      getSema().getASTContext().getTranslationUnitDecl()->getFirstDecl());
}

static Decl* GetScopeFromType(QualType QT) {
  if (auto* Type = QT.getCanonicalType().getTypePtrOrNull()) {
    Type = Type->getPointeeOrArrayElementType();
    Type = Type->getUnqualifiedDesugaredType();
    // getDecl() and getAsCXXRecordDecl() walk the redecl chain, which may
    // deserialize it.
    compat::SynthesizingCodeRAII RAII(&getInterp());
    if (auto* ET = llvm::dyn_cast<EnumType>(Type))
      return ET->getDecl();
    CXXRecordDecl* CXXRD = Type->getAsCXXRecordDecl();
    if (CXXRD)
      return CXXRD->getCanonicalDecl();
  }
  return 0;
}

DeclRef GetScopeFromType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(GetScopeFromType(QT));
}

static const clang::Decl* GetUnderlyingScopeImpl(const clang::Decl* D) {
  if (const auto* TND = dyn_cast_or_null<TypedefNameDecl>(D)) {
    if (auto* Scope = GetScopeFromType(TND->getUnderlyingType()))
      D = Scope;
  } else if (const auto* USS = dyn_cast_or_null<UsingShadowDecl>(D)) {
    if (const auto* Scope = USS->getTargetDecl())
      D = Scope;
  }

  return D->getCanonicalDecl();
}

// If D is a UsingShadowDecl whose target is a function-like decl,
// return that target; otherwise return D unchanged. The using-shadow
// is the only carrier of the "effective access" introduced into the
// derived class, so callers that need access info should consult D
// before unwrapping. DeclT is Decl or const Decl.
template <typename DeclT> static DeclT* UnwrapUsingShadowToFunction(DeclT* D) {
  if (const auto* USD = dyn_cast_or_null<UsingShadowDecl>(D))
    if (auto* Target = USD->getTargetDecl())
      if (isa<FunctionDecl, FunctionTemplateDecl>(Target))
        return Target;
  return D;
}

// Resolves the FunctionDecl a decl names, looking through a using-shadow and
// a template pattern. Null when the decl does not name a function.
static const clang::FunctionDecl* UnwrapToFunctionDecl(const clang::Decl* D) {
  D = UnwrapUsingShadowToFunction(D);
  if (const auto* FTD = dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();
  return dyn_cast_or_null<FunctionDecl>(D);
}

DeclRef GetUnderlyingScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  if (!DRef)
    return INTEROP_RETURN(nullptr);
  // Strip const at the API boundary: GetUnderlyingScope is a CONST
  // operation but returns a mutable DRef (callers may use the result
  // for further operations).
  return INTEROP_RETURN(const_cast<clang::Decl*>(
      GetUnderlyingScopeImpl(unwrap<clang::Decl>(DRef))));
}

DeclRef GetTemplatedDecl(DeclRef DRef) {
  INTEROP_TRACE(DRef);
  auto* D = unwrap<clang::Decl>(DRef);
  if (auto* CTSD =
          llvm::dyn_cast_or_null<clang::ClassTemplateSpecializationDecl>(D))
    return INTEROP_RETURN(
        CTSD->getSpecializedTemplate()->getTemplatedDecl()->getCanonicalDecl());
  if (auto* CTD = llvm::dyn_cast_or_null<clang::ClassTemplateDecl>(D))
    return INTEROP_RETURN(CTD->getTemplatedDecl()->getCanonicalDecl());
  if (auto* FTD = llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    return INTEROP_RETURN(FTD->getTemplatedDecl()->getCanonicalDecl());
  return INTEROP_RETURN(DRef);
}

DeclRef GetScope(const std::string& name, ConstDeclRef parent) {
  INTEROP_TRACE(name, parent);
  // FIXME: GetScope should be replaced by a general purpose lookup
  // and filter function. The function should be like GetNamed but
  // also take in a filter parameter which determines which results
  // to pass back
  if (name == "")
    return INTEROP_RETURN(GetGlobalScope());

  auto* ND = unwrap<NamedDecl>(GetNamed(name, parent));

  if (!ND || ND == (NamedDecl*)-1)
    return INTEROP_RETURN(nullptr);

  if (llvm::isa<NamespaceDecl>(ND) || llvm::isa<RecordDecl>(ND) ||
      llvm::isa<ClassTemplateDecl>(ND) || llvm::isa<TypedefNameDecl>(ND) ||
      llvm::isa<TypeAliasTemplateDecl>(ND) || llvm::isa<TypeAliasDecl>(ND))
    return INTEROP_RETURN(ND->getCanonicalDecl());

  return INTEROP_RETURN(nullptr);
}

DeclRef GetScopeFromCompleteName(const std::string& name) {
  INTEROP_TRACE(name);
  std::string delim = "::";
  size_t start = 0;
  size_t end = name.find(delim);
  DeclRef curr_scope = nullptr;
  while (end != std::string::npos) {
    curr_scope = GetScope(name.substr(start, end - start), curr_scope);
    start = end + delim.length();
    end = name.find(delim, start);
  }
  return INTEROP_RETURN(GetScope(name.substr(start, end), curr_scope));
}

// Sema::CurScope is private, but we need to reseat it briefly to drive
// Sema::LookupName at a synthesized point inside `Within`. The
// ALLOW_ACCESS/ACCESS pair from Sins.h gets us there without patching
// clang.
ALLOW_ACCESS(clang::Sema, CurScope, clang::Scope*);

namespace {
// Mirror DC's enclosing namespace nesting as a chain of clang::Scope*
// rooted at S.TUScope, each Scope's entity set to the matching
// DeclContext. Sema::CppLookupName walks this chain via getParent() and
// reads using-directives off each entity's NamespaceDecl, so this is
// enough to make unqualified lookup honour `using namespace ...;`
// declared inside DC.
clang::Scope* BuildSyntheticScopeChain(clang::Sema& S, clang::DeclContext* DC) {
  if (!DC || DC->isTranslationUnit())
    return S.TUScope;
  auto* Parent = BuildSyntheticScopeChain(S, DC->getParent());
  auto* Mine = new clang::Scope(Parent, clang::Scope::DeclScope, S.Diags);
  Mine->setEntity(DC);
  return Mine;
}

// RAII: build a synthetic DRef chain for `Within`, install it as
// Sema::CurScope, restore + delete on destruction. CppLookupName is
// read-only on Scope/Sema state (only getParent/getEntity/
// getLookupEntity/isDeclScope reads, plus a stack-local
// UnqualUsingDirectiveSet); freeing the synthetic scopes is the
// entire teardown — no ActOnPopScope needed because we never pushed
// any decl onto these scopes.
class SyntheticScopeChain {
public:
  SyntheticScopeChain(clang::Sema& Sema, clang::DeclContext* Within)
      : S(Sema), Innermost(BuildSyntheticScopeChain(Sema, Within)),
        Saved(ACCESS(Sema, CurScope)) {
    ACCESS(S, CurScope) = Innermost;
  }
  ~SyntheticScopeChain() {
    ACCESS(S, CurScope) = Saved;
    while (Innermost && Innermost != S.TUScope) {
      auto* Next = Innermost->getParent();
      delete Innermost;
      Innermost = Next;
    }
  }
  SyntheticScopeChain(const SyntheticScopeChain&) = delete;
  SyntheticScopeChain& operator=(const SyntheticScopeChain&) = delete;

  clang::Scope* get() const { return Innermost; }

private:
  clang::Sema& S;
  clang::Scope* Innermost;
  clang::Scope* Saved;
};

// Unqualified lookup of `Name` from a synthesized point inside `Within`
// ([basic.lookup.unqual]). Unlike the qualified lookup in GetNamed, it
// also searches the scopes enclosing Within and the using-directives
// reachable from them.
clang::NamedDecl* LookupUnqualified(clang::Sema& S,
                                    const clang::DeclarationName& Name,
                                    clang::DeclContext* Within) {
  SyntheticScopeChain Chain(S, Within);
  // NotForRedeclaration: ForVisibleRedeclaration causes Sema::CppLookupName
  // to return as soon as the innermost namespace doesn't directly contain
  // the name (SemaLookup.cpp:1545), which prevents using-directives from
  // an enclosing common-ancestor namespace from firing. We're doing
  // ordinary name lookup, not collecting redeclarations.
  clang::LookupResult R(S, Name, clang::SourceLocation(),
                        clang::Sema::LookupOrdinaryName,
                        RedeclarationKind::NotForRedeclaration);
  R.suppressDiagnostics();
  S.LookupName(R, Chain.get());
  // Match LookupResult2Decl from CppInterOpInterpreter.h (clang-repl-only
  // header, not included in CPPINTEROP_USE_CLING builds). Empty -> null;
  // single -> found decl; multi -> (D*)-1 sentinel, which IsVisibleName
  // still counts as visible.
  if (R.empty())
    return nullptr;
  R.resolveKind();
  if (R.isSingleResult())
    return llvm::dyn_cast<clang::NamedDecl>(R.getFoundDecl());
  return (clang::NamedDecl*)-1;
}
} // namespace

DeclRef GetNamed(const std::string& name, ConstDeclRef parent /*= nullptr*/) {
  INTEROP_TRACE(name, parent);
  clang::DeclContext* Within = nullptr;
  if (parent) {
    auto* D = unwrap<clang::Decl>(GetUnderlyingScope(parent));
    Within = llvm::dyn_cast<clang::DeclContext>(D);
  }
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (Within)
    Within->getPrimaryContext()->buildLookup();

  // Fast path: redeclaration-style qualified lookup, which resolves every
  // name declared in `Within` itself. Lookup::Named falls back to
  // LookupName(R, TUScope) when Within is null, so TU-level
  // using-directives are already handled there.
  auto* ND = CppInternal::utils::Lookup::Named(&getSema(), name, Within);
  if (ND && ND != (clang::NamedDecl*)-1)
    return INTEROP_RETURN(ND->getCanonicalDecl());

  // Redeclaration-style lookup stops at `Within` itself. Qualified name
  // lookup also searches the bases of a class ([class.qual]) and the
  // namespaces nominated by the using-directives of a namespace
  // ([namespace.qual]). Retry accordingly. The scopes enclosing `Within`
  // are not searched: N::x must not find a global x.
  //
  // The retry also runs when the fast path found several declarations.
  // Unlike qualified lookup, it finds hidden friends, so a function with
  // a hidden friend of the same name looks like an overload set to it.
  if (Within) {
    clang::DeclContext* LookupCtx = nullptr;
    if (auto* RD = llvm::dyn_cast<clang::CXXRecordDecl>(Within))
      LookupCtx = GetCXXRecordDefinition(RD);
    else if (llvm::isa<clang::NamespaceDecl>(Within))
      LookupCtx = Within->getPrimaryContext();
    if (!LookupCtx)
      return INTEROP_RETURN(nullptr);
    auto& S = getSema();
    clang::DeclarationName DName = &S.Context.Idents.get(name);
    clang::LookupResult R(S, DName, clang::SourceLocation(),
                          clang::Sema::LookupOrdinaryName,
                          RedeclarationKind::NotForRedeclaration);
    R.suppressDiagnostics();
    S.LookupQualifiedName(R, LookupCtx);
    if (R.empty())
      return INTEROP_RETURN(nullptr);
    R.resolveKind();
    if (!R.isSingleResult())
      return INTEROP_RETURN(nullptr);
    return INTEROP_RETURN(R.getFoundDecl()->getCanonicalDecl());
  }

  return INTEROP_RETURN(nullptr);
}

bool IsVisibleName(const std::string& name, ConstDeclRef parent /*= nullptr*/) {
  INTEROP_TRACE(name, parent);
  clang::DeclContext* Within = nullptr;
  if (parent) {
    auto* D = unwrap<clang::Decl>(GetUnderlyingScope(parent));
    Within = llvm::dyn_cast<clang::DeclContext>(D);
  }
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (Within)
    Within->getPrimaryContext()->buildLookup();

  // LookupUnqualified returns the (D*)-1 sentinel for overload sets and
  // ambiguous results, which still means the name exists.
  clang::DeclarationName DName = &getSema().Context.Idents.get(name);
  return INTEROP_RETURN(LookupUnqualified(getSema(), DName, Within) != nullptr);
}

DeclRef GetParentScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  // const_cast: the returned DeclRef is a mutable DRef, so the caller may
  // mutate the AST. Walking parents is logically const, but the return TyRef
  // is the mutable DRef.
  auto* D = const_cast<Decl*>(unwrap<clang::Decl>(DRef));

  if (llvm::isa_and_nonnull<TranslationUnitDecl>(D)) {
    return INTEROP_RETURN(nullptr);
  }
  // For a method handle that is a using-shadow, the parent must be the
  // target's declaring class, not the class holding the using-declaration:
  // callers (e.g. CPyCppyy) use it to adjust `this` to the declaring base's
  // subobject, and the wrapper calls the target through that base type.
  D = UnwrapUsingShadowToFunction(D);
  auto* ParentDC = D->getDeclContext();

  // A linkage spec (`extern "C++" { ... }`) or C++20 `export` block is not a
  // scope, skip to the enclosing scope. E.g. on Windows the canonical
  // declaration of namespace std comes from an `extern "C++"` block in the
  // MSVC CRT headers, which would otherwise become an "<unnamed>" parent of
  // std.
  while (ParentDC && (llvm::isa<LinkageSpecDecl>(ParentDC) ||
                      llvm::isa<ExportDecl>(ParentDC)))
    ParentDC = ParentDC->getParent();

  if (!ParentDC)
    return INTEROP_RETURN(nullptr);

  auto* P = clang::Decl::castFromDeclContext(ParentDC)->getCanonicalDecl();

  if (auto* TU = llvm::dyn_cast_or_null<TranslationUnitDecl>(P))
    return INTEROP_RETURN(TU->getFirstDecl());

  return INTEROP_RETURN(P);
}

size_t GetNumBases(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<Decl>(DRef);

  // hasDefinition() completes the redecl chain (dataPtr), which may
  // deserialize it; so does getNumBases() below.
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (const auto* CTSD =
          llvm::dyn_cast_or_null<ClassTemplateSpecializationDecl>(D))
    if (!CTSD->hasDefinition())
      // const_cast: see GetCXXRecordDefinition.
      compat::InstantiateClassTemplateSpecialization(
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          getInterp(), const_cast<ClassTemplateSpecializationDecl*>(CTSD));
  const auto* Def = GetCXXRecordDefinition(D);
  return INTEROP_RETURN(Def ? Def->getNumBases() : 0);
}

DeclRef GetBaseClass(ConstDeclRef DRef, size_t ibase) {
  INTEROP_TRACE(DRef, ibase);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  const auto* CXXRD = GetCXXRecordDefinition(unwrap<Decl>(DRef));
  if (!CXXRD || CXXRD->getNumBases() <= ibase)
    return INTEROP_RETURN(nullptr);

  auto TyRef = (CXXRD->bases_begin() + ibase)->getType();
  if (const auto* RT = TyRef->getAs<RecordType>())
    return INTEROP_RETURN(RT->getDecl()->getCanonicalDecl());

  return INTEROP_RETURN(nullptr);
}

// FIXME: Consider dropping this interface as it seems the same as
// IsTypeDerivedFrom.
bool IsSubclass(ConstDeclRef derived, ConstDeclRef base) {
  INTEROP_TRACE(derived, base);
  if (derived == base)
    return INTEROP_RETURN(true);

  if (!derived || !base)
    return INTEROP_RETURN(false);

  const auto* derived_D = unwrap<clang::Decl>(derived);
  const auto* base_D = unwrap<clang::Decl>(base);

  if (!isa<CXXRecordDecl>(derived_D) || !isa<CXXRecordDecl>(base_D))
    return INTEROP_RETURN(false);

  const auto* Derived = cast<CXXRecordDecl>(derived_D);
  const auto* Base = cast<CXXRecordDecl>(base_D);

  // This interface historically ignores access specifiers: interactive and
  // binding use cases pass derived objects where a base is expected also
  // for non-public bases. The exception is when both classes are
  // instantiations of the same class template: there, non-public
  // derivation is a recursive implementation detail (e.g. MSVC's
  // std::tuple derives privately from the tuple of its tail elements) and
  // accepting the derived instantiation for its base instantiation would
  // silently reinterpret the object - a tuple must never be passed as its
  // own tail. Require a public path in that case only.
  if (!IsTypeDerivedFrom(GetTypeFromScope(Derived), GetTypeFromScope(Base)))
    return INTEROP_RETURN(false);

  const auto* DerivedCTSD = llvm::dyn_cast<ClassTemplateSpecializationDecl>(Derived);
  const auto* BaseCTSD = llvm::dyn_cast<ClassTemplateSpecializationDecl>(Base);
  if (!DerivedCTSD || !BaseCTSD ||
      DerivedCTSD->getSpecializedTemplate()->getCanonicalDecl() !=
          BaseCTSD->getSpecializedTemplate()->getCanonicalDecl())
    return INTEROP_RETURN(true);

  // distinct handles may refer to the same class (Sema::IsDerivedFrom above
  // accepts identical types, the base-path walk below would not)
  if (Derived->getCanonicalDecl() == Base->getCanonicalDecl())
    return INTEROP_RETURN(true);

  const CXXRecordDecl* Def = Derived->getDefinition();
  if (!Def)
    return INTEROP_RETURN(false);

  CXXBasePaths Paths(/*FindAmbiguities=*/true, /*RecordPaths=*/true,
                     /*DetectVirtual=*/false);
  if (!Def->isDerivedFrom(Base, Paths))
    return INTEROP_RETURN(false);

  for (const CXXBasePath& Path : Paths)
    if (Path.Access == AS_public)
      return INTEROP_RETURN(true);

  return INTEROP_RETURN(false);
}

// Copied from VTableBuilder.cpp
// This is an internal helper function for the CppInterOp library (as evident
// by the 'static' declaration), while the similar GetBaseClassOffset()
// function below is exposed to library users.
static int64_t ComputeBaseOffset(ASTContext& Context,
                                 const CXXRecordDecl* DerivedRD,
                                 const CXXBasePath& Path, const void* address) {
  CharUnits NonVirtualOffset = CharUnits::Zero();

  unsigned NonVirtualStart = 0;
  const CXXRecordDecl* VirtualBase = nullptr;

  // First, look for the virtual base class.
  for (int I = Path.size(), E = 0; I != E; --I) {
    const CXXBasePathElement& Element = Path[I - 1];

    if (Element.Base->isVirtual()) {
      NonVirtualStart = I;
      QualType VBaseType = Element.Base->getType();
      VirtualBase = VBaseType->getAsCXXRecordDecl();
      break;
    }
  }

  // Now compute the non-virtual offset.
  for (unsigned I = NonVirtualStart, E = Path.size(); I != E; ++I) {
    const CXXBasePathElement& Element = Path[I];

    // Check the base class offset.
    const ASTRecordLayout& Layout = Context.getASTRecordLayout(Element.Class);

    const CXXRecordDecl* Base = Element.Base->getType()->getAsCXXRecordDecl();

    NonVirtualOffset += Layout.getBaseClassOffset(Base);
  }

  // FIXME: This should probably use CharUnits or something. Maybe we should
  // even change the base offsets in ASTRecordLayout to be specified in
  // CharUnits.
  // return BaseOffset(DerivedRD, VirtuaBose, aBlnVirtualOffset);
  if (VirtualBase) {
    CharUnits VirtualOffset;

    if (address) {
      const char* Object = static_cast<const char*>(address);
      if (Context.getTargetInfo().getCXXABI().isMicrosoft()) {
        const ASTRecordLayout& Layout = Context.getASTRecordLayout(DerivedRD);
        CharUnits VBPtrOffset = Layout.getVBPtrOffset();
        auto& VTContext =
            *cast<MicrosoftVTableContext>(Context.getVTableContext());
        unsigned VBTableIndex =
            VTContext.getVBTableIndex(DerivedRD, VirtualBase);
        const char* VBTable = nullptr;
        std::memcpy(static_cast<void*>(&VBTable),
                    Object + VBPtrOffset.getQuantity(), sizeof(VBTable));
        int32_t Offset = 0;
        std::memcpy(&Offset, VBTable + (VBTableIndex * sizeof(Offset)),
                    sizeof(Offset));

        // Microsoft vbtable entries are relative to the vbptr, not the object.
        VirtualOffset = VBPtrOffset + CharUnits::fromQuantity(Offset);
      } else {
        auto& VTContext =
            *cast<ItaniumVTableContext>(Context.getVTableContext());
        CharUnits VBaseOffsetOffset =
            VTContext.getVirtualBaseOffsetOffset(DerivedRD, VirtualBase);
        const char* VTable = nullptr;
        std::memcpy(static_cast<void*>(&VTable), Object, sizeof(VTable));

        // Itanium virtual base offsets are relative to this subobject. The
        // slot is relative to the vtable address point and can follow vcall
        // offsets, so obtain it from the vtable context.
        ptrdiff_t Offset = 0;
        std::memcpy(&Offset, VTable + VBaseOffsetOffset.getQuantity(),
                    sizeof(Offset));
        VirtualOffset = CharUnits::fromQuantity(Offset);
      }
    } else {
      const ASTRecordLayout& Layout = Context.getASTRecordLayout(DerivedRD);
      VirtualOffset = Layout.getVBaseClassOffset(VirtualBase);
    }

    return (NonVirtualOffset + VirtualOffset).getQuantity();
  }
  return NonVirtualOffset.getQuantity();
}

int64_t GetBaseClassOffset(ConstDeclRef derived, ConstDeclRef base,
                           const void* address) {
  INTEROP_TRACE(derived, base, address);
  if (base == derived)
    return INTEROP_RETURN(0);

  assert(derived || base);

  compat::SynthesizingCodeRAII RAII(&getInterp());

  const auto* DD = unwrap<Decl>(derived);
  const auto* BD = unwrap<Decl>(base);
  if (!isa<CXXRecordDecl>(DD) || !isa<CXXRecordDecl>(BD))
    return INTEROP_RETURN(-1);
  const auto* DCXXRD = cast<CXXRecordDecl>(DD);
  const auto* BCXXRD = cast<CXXRecordDecl>(BD);
  // GCC's -Wmaybe-uninitialized false-positives here only under ASan:
  // -fsanitize=address keeps the SmallDenseMap's union storage live across
  // poison/unpoison calls and blocks the SROA pass that normally folds away
  // the LargeRep read on the Small==true branch. The load survives into the
  // IR the uninit pass sees, and it can no longer prove the `Small` guard.
  // Clang's analyzer does not false-positive here; plain-O2 GCC does not
  // either. Narrow the suppression to GCC + ASan.
#if defined(__GNUC__) && !defined(__clang__) && defined(__SANITIZE_ADDRESS__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
  CXXBasePaths Paths(/*FindAmbiguities=*/false, /*RecordPaths=*/true,
                     /*DetectVirtual=*/false);
#if defined(__GNUC__) && !defined(__clang__) && defined(__SANITIZE_ADDRESS__)
#pragma GCC diagnostic pop
#endif
  DCXXRD->isDerivedFrom(BCXXRD, Paths);

  // FIXME: We might want to cache these requests as they seem expensive.
  return INTEROP_RETURN(ComputeBaseOffset(getSema().getASTContext(), DCXXRD,
                                          Paths.front(), address));
}

template <typename DeclType, typename HandleType>
static void GetClassDecls(ConstDeclRef DRef, std::vector<HandleType>& methods) {
  if (!DRef)
    return;

  // Unwrap to mutable: ForceDeclarationOfImplicitMembers is a lazy-init
  // operation on the AST, logically const for the caller.
  Decl* D = const_cast<Decl*>(unwrap<clang::Decl>(DRef));

  if (auto* TD = dyn_cast<TypedefNameDecl>(D)) {
    DeclRef Scope = GetScopeFromType(TD->getUnderlyingType());
    D = unwrap<clang::Decl>(Scope);
  }

  if (!D || !isa<CXXRecordDecl>(D))
    return;

  auto* CXXRD = dyn_cast<CXXRecordDecl>(D);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (auto* CTSD = dyn_cast<ClassTemplateSpecializationDecl>(CXXRD)) {
    QualType QT = compat::GetTypeFromDecl(CTSD);
    if (!getSema().isCompleteType(CTSD->getLocation(), QT))
      return; // Unsuccesfull instantiaton
  }

  if (CXXRD->hasDefinition())
    CXXRD = CXXRD->getDefinition();
  getSema().ForceDeclarationOfImplicitMembers(CXXRD);
  for (Decl* DI : CXXRD->decls()) {
    if (auto* MD = dyn_cast<DeclType>(DI))
      methods.push_back(MD);
    else if (auto* USD = dyn_cast<UsingShadowDecl>(DI)) {
      auto* MD = dyn_cast<DeclType>(USD->getTargetDecl());
      if (!MD)
        continue;

      auto* CUSD = dyn_cast<ConstructorUsingShadowDecl>(DI);
      if (!CUSD) {
        // Push the using-shadow rather than the target so that the
        // effective access (USD->getAccess()) reachable from the
        // introducing class is preserved for downstream consumers.
        methods.push_back(USD);
        continue;
      }

      auto* CXXCD = dyn_cast_or_null<CXXConstructorDecl>(CUSD->getTargetDecl());
      if (!CXXCD) {
        methods.push_back(MD);
        continue;
      }
      if (CXXCD->isDeleted())
        continue;
      // Do not expose the base's parameterless default/copy/move
      // constructors: callers (e.g. cppyy) treat the class' own special
      // members as authoritative, and the call layer refuses to invoke
      // special members injected by a using declaration (see
      // make_narg_call_with_return). Note that a constructor with defaulted
      // parameters, e.g. Base(int n = 0), must stay: its non-default form is
      // a genuinely inherited constructor.
      if (CXXCD->getNumParams() == 0 || CXXCD->isCopyOrMoveConstructor())
        continue;

      // Result is appended to the decls, i.e. CXXRD, iterator
      // non-shadowed decl will be push_back later
      // methods.push_back(Result);
      getSema().findInheritingConstructor(SourceLocation(), CXXCD, CUSD);
    }
  }
}

void GetClassMethods(ConstDeclRef DRef, std::vector<FuncRef>& methods) {
  INTEROP_TRACE(DRef, INTEROP_OUT(methods));
  GetClassDecls<CXXMethodDecl>(DRef, methods);
  return INTEROP_VOID_RETURN();
}

void GetFunctionTemplatedDecls(ConstDeclRef DRef,
                               std::vector<FuncRef>& methods) {
  INTEROP_TRACE(DRef, INTEROP_OUT(methods));
  GetClassDecls<FunctionTemplateDecl>(DRef, methods);
  return INTEROP_VOID_RETURN();
}

bool HasDefaultConstructor(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);

  if (const auto* CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(D))
    return INTEROP_RETURN(CXXRD->hasDefaultConstructor());

  return INTEROP_RETURN(false);
}

FuncRef GetDefaultConstructor(compat::Interpreter& interp, DeclRef DRef) {
  if (!HasDefaultConstructor(DRef))
    return nullptr;

  auto* CXXRD = unwrap<clang::CXXRecordDecl>(DRef);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  return interp.getCI()->getSema().LookupDefaultConstructor(CXXRD);
}

FuncRef GetDefaultConstructor(DeclRef DRef) {
  INTEROP_TRACE(DRef);
  return INTEROP_RETURN(GetDefaultConstructor(getInterp(), DRef));
}

FuncRef GetDestructor(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  // ForceDeclarationOfImplicitMembers is a lazy-init operation.
  auto* D = const_cast<Decl*>(unwrap<clang::Decl>(DRef));

  if (auto* CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(D)) {
    getSema().ForceDeclarationOfImplicitMembers(CXXRD);
    return INTEROP_RETURN(CXXRD->getDestructor());
  }

  return INTEROP_RETURN(nullptr);
}

void DumpScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  const auto* D = unwrap<clang::Decl>(DRef);
  D->dump();
  return INTEROP_VOID_RETURN();
}

// Map an operator spelling (e.g. "operator==") to the CXXOperatorName its
// overloads are stored under, since identifier lookup never matches them.
// Returns an empty DeclarationName for non-operators (e.g. "operators_count"),
// leaving the caller on the identifier path. We can't use LookupOperatorName
// for this: it ignores class members, which this entry point must also find.
static DeclarationName getCXXOperatorDeclName(ASTContext& Ctx,
                                              llvm::StringRef name) {
  static constexpr llvm::StringRef OperatorPrefix("operator");
  if (!name.consume_front(OperatorPrefix) || name.empty() ||
      clang::isAsciiIdentifierContinue(
          static_cast<unsigned char>(name.front())))
    return DeclarationName();

  llvm::StringRef Spelling = name.trim();
#define OVERLOADED_OPERATOR(OpName, OpSpelling, Token, Unary, Binary,          \
                            MemberOnly)                                        \
  if (Spelling == (OpSpelling))                                                \
    return Ctx.DeclarationNames.getCXXOperatorName(clang::OO_##OpName);
#include "clang/Basic/OperatorKinds.def"
#undef OVERLOADED_OPERATOR
  return DeclarationName();
}

std::vector<FuncRef> GetFunctionsUsingName(ConstDeclRef DRef,
                                           const std::string& name) {
  INTEROP_TRACE(DRef, name);

  if (!DRef || name.empty())
    return INTEROP_RETURN(std::vector<FuncRef>{});

  const auto* D = unwrap<Decl>(GetUnderlyingScope(DRef));

  std::vector<FuncRef> funcs;
  auto& S = getSema();
  auto& Ctx = getASTContext();

  DeclarationName DName = getCXXOperatorDeclName(Ctx, name);
  if (!DName)
    DName = &Ctx.Idents.get(name);

  clang::LookupResult R(S, DName, SourceLocation(), Sema::LookupOrdinaryName,
                        RedeclarationKind::ForVisibleRedeclaration);

  auto* Within = Decl::castToDeclContext(D);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (Within)
    Within->getPrimaryContext()->buildLookup();
  CppInternal::utils::Lookup::Named(&S, R, Within);

  if (R.empty())
    return INTEROP_RETURN(funcs);

  R.resolveKind();

  for (auto* Found : R) {
    if (llvm::isa<FunctionDecl>(Found))
      funcs.push_back(Found);
    else if (auto* USD = llvm::dyn_cast<UsingShadowDecl>(Found)) {
      if (auto* FTD = llvm::dyn_cast<FunctionDecl>(USD->getTargetDecl()))
        funcs.push_back(FTD);
    }
  }

  return INTEROP_RETURN(funcs);
}

TypeRef GetFunctionReturnType(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionDecl>(D)) {
    QualType Type = FD->getReturnType();
    if (Type->isUndeducedAutoType()) {
      bool needInstantiation = false;
      if (IsTemplatedFunction(FD) && !FD->isDefined())
        needInstantiation = true;
      if (const auto* MD = llvm::dyn_cast<clang::CXXMethodDecl>(FD)) {
        if (IsTemplateSpecialization(MD->getParent()))
          needInstantiation = true;
      }

      if (needInstantiation && FD->getTrailingRequiresClause()) {
        compat::SynthesizingCodeRAII RAII(&getInterp());
        clang::ConstraintSatisfaction Satisfaction;
        if (getSema().CheckFunctionConstraints(FD, Satisfaction) ||
            !Satisfaction.IsSatisfied)
          needInstantiation = false;
      }

      if (needInstantiation) {
        // Lazy AST instantiation — logically const for the caller.
        InstantiateFunctionDefinition(
            const_cast<Decl*>(static_cast<const Decl*>(FD)));
      }
      Type = FD->getReturnType();
    }
    return INTEROP_RETURN(Type.getAsOpaquePtr());
  }

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    return INTEROP_RETURN(
        (FD->getTemplatedDecl())->getReturnType().getAsOpaquePtr());

  return INTEROP_RETURN(nullptr);
}

OwnershipBehaviour GetOwnershipBehaviour(ConstFuncRef Fn) {
  INTEROP_TRACE(Fn);
  if (!Fn)
    return INTEROP_RETURN(OwnershipBehaviour::Unknown);
  const auto* FD = UnwrapToFunctionDecl(unwrap<clang::Decl>(Fn));
  if (!FD)
    return INTEROP_RETURN(OwnershipBehaviour::Unknown);

  OwnershipBehaviour result = OwnershipBehaviour::Unknown;
  for (const auto* FDA : FD->specific_attrs<OwnershipAttr>()) {
    switch (FDA->getOwnKind()) {
    case OwnershipAttr::Returns:
      result = result | OwnershipBehaviour::OwnershipReturns;
      break;
    case OwnershipAttr::Takes:
      result = result | OwnershipBehaviour::OwnershipTakes;
      break;
    case OwnershipAttr::Holds:
      result = result | OwnershipBehaviour::OwnershipHolds;
      break;
    }
  }
  return INTEROP_RETURN(result);
}

uint64_t GetDeallocationIndexes(ConstFuncRef Fn) {
  INTEROP_TRACE(Fn);
  if (!Fn)
    return INTEROP_RETURN(uint64_t{0});
  const auto* FD = UnwrapToFunctionDecl(unwrap<clang::Decl>(Fn));
  if (!FD)
    return INTEROP_RETURN(uint64_t{0});
  uint64_t result = 0;
  for (const auto* attr : FD->specific_attrs<OwnershipAttr>()) {
    if (attr->getOwnKind() == OwnershipAttr::Returns)
      continue;
    for (const auto& Idx : attr->args()) {
      unsigned index = Idx.getASTIndex();
      if (index < 64)
        result |= (uint64_t{1} << index);
    }
  }
  return INTEROP_RETURN(result);
}

int GetAllocationSizeParamIndex(ConstFuncRef Fn) {
  INTEROP_TRACE(Fn);
  if (!Fn)
    return INTEROP_RETURN(-1);
  const auto* FD = UnwrapToFunctionDecl(unwrap<clang::Decl>(Fn));
  if (!FD)
    return INTEROP_RETURN(-1);
  for (const auto* attr : FD->specific_attrs<OwnershipAttr>()) {
    if (attr->getOwnKind() != OwnershipAttr::Returns || attr->args().empty())
      continue;
    return INTEROP_RETURN(static_cast<int>(attr->args_begin()->getASTIndex()));
  }
  return INTEROP_RETURN(-1);
}

AllocType IsAllocator(ConstFuncRef Fn) {
  INTEROP_TRACE(Fn);
  if (!Fn)
    return INTEROP_RETURN(AllocType::Unknown);
  if (const auto* FD = UnwrapToFunctionDecl(unwrap<clang::Decl>(Fn))) {
    if (FD->getBuiltinID() == Builtin::ID::BImalloc)
      return INTEROP_RETURN(AllocType::Malloc);
    if (const auto* FDA = FD->getAttr<RestrictAttr>()) {
      if (FDA->getSemanticSpelling() != RestrictAttr::Declspec_restrict)
        return INTEROP_RETURN(AllocType::Malloc);
    }

    if (const auto* FDA = FD->getAttr<OwnershipAttr>()) {
      if (FDA->getOwnKind() == OwnershipAttr::Returns)
        return INTEROP_RETURN(AllocType::Malloc);
    }

    if (FD->hasAttr<CFReturnsRetainedAttr>() ||
        FD->hasAttr<NSReturnsRetainedAttr>() ||
        FD->hasAttr<OSReturnsRetainedAttr>())
      return INTEROP_RETURN(AllocType::Malloc);

    for (const auto* attr : FD->attrs()) {
      llvm::StringRef attrName;
      if (const auto* swiftAttr = dyn_cast<clang::SwiftAttrAttr>(attr))
        attrName = swiftAttr->getAttribute();
      else if (const auto* annotateAttr = dyn_cast<clang::AnnotateAttr>(attr))
        attrName = annotateAttr->getAnnotation();
      else
        continue;
      attrName.consume_front("returns_");
      if (attrName == "cppAllocNone")
        return INTEROP_RETURN(AllocType::None);
      if (attrName == "cppAllocNew")
        return INTEROP_RETURN(AllocType::New);
      if (attrName == "cppAllocNewArr")
        return INTEROP_RETURN(AllocType::NewArr);
      if (attrName == "cppAllocMalloc")
        return INTEROP_RETURN(AllocType::Malloc);
      if (attrName == "cppAllocOperatorNew")
        return INTEROP_RETURN(AllocType::OperatorNew);
      if (attrName == "cppAllocOperatorNewArr")
        return INTEROP_RETURN(AllocType::OperatorNewArr);
    }
  }

  return INTEROP_RETURN(AllocType::Unknown);
}

// We follow Clang's convention for ownership attributes, parameters are 1
// indexed. Therefore if a function has an implicit this, you should use
// cppDeallocDelete_2 to labeling first actual parameter, also it is not allowed
// to label implicit `this`.
// Function appends a DeallocType to the vector taken, for every argument in
// the function including implicit this. If an argument does not have an
// deallocation ownership, Opaque value is added.
bool IsDeallocator(ConstFuncRef Fn, std::vector<DeallocType>& VPP) {
  INTEROP_TRACE(Fn, INTEROP_OUT(VPP));
  const auto* FD = UnwrapToFunctionDecl(unwrap<clang::Decl>(Fn));
  if (!FD)
    return INTEROP_RETURN(false);
  const auto* MD = dyn_cast<CXXMethodDecl>(FD);
  const bool hasImplicitThis = MD && MD->isImplicitObjectMemberFunction();
  const unsigned numParam = FD->getNumParams();
  std::vector<DeallocType> newVPP(numParam + hasImplicitThis,
                                  DeallocType::Opaque);
  if (FD->getBuiltinID() == Builtin::ID::BIfree) {
    VPP.push_back(DeallocType::Free);
    return INTEROP_RETURN(true);
  }
  for (const auto* FDA : FD->specific_attrs<OwnershipAttr>()) {
    // If it does not return, either holds or takes
    if (FDA->getOwnKind() == OwnershipAttr::Returns)
      continue;
    // If GCC's ownership attrs are used, it is assumed to be free
    for (const ParamIdx index : FDA->args())
      // Self can not be attributed with ownership_attr
      newVPP[index.getLLVMIndex()] = DeallocType::Free;
  }
  // Traverse annotate_attrs
  for (const auto* FDA : FD->specific_attrs<AnnotateAttr>()) {
    llvm::StringRef attrName = FDA->getAnnotation();
    DeallocType kind;
    if (attrName == "cppDeallocFree")
      kind = DeallocType::Free;
    else if (attrName == "cppDeallocDelete")
      kind = DeallocType::Delete;
    else if (attrName == "cppDeallocDeleteArr")
      kind = DeallocType::DeleteArr;
    else if (attrName == "cppDeallocNone")
      kind = DeallocType::None;
    // If annotate_attr is any other thing continue
    else
      continue;
    // If attribute has no argument, it is assumed to attribute
    // for first index (after implicit this)
    if (FDA->args_size() == 0) {
      if (numParam >= 1)
        newVPP[hasImplicitThis] = kind;
      continue;
    }
    // Traverse all args of annotate_attr
    for (const auto* E : FDA->args()) {
      // Since we support FTDs, we must do that check
      if (E->isValueDependent())
        continue;
      Expr::EvalResult evalRes;
      // Not int
      if (!E->EvaluateAsInt(evalRes, FD->getASTContext()))
        continue;
      const int64_t index = evalRes.Val.getInt().getSExtValue();
      if (index < 1 || (uint64_t)index > newVPP.size() ||
          (index == 1 && hasImplicitThis))
        continue;
      newVPP[index - 1] = kind;
    }
  }
  // Traverse APINotes attrs
  for (const auto* FDA : FD->specific_attrs<SwiftAttrAttr>()) {
    llvm::StringRef attrName = FDA->getAttribute();
    attrName.consume_front("returns_");
    llvm::SmallVector<llvm::StringRef, 8> tokens;
    attrName.split(tokens, ' ', -1, false);
    for (llvm::StringRef token : tokens) {
      DeallocType kind;
      if (token.consume_front("cppDeallocDeleteArr"))
        kind = DeallocType::DeleteArr;
      else if (token.consume_front("cppDeallocDelete"))
        kind = DeallocType::Delete;
      else if (token.consume_front("cppDeallocFree"))
        kind = DeallocType::Free;
      else if (token.consume_front("cppDeallocNone"))
        kind = DeallocType::None;
      else
        continue;
      // If attribute is cppDealloc`DeallocType` without index,
      // it is assumed to be attribute for first index (after implicit this)
      if (token.empty()) {
        if (numParam >= 1)
          newVPP[hasImplicitThis] = kind;
        continue;
      }
      unsigned index;
      if (!token.consume_front("_") || token.getAsInteger(10, index) ||
          index < 1 || index > newVPP.size() || (hasImplicitThis && index == 1))
        continue;
      newVPP[index - 1] = kind;
    }
  }
  VPP.insert(VPP.end(), newVPP.begin(), newVPP.end());
  return INTEROP_RETURN(true);
}

bool IsFunctionProtoType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  const auto* T = QT.getTypePtr();
  return INTEROP_RETURN(llvm::isa_and_nonnull<clang::FunctionProtoType>(T));
}

static std::optional<AllocType>
AnalyzeAllocType(const clang::FunctionDecl* Fn,
                 std::unordered_map<const clang::FunctionDecl*,
                                    std::optional<AllocType>>& visitedFuncs);

namespace {
struct AllocationTraverser : RecursiveASTVisitor<AllocationTraverser> {
  std::unordered_map<const clang::VarDecl*, std::optional<AllocType>> varMap;
  std::unordered_map<const clang::FunctionDecl*, std::optional<AllocType>>&
      visitedFuncs;
  // Result var keeps the combination all possible values of previous return
  // statements
  std::optional<AllocType> result;
  // A map every branch writes the previous value of overwriten variables
  std::unordered_map<const clang::VarDecl*, std::optional<AllocType>>* undoLog =
      nullptr;

  AllocationTraverser(std::unordered_map<const clang::FunctionDecl*,
                                         std::optional<AllocType>>& cache)
      : visitedFuncs(cache) {}

  // Do not analyze lambda functions' bodies.
  bool TraverseLambdaExpr(clang::LambdaExpr*) { return true; }

  // Do not analyze inside of TagDecls(structs/unions/class)
  bool TraverseDecl(clang::Decl* D) {
    if (llvm::isa_and_nonnull<clang::TagDecl>(D))
      return true;
    return RecursiveASTVisitor::TraverseDecl(D);
  }

  std::optional<AllocType> join(std::optional<AllocType> a,
                                std::optional<AllocType> b) {
    if (a == AllocType::Null)
      return b;

    if (b == AllocType::Null)
      return a;

    if (a == b)
      return a;
    return AllocType::Unknown;
  }
  void undoOnVarMap() {
    for (auto& [VD, oldVal] : *undoLog)
      varMap[VD] = oldVal;
  }

  bool TraverseIfStmt(clang::IfStmt* IS) {
    TraverseStmt(IS->getConditionVariableDeclStmt());
    TraverseStmt(IS->getCond());
    auto* undoLogCopy = undoLog;
    std::unordered_map<const clang::VarDecl*, std::optional<AllocType>>
        undoLogThen;
    undoLog = &undoLogThen;
    TraverseStmt(IS->getThen());
    auto* elseBranch = IS->getElse();
    // There is no else
    if (!elseBranch) {
      for (auto& [VD, val] : undoLogThen) {
        // Overwrite varMap with join of overwriten and previous value
        varMap[VD] = join(val, varMap[VD]);
        // If branch is nested, inform upper branch about your changes
        if (undoLogCopy)
          undoLogCopy->try_emplace(VD, val);
      }
      undoLog = undoLogCopy;
      return true;
    }

    // Save overwriten values in if branch to join
    std::unordered_map<const clang::VarDecl*, std::optional<AllocType>>
        valuesInIfBranch;
    for (auto& [VD, val] : undoLogThen)
      valuesInIfBranch[VD] = varMap[VD];

    // Take changes on varMap back before going to else branch
    undoOnVarMap();

    std::unordered_map<const clang::VarDecl*, std::optional<AllocType>>
        undoLogElse;
    undoLog = &undoLogElse;
    TraverseStmt(elseBranch);

    for (auto& [VD, val] : undoLogElse) {
      auto it2 = valuesInIfBranch.find(VD);
      // If var is just changed in else branch
      if (it2 == valuesInIfBranch.end()) {
        varMap[VD] = join(val, varMap[VD]);
        continue;
      }
      // If var is changed in both
      varMap[VD] = join(varMap[VD], it2->second);
    }

    for (auto& [VD, val] : valuesInIfBranch)
      // If var is changed in both, varMap carries new value from ELSE, if it is
      // just changed in THEN, varMap carries old value, so both situation
      // yields to same
      varMap[VD] = join(val, varMap[VD]);

    // Inform upper branch about changes done for both inner if and else branch
    if (undoLogCopy) {
      for (auto& [VD, val] : undoLogThen)
        undoLogCopy->try_emplace(VD, val);
      for (auto& [VD, val] : undoLogElse)
        undoLogCopy->try_emplace(VD, val);
    }

    undoLog = undoLogCopy;
    return true;
  }

  bool VisitVarDecl(VarDecl* VD) {
    Expr* expr = VD->getInit();
    if (expr)
      varMap[VD] = handleExpr(expr);
    else
      varMap[VD] = AllocType::None;
    return true;
  }

  bool VisitBinaryOperator(clang::BinaryOperator* BO) {
    Expr* LHS = BO->getLHS();
    LHS = LHS->IgnoreParenCasts();
    auto* DRE = dyn_cast<DeclRefExpr>(LHS);
    if (!DRE)
      return true;

    auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
    // FIXME: BindingDecls are not handled
    if (!VD)
      return true;

    if (BO->getOpcode() == BO_Assign) {
      if (undoLog)
        undoLog->try_emplace(VD, varMap[VD]);
      Expr* RHS = BO->getRHS();
      varMap[VD] = handleExpr(RHS);
      return true;
    }
    if (BO->isCompoundAssignmentOp()) {
      if (undoLog)
        undoLog->try_emplace(VD, varMap[VD]);
      varMap[VD] = AllocType::Unknown;
      return true;
    }
    return true;
  }

  bool VisitReturnStmt(ReturnStmt* RS) {
    const clang::Expr* retExpr = RS->getRetValue();
    // Tmp is current return statement's AllocType value, result is combination
    // of previous return statements
    std::optional<AllocType> tmp = handleExpr(retExpr);
    if (!tmp.has_value())
      return true;
    if (!result.has_value()) {
      result = tmp;
      return true;
    }
    // If function's allocation behaviour differs between different cases,
    // analyzer returns unknown.
    result = join(result, tmp);
    if (result == AllocType::Unknown)
      return false;
    return true;
  }

  std::optional<AllocType> handleCall(const clang::CallExpr* CE) {
    if (const auto* FD = CE->getDirectCallee()) {
      if (FD->getBuiltinID() == Builtin::ID::BImalloc)
        return AllocType::Malloc;
      if (FD->getBuiltinID() == Builtin::ID::BI__builtin_operator_new)
        return AllocType::OperatorNew;
      // Detects operator new/new[]/delete/delete[]
      if (FD->isReplaceableGlobalAllocationFunction()) {
        switch (FD->getOverloadedOperator()) {
        case OO_New:
          return AllocType::OperatorNew;
        case OO_Array_New:
          return AllocType::OperatorNewArr;
        // Unreachable code
        default:
          break; // OO_Delete/OO_Array_Delete
        }
      }
      auto it = visitedFuncs.find(FD);
      if (it == visitedFuncs.end()) {
        auto storedResult = IsAllocator(wrap<ConstFuncRef>(FD));
        visitedFuncs[FD] = storedResult;
        if (storedResult != AllocType::Unknown)
          return storedResult;
        return AnalyzeAllocType(FD, visitedFuncs);
      }
      return it->second;
    }
    // Function pointer calle
    return AllocType::Unknown;
  }

  static AllocType handleNew(const clang::CXXNewExpr* CNE) {
    if (CNE->getNumPlacementArgs() > 0) {
      /*
      Non-allocating placement allocation functions
      void* operator new  ( std::size_t count, void* ptr );
      void* operator new[]( std::size_t count, void* ptr );
      */
      const clang::FunctionDecl* OpNew = CNE->getOperatorNew();
      if (OpNew && OpNew->isReservedGlobalPlacementOperator())
        return AllocType::None;
    }
    if (CNE->isArray())
      return AllocType::NewArr;
    return AllocType::New;
  }

  std::optional<AllocType> handleExpr(const clang::Expr* expr) {
    const clang::Expr* finExpr = expr->IgnoreParenCasts();
    // Case: return new __type__
    if (const auto* CNE = dyn_cast<CXXNewExpr>(finExpr))
      return handleNew(CNE);

    // Case: returns a variable
    if (const auto* DRE = dyn_cast<DeclRefExpr>(finExpr)) {
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        auto it = varMap.find(VD);
        if (it != varMap.end())
          return it->second;
      }
      // FIXME: BindingDecl, NonTypeTemplateParmDecl are not handled
      if (isa<BindingDecl>(DRE->getDecl()) ||
          isa<NonTypeTemplateParmDecl>(DRE->getDecl()))
        return AllocType::Unknown;
      return AllocType::None;
    }

    // Case: malloc or another func call
    if (const auto* CE = dyn_cast<CallExpr>(finExpr))
      return handleCall(CE);

    // Case: NULL, nullptr or (int*)(__integerLiteral__)
    const clang::Expr* parExpr = expr->IgnoreParens();
    while (const auto* CE = dyn_cast<CastExpr>(parExpr)) {
      if (CE->getCastKind() == CK_NullToPointer)
        return AllocType::Null;
      parExpr = CE->getSubExpr();
    }

    return AllocType::None;
  }
};
} // namespace

static std::optional<AllocType>
AnalyzeAllocType(const clang::FunctionDecl* Fn,
                 std::unordered_map<const clang::FunctionDecl*,
                                    std::optional<AllocType>>& visitedFuncs) {
  const clang::QualType QT = Fn->getReturnType();
  if (!QT->isPointerType())
    return AllocType::None;
  const Stmt* fnBody = Fn->getBody();
  if (!fnBody)
    return AllocType::Unknown;
  const auto* CmpStmt = dyn_cast<clang::CompoundStmt>(fnBody);
  // FIXME:: try catch blocks are not CompoundStmt, only edge case
  if (!CmpStmt)
    return AllocType::Unknown;
  AllocationTraverser Traverser(visitedFuncs);
  for (auto* parm : Fn->parameters())
    Traverser.VisitVarDecl(parm);
  Traverser.TraverseStmt(const_cast<clang::CompoundStmt*>(CmpStmt));
  auto res = Traverser.result;
  visitedFuncs[Fn] = res;
  return res;
}

AllocType GetAllocType(ConstFuncRef Fn) {
  INTEROP_TRACE(Fn);
  if (Fn) {
    const auto* D = unwrap<Decl>(Fn);
    if (const auto* FD = dyn_cast<FunctionDecl>(D)) {
      std::unordered_map<const clang::FunctionDecl*, std::optional<AllocType>>
          visitedFuncs;
      visitedFuncs[FD] = std::nullopt;
      return INTEROP_RETURN(
          AnalyzeAllocType(FD, visitedFuncs).value_or(AllocType::None));
    }
  }
  return INTEROP_RETURN(AllocType::None);
}

static bool AnalyzeDeallocType(
    const clang::FunctionDecl* FD, std::vector<DeallocType>& valPerParam,
    std::unordered_map<const FunctionDecl*,
                       std::optional<std::vector<DeallocType>>>& visitedFuncs);
namespace {
struct DeallocationTraverser : RecursiveASTVisitor<DeallocationTraverser> {
  std::unordered_map<const clang::VarDecl*, const clang::ParmVarDecl*> aliasMap;
  std::set<const clang::ParmVarDecl*> overwritenParms;
  std::vector<DeallocType>& valPerParam;
  std::unordered_map<const FunctionDecl*,
                     std::optional<std::vector<DeallocType>>>& visitedFuncs;
  DeallocationTraverser(
      std::vector<DeallocType>& v,
      std::unordered_map<const FunctionDecl*,
                         std::optional<std::vector<DeallocType>>>& cache)
      : valPerParam(v), visitedFuncs(cache) {}

  // Do not analyze lambda functions' bodies.
  bool TraverseLambdaExpr(clang::LambdaExpr*) { return true; }

  // Do not analyze inside of TagDecls(structs/unions/class)
  bool TraverseDecl(clang::Decl* D) {
    if (llvm::isa_and_nonnull<clang::TagDecl>(D))
      return true;
    return RecursiveASTVisitor::TraverseDecl(D);
  }

  // recursiveVec is VPP of callee
  void joinVectors(std::vector<DeallocType>& recursiveVec,
                   clang::CallExpr* CE) {
    for (unsigned i = 0; i < recursiveVec.size() && i < CE->getNumArgs(); i++) {
      if (recursiveVec[i] == DeallocType::None)
        continue;
      const clang::ParmVarDecl* PVD = resolveParam(CE->getArg(i));
      if (!PVD)
        continue;
      updateVPP(PVD->getFunctionScopeIndex(), recursiveVec[i]);
    }
  }

  bool VisitVarDecl(clang::VarDecl* VD) {
    if (llvm::isa<clang::ParmVarDecl>(VD) ||
        (!VD->getType()->isPointerType() && !VD->getType()->isRecordType()))
      return true;
    const clang::Expr* E = VD->getInit();
    updateMap(VD, E);
    return true;
  }

  bool VisitBinaryOperator(clang::BinaryOperator* BO) {
    if (BO->getOpcode() != BO_Assign)
      return true;
    const auto* VD = resolveExpr(BO->getLHS());
    updateMap(VD, BO->getRHS());
    return true;
  }

  bool VisitCXXDeleteExpr(clang::CXXDeleteExpr* CDE) {
    const clang::Expr* E = CDE->getArgument();
    const auto* PVR = resolveParam(E);
    if (!PVR)
      return true;
    if (CDE->isArrayForm()) {
      updateVPP(PVR->getFunctionScopeIndex(), DeallocType::DeleteArr);
      return true;
    }
    updateVPP(PVR->getFunctionScopeIndex(), DeallocType::Delete);
    return true;
  }

  bool VisitCallExpr(clang::CallExpr* CE) {
    // FIXME: for some operators, arg and parameter match may not match because
    // of hidden __this__ parameter
    if (llvm::isa<clang::CXXOperatorCallExpr>(CE))
      return true;
    const clang::FunctionDecl* FD = CE->getDirectCallee();
    if (!FD)
      return true;
    if (FD->getBuiltinID() == Builtin::ID::BIfree) {
      handleFree(CE);
      return true;
    }

    // FIXME: Recursive Case
    auto it = visitedFuncs.find(FD);
    if (it != visitedFuncs.end()) {
      // Function calls itself, or a cycle recursion
      if (it->second == std::nullopt)
        return true;
      joinVectors(*(it->second), CE);
      return true;
    }
    std::vector<DeallocType> calleeVec;
    visitedFuncs[FD] = std::nullopt;
    AnalyzeDeallocType(FD, calleeVec, visitedFuncs);
    joinVectors(calleeVec, CE);
    return true;
  }

  const clang::ParmVarDecl* resolveParam(const clang::Expr* E) {
    const auto* VD = resolveExpr(E);
    if (!VD)
      return nullptr;
    if (const auto* PVD = dyn_cast<clang::ParmVarDecl>(VD)) {
      if (overwritenParms.count(PVD))
        return nullptr;
      return PVD;
    }
    auto it = aliasMap.find(VD);
    if (it != aliasMap.end() && it->second != nullptr) {
      return it->second;
    }
    return nullptr;
  }

  void updateMap(const clang::VarDecl* VD, const clang::Expr* E) {
    if (!VD)
      return;
    if (!VD->getType()->isPointerType() && !VD->getType()->isRecordType())
      return;
    if (const auto* PVD = dyn_cast<clang::ParmVarDecl>(VD)) {
      overwritenParms.insert(PVD);
      return;
    }
    const auto* rhsVD = resolveExpr(E);

    if (!rhsVD) {
      aliasMap[VD] = nullptr;
      return;
    }

    if (const auto* rhsPVD = dyn_cast<clang::ParmVarDecl>(rhsVD)) {
      if (overwritenParms.count(rhsPVD)) {
        aliasMap[VD] = nullptr;
        return;
      }
      aliasMap[VD] = rhsPVD;
      // FIXME: does not handle situation where one param is assigned to
      // another param
      return;
    }

    auto it = aliasMap.find(rhsVD);
    if (it != aliasMap.end()) {
      aliasMap[VD] = it->second;
      return;
    }
    aliasMap[VD] = nullptr;
  }

  void updateVPP(unsigned index, DeallocType DT) {
    if (valPerParam[index] == DeallocType::Unknown)
      return;
    // If new value from callee is Opaque, it is best to make parameter Unknown
    // since we can not know what is going inside no-body functions
    if ((valPerParam[index] != DeallocType::None && valPerParam[index] != DT) ||
        DT == DeallocType::Opaque) {
      valPerParam[index] = DeallocType::Unknown;
      return;
    }
    valPerParam[index] = DT;
  }

  void handleFree(clang::CallExpr* CE) {
    const clang::Expr* paramExpr = CE->getArg(0);
    const auto* PVR = resolveParam(paramExpr);
    if (!PVR)
      return;
    updateVPP(PVR->getFunctionScopeIndex(), DeallocType::Free);
  }

  const clang::VarDecl* resolveExpr(const clang::Expr* E) {
    if (!E)
      return nullptr;
    E = E->IgnoreParenCasts();
    const auto* DRE = dyn_cast<clang::DeclRefExpr>(E);
    if (!DRE)
      return nullptr;
    const auto* VD = dyn_cast<clang::VarDecl>(DRE->getDecl());
    return VD;
  }
};
} // namespace

static bool AnalyzeDeallocType(
    const clang::FunctionDecl* FD, std::vector<DeallocType>& valPerParam,
    std::unordered_map<const FunctionDecl*,
                       std::optional<std::vector<DeallocType>>>& visitedFuncs) {
  const unsigned int numParam = FD->getNumParams();
  const auto* S = FD->getBody();
  if (!S) {
    valPerParam.assign(numParam, DeallocType::Opaque);
    visitedFuncs[FD] = valPerParam;
    return false;
  }
  const auto* CmpStmt = dyn_cast<CompoundStmt>(S);
  if (!CmpStmt) {
    // FIXME: try catch block are not handled
    valPerParam.assign(numParam, DeallocType::Opaque);
    visitedFuncs[FD] = valPerParam;
    return false;
  }
  valPerParam.assign(numParam, DeallocType::None);
  DeallocationTraverser Traverser(valPerParam, visitedFuncs);
  Traverser.TraverseStmt(const_cast<CompoundStmt*>(CmpStmt));
  visitedFuncs[FD] = valPerParam;
  return true;
}

bool GetDeallocType(ConstFuncRef Fn, std::vector<DeallocType>& valPerParam) {
  INTEROP_TRACE(Fn, INTEROP_OUT(valPerParam));
  if (!Fn)
    return INTEROP_RETURN(false);

  const auto* D = unwrap<clang::Decl>(Fn);
  const auto* FD = dyn_cast<clang::FunctionDecl>(D);
  if (!FD)
    return INTEROP_RETURN(false);
  std::unordered_map<const FunctionDecl*,
                     std::optional<std::vector<DeallocType>>>
      visitedFuncs;
  visitedFuncs[FD] = std::nullopt;
  return INTEROP_RETURN(AnalyzeDeallocType(FD, valPerParam, visitedFuncs));
}

void GetFnTypeSignature(ConstTypeRef fn_type, std::vector<TypeRef>& sig) {
  INTEROP_TRACE(fn_type, INTEROP_OUT(sig));
  QualType QT = QualType::getFromOpaquePtr(fn_type.data);
  const auto* FPT = QT->getAs<clang::FunctionProtoType>();
  if (!FPT)
    return INTEROP_VOID_RETURN();
  sig.push_back(FPT->getReturnType().getAsOpaquePtr());
  for (size_t i = 0; i < FPT->getNumParams(); i++)
    sig.push_back(FPT->getParamType(i).getAsOpaquePtr());
  return INTEROP_VOID_RETURN();
}

// A C++23 explicit object parameter (the `this Self self` of a "deducing this"
// member function) is a real ParmVarDecl, but it binds to the object the method
// is invoked on rather than being callee-supplied. Clang's getNumParams() /
// getMinRequiredArguments() count it; the *NonObject* / *Explicit* variants
// exclude it, which is what callers introspecting the argument list want.
size_t GetFunctionNumArgs(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  if (const auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D))
    return INTEROP_RETURN(FD->getNumNonObjectParams());

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    return INTEROP_RETURN(FD->getTemplatedDecl()->getNumNonObjectParams());

  return INTEROP_RETURN(0);
}

size_t GetFunctionRequiredArgs(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  if (const auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D))
    return INTEROP_RETURN(FD->getMinRequiredExplicitArguments());

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    return INTEROP_RETURN(
        FD->getTemplatedDecl()->getMinRequiredExplicitArguments());

  return INTEROP_RETURN(0);
}

TypeRef GetFunctionArgType(ConstFuncRef func, size_t iarg) {
  INTEROP_TRACE(func, iarg);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));

  if (const auto* FTD = llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionDecl>(D)) {
    if (iarg < FD->getNumNonObjectParams()) {
      const auto* PVD = FD->getNonObjectParameter(iarg);
      return INTEROP_RETURN(PVD->getOriginalType().getAsOpaquePtr());
    }
  }

  return INTEROP_RETURN(nullptr);
}

bool IsTemplateParmType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  clang::QualType QT = clang::QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isTemplateTypeParmType());
}

bool IsPackExpansionType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  clang::QualType QT = clang::QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(
      llvm::isa_and_nonnull<clang::PackExpansionType>(QT.getTypePtrOrNull()));
}

std::string GetFunctionSignature(ConstFuncRef func) {
  INTEROP_TRACE(func);
  if (!func)
    return INTEROP_RETURN("<unknown>");

  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  const clang::FunctionDecl* FD;

  if (llvm::dyn_cast<FunctionDecl>(D))
    FD = llvm::dyn_cast<FunctionDecl>(D);
  else if (const auto* FTD = llvm::dyn_cast<clang::FunctionTemplateDecl>(D))
    FD = FTD->getTemplatedDecl();
  else
    return INTEROP_RETURN("<unknown>");

  std::string Signature;
  raw_string_ostream SS(Signature);
  PrintingPolicy Policy = getASTContext().getPrintingPolicy();
  // Skip printing the body
  Policy.TerseOutput = true;
  Policy.FullyQualifiedName = true;
  Policy.SuppressDefaultTemplateArgs = false;
  FD->print(SS, Policy);
  SS.flush();
  return INTEROP_RETURN(Signature);
}

// Internal functions that are not needed outside the library are
// encompassed in an anonymous namespace as follows.
namespace {
bool IsTemplatedFunction(const Decl* D) {
  return llvm::isa_and_nonnull<FunctionTemplateDecl>(D);
}

bool IsTemplateInstantiationOrSpecialization(const Decl* D) {
  if (const auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D)) {
    auto TK = FD->getTemplatedKind();
    return TK ==
               FunctionDecl::TemplatedKind::TK_FunctionTemplateSpecialization ||
           TK == FunctionDecl::TemplatedKind::
                     TK_DependentFunctionTemplateSpecialization ||
           TK == FunctionDecl::TemplatedKind::TK_FunctionTemplate;
  }

  return false;
}
} // namespace

bool IsFunctionDeleted(ConstFuncRef function) {
  INTEROP_TRACE(function);
  const auto* FD = cast<FunctionDecl>(
      UnwrapUsingShadowToFunction(unwrap<clang::Decl>(function)));
  return INTEROP_RETURN(FD->isDeleted());
}

bool IsTemplatedFunction(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(func));
  return INTEROP_RETURN(IsTemplatedFunction(D) ||
                        IsTemplateInstantiationOrSpecialization(D));
}

// FIXME: This lookup is broken, and should no longer be used in favour of
// `GetClassTemplatedMethods` If the candidate set returned is =1, that means
// the template function exists and >1 means overloads
bool ExistsFunctionTemplate(const std::string& name, ConstDeclRef parent) {
  INTEROP_TRACE(name, parent);
  const DeclContext* Within = nullptr;
  if (parent) {
    const auto* D = unwrap<Decl>(parent);
    Within = llvm::dyn_cast<DeclContext>(D);
  }

  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (Within)
    const_cast<DeclContext*>(Within->getPrimaryContext())->buildLookup();
  auto* ND = CppInternal::utils::Lookup::Named(&getSema(), name, Within);

  if ((intptr_t)ND == (intptr_t)0)
    return INTEROP_RETURN(false);

  if ((intptr_t)ND != (intptr_t)-1)
    return INTEROP_RETURN(IsTemplatedFunction(ND) ||
                          IsTemplateInstantiationOrSpecialization(ND));

  // The name is ambiguous, i.e. an overload set: cycle through the found
  // decls and check if any of them is a templated function. Blindly
  // returning true here would present any function with two or more
  // non-template overloads as a template.
  auto& S = getSema();
  auto& Ctx = getASTContext();
  clang::LookupResult R(S, &Ctx.Idents.get(name), SourceLocation(),
                        Sema::LookupOrdinaryName,
                        RedeclarationKind::ForVisibleRedeclaration);
  CppInternal::utils::Lookup::Named(&S, R, Within);
  for (const NamedDecl* Found : R) {
    const Decl* D = Found;
    if (const auto* USD = llvm::dyn_cast<UsingShadowDecl>(Found))
      D = USD->getTargetDecl();
    if (IsTemplatedFunction(D) || IsTemplateInstantiationOrSpecialization(D))
      return INTEROP_RETURN(true);
  }
  return INTEROP_RETURN(false);
}

// Looks up all constructors in the current DeclContext
void LookupConstructors(const std::string& name, ConstDeclRef parent,
                        std::vector<FuncRef>& funcs) {
  INTEROP_TRACE(name, parent, INTEROP_OUT(funcs));
  // ForceDeclarationOfImplicitMembers / LookupConstructors are lazy-init ops.
  auto* D = const_cast<Decl*>(unwrap<Decl>(parent));

  if (auto* CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(D)) {
    // Both calls below declare implicit members lazily and can deserialize
    // decls from an AST file, which must happen within a transaction.
    compat::SynthesizingCodeRAII RAII(&getInterp());
    getSema().ForceDeclarationOfImplicitMembers(CXXRD);
    DeclContextLookupResult Result = getSema().LookupConstructors(CXXRD);
    // Obtaining all constructors when we intend to lookup a method under a
    // DRef can lead to crashes. We avoid that by accumulating constructors
    // only if the Decl matches the lookup name.
    for (auto* i : Result)
      if (GetName(DeclRef(i)) == name)
        funcs.push_back(i);
  }
  return INTEROP_VOID_RETURN();
}

bool GetClassTemplatedMethods(const std::string& name, ConstDeclRef parent,
                              std::vector<FuncRef>& funcs) {
  INTEROP_TRACE(name, parent, INTEROP_OUT(funcs));
  const auto* D = unwrap<Decl>(parent);
  if (!D && name.empty())
    return INTEROP_RETURN(false);

  // Accumulate constructors
  LookupConstructors(name, parent, funcs);
  auto& S = getSema();
  auto* DU = unwrap<Decl>(GetUnderlyingScope(parent));
  llvm::StringRef Name(name);
  DeclarationName DName = &getASTContext().Idents.get(name);
  clang::LookupResult R(S, DName, SourceLocation(), Sema::LookupOrdinaryName,
                        RedeclarationKind::ForVisibleRedeclaration);
  auto* DC = clang::Decl::castToDeclContext(DU);

  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (DC)
    DC->getPrimaryContext()->buildLookup();
  CppInternal::utils::Lookup::Named(&S, R, DC);

  if (R.getResultKind() == clang::LookupResultKind::NotFound && funcs.empty())
    return INTEROP_RETURN(false);

  // Distinct match, single Decl
  else if (R.getResultKind() == clang::LookupResultKind::Found) {
    if (IsTemplatedFunction(R.getFoundDecl()))
      funcs.push_back(R.getFoundDecl());
  }
  // Loop over overload set
  else if (R.getResultKind() == clang::LookupResultKind::FoundOverloaded) {
    for (auto* Found : R) {
      if (IsTemplatedFunction(Found))
        funcs.push_back(Found);
      else if (auto* USD = llvm::dyn_cast<UsingShadowDecl>(Found)) {
        if (auto* FTD =
                llvm::dyn_cast<FunctionTemplateDecl>(USD->getTargetDecl()))
          funcs.push_back(FTD);
      }
    }
  }

  // TODO: Handle ambiguously found LookupResult
  // else if (R.getResultKind() == clang::LookupResult::Ambiguous) {
  //  auto kind = R.getAmbiguityKind();
  //  ...
  //  Produce a diagnostic describing the ambiguity that resulted
  //  from name lookup as done in Sema::DiagnoseAmbiguousLookup
  //
  return INTEROP_RETURN(!funcs.empty());
}

// Diagnostics from the instantiation of the body of the best match in the last
// call to BestOverloadFunctionMatch on this thread
static thread_local std::string LastOverloadMatchDiagnostics;

std::string GetLastOverloadMatchDiagnostics() {
  INTEROP_TRACE();
  return INTEROP_RETURN(LastOverloadMatchDiagnostics);
}

// Adapted from inner workings of Sema::BuildCallExpr
FuncRef
BestOverloadFunctionMatch(const std::vector<FuncRef>& candidates,
                          const std::vector<TemplateArgInfo>& explicit_types,
                          const std::vector<TemplateArgInfo>& arg_types) {
  INTEROP_TRACE(candidates, explicit_types, arg_types);
  LastOverloadMatchDiagnostics.clear();
  auto& S = getSema();
  auto& C = S.getASTContext();

  compat::SynthesizingCodeRAII RAII(&getInterp());

  // The overload resolution interfaces in Sema require a list of expressions.
  // However, unlike handwritten C++, we do not always have a expression.
  // Here we synthesize a placeholder expression to be able to use
  // Sema::AddOverloadCandidate. Made up expressions are fine because the
  // interface uses the list size and the expression types.
  struct WrapperExpr : public OpaqueValueExpr {
    WrapperExpr() : OpaqueValueExpr(clang::Stmt::EmptyShell()) {}
  };
  auto* Exprs = new WrapperExpr[arg_types.size()];
  llvm::SmallVector<Expr*> Args;
  Args.reserve(arg_types.size());
  size_t idx = 0;
  for (auto i : arg_types) {
    QualType Type = QualType::getFromOpaquePtr(i.m_Type);
    // XValue is an object that can be "moved" whereas PRValue is temporary
    // value. This enables overloads that require the object to be moved
    ExprValueKind ExprKind = ExprValueKind::VK_XValue;
    if (Type->isLValueReferenceType())
      ExprKind = ExprValueKind::VK_LValue;

    new (&Exprs[idx]) OpaqueValueExpr(SourceLocation::getFromRawEncoding(1),
                                      Type.getNonReferenceType(), ExprKind);
    Args.push_back(&Exprs[idx]);
    ++idx;
  }

  // Create a list of template arguments.
  llvm::SmallVector<TemplateArgument> TemplateArgs;
  TemplateArgs.reserve(explicit_types.size());
  for (auto explicit_type : explicit_types) {
    QualType ArgTy = QualType::getFromOpaquePtr(explicit_type.m_Type);
    if (explicit_type.m_IntegralValue) {
      // We have a non-TyRef template parameter. Create an integral value from
      // the string representation.
      auto Res = llvm::APSInt(explicit_type.m_IntegralValue);
      Res = Res.extOrTrunc(C.getIntWidth(ArgTy));
      TemplateArgs.push_back(TemplateArgument(C, Res, ArgTy));
    } else {
      TemplateArgs.push_back(ArgTy);
    }
  }

  TemplateArgumentListInfo ExplicitTemplateArgs{};
  for (auto TA : TemplateArgs)
    ExplicitTemplateArgs.addArgument(
        S.getTrivialTemplateArgumentLoc(TA, QualType(), SourceLocation()));

  // ensure valid point of instantiation, SFINAE trap keeps any failure soft
  SourceLocation Loc = SourceLocation::getFromRawEncoding(1);
  Sema::SFINAETrap Trap(S, /*ForValidityCheck=*/true);

  OverloadCandidateSet Overloads(
      Loc, OverloadCandidateSet::CandidateSetKind::CSK_Normal);

  for (auto i : candidates) {
    auto* D = const_cast<Decl*>(unwrap<Decl>(i));
    if (auto* FD = dyn_cast<FunctionDecl>(D)) {
      S.AddOverloadCandidate(FD, DeclAccessPair::make(FD, FD->getAccess()),
                             Args, Overloads);
    } else if (auto* FTD = dyn_cast<FunctionTemplateDecl>(D)) {
      auto* MD = dyn_cast<CXXMethodDecl>(FTD->getTemplatedDecl());
      if (MD && MD->isExplicitObjectMemberFunction()) {
        // The explicit object parameter isn't in Args, so deduce it via the
        // method-template path with a synthesized receiver of the record type.
        CXXRecordDecl* RD = MD->getParent();
        QualType ObjectType = compat::GetTypeFromDecl(RD);
        OpaqueValueExpr ObjectExpr(SourceLocation::getFromRawEncoding(1),
                                   ObjectType, ExprValueKind::VK_LValue);
        S.AddMethodTemplateCandidate(
            FTD, DeclAccessPair::make(FTD, FTD->getAccess()), RD,
            &ExplicitTemplateArgs, ObjectType, ObjectExpr.Classify(C), Args,
            Overloads);
      } else {
        // AddTemplateOverloadCandidate is causing a memory leak
        // It is a known bug at clang
        // call stack: AddTemplateOverloadCandidate -> MakeDeductionFailureInfo
        // source:
        // https://github.com/llvm/llvm-project/blob/release/19.x/clang/lib/Sema/SemaOverload.cpp#L731-L756
        S.AddTemplateOverloadCandidate(
            FTD, DeclAccessPair::make(FTD, FTD->getAccess()),
            &ExplicitTemplateArgs, Args, Overloads);
      }
    }
  }

  OverloadCandidateSet::iterator Best;
  Overloads.BestViableFunction(S, Loc, Best);

  FunctionDecl* Result = Best != Overloads.end() ? Best->Function : nullptr;

  // If the winner is a not-yet-instantiated template specialization, force
  // the instantiation of its body now, with diagnostics suppressed, and
  // reject the match if the body turns out to be ill-formed. Callers use
  // this function to probe whether a valid instantiation exists (e.g.
  // CPyCppyy's __cppyy_internal::is_equal fallback for comparison
  // operators), so an ill-formed body must surface as "no viable function"
  // here rather than as a hard error when the wrapper is compiled at call
  // time. This mirrors cling's LookupHelper::overloadFunctionSelector. Note
  // that probing with an expression-SFINAE helper instead is not equivalent:
  // C++20 rewritten (reversed) operator candidates make comparisons like a
  // member operator==(const Base&) ambiguous, which is a hard substitution
  // failure in a SFINAE context but only a warning in a function body.
  // DefinitionRequired stays false: a pattern without a body (defined in a
  // library) is still a valid match.
  // The body is ill-formed if any error occurred during its instantiation
  // (including those of the templates it instantiates in turn), not only if
  // the specialization itself was marked invalid: e.g. a failing static_assert
  // or an error in a nested instantiation leaves the specialization valid, and
  // accepting it would either run code that should not have compiled, or fail
  // at link time for the missing nested definition. The diagnostics are
  // captured rather than printed, and can be retrieved with
  // GetLastOverloadMatchDiagnostics.
  if (Result && Result->isTemplateInstantiation() && !Result->isDefined()) {
    DiagnosticsEngine& Diags = S.getDiagnostics();
    bool Failed;
    {
      clangCapture Capture(Diags, S.getLangOpts(), &S.getPreprocessor());
      clang::DiagnosticErrorTrap ErrorTrap(Diags);
      S.InstantiateFunctionDefinition(Loc, Result, /*Recursive=*/true);
      Failed = Result->isInvalidDecl() || ErrorTrap.hasErrorOccurred();
      LastOverloadMatchDiagnostics = Capture.str();
    }
    if (Failed) {
      // Mark the specialization invalid, so that later lookups reject it as a
      // substitution failure instead of finding it already defined.
      Result->setInvalidDecl();
      Diags.Reset(/*soft=*/true);
      Diags.getClient()->clear();
      Result = nullptr;
    }
  }

  delete[] Exprs;
  return INTEROP_RETURN(Result);
}

// Gets the AccessSpecifier of the function and checks if it is equal to
// the provided AccessSpecifier.
bool CheckMethodAccess(ConstFuncRef method, AccessSpecifier AS) {
  const auto* D = unwrap<Decl>(method);
  // Must NOT unwrap here: the using-shadow is the only carrier of the effective
  // access (e.g. `public` in the derived class), while the target only knows
  // its base access (e.g. `protected`).
  if (const auto* USD = llvm::dyn_cast_or_null<UsingShadowDecl>(D)) {
    if (llvm::isa_and_nonnull<CXXMethodDecl>(USD->getTargetDecl()))
      return USD->getAccess() == AS;
  }
  if (const auto* CXXMD = llvm::dyn_cast_or_null<CXXMethodDecl>(D)) {
    return CXXMD->getAccess() == AS;
  }

  return false;
}

bool IsMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(method));
  if (const auto* FTD = dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();
  return INTEROP_RETURN(dyn_cast_or_null<CXXMethodDecl>(D));
}

bool IsPublicMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  return INTEROP_RETURN(CheckMethodAccess(method, AccessSpecifier::AS_public));
}

bool IsProtectedMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  return INTEROP_RETURN(
      CheckMethodAccess(method, AccessSpecifier::AS_protected));
}

bool IsPrivateMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  return INTEROP_RETURN(CheckMethodAccess(method, AccessSpecifier::AS_private));
}

bool IsConstructor(ConstFuncRef method) {
  INTEROP_TRACE(method);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));
  if (const auto* FTD = dyn_cast<FunctionTemplateDecl>(D))
    return INTEROP_RETURN(IsConstructor(FTD->getTemplatedDecl()));
  return INTEROP_RETURN(llvm::isa_and_nonnull<CXXConstructorDecl>(D));
}

bool IsDestructor(ConstFuncRef method) {
  INTEROP_TRACE(method);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));
  return INTEROP_RETURN(llvm::isa_and_nonnull<CXXDestructorDecl>(D));
}

bool IsStaticMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));
  if (const auto* FTD = llvm::dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();

  if (const auto* CXXMD = llvm::dyn_cast_or_null<CXXMethodDecl>(D)) {
    return INTEROP_RETURN(CXXMD->isStatic());
  }

  return INTEROP_RETURN(false);
}

bool IsExplicit(ConstFuncRef method) {
  INTEROP_TRACE(method);
  if (!method)
    return INTEROP_RETURN(false);

  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));

  if (const auto* FTD = llvm::dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();

  if (const auto* CD = llvm::dyn_cast_or_null<CXXConstructorDecl>(D))
    return INTEROP_RETURN(CD->isExplicit());

  if (const auto* CD = llvm::dyn_cast_or_null<CXXConversionDecl>(D))
    return INTEROP_RETURN(CD->isExplicit());

  if (const auto* DGD = llvm::dyn_cast_or_null<CXXDeductionGuideDecl>(D))
    return INTEROP_RETURN(DGD->isExplicit());

  return INTEROP_RETURN(false);
}

bool IsOperator(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(func));
  if (const auto* FTD = llvm::dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();
  if (const auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D))
    return INTEROP_RETURN(FD->isOverloadedOperator());
  return INTEROP_RETURN(false);
}

bool IsConversionOperator(ConstFuncRef func) {
  INTEROP_TRACE(func);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(func));
  if (const auto* FTD = llvm::dyn_cast_or_null<FunctionTemplateDecl>(D))
    D = FTD->getTemplatedDecl();
  return INTEROP_RETURN(llvm::isa_and_nonnull<CXXConversionDecl>(D));
}

void* GetFunctionAddress(const char* mangled_name) {
  INTEROP_TRACE(mangled_name);
  auto& I = getInterp();
  auto FDAorErr = compat::getSymbolAddress(I, mangled_name);
  if (llvm::Error Err = FDAorErr.takeError())
    llvm::consumeError(std::move(Err)); // nullptr if missing
  else
    return INTEROP_RETURN(llvm::jitTargetAddressToPointer<void*>(*FDAorErr));

  return INTEROP_RETURN(nullptr);
}

static void* GetFunctionAddress(const FunctionDecl* FD) {
  const auto get_mangled_name = [](const FunctionDecl* FD) {
    auto MangleCtxt = getASTContext().createMangleContext();

    if (!MangleCtxt->shouldMangleDeclName(FD)) {
      return FD->getNameInfo().getName().getAsString();
    }

    std::string mangled_name;
    llvm::raw_string_ostream ostream(mangled_name);

    MangleCtxt->mangleName(FD, ostream);

    ostream.flush();
    delete MangleCtxt;

    return mangled_name;
  };

  // Constructor and Destructors needs to be handled differently
  if (!llvm::isa<CXXConstructorDecl>(FD) && !llvm::isa<CXXDestructorDecl>(FD))
    return GetFunctionAddress(get_mangled_name(FD).c_str());

  return 0;
}

void* GetFunctionAddress(FuncRef method) {
  INTEROP_TRACE(method);
  auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));
  if (auto* FD = llvm::dyn_cast_or_null<FunctionDecl>(D)) {
    if ((IsTemplateInstantiationOrSpecialization(FD) ||
         FD->getTemplatedKind() == FunctionDecl::TK_MemberSpecialization) &&
        !FD->getDefinition())
      InstantiateFunctionDefinition(D);
    ASTContext& C = getASTContext();
    if (isDiscardableGVALinkage(C.GetGVALinkageForFunction(FD)))
      ForceCodeGen(FD, getInterp());
    return INTEROP_RETURN(GetFunctionAddress(FD));
  }
  return INTEROP_RETURN(nullptr);
}

bool IsVirtualMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(method));
  if (const auto* CXXMD = llvm::dyn_cast_or_null<CXXMethodDecl>(D)) {
    return INTEROP_RETURN(CXXMD->isVirtual());
  }

  return INTEROP_RETURN(false);
}

// Vtable slot index of a virtual method in the target ABI's layout, or -1
// if the method is not virtual. Clang's VTableContext yields the right index
// for both Itanium (first user virtual after the destructor pair) and
// Microsoft (single deleting-dtor slot).
static int virtualMethodSlot(ConstFuncRef method) {
  const auto* MD = llvm::dyn_cast_or_null<CXXMethodDecl>(unwrap<Decl>(method));
  if (!MD || !MD->isVirtual())
    return -1;

  ASTContext& C = getASTContext();
  if (C.getTargetInfo().getCXXABI().isMicrosoft()) {
    auto* VTC = llvm::cast<MicrosoftVTableContext>(C.getVTableContext());
    return (int)VTC->getMethodVFTableLocation(GlobalDecl(MD)).Index;
  }
  auto* VTC = llvm::cast<ItaniumVTableContext>(C.getVTableContext());
  return (int)VTC->getMethodVTableIndex(GlobalDecl(MD));
}

// Number of vtable slots from the address point onward for a polymorphic
// class (the count applyVTableOverlay copies): destructor slots plus every
// virtual. -1 if DRef is not a polymorphic class.
static int vtableMethodSlotCount(ConstDeclRef DRef) {
  const auto* RD = llvm::dyn_cast_or_null<CXXRecordDecl>(unwrap<Decl>(DRef));
  if (RD)
    RD = RD->getDefinition();
  if (!RD || !RD->isPolymorphic())
    return -1;

  ASTContext& C = getASTContext();
  if (C.getTargetInfo().getCXXABI().isMicrosoft()) {
    auto* VTC = llvm::cast<MicrosoftVTableContext>(C.getVTableContext());
    const VTableLayout& L = VTC->getVFTableLayout(RD, CharUnits::Zero());
    return (int)L.vtable_components().size();
  }
  auto* VTC = llvm::cast<ItaniumVTableContext>(C.getVTableContext());
  const VTableLayout& L = VTC->getVTableLayout(RD);
  unsigned AddrPoint = L.getAddressPointIndices()[0];
  return (int)(L.vtable_components().size() - AddrPoint);
}

// True if \c RD's vtable layout is beyond the single-vptr overlay model:
//  * multiple polymorphic direct bases -> secondary-base subobjects have
//    their own vptrs that the overlay does not touch, so dispatch through
//    a pointer to such a subobject would silently hit the original method;
//  * any virtual base -> the primary vtable has vbase-offset entries
//    before the address point, and the virtual-base subobject carries a
//    vtable-in-derived with virtual thunks that the overlay does not
//    retarget. Returns true so MakeVTableOverlay can refuse instead of
//    quietly mis-overlaying.
static bool hasComplexVTableLayout(const CXXRecordDecl* RD) {
  if (RD->getNumVBases() > 0)
    return true;
  unsigned polymorphic_direct_bases = 0;
  for (const auto& B : RD->bases()) {
    const auto* BD = B.getType()->getAsCXXRecordDecl();
    if (!BD)
      continue;
    BD = BD->getDefinition();
    if (BD && BD->isPolymorphic() && ++polymorphic_direct_bases > 1)
      return true;
  }
  return false;
}

// ABI-only prefix size (excludes the hidden self-pointer slot CppInterOp
// interposes for dtor-hook routing). Itanium has 2 slots (offset-to-top,
// type_info); MSVC has 1 (complete-object-locator).
#ifdef _WIN32
constexpr int kABIPrefixSize = 1;
#else
constexpr int kABIPrefixSize = 2;
#endif
static_assert(detail::kVTableOverlayPrefixSize == kABIPrefixSize + 1,
              "public prefix size must equal ABI prefix + 1 hidden slot");

// Vtable slots hold member functions: on 32-bit MSVC that means __thiscall,
// which a free function cannot be declared as (C3865). Use a member of a
// base-less class instead; `this` is the object being destroyed. MSVC's
// deleting dtor takes (this, int flags), Itanium's D0 only `this`.
struct VTableOverlayDtorHost {
#ifdef _WIN32
  void Wrapper(int flags);
#else
  void Wrapper();
#endif
};
#ifdef _WIN32
using VTableOverlayDtorSlotFn = void (VTableOverlayDtorHost::*)(int);
#else
using VTableOverlayDtorSlotFn = void (VTableOverlayDtorHost::*)();
#endif

// A non-virtual mfp of a base-less class keeps the entry point in its first
// pointer-sized word on every ABI we target (MSVC: just the address;
// Itanium: {fnptr, adj} with adj = 0).
static VTableOverlayDtorSlotFn SlotToDtorFn(void* slot) {
  static_assert(sizeof(VTableOverlayDtorSlotFn) >= sizeof(void*));
  VTableOverlayDtorSlotFn fn{};
  std::memcpy(&fn, static_cast<void*>(&slot), sizeof(slot));
  return fn;
}
static void* DtorFnToSlot(VTableOverlayDtorSlotFn fn) {
  void* slot;
  std::memcpy(static_cast<void*>(&slot), &fn, sizeof(slot));
  return slot;
}

// Single locus for vptr reads/writes and slot arithmetic in this file;
// the public header's VTableOverlayExtraSlot covers the symmetric pun
// thunks need on the read side. The owned block layout is:
//
//   [ user extras (N) ] [ hidden self-ptr ] [ ABI prefix ] [ methods ]
//                                          ^               ^
//                            address_point - kVTableOverlayPrefixSize
//                                                          address_point
//
// The wrapper at the deleting-dtor slot recovers its VTableOverlay from
// the hidden self-ptr slot via a fixed-offset load from `this`'s vptr.
struct VTableOverlay {
  void** block;         // owned, freed in ~VTableOverlay
  void** original_vptr; // restored on caller-driven teardown
  void* inst;           // object whose vptr was replaced
  std::size_t n_extra_prefix_slots;
  bool dtor_fired = false; // wrapper started -- skip vptr restore
  // Dtor-hook fields. orig_dtor stays null when the caller passed
  // on_destroy = nullptr; the wrapper is then not installed at all.
  VTableOverlayDtorSlotFn orig_dtor = nullptr;
  VTableOverlayDtorHook cleanup = nullptr;
  void* cleanup_data = nullptr;

  VTableOverlay(void** block, void** orig_vptr, void* inst,
                std::size_t n_extra)
      : block(block), original_vptr(orig_vptr), inst(inst),
        n_extra_prefix_slots(n_extra) {
    // Stash self-pointer in the hidden slot before publishing the vptr;
    // the wrapper reads it at fire time via a fixed offset from vptr.
    *hidden_slot() = this;
    WriteVPtr(inst, address_point());
  }
  ~VTableOverlay() {
    if (!dtor_fired)
      WriteVPtr(inst, original_vptr);
    delete[] block;
  }
  VTableOverlay(const VTableOverlay&) = delete;
  VTableOverlay& operator=(const VTableOverlay&) = delete;

  void** address_point() const {
    return block + n_extra_prefix_slots + detail::kVTableOverlayPrefixSize;
  }
  VTableOverlay** hidden_slot() const {
    return reinterpret_cast<VTableOverlay**>(block + n_extra_prefix_slots);
  }

  // reinterpret_cast between function and void* is only conditionally
  // supported per [expr.reinterpret.cast]/6; memcpy is the well-defined
  // alternative on every platform CppInterOp targets.
  template <class To, class From> static To BitCastFn(From f) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    To to;
    std::memcpy(&to, &f, sizeof(to));
    return to;
  }

  static void** ReadVPtr(void* inst) {
    return *reinterpret_cast<void***>(inst);
  }
  static void WriteVPtr(void* inst, void** new_vptr) {
    *reinterpret_cast<void***>(inst) = new_vptr;
  }
};

// Wrapper installed in the deleting-dtor slot when MakeVTableOverlay was
// called with a non-null on_destroy. Recovers the owning VTableOverlay
// from `this`'s vptr (hidden-slot fixed-offset load) and runs the
// callback BEFORE the original destructor: the object is alive at that
// point so the callback can inspect it, and after the original
// deleting-destructor returns memory has been freed.
#ifdef _WIN32
void VTableOverlayDtorHost::Wrapper(int flags) {
#else
void VTableOverlayDtorHost::Wrapper() {
#endif
  void** vptr = VTableOverlay::ReadVPtr(this);
  VTableOverlay* ov = *reinterpret_cast<VTableOverlay**>(
      vptr - detail::kVTableOverlayPrefixSize);
  // Snapshot orig_dtor before user code runs: a misbehaving callback
  // that destroys the overlay must not strand the C++ destructor.
  auto orig_dtor = ov->orig_dtor;
  ov->dtor_fired = true;
  if (ov->cleanup)
    ov->cleanup(this, ov->cleanup_data);
#ifdef _WIN32
  (this->*orig_dtor)(flags);
#else
  (this->*orig_dtor)();
#endif
}

// Minimum slot count a polymorphic class can have from its address point:
// Itanium emits the destructor pair (D1 + D0) so the count is at least 2;
// Microsoft emits a single deleting-dtor slot so the count is at least 1.
// vtableMethodSlotCount returns -1 for non-polymorphic scopes.
#ifdef _WIN32
constexpr int kMinVTableMethodSlots = 1;
#else
constexpr int kMinVTableMethodSlots = 2;
#endif

// Reflection-free pointer surgery: copy inst's vtable, overwrite slots with
// fns, install the copy and return a DRef owning it. The slot indices and
// count are resolved from reflection by the caller (MakeVTableOverlay).
// n_extra_prefix_slots prepends nullptr-initialized void* slots before the
// ABI prefix; the caller stashes per-instance data there and thunks read it
// via vptr[-(kPrefix + 1 + i)].
static VTableOverlay* applyVTableOverlay(void* inst, int total_method_slots,
                                         const int* slots, void* const* fns,
                                         std::size_t n,
                                         std::size_t n_extra_prefix_slots) {
  if (!inst || total_method_slots < kMinVTableMethodSlots)
    return nullptr;
  for (std::size_t i = 0; i < n; ++i) {
    if (slots[i] < 0 || slots[i] >= total_method_slots)
      return nullptr;
  }

  // Total block size = N user extras + 1 hidden self-ptr + ABI prefix
  // + total_method_slots. The published vtable's address point is at
  // block + n_extra_prefix_slots + detail::kVTableOverlayPrefixSize.
  constexpr int kPrefix = detail::kVTableOverlayPrefixSize;
  const std::size_t total = n_extra_prefix_slots + kPrefix + total_method_slots;

  void** orig_vptr = VTableOverlay::ReadVPtr(inst);
  // Zero-init so user-extra slots are nullptr (callers will populate).
  // The hidden slot at block[n_extra_prefix_slots] is filled by the
  // VTableOverlay ctor below. The memcpy then copies the original ABI
  // prefix + methods into the remaining region.
  void** block = new void*[total]();
  std::memcpy(block + n_extra_prefix_slots + 1, orig_vptr - kABIPrefixSize,
              (kABIPrefixSize + total_method_slots) * sizeof(void*));

  for (std::size_t i = 0; i < n; ++i)
    block[n_extra_prefix_slots + kPrefix + slots[i]] = fns[i];

  // Per-instance install: the new vptr is written into *this* object only.
  // Other live and future instances of the same TyRef continue to use the
  // class's original vtable; ~VTableOverlay restores `inst`'s vptr.
  return new VTableOverlay(block, orig_vptr, inst, n_extra_prefix_slots);
}

// Itanium emits the destructor pair (D1, D0) at slots 0 and 1; the
// deleting-dtor (D0) at slot 1 is the path operator-delete takes for
// heap-allocated objects -- the relevant hook for cppyy / binding proxies
// whose Python wrapper drop triggers `delete cppobj`. MSVC emits a single
// deleting dtor at slot 0.
#ifdef _WIN32
constexpr int kDeletingDtorSlot = 0;
#else
constexpr int kDeletingDtorSlot = 1;
#endif

VTableOverlay*
MakeVTableOverlay(void* inst, ConstDeclRef base, const ConstFuncRef* methods,
                  void* const* overlay_fns, std::size_t n_overlays,
                  std::size_t n_extra_prefix_slots,
                  VTableOverlayDtorHook on_destroy, void* cleanup_data) {
  INTEROP_TRACE(inst, base, methods, overlay_fns, n_overlays,
                n_extra_prefix_slots, on_destroy, cleanup_data);
  // Refuse layouts the single-primary-vptr overlay cannot fully express,
  // so the caller cannot silently produce mis-dispatching objects. Must run
  // before vtableMethodSlotCount: on MSVC, getVFTableLayout(RD, offset 0)
  // asserts when a virtual-inheritance class has no VFTable at that offset.
  if (!inst)
    return INTEROP_RETURN(nullptr);
  const auto* RD = llvm::dyn_cast_or_null<CXXRecordDecl>(unwrap<Decl>(base));
  if (RD)
    RD = RD->getDefinition();
  if (!RD || !RD->isPolymorphic() || hasComplexVTableLayout(RD))
    return INTEROP_RETURN(nullptr);

  int total_method_slots = vtableMethodSlotCount(base);
  if (total_method_slots < kMinVTableMethodSlots)
    return INTEROP_RETURN(nullptr);

  llvm::SmallVector<int, 8> slots;
  slots.reserve(n_overlays);
  for (std::size_t i = 0; i < n_overlays; ++i) {
    int slot = virtualMethodSlot(methods[i]);
    if (slot < 0)
      return INTEROP_RETURN(nullptr);
    slots.push_back(slot);
  }
  auto* ov = applyVTableOverlay(inst, total_method_slots, slots.data(),
                                overlay_fns, n_overlays,
                                n_extra_prefix_slots);
  if (!ov)
    return INTEROP_RETURN(nullptr);

  // Optional dtor hook: capture the original D0 (already copied into
  // the block), wire the hook fields on the overlay, then publish the
  // wrapper at the deleting-dtor slot. Ordering matters -- the fields
  // must be set before the wrapper is reachable, otherwise a concurrent
  // destruction could fire the wrapper with stale state.
  if (on_destroy) {
    void** vptr = ov->address_point();
    ov->orig_dtor = SlotToDtorFn(vptr[kDeletingDtorSlot]);
    ov->cleanup = on_destroy;
    ov->cleanup_data = cleanup_data;
    vptr[kDeletingDtorSlot] = DtorFnToSlot(&VTableOverlayDtorHost::Wrapper);
  }

  return INTEROP_RETURN(ov);
}

void DestroyVTableOverlay(VTableOverlay* overlay) {
  INTEROP_TRACE(overlay);
  delete overlay; // ~VTableOverlay restores vptr if dtor hasn't fired.
  return INTEROP_VOID_RETURN();
}

void GetDatamembers(DeclRef DRef, std::vector<DeclRef>& datamembers) {
  INTEROP_TRACE(DRef, INTEROP_OUT(datamembers));
  auto* D = unwrap<Decl>(DRef);

  if (auto* CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(D)) {
    getSema().ForceDeclarationOfImplicitMembers(CXXRD);
    if (CXXRD->hasDefinition())
      CXXRD = CXXRD->getDefinition();

    llvm::SmallVector<RecordDecl::decl_iterator, 2> stack_begin;
    llvm::SmallVector<RecordDecl::decl_iterator, 2> stack_end;
    stack_begin.push_back(CXXRD->decls_begin());
    stack_end.push_back(CXXRD->decls_end());
    while (!stack_begin.empty()) {
      if (stack_begin.back() == stack_end.back()) {
        stack_begin.pop_back();
        stack_end.pop_back();
        continue;
      }
      Decl* D = *(stack_begin.back());
      if (auto* FD = llvm::dyn_cast<FieldDecl>(D)) {
        if (FD->isAnonymousStructOrUnion()) {
          if (const auto* RT = FD->getType()->getAs<RecordType>()) {
            if (auto* CXXRD = llvm::dyn_cast<CXXRecordDecl>(RT->getDecl())) {
              stack_begin.back()++;
              stack_begin.push_back(CXXRD->decls_begin());
              stack_end.push_back(CXXRD->decls_end());
              continue;
            }
          }
        }
        datamembers.push_back(D);

      } else if (auto* USD = llvm::dyn_cast<UsingShadowDecl>(D)) {
        if (llvm::isa<FieldDecl>(USD->getTargetDecl()))
          datamembers.push_back(USD);
      }
      stack_begin.back()++;
    }
  }
  return INTEROP_VOID_RETURN();
}

void GetStaticDatamembers(ConstDeclRef DRef,
                          std::vector<DeclRef>& datamembers) {
  INTEROP_TRACE(DRef, INTEROP_OUT(datamembers));
  GetClassDecls<VarDecl>(DRef, datamembers);
  return INTEROP_VOID_RETURN();
}

void GetEnumConstantDatamembers(ConstDeclRef DRef,
                                std::vector<DeclRef>& datamembers,
                                bool include_enum_class) {
  INTEROP_TRACE(DRef, INTEROP_OUT(datamembers), include_enum_class);
  std::vector<DeclRef> EDs;
  GetClassDecls<EnumDecl>(DRef, EDs);
  // enumerator_begin() loads the enumerators, which may deserialize them.
  compat::SynthesizingCodeRAII RAII(&getInterp());
  for (DeclRef i : EDs) {
    auto* ED = unwrap<EnumDecl>(i);

    bool is_class_tagged = ED->isScopedUsingClassTag();
    if (is_class_tagged && !include_enum_class)
      continue;

    std::copy(ED->enumerator_begin(), ED->enumerator_end(),
              std::back_inserter(datamembers));
  }
  return INTEROP_VOID_RETURN();
}

DeclRef LookupDatamember(const std::string& name, ConstDeclRef parent) {
  INTEROP_TRACE(name, parent);
  const clang::DeclContext* Within = nullptr;
  if (parent) {
    const auto* D = unwrap<clang::Decl>(parent);
    Within = llvm::dyn_cast<clang::DeclContext>(D);
  }

  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (Within)
    const_cast<clang::DeclContext*>(Within->getPrimaryContext())->buildLookup();
  auto* ND = CppInternal::utils::Lookup::Named(&getSema(), name, Within);
  if (ND && ND != (clang::NamedDecl*)-1) {
    if (llvm::isa_and_nonnull<clang::FieldDecl>(ND)) {
      return INTEROP_RETURN(ND);
    }
  }

  return INTEROP_RETURN(nullptr);
}

bool IsLambdaClass(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (auto* CXXRD = QT->getAsCXXRecordDecl()) {
    return INTEROP_RETURN(CXXRD->isLambda());
  }
  return INTEROP_RETURN(false);
}

TypeRef GetVariableType(ConstDeclRef var) {
  INTEROP_TRACE(var);
  const auto* D = unwrap<Decl>(var);

  if (const auto* DD = llvm::dyn_cast_or_null<DeclaratorDecl>(D)) {
    QualType QT = DD->getType();

    // For an array of unknown bound (e.g. `extern std::string arr[];`),
    // prefer the defining declaration's complete type, which carries the
    // actual dimension.
    if (QT->isIncompleteArrayType()) {
      if (const auto* VD = llvm::dyn_cast<VarDecl>(DD)) {
        if (const VarDecl* Def = VD->getDefinition())
          QT = Def->getType();
      }
    }

    // Check if the TyRef is a typedef TyRef
    if (QT->isTypedefNameType()) {
      return INTEROP_RETURN(QT.getAsOpaquePtr());
    }

    // Else, return the canonical TyRef
    QT = QT.getCanonicalType();
    return INTEROP_RETURN(QT.getAsOpaquePtr());
  }

  if (const auto* ECD = llvm::dyn_cast_or_null<EnumConstantDecl>(D))
    return INTEROP_RETURN(ECD->getType().getAsOpaquePtr());

  return INTEROP_RETURN(nullptr);
}

// Lay an evaluated constant array initializer out contiguously in
// ASTContext-owned memory (stable for the interpreter's lifetime) and return
// its address. Integral element types only; anything else returns 0 so the
// caller falls back to the regular JIT lookup/codegen path. Cache is the
// per-interpreter ConstArrayValueStore, so repeated queries return the same
// address instead of re-evaluating and re-allocating on every call.
static intptr_t
MaterializeConstArrayValue(ASTContext& C, const VarDecl* VD, const APValue& Val,
                           llvm::DenseMap<const VarDecl*, intptr_t>& Cache) {
  const clang::ArrayType* AT =
      Val.isArray() ? C.getAsArrayType(VD->getType()) : nullptr;
  const uint64_t EltBytes =
      AT ? C.getTypeSizeInChars(AT->getElementType()).getQuantity() : 0;
  const size_t Count = AT ? Val.getArraySize() : 0;
  if (!EltBytes || !Count ||
      Count > std::numeric_limits<uint32_t>::max() / EltBytes)
    return 0;
  QualType EltTy = AT->getElementType();

  // The buffer lives in the ASTContext bump allocator for the interpreter's
  // lifetime, so re-laying out on every call would hand out unstable
  // addresses (unlike the scalar path, which returns the cached APValue
  // storage) and grow the allocator unboundedly.
  auto [It, Inserted] = Cache.try_emplace(VD->getCanonicalDecl(), 0);
  if (!Inserted)
    return It->second;

  uint8_t* Buf = static_cast<uint8_t*>(C.Allocate(
      EltBytes * Count, (unsigned)C.getTypeAlignInChars(EltTy).getQuantity()));
  for (size_t I = 0; I < Count; ++I) {
    const APValue* Elt = nullptr;
    if (I < Val.getArrayInitializedElts())
      Elt = &Val.getArrayInitializedElt(I);
    else if (Val.hasArrayFiller())
      Elt = &Val.getArrayFiller();
    if (!Elt || !Elt->isInt())
      return 0; // cached 0: not fully evaluable, fall back to the JIT path
    const llvm::APInt& Int = Elt->getInt();
    // The raw layout only works if the APInt fills the element exactly;
    // padded storage like _BitInt(24) (4-byte storage, 3-byte APInt) would
    // trip StoreIntToMemory's width assert in assertions-enabled builds.
    if (Int.getBitWidth() != EltBytes * 8)
      return 0;
    llvm::StoreIntToMemory(Int, Buf + (I * EltBytes), (unsigned)EltBytes);
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  It->second = reinterpret_cast<intptr_t>(Buf);
  return It->second;
}

intptr_t GetVariableOffset(compat::Interpreter& I, Decl* D,
                           CXXRecordDecl* BaseCXXRD) {
  if (!D)
    return 0;

  auto& C = I.getSema().getASTContext();

  if (auto* FD = llvm::dyn_cast<FieldDecl>(D)) {
    compat::SynthesizingCodeRAII RAII(&getInterp());
    clang::RecordDecl* FieldParentRecordDecl = FD->getParent();
    intptr_t offset = C.toCharUnitsFromBits(C.getFieldOffset(FD)).getQuantity();
    while (FieldParentRecordDecl->isAnonymousStructOrUnion()) {
      clang::RecordDecl* anon = FieldParentRecordDecl;
      FieldParentRecordDecl = llvm::dyn_cast<RecordDecl>(anon->getParent());
      for (auto F = FieldParentRecordDecl->field_begin();
           F != FieldParentRecordDecl->field_end(); ++F) {
        const auto* RT = F->getType()->getAs<RecordType>();
        if (!RT)
          continue;
        if (anon == RT->getDecl()) {
          FD = *F;
          break;
        }
      }
      offset += C.toCharUnitsFromBits(C.getFieldOffset(FD)).getQuantity();
    }
    if (BaseCXXRD && BaseCXXRD != FieldParentRecordDecl->getCanonicalDecl()) {
      // FieldDecl FD belongs to some class C, but the base class BaseCXXRD is
      // not C. That means BaseCXXRD derives from C. Offset needs to be
      // calculated for Derived class

      // Depth first Search is performed to the class that declares FD from
      // the base class
      std::vector<CXXRecordDecl*> stack;
      std::map<CXXRecordDecl*, CXXRecordDecl*> direction;
      stack.push_back(BaseCXXRD);
      while (!stack.empty()) {
        CXXRecordDecl* RD = stack.back();
        stack.pop_back();
        size_t num_bases = GetNumBases(RD);
        bool flag = false;
        for (size_t i = 0; i < num_bases; i++) {
          auto* CRD = unwrap<CXXRecordDecl>(GetBaseClass(RD, i));
          direction[CRD] = RD;
          if (CRD == FieldParentRecordDecl) {
            flag = true;
            break;
          }
          stack.push_back(CRD);
        }
        if (flag)
          break;
      }
      if (auto* RD = llvm::dyn_cast<CXXRecordDecl>(FieldParentRecordDecl)) {
        // add in the offsets for the (multi level) base classes
        RD = RD->getCanonicalDecl();
        while (BaseCXXRD != RD) {
          CXXRecordDecl* Parent = direction.at(RD);
          offset +=
              C.getASTRecordLayout(Parent).getBaseClassOffset(RD).getQuantity();
          RD = Parent;
        }
      } else {
        assert(false && "Unreachable");
      }
    }
    return offset;
  }

  if (auto* VD = llvm::dyn_cast<VarDecl>(D)) {
    auto GD = GlobalDecl(VD);
    std::string mangledName;
    compat::maybeMangleDeclName(GD, mangledName);
    void* address = nullptr;
    bool EmittedBeforeLookup = false;
    {
      // scoped: the final symbol lookup and the evaluate fallback below must
      // run outside of any nested transaction, or execution is deferred; the
      // initializer reads (getInit/evaluateValue) may lazily deserialize and
      // so need an open transaction
      compat::SynthesizingCodeRAII RAII(&I);

      // A name without external linkage is module-local: no library symbol
      // can legitimately be this entity, and a missed JIT lookup falls
      // through to the symbol autoloader, which loads any library on the
      // dynamic path exporting the name (a REPL "constexpr int S" pulled in
      // msys-2.0.dll on Windows). Serve the evaluated value directly.
      if (!VD->hasExternalFormalLinkage()) {
        if (!VD->hasInit()) {
          if (VarDecl* Def = VD->getDefinition()) {
            VD = Def;
          } else if (VD->getTemplateInstantiationPattern()) {
            I.getSema().InstantiateVariableDefinition(SourceLocation(), VD);
            if (VarDecl* Inst = VD->getDefinition())
              VD = Inst;
          }
        }
        if (VD->hasInit() &&
            (VD->isConstexpr() || VD->getType().isConstQualified())) {
          if (const APValue* val = VD->evaluateValue()) {
            if (VD->getType()->isIntegralOrEnumerationType())
              return (intptr_t)val->getInt().getRawData();
            if (intptr_t ArrAddr = MaterializeConstArrayValue(
                    C, VD, *val, getInterpInfo(&I).ConstArrayValueStore))
              return ArrAddr;
          }
        }
      }

      address = llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(
          mangledName.c_str());

      // Instantiate an available inline definition before a lookup falls back
      // to the heavier library symbol resolution. Leave externally supplied
      // template variables on the normal lookup path, including explicit
      // instantiation declarations. This address request odr-uses this member,
      // not the other member definitions. The enclosing scope's transaction
      // already covers the instantiation.
      if (!address && !VD->hasInit()) {
        if (VarDecl* Def = VD->getDefinition(); Def && Def->hasInit()) {
          VD = Def;
        } else if (VarDecl* Pattern = VD->getTemplateInstantiationPattern()) {
          const VarDecl* PatternDef = Pattern->getDefinition();
          if (PatternDef &&
              (PatternDef->isInline() || PatternDef->isConstexpr()) &&
              VD->getTemplateSpecializationKindForInstantiation() !=
                  TSK_ExplicitInstantiationDeclaration) {
            I.getSema().InstantiateVariableDefinition(SourceLocation(), VD);
            if (VarDecl* Def = VD->getDefinition())
              VD = Def;
          }
        }
      }

      // A const variable whose constant initializer is in the AST: serve the
      // evaluated value before the JIT lookup. This must stay *after* the
      // search in the loaded binaries above: a symbol that a binary does
      // export keeps its real address. A missed lookup falls through to the
      // symbol autoloader, which scans and parses every library on the
      // search path, even for members that can be resolved from the AST.
      if (!address) {
        const VarDecl* InitVD = VD->hasInit() ? VD : VD->getDefinition();
        if (InitVD && InitVD->hasInit() &&
            !InitVD->getType().isVolatileQualified() &&
            (InitVD->isConstexpr() || InitVD->getType().isConstQualified())) {
          if (const APValue* val = InitVD->evaluateValue()) {
            if (InitVD->getType()->isIntegralOrEnumerationType())
              // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
              return reinterpret_cast<intptr_t>(val->getInt().getRawData());
            if (intptr_t ArrAddr = MaterializeConstArrayValue(
                    C, InitVD, *val, getInterpInfo(&I).ConstArrayValueStore))
              return ArrAddr;
          }
        }
      }

      // Non-integral constexpr members (e.g. std::string_view) need real
      // storage. Emit an available discardable-ODR definition before asking
      // the JIT for its address, rather than searching libraries for a symbol
      // whose definition is still deferred. The helper's transaction is nested
      // in this scope's and commits with it, ahead of the final lookup below.
      if (!address && VD->getDefinition() &&
          !getInterpInfo(&I).MaterializedODRVariables.contains(
              VD->getCanonicalDecl()) &&
          C.GetGVALinkageForVariable(VD) == GVA_DiscardableODR)
        EmittedBeforeLookup = EmitVariableViaOdrUse(I, VD);

      // Leave the emitted definition to the final lookup below: inside an open
      // transaction (this scope's, or ROOT's) it is not committed yet, so
      // looking it up here would miss and invoke the autoloader.
      if (!address && !EmittedBeforeLookup)
        address = I.getAddressOfGlobal(GD);
      if (!address) {
        if (!VD->hasInit()) {
          // The initializer feeding the constexpr fast path below may live on
          // an already-parsed out-of-line definition (a non-template class's
          // static data member, e.g. std::partial_ordering::less): prefer it,
          // with no Sema work at all. Only a variable instantiated from a
          // template can need Sema::InstantiateVariableDefinition — and
          // without an instantiation pattern that call dereferences a null
          // VarDecl in release builds.
          if (VarDecl* Def = VD->getDefinition()) {
            VD = Def;
          } else if (VD->getTemplateInstantiationPattern()) {
            I.getSema().InstantiateVariableDefinition(SourceLocation(), VD);
            if (VarDecl* Inst = VD->getDefinition())
              VD = Inst;
          }
        }
        if (VD->hasInit() &&
            (VD->isConstexpr() || VD->getType().isConstQualified())) {
          if (const APValue* val = VD->evaluateValue()) {
            if (VD->getType()->isIntegralOrEnumerationType()) {
              return (intptr_t)val->getInt().getRawData();
            }
            if (intptr_t ArrAddr = MaterializeConstArrayValue(
                    C, VD, *val, getInterpInfo(&I).ConstArrayValueStore))
              return ArrAddr;
          }
        }
      }
      if (!address && !EmittedBeforeLookup) {
        auto Linkage = C.GetGVALinkageForVariable(VD);
        // Odr-use emission only for discardable-ODR entities (inline/constexpr
        // statics) — the class the used-list crash traced to. Internal-linkage
        // variables cannot be odr-used from a later PTU (module-local symbol:
        // the reference duplicates or misses the entity), and an
        // available-externally definition would not be emitted by a mere
        // reference; both stay on the stock UsedAttr path.
        // Also emit non-discardable strong definitions whose initializer is
        // available in the AST but whose home binary does not export the
        // symbol: e.g. on Windows, bindexplib deliberately does not export
        // read-only data from DLLs, but the dictionary provides the
        // initializer, so an emitted copy has the same value. Writable
        // globals are exported and found above, so they cannot end up with a
        // diverging JIT copy here. A discardable entity already emitted via
        // odr-use must never also take the UsedAttr route: the attr sticks on
        // the AST decl and grows used-list residue in every later PTU.
        bool discardable = isDiscardableGVALinkage(Linkage);
        if ((discardable &&
             (Linkage != GVA_DiscardableODR || !EmitVariableViaOdrUse(I, VD))) ||
            (!discardable && VD->isThisDeclarationADefinition() &&
             VD->hasInit()))
          ForceCodeGen(VD, I);
      }
    }
    auto VDAorErr = compat::getSymbolAddress(I, StringRef(mangledName));
    if (!VDAorErr) {
      // Last resort: ODR-use the variable in an interpreter-evaluated
      // expression. This forces CodeGen to emit inline/constexpr variables
      // that exist in no loaded library (e.g. std::nullopt) and that the
      // deferred-decl handling above did not emit. Mirrors what
      // TClingDataMemberInfo::Offset does in ROOT.
      // This can only work when CodeGen can emit the variable, i.e. when its
      // definition or at least an initializer is available in the AST (e.g.
      // std::ios_base::__noreplace, a static const member initialized in the
      // class). For a variable defined in a binary that does not export it,
      // the emitted reference could never be resolved, and executing the
      // expression would be undefined behavior.
      llvm::consumeError(VDAorErr.takeError());
      if (VD->getDefinition() || VD->hasInit()) {
        compat::Value V;
        const std::string addr_of =
            "&::" + VD->getQualifiedNameAsString() + ";";
        if (I.evaluate(addr_of.c_str(), V) == compat::Interpreter::kSuccess &&
            V.hasValue())
          return (intptr_t)compat::convertTo<void*>(V);
      }
      llvm::errs() << "Failed to GetVariableOffset: symbol '" << mangledName
                   << "' not found and its definition is not available\n";
      return 0;
    }
    if (EmittedBeforeLookup)
      getInterpInfo(&I).MaterializedODRVariables.insert(VD->getCanonicalDecl());
    return (intptr_t)jitTargetAddressToPointer<void*>(VDAorErr.get());
  }

  return 0;
}

intptr_t GetVariableOffset(ConstDeclRef var, ConstDeclRef parent) {
  INTEROP_TRACE(var, parent);
  // The internal overload may trigger JIT materialization — logically const.
  auto* D = const_cast<Decl*>(unwrap<Decl>(var));
  auto* RD = const_cast<CXXRecordDecl*>(
      llvm::dyn_cast_or_null<CXXRecordDecl>(unwrap<Decl>(parent)));
  return INTEROP_RETURN(GetVariableOffset(getInterp(), D, RD));
}

// Check if the Access Specifier of the variable matches the provided value.
bool CheckVariableAccess(ConstDeclRef var, AccessSpecifier AS) {
  const auto* D = unwrap<Decl>(var);
  return D->getAccess() == AS;
}

bool IsPublicVariable(ConstDeclRef var) {
  INTEROP_TRACE(var);
  return INTEROP_RETURN(CheckVariableAccess(var, AccessSpecifier::AS_public));
}

bool IsProtectedVariable(ConstDeclRef var) {
  INTEROP_TRACE(var);
  return INTEROP_RETURN(
      CheckVariableAccess(var, AccessSpecifier::AS_protected));
}

bool IsPrivateVariable(ConstDeclRef var) {
  INTEROP_TRACE(var);
  return INTEROP_RETURN(CheckVariableAccess(var, AccessSpecifier::AS_private));
}

bool IsStaticVariable(ConstDeclRef var) {
  INTEROP_TRACE(var);
  const auto* D = unwrap<Decl>(var);
  if (llvm::isa_and_nonnull<VarDecl>(D)) {
    return INTEROP_RETURN(true);
  }

  return INTEROP_RETURN(false);
}

bool IsConstVariable(ConstDeclRef var) {
  INTEROP_TRACE(var);
  const auto* D = unwrap<clang::Decl>(var);

  if (const auto* VD = llvm::dyn_cast_or_null<ValueDecl>(D)) {
    return INTEROP_RETURN(VD->getType().isConstQualified());
  }

  return INTEROP_RETURN(false);
}

bool IsRecordType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isRecordType());
}

bool IsPODType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);

  if (QT.isNull())
    return INTEROP_RETURN(false);

  return INTEROP_RETURN(QT.isPODType(getASTContext()));
}

bool IsIntegerType(ConstTypeRef TyRef, Signedness* s) {
  INTEROP_TRACE(TyRef, s);
  if (!TyRef)
    return INTEROP_RETURN(false);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (!QT->hasIntegerRepresentation())
    return INTEROP_RETURN(false);
  if (s) {
    *s = QT->hasSignedIntegerRepresentation() ? Signedness::kSigned
                                              : Signedness::kUnsigned;
  }
  return INTEROP_RETURN(true);
}

bool IsFloatingType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!TyRef)
    return INTEROP_RETURN(false);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->hasFloatingRepresentation());
}

bool IsSameType(ConstTypeRef type_a, ConstTypeRef type_b) {
  INTEROP_TRACE(type_a, type_b);
  if (!type_a || !type_b)
    return INTEROP_RETURN(false);
  QualType QT1 = QualType::getFromOpaquePtr(type_a.data);
  QualType QT2 = QualType::getFromOpaquePtr(type_b.data);
  return INTEROP_RETURN(getASTContext().hasSameType(QT1, QT2));
}

bool IsPointerType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isPointerType());
}

bool IsVoidPointerType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!TyRef)
    return INTEROP_RETURN(false);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isVoidPointerType());
}

TypeRef GetPointeeType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!IsPointerType(TyRef))
    return INTEROP_RETURN(nullptr);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->getPointeeType().getAsOpaquePtr());
}

bool IsReferenceType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT->isReferenceType());
}

ValueKind GetValueKind(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (QT->isRValueReferenceType())
    return INTEROP_RETURN(ValueKind::RValue);
  if (QT->isLValueReferenceType())
    return INTEROP_RETURN(ValueKind::LValue);
  return INTEROP_RETURN(ValueKind::None);
}

TypeRef GetPointerType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(getASTContext().getPointerType(QT).getAsOpaquePtr());
}

TypeRef GetReferencedType(ConstTypeRef TyRef, bool rvalue) {
  INTEROP_TRACE(TyRef, rvalue);
  if (!TyRef.data)
    return INTEROP_RETURN(nullptr);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (rvalue)
    return INTEROP_RETURN(
        getASTContext().getRValueReferenceType(QT).getAsOpaquePtr());
  return INTEROP_RETURN(
      getASTContext().getLValueReferenceType(QT).getAsOpaquePtr());
}

TypeRef GetNonReferenceType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!IsReferenceType(TyRef))
    return INTEROP_RETURN(nullptr);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT.getNonReferenceType().getAsOpaquePtr());
}

TypeRef GetUnderlyingType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!TyRef)
    return INTEROP_RETURN(nullptr);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  QT = QT->getCanonicalTypeUnqualified();

  // Recursively remove array dimensions
  while (QT->isArrayType())
    QT = QualType(QT->getArrayElementTypeNoTypeQual(), 0);

  // Recursively reduce pointer depth till we are left with a pointerless
  // TyRef.
  for (auto PT = QT->getPointeeType(); !PT.isNull();
       PT = QT->getPointeeType()) {
    QT = PT;
  }
  QT = QT->getCanonicalTypeUnqualified();
  return INTEROP_RETURN(QT.getAsOpaquePtr());
}

std::string GetTypeAsString(ConstTypeRef var) {
  INTEROP_TRACE(var);
  QualType QT = QualType::getFromOpaquePtr(var.data);
  // FIXME: Get the default printing policy from the ASTContext.
  PrintingPolicy Policy((LangOptions()));
  Policy.Bool = true;               // Print bool instead of _Bool.
  Policy.SuppressTagKeyword = true; // Do not print `class std::string`.
  Policy.Suppress_Elab = true;
  Policy.FullyQualifiedName = true;
  // Type names are matched against string keys on the cppyy side (e.g. the
  // std::string return-value executor), so their spelling must not depend on
  // the platform: always drop inline namespaces (libc++'s std::__1,
  // libstdc++'s std::__cxx11) instead of relying on the lookup-based
  // "redundant qualifier" heuristic, and do not substitute preferred names
  // (libc++ tags basic_string<char> with preferred_name(string)).
  Policy.SuppressInlineNamespace =
      llvm::to_underlying(PrintingPolicy::SuppressInlineNamespaceMode::All);
  Policy.UsePreferredNames = false;
  return INTEROP_RETURN(QT.getAsString(Policy));
}

TypeRef GetCanonicalType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  if (!TyRef)
    return INTEROP_RETURN(nullptr);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  return INTEROP_RETURN(QT.getCanonicalType().getAsOpaquePtr());
}

bool HasTypeQualifier(ConstTypeRef TyRef, QualKind qual) {
  INTEROP_TRACE(TyRef, qual);
  if (!TyRef)
    return INTEROP_RETURN(false);

  QualType QT = QualType::getFromOpaquePtr(TyRef.data);
  if (qual & QualKind::Const) {
    if (!QT.isConstQualified())
      return INTEROP_RETURN(false);
  }
  if (qual & QualKind::Volatile) {
    if (!QT.isVolatileQualified())
      return INTEROP_RETURN(false);
  }
  if (qual & QualKind::Restrict) {
    if (!QT.isRestrictQualified())
      return INTEROP_RETURN(false);
  }
  return INTEROP_RETURN(true);
}

TypeRef RemoveTypeQualifier(ConstTypeRef TyRef, QualKind qual) {
  INTEROP_TRACE(TyRef, qual);
  if (!TyRef)
    return INTEROP_RETURN(nullptr);

  auto QT = QualType(QualType::getFromOpaquePtr(TyRef.data));
  if (qual & QualKind::Const)
    QT.removeLocalConst();
  if (qual & QualKind::Volatile)
    QT.removeLocalVolatile();
  if (qual & QualKind::Restrict)
    QT.removeLocalRestrict();
  return INTEROP_RETURN(QT.getAsOpaquePtr());
}

TypeRef AddTypeQualifier(ConstTypeRef TyRef, QualKind qual) {
  INTEROP_TRACE(TyRef, qual);
  if (!TyRef)
    return INTEROP_RETURN(nullptr);

  auto QT = QualType(QualType::getFromOpaquePtr(TyRef.data));
  if (qual & QualKind::Const) {
    if (!QT.isConstQualified())
      QT.addConst();
  }
  if (qual & QualKind::Volatile) {
    if (!QT.isVolatileQualified())
      QT.addVolatile();
  }
  if (qual & QualKind::Restrict) {
    if (!QT.isRestrictQualified())
      QT.addRestrict();
  }
  return INTEROP_RETURN(QT.getAsOpaquePtr());
}

// Registers all permutations of a word set
static void RegisterPerms(llvm::StringMap<QualType>& Map, QualType QT,
                          llvm::SmallVectorImpl<llvm::StringRef>& Words) {
  std::sort(Words.begin(), Words.end());
  do {
    std::string Key;
    for (size_t i = 0; i < Words.size(); ++i) {
      if (i > 0)
        Key += ' ';
      Key += Words[i].str();
    }
    Map[Key] = QT;
  } while (std::next_permutation(Words.begin(), Words.end()));
}
ALLOW_ACCESS(ASTContext, Types, llvm::SmallVector<clang::Type*, 0>);
static void PopulateBuiltinMap(ASTContext& Context) {
  const PrintingPolicy Policy(Context.getLangOpts());
  auto& BuiltinMap = GetInterpreters().back().BuiltinMap;
  const auto& Types = ACCESS(Context, Types);

  for (clang::Type* T : Types) {
    auto* BT = llvm::dyn_cast<BuiltinType>(T);
    if (!BT || BT->isPlaceholderType())
      continue;

    QualType QT(BT, 0);
    std::string Name = QT.getAsString(Policy);
    if (Name.empty() || Name[0] == '<')
      continue;

    // Initial entry (e.g., "int", "unsigned long")
    BuiltinMap[Name] = QT;

    llvm::SmallVector<llvm::StringRef, 4> Words;
    llvm::StringRef(Name).split(Words, ' ', -1, false);

    bool hasInt = false;
    bool hasSigned = false;
    bool hasUnsigned = false;
    bool hasChar = false;
    bool isModifiable = false;

    for (auto W : Words) {
      if (W == "int")
        hasInt = true;
      else if (W == "signed")
        hasSigned = true;
      else if (W == "unsigned")
        hasUnsigned = true;
      else if (W == "char")
        hasChar = true;

      if (W == "long" || W == "short" || hasInt)
        isModifiable = true;
    }

    // Skip things like 'float' or 'double' that aren't combined
    if (!isModifiable && !hasUnsigned && !hasSigned)
      continue;

    // Register base permutations (e.g., "long long" or "unsigned int")
    if (Words.size() > 1)
      RegisterPerms(BuiltinMap, QT, Words);

    // Expansion: Add "int" suffix where missing (e.g., "short" -> "short int")
    if (!hasInt && !hasChar) {
      auto WithInt = Words;
      WithInt.push_back("int");
      RegisterPerms(BuiltinMap, QT, WithInt);

      // If we are adding 'int', we should also try adding 'signed'
      // to cover cases like "short" -> "signed short int"
      if (!hasSigned && !hasUnsigned) {
        auto WithBoth = WithInt;
        WithBoth.push_back("signed");
        RegisterPerms(BuiltinMap, QT, WithBoth);
      }
    }

    // Expansion: Add "signed" prefix
    // (e.g., "int" -> "signed int", "long" -> "signed long")
    if (!hasSigned && !hasUnsigned) {
      auto WithSigned = Words;
      WithSigned.push_back("signed");
      RegisterPerms(BuiltinMap, QT, WithSigned);
    }
  }

  // Explicit global synonym
  BuiltinMap["signed"] = Context.IntTy;
  BuiltinMap["unsigned"] = Context.UnsignedIntTy;
}
static QualType findBuiltinType(llvm::StringRef typeName, ASTContext& Context) {
  llvm::StringMap<QualType>& BuiltinMap = GetInterpreters().back().BuiltinMap;
  if (BuiltinMap.empty())
    PopulateBuiltinMap(Context);

  // Fast Lookup
  auto It = BuiltinMap.find(typeName);
  if (It != BuiltinMap.end())
    return It->second;

  return QualType(); // Return null if not a builtin
}
static std::optional<QualType> GetTypeInternal(const Decl* D) {
  if (!D)
    return {};
  // Even though typedefs derive from TypeDecl, their getTypeForDecl()
  // returns a nullptr.
  if (const auto* TND = llvm::dyn_cast_or_null<TypedefNameDecl>(D))
    return TND->getUnderlyingType();

  if (const auto* VD = dyn_cast<ValueDecl>(D))
    return VD->getType();

  if (const auto* TD = llvm::dyn_cast_or_null<TypeDecl>(D))
    return compat::GetTypeFromDecl(TD);

  return {};
}

TypeRef GetType(const std::string& name, ConstDeclRef parent /*= nullptr*/) {
  INTEROP_TRACE(name, parent);
  QualType builtin = findBuiltinType(name, getASTContext());
  if (!builtin.isNull())
    return INTEROP_RETURN(builtin.getAsOpaquePtr());

  return INTEROP_RETURN(GetTypeFromScope(GetNamed(name, parent)));
}

TypeRef GetComplexType(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType QT = QualType::getFromOpaquePtr(TyRef.data);

  return INTEROP_RETURN(getASTContext().getComplexType(QT).getAsOpaquePtr());
}

TypeRef GetTypeFromScope(ConstDeclRef DRef) {
  INTEROP_TRACE(DRef);
  if (!DRef)
    return INTEROP_RETURN(nullptr);

  if (auto QT = GetTypeInternal(unwrap<Decl>(DRef)))
    return INTEROP_RETURN(QT->getAsOpaquePtr());

  return INTEROP_RETURN(nullptr);
}

// Internal functions that are not needed outside the library are
// encompassed in an anonymous namespace as follows.
namespace {
static unsigned long long gWrapperSerial = 0LL;

enum EReferenceType { kNotReference, kLValueReference, kRValueReference };

// Start of JitCall Helper Functions

#define DEBUG_TYPE "jitcall"

// FIXME: Use that routine throughout CallFunc's port in places such as
// make_narg_call.
inline void indent(std::ostringstream& buf, int indent_level) {
  static const std::string kIndentString("   ");
  for (int i = 0; i < indent_level; ++i)
    buf << kIndentString;
}

void* compile_wrapper(compat::Interpreter& I, const std::string& wrapper_name,
                      const std::string& wrapper,
                      bool withAccessControl = true) {
  LLVM_DEBUG(dbgs() << "Compiling '" << wrapper_name << "'\n");
  return I.compileFunction(wrapper_name, wrapper, false /*ifUnique*/,
                           withAccessControl);
}

void get_type_as_string(QualType QT, std::string& type_name, ASTContext& C,
                        PrintingPolicy Policy) {
  // TODO: Implement cling desugaring from utils::AST
  //       cling::utils::Transform::GetPartiallyDesugaredType()
  // Desugar template type alias specializations (e.g. std::enable_if_t,
  // std::remove_cvref_t). Their printed form can carry expression-level
  // template arguments (variable-template references, SFINAE predicates)
  // that PrintingPolicy::FullyQualifiedName does not propagate into, so the
  // emitted text may reference identifiers like `is_constructible_v` without
  // the `std::` qualifier and fail to compile in the wrapper. Regular
  // typedefs (e.g. std::string) keep their sugared name.
  while (const auto* TST = QT->getAs<TemplateSpecializationType>()) {
    if (!TST->isTypeAlias())
      break;
    QT = TST->desugar();
  }
  if (!QT->isTypedefNameType() || QT->isBuiltinType())
    QT = QT.getDesugaredType(C);
  Policy.Suppress_Elab = true;
  Policy.SuppressTagKeyword = !QT->isEnumeralType();
  Policy.FullyQualifiedName = true;
  Policy.UsePreferredNames = false;
  QT.getAsStringInternal(type_name, Policy);
}

static void GetDeclName(const clang::Decl* D, ASTContext& Context,
                        std::string& name) {
  // Helper to extract a fully qualified name from a Decl
  PrintingPolicy Policy(Context.getPrintingPolicy());
  Policy.SuppressTagKeyword = true;
  Policy.SuppressUnwrittenScope = true;
  Policy.PrintAsCanonical = true;
  if (const auto* TD = dyn_cast<TypeDecl>(D)) {
    // This is a class, struct, or union member.
    QualType QT;
    if (const auto* Typedef = dyn_cast<const TypedefDecl>(TD)) {
      // Handle the typedefs to anonymous types.
      QT = Typedef->getTypeSourceInfo()->getType();
    } else
      QT = compat::GetTypeFromDecl(TD);
    get_type_as_string(QT, name, Context, Policy);
  } else if (const auto* ND = dyn_cast<NamedDecl>(D)) {
    // This is a namespace member.
    raw_string_ostream stream(name);
    ND->getNameForDiagnostic(stream, Policy, /*Qualified=*/true);
    stream.flush();
  }
}

void collect_type_info(const FunctionDecl* FD, QualType& QT,
                       std::ostringstream& typedefbuf,
                       std::ostringstream& callbuf, std::string& type_name,
                       EReferenceType& refType, bool& isPointer,
                       int indent_level, bool forArgument) {
  //
  //  Collect information about the TyRef of a function parameter
  //  needed for building the wrapper function.
  //
  ASTContext& C = FD->getASTContext();
  PrintingPolicy Policy(C.getPrintingPolicy());
  Policy.Suppress_Elab = true;
  refType = kNotReference;
  if (QT->isRecordType()) {
    if (forArgument) {
      get_type_as_string(QT, type_name, C, Policy);
      return;
    }
    if (auto* CXXRD = QT->getAsCXXRecordDecl()) {
      if (CXXRD->isLambda()) {
        std::string fn_name;
        llvm::raw_string_ostream stream(fn_name);
        Policy.FullyQualifiedName = true;
        Policy.SuppressUnwrittenScope = true;
        FD->getNameForDiagnostic(stream, Policy,
                                 /*Qualified=*/false);
        type_name = "__internal_CppInterOp::function<decltype(" + fn_name +
                    ")>::result_type";
        return;
      }
    }
  }
  if (QT.getNonReferenceType()->isFunctionPointerType() ||
      QT.getNonReferenceType()->isFunctionProtoType()) {
    clang::QualType NRQT = QT.getNonReferenceType();
    std::string fp_typedef_name;
    {
      std::ostringstream nm;
      nm << "FP" << gWrapperSerial++;
      type_name = nm.str();
      raw_string_ostream OS(fp_typedef_name);
      NRQT.print(OS, Policy, type_name);
      OS.flush();
    }

    indent(typedefbuf, indent_level);

    typedefbuf << "typedef " << fp_typedef_name << ";\n";

    if (QT->isRValueReferenceType())
      refType = kRValueReference;
    else
      refType = kLValueReference;
    return;
  } else if (QT->isMemberPointerType()) {
    std::string mp_typedef_name;
    {
      std::ostringstream nm;
      nm << "MP" << gWrapperSerial++;
      type_name = nm.str();
      raw_string_ostream OS(mp_typedef_name);
      QT.print(OS, Policy, type_name);
      OS.flush();
    }

    indent(typedefbuf, indent_level);

    typedefbuf << "typedef " << mp_typedef_name << ";\n";
    return;
  } else if (QT->isPointerType()) {
    isPointer = true;
    QT = cast<clang::PointerType>(QT.getCanonicalType())->getPointeeType();
  } else if (QT->isReferenceType()) {
    if (QT->isRValueReferenceType())
      refType = kRValueReference;
    else
      refType = kLValueReference;
    QT = cast<ReferenceType>(QT.getCanonicalType())->getPointeeType();
  }
  // Fall through for the array TyRef to deal with reference/pointer ro array
  // TyRef.
  if (QT->isArrayType()) {
    std::string ar_typedef_name;
    {
      std::ostringstream ar;
      ar << "AR" << gWrapperSerial++;
      type_name = ar.str();
      raw_string_ostream OS(ar_typedef_name);
      QT.print(OS, Policy, type_name);
      OS.flush();
    }
    indent(typedefbuf, indent_level);
    typedefbuf << "typedef " << ar_typedef_name << ";\n";
    return;
  }
  get_type_as_string(QT, type_name, C, Policy);
}

bool IsCopyConstructorDeleted(QualType QT) {
  CXXRecordDecl* RD = QT->getAsCXXRecordDecl();
  if (!RD) {
    // For types that are not C++ records (such as PODs), we assume that they
    // are copyable, ie their copy constructor is not deleted.
    return false;
  }

  RD = GetCXXRecordDefinition(RD);
  if (!RD)
    return false;

  if (RD->hasSimpleCopyConstructor())
    return false;

  for (auto* Ctor : RD->ctors())
    if (Ctor->isCopyConstructor())
      return Ctor->isDeleted();

  // The return value is somewhat arbitrary: we did not see a deleted copy
  // ctor. The user will be told if the generated code doesn't compile.
  return false;
}

void make_narg_ctor(const FunctionDecl* FD, const unsigned N,
                    std::ostringstream& typedefbuf, std::ostringstream& callbuf,
                    const std::string& class_name, int indent_level,
                    bool array = false) {
  // Make a code string that follows this pattern:
  //
  // ClassName(args...)
  //    OR
  // ClassName[nary] // array of objects
  //

  if (array)
    callbuf << class_name << "[nary]";
  else
    callbuf << class_name;

  // We cannot pass initialization parameters if we call array new
  if (N && !array) {
    callbuf << "(";
    for (unsigned i = 0U; i < N; ++i) {
      const ParmVarDecl* PVD = FD->getParamDecl(i);
      QualType Ty = PVD->getType();
      QualType QT = Ty.getCanonicalType();
      std::string type_name;
      EReferenceType refType = kNotReference;
      bool isPointer = false;
      collect_type_info(FD, QT, typedefbuf, callbuf, type_name, refType,
                        isPointer, indent_level, true);
      if (i) {
        callbuf << ',';
        if (i % 2) {
          callbuf << ' ';
        } else {
          callbuf << "\n";
          indent(callbuf, indent_level);
        }
      }
      if (refType != kNotReference) {
        callbuf << "(" << type_name.c_str()
                << (refType == kLValueReference ? "&" : "&&") << ")*("
                << type_name.c_str() << "*)args[" << i << "]";
      } else if (isPointer) {
        callbuf << "*(" << type_name.c_str() << "**)args[" << i << "]";
      } else {
        // By-value construction: Figure out if the type can be
        // copy-constructed. This is tricky and cannot be done in a fully
        // reliable way, also because std::vector<T> always defines a copy
        // constructor, even if the type T is only moveable. As a heuristic, we
        // only check if the copy constructor is deleted, or would be if
        // implicit.
        bool Move = IsCopyConstructorDeleted(QT);
        if (Move)
          callbuf << "static_cast<" << type_name << "&&>(";
        callbuf << "*(" << type_name.c_str() << "*)args[" << i << "]";
        if (Move)
          callbuf << ")";
      }
    }
    callbuf << ")";
  }
  // This can be zero or default-initialized
  else if (const auto* CD = dyn_cast<CXXConstructorDecl>(FD);
           CD && CD->isDefaultConstructor() && !array) {
    callbuf << "()";
  }
}

const DeclContext* get_non_transparent_decl_context(const FunctionDecl* FD) {
  const auto* DC = FD->getDeclContext();
  while (DC->isTransparentContext()) {
    DC = DC->getParent();
    assert(DC && "All transparent contexts should have a parent!");
  }
  return DC;
}

void make_narg_call(const FunctionDecl* FD, const std::string& return_type,
                    const unsigned N, std::ostringstream& typedefbuf,
                    std::ostringstream& callbuf, const std::string& class_name,
                    int indent_level) {
  //
  // Make a code string that follows this pattern:
  //
  // ((<class>*)obj)-><method>(*(<arg-i-TyRef>*)args[i], ...)
  //

  // Sometimes it's necessary that we cast the function we want to call
  // first to its explicit function TyRef before calling it. This is supposed
  // to prevent that we accidentally ending up in a function that is not
  // the one we're supposed to call here (e.g. because the C++ function
  // lookup decides to take another function that better fits). This method
  // has some problems, e.g. when we call a function with default arguments
  // and we don't provide all arguments, we would fail with this pattern.
  // Same applies with member methods which seem to cause parse failures
  // even when we supply the object parameter. Therefore we only use it in
  // cases where we know it works and set this variable to true when we do.

  // true if not a overloaded operators or the overloaded operator is call
  // operator
  bool op_flag = !FD->isOverloadedOperator() ||
                 FD->getOverloadedOperator() == clang::OO_Call;

  bool ShouldCastFunction = !isa<CXXMethodDecl>(FD) &&
                            N == FD->getNumParams() && op_flag &&
                            !FD->isTemplateInstantiation();
  if (ShouldCastFunction) {
    callbuf << "(";
    callbuf << "(";
    callbuf << return_type << " (&)";
    {
      callbuf << "(";
      for (unsigned i = 0U; i < N; ++i) {
        if (i) {
          callbuf << ',';
          if (i % 2) {
            callbuf << ' ';
          } else {
            callbuf << "\n";
            indent(callbuf, indent_level + 1);
          }
        }
        const ParmVarDecl* PVD = FD->getNonObjectParameter(i);
        QualType Ty = PVD->getType();
        QualType QT = Ty.getCanonicalType();
        std::string arg_type;
        ASTContext& C = FD->getASTContext();
        get_type_as_string(QT, arg_type, C, C.getPrintingPolicy());
        callbuf << arg_type;
      }
      if (FD->isVariadic())
        callbuf << ", ...";
      callbuf << ")";
    }

    callbuf << ")";
  }

  if (const auto* MD = dyn_cast<CXXMethodDecl>(FD)) {
    // This is a class, struct, or union member.
    // An rvalue-ref-qualified method must be called on an rvalue: bind the
    // receiver with static_cast<T&&>. Covers `f() &&` and `this T&&` (the
    // latter leaves getRefQualifier() == RQ_None).
    bool rvalue_ref = MD->getRefQualifier() == clang::RQ_RValue ||
                      (MD->hasCXXExplicitFunctionObjectParameter() &&
                       MD->getParamDecl(0)->getType()->isRValueReferenceType());
    if (rvalue_ref)
      callbuf << "static_cast<" << class_name << "&&>(*(" << class_name
              << "*)obj).";
    else if (MD->isConst())
      callbuf << "((const " << class_name << "*)obj)->";
    else
      callbuf << "((" << class_name << "*)obj)->";

  } else if (isa<NamedDecl>(get_non_transparent_decl_context(FD))) {
    // This is a namespace member.
    if (op_flag || N <= 1)
      callbuf << class_name << "::";
  }
  //   callbuf << fMethod->Name() << "(";
  {
    std::string name;
    {
      std::string complete_name;
      llvm::raw_string_ostream stream(complete_name);
      PrintingPolicy PP = FD->getASTContext().getPrintingPolicy();
      PP.FullyQualifiedName = true;
      PP.SuppressUnwrittenScope = true;
      PP.Suppress_Elab = true;
      FD->getNameForDiagnostic(stream, PP,
                               /*Qualified=*/false);
      name = complete_name;

      // If a template has consecutive parameter packs, then it is impossible to
      // use the explicit name in the wrapper, since the TyRef deduction is what
      // determines the split of the packs. Instead, we'll revert to the
      // non-templated function name and hope that the TyRef casts in the
      // wrapper will suffice.
      std::string simple_name = FD->getNameAsString();
      if (FD->isTemplateInstantiation() && FD->getPrimaryTemplate()) {
        const auto* FTDecl =
            llvm::dyn_cast<FunctionTemplateDecl>(FD->getPrimaryTemplate());
        if (FTDecl) {
          auto* templateParms = FTDecl->getTemplateParameters();
          int numPacks = 0;
          for (size_t iParam = 0, nParams = templateParms->size();
               iParam < nParams; ++iParam) {
            if (templateParms->getParam(iParam)->isTemplateParameterPack())
              numPacks += 1;
            else
              numPacks = 0;
          }
          if (numPacks > 1) {
            name = simple_name;
          }
        }
      }
      if (FD->isOverloadedOperator())
        name = simple_name;
    }
    if (op_flag || N <= 1)
      callbuf << name;
  }
  if (ShouldCastFunction)
    callbuf << ")";

  callbuf << "(";
  for (unsigned i = 0U; i < N; ++i) {
    const ParmVarDecl* PVD = FD->getNonObjectParameter(i);
    QualType Ty = PVD->getType();
    QualType QT = Ty.getCanonicalType();
    std::string type_name;
    EReferenceType refType = kNotReference;
    bool isPointer = false;
    collect_type_info(FD, QT, typedefbuf, callbuf, type_name, refType,
                      isPointer, indent_level, true);

    if (i) {
      if (op_flag) {
        callbuf << ", ";
      } else {
        callbuf << ' '
                << clang::getOperatorSpelling(FD->getOverloadedOperator())
                << ' ';
      }
    }

    CXXRecordDecl* rtdecl = QT->getAsCXXRecordDecl();
    if (refType != kNotReference) {
      callbuf << "(" << type_name.c_str()
              << (refType == kLValueReference ? "&" : "&&") << ")*("
              << type_name.c_str() << "*)args[" << i << "]";
    } else if (isPointer) {
      callbuf << "*(" << type_name.c_str() << "**)args[" << i << "]";
    } else if (rtdecl && IsCopyConstructorDeleted(QT)) {
      // By-value construction; this may either copy or move, but there is no
      // information here in terms of intent. Thus, simply assume that the
      // intent is to move if there is no viable copy constructor (ie. if the
      // code would otherwise fail to even compile).

      // Move construction as needed for classes (note that this is
      // implicit). Emit `std::move`'s expansion directly rather than the
      // name: a cast to T&& is the definition of std::move for
      // non-reference T ([utility.swap]), and this avoids pulling
      // <utility> into the user's TU just to obtain the name. It also
      // sidesteps the `getSema().getStdNamespace()->lookup(...)` call,
      // which dereferences a nullptr when no `std::` has been parsed
      // yet in this interpreter's TU.
      callbuf << "static_cast<" << type_name.c_str() << "&&>(*("
              << type_name.c_str() << "*)args[" << i << "])";
    } else {
      // pointer falls back to non-pointer case; the argument preserves
      // the "pointerness" (i.e. doesn't reference the value).
      callbuf << "*(" << type_name.c_str() << "*)args[" << i << "]";
    }
  }
  callbuf << ")";
}

void make_narg_ctor_with_return(const FunctionDecl* FD, const unsigned N,
                                const std::string& class_name,
                                std::ostringstream& buf, int indent_level) {
  // Make a code string that follows this pattern:
  //
  // Array new if nary has been passed, and nargs is 0 (must be default ctor)
  // if (nary) {
  //    (*(ClassName**)ret) = (obj) ? new (*(ClassName**)ret) ClassName[nary] :
  //    new ClassName[nary];
  //   }
  // else {
  //    (*(ClassName**)ret) = (obj) ? new (*(ClassName**)ret) ClassName(args...)
  //    : new ClassName(args...);
  //   }
  {
    std::ostringstream typedefbuf;
    std::ostringstream callbuf;
    //
    //  Write the return value assignment part.
    //
    indent(callbuf, indent_level);
    const auto* CD = dyn_cast<CXXConstructorDecl>(FD);

    // Activate this block only if array new is possible
    // if (nary) {
    //    (*(ClassName**)ret) = (obj) ? new (*(ClassName**)ret) ClassName[nary]
    //    : new ClassName[nary];
    //   }
    // else {
    if (CD->isDefaultConstructor()) {
      callbuf << "if (nary > 1) {\n";
      indent(callbuf, indent_level);
      callbuf << "(*(" << class_name << "**)ret) = ";
      // Use ::new to construct in the arena: a class-scope operator new
      // (e.g. a custom allocator with no matching placement form) would
      // otherwise hide the global placement operator new.
      callbuf << "(is_arena) ? ::new (*(" << class_name << "**)ret) ";
      make_narg_ctor(FD, N, typedefbuf, callbuf, class_name, indent_level,
                     true);

      callbuf << ": new ";
      //
      //  Write the actual expression.
      //
      make_narg_ctor(FD, N, typedefbuf, callbuf, class_name, indent_level,
                     true);
      //
      //  End the new expression statement.
      //
      callbuf << ";\n";
      indent(callbuf, indent_level);
      callbuf << "}\n";
      callbuf << "else {\n";
    }

    // Standard branch:
    // (*(ClassName**)ret) = (obj) ? new (*(ClassName**)ret) ClassName(args...)
    // : new ClassName(args...);
    indent(callbuf, indent_level);
    callbuf << "(*(" << class_name << "**)ret) = ";
    // ::new for the same reason as in the array branch above.
    callbuf << "(is_arena) ? ::new (*(" << class_name << "**)ret) ";
    make_narg_ctor(FD, N, typedefbuf, callbuf, class_name, indent_level);

    callbuf << ": new ";
    //
    //  Write the actual expression.
    //
    make_narg_ctor(FD, N, typedefbuf, callbuf, class_name, indent_level);
    //
    //  End the new expression statement.
    //
    callbuf << ";\n";
    indent(callbuf, --indent_level);
    if (CD->isDefaultConstructor())
      callbuf << "}\n";
#if __has_feature(memory_sanitizer)
    // Outside the if/else so the array-new (nary > 1) and single-new
    // branches are both covered.
    indent(callbuf, indent_level);
    callbuf << "__msan_unpoison(*(void**)ret, sizeof(" << class_name
            << ") * (nary > 1 ? nary : 1));\n";
#endif

    //
    //  Output the whole new expression and return statement.
    //
    buf << typedefbuf.str() << callbuf.str();
  }
}

// A wrapper can only name a type whose spelling is reachable from file
// scope: the head of the sugared name and every record enclosing it must be
// public, and decltype/typeof sugar is spelled as its expression, whose
// names may only resolve in the declaring scope. Builtins and compound types
// keep the status quo.
bool isWrapperSpellable(QualType QT) {
  for (const clang::Type* T = QT.getTypePtr();;) {
    if (isa<DecltypeType, TypeOfExprType>(T))
      return false;
    if (isa<TypedefType, RecordType>(T))
      break;
    QualType Next = T->getLocallyUnqualifiedSingleStepDesugaredType();
    if (Next.getTypePtr() == T)
      break;
    T = Next.getTypePtr();
  }
  const NamedDecl* D = nullptr;
  if (const auto* TT = QT->getAs<TypedefType>())
    D = TT->getDecl();
  else if (const auto* RD = QT->getAsRecordDecl())
    D = RD;
  while (D) {
    if (D->getAccess() != AS_public && D->getAccess() != AS_none)
      return false;
    D = llvm::dyn_cast<NamedDecl>(D->getDeclContext());
  }
  return true;
}

// The type the wrapper spells for QT: the first reachable spelling when
// desugaring QT one step at a time, or QT unchanged when there is none. A
// typedef nested in a private helper class desugars to the type it names;
// a public typedef of a private class is reachable as written and stays,
// and its canonical type could not be spelled at all.
QualType getWrapperSpellableType(QualType QT) {
  const ASTContext& C = getASTContext();
  for (QualType T = QT;;) {
    if (isWrapperSpellable(T))
      return T;
    QualType Next = T.getSingleStepDesugaredType(C);
    if (Next == T)
      return QT;
    T = Next;
  }
}

void make_narg_call_with_return(compat::Interpreter& I, const FunctionDecl* FD,
                                const unsigned N, const std::string& class_name,
                                std::ostringstream& buf, int indent_level) {
  // Make a code string that follows this pattern:
  //
  // if (ret) {
  //    new (ret) (return_type) ((class_name*)obj)->func(args...);
  // }
  // else {
  //    (void)(((class_name*)obj)->func(args...));
  // }
  //
  if (const auto* CD = dyn_cast<CXXConstructorDecl>(FD)) {
    if (N <= 1 && llvm::isa<UsingShadowDecl>(FD)) {
      auto SpecMemKind = I.getCI()->getSema().getSpecialMember(CD);
      if ((N == 0 && SpecMemKind == CXXSpecialMemberKind::DefaultConstructor) ||
          (N == 1 && (SpecMemKind == CXXSpecialMemberKind::CopyConstructor ||
                      SpecMemKind == CXXSpecialMemberKind::MoveConstructor))) {
        // Using declarations cannot inject special members; do not call
        // them as such. This might happen by using `Base(Base&, int = 12)`,
        // which is fine to be called as `Derived d(someBase, 42)` but not
        // as copy constructor of `Derived`.
        return;
      }
    }
    make_narg_ctor_with_return(FD, N, class_name, buf, indent_level);
    return;
  }
  QualType QT = getWrapperSpellableType(FD->getReturnType());
  if (QT->isVoidType()) {
    std::ostringstream typedefbuf;
    std::ostringstream callbuf;
    indent(callbuf, indent_level);
    make_narg_call(FD, "void", N, typedefbuf, callbuf, class_name,
                   indent_level);
    callbuf << ";\n";
    indent(callbuf, indent_level);
    callbuf << "return;\n";
    buf << typedefbuf.str() << callbuf.str();
  } else {
    indent(buf, indent_level);

    std::string type_name;
    EReferenceType refType = kNotReference;
    bool isPointer = false;

    std::ostringstream typedefbuf;
    std::ostringstream callbuf;

    collect_type_info(FD, QT, typedefbuf, callbuf, type_name, refType,
                      isPointer, indent_level, false);

    buf << typedefbuf.str();

    buf << "if (ret) {\n";
    ++indent_level;
    {
      //
      //  Write the placement part of the placement new.
      //
      indent(callbuf, indent_level);
      // ::new so that a class-scope operator new cannot hide the global
      // placement form used to construct the return value in `ret`.
      callbuf << "::new (ret) ";
      //
      //  Write the TyRef part of the placement new.
      //
      callbuf << "(" << type_name.c_str();
      if (refType != kNotReference) {
        callbuf << "*) (&";
        type_name += "&";
      } else if (isPointer) {
        callbuf << "*) (";
        type_name += "*";
      } else {
        callbuf << ") (";
      }
      //
      //  Write the actual function call.
      //
      make_narg_call(FD, type_name, N, typedefbuf, callbuf, class_name,
                     indent_level);
      //
      //  End the placement new.
      //
      callbuf << ");\n";
#if __has_feature(memory_sanitizer)
      indent(callbuf, indent_level);
      callbuf << "__msan_unpoison(ret, sizeof(" << type_name << "));\n";
#endif
      indent(callbuf, indent_level);
      callbuf << "return;\n";
      //
      //  Output the whole placement new expression and return statement.
      //
      buf << typedefbuf.str() << callbuf.str();
    }
    --indent_level;
    indent(buf, indent_level);
    buf << "}\n";
    indent(buf, indent_level);
    buf << "else {\n";
    ++indent_level;
    {
      std::ostringstream typedefbuf;
      std::ostringstream callbuf;
      indent(callbuf, indent_level);
      callbuf << "(void)(";
      make_narg_call(FD, type_name, N, typedefbuf, callbuf, class_name,
                     indent_level);
      callbuf << ");\n";
      indent(callbuf, indent_level);
      callbuf << "return;\n";
      buf << typedefbuf.str() << callbuf.str();
    }
    --indent_level;
    indent(buf, indent_level);
    buf << "}\n";
  }
}

int get_wrapper_code(compat::Interpreter& I, const FunctionDecl* FD,
                     std::string& wrapper_name, std::string& wrapper) {
  assert(FD && "generate_wrapper called without a function decl!");
  ASTContext& Context = FD->getASTContext();
  //
  //  Get the class or namespace name.
  //
  std::string class_name;
  const clang::DeclContext* DC = get_non_transparent_decl_context(FD);
  GetDeclName(cast<Decl>(DC), Context, class_name);
  //
  //  Check to make sure that we can
  //  instantiate and codegen this function.
  //
  bool needInstantiation = false;
  const FunctionDecl* Definition = 0;
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (!FD->isDefined(Definition)) {
    FunctionDecl::TemplatedKind TK = FD->getTemplatedKind();
    switch (TK) {
    case FunctionDecl::TK_NonTemplate: {
      // Ordinary function, not a template specialization.
      // Note: This might be ok, the body might be defined
      //       in a library, and all we have seen is the
      //       header file.
      // llvm::errs() << "TClingCallFunc::make_wrapper" << ":" <<
      //      "Cannot make wrapper for a function which is "
      //      "declared but not defined!";
      // return 0;
    } break;
    case FunctionDecl::TK_FunctionTemplate: {
      // This decl is actually a function template,
      // not a function at all.
      llvm::errs() << "TClingCallFunc::make_wrapper"
                   << ":"
                   << "Cannot make wrapper for a function template!";
      return 0;
    } break;
    case FunctionDecl::TK_MemberSpecialization: {
      // This function is the result of instantiating an ordinary
      // member function of a class template, or of instantiating
      // an ordinary member function of a class member of a class
      // template, or of specializing a member function template
      // of a class template, or of specializing a member function
      // template of a class member of a class template.
      if (!FD->isTemplateInstantiation()) {
        // We are either TSK_Undeclared or
        // TSK_ExplicitSpecialization.
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        // llvm::errs() << "TClingCallFunc::make_wrapper" << ":" <<
        //      "Cannot make wrapper for a function template "
        //      "explicit specialization which is declared "
        //      "but not defined!";
        // return 0;
        break;
      }
      const FunctionDecl* Pattern = FD->getTemplateInstantiationPattern();
      if (!Pattern) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a member function "
                        "instantiation with no pattern!";
        return 0;
      }
      FunctionDecl::TemplatedKind PTK = Pattern->getTemplatedKind();
      TemplateSpecializationKind PTSK =
          Pattern->getTemplateSpecializationKind();
      if (
          // The pattern is an ordinary member function.
          (PTK == FunctionDecl::TK_NonTemplate) ||
          // The pattern is an explicit specialization, and
          // so is not a template.
          ((PTK != FunctionDecl::TK_FunctionTemplate) &&
           ((PTSK == TSK_Undeclared) ||
            (PTSK == TSK_ExplicitSpecialization)))) {
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        break;
      } else if (!Pattern->hasBody()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a member function "
                        "instantiation with no body!";
        return 0;
      }
      if (FD->isImplicitlyInstantiable()) {
        needInstantiation = true;
      }
    } break;
    case FunctionDecl::TK_FunctionTemplateSpecialization: {
      // This function is the result of instantiating a function
      // template or possibly an explicit specialization of a
      // function template.  Could be a namespace DRef function or a
      // member function.
      if (!FD->isTemplateInstantiation()) {
        // We are either TSK_Undeclared or
        // TSK_ExplicitSpecialization.
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        // llvm::errs() << "TClingCallFunc::make_wrapper" << ":" <<
        //      "Cannot make wrapper for a function template "
        //      "explicit specialization which is declared "
        //      "but not defined!";
        // return 0;
        break;
      }
      const FunctionDecl* Pattern = FD->getTemplateInstantiationPattern();
      if (!Pattern) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a function template"
                        "instantiation with no pattern!";
        return 0;
      }
      FunctionDecl::TemplatedKind PTK = Pattern->getTemplatedKind();
      TemplateSpecializationKind PTSK =
          Pattern->getTemplateSpecializationKind();
      if (
          // The pattern is an ordinary member function.
          (PTK == FunctionDecl::TK_NonTemplate) ||
          // The pattern is an explicit specialization, and
          // so is not a template.
          ((PTK != FunctionDecl::TK_FunctionTemplate) &&
           ((PTSK == TSK_Undeclared) ||
            (PTSK == TSK_ExplicitSpecialization)))) {
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        break;
      }
      if (!GetFunctionAddress(FD)) {
        if (!Pattern->hasBody()) {
          llvm::errs() << "TClingCallFunc::make_wrapper"
                       << ":"
                       << "Cannot make wrapper for a function template "
                       << "instantiation with no body!";
          return 0;
        }
        if (FD->isImplicitlyInstantiable()) {
          needInstantiation = true;
        }
      }
    } break;
    case FunctionDecl::TK_DependentFunctionTemplateSpecialization: {
      // This function is the result of instantiating or
      // specializing a  member function of a class template,
      // or a member function of a class member of a class template,
      // or a member function template of a class template, or a
      // member function template of a class member of a class
      // template where at least some part of the function is
      // dependent on a template argument.
      if (!FD->isTemplateInstantiation()) {
        // We are either TSK_Undeclared or
        // TSK_ExplicitSpecialization.
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        // llvm::errs() << "TClingCallFunc::make_wrapper" << ":" <<
        //      "Cannot make wrapper for a dependent function "
        //      "template explicit specialization which is declared "
        //      "but not defined!";
        // return 0;
        break;
      }
      const FunctionDecl* Pattern = FD->getTemplateInstantiationPattern();
      if (!Pattern) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a dependent function template"
                        "instantiation with no pattern!";
        return 0;
      }
      FunctionDecl::TemplatedKind PTK = Pattern->getTemplatedKind();
      TemplateSpecializationKind PTSK =
          Pattern->getTemplateSpecializationKind();
      if (
          // The pattern is an ordinary member function.
          (PTK == FunctionDecl::TK_NonTemplate) ||
          // The pattern is an explicit specialization, and
          // so is not a template.
          ((PTK != FunctionDecl::TK_FunctionTemplate) &&
           ((PTSK == TSK_Undeclared) ||
            (PTSK == TSK_ExplicitSpecialization)))) {
        // Note: This might be ok, the body might be defined
        //       in a library, and all we have seen is the
        //       header file.
        break;
      }
      if (!Pattern->hasBody()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a dependent function template"
                        "instantiation with no body!";
        return 0;
      }
      if (FD->isImplicitlyInstantiable()) {
        needInstantiation = true;
      }
    } break;
    default: {
      // Will only happen if clang implementation changes.
      // Protect ourselves in case that happens.
      llvm::errs() << "TClingCallFunc::make_wrapper"
                   << ":"
                   << "Unhandled template kind!";
      return 0;
    } break;
    }
    // We do not set needInstantiation to true in these cases:
    //
    // isInvalidDecl()
    // TSK_Undeclared
    // TSK_ExplicitInstantiationDefinition
    // TSK_ExplicitSpecialization && !getClassScopeSpecializationPattern()
    // TSK_ExplicitInstantiationDeclaration &&
    //    getTemplateInstantiationPattern() &&
    //    PatternDecl->hasBody() &&
    //    !PatternDecl->isInlined()
    //
    // Set it true in these cases:
    //
    // TSK_ImplicitInstantiation
    // TSK_ExplicitInstantiationDeclaration && (!getPatternDecl() ||
    //    !PatternDecl->hasBody() || PatternDecl->isInlined())
    //
  }
  if (needInstantiation) {
    clang::FunctionDecl* FDmod = const_cast<clang::FunctionDecl*>(FD);
    InstantiateFunctionDefinition(FDmod);

    if (!FD->isDefined(Definition)) {
      llvm::errs() << "TClingCallFunc::make_wrapper"
                   << ":"
                   << "Failed to force template instantiation!";
      return 0;
    }
  }
  if (Definition) {
    FunctionDecl::TemplatedKind TK = Definition->getTemplatedKind();
    switch (TK) {
    case FunctionDecl::TK_NonTemplate: {
      // Ordinary function, not a template specialization.
      if (Definition->isDeleted()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a deleted function!";
        return 0;
      } else if (Definition->isLateTemplateParsed()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a late template parsed "
                        "function!";
        return 0;
      }
      // else if (Definition->isDefaulted()) {
      //   // Might not have a body, but we can still use it.
      //}
      // else {
      //   // Has a body.
      //}
    } break;
    case FunctionDecl::TK_FunctionTemplate: {
      // This decl is actually a function template,
      // not a function at all.
      llvm::errs() << "TClingCallFunc::make_wrapper"
                   << ":"
                   << "Cannot make wrapper for a function template!";
      return 0;
    } break;
    case FunctionDecl::TK_MemberSpecialization: {
      // This function is the result of instantiating an ordinary
      // member function of a class template or of a member class
      // of a class template.
      if (Definition->isDeleted()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a deleted member function "
                        "of a specialization!";
        return 0;
      } else if (Definition->isLateTemplateParsed()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a late template parsed "
                        "member function of a specialization!";
        return 0;
      }
      // else if (Definition->isDefaulted()) {
      //   // Might not have a body, but we can still use it.
      //}
      // else {
      //   // Has a body.
      //}
    } break;
    case FunctionDecl::TK_FunctionTemplateSpecialization: {
      // This function is the result of instantiating a function
      // template or possibly an explicit specialization of a
      // function template.  Could be a namespace DRef function or a
      // member function.
      if (Definition->isDeleted()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a deleted function "
                        "template specialization!";
        return 0;
      } else if (Definition->isLateTemplateParsed()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a late template parsed "
                        "function template specialization!";
        return 0;
      }
      // else if (Definition->isDefaulted()) {
      //   // Might not have a body, but we can still use it.
      //}
      // else {
      //   // Has a body.
      //}
    } break;
    case FunctionDecl::TK_DependentFunctionTemplateSpecialization: {
      // This function is the result of instantiating or
      // specializing a  member function of a class template,
      // or a member function of a class member of a class template,
      // or a member function template of a class template, or a
      // member function template of a class member of a class
      // template where at least some part of the function is
      // dependent on a template argument.
      if (Definition->isDeleted()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a deleted dependent function "
                        "template specialization!";
        return 0;
      } else if (Definition->isLateTemplateParsed()) {
        llvm::errs() << "TClingCallFunc::make_wrapper"
                     << ":"
                     << "Cannot make wrapper for a late template parsed "
                        "dependent function template specialization!";
        return 0;
      }
      // else if (Definition->isDefaulted()) {
      //   // Might not have a body, but we can still use it.
      //}
      // else {
      //   // Has a body.
      //}
    } break;
    default: {
      // Will only happen if clang implementation changes.
      // Protect ourselves in case that happens.
      llvm::errs() << "TClingCallFunc::make_wrapper"
                   << ":"
                   << "Unhandled template kind!";
      return 0;
    } break;
    }
  }
  // A C++23 explicit object parameter is bound via the `obj->` receiver of the
  // emitted member call, not from the args[] array, so it is excluded from the
  // wrapper's argument arity (see make_narg_call).
  unsigned min_args = FD->getMinRequiredExplicitArguments();
  unsigned num_params = FD->getNumNonObjectParams();
  //
  //  Make the wrapper name.
  //
  {
    std::ostringstream buf;
    buf << "__jc";
    // const auto* ND = dyn_cast<NamedDecl>(FD);
    // std::string mn;
    // fInterp->maybeMangleDeclName(ND, mn);
    // buf << '_' << mn;
    buf << '_' << gWrapperSerial++;
    wrapper_name = buf.str();
  }
  //
  //  Write the wrapper code.
  // FIXME: this should be synthesized into the AST!
  //
  int indent_level = 0;
  std::ostringstream buf;
  buf << "#pragma clang diagnostic push\n"
         "#pragma clang diagnostic ignored \"-Wformat-security\"\n";
#if __has_feature(memory_sanitizer)
  // Declared (not #include'd) so the wrapper compiles with no need
  // for sanitizer headers in the JIT search path.
  buf << "extern \"C\" void __msan_unpoison(const volatile void*, "
         "unsigned long);\n";
#endif
  buf << "__attribute__((used)) "
         "__attribute__((annotate(\"__cling__ptrcheck(off)\")))\n"
         "extern \"C\" void ";
  buf << wrapper_name;
  if (Cpp::IsConstructor(wrap<ConstFuncRef>(FD))) {
    buf << "(void* ret, unsigned long nary, unsigned long nargs, void** args, "
           "void* is_arena)\n"
           "{\n";
  } else
    buf << "(void* obj, unsigned long nargs, void** args, void* ret)\n"
           "{\n";

  ++indent_level;
  if (min_args == num_params) {
    // No parameters with defaults.
    make_narg_call_with_return(I, FD, num_params, class_name, buf,
                               indent_level);
  } else {
    // We need one function call clause compiled for every
    // possible number of arguments per call.
    for (unsigned N = min_args; N <= num_params; ++N) {
      indent(buf, indent_level);
      buf << "if (nargs == " << N << ") {\n";
      ++indent_level;
      make_narg_call_with_return(I, FD, N, class_name, buf, indent_level);
      --indent_level;
      indent(buf, indent_level);
      buf << "}\n";
    }
  }
  --indent_level;
  buf << "}\n"
         "#pragma clang diagnostic pop";
  wrapper = buf.str();
  return 1;
}

JitCall::GenericCall make_wrapper(compat::Interpreter& I,
                                  const FunctionDecl* FD,
                                  bool relaxAccessControl = false) {
  auto& WrapperStore = getInterpInfo(&I).WrapperStore;

  auto R = WrapperStore.find(FD);
  if (R != WrapperStore.end())
    return (JitCall::GenericCall)R->second;

  std::string wrapper_name;
  std::string wrapper_code;

  if (get_wrapper_code(I, FD, wrapper_name, wrapper_code) == 0)
    return 0;

  // Log the wrapper source for the crash reproducer.
  if (auto* TI = CppInterOp::Tracing::TheTraceInfo) {
    std::string FuncName;
    llvm::raw_string_ostream FNS(FuncName);
    FD->getNameForDiagnostic(FNS, FD->getASTContext().getPrintingPolicy(),
                             /*Qualified=*/true);
    TI->appendToLog("  // === Wrapper for " + FuncName + " ===");
    // Emit each line of the wrapper source as a comment.
    llvm::StringRef WC(wrapper_code);
    while (!WC.empty()) {
      auto [Line, Rest] = WC.split('\n');
      if (!Line.empty())
        TI->appendToLog(("  // " + Line).str());
      WC = Rest;
    }
    TI->appendToLog("  // === End wrapper ===");
  }

  //
  //   Compile the wrapper code.
  //
  // Access control must be off, matching cppyy-backend's TClingCallFunc: the
  // callee was already selected (and public-filtered) by the caller, and
  // compiling the call may lazily instantiate template bodies that are only
  // valid with checks relaxed (e.g. a member template accessing a private
  // member of another specialization of its own class template). This
  // subsumes the narrower relaxAccessControl escape hatch for using-shadows.
  void* wrapper = compile_wrapper(I, wrapper_name, wrapper_code,
                                  /*withAccessControl=*/false);
  if (wrapper) {
    WrapperStore.insert(std::make_pair(FD, wrapper));
  } else {
    llvm::errs() << "TClingCallFunc::make_wrapper"
                 << ":"
                 << "Failed to compile\n"
                 << "==== SOURCE BEGIN ====\n"
                 << wrapper_code << "\n"
                 << "==== SOURCE END ====\n";
  }
  LLVM_DEBUG(dbgs() << "Compiled '" << (wrapper ? "" : "un")
                    << "successfully:\n"
                    << wrapper_code << "'\n");
  return (JitCall::GenericCall)wrapper;
}

// FIXME: Sink in the code duplication from get_wrapper_code.
static std::string PrepareStructorWrapper(const Decl* D,
                                          const char* wrapper_prefix,
                                          std::string& class_name) {
  ASTContext& Context = D->getASTContext();
  GetDeclName(D, Context, class_name);

  //
  //  Make the wrapper name.
  //
  std::string wrapper_name;
  {
    std::ostringstream buf;
    buf << wrapper_prefix;
    // const auto* ND = dyn_cast<NamedDecl>(FD);
    // string mn;
    // fInterp->maybeMangleDeclName(ND, mn);
    // buf << '_dtor_' << mn;
    buf << '_' << gWrapperSerial++;
    wrapper_name = buf.str();
  }

  return wrapper_name;
}

static JitCall::DestructorCall make_dtor_wrapper(compat::Interpreter& interp,
                                                 const Decl* D) {
  // Make a code string that follows this pattern:
  //
  // void
  // unique_wrapper_ddd(void* obj, unsigned long nary, int withFree)
  // {
  //    if (withFree) {
  //       if (!nary) {
  //          delete (ClassName*) obj;
  //       }
  //       else {
  //          delete[] (ClassName*) obj;
  //       }
  //    }
  //    else {
  //       typedef ClassName DtorName;
  //       if (!nary) {
  //          ((ClassName*)obj)->~DtorName();
  //       }
  //       else {
  //          for (unsigned long i = nary - 1; i > -1; --i) {
  //             (((ClassName*)obj)+i)->~DtorName();
  //          }
  //       }
  //    }
  // }
  //
  //--

  auto& DtorWrapperStore = getInterpInfo(&interp).DtorWrapperStore;

  auto I = DtorWrapperStore.find(D);
  if (I != DtorWrapperStore.end())
    return (JitCall::DestructorCall)I->second;

  //
  //  Make the wrapper name.
  //
  std::string class_name;
  std::string wrapper_name = PrepareStructorWrapper(D, "__dtor", class_name);
  //
  //  Write the wrapper code.
  //
  int indent_level = 0;
  std::ostringstream buf;
#if CPPINTEROP_ASAN_BUILD
  // ASan-only: the ORC JIT's resolution of the delete-expression below
  // does not always route through libasan's operator-delete interposer
  // (observed for classes with an out-of-line destructor), leaving the
  // matching operator-new allocation live in LSan's shadow after the
  // real free. Call __lsan_ignore_object on the object first so LSan
  // treats the allocation as intentional. Real user-side leaks never
  // reach this wrapper and stay fully visible. Exercised by
  // FunctionReflection_GetFunctionCallWrapper in the unit tests;
  // removing this block makes that test report a leak under LSan CI.
  buf << "extern \"C\" void __lsan_ignore_object(const void*);\n";
#endif
  buf << "__attribute__((used)) ";
  buf << "extern \"C\" void ";
  buf << wrapper_name;
  buf << "(void* obj, unsigned long nary, int withFree)\n";
  buf << "{\n";
  //    if (withFree) {
  //       __lsan_ignore_object(obj);          // ASan builds only
  //       if (!nary) {
  //          delete (ClassName*) obj;
  //       }
  //       else {
  //          delete[] (ClassName*) obj;
  //       }
  //    }
  ++indent_level;
  indent(buf, indent_level);
  buf << "if (withFree) {\n";
  ++indent_level;
#if CPPINTEROP_ASAN_BUILD
  indent(buf, indent_level);
  buf << "__lsan_ignore_object(obj);\n";
#endif
  indent(buf, indent_level);
  buf << "if (!nary) {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "delete (" << class_name << "*) obj;\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  indent(buf, indent_level);
  buf << "else {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "delete[] (" << class_name << "*) obj;\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  //    else {
  //       typedef ClassName Nm;
  //       if (!nary) {
  //          ((Nm*)obj)->~Nm();
  //       }
  //       else {
  //          for (unsigned long i = nary - 1; i > -1; --i) {
  //             (((Nm*)obj)+i)->~Nm();
  //          }
  //       }
  //    }
  indent(buf, indent_level);
  buf << "else {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "typedef " << class_name << " Nm;\n";
  buf << "if (!nary) {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "((Nm*)obj)->~Nm();\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  indent(buf, indent_level);
  buf << "else {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "do {\n";
  ++indent_level;
  indent(buf, indent_level);
  buf << "(((Nm*)obj)+(--nary))->~Nm();\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "} while (nary);\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  --indent_level;
  indent(buf, indent_level);
  buf << "}\n";
  // End wrapper.
  --indent_level;
  buf << "}\n";
  // Done.
  std::string wrapper(buf.str());
  // fprintf(stderr, "%s\n", wrapper.c_str());
  //
  //   Compile the wrapper code.
  //
  void* F = compile_wrapper(interp, wrapper_name, wrapper,
                            /*withAccessControl=*/false);
  if (F) {
    DtorWrapperStore.insert(std::make_pair(D, F));
  } else {
    llvm::errs() << "make_dtor_wrapper"
                 << "Failed to compile\n"
                 << "==== SOURCE BEGIN ====\n"
                 << wrapper << "\n  ==== SOURCE END ====";
  }
  LLVM_DEBUG(dbgs() << "Compiled '" << (F ? "" : "un") << "successfully:\n"
                    << wrapper << "'\n");
  return (JitCall::DestructorCall)F;
}
#undef DEBUG_TYPE
} // namespace
  // End of JitCall Helper Functions

CPPINTEROP_API JitCall MakeFunctionCallable(InterpRef I, ConstFuncRef func) {
  INTEROP_TRACE(I, func);
  const auto* InputD = unwrap<clang::Decl>(func);
  if (!InputD)
    return INTEROP_RETURN(JitCall{});

  // If the caller passed a using-shadow, unwrap to the target function but
  // remember the fact: the generated wrapper still references the target's
  // original (e.g. protected) name, so it needs access control relaxed.
  const bool isUsingShadow = isa<UsingShadowDecl>(InputD);
  const auto* D = UnwrapUsingShadowToFunction(InputD);

  auto* interp = unwrap<compat::Interpreter>(I);

  // FIXME: Unify with make_wrapper.
  if (const auto* Dtor = dyn_cast<CXXDestructorDecl>(D)) {
    if (auto Wrapper = make_dtor_wrapper(*interp, Dtor->getParent()))
      return INTEROP_RETURN(
          JitCall(JitCall::kDestructorCall, Wrapper, wrap<ConstFuncRef>(Dtor)));
    // FIXME: else error we failed to compile the wrapper.
    return INTEROP_RETURN(JitCall{});
  }

  if (const auto* Ctor = dyn_cast<CXXConstructorDecl>(D)) {
    if (auto Wrapper =
            make_wrapper(*interp, cast<FunctionDecl>(D), isUsingShadow))
      return INTEROP_RETURN(JitCall(JitCall::kConstructorCall, Wrapper,
                                    wrap<ConstFuncRef>(Ctor)));
    // FIXME: else error we failed to compile the wrapper.
    return INTEROP_RETURN(JitCall{});
  }

  if (auto Wrapper =
          make_wrapper(*interp, cast<FunctionDecl>(D), isUsingShadow)) {
    return INTEROP_RETURN(JitCall(JitCall::kGenericCall, Wrapper,
                                  wrap<ConstFuncRef>(cast<FunctionDecl>(D))));
  }
  // FIXME: else error we failed to compile the wrapper.
  return INTEROP_RETURN(JitCall{});
}

CPPINTEROP_API JitCall MakeFunctionCallable(ConstFuncRef func) {
  INTEROP_TRACE(func);
  return INTEROP_RETURN(MakeFunctionCallable(&getInterp(), func));
}

namespace {
#if !defined(CPPINTEROP_USE_CLING) && !defined(EMSCRIPTEN)
bool DefineAbsoluteSymbol(compat::Interpreter& I, const char* unmangled_name,
                          uint64_t address) {
  using namespace llvm;
  using namespace llvm::orc;

  llvm::orc::LLJIT& Jit = *compat::getExecutionEngine(I);
  JITDylib& DyLib = *Jit.getProcessSymbolsJITDylib().get();

  // mangleAndIntern applies the target DataLayout's symbol prefix
  // (leading `_` on Mach-O, no-op on ELF) so the registered key
  // matches what the JIT computes when it lowers an IR symbol
  // reference for lookup. Plain ES.intern() bypasses the prefix and
  // silently breaks lookup on Mach-O.
  llvm::orc::SymbolMap InjectedSymbols{
      {Jit.mangleAndIntern(unmangled_name),
       ExecutorSymbolDef(ExecutorAddr(address), JITSymbolFlags::Exported)}};

  if (Error Err = DyLib.define(absoluteSymbols(InjectedSymbols))) {
    logAllUnhandledErrors(std::move(Err), errs(),
                          "DefineAbsoluteSymbol error: ");
    return true;
  }
  return false;
}
#endif

static std::string MakeResourcesPath() {
#ifdef CPPINTEROP_CLANG_RESOURCE_DIR
  // Recorded at configure time from the clang this library links against;
  // the LLVM_BINARY_DIR derivation below misses whenever clang's headers
  // are installed under a different prefix than LLVM's libraries.
  if (sys::fs::is_directory(CPPINTEROP_CLANG_RESOURCE_DIR))
    return CPPINTEROP_CLANG_RESOURCE_DIR;
#endif
  StringRef Dir;
#ifdef LLVM_BINARY_DIR
  Dir = LLVM_BINARY_DIR;
#else
  // Dir is bin/ or lib/, depending on where BinaryPath is.
  void* MainAddr = (void*)(intptr_t)GetExecutablePath;
  std::string BinaryPath = GetExecutablePath(/*Argv0=*/nullptr, MainAddr);

  // build/tools/clang/unittests/Interpreter/Executable -> build/
  StringRef Dir = sys::path::parent_path(BinaryPath);

  Dir = sys::path::parent_path(Dir);
  Dir = sys::path::parent_path(Dir);
  Dir = sys::path::parent_path(Dir);
  Dir = sys::path::parent_path(Dir);
  // Dir = sys::path::parent_path(Dir);
#endif // LLVM_BINARY_DIR
  llvm::SmallString<128> P(Dir);
  llvm::sys::path::append(P, CLANG_INSTALL_LIBDIR_BASENAME, "clang",
                          CLANG_VERSION_MAJOR_STRING);
  return std::string(P.str());
}

void AddLibrarySearchPaths(const std::string& ResourceDir,
                           compat::Interpreter* I) {
  // the resource-dir can be of the form
  // /prefix/lib/clang/XX or /prefix/lib/llvm-XX/lib/clang/XX
  // where XX represents version
  // the corresponing path we want to add are
  // /prefix/lib/clang/XX/lib, /prefix/lib/, and
  // /prefix/lib/llvm-XX/lib/clang/XX/lib, /prefix/lib/llvm-XX/lib/,
  // /prefix/lib/
  std::string path1 = ResourceDir + "/lib";
  I->getDynamicLibraryManager()->addSearchPath(path1, false, false);
  size_t pos = ResourceDir.rfind("/llvm-");
  if (pos != std::string::npos) {
    I->getDynamicLibraryManager()->addSearchPath(ResourceDir.substr(0, pos),
                                                 false, false);
  }
  pos = ResourceDir.rfind("/clang");
  if (pos != std::string::npos) {
    I->getDynamicLibraryManager()->addSearchPath(ResourceDir.substr(0, pos),
                                                 false, false);
  }
}
std::string ExtractArgument(const std::vector<const char*>& Args,
                            const std::string& Arg) {
  size_t I = 0;
  for (auto i = Args.begin(); i != Args.end(); i++)
    if ((++I < Args.size()) && (*i == Arg))
      return *(++i);
  return "";
}
} // namespace

///\returns 0 on success.
static bool exec(const char* cmd, std::vector<std::string>& outputs) {
#define DEBUG_TYPE "exec"

  std::array<char, 256> buffer;
  struct file_deleter {
    void operator()(FILE* fp) { pclose(fp); }
  };
  std::unique_ptr<FILE, file_deleter> pipe{popen(cmd, "r")};
  LLVM_DEBUG(dbgs() << "Executing command '" << cmd << "'\n");

  if (!pipe) {
    LLVM_DEBUG(dbgs() << "Execute failed!\n");
    perror("exec: ");
    return false;
  }

  LLVM_DEBUG(dbgs() << "Execute returned:\n");
  while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe.get())) {
    LLVM_DEBUG(dbgs() << buffer.data());
    llvm::StringRef trimmed = buffer.data();
    outputs.push_back(trimmed.trim().str());
  }

#undef DEBUG_TYPE

  return true;
}

InterpRef CreateInterpreter(const std::vector<const char*>& Args /*={}*/,
                            const std::vector<const char*>& GpuArgs /*={}*/) {
  INTEROP_TRACE(Args, GpuArgs);
  // cling keeps the raw argv pointers for its whole lifetime (e.g. in
  // CompilerOptions::Remaining), so the strings must outlive it: keep owned
  // copies and move them into the interpreter's InterpreterInfo entry.
  std::vector<std::string> ArgvStorage;
  ArgvStorage.push_back(sys::fs::getMainExecutable(nullptr, nullptr));
  // Arguments compiled in at configure time, e.g. a packager recording the
  // toolchain header paths the in-process clang cannot probe for. They
  // precede the embedder's arguments so they act as defaults: conflicts in
  // the clang invocation are resolved later-wins, and the embedder's
  // -resource-dir stays ahead of the baked one (ExtractArgument below).
  // CPPINTEROP_EXTRA_INTERPRETER_ARGS from the environment follows both.
  std::vector<const char*> AllArgs;
#ifdef CPPINTEROP_BAKED_INTERPRETER_ARGS
  // Storage for the split arguments; must outlive the pointers in AllArgs.
  SmallVector<StringRef, 8> BakedParts;
  StringRef(CPPINTEROP_BAKED_INTERPRETER_ARGS)
      .split(BakedParts, ' ', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  std::vector<std::string> BakedStorage(BakedParts.begin(), BakedParts.end());
  for (const std::string& Arg : BakedStorage)
    AllArgs.push_back(Arg.c_str());
#endif
  AllArgs.insert(AllArgs.end(), Args.begin(), Args.end());
  // In some systems, CppInterOp cannot manually detect the correct resource.
  // Then the -resource-dir passed by the user is assumed to be the correct
  // location. Prioritising it over detecting it within CppInterOp. Extracting
  // the resource-dir from the arguments is required because we set the
  // necessary library search location explicitly below. Because by default,
  // linker flags are ignored in repl (issue #748)
  // The embedder's -resource-dir wins over any baked one.
  std::string ResourceDir = ExtractArgument(Args, "-resource-dir");
  if (ResourceDir.empty())
    ResourceDir = ExtractArgument(AllArgs, "-resource-dir");
  if (ResourceDir.empty())
    ResourceDir = MakeResourcesPath();
  llvm::Triple T(llvm::sys::getProcessTriple());
  if ((!sys::fs::is_directory(ResourceDir)) &&
      (T.isOSDarwin() || T.isOSLinux()))
    ResourceDir = DetectResourceDir();

  if (!ResourceDir.empty()) {
    ArgvStorage.push_back("-resource-dir");
    ArgvStorage.push_back(ResourceDir);
  }
  ArgvStorage.push_back("-std=c++14");
#ifdef _WIN32
  // FIXME : Workaround Sema::PushDeclContext assert on windows
  ArgvStorage.push_back("-fno-delayed-template-parsing");
#endif
#if __has_feature(memory_sanitizer)
  // Match the host stdlib (msan setup is libc++ end to end; the
  // in-process clang otherwise defaults to libstdc++ on Linux and
  // JIT'd `std::__cxx11::*` won't resolve against the host's
  // `std::__1::*`). User Args appended below can override.
  ArgvStorage.push_back("-stdlib=libc++");
  // -stdlib=libc++ alone misses <install>/include/c++/v1: in-process
  // clang derives Driver::Dir from /proc/self/exe (= host binary),
  // not argv[0], so the force-include of `<new>` SIGSEGVs in
  // GenModule. Derive the include from -resource-dir, which IS the
  // cell. Gating on memory_sanitizer (not _LIBCPP_VERSION) keeps
  // this away from generic libc++ builds where the cell-derived
  // path may not be the libc++ the host actually uses.
  if (!ResourceDir.empty()) {
    SmallString<256> P(ResourceDir);
    sys::path::remove_filename(P);
    sys::path::remove_filename(P);
    sys::path::remove_filename(P);
    sys::path::append(P, "include", "c++", "v1");
    if (sys::fs::is_directory(P)) {
      ArgvStorage.push_back("-cxx-isystem");
      ArgvStorage.push_back(P.str().str());
    }
  }
#endif
  ArgvStorage.insert(ArgvStorage.end(), AllArgs.begin(), AllArgs.end());
  // To keep the Interpreter creation interface between cling and clang-repl
  // to some extent compatible we should put Args and GpuArgs together. On the
  // receiving end we should check for -xcuda to know.
  if (!GpuArgs.empty()) {
    llvm::StringRef Arg0 = GpuArgs[0];
    Arg0 = Arg0.trim().ltrim('-');
    if (Arg0 != "cuda") {
      llvm::errs() << "[CreateInterpreter]: Make sure --cuda is passed as the"
                   << " first argument of the GpuArgs\n";
      return INTEROP_RETURN(nullptr);
    }
  }
  ArgvStorage.insert(ArgvStorage.end(), GpuArgs.begin(), GpuArgs.end());

  // Process externally passed arguments if present.
  auto EnvOpt = llvm::sys::Process::GetEnv("CPPINTEROP_EXTRA_INTERPRETER_ARGS");
  if (EnvOpt) {
    StringRef Env(*EnvOpt);
    while (!Env.empty()) {
      StringRef Arg;
      std::tie(Arg, Env) = Env.split(' ');
      ArgvStorage.push_back(Arg.str());
    }
  }

  std::vector<const char*> ClingArgv;
  ClingArgv.reserve(ArgvStorage.size());
  for (const std::string& Arg : ArgvStorage)
    ClingArgv.push_back(Arg.c_str());

  // Figure out the right SDK path for MacOS. Mirrors the clang driver's
  // resolution (Darwin::AddDeploymentTarget): try an explicit -isysroot,
  // else a valid SDKROOT. Only when neither is usable fall back to
  // `xcrun --show-sdk-path` (same query xcrun performs to set SDKROOT)
  // This way a packaged (pip/conda) interpreter finds the active
  // with no env config, relocatably across Xcode updates.
  std::string MacOSSDK;
  if (T.isOSDarwin()) {
    const bool HasSysroot = llvm::any_of(ClingArgv, [](const char* A) {
      return llvm::StringRef(A) == "-isysroot";
    });
    auto SDKRootEnv = llvm::sys::Process::GetEnv("SDKROOT");
    const bool ValidSDKRoot = SDKRootEnv &&
                              llvm::sys::path::is_absolute(*SDKRootEnv) &&
                              llvm::sys::fs::exists(*SDKRootEnv) &&
                              llvm::StringRef(*SDKRootEnv) != "/";
    if (!HasSysroot && !ValidSDKRoot) {
      std::vector<std::string> Out;
      if (exec("xcrun --sdk macosx --show-sdk-path", Out) && !Out.empty())
        MacOSSDK = Out.back();
      if (!MacOSSDK.empty() && llvm::sys::fs::is_directory(MacOSSDK)) {
        ClingArgv.push_back("-isysroot");
        ClingArgv.push_back(MacOSSDK.c_str());
      }
    }
  }

  // Force global process initialization.
  (void)GetInterpreters();

#ifdef CPPINTEROP_USE_CLING
  auto I = new compat::Interpreter(ClingArgv.size(), &ClingArgv[0]);
#else
  auto Interp =
      compat::Interpreter::create(static_cast<int>(ClingArgv.size()),
                                  ClingArgv.data(), nullptr, {}, nullptr, true);
  if (!Interp)
    return INTEROP_RETURN(nullptr);
  auto* I = Interp.release();
#endif

  // Honor -mllvm.
  //
  // FIXME: Remove this, one day.
  // This should happen AFTER plugins have been loaded!
  const CompilerInstance* Clang = I->getCI();
  if (!Clang->getFrontendOpts().LLVMArgs.empty()) {
    unsigned NumArgs = Clang->getFrontendOpts().LLVMArgs.size();
    auto Args = std::make_unique<const char*[]>(NumArgs + 2);
    Args[0] = "clang (LLVM option parsing)";
    for (unsigned i = 0; i != NumArgs; ++i)
      Args[i + 1] = Clang->getFrontendOpts().LLVMArgs[i].c_str();
    Args[NumArgs + 1] = nullptr;
    llvm::cl::ParseCommandLineOptions(NumArgs + 1, Args.get());
  }

  if (!T.isWasm())
    AddLibrarySearchPaths(ResourceDir, I);

  if (GetLanguage(I) != InterpreterLanguage::C) {
    I->declare(R"(
    namespace __internal_CppInterOp {
    template <typename Signature>
    struct function;
    template <typename Res, typename... ArgTypes>
    struct function<Res(ArgTypes...)> {
      typedef Res result_type;
    };
    }  // namespace __internal_CppInterOp
  )");
  }

  RegisterInterpreter(I, /*Owned=*/true, std::move(ArgvStorage));

// Define runtime symbols in the JIT dylib for clang-repl
#if !defined(CPPINTEROP_USE_CLING) && !defined(EMSCRIPTEN)
  DefineAbsoluteSymbol(*I, "__ci_newtag",
                       reinterpret_cast<uint64_t>(&__ci_newtag));
  // A C symbol since LLVM 21, so it needs no mangling.
  DefineAbsoluteSymbol(
      *I, "__clang_Interpreter_SetValueWithAlloc",
      reinterpret_cast<uint64_t>(&__clang_Interpreter_SetValueWithAlloc));

  DefineAbsoluteSymbol(
      *I, "__clang_Interpreter_SetValueNoAlloc",
      reinterpret_cast<uint64_t>(&__clang_Interpreter_SetValueNoAlloc));
#endif
  return INTEROP_RETURN(I);
}

InterpreterLanguage GetLanguage(InterpRef I /*=nullptr*/) {
  INTEROP_TRACE(I);
  compat::Interpreter* interp = &getInterp(I);
  const auto& LO = interp->getCI()->getLangOpts();

  // CUDA and HIP reuse C++ language standards, so LangStd alone reports CXX.
  if (LO.CUDA)
    return INTEROP_RETURN(InterpreterLanguage::CUDA);
  if (LO.HIP)
    return INTEROP_RETURN(InterpreterLanguage::HIP);

  auto standard = clang::LangStandard::getLangStandardForKind(LO.LangStd);
  auto lang = static_cast<InterpreterLanguage>(standard.getLanguage());
  assert(lang != InterpreterLanguage::Unknown && "Unknown language");
  assert(static_cast<unsigned char>(lang) <=
             static_cast<unsigned char>(InterpreterLanguage::HLSL) &&
         "Unhandled Language");
  return INTEROP_RETURN(lang);
}

InterpreterLanguageStandard GetLanguageStandard(InterpRef I /*=nullptr*/) {
  INTEROP_TRACE(I);
  compat::Interpreter* interp = &getInterp(I);
  const auto& LO = interp->getCI()->getLangOpts();
  auto langStandard = static_cast<InterpreterLanguageStandard>(LO.LangStd);
  assert(langStandard != InterpreterLanguageStandard::lang_unspecified &&
         "Unspecified language standard");
  assert(static_cast<unsigned char>(langStandard) <=
             static_cast<unsigned char>(
                 InterpreterLanguageStandard::lang_unspecified) &&
         "Unhandled language standard.");
  return INTEROP_RETURN(langStandard);
}

void AddSearchPath(const char* dir, bool isUser, bool prepend) {
  INTEROP_TRACE(dir, isUser, prepend);
  getInterp().getDynamicLibraryManager()->addSearchPath(dir, isUser, prepend);
  return INTEROP_VOID_RETURN();
}

const char* GetResourceDir() {
  INTEROP_TRACE();
  return INTEROP_RETURN(
      getInterp().getCI()->getHeaderSearchOpts().ResourceDir.c_str());
}

std::string DetectResourceDir(const char* ClangBinaryName /* = clang */) {
  INTEROP_TRACE(ClangBinaryName);
  std::string cmd = std::string(ClangBinaryName) + " -print-resource-dir";
  std::vector<std::string> outs;
  exec(cmd.c_str(), outs);
  if (outs.empty() || outs.size() > 1)
    return INTEROP_RETURN("");

  std::string detected_resource_dir = outs.back();

  std::string version = CLANG_VERSION_MAJOR_STRING;
  // We need to check if the detected resource directory is compatible.
  if (llvm::sys::path::filename(detected_resource_dir) != version)
    return INTEROP_RETURN("");

  return INTEROP_RETURN(detected_resource_dir);
}

void DetectSystemCompilerIncludePaths(std::vector<std::string>& Paths,
                                      const char* CompilerName /*= "c++"*/) {
  INTEROP_TRACE(INTEROP_OUT(Paths), CompilerName);
  std::string cmd = "LC_ALL=C ";
  cmd += CompilerName;
  cmd += " -xc++ -E -v /dev/null 2>&1 | sed -n -e '/^.include/,${' -e '/^ "
         "\\/.*/p' -e '}'";
  std::vector<std::string> outs;
  exec(cmd.c_str(), Paths);
  return INTEROP_VOID_RETURN();
}

void AddIncludePath(const char* dir) {
  INTEROP_TRACE(dir);
  getInterp().AddIncludePath(dir);
  return INTEROP_VOID_RETURN();
}

void GetIncludePaths(std::vector<std::string>& IncludePaths, bool withSystem,
                     bool withFlags) {
  INTEROP_TRACE(INTEROP_OUT(IncludePaths), withSystem, withFlags);
  llvm::SmallVector<std::string> paths(1);
  getInterp().GetIncludePaths(paths, withSystem, withFlags);
  for (auto& i : paths)
    IncludePaths.push_back(i);
  return INTEROP_VOID_RETURN();
}

static int Declare(compat::Interpreter& I, const char* code, bool silent) {
  // Trap diagnostics on both paths: I.declare's rc is 0 even when
  // Parse recovered from emitted errors, so callers need the trap to
  // distinguish "parsed cleanly" from "parsed with errors".
  clang::DiagnosticsEngine& Diag = I.getSema().getDiagnostics();
  clang::DiagnosticErrorTrap Trap(Diag);
  std::optional<clangSilent> diagSuppr;
  if (silent)
    diagSuppr.emplace(Diag);
  auto result = I.declare(code);
  return Trap.hasErrorOccurred() ? 1 : result;
}

int Declare(const char* code, bool silent) {
  INTEROP_TRACE(code, silent);
  return INTEROP_RETURN(Declare(getInterp(), code, silent));
}

int Process(const char* code) {
  INTEROP_TRACE(code);
  // Trap diagnostics like Declare: process's rc is kSuccess even when the
  // parse recovered from emitted errors or a wrapped expression failed at
  // run time, so callers cannot rely on it alone.
  clang::DiagnosticsEngine& Diag = getSema().getDiagnostics();
  clang::DiagnosticErrorTrap Trap(Diag);
  if (getInterp().process(code) != compat::Interpreter::kSuccess)
    return INTEROP_RETURN(1);
  return INTEROP_RETURN(Trap.hasErrorOccurred() ? 1 : 0);
}

// Classify the QualType of a successfully-evaluated value into a
// Box::Kind. clang::Value's own ctor asserts on builtins the X-macro
// doesn't list (`__int128`, `_BitInt`, `_Float16`, ...), so by the time
// we get here QT is non-null and BT->getKind() is one of the enumerated
// arms. Records, pointers and references fall through to K_PtrOrObj.
// See memory/clang_value_wide_types_gap.md for the upstream follow-up
// that would broaden Value's coverage.
static Cpp::Box::Kind classifyByQualType(clang::QualType QT) {
  if (const auto* BT = QT->getAs<clang::BuiltinType>()) {
    switch (BT->getKind()) {
    case clang::BuiltinType::Bool:
      return Cpp::Box::K_Bool;
    case clang::BuiltinType::Char_S:
      return Cpp::Box::K_Char_S;
    case clang::BuiltinType::Char_U:
      // Platform-`unsigned`-char alias; share UChar storage so the
      // X-macro doesn't need a duplicate Box::Create<T> specialization.
      return Cpp::Box::K_UChar;
    case clang::BuiltinType::SChar:
      return Cpp::Box::K_SChar;
    case clang::BuiltinType::UChar:
      return Cpp::Box::K_UChar;
    case clang::BuiltinType::Short:
      return Cpp::Box::K_Short;
    case clang::BuiltinType::UShort:
      return Cpp::Box::K_UShort;
    case clang::BuiltinType::Int:
      return Cpp::Box::K_Int;
    case clang::BuiltinType::UInt:
      return Cpp::Box::K_UInt;
    case clang::BuiltinType::Long:
      return Cpp::Box::K_Long;
    case clang::BuiltinType::ULong:
      return Cpp::Box::K_ULong;
    case clang::BuiltinType::LongLong:
      return Cpp::Box::K_LongLong;
    case clang::BuiltinType::ULongLong:
      return Cpp::Box::K_ULongLong;
    case clang::BuiltinType::Float:
      return Cpp::Box::K_Float;
    case clang::BuiltinType::Double:
      return Cpp::Box::K_Double;
    case clang::BuiltinType::LongDouble:
      return Cpp::Box::K_LongDouble;
    default:
      llvm_unreachable(
          "clang::Value asserts on builtins outside the X-macro set");
    }
  }
  return Cpp::Box::K_PtrOrObj;
}

Box Evaluate(const char* code) {
  INTEROP_TRACE(code);
  compat::Value V;
  auto res = getInterp().evaluate(code, V);
  CPPINTEROP_MSAN_UNPOISON_VALUE(V);
  if (res != 0 || !V.hasValue())
    return INTEROP_RETURN(Box{});

  clang::QualType QT = V.getType();
  void* qt = QT.getAsOpaquePtr();
  switch (classifyByQualType(QT)) {
#define X(TyRef, name)                                                         \
  case Cpp::Box::K_##name:                                                     \
    return INTEROP_RETURN(                                                     \
        Cpp::Box::Create<TyRef>(compat::convertTo<TyRef>(V), qt));
    CPP_BOX_BUILTIN_TYPES
#undef X
  case Cpp::Box::K_PtrOrObj:
    return INTEROP_RETURN(compat::MakeValueBox(V, qt));
  case Cpp::Box::K_Char_U:
  case Cpp::Box::K_Void:
  case Cpp::Box::K_Unspecified:
    // classifyByQualType never produces these (Char_U folds to UChar;
    // Void/Unspecified can't reach a hasValue=true path).
    llvm_unreachable("Box::Kind not produced by classifyByQualType");
  }
  llvm_unreachable("classifyByQualType returned an unhandled Kind");
}

std::string LookupLibrary(const char* lib_name) {
  INTEROP_TRACE(lib_name);
  return INTEROP_RETURN(
      getInterp().getDynamicLibraryManager()->lookupLibrary(lib_name));
}

bool LoadLibrary(const char* lib_stem, bool lookup, std::string* error) {
  INTEROP_TRACE(lib_stem, lookup, error);
  if (error)
    error->clear();
#ifdef CPPINTEROP_USE_CLING
  // cling::Interpreter::loadLibrary has no reason channel; report what the
  // lookup alone can tell.
  compat::Interpreter::CompilationResult res =
      getInterp().loadLibrary(lib_stem, lookup);
  if (res != compat::Interpreter::kSuccess && error) {
    bool NotFound =
        lookup &&
        getInterp().getDynamicLibraryManager()->lookupLibrary(lib_stem).empty();
    *error = std::string(lib_stem) +
             (NotFound ? ": library not found" : ": failed to load");
  }
#else
  compat::Interpreter::CompilationResult res =
      getInterp().loadLibrary(lib_stem, lookup, error);
#endif

  return INTEROP_RETURN(res == compat::Interpreter::kSuccess);
}

void UnloadLibrary(const char* lib_stem) {
  INTEROP_TRACE(lib_stem);
  getInterp().getDynamicLibraryManager()->unloadLibrary(lib_stem);
  return INTEROP_VOID_RETURN();
}

std::string SearchLibrariesForSymbol(const char* mangled_name,
                                     bool search_system /*true*/) {
  INTEROP_TRACE(mangled_name, search_system);
  auto* DLM = getInterp().getDynamicLibraryManager();
  return INTEROP_RETURN(
      DLM->searchLibrariesForSymbol(mangled_name, search_system));
}

bool InsertOrReplaceJitSymbol(compat::Interpreter& I,
                              const char* linker_mangled_name,
                              uint64_t address) {
  // FIXME: This approach is problematic since we could replace a symbol
  // whose address was already taken by clients.
  //
  // A safer approach would be to define our symbol replacements early in the
  // bootstrap process like:
  // auto J = LLJITBuilder().create();
  // if (!J)
  //   return Err;
  //
  // if (Jupyter) {
  //   llvm::orc::SymbolMap Overrides;
  //   Overrides[J->mangleAndIntern("printf")] =
  //     { ExecutorAddr::fromPtr(&printf), JITSymbolFlags::Exported };
  //   Overrides[...] =
  //     { ... };
  //   if (auto Err =
  //   J->getProcessSymbolsJITDylib().define(absoluteSymbols(std::move(Overrides)))
  //     return Err;
  // }

  // FIXME: If we still want to do symbol replacement we should use the
  // ReplacementManager which is available in llvm 18.
  using namespace llvm;
  using namespace llvm::orc;

  auto Symbol = compat::getSymbolAddress(I, linker_mangled_name);
  llvm::orc::LLJIT& Jit = *compat::getExecutionEngine(I);
  llvm::orc::ExecutionSession& ES = Jit.getExecutionSession();
  JITDylib& DyLib = *Jit.getProcessSymbolsJITDylib().get();

  if (Error Err = Symbol.takeError()) {
    logAllUnhandledErrors(std::move(Err), errs(),
                          "[InsertOrReplaceJitSymbol] error: ");
#define DEBUG_TYPE "orc"
    LLVM_DEBUG(ES.dump(dbgs()));
#undef DEBUG_TYPE
    return true;
  }

  // Nothing to define, we are redefining the same function.
  if (*Symbol && *Symbol == address) {
    errs() << "[InsertOrReplaceJitSymbol] warning: redefining '"
           << linker_mangled_name << "' with the same address\n";
    return true;
  }

  // Let's inject it.
  llvm::orc::SymbolMap InjectedSymbols;
  auto& DL = compat::getExecutionEngine(I)->getDataLayout();
  char GlobalPrefix = DL.getGlobalPrefix();
  std::string tmp(linker_mangled_name);
  if (GlobalPrefix != '\0') {
    tmp = std::string(1, GlobalPrefix) + tmp;
  }
  auto Name = ES.intern(tmp);
  InjectedSymbols[Name] =
      ExecutorSymbolDef(ExecutorAddr(address), JITSymbolFlags::Exported);

  // We want to replace a symbol with a custom provided one.
  if (Symbol && address)
    // The symbol be in the DyLib or in-process.
    if (auto Err = DyLib.remove({Name})) {
      logAllUnhandledErrors(std::move(Err), errs(),
                            "[InsertOrReplaceJitSymbol] error: ");
      return true;
    }

  if (Error Err = DyLib.define(absoluteSymbols(InjectedSymbols))) {
    logAllUnhandledErrors(std::move(Err), errs(),
                          "[InsertOrReplaceJitSymbol] error: ");
    return true;
  }

  return false;
}

bool InsertOrReplaceJitSymbol(const char* linker_mangled_name,
                              uint64_t address) {
  INTEROP_TRACE(linker_mangled_name, address);
  return INTEROP_RETURN(
      InsertOrReplaceJitSymbol(getInterp(), linker_mangled_name, address));
}

std::string ObjToString(const char* TyRef, void* obj) {
  INTEROP_TRACE(TyRef, obj);
  return INTEROP_RETURN(getInterp().toString(TyRef, obj));
}

static Decl* InstantiateTemplate(TemplateDecl* TemplateD,
                                 TemplateArgumentListInfo& TLI, Sema& S,
                                 bool instantiate_body) {
  // This is not right but we don't have a lot of options to choose from as a
  // template instantiation requires a valid source location.
  SourceLocation fakeLoc = GetValidSLoc(S);
  if (auto* FunctionTemplate = dyn_cast<FunctionTemplateDecl>(TemplateD)) {
    FunctionDecl* Specialization = nullptr;
    clang::sema::TemplateDeductionInfo Info(fakeLoc);
    TemplateDeductionResult Result =
        S.DeduceTemplateArguments(FunctionTemplate, &TLI, Specialization, Info,
                                  /*IsAddressOfFunction*/ true);
    if (Result != TemplateDeductionResult::Success) {
      // FIXME: Diagnose what happened.
      (void)Result;
    }
    // Never hand out a specialization whose (attempted) instantiation turned
    // out to be ill-formed, e.g. one rejected by BestOverloadFunctionMatch:
    // any use of it, such as compiling a call wrapper, can only fail.
    if (Specialization && Specialization->isInvalidDecl())
      return nullptr;
    if (instantiate_body)
      InstantiateFunctionDefinition(Specialization);
    return Specialization;
  }

  if (auto* VarTemplate = dyn_cast<VarTemplateDecl>(TemplateD)) {
#if CLANG_VERSION_MAJOR < 22
    DeclResult R = S.CheckVarTemplateId(VarTemplate, fakeLoc, fakeLoc, TLI);
#else
    DeclResult R = S.CheckVarTemplateId(VarTemplate, fakeLoc, fakeLoc, TLI,
                                        /*SetWrittenArgs=*/true);
#endif
    if (R.isInvalid()) {
      // FIXME: Diagnose
    }
    return R.get();
  }

  // This will instantiate tape<T> TyRef and return it.
  SourceLocation noLoc;
#if CLANG_VERSION_MAJOR < 22
  QualType TT = S.CheckTemplateIdType(TemplateName(TemplateD), noLoc, TLI);
#else
  QualType TT = S.CheckTemplateIdType(
      ElaboratedTypeKeyword::None, TemplateName(TemplateD), noLoc, TLI,
      /*Scope=*/nullptr, /*ForNestedNameSpecifier=*/false);
#endif
  if (TT.isNull())
    return nullptr;

  // Perhaps we can extract this into a new interface.
  S.RequireCompleteType(fakeLoc, TT, diag::err_tentative_def_incomplete_type);
  return GetScopeFromType(TT);

  // ASTContext &C = S.getASTContext();
  // // Get clad namespace and its identifier clad::.
  // CXXScopeSpec CSS;
  // CSS.Extend(C, GetCladNamespace(), noLoc, noLoc);
  // NestedNameSpecifier* NS = CSS.getScopeRep();

  // // Create elaborated TyRef with namespace specifier,
  // // i.e. class<T> -> clad::class<T>
  // return C.getElaboratedType(ETK_None, NS, TT);
}

Decl* InstantiateTemplate(TemplateDecl* TemplateD,
                          ArrayRef<TemplateArgument> TemplateArgs, Sema& S,
                          bool instantiate_body) {
  // Create a list of template arguments.
  TemplateArgumentListInfo TLI{};
  for (auto TA : TemplateArgs)
    TLI.addArgument(
        S.getTrivialTemplateArgumentLoc(TA, QualType(), SourceLocation()));

  return InstantiateTemplate(TemplateD, TLI, S, instantiate_body);
}

DeclRef InstantiateTemplate(compat::Interpreter& I, DeclRef tmpl,
                            const TemplateArgInfo* template_args,
                            size_t template_args_size, bool instantiate_body) {
  auto& S = I.getSema();
  auto& C = S.getASTContext();

  llvm::SmallVector<TemplateArgument> TemplateArgs;
  TemplateArgs.reserve(template_args_size);
  for (size_t i = 0; i < template_args_size; ++i) {
    QualType ArgTy = QualType::getFromOpaquePtr(template_args[i].m_Type);
    if (template_args[i].m_IntegralValue) {
      // We have a non-TyRef template parameter. Create an integral value from
      // the string representation.
      auto Res = llvm::APSInt(template_args[i].m_IntegralValue);
      Res = Res.extOrTrunc(C.getIntWidth(ArgTy));
      TemplateArgs.push_back(TemplateArgument(C, Res, ArgTy));
    } else {
      TemplateArgs.push_back(ArgTy);
    }
  }

  auto* TmplD = unwrap<TemplateDecl>(tmpl);
  // We will create a new decl, push a transaction.
  compat::SynthesizingCodeRAII RAII(&getInterp());
  return InstantiateTemplate(TmplD, TemplateArgs, S, instantiate_body);
}

DeclRef InstantiateTemplate(DeclRef tmpl, const TemplateArgInfo* template_args,
                            size_t template_args_size, bool instantiate_body) {
  INTEROP_TRACE(tmpl, template_args, template_args_size, instantiate_body);
  return INTEROP_RETURN(InstantiateTemplate(
      getInterp(), tmpl, template_args, template_args_size, instantiate_body));
}

DeclRef InstantiateTemplate(DeclRef tmpl,
                            const std::vector<TemplateArgInfo>& template_args,
                            bool instantiate_body) {
  INTEROP_TRACE(tmpl, template_args, instantiate_body);
  // Forward to the static helper directly (not the deprecated public
  // overload) to avoid a nested INTEROP_TRACE.
  return INTEROP_RETURN(
      InstantiateTemplate(getInterp(), tmpl, template_args.data(),
                          template_args.size(), instantiate_body));
}

void GetClassTemplateArgs(ConstDeclRef templ_instance,
                          std::vector<TemplateArgInfo>& args) {
  INTEROP_TRACE(templ_instance, INTEROP_OUT(args));
  const auto* CTSD = unwrap<ClassTemplateSpecializationDecl>(templ_instance);
  for (const auto& TA : CTSD->getTemplateArgs().asArray()) {
    // FIXME: Support cases with m_IntegralValue.
    args.push_back({TA.getAsType().getAsOpaquePtr()});
  }
  return INTEROP_VOID_RETURN();
}

void GetClassTemplateInstantiationArgs(ConstDeclRef templ_instance,
                                       std::vector<TemplateArgInfo>& args) {
  INTEROP_TRACE(templ_instance, INTEROP_OUT(args));
  const auto* CTSD = llvm::dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      unwrap<Decl>(templ_instance));
  if (!CTSD)
    return INTEROP_VOID_RETURN();
  for (const auto& TA : CTSD->getTemplateInstantiationArgs().asArray()) {
    switch (TA.getKind()) {
    default:
      assert(0 && "Not yet supported!");
      break;
    case TemplateArgument::Pack:
      for (auto SubTA : TA.pack_elements())
        args.push_back({SubTA.getAsType().getAsOpaquePtr()});
      break;
    case TemplateArgument::Integral:
      // FIXME: Support this case where the problem is where we provide the
      // storage for the m_IntegralValue.
      // llvm::APSInt Val = TA.getAsIntegral();
      // args.push_back({TA.getIntegralType(), TA.getAsIntegral()})
      // break;
    case TemplateArgument::Type:
      args.push_back({TA.getAsType().getAsOpaquePtr()});
    }
  }
  return INTEROP_VOID_RETURN();
}

FuncRef InstantiateTemplateFunctionFromString(const char* function_template) {
  INTEROP_TRACE(function_template);
  // FIXME: Drop this interface and replace it with the proper overload
  // resolution handling and template instantiation selection.

  // Try to force template instantiation and overload resolution.
  static unsigned long long var_count = 0;
  std::string id = "__Cppyy_GetMethTmpl_" + std::to_string(var_count++);
  std::string instance = "auto " + id + " = " + function_template + ";\n";

  if (!Cpp::Declare(instance.c_str(), /*silent=*/false)) {
    auto* VD = unwrap<VarDecl>(Cpp::GetNamed(id, nullptr));
    DeclRefExpr* DRE = (DeclRefExpr*)VD->getInit()->IgnoreImpCasts();
    return INTEROP_RETURN(DRE->getDecl());
  }
  return INTEROP_RETURN(nullptr);
}

void GetAllCppNames(ConstDeclRef DRef, std::set<std::string>& names) {
  INTEROP_TRACE(DRef, INTEROP_OUT(names));
  const auto* D = unwrap<clang::Decl>(DRef);
  clang::DeclContext* DC;
  clang::DeclContext::decl_iterator decl;

  compat::SynthesizingCodeRAII RAII(&getInterp());

  if (const auto* TD = dyn_cast_or_null<TagDecl>(D)) {
    DC = clang::TagDecl::castToDeclContext(TD);
    decl = DC->decls_begin();
    decl++;
  } else if (const auto* ND = dyn_cast_or_null<NamespaceDecl>(D)) {
    DC = clang::NamespaceDecl::castToDeclContext(ND);
    decl = DC->decls_begin();
  } else if (const auto* TUD = dyn_cast_or_null<TranslationUnitDecl>(D)) {
    DC = clang::TranslationUnitDecl::castToDeclContext(TUD);
    decl = DC->decls_begin();
  } else {
    return INTEROP_VOID_RETURN();
  }

  for (/* decl set above */; decl != DC->decls_end(); decl++) {
    if (const auto* ND = llvm::dyn_cast_or_null<NamedDecl>(*decl)) {
      names.insert(ND->getNameAsString());
    }
  }
  return INTEROP_VOID_RETURN();
}

void GetEnums(ConstDeclRef DRef, std::vector<std::string>& Result) {
  INTEROP_TRACE(DRef, INTEROP_OUT(Result));
  // collectAllContexts is non-const but logically read-only here.
  auto* D = const_cast<clang::Decl*>(unwrap<clang::Decl>(DRef));

  if (!llvm::isa_and_nonnull<clang::DeclContext>(D))
    return INTEROP_VOID_RETURN();

  auto* DC = llvm::dyn_cast<clang::DeclContext>(D);

  llvm::SmallVector<clang::DeclContext*, 4> DCs;
  DC->collectAllContexts(DCs);

  // FIXME: We should use a lookup based approach instead of brute force
  for (auto* DC : DCs) {
    for (auto decl = DC->decls_begin(); decl != DC->decls_end(); decl++) {
      if (auto* ND = llvm::dyn_cast_or_null<EnumDecl>(*decl)) {
        Result.push_back(ND->getNameAsString());
      }
    }
  }
  return INTEROP_VOID_RETURN();
}

// FIXME: On the CPyCppyy side the receiver is of TyRef
//        vector<long int> instead of vector<size_t>
std::vector<long int> GetDimensions(ConstTypeRef TyRef) {
  INTEROP_TRACE(TyRef);
  QualType Qual = QualType::getFromOpaquePtr(TyRef.data);
  if (Qual.isNull())
    return INTEROP_RETURN(std::vector<long int>{});
  Qual = Qual.getCanonicalType();
  std::vector<long int> dims;
  if (Qual->isArrayType()) {
    const auto* ArrayType = dyn_cast<clang::ArrayType>(Qual.getTypePtr());
    while (ArrayType) {
      if (const auto* CAT = dyn_cast_or_null<ConstantArrayType>(ArrayType)) {
        llvm::APSInt Size(CAT->getSize());
        long int ArraySize = Size.getLimitedValue();
        dims.push_back(ArraySize);
      } else /* VariableArrayType, DependentSizedArrayType, IncompleteArrayType
              */
      {
        dims.push_back(DimensionValue::UNKNOWN_SIZE);
      }
      ArrayType = ArrayType->getElementType()->getAsArrayTypeUnsafe();
    }
    return INTEROP_RETURN(dims);
  }
  return INTEROP_RETURN(dims);
}

bool IsTypeDerivedFrom(ConstTypeRef derived, ConstTypeRef base) {
  INTEROP_TRACE(derived, base);
  auto& S = getSema();
  auto fakeLoc = GetValidSLoc(S);
  auto derivedType = clang::QualType::getFromOpaquePtr(derived.data);
  auto baseType = clang::QualType::getFromOpaquePtr(base.data);

  compat::SynthesizingCodeRAII RAII(&getInterp());
  return INTEROP_RETURN(S.IsDerivedFrom(fakeLoc, derivedType, baseType));
}

std::string GetFunctionArgDefault(ConstFuncRef func, size_t param_index) {
  INTEROP_TRACE(func, param_index);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  const clang::ParmVarDecl* PI = nullptr;

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionDecl>(D))
    PI = FD->getNonObjectParameter(param_index);

  else if (const auto* FD =
               llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    PI = (FD->getTemplatedDecl())->getNonObjectParameter(param_index);

  if (PI->hasDefaultArg()) {
    // Print the AST with ConstantsAsWritten and the interpreter's ASTContext:
    // literal leaves with valid source ranges then render from source text
    // ("3.14", not the representation-precision "3.1400000000000001"). The
    // previous std::stod normalization terminated the exception-free build on
    // symbolic defaults such as `double ratio = kDefaultRatio`.
    std::string Result;
    llvm::raw_string_ostream OS(Result);
    const Expr* DefaultArgExpr = nullptr;
    compat::SynthesizingCodeRAII RAII(&getInterp());
    if (PI->hasUninstantiatedDefaultArg())
      DefaultArgExpr = PI->getUninstantiatedDefaultArg();
    else
      DefaultArgExpr = PI->getDefaultArg();
    ASTContext& Ctx = getASTContext();
    PrintingPolicy Policy(Ctx.getLangOpts());
    Policy.ConstantsAsWritten = true;
    DefaultArgExpr->printPretty(OS, nullptr, Policy, /*Indentation=*/0,
                                /*NewlineSymbol=*/"\n", &Ctx);

    // CPyCppyy evaluates numeric defaults in Python after stripping
    // uppercase literal suffixes, so print the suffix in its canonical
    // uppercase form ("5.f" -> "5.F"). The per-kind alphabets keep hex
    // digits safe: 'f' in 0x1f is a digit of an IntegerLiteral, whose
    // suffix alphabet has no 'f'.
    const Expr* Leaf = DefaultArgExpr->IgnoreImpCasts();
    if (const auto* UO = llvm::dyn_cast<clang::UnaryOperator>(Leaf))
      Leaf = UO->getSubExpr()->IgnoreImpCasts();
    const char* SuffixAlphabet = nullptr;
    if (llvm::isa<IntegerLiteral>(Leaf))
      SuffixAlphabet = "uUlLzZ";
    else if (llvm::isa<FloatingLiteral>(Leaf))
      SuffixAlphabet = "fFlL";
    if (SuffixAlphabet)
      for (size_t I = Result.find_last_not_of(SuffixAlphabet) + 1;
           I < Result.size(); ++I)
        Result[I] = llvm::toUpper(Result[I]);

    return INTEROP_RETURN(Result);
  }
  return INTEROP_RETURN("");
}

bool IsConstMethod(ConstFuncRef method) {
  INTEROP_TRACE(method);
  if (!method)
    return INTEROP_RETURN(false);

  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(method));
  if (const auto* func = dyn_cast<CXXMethodDecl>(D))
    return INTEROP_RETURN(func->getMethodQualifiers().hasConst());

  return INTEROP_RETURN(false);
}

std::string GetFunctionArgName(ConstFuncRef func, size_t param_index) {
  INTEROP_TRACE(func, param_index);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<clang::Decl>(func));
  const clang::ParmVarDecl* PI = nullptr;

  if (const auto* FD = llvm::dyn_cast_or_null<clang::FunctionDecl>(D))
    PI = FD->getNonObjectParameter(param_index);
  else if (const auto* FD =
               llvm::dyn_cast_or_null<clang::FunctionTemplateDecl>(D))
    PI = (FD->getTemplatedDecl())->getNonObjectParameter(param_index);

  return INTEROP_RETURN(PI->getNameAsString());
}

std::string GetSpellingFromOperator(Operator Operator) {
  INTEROP_TRACE(Operator);
  return INTEROP_RETURN(
      clang::getOperatorSpelling((clang::OverloadedOperatorKind)Operator));
}

Operator GetOperatorFromSpelling(const std::string& op) {
  INTEROP_TRACE(op);
#define OVERLOADED_OPERATOR(Name, Spelling, Token, Unary, Binary, MemberOnly)  \
  if ((Spelling) == op) {                                                      \
    return INTEROP_RETURN((Operator)OO_##Name);                                \
  }
#include "clang/Basic/OperatorKinds.def"
  return INTEROP_RETURN(Operator::OP_None);
}

OperatorArity GetOperatorArity(ConstFuncRef op) {
  INTEROP_TRACE(op);
  const auto* D = UnwrapUsingShadowToFunction(unwrap<Decl>(op));
  if (const auto* FD = llvm::dyn_cast<FunctionDecl>(D)) {
    if (FD->isOverloadedOperator()) {
      switch (FD->getOverloadedOperator()) {
#define OVERLOADED_OPERATOR(Name, Spelling, Token, Unary, Binary, MemberOnly)  \
  case OO_##Name:                                                              \
    if ((Unary) && (Binary))                                                   \
      return INTEROP_RETURN(kBoth);                                            \
    if (Unary)                                                                 \
      return INTEROP_RETURN(kUnary);                                           \
    if (Binary)                                                                \
      return INTEROP_RETURN(kBinary);                                          \
    break;
#include "clang/Basic/OperatorKinds.def"
      default:
        break;
      }
    }
  }
  return INTEROP_RETURN((OperatorArity)~0U);
}

void GetOperator(ConstDeclRef DRef, Operator op,
                 std::vector<FuncRef>& operators, OperatorArity kind) {
  INTEROP_TRACE(DRef, op, INTEROP_OUT(operators), kind);
  const auto* D = unwrap<Decl>(DRef);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  if (const auto* CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(D)) {
    auto fn = [&operators, kind, op](const RecordDecl* RD) {
      ASTContext& C = RD->getASTContext();
      DeclContextLookupResult Result =
          RD->lookup(C.DeclarationNames.getCXXOperatorName(
              (clang::OverloadedOperatorKind)op));
      for (auto* i : Result) {
        if (kind & GetOperatorArity(i))
          operators.push_back(i);
      }
      return true;
    };
    fn(CXXRD);
    CXXRD->forallBases(fn);
  } else if (const auto* DC = llvm::dyn_cast_or_null<DeclContext>(D)) {
    ASTContext& C = getSema().getASTContext();
    DeclContextLookupResult Result =
        DC->lookup(C.DeclarationNames.getCXXOperatorName(
            (clang::OverloadedOperatorKind)op));

    for (auto* i : Result) {
      if (kind & GetOperatorArity(i))
        operators.push_back(i);
    }
  }
  return INTEROP_VOID_RETURN();
}

ObjectRef Allocate(DeclRef DRef, size_t count) {
  INTEROP_TRACE(DRef, count);
  return INTEROP_RETURN((ObjectRef)::operator new(Cpp::SizeOf(DRef) * count));
}

void Deallocate(DeclRef DRef, ObjectRef address, size_t count) {
  INTEROP_TRACE(DRef, address, count);
  size_t bytes = Cpp::SizeOf(DRef) * count;
  ::operator delete(address.data, bytes);
  return INTEROP_VOID_RETURN();
}

// FIXME: Add optional arguments to the operator new.
ObjectRef Construct(compat::Interpreter& interp, DeclRef DRef,
                    void* arena /*=nullptr*/, size_t count /*=1UL*/) {

  // DRef may be either a class or a specific constructor declaration.
  FuncRef ctorAsFunc = wrap<FuncRef>(DRef.data);
  if (!Cpp::IsConstructor(ctorAsFunc) && !Cpp::IsClass(DRef))
    return nullptr;
  if (Cpp::IsClass(DRef) && !HasDefaultConstructor(DRef))
    return nullptr;

  FuncRef ctor = nullptr;
  if (Cpp::IsClass(DRef))
    ctor = Cpp::GetDefaultConstructor(DRef);
  else // a ctor
    ctor = ctorAsFunc;

  if (JitCall JC = MakeFunctionCallable(&interp, ctor)) {
    // invoke the constructor (placement/heap) in one shot
    // flag is non-null for placement new, null for normal new
    void* is_arena = arena ? reinterpret_cast<void*>(1) : nullptr;
    void* result = arena;
    JC.InvokeConstructor(&result, count, /*args=*/{}, is_arena);
    return result;
  }
  return nullptr;
}

ObjectRef Construct(DeclRef DRef, void* arena /*=nullptr*/,
                    size_t count /*=1UL*/) {
  INTEROP_TRACE(DRef, arena, count);
  return INTEROP_RETURN(Construct(getInterp(), DRef, arena, count));
}

bool Destruct(compat::Interpreter& interp, ObjectRef This, const Decl* Class,
              bool withFree, size_t nary) {
  if (auto wrapper = make_dtor_wrapper(interp, Class)) {
    (*wrapper)(This.data, nary, withFree);
    return true;
  }
  return false;
  // FIXME: Enable stronger diagnostics
}

bool Destruct(ObjectRef This, DeclRef DRef, bool withFree /*=true*/,
              size_t count /*=0UL*/) {
  INTEROP_TRACE(This, DRef, withFree, count);
  const auto* Class = unwrap<Decl>(DRef);
  return INTEROP_RETURN(Destruct(getInterp(), This, Class, withFree, count));
}

class StreamCaptureInfo {
  FILE* m_TempFile = nullptr;
  int m_FD = -1;
  int m_DupFD = -1;
  bool m_OwnsFile = true;

public:
#ifdef _MSC_VER
  StreamCaptureInfo(int FD)
      : m_TempFile{[]() {
          FILE* stream = nullptr;
          errno_t err;
          err = tmpfile_s(&stream);
          if (err)
            printf("Cannot create temporary file!\n");
          return stream;
        }()},
        m_FD(FD) {
#else
  StreamCaptureInfo(int FD) : m_FD(FD) {
#if !defined(CPPINTEROP_USE_CLING) && !defined(_WIN32)
    auto& I = getInterp();
    if (I.isOutOfProcess()) {
      // Use interpreter-managed redirection file for out-of-process
      // redirection. Since, we are using custom pipes instead of stdout, sterr,
      // it is kind of necessary to have this complication in StreamCaptureInfo.

      // TODO(issues/733): Refactor the stream redirection
      FILE* redirected = I.getRedirectionFileForOutOfProcess(FD);
      if (redirected) {
        m_TempFile = redirected;
        m_OwnsFile = false;
        if (ftruncate(fileno(m_TempFile), 0) != 0)
          perror("ftruncate");
        if (lseek(fileno(m_TempFile), 0, SEEK_SET) == -1)
          perror("lseek");
      }
    } else {
      m_TempFile = tmpfile();
    }
#else
    m_TempFile = tmpfile();
#endif
#endif

    if (!m_TempFile) {
      perror("StreamCaptureInfo: Unable to create temp file");
      return;
    }

    m_DupFD = dup(FD);

    // Flush now or can drop the buffer when dup2 is called with Fd later.
    // This seems only necessary when piping stdout or stderr, but do it
    // for ttys to avoid over complicated code for minimal benefit.
    ::fflush(FD == STDOUT_FILENO ? stdout : stderr);
    if (dup2(fileno(m_TempFile), FD) < 0)
      perror("StreamCaptureInfo:");
  }
  StreamCaptureInfo(const StreamCaptureInfo&) = delete;
  StreamCaptureInfo& operator=(const StreamCaptureInfo&) = delete;
  StreamCaptureInfo(StreamCaptureInfo&&) = delete;
  StreamCaptureInfo& operator=(StreamCaptureInfo&&) = delete;

  ~StreamCaptureInfo() {
    assert(m_DupFD == -1 && "Captured output not used?");
    // Only close the temp file if we own it
    if (m_OwnsFile && m_TempFile)
      fclose(m_TempFile);
  }

  std::string GetCapturedString() {
    assert(m_DupFD != -1 && "Multiple calls to GetCapturedString");

    fflush(nullptr);
    if (dup2(m_DupFD, m_FD) < 0)
      perror("StreamCaptureInfo:");
    // Go to the end of the file.
    if (fseek(m_TempFile, 0L, SEEK_END) != 0)
      perror("StreamCaptureInfo:");

    // Get the size of the file.
    long bufsize = ftell(m_TempFile);
    if (bufsize == -1) {
      perror("StreamCaptureInfo:");
      close(m_DupFD);
      m_DupFD = -1;
      return "";
    }

    // Allocate our buffer to that size.
    std::unique_ptr<char[]> content(new char[bufsize + 1]);

    // Go back to the start of the file.
    if (fseek(m_TempFile, 0L, SEEK_SET) != 0)
      perror("StreamCaptureInfo:");

    // Read the entire file into memory.
    size_t newLen = fread(content.get(), sizeof(char), bufsize, m_TempFile);
    if (ferror(m_TempFile) != 0)
      fputs("Error reading file", stderr);
    else
      content[newLen++] = '\0'; // Just to be safe.

    std::string result = content.get();
    close(m_DupFD);
    m_DupFD = -1;
#if !defined(_WIN32) && !defined(CPPINTEROP_USE_CLING)
    auto& I = getInterp();
    if (I.isOutOfProcess()) {
      int fd = fileno(m_TempFile);
      if (ftruncate(fd, 0) != 0)
        perror("ftruncate");
      if (lseek(fd, 0, SEEK_SET) == -1)
        perror("lseek");
    }
#endif
    return result;
  }
};

static std::stack<StreamCaptureInfo>& GetRedirectionStack() {
  static std::stack<StreamCaptureInfo> sRedirectionStack;
  return sRedirectionStack;
}

void BeginStdStreamCapture(CaptureStreamKind fd_kind) {
  INTEROP_TRACE(fd_kind);
  GetRedirectionStack().emplace((int)fd_kind);
  return INTEROP_VOID_RETURN();
}

std::string EndStdStreamCapture() {
  INTEROP_TRACE();
  assert(GetRedirectionStack().size());
  StreamCaptureInfo& SCI = GetRedirectionStack().top();
  std::string result = SCI.GetCapturedString();
  GetRedirectionStack().pop();
  return INTEROP_RETURN(result);
}

void CodeComplete(std::vector<std::string>& Results, const char* code,
                  unsigned complete_line /* = 1U */,
                  unsigned complete_column /* = 1U */) {
  INTEROP_TRACE(INTEROP_OUT(Results), code, complete_line, complete_column);
  compat::codeComplete(Results, getInterp(), code, complete_line,
                       complete_column);
  return INTEROP_VOID_RETURN();
}

int Undo(unsigned N) {
  INTEROP_TRACE(N);
  compat::SynthesizingCodeRAII RAII(&getInterp());
  getInterpInfo().MaterializedODRVariables.clear();
#ifdef CPPINTEROP_USE_CLING
  getInterp().unload(N);
  return INTEROP_RETURN(compat::Interpreter::kSuccess);
#else
  return INTEROP_RETURN(getInterp().undo(N));
#endif
}

} // namespace Cpp
