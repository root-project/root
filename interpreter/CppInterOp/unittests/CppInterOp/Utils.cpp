#include "Utils.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Interpreter/PartialTranslationUnit.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"

#include "llvm/Config/llvm-config.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/TargetParser/Triple.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

using namespace clang;
using namespace llvm;

namespace TestUtils {
TestConfig current_config;
std::vector<const char*> GetInterpreterArgs(
    const std::vector<const char*>& base_args) {
  auto args = base_args;
  if (current_config.use_oop_jit) {
    args.push_back("--use-oop-jit");
  }
  return args;
}

bool HasRuntimeModulemaps() {
#ifdef CPPINTEROP_USE_CLING
  std::vector<std::string> include_paths;
  Cpp::GetIncludePaths(include_paths, /*withSystem=*/true);
  for (const std::string& dir : include_paths)
    if (llvm::sys::fs::exists(dir + "/cling/Interpreter/RuntimeUniverse.h"))
      return llvm::sys::fs::exists(dir + "/cling/std.modulemap");
  return false;
#else
  return true;
#endif
}

bool HasOutOfProcessRuntime() {
#if LLVM_VERSION_MAJOR > 21 && !defined(_WIN32) &&                             \
    !defined(CPPINTEROP_OOP_DISABLED)
  static const bool Found = [] {
    clang::IncrementalExecutorBuilder B;
    return compat::configureBundledOOPRuntime(B);
  }();
  return Found;
#else
  return false;
#endif
}
}

namespace {
// Interpreters do not outlive the test that created them: kept alive, they
// pile up for the whole run and exhaust a 32-bit address space.
// A listener instead of a fixture TearDown(): interpreters are also created
// by plain TEST()s and by fixtures other than the typed one, and a listener
// covers every test, including ones added later.
// Not under ASan: once interpreters are freed, ORC's InProcessMemoryManager
// can place one module's blocks out of range of a Delta32 fixup
// (https://github.com/llvm/llvm-project/issues/135401).
#ifndef CPPINTEROP_ASAN_BUILD
class DeleteInterpretersOnTestEnd : public ::testing::EmptyTestEventListener {
  void OnTestEnd(const ::testing::TestInfo& /*info*/) override {
    while (Cpp::DeleteInterpreter())
      ;
  }
};
[[maybe_unused]] const bool kDeleteInterpretersOnTestEnd = [] {
  // The listener list takes ownership.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  auto* Listener = new DeleteInterpretersOnTestEnd;
  ::testing::UnitTest::GetInstance()->listeners().Append(Listener);
  return true;
}();
#endif
} // namespace

void TestUtils::GetAllTopLevelDecls(
    const std::string& code, std::vector<Decl*>& Decls,
    bool filter_implicitGenerated /* = false */,
    const std::vector<const char*>& interpreter_args /* = {} */) {
  Cpp::CreateInterpreter(interpreter_args, {});
#ifdef CPPINTEROP_USE_CLING
  cling::Transaction *T = nullptr;
  Interp->declare(code, &T);

  for (auto DCI = T->decls_begin(), E = T->decls_end(); DCI != E; ++DCI) {
    if (DCI->m_Call != cling::Transaction::kCCIHandleTopLevelDecl)
      continue;
    for (Decl *D : DCI->m_DGR) {
      if (filter_implicitGenerated && D->isImplicit())
        continue;
      Decls.push_back(D);
    }
  }
#else
  PartialTranslationUnit *T = nullptr;
  Interp->process(code, /*Value*/nullptr, &T);
  for (auto *D : T->TUPart->decls()) {
    if (filter_implicitGenerated && D->isImplicit())
      continue;
    Decls.push_back(D);
  }
#endif
}

void TestUtils::GetAllSubDecls(Decl *D, std::vector<Decl*>& SubDecls,
                               bool filter_implicitGenerated /* = false */) {
  if (!isa_and_nonnull<DeclContext>(D))
    return;
  DeclContext *DC = cast<DeclContext>(D);
  for (auto *Di : DC->decls()) {
    if (filter_implicitGenerated && Di->isImplicit())
      continue;
    SubDecls.push_back(Di);
  }
}

bool IsTargetX86() {
#ifndef CPPINTEROP_USE_CLING
  llvm::Triple triple(Interp->getCompilerInstance()->getTargetOpts().Triple);
#else
  llvm::Triple triple(Interp->getCI()->getTargetOpts().Triple);
#endif
  return triple.isX86();
}
