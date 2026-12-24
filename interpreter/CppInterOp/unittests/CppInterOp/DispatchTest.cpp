#include "CppInterOp/Dispatch.h"
#include "TestPaths.h"

#include "gtest/gtest.h"

#include <string>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

// These tests verify the dispatch mechanism itself (dlGetProcAddress,
// LoadDispatchAPI, UnloadDispatchAPI). They must NOT link against
// libCppInterOp to ensure true RTLD_LOCAL isolation.

// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)

TEST(DispatchTest, DlGetProcAddress_Basic) {
  Cpp::CreateInterpreter({});
  Cpp::Declare("namespace N {} class C{}; int I;");

  using IsClassFn_t = bool (*)(Cpp::DeclRef);
  auto* IsClassFn = reinterpret_cast<IsClassFn_t>(dlGetProcAddress("IsClass"));
  EXPECT_NE(IsClassFn, nullptr) << "Failed to obtain API function pointer";

  auto ns = Cpp::GetNamed("N");
  auto cls = Cpp::GetNamed("C");
  auto var = Cpp::GetNamed("I");

  EXPECT_FALSE(IsClassFn(ns));
  EXPECT_TRUE(IsClassFn(cls));
  EXPECT_FALSE(IsClassFn(var));
}

TEST(DispatchTest, DlGetProcAddress_Unimplemented) {
  // dlGetProcAddress finds the library, dlsym's CppGetProcAddress, and calls
  // it with the unknown name. CppGetProcAddress returns nullptr and prints
  // a diagnostic to stderr.
  testing::internal::CaptureStderr();
  void* ptr = dlGetProcAddress("NonExistentFunction");
  std::string err = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(err.empty());
  EXPECT_EQ(ptr, nullptr);
}

TEST(DispatchTest, LoadUnloadCycle) {
  std::string libPath = TestUtils::GetCppInterOpLibPath();
  ASSERT_FALSE(libPath.empty())
      << "Set CPPINTEROP_BIN_DIR to the CppInterOp artifacts prefix";

  Cpp::UnloadDispatchAPI(); // make sure we're not loaded already...
  EXPECT_FALSE(Cpp::LoadDispatchAPI("some/random/invalid/directory.so"));

  Cpp::UnloadDispatchAPI(); // should reset for next load to be successful
  EXPECT_TRUE(Cpp::LoadDispatchAPI(libPath.c_str()));

  Cpp::UnloadDispatchAPI(); // should reset for next load to fail
  EXPECT_FALSE(Cpp::LoadDispatchAPI("some/other/random/invalid/directory.so"));

  // NOTE: minimize side-effects: reload assuming the static set is still
  // and other test may depend on this being loaded
  EXPECT_TRUE(Cpp::LoadDispatchAPI(libPath.c_str()));
}

#ifndef _WIN32
// The API slots of a Dispatch.h client are its own. If the library defined
// one too, a client in a process that has the library loaded globally would
// bind its slot to the library's. Nor does the library export the switch of
// JitCall tracing.
TEST(DispatchTest, LibraryDefinesNoClientSymbol) {
  std::string LibPath = TestUtils::GetCppInterOpLibPath();
  void* Lib = dlopen(LibPath.c_str(), RTLD_LAZY | RTLD_LOCAL);
  ASSERT_NE(Lib, nullptr) << dlerror();
  std::vector<std::string> Exported;
  auto Check = [&](const std::string& Symbol) {
    if (dlsym(Lib, Symbol.c_str()))
      Exported.push_back(Symbol);
  };
  // CppInternal::DispatchRaw::<DN>, mangled.
#define CPPINTEROP_API_FUNC(DN, CN, Ret, DeclArgs, CallArgs, RawTypes)         \
  Check("_ZN11CppInternal11DispatchRaw" + std::to_string(sizeof(#DN) - 1) +    \
        #DN "E");
#include "CppInterOp/CppInterOpAPI.inc"
  Check("_ZN3Cpp20EnableJitCallTracingEv");
  dlclose(Lib);
  std::string List;
  for (const std::string& Symbol : Exported)
    List += " " + Symbol;
  EXPECT_TRUE(Exported.empty()) << "exported:" << List;
}
#endif

// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
