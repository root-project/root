#include "Utils.h"

#include "../../lib/CppInterOp/Unwrap.h"

#include "CppInterOp/CppInterOp.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTDumper.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/ExternalASTSource.h"
#include "clang/AST/GlobalDecl.h"
#include "clang/AST/Type.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/IntrusiveRefCntPtr.h"

#include "gtest/gtest.h"

#include <CppInterOp/CppInterOpTypes.h>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>

using namespace TestUtils;
using namespace llvm;
using namespace clang;

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetTypeOfBuiltins) {
  // Structural check: Ensure every valid BuiltinType kind can be resolved
  TestFixture::CreateInterpreter();
  ASTContext& C = Interp->getCI()->getASTContext(); // for brevity

#define BUILTIN_TYPE(Id, SingletonId)                                          \
  {                                                                            \
    QualType QT = C.SingletonId;                                               \
    if (!QT.isNull()) {                                                        \
      std::string name = QT.getAsString(C.getPrintingPolicy());                \
      if (name[0] != '<' && !QT->isPlaceholderType()) {                        \
        auto FoundTy = Cpp::GetType(name);                                     \
        EXPECT_TRUE(FoundTy) << "Failed to find builtin: '" << name << "'";    \
        if (FoundTy) {                                                         \
          EXPECT_EQ(FoundTy.data, QT.getAsOpaquePtr())                         \
              << "Type mismatch for '" << name << "'";                         \
          EXPECT_TRUE(Cpp::IsBuiltin(FoundTy));                                \
        }                                                                      \
      }                                                                        \
    }                                                                          \
  }
#include "clang/AST/BuiltinTypes.def"
#undef BUILTIN_TYPE

  auto Verify = [&](const char* Name, QualType Expected) {
    auto Found = Cpp::GetType(Name);
    EXPECT_EQ(Found.data, Expected.getAsOpaquePtr()) << "Failed for: " << Name;
  };

  // --- Integer Variations ---
  Verify("int", C.IntTy);
  Verify("signed int", C.IntTy);
  Verify("signed", C.IntTy);
  Verify("int signed", C.IntTy);

  // --- Short Variations ---
  Verify("short", C.ShortTy);
  Verify("short int", C.ShortTy);
  Verify("signed short", C.ShortTy);
  Verify("signed short int", C.ShortTy);
  Verify("int short signed", C.ShortTy);

  // --- Long Variations ---
  Verify("long", C.LongTy);
  Verify("long int", C.LongTy);
  Verify("signed long", C.LongTy);
  Verify("signed long int", C.LongTy);
  Verify("int long", C.LongTy);

  // --- Long Long Variations ---
  Verify("long long", C.LongLongTy);
  Verify("long long int", C.LongLongTy);
  Verify("signed long long", C.LongLongTy);
  Verify("signed long long int", C.LongLongTy);
  Verify("int long long signed", C.LongLongTy);

  // --- Unsigned Variations ---
  Verify("unsigned", C.UnsignedIntTy);
  Verify("unsigned int", C.UnsignedIntTy);
  Verify("int unsigned", C.UnsignedIntTy);

  Verify("unsigned short", C.UnsignedShortTy);
  Verify("unsigned short int", C.UnsignedShortTy);
  Verify("int short unsigned", C.UnsignedShortTy);

  Verify("unsigned long", C.UnsignedLongTy);
  Verify("unsigned long int", C.UnsignedLongTy);

  Verify("unsigned long long", C.UnsignedLongLongTy);
  Verify("unsigned long long int", C.UnsignedLongLongTy);

  // --- Character Variations (No 'int' suffix allowed) ---
  Verify("char", C.CharTy);
  Verify("signed char", C.SignedCharTy);
  Verify("unsigned char", C.UnsignedCharTy);

  // Negative check: signed char int is NOT a valid builtin
  EXPECT_EQ(Cpp::GetType("signed char int"), nullptr);

  // Maybe these should be considered builtins?
  // EXPECT_EQ(Cpp::GetType("size_t"), C.getSizeType().getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("ptrdiff_t"),
  // C.getPointerDiffType().getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("intptr_t"), C.getIntPtrType().getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("uintptr_t"), C.getUIntPtrType().getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("size_t"), C.getSizeType().getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("size_t"), C.getSizeType().getAsOpaquePtr());

  // EXPECT_EQ(Cpp::GetType("wint_t"), C.WIntTy.getAsOpaquePtr());
  // EXPECT_EQ(Cpp::GetType("wchar_t"), C.WCharTy.getAsOpaquePtr());
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetTypeOfTypedef) {
  std::string code = R"(
    typedef int Type_t;
  )";

  std::vector<Decl*> Decls;
  GetAllTopLevelDecls(code, Decls);
  auto Ty = Cpp::GetType("Type_t");
  EXPECT_TRUE(Ty);
  EXPECT_TRUE(Ty == Cpp::GetTypeFromScope(Decls[0]));
  EXPECT_FALSE(Cpp::GetTypeFromScope(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsEnumScope) {
  std::vector<Decl *> Decls;
  std::vector<Decl *> SubDecls;
  std::string code = R"(
    enum Switch {
      OFF,
      ON
    };

    Switch s = Switch::OFF;

    int i = Switch::ON;
  )";

  GetAllTopLevelDecls(code, Decls);
  GetAllSubDecls(Decls[0], SubDecls);
  EXPECT_TRUE(Cpp::IsEnumScope(Decls[0]));
  EXPECT_FALSE(Cpp::IsEnumScope(Decls[1]));
  EXPECT_FALSE(Cpp::IsEnumScope(Decls[2]));
  EXPECT_FALSE(Cpp::IsEnumScope(SubDecls[0]));
  EXPECT_FALSE(Cpp::IsEnumScope(SubDecls[1]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsEnumConstant) {
  std::vector<Decl *> Decls;
  std::vector<Decl *> SubDecls;
  std::string code = R"(
    enum Switch {
      OFF,
      ON
    };

    Switch s = Switch::OFF;

    int i = Switch::ON;
  )";

  GetAllTopLevelDecls(code, Decls);
  GetAllSubDecls(Decls[0], SubDecls);
  EXPECT_FALSE(Cpp::IsEnumConstant(Decls[0]));
  EXPECT_FALSE(Cpp::IsEnumConstant(Decls[1]));
  EXPECT_FALSE(Cpp::IsEnumConstant(Decls[2]));
  EXPECT_TRUE(Cpp::IsEnumConstant(SubDecls[0]));
  EXPECT_TRUE(Cpp::IsEnumConstant(SubDecls[1]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_Demangle) {
  std::string code = R"(
    int add(int x, int y) { return x + y; }
    int add(double x, double y) { return x + y; }
  )";

  std::vector<Decl*> Decls;
  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Decls.size(), 2);

  auto Add_int = clang::GlobalDecl(static_cast<clang::NamedDecl*>(Decls[0]));
  auto Add_double = clang::GlobalDecl(static_cast<clang::NamedDecl*>(Decls[1]));

  std::string mangled_add_int;
  std::string mangled_add_double;
  compat::maybeMangleDeclName(Add_int, mangled_add_int);
  compat::maybeMangleDeclName(Add_double, mangled_add_double);

  std::string demangled_add_int = Cpp::Demangle(mangled_add_int);
  std::string demangled_add_double = Cpp::Demangle(mangled_add_double);

  EXPECT_NE(demangled_add_int.find(Cpp::GetQualifiedCompleteName(Decls[0])),
            std::string::npos);
  EXPECT_NE(demangled_add_double.find(Cpp::GetQualifiedCompleteName(Decls[1])),
            std::string::npos);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsAggregate) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    char cv[4] = {};
    int x[] = {};
    union u { int a; const char* b; };
    struct S {
      int x;
      struct Foo {
        int i;
        int j;
        int a[3];
      } b;
   };
   int y = 10; // Not an aggregate type
  )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_TRUE(Cpp::IsAggregate(Decls[0]));
  EXPECT_TRUE(Cpp::IsAggregate(Decls[1]));
  EXPECT_TRUE(Cpp::IsAggregate(Decls[2]));
  EXPECT_TRUE(Cpp::IsAggregate(Decls[3]));
  EXPECT_FALSE(Cpp::IsAggregate(Decls[4]));
}

// A null declaration is of no kind, and a declaration of the wrong kind has
// none of the properties of a class or a template.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_NullOrWrongKindDecl) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(Cpp::Declare(R"(
    int gv = 1;
    struct S { virtual ~S() {} };
    template <class T> struct TS {};
    template <class T> void ft(T) {}
  )"),
            0);
  Cpp::DeclRef Null = nullptr;
  Cpp::DeclRef gv = Cpp::GetNamed("gv");
  Cpp::DeclRef S = Cpp::GetNamed("S");
  Cpp::DeclRef TS = Cpp::GetNamed("TS");
  std::vector<Cpp::FuncRef> fts;
  Cpp::GetClassTemplatedMethods("ft", Cpp::GetGlobalScope(), fts);
  ASSERT_EQ(fts.size(), 1U);
  Cpp::DeclRef ft = fts[0].data;
  ASSERT_TRUE(gv && S && TS);

  EXPECT_FALSE(Cpp::IsAggregate(Null));
  EXPECT_FALSE(Cpp::IsNamespace(Null));
  EXPECT_FALSE(Cpp::IsClass(Null));
  EXPECT_FALSE(Cpp::IsFunction(Null));
  EXPECT_FALSE(Cpp::IsClassPolymorphic(Null));
  EXPECT_FALSE(Cpp::IsPublicVariable(Null));
  EXPECT_FALSE(Cpp::IsProtectedVariable(Null));
  EXPECT_FALSE(Cpp::IsPrivateVariable(Null));
  EXPECT_FALSE(Cpp::GetParentScope(Null));
  EXPECT_EQ(Cpp::SizeOf(Null), 0U);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Null, S), -1);
  EXPECT_EQ(Cpp::GetBaseClassOffset(S, Null), -1);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Null, Null), -1);
  Cpp::DumpScope(Null);
  testing::internal::CaptureStderr();
  Cpp::DumpScope(S);
  EXPECT_FALSE(testing::internal::GetCapturedStderr().empty());

  std::vector<Cpp::TemplateArgInfo> int_arg = {Cpp::GetType("int").data};
  for (Cpp::DeclRef D : {Null, gv, S}) {
    std::vector<Cpp::TemplateArgInfo> args;
    Cpp::GetClassTemplateArgs(D, args);
    EXPECT_TRUE(args.empty());
    EXPECT_FALSE(Cpp::InstantiateTemplate(D, int_arg));
  }
  for (Cpp::DeclRef D : {Null, gv, TS, ft}) {
    std::vector<Cpp::FuncRef> funcs;
    EXPECT_FALSE(Cpp::GetClassTemplatedMethods("ft", D, funcs));
    EXPECT_TRUE(Cpp::GetFunctionsUsingName(D, "ft").empty());
  }
}

// Check that the CharInfo table has been constructed reasonably.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsNamespace) {
  std::vector<Decl*> Decls;
  GetAllTopLevelDecls("namespace N {} class C{}; int I;", Decls);
  EXPECT_TRUE(Cpp::IsNamespace(Decls[0]));
  EXPECT_FALSE(Cpp::IsNamespace(Decls[1]));
  EXPECT_FALSE(Cpp::IsNamespace(Decls[2]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsClass) {
  std::vector<Decl*> Decls;
  GetAllTopLevelDecls("namespace N {} class C{}; int I;", Decls);
  EXPECT_FALSE(Cpp::IsClass(Decls[0]));
  EXPECT_TRUE(Cpp::IsClass(Decls[1]));
  EXPECT_FALSE(Cpp::IsClass(Decls[2]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_HasAttribute) {
  std::vector<Decl*> Decls;
  GetAllTopLevelDecls("void plain(); [[deprecated]] void old();", Decls);
  EXPECT_TRUE(Cpp::HasAttribute(Decls[0], Cpp::AttrKind::None));
  EXPECT_FALSE(Cpp::HasAttribute(Decls[0], Cpp::AttrKind::Any));
  EXPECT_FALSE(Cpp::HasAttribute(Decls[1], Cpp::AttrKind::None));
  EXPECT_TRUE(Cpp::HasAttribute(Decls[1], Cpp::AttrKind::Any));
  EXPECT_FALSE(Cpp::HasAttribute(Decls[1], Cpp::AttrKind::CUDAGlobal));
  EXPECT_FALSE(Cpp::HasAttribute(nullptr, Cpp::AttrKind::None));
  EXPECT_FALSE(Cpp::HasAttribute(nullptr, Cpp::AttrKind::Any));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsClassPolymorphic) {
  std::vector<Decl*> Decls;
  GetAllTopLevelDecls(R"(
    namespace N {}

    class C{};

    class C2 {
    public:
      virtual ~C2() {}
    };

    int I;
  )",
                      Decls);

  EXPECT_FALSE(Cpp::IsClassPolymorphic(Decls[0]));
  EXPECT_FALSE(Cpp::IsClassPolymorphic(Decls[1]));
  EXPECT_TRUE(Cpp::IsClassPolymorphic(Decls[2]));
  EXPECT_FALSE(Cpp::IsClassPolymorphic(Decls[3]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsComplete) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    namespace N {}
    class C{};
    int I;
    struct S;
    enum E : int;
    union U{};
    template<typename T> struct TemplatedS{ T x; };
    TemplatedS<int> templateF() { return {}; };
  )";
  GetAllTopLevelDecls(code,
                      Decls);
  EXPECT_TRUE(Cpp::IsComplete(Decls[0]));
  EXPECT_TRUE(Cpp::IsComplete(Decls[1]));
  EXPECT_TRUE(Cpp::IsComplete(Decls[2]));
  EXPECT_FALSE(Cpp::IsComplete(Decls[3]));
  EXPECT_FALSE(Cpp::IsComplete(Decls[4]));
  EXPECT_TRUE(Cpp::IsComplete(Decls[5]));
  Cpp::TypeRef retTy = Cpp::GetFunctionReturnType(Decls[7]);
  EXPECT_TRUE(Cpp::IsComplete(Cpp::GetScopeFromType(retTy)));
  EXPECT_FALSE(Cpp::IsComplete(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE,
           ScopeReflection_IsCompleteSilentFailedInstantiation) {
  // IsComplete() runs isCompleteType(), which attempts implicit
  // instantiation. A failing attempt must neither print an error nor advance
  // the engine's trap counters (suppressed diagnostics still increment
  // TrapNumErrorsOccurred), and it must leave the interpreter usable.
  TestFixture::CreateInterpreter();
  // The specializations are only pointed to, so they are declared but not
  // instantiated yet: the instantiation attempt happens inside IsComplete().
  ASSERT_EQ(Interp->declare(R"(
    template <typename T> struct FwdOnly;
    template <typename T> struct Broken { typename T::missing_type m; };
    FwdOnly<int>* g_pf;
    Broken<int>* g_pb;
  )"),
            0);

  auto spec_of = [&](const char* var) {
    Cpp::DeclRef V = Cpp::GetNamed(var);
    if (!V)
      return Cpp::DeclRef{};
    return Cpp::GetScopeFromType(
        Cpp::GetPointeeType(Cpp::GetVariableType(V)));
  };
  Cpp::DeclRef FwdSpec = spec_of("g_pf");
  Cpp::DeclRef BrokenSpec = spec_of("g_pb");
  ASSERT_TRUE(FwdSpec);
  ASSERT_TRUE(BrokenSpec);

  auto& Diags = Interp->getCI()->getSema().getDiagnostics();

  // Declaration-only template: no definition exists.
  EXPECT_FALSE(Cpp::IsComplete(FwdSpec));

  // A definition exists but its instantiation fails. IsComplete()'s result
  // follows clang's semantics for invalid specializations; what IsComplete
  // must guarantee is that the query leaves no trace.
  clang::DiagnosticErrorTrap Trap(Diags);
  Cpp::IsComplete(BrokenSpec);
  EXPECT_FALSE(Trap.hasErrorOccurred());

  // Nothing above left the interpreter in an error state.
  EXPECT_EQ(Interp->declare("int valid_after_failed_instantiation = 1;"), 0);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetOrForceDefinition) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    class Complete { int x; };
    struct Fwd;
    enum EnumC : int { A, B };
    int gVar = 5;
    void func() {}
    namespace NS {}
    template <typename T> struct TS { T y; };
    TS<int> makeTS() { return {}; }
    extern int extVar;
    void fwdFunc();
    template <typename T> T fnTmpl(T x) { return x; }
  )";
  GetAllTopLevelDecls(code, Decls);

  EXPECT_TRUE(Cpp::GetOrForceDefinition(nullptr) == nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[0]) != nullptr);
  EXPECT_TRUE(Cpp::IsComplete(Cpp::GetOrForceDefinition(Decls[0])));
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[1]) == nullptr);
  EXPECT_FALSE(Cpp::IsComplete(Decls[1]));
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[2]) != nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[3]) != nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[4]) != nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[5]) == nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[8]) == nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(Decls[9]) == nullptr);

  // TS<int> reached via makeTS's return type, completed on demand.
  Cpp::TypeRef retTy = Cpp::GetFunctionReturnType(Decls[7]);
  auto tsDef = Cpp::GetOrForceDefinition(Cpp::GetScopeFromType(retTy));
  EXPECT_TRUE(tsDef != nullptr);
  EXPECT_TRUE(Cpp::IsComplete(tsDef));

  // InstantiateTemplate instantiates the prototype, not the body; the
  // FunctionDecl branch forces the definition.
  ASTContext& C = Interp->getCI()->getASTContext();
  std::vector<Cpp::TemplateArgInfo> fnArgs = {C.IntTy.getAsOpaquePtr()};
  Cpp::DeclRef fnInst = Cpp::InstantiateTemplate(Decls[10], fnArgs);
  auto* fnFD = Cpp::unwrap<clang::FunctionDecl>(fnInst);
  EXPECT_EQ(fnFD->getDefinition(), nullptr);
  EXPECT_NE(fnFD->getTemplateInstantiationPattern(), nullptr);
  EXPECT_TRUE(Cpp::GetOrForceDefinition(fnInst) != nullptr);
  EXPECT_NE(fnFD->getDefinition(), nullptr);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_SizeOf) {
  std::vector<Decl*> Decls;
  std::string code = R"(namespace N {} class C{}; int I; struct S;
                        enum E : int; union U{}; class Size4{int i;};
                        struct Size16 {short a; double b;};
                       )";
  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Cpp::SizeOf(Decls[0]), (size_t)0);
  EXPECT_EQ(Cpp::SizeOf(Decls[1]), (size_t)1);
  EXPECT_EQ(Cpp::SizeOf(Decls[2]), (size_t)0);
  EXPECT_EQ(Cpp::SizeOf(Decls[3]), (size_t)0);
  EXPECT_EQ(Cpp::SizeOf(Decls[4]), (size_t)0);
  EXPECT_EQ(Cpp::SizeOf(Decls[5]), (size_t)1);
  EXPECT_EQ(Cpp::SizeOf(Decls[6]), (size_t)4);
  struct B {short a; double b;};
  EXPECT_EQ(Cpp::SizeOf(Decls[7]), sizeof(B));
}

// A specialization that failed to instantiate has no layout.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_SizeOfInvalid) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(
      Cpp::Declare("template <class T> struct Bad { typename T::nope x; };"),
      0);
  std::vector<Cpp::TemplateArgInfo> args = {Cpp::GetType("int").data};
  // Capture the error: on Windows, MSBuild fails the test step for an
  // error-like line in its output.
  testing::internal::CaptureStderr();
  Cpp::DeclRef BadInt = Cpp::InstantiateTemplate(Cpp::GetNamed("Bad"), args);
  testing::internal::GetCapturedStderr();
  ASSERT_TRUE(BadInt);
  EXPECT_EQ(Cpp::SizeOf(BadInt), 0U);
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetTypeFromScope(BadInt)), 0U);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsBuiltin) {
  // static std::set<std::string> g_builtins =
  // {"bool", "char", "signed char", "unsigned char", "wchar_t", "short", "unsigned short",
  //  "int", "unsigned int", "long", "unsigned long", "long long", "unsigned long long",
  //  "float", "double", "long double", "void"}

  std::vector<const char*> interpreter_args = { "-include", "new" };

  TestFixture::CreateInterpreter(interpreter_args);
  ASTContext &C = Interp->getCI()->getASTContext();
  EXPECT_TRUE(Cpp::IsBuiltin(C.BoolTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.CharTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.SignedCharTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.VoidTy.getAsOpaquePtr()));
  // ...

  // complex
  EXPECT_TRUE(Cpp::IsBuiltin(C.getComplexType(C.FloatTy).getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.getComplexType(C.DoubleTy).getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.getComplexType(C.LongDoubleTy).getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsBuiltin(C.getComplexType(C.Float128Ty).getAsOpaquePtr()));

// FIXME as part of llvm 22 PR. getTypeDeclType was deleted between llvm 21 and 22
#if CLANG_VERSION_MAJOR < 22
  // std::complex
  Interp->declare("#include <complex>");
  Sema &S = Interp->getCI()->getSema();
  auto lookup = S.getStdNamespace()->lookup(&C.Idents.get("complex"));
  auto *CTD = cast<ClassTemplateDecl>(lookup.front());
  for (ClassTemplateSpecializationDecl *CTSD : CTD->specializations())
    EXPECT_TRUE(Cpp::IsBuiltin(C.getTypeDeclType(CTSD).getAsOpaquePtr()));
#endif

  // User-defined records (even with "complex" in the name) are not builtins.
  Interp->declare("class complex_number {}; class regular_record {};");
  EXPECT_FALSE(
      Cpp::IsBuiltin(Cpp::GetTypeFromScope(Cpp::GetNamed("complex_number", nullptr))));
  EXPECT_FALSE(
      Cpp::IsBuiltin(Cpp::GetTypeFromScope(Cpp::GetNamed("regular_record", nullptr))));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsTemplate) {
  std::vector<Decl *> Decls;
  std::string code = R"(template<typename T>
                        class A{};

                        class C{
                          template<typename T>
                          int func(T t) {
                            return 0;
                          }
                        };

                        template<typename T>
                        T f(T t) {
                          return t;
                        }

                        void g() {} )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_TRUE(Cpp::IsTemplate(Decls[0]));
  EXPECT_FALSE(Cpp::IsTemplate(Decls[1]));
  EXPECT_TRUE(Cpp::IsTemplate(Decls[2]));
  EXPECT_FALSE(Cpp::IsTemplate(Decls[3]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsTemplateSpecialization) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    template<typename T>
    class A{};

    A<int> a;
    )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_FALSE(Cpp::IsTemplateSpecialization(Decls[0]));
  EXPECT_FALSE(Cpp::IsTemplateSpecialization(Decls[1]));
  EXPECT_TRUE(Cpp::IsTemplateSpecialization(
          Cpp::GetScopeFromType(Cpp::GetVariableType(Decls[1]))));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetTemplatedDecl) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    template <typename T> struct MyTmpl { T value; };
    MyTmpl<int> inst_int;
    MyTmpl<double> inst_double;
    template <typename T> T func_template(T t) { return t; }
    )";

  GetAllTopLevelDecls(code, Decls);
  ASSERT_EQ(Decls.size(), 4U);

  auto Pattern = Cpp::GetTemplatedDecl(Decls[0]);
  auto GetScopeOfVar = [](Decl* D) {
    return Cpp::GetScopeFromType(Cpp::GetVariableType(D));
  };

  EXPECT_EQ(Cpp::GetTemplatedDecl(GetScopeOfVar(Decls[1])), Pattern);
  EXPECT_EQ(Cpp::GetTemplatedDecl(GetScopeOfVar(Decls[2])), Pattern);

  ASSERT_TRUE(Cpp::GetTemplatedDecl(Decls[3]));
  ASSERT_TRUE(Cpp::IsFunction((Cpp::GetTemplatedDecl(Decls[3]))));
  ASSERT_NE(Cpp::GetTemplatedDecl(Decls[3]), Decls[3]);

  EXPECT_FALSE(Cpp::GetTemplatedDecl(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsTypedefed) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    typedef int I;
    using D = double;
    class C {};
    )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_TRUE(Cpp::IsTypedefed(Decls[0]));
  EXPECT_TRUE(Cpp::IsTypedefed(Decls[1]));
  EXPECT_FALSE(Cpp::IsTypedefed(Decls[2]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsAbstract) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    class A {};

    class B {
      virtual int f() = 0;
    };

    int sum(int a, int b) {
      return a+b;
    }

    class FwdDeclared;

    template <typename T>
    struct AbsT {
      virtual void f() = 0;
    };
    AbsT<int>* makeAbsT();
  )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_FALSE(Cpp::IsAbstract(Decls[0]));
  EXPECT_TRUE(Cpp::IsAbstract(Decls[1]));
  EXPECT_FALSE(Cpp::IsAbstract(Decls[2]));
  // A class with no definition anywhere answers false and must not crash.
  EXPECT_FALSE(Cpp::IsAbstract(Decls[3]));

  // An uninstantiated specialization is completed on demand before answering.
  // (hasDefinition() is the passive check: IsComplete itself would force.)
  Cpp::TypeRef PtrTy = Cpp::GetFunctionReturnType(Decls[5]);
  Cpp::DeclRef Spec = Cpp::GetScopeFromType(Cpp::GetPointeeType(PtrTy));
  auto* SpecRD = Cpp::unwrap<clang::CXXRecordDecl>(Spec);
  EXPECT_FALSE(SpecRD->hasDefinition());
  EXPECT_TRUE(Cpp::IsAbstract(Spec));
  EXPECT_TRUE(SpecRD->hasDefinition());
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsVariable) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    int i;

    class C {
    public:
      int a;
      static int b;
    };
  )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_TRUE(Cpp::IsVariable(Decls[0]));
  EXPECT_FALSE(Cpp::IsVariable(Decls[1]));

  std::vector<Decl *> SubDecls;
  GetAllSubDecls(Decls[1], SubDecls);
  EXPECT_FALSE(Cpp::IsVariable(SubDecls[0]));
  EXPECT_FALSE(Cpp::IsVariable(SubDecls[1]));
  EXPECT_FALSE(Cpp::IsVariable(SubDecls[2]));
  EXPECT_TRUE(Cpp::IsVariable(SubDecls[3]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetName) {
  std::vector<Decl*> Decls;
  std::string code = R"(namespace N {} class C{}; int I; struct S;
                        enum E : int; union U{}; class Size4{int i;};
                        struct Size16 {short a; double b;};
                       )";
  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Cpp::GetName(Decls[0]), "N");
  EXPECT_EQ(Cpp::GetName(Decls[1]), "C");
  EXPECT_EQ(Cpp::GetName(Decls[2]), "I");
  EXPECT_EQ(Cpp::GetName(Decls[3]), "S");
  EXPECT_EQ(Cpp::GetName(Decls[4]), "E");
  EXPECT_EQ(Cpp::GetName(Decls[5]), "U");
  EXPECT_EQ(Cpp::GetName(Decls[6]), "Size4");
  EXPECT_EQ(Cpp::GetName(Decls[7]), "Size16");
  EXPECT_EQ(Cpp::GetName(nullptr), "<unnamed>");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetCompleteName) {
  std::vector<Decl *> Decls;
  std::string code = R"(namespace N {}
                        class C{};
                        int I;
                        struct S;
                        enum E : int;
                        union U{};
                        class Size4{int i;};
                        struct Size16 {short a; double b;};

                        template<typename T>
                        class A {};
                        A<int> a;

                        enum { enum1 };

                        template<typename T1, typename T2>
                        void fn(T1 t1, T2 t2) {}
                       )";
  GetAllTopLevelDecls(code, Decls);

  EXPECT_EQ(Cpp::GetCompleteName(Decls[0]), "N");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[1]), "C");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[2]), "I");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[3]), "S");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[4]), "E");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[5]), "U");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[6]), "Size4");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[7]), "Size16");
  EXPECT_EQ(Cpp::GetCompleteName(Decls[8]), "A");
  EXPECT_EQ(Cpp::GetCompleteName(Cpp::GetScopeFromType(
                                             Cpp::GetVariableType(
                                                     Decls[9]))), "A<int>");
#if CLANG_VERSION_MAJOR < 22
  EXPECT_EQ(Cpp::GetCompleteName(Decls[10]), "(unnamed)");
#else
  EXPECT_EQ(Cpp::GetCompleteName(Decls[10]), "(unnamed enum)");
#endif
  EXPECT_EQ(Cpp::GetCompleteName(Decls[11]), "fn");
  EXPECT_EQ(Cpp::GetCompleteName(nullptr), "<unnamed>");

  ASTContext& C = Interp->getCI()->getASTContext();
  std::vector<Cpp::TemplateArgInfo> template_args = {
      C.IntTy.getAsOpaquePtr(), C.DoubleTy.getAsOpaquePtr()};
  Cpp::DeclRef fn = Cpp::InstantiateTemplate(Decls[11], template_args);
  EXPECT_TRUE(fn);
  EXPECT_EQ(Cpp::GetCompleteName(fn), "fn<int, double>");
}

// Template arguments keep their own scope in the complete name; defaulted
// arguments are dropped and only the tag's enclosing scope is stripped.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetCompleteNameQualifiedArgs) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    namespace NS { struct S {}; }
    template <typename T, typename U = int> struct Tpl {};
    Tpl<NS::S> t;
  )";
  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Cpp::GetCompleteName(
                Cpp::GetScopeFromType(Cpp::GetVariableType(Decls[2]))),
            "Tpl<NS::S>");
}

// Printed names must not depend on platform naming features: preferred-name
// substitution is off (libc++ tags basic_string<char> as std::string) and
// inline namespaces are dropped unconditionally.
TYPED_TEST(CPPINTEROP_TEST_MODE,
           ScopeReflection_GetCompleteNamePlatformIndependent) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    namespace Outer { inline namespace v1 { struct T {}; } }
    Outer::T t;
    template <typename T> struct BS;
    typedef BS<char> MyStr;
    template <typename T> struct [[clang::preferred_name(MyStr)]] BS {};
    BS<char> v;
  )";
  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(
                Cpp::GetScopeFromType(Cpp::GetVariableType(Decls[1]))),
            "Outer::T");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(
                Cpp::GetScopeFromType(Cpp::GetVariableType(Decls[5]))),
            "BS<char>");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetQualifiedName) {
  std::vector<Decl*> Decls;
  std::string code = R"(namespace N {
                        class C {
                          int i;
                          enum E { A, B };
                        };
                        }
                       )";
  GetAllTopLevelDecls(code, Decls);
  GetAllSubDecls(Decls[0], Decls);
  GetAllSubDecls(Decls[1], Decls);

  EXPECT_EQ(Cpp::GetQualifiedName(nullptr), "<unnamed>");
  EXPECT_EQ(Cpp::GetQualifiedName(Decls[0]), "N");
  EXPECT_EQ(Cpp::GetQualifiedName(Decls[1]), "N::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Decls[3]), "N::C::i");
  EXPECT_EQ(Cpp::GetQualifiedName(Decls[4]), "N::C::E");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetQualifiedCompleteName) {
  std::vector<Decl*> Decls;
  std::string code = R"(namespace N {
                        class C {
                          int i;
                          enum E { A, B };
                        };
                        template<typename T>
                        class A {};
                        A<int> a;
                        }
                       )";
  GetAllTopLevelDecls(code, Decls);
  GetAllSubDecls(Decls[0], Decls);
  GetAllSubDecls(Decls[1], Decls);

  EXPECT_EQ(Cpp::GetQualifiedCompleteName(nullptr), "<unnamed>");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Decls[0]), "N");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Decls[1]), "N::C");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Decls[2]), "N::A");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Cpp::GetScopeFromType(Cpp::GetVariableType(Decls[3]))), "N::A<int>");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Decls[5]), "N::C::i");
  EXPECT_EQ(Cpp::GetQualifiedCompleteName(Decls[6]), "N::C::E");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetUsingNamespaces) {
  std::vector<Decl *> Decls, Decls1;
  std::string code = R"(
    namespace abc {

    class C {};

    }
    using namespace std;
    using namespace abc;

    using I = int;
  )";

  GetAllTopLevelDecls(code, Decls);
  std::vector<Cpp::DeclRef> usingNamespaces;
  usingNamespaces = Cpp::GetUsingNamespaces(
          Decls[0]->getASTContext().getTranslationUnitDecl());

  //EXPECT_EQ(Cpp::GetName(usingNamespaces[0]), "runtime");
  EXPECT_EQ(Cpp::GetName(usingNamespaces[usingNamespaces.size()-2]), "std");
  EXPECT_EQ(Cpp::GetName(usingNamespaces[usingNamespaces.size()-1]), "abc");

  std::string code1 = R"(
    int x;
  )";

  GetAllTopLevelDecls(code1, Decls1);
  std::vector<Cpp::DeclRef> usingNamespaces1;
  usingNamespaces1 = Cpp::GetUsingNamespaces(Decls1[0]);
  EXPECT_EQ(usingNamespaces1.size(), 0);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetGlobalScope) {
  TestFixture::CreateInterpreter();
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetGlobalScope()), "");
  EXPECT_EQ(Cpp::GetName(Cpp::GetGlobalScope()), "");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetUnderlyingScope) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    namespace N {
      class C {};
    }

    typedef N::C NC;
    typedef int INT;
  )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetUnderlyingScope(Decls[0])), "N");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetUnderlyingScope(Decls[1])), "N::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetUnderlyingScope(Decls[2])), "INT");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetUnderlyingScope(nullptr)), "<unnamed>");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetScope) {
  std::string code = R"(namespace N {
                        class C {
                          int i;
                          enum E { A, B };
                        };
                        }

                        typedef N::C T;
                       )";

  TestFixture::CreateInterpreter();
  Interp->declare(code);
  Cpp::DeclRef tu = Cpp::GetScope("", nullptr);
  Cpp::DeclRef ns_N = Cpp::GetScope("N", nullptr);
  Cpp::DeclRef cl_C = Cpp::GetScope("C", ns_N);
  Cpp::DeclRef td_T = Cpp::GetScope("T", nullptr);
  Cpp::DeclRef non_existent = Cpp::GetScope("sum", nullptr);

  EXPECT_EQ(Cpp::GetQualifiedName(tu), "");
  EXPECT_EQ(Cpp::GetQualifiedName(ns_N), "N");
  EXPECT_EQ(Cpp::GetQualifiedName(cl_C), "N::C");
  EXPECT_EQ(Cpp::GetQualifiedName(td_T), "T");
  EXPECT_EQ(Cpp::GetQualifiedName(non_existent), "<unnamed>");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetScopefromCompleteName) {
  std::string code = R"(namespace N1 {
                        namespace N2 {
                          class C {
                            struct S {};
                          };
                        }
                        }
                       )";

  TestFixture::CreateInterpreter();

  Interp->declare(code);
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromCompleteName("N1")), "N1");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromCompleteName("N1::N2")), "N1::N2");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromCompleteName("N1::N2::C")), "N1::N2::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromCompleteName("N1::N2::C::S")), "N1::N2::C::S");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetNamed) {
  std::string code = R"(namespace N1 {
                        namespace N2 {
                          class C {
                            int i;
                            enum E { A, B };
                            struct S {};
                          };
                        }
                        }
                       )";

  std::vector<const char*> interpreter_args = {"-include", "new"};

  TestFixture::CreateInterpreter(interpreter_args);

  Interp->declare(code);
  Cpp::DeclRef ns_N1 = Cpp::GetNamed("N1", nullptr);
  Cpp::DeclRef ns_N2 = Cpp::GetNamed("N2", ns_N1);
  Cpp::DeclRef cl_C = Cpp::GetNamed("C", ns_N2);
  Cpp::DeclRef en_E = Cpp::GetNamed("E", cl_C);
  EXPECT_EQ(Cpp::GetQualifiedName(ns_N1), "N1");
  EXPECT_EQ(Cpp::GetQualifiedName(ns_N2), "N1::N2");
  EXPECT_EQ(Cpp::GetQualifiedName(cl_C), "N1::N2::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("i", cl_C)), "N1::N2::C::i");
  EXPECT_EQ(Cpp::GetQualifiedName(en_E), "N1::N2::C::E");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("A", en_E)), "N1::N2::C::A");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("B", en_E)), "N1::N2::C::B");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("A", cl_C)), "N1::N2::C::A");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("B", cl_C)), "N1::N2::C::B");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("S", cl_C)), "N1::N2::C::S");

  Interp->process("#include <string>");
  Cpp::DeclRef std_ns = Cpp::GetNamed("std", nullptr);
  Cpp::DeclRef std_string_class = Cpp::GetNamed("string", std_ns);
  Cpp::DeclRef std_string_npos_var = Cpp::GetNamed("npos", std_string_class);
  EXPECT_EQ(Cpp::GetQualifiedName(std_ns), "std");
  EXPECT_EQ(Cpp::GetQualifiedName(std_string_class), "std::string");
  EXPECT_EQ(Cpp::GetQualifiedName(std_string_npos_var), "std::basic_string<char>::npos");
}

// GetNamed on a class scope must find inherited members per [class.qual].
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetNamedSearchesBaseClasses) {
  std::string code = R"(struct GNBase {
                          typedef int value_type;
                          int ivalue;
                        };
                        struct GNDerived : GNBase {};
                        struct GNGrandChild : GNDerived {};

                        struct GNLeft  { typedef int T; };
                        struct GNRight { typedef float T; };
                        struct GNBoth : GNLeft, GNRight {};
                        struct GNFwd;

                        template <typename T> struct GNTBase { typedef T type; };
                        template <typename T> struct GNT : GNTBase<T> {};
                        GNT<int> gnt_provider();
                       )";

  std::vector<const char*> interpreter_args = {"-include", "new"};
  TestFixture::CreateInterpreter(interpreter_args);
  Interp->declare(code);

  Cpp::DeclRef base = Cpp::GetNamed("GNBase", nullptr);
  Cpp::DeclRef derived = Cpp::GetNamed("GNDerived", nullptr);
  ASSERT_TRUE(base);
  ASSERT_TRUE(derived);

  Cpp::DeclRef vt = Cpp::GetNamed("value_type", derived);
  ASSERT_TRUE(vt);
  EXPECT_EQ(Cpp::GetQualifiedName(vt), "GNBase::value_type");
  EXPECT_EQ(vt, Cpp::GetNamed("value_type", base));
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetNamed("ivalue", derived)),
            "GNBase::ivalue");

  EXPECT_EQ(Cpp::GetNamed("value_type", Cpp::GetNamed("GNGrandChild", nullptr)),
            vt);

  // An ambiguous inherited name stays unresolved.
  EXPECT_FALSE(Cpp::GetNamed("T", Cpp::GetNamed("GNBoth", nullptr)));

  // A name absent from the class and all of its bases stays unresolved.
  EXPECT_FALSE(Cpp::GetNamed("no_such_member", derived));

  // A class with no definition reachable anywhere cannot be searched.
  EXPECT_FALSE(Cpp::GetNamed("value_type", Cpp::GetNamed("GNFwd", nullptr)));

  // A member of an uninstantiated specialization: complete it, then search.
  Cpp::DeclRef gnt = Cpp::GetScopeFromType(Cpp::GetFunctionReturnType(
      Cpp::FuncRef{Cpp::GetNamed("gnt_provider").data}));
  ASSERT_TRUE(gnt);
  Cpp::DeclRef gnt_type = Cpp::GetNamed("type", gnt);
  ASSERT_TRUE(gnt_type);
  EXPECT_EQ(Cpp::GetName(gnt_type), "type");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetNamedWithUsing) {
  // Each subcase covers one form of [namespace.udecl] / [namespace.udir].
  // GetNamed must look through the alias and return the original decl,
  // identified by canonical-decl identity.
  std::string code = R"(
    namespace N {
      class C {};
      int x;
      void f();
    }
    namespace M {
      using N::C;          // using-declaration: type
      using N::x;          // using-declaration: variable
      using N::f;          // using-declaration: function
    }
    namespace P {
      using namespace N;   // using-directive
    }
  )";

  TestFixture::CreateInterpreter();
  Interp->declare(code);

  Cpp::DeclRef ns_N = Cpp::GetNamed("N");
  Cpp::DeclRef ns_M = Cpp::GetNamed("M");
  Cpp::DeclRef ns_P = Cpp::GetNamed("P");
  ASSERT_TRUE(ns_N);
  ASSERT_TRUE(ns_M);
  ASSERT_TRUE(ns_P);

  Cpp::DeclRef N_C = Cpp::GetNamed("C", ns_N);
  Cpp::DeclRef N_x = Cpp::GetNamed("x", ns_N);
  Cpp::DeclRef N_f = Cpp::GetNamed("f", ns_N);
  ASSERT_TRUE(N_C);
  ASSERT_TRUE(N_x);
  ASSERT_TRUE(N_f);

  // using-declaration: GetNamed inside M should resolve through the
  // UsingShadowDecl to the original target in N.
  EXPECT_EQ(Cpp::GetNamed("C", ns_M), N_C)
      << "using N::C; GetNamed(\"C\", M) should return N::C";
  EXPECT_EQ(Cpp::GetNamed("x", ns_M), N_x)
      << "using N::x; GetNamed(\"x\", M) should return N::x";
  EXPECT_EQ(Cpp::GetNamed("f", ns_M), N_f)
      << "using N::f; GetNamed(\"f\", M) should return N::f";

  // using-directive: names in N are visible inside P; GetNamed should
  // surface them as the canonical decls in N.
  EXPECT_EQ(Cpp::GetNamed("C", ns_P), N_C)
      << "using namespace N; GetNamed(\"C\", P) should return N::C";
  EXPECT_EQ(Cpp::GetNamed("x", ns_P), N_x)
      << "using namespace N; GetNamed(\"x\", P) should return N::x";
  EXPECT_EQ(Cpp::GetNamed("f", ns_P), N_f)
      << "using namespace N; GetNamed(\"f\", P) should return N::f";

  // Transitive using-directive ([namespace.qual]): a namespace that does
  // not declare the name is searched through its using-directives, and
  // so are the namespaces they nominate, not just the first hop.
  Interp->declare(R"(
    namespace P2 { using namespace N; }
    namespace Q  { using namespace P2; }
  )");
  Cpp::DeclRef ns_Q = Cpp::GetNamed("Q");
  ASSERT_TRUE(ns_Q);
  EXPECT_EQ(Cpp::GetNamed("C", ns_Q), N_C)
      << "using namespace P2 (which uses N); GetNamed(\"C\", Q) "
         "should chase Q -> P2 -> N::C";

  // Ambiguous using-directives: two namespaces define the same name,
  // both made visible by sibling using-directives. GetNamed must
  // collapse the ambiguity to nullptr (the qualified lookup finds both
  // and GetNamed only returns a single result).
  Interp->declare(R"(
    namespace N3 { class C {}; }
    namespace AmbU { using namespace N; using namespace N3; }
  )");
  Cpp::DeclRef ns_Amb = Cpp::GetNamed("AmbU");
  ASSERT_TRUE(ns_Amb);
  EXPECT_EQ(Cpp::GetNamed("C", ns_Amb), nullptr)
      << "ambiguous using-directives must return nullptr, not silently "
         "pick one";

  // Qualified lookup does not search the enclosing scopes
  // ([namespace.qual]), also not when the namespace or one enclosing it
  // has a using-directive: neither Encl::enclosing_z nor Encl::Inner::C
  // is valid C++.
  Interp->declare(R"(
    int enclosing_z;
    namespace Encl {
      using namespace N;
      int encl_y;
      namespace Inner {}
    }
  )");
  Cpp::DeclRef ns_Encl = Cpp::GetNamed("Encl");
  ASSERT_TRUE(ns_Encl);
  Cpp::DeclRef ns_Inner = Cpp::GetNamed("Inner", ns_Encl);
  ASSERT_TRUE(ns_Inner);
  EXPECT_EQ(Cpp::GetNamed("C", ns_Encl), N_C);
  EXPECT_FALSE(Cpp::GetNamed("enclosing_z", ns_Encl));
  EXPECT_FALSE(Cpp::GetNamed("enclosing_z", ns_Inner));
  EXPECT_FALSE(Cpp::GetNamed("encl_y", ns_Inner));
  EXPECT_FALSE(Cpp::GetNamed("C", ns_Inner));
  EXPECT_FALSE(Cpp::GetScope("N", ns_Inner));

  // A hidden friend is not found by qualified lookup, so HF::g names the
  // one function declared at namespace scope, with or without a
  // using-directive in the namespace. Two functions declared at
  // namespace scope are an overload set, which GetNamed does not return.
  Interp->declare(R"(
    namespace HF {
      void g(int);
      void h(int);
      void h(double);
      struct A { friend void g(A); };
    }
    namespace HFU {
      using namespace N;
      void g(int);
      struct A { friend void g(A); };
    }
  )");
  for (const char* ns : {"HF", "HFU"}) {
    Cpp::DeclRef hidden_friend_ns = Cpp::GetNamed(ns);
    ASSERT_TRUE(hidden_friend_ns) << ns;
    Cpp::DeclRef g = Cpp::GetNamed("g", hidden_friend_ns);
    ASSERT_TRUE(g) << ns << "::g should not be hidden by the friend";
    EXPECT_EQ(Cpp::GetFunctionSignature(Cpp::FuncRef(g.data)),
              std::string("void ") + ns + "::g(int)");
  }
  EXPECT_FALSE(Cpp::GetNamed("h", Cpp::GetNamed("HF")));

  // Anonymous-namespace member visible at TU scope: Within=nullptr
  // takes the TUScope short-circuit, which runs unqualified lookup.
  // Pin that the short-circuit still finds the name (the qualified
  // retry never runs here).
  Interp->declare("namespace { int hidden_y = 42; }");
  EXPECT_TRUE(Cpp::GetNamed("hidden_y"))
      << "anonymous-namespace member should be visible at TU scope";
}

// A variable is not a scope to look a name up in.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetNamedParentNotAScope) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(Cpp::Declare("int gv = 1; int g2 = 2;"), 0);
  Cpp::DeclRef gv = Cpp::GetNamed("gv");
  ASSERT_TRUE(gv);
  EXPECT_TRUE(Cpp::GetNamed("g2"));
  EXPECT_FALSE(Cpp::GetNamed("g2", gv));
  EXPECT_TRUE(Cpp::IsVisibleName("g2"));
  EXPECT_FALSE(Cpp::IsVisibleName("g2", gv));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsVisibleName) {
  std::string code = R"(
    namespace N {
      int x;
      void f(int);
      void f(double);
    }
    namespace P { using namespace N; }
    namespace Q { int y; }
    using namespace P;
    int z;
  )";

  TestFixture::CreateInterpreter();
  Interp->declare(code);

  Cpp::DeclRef ns_N = Cpp::GetNamed("N");
  Cpp::DeclRef ns_P = Cpp::GetNamed("P");
  Cpp::DeclRef ns_Q = Cpp::GetNamed("Q");
  ASSERT_TRUE(ns_N);
  ASSERT_TRUE(ns_P);
  ASSERT_TRUE(ns_Q);

  // Direct members, including overload sets.
  EXPECT_TRUE(Cpp::IsVisibleName("x", ns_N));
  EXPECT_TRUE(Cpp::IsVisibleName("f", ns_N));
  // Through a using-directive, also from the global scope, where the
  // directive is transitive (global -> P -> N).
  EXPECT_TRUE(Cpp::IsVisibleName("x", ns_P));
  EXPECT_TRUE(Cpp::IsVisibleName("x"));
  EXPECT_TRUE(Cpp::IsVisibleName("f", Cpp::GetGlobalScope()));
  // Enclosing scopes are searched too.
  EXPECT_TRUE(Cpp::IsVisibleName("z", ns_Q));
  // Names not reachable by unqualified lookup.
  EXPECT_FALSE(Cpp::IsVisibleName("y"));
  EXPECT_FALSE(Cpp::IsVisibleName("y", ns_N));
  EXPECT_FALSE(Cpp::IsVisibleName("does_not_exist"));
  EXPECT_FALSE(Cpp::IsVisibleName("does_not_exist", ns_P));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetParentScope) {
  std::string code = R"(namespace N1 {
                        namespace N2 {
                          class C {
                            int i;
                            enum E { A, B };
                            struct S {};
                          };
                        }
                        }
                       )";

  TestFixture::CreateInterpreter();

  Interp->declare(code);
  Cpp::DeclRef ns_N1 = Cpp::GetNamed("N1");
  Cpp::DeclRef ns_N2 = Cpp::GetNamed("N2", ns_N1);
  Cpp::DeclRef cl_C = Cpp::GetNamed("C", ns_N2);
  Cpp::DeclRef int_i = Cpp::GetNamed("i", cl_C);
  Cpp::DeclRef en_E = Cpp::GetNamed("E", cl_C);
  Cpp::DeclRef en_A = Cpp::GetNamed("A", cl_C);
  Cpp::DeclRef en_B = Cpp::GetNamed("B", cl_C);

  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(ns_N1)), "");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(ns_N2)), "N1");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(cl_C)), "N1::N2");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(int_i)), "N1::N2::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(en_E)), "N1::N2::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(en_A)), "N1::N2::C::E");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(en_B)), "N1::N2::C::E");

  // A linkage spec is a transparent context, not a scope: the parent must be
  // the enclosing scope. This is the shape of namespace std in the MSVC CRT
  // headers, whose canonical declaration sits inside `extern "C++" { ... }`.
  Interp->declare(R"(
    extern "C++" { namespace NLnk { } }
    namespace NLnk { class InLnk {}; }
    extern "C" { namespace NC { class InC {}; } }
  )");
  Cpp::DeclRef ns_NLnk = Cpp::GetNamed("NLnk");
  Cpp::DeclRef cl_InLnk = Cpp::GetNamed("InLnk", ns_NLnk);
  Cpp::DeclRef ns_NC = Cpp::GetNamed("NC");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetParentScope(cl_InLnk)), "NLnk");
  EXPECT_EQ(Cpp::GetParentScope(ns_NLnk).data,
            Cpp::GetParentScope(ns_N1).data)
      << "parent of a namespace declared in a linkage spec should be the TU";
  EXPECT_EQ(Cpp::GetParentScope(ns_NC).data, Cpp::GetParentScope(ns_N1).data)
      << "parent of a namespace declared in extern \"C\" should be the TU";
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetScopeFromType) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    namespace N {
    class C {};
    struct S {};
    typedef C T;
    enum E {};
    }

    N::C c;

    N::S s;

    int i;

    N::T t;

    N::E e;

    N::C myFunc();
  )";

  GetAllTopLevelDecls(code, Decls);
  QualType QT1 = llvm::dyn_cast<VarDecl>(Decls[1])->getType();
  QualType QT2 = llvm::dyn_cast<VarDecl>(Decls[2])->getType();
  QualType QT3 = llvm::dyn_cast<VarDecl>(Decls[3])->getType();
  QualType QT4 = llvm::dyn_cast<VarDecl>(Decls[4])->getType();
  QualType QT5 = llvm::dyn_cast<VarDecl>(Decls[5])->getType();
  QualType QT6 = llvm::dyn_cast<FunctionDecl>(Decls[6])->getReturnType();
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromType(QT1.getAsOpaquePtr())),
          "N::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromType(QT2.getAsOpaquePtr())),
          "N::S");
  EXPECT_FALSE(Cpp::GetScopeFromType(QT3.getAsOpaquePtr()));
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromType(QT4.getAsOpaquePtr())),
          "N::C");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromType(QT5.getAsOpaquePtr())),
            "N::E");
  EXPECT_EQ(Cpp::GetQualifiedName(Cpp::GetScopeFromType(QT6.getAsOpaquePtr())),
            "N::C");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetNumBases) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    class A {};
    class B : virtual public A {};
    class C : virtual public A {};
    class D : public B, public C {};
    class E : public D {};
    class NoDef;

    template<typename T, int N>
    struct Klass : public A {
        T t{N};
    };

    typedef Klass<int, 1> TKlass;
  )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_EQ(Cpp::GetNumBases(Decls[0]), 0);
  EXPECT_EQ(Cpp::GetNumBases(Decls[1]), 1);
  EXPECT_EQ(Cpp::GetNumBases(Decls[2]), 1);
  EXPECT_EQ(Cpp::GetNumBases(Decls[3]), 2);
  EXPECT_EQ(Cpp::GetNumBases(Decls[4]), 1);
  // FIXME: Perhaps we should have a special number or error out as this
  // operation is not well defined if a class has no definition.
  EXPECT_EQ(Cpp::GetNumBases(Decls[5]), 0);
  EXPECT_EQ(Cpp::GetNumBases(Cpp::GetUnderlyingScope(Decls[7])), 1);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetBaseClass) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    class A {};
    class B : virtual public A {};
    class C : virtual public A {};
    class D : public B, public C {};
    class E : public D {};

    template <typename T>
    class TC1 {};

    template <typename T>
    class TC2 : TC1 <T> {};

    template <typename T>
    class TC3 :public A {};

    TC2<A> var;
    TC3<A> var1;
    int a;
  )";

  GetAllTopLevelDecls(code, Decls);

  auto get_base_class_name = [](Decl *D, int i) {
      return Cpp::GetQualifiedName(Cpp::GetBaseClass(D, i));
  };

  EXPECT_EQ(get_base_class_name(Decls[1], 0), "A");
  EXPECT_EQ(get_base_class_name(Decls[2], 0), "A");
  EXPECT_EQ(get_base_class_name(Decls[3], 0), "B");
  EXPECT_EQ(get_base_class_name(Decls[3], 1), "C");
  EXPECT_EQ(get_base_class_name(Decls[4], 0), "D");
  EXPECT_EQ(get_base_class_name(Decls[10], 0), "<unnamed>");

  auto VD = Cpp::GetNamed("var");
  auto VT = Cpp::GetVariableType(VD);
  auto TC2_A_Decl = Cpp::GetScopeFromType(VT);
  auto TC1_A_Decl = Cpp::GetBaseClass(TC2_A_Decl, 0);
  EXPECT_EQ(Cpp::GetCompleteName(TC1_A_Decl), "TC1<A>");

  auto VD1 = Cpp::GetNamed("var1");
  auto VT1 = Cpp::GetVariableType(VD1);
  auto TC3_A_Decl = Cpp::GetScopeFromType(VT1);
  auto A_class = Cpp::GetBaseClass(TC3_A_Decl, 0);
  EXPECT_EQ(Cpp::GetCompleteName(A_class), "A");
}

namespace {
// Mimics ROOT's runtime-dictionary autoloading: the interpreter knows a
// class only as a forward declaration (as injected by a non-ACLiC
// dictionary), and the definition is materialized lazily through the
// external source when Sema asks to complete the type. Reproduces
// https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/issues/1289,
// where cppjit built the Python proxy from the incomplete declaration and
// silently dropped the entire base hierarchy.
class LazyDefinitionSource : public clang::ExternalASTSource {
public:
  explicit LazyDefinitionSource(std::map<std::string, std::string> Defs)
      : Pending(std::move(Defs)) {}

  void CompleteType(clang::TagDecl* Tag) override {
    auto It = Pending.find(Tag->getName().str());
    if (It == Pending.end())
      return;
    // Erase before declaring: Declare re-enters Sema, which may ask again.
    std::string Code = std::move(It->second);
    Pending.erase(It);
    Cpp::Declare(Code.c_str());
  }

private:
  std::map<std::string, std::string> Pending;
};

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetBasesOfLazilyDefinedClass) {
  TestFixture::CreateInterpreter();
  Cpp::Declare("class LateBoundBase {};"
               "class LateBoundDerived;"
               "class LateBoundOther;");
  Cpp::DeclRef Derived = Cpp::GetNamed("LateBoundDerived");
  Cpp::DeclRef Other = Cpp::GetNamed("LateBoundOther");
  ASSERT_TRUE(Derived);
  ASSERT_TRUE(Other);
  ASSERT_FALSE(Cpp::IsComplete(Derived));
  ASSERT_FALSE(Cpp::IsComplete(Other));

  // RequireCompleteTypeImpl consults the ASTContext's external source, not
  // Sema's; the IntrusiveRefCntPtr hands ownership to the context, which
  // releases the source at interpreter teardown.
  ASTContext& Ctx = Interp->getCI()->getASTContext();
  if (Ctx.getExternalSource())
    GTEST_SKIP() << "Interpreter already has an external source installed";
  Ctx.setExternalSource(llvm::IntrusiveRefCntPtr<clang::ExternalASTSource>(
      new LazyDefinitionSource(
          {{"LateBoundDerived",
            "class LateBoundDerived : public LateBoundBase {};"},
           {"LateBoundOther",
            "class LateBoundOther : public LateBoundBase {};"}})));

  // Sema only routes a type to the external source when the declaration is
  // marked as externally stored (as deserialized autoload stubs are). The
  // AST drops that mark once the external source was asked for the lexical
  // contents, which may happen while another class is materialized, so
  // mark each class right before it is first queried.
  auto MarkAsAutoloadStub = [](Cpp::DeclRef Fwd) {
    for (auto* RD : Cpp::unwrap<clang::TagDecl>(Fwd)->redecls())
      RD->setHasExternalLexicalStorage();
  };

  // Without resolving the definition through Sema, both queries operated
  // on the forward declaration and saw an empty base list. Each class is
  // first queried through a different entry point, so that each of them
  // has to complete the type on its own.
  MarkAsAutoloadStub(Derived);
  EXPECT_EQ(Cpp::GetNumBases(Derived), 1U);
  EXPECT_TRUE(Cpp::IsComplete(Derived));
  Cpp::DeclRef Base = Cpp::GetBaseClass(Derived, 0);
  ASSERT_TRUE(Base);
  EXPECT_EQ(Cpp::GetQualifiedName(Base), "LateBoundBase");

  MarkAsAutoloadStub(Other);
  Base = Cpp::GetBaseClass(Other, 0);
  ASSERT_TRUE(Base);
  EXPECT_EQ(Cpp::GetQualifiedName(Base), "LateBoundBase");
  EXPECT_TRUE(Cpp::IsComplete(Other));
  EXPECT_EQ(Cpp::GetNumBases(Other), 1U);
  EXPECT_FALSE(Cpp::GetBaseClass(Other, 1));
}
} // namespace

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsSubclass) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    class A {};
    class B : virtual public A {};
    class C : virtual public A {};
    class D : public B, public C {};
    class E : public D {};
    void check();
  )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_TRUE(Cpp::IsSubclass(Decls[0], Decls[0]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[1], Decls[0]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[2], Decls[0]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[3], Decls[0]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[4], Decls[0]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[0], Decls[1]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[1], Decls[1]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[2], Decls[1]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[3], Decls[1]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[4], Decls[1]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[0], Decls[2]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[1], Decls[2]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[2], Decls[2]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[3], Decls[2]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[4], Decls[2]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[0], Decls[3]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[1], Decls[3]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[2], Decls[3]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[3], Decls[3]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[4], Decls[3]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[0], Decls[4]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[1], Decls[4]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[2], Decls[4]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[3], Decls[4]));
  EXPECT_TRUE(Cpp::IsSubclass(Decls[4], Decls[4]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[4], Decls[5]));
  EXPECT_FALSE(Cpp::IsSubclass(Decls[4], nullptr));
}

// IsSubclass deliberately ignores access specifiers so bindings can pass
// objects across non-public bases - except between two instantiations of the
// same class template, where non-public derivation is a recursive
// implementation detail (MSVC's std::tuple derives privately from the tuple
// of its tail) and acceptance would reinterpret a tuple as its own tail.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IsSubclassSameTemplate) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    struct PrivBase { int b; };
    struct PrivDerived : private PrivBase {};

    template <typename... Ts> struct RTup;
    template <> struct RTup<> {};
    template <typename H, typename... Ts>
    struct RTup<H, Ts...> : private RTup<Ts...> { H head; };

    template <typename... Ts> struct PubTup;
    template <> struct PubTup<> {};
    template <typename H, typename... Ts>
    struct PubTup<H, Ts...> : public PubTup<Ts...> { H head; };

    RTup<double, int, char> rt3;
    RTup<int, char> rt2;
    PubTup<double, int> pt2;
    PubTup<int> pt1;
  )";

  GetAllTopLevelDecls(code, Decls);

  auto scope_of = [](const char* var) {
    return Cpp::GetScopeFromType(Cpp::GetVariableType(Cpp::GetNamed(var)));
  };
  Cpp::DeclRef rt3 = scope_of("rt3");
  Cpp::DeclRef rt2 = scope_of("rt2");
  Cpp::DeclRef pt2 = scope_of("pt2");
  Cpp::DeclRef pt1 = scope_of("pt1");
  ASSERT_TRUE(rt3);
  ASSERT_TRUE(rt2);
  ASSERT_TRUE(pt2);
  ASSERT_TRUE(pt1);

  // Distinct classes keep the access-blind behavior.
  EXPECT_TRUE(Cpp::IsSubclass(Cpp::GetScope("PrivDerived"),
                              Cpp::GetScope("PrivBase")));

  // Same template, public derivation chain: still a subclass.
  EXPECT_TRUE(Cpp::IsSubclass(pt2, pt1));

  // Same template, only a private path: a tuple is not its own tail.
  EXPECT_FALSE(Cpp::IsSubclass(rt3, rt2));

  // Identity between same-template handles is unaffected.
  EXPECT_TRUE(Cpp::IsSubclass(rt3, rt3));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetBaseClassOffset) {
  std::vector<Decl *> Decls;
#define Stringify(s) Stringifyx(s)
#define Stringifyx(...) #__VA_ARGS__
#define CODE                                                    \
  struct A { int m_a; };                                         \
  struct B { int m_b; };                                         \
  struct C : virtual A, virtual B { int m_c; };                  \
  struct D : virtual A, virtual B, public C { int m_d; };        \
  struct E : public A, public B { int m_e; };                    \
  struct F : public A { int m_f; };                              \
  struct G : public F { int m_g; };

CODE;

  GetAllTopLevelDecls(Stringify(CODE), Decls);
#undef Stringifyx
#undef Stringify
#undef CODE

  std::unique_ptr<C> c(new C());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[2], Decls[0]),
            (char*)(A*)c.get() - (char*)c.get());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[2], Decls[1]),
            (char*)(B*)c.get() - (char*)c.get());

  std::unique_ptr<D> d(new D());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[3], Decls[0]),
            (char*)(A*)d.get() - (char*)d.get());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[3], Decls[1]),
            (char*)(B*)d.get() - (char*)d.get());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[3], Decls[2]),
            (char*)(C*)d.get() - (char*)d.get());

  std::unique_ptr<E> e(new E());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[4], Decls[0]),
            (char*)(A*)e.get() - (char*)e.get());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[4], Decls[1]),
            (char*)(B*)e.get() - (char*)e.get());

  std::unique_ptr<G> g(new G());
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[6], Decls[0]),
            (char*)(A*)g.get() - (char*)g.get());
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetBaseClassOffsetWithAddress) {
  std::vector<Decl*> Decls;
  // Layout fixtures own no resources and do not need custom copy/move members.
  // NOLINTBEGIN(cppcoreguidelines-special-member-functions)
#define Stringify(s) Stringifyx(s)
#define Stringifyx(...) #__VA_ARGS__
#define CODE                                                                   \
  struct VB {                                                                  \
    int m_vb;                                                                  \
  };                                                                           \
  struct IC {                                                                  \
    int m_ic;                                                                  \
  };                                                                           \
  struct Pad {                                                                 \
    std::array<int, 2> padding;                                                \
  };                                                                           \
  struct M : Pad, IC {                                                         \
    int m_m;                                                                   \
  };                                                                           \
  struct Lead {                                                                \
    virtual ~Lead() = default;                                                 \
    std::array<long, 2> padding;                                               \
  };                                                                           \
  struct VD2 : Lead, virtual VB {                                              \
    int m_vd2;                                                                 \
  };                                                                           \
  struct ID3 : Lead, virtual M {                                               \
    int m_id3;                                                                 \
  };                                                                           \
  struct NearlyEmpty {                                                         \
    virtual ~NearlyEmpty() = default;                                          \
    virtual int id() const { return 42; }                                      \
  };                                                                           \
  struct WithVCalls : virtual NearlyEmpty {                                    \
    int value;                                                                 \
    int id() const override { return 7; }                                      \
  };

  CODE;
  // NOLINTEND(cppcoreguidelines-special-member-functions)
  GetAllTopLevelDecls(Stringify(CODE), Decls, false, {"-include", "array"});
#undef Stringifyx
#undef Stringify
#undef CODE

  // These complete types exist only in the host, not in the interpreter.
  // Other also exists solely for its layout and owns no resources.
  struct Other { // NOLINT(cppcoreguidelines-special-member-functions)
    virtual ~Other() = default;
    std::array<long, 100> padding;
  };
  struct Hidden : Other, VD2 {
    long value;
  };
  struct Hidden3 : Other, ID3 {
    long value;
  };
  struct First : virtual NearlyEmpty {};
  struct HiddenCalls : First, WithVCalls {
    long value;
    [[nodiscard]] int id() const override { return WithVCalls::id(); }
  };

  Hidden hidden;
  VD2* p = &hidden;
  int64_t expected = (char*)(VB*)p - (char*)p;
  ASSERT_NE(Cpp::GetBaseClassOffset(Decls[5], Decls[0]), expected);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[5], Decls[0], p), expected);

  // The last part of ID3 -> virtual M -> IC has a nonzero non-virtual offset.
  Hidden3 hidden3;
  ID3* p3 = &hidden3;
  int64_t expected_ic = (char*)(IC*)p3 - (char*)p3;
  ASSERT_NE(Cpp::GetBaseClassOffset(Decls[6], Decls[1]), expected_ic);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[6], Decls[1], p3), expected_ic);

  // Preserve the static behavior for ordinary bases and the same class.
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[5], Decls[4], p),
            (char*)(Lead*)p - (char*)p);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[5], Decls[5], p), 0);

  // A complete VD2 has a nonzero vbptr offset on Microsoft targets.
  VD2 complete;
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[5], Decls[0], &complete),
            Cpp::GetBaseClassOffset(Decls[5], Decls[0]));
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[5], Decls[0], &complete),
            (char*)(VB*)&complete - (char*)&complete);

  // A nearly-empty virtual base introduces vcall slots on Itanium targets.
  // It can precede the WithVCalls subobject, requiring a signed offset.
  HiddenCalls hidden_calls;
  WithVCalls* pc = &hidden_calls;
  EXPECT_EQ(pc->id(), 7);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Decls[8], Decls[7], pc),
            (char*)(NearlyEmpty*)pc - (char*)pc);
}

// There is no offset of a class that is not a base, or that is a base twice.
TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetBaseClassOffsetNotABase) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(Cpp::Declare(R"(
    struct A { int a; };
    struct U { int u; };
    struct B : A {};
    struct C : A {};
    struct D : B, C {};
    struct F;
    struct F {};
    struct G : F {};
  )"),
            0);
  Cpp::DeclRef A = Cpp::GetNamed("A");
  Cpp::DeclRef B = Cpp::GetNamed("B");
  Cpp::DeclRef C = Cpp::GetNamed("C");
  Cpp::DeclRef D = Cpp::GetNamed("D");
  // GetNamed answers the first declaration of F, not its definition.
  Cpp::DeclRef FirstF = Cpp::GetNamed("F");
  Cpp::DeclRef DefF = Cpp::GetOrForceDefinition(FirstF);
  ASSERT_NE(FirstF.data, DefF.data);
  EXPECT_EQ(Cpp::GetBaseClassOffset(FirstF, DefF), 0);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Cpp::GetNamed("G"), DefF), 0);
  EXPECT_EQ(Cpp::GetBaseClassOffset(Cpp::GetNamed("U"), A), -1);
  EXPECT_EQ(Cpp::GetBaseClassOffset(A, B), -1);
  EXPECT_EQ(Cpp::GetBaseClassOffset(D, A), -1);
  EXPECT_EQ(Cpp::GetBaseClassOffset(D, B), 0);
  EXPECT_EQ(Cpp::GetBaseClassOffset(D, C), (int64_t)sizeof(int));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetAllCppNames) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    class A { int a; };
    class B { int b; };
    class C : public A, public B { int c; };
    class D : public A, public B, public C { int d; };
    namespace N {
      class A { int a; };
      class B { int b; };
      class C : public A, public B { int c; };
      class D : public A, public B, public C { int d; };
    }
    void myfunc() {
      int a;
    }
  )";

  std::vector<const char*> interpreter_args = {"-Wno-inaccessible-base"};

  GetAllTopLevelDecls(code, Decls, /*filter_implicitGenerated=*/false,
                      interpreter_args);

  auto test_get_all_cpp_names =
      [](Decl* D, const std::vector<std::string>& truth_names) {
        std::set<std::string> names;
        Cpp::GetAllCppNames(D, names);
        EXPECT_EQ(names.size(), truth_names.size());

        for (unsigned i = 0; i < truth_names.size() && i < names.size(); i++) {
          EXPECT_TRUE(names.find(truth_names[i]) != names.end());
        }
      };

  test_get_all_cpp_names(Decls[0], {"a"});
  test_get_all_cpp_names(Decls[1], {"b"});
  test_get_all_cpp_names(Decls[2], {"c"});
  test_get_all_cpp_names(Decls[3], {"d"});
  test_get_all_cpp_names(Decls[4], {"A", "B", "C", "D"});
  test_get_all_cpp_names(Decls[5], {});
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_InstantiateNNTPClassTemplate) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    template <int N>
    struct Factorial {
      enum { value = N * Factorial<N - 1>::value };
    };

    template <>
    struct Factorial<0> {
      enum { value = 1 };
    };)";

  GetAllTopLevelDecls(code, Decls);

  ASTContext &C = Interp->getCI()->getASTContext();
  Cpp::TypeRef IntTy = C.IntTy.getAsOpaquePtr();
  std::vector<Cpp::TemplateArgInfo> args1 = {{IntTy.data, "5"}};
  EXPECT_TRUE(Cpp::InstantiateTemplate(Decls[0], args1));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_InstantiateVarTemplate) {
  std::vector<Decl*> Decls;
  std::string code = R"(
template<class T> constexpr T pi = T(3.1415926535897932385L);
)";

  GetAllTopLevelDecls(code, Decls);
  ASTContext& C = Interp->getCI()->getASTContext();

  std::vector<Cpp::TemplateArgInfo> args1 = {C.IntTy.getAsOpaquePtr()};
  auto Instance1 = Cpp::InstantiateTemplate(Decls[0], args1);
  EXPECT_TRUE(isa<VarDecl>(Cpp::unwrap<Decl>(Instance1)));
  auto* VD = cast<VarTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance1));
  VarTemplateDecl* VDTD1 = VD->getSpecializedTemplate();
  EXPECT_TRUE(VDTD1->isThisDeclarationADefinition());
  TemplateArgument TA1 = (*VD->getTemplateArgsAsWritten())[0].getArgument();
  EXPECT_TRUE(TA1.getAsType()->isIntegerType());
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_InstantiateFunctionTemplate) {
  std::vector<Decl*> Decls;
  std::string code = R"(
template<typename T> T TrivialFnTemplate() { return T(); }
)";

  GetAllTopLevelDecls(code, Decls);
  ASTContext& C = Interp->getCI()->getASTContext();

  std::vector<Cpp::TemplateArgInfo> args1 = {C.IntTy.getAsOpaquePtr()};
  auto Instance1 = Cpp::InstantiateTemplate(Decls[0], args1);
  EXPECT_TRUE(isa<FunctionDecl>(Cpp::unwrap<Decl>(Instance1)));
  FunctionDecl* FD = cast<FunctionDecl>(Cpp::unwrap<Decl>(Instance1));
  FunctionDecl* FnTD1 = FD->getTemplateInstantiationPattern();
  EXPECT_TRUE(FnTD1->isThisDeclarationADefinition());
  TemplateArgument TA1 = FD->getTemplateSpecializationArgs()->get(0);
  EXPECT_TRUE(TA1.getAsType()->isIntegerType());
}

TYPED_TEST(CPPINTEROP_TEST_MODE,
           ScopeReflection_InstantiateTemplateFunctionFromString) {
  std::vector<const char*> interpreter_args = {"-include", "new"};
  TestFixture::CreateInterpreter(interpreter_args);
  std::string code = R"(#include <memory>)";
  Interp->process(code);
  const char* str = "std::make_unique<int,int>";
  auto* Instance1 =
      Cpp::unwrap<Decl>(Cpp::InstantiateTemplateFunctionFromString(str));
  EXPECT_TRUE(Instance1);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_InstantiateTemplate) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    template<typename T>
    class AllDefault {
    public:
      AllDefault(int val) : m_t(val) {}
      template<int aap=1, int noot=2>
      int do_stuff() { return m_t+aap+noot; }

    public:
      T m_t;
    };

    template<typename T = int>
    class C0 {
    public:
      C0(T val) : m_t(val) {}
      template<int aap=1, int noot=2>
      T do_stuff() { return m_t+aap+noot; }

    public:
      T m_t;
    };

    template<typename T, typename R = C0<T>>
    class C1 {
    public:
      C1(const R & val = R()) : m_t(val.m_t) {}
      template<int aap=1, int noot=2>
      T do_stuff() { return m_t+aap+noot; }

    public:
      T m_t;
    };

    template<typename T, unsigned N>
    class C2{};
  )";

  GetAllTopLevelDecls(code, Decls);
  ASTContext &C = Interp->getCI()->getASTContext();

  std::vector<Cpp::TemplateArgInfo> args1 = {C.IntTy.getAsOpaquePtr()};
  auto Instance1 = Cpp::InstantiateTemplate(Decls[0], args1);
  EXPECT_TRUE(
      isa<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance1)));
  auto* CTSD1 =
      cast<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance1));
  EXPECT_TRUE(CTSD1->hasDefinition());
  TemplateArgument TA1 = CTSD1->getTemplateArgs().get(0);
  EXPECT_TRUE(TA1.getAsType()->isIntegerType());
  EXPECT_TRUE(CTSD1->hasDefinition());

  auto Instance2 = Cpp::InstantiateTemplate(Decls[1], {});
  EXPECT_TRUE(
      isa<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance2)));
  auto* CTSD2 =
      cast<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance2));
  EXPECT_TRUE(CTSD2->hasDefinition());
  TemplateArgument TA2 = CTSD2->getTemplateArgs().get(0);
  EXPECT_TRUE(TA2.getAsType()->isIntegerType());

  std::vector<Cpp::TemplateArgInfo> args3 = {C.IntTy.getAsOpaquePtr()};
  auto Instance3 = Cpp::InstantiateTemplate(Decls[2], args3);
  EXPECT_TRUE(
      isa<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance3)));
  auto* CTSD3 =
      cast<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance3));
  EXPECT_TRUE(CTSD3->hasDefinition());
  TemplateArgument TA3_0 = CTSD3->getTemplateArgs().get(0);
  TemplateArgument TA3_1 = CTSD3->getTemplateArgs().get(1);
  EXPECT_TRUE(TA3_0.getAsType()->isIntegerType());
  EXPECT_TRUE(Cpp::IsRecordType(TA3_1.getAsType().getAsOpaquePtr()));

  std::vector<Cpp::FuncRef> Inst3_methods;
  Cpp::GetClassMethods(Instance3, Inst3_methods);
  EXPECT_EQ(Cpp::GetFunctionSignature(Inst3_methods[0]),
            "C1<int>::C1(const C0<int> &val)");

  std::vector<Cpp::TemplateArgInfo> args4 = {C.IntTy.getAsOpaquePtr(),
                                               {C.IntTy.getAsOpaquePtr(), "3"}};
  auto Instance4 = Cpp::InstantiateTemplate(Decls[3], args4);

  EXPECT_TRUE(
      isa<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance4)));
  auto* CTSD4 =
      cast<ClassTemplateSpecializationDecl>(Cpp::unwrap<Decl>(Instance4));
  EXPECT_TRUE(CTSD4->hasDefinition());
  TemplateArgument TA4_0 = CTSD4->getTemplateArgs().get(0);
  TemplateArgument TA4_1 = CTSD4->getTemplateArgs().get(1);
  EXPECT_TRUE(TA4_0.getAsType()->isIntegerType());
  EXPECT_TRUE(TA4_1.getAsIntegral() == 3);
}

// A class template that does not instantiate must not fail the next input.
TYPED_TEST(CPPINTEROP_TEST_MODE,
           ScopeReflection_InstantiateTemplate_ErrorDoesNotStick) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(
      Cpp::Declare("template <class T> struct Bad { typename T::nope x; };"),
      0);
  std::vector<Cpp::TemplateArgInfo> args = {Cpp::GetType("int").data};
  // Capture the error: on Windows, MSBuild fails the test step for an
  // error-like line in its output.
  testing::internal::CaptureStderr();
  Cpp::InstantiateTemplate(Cpp::GetNamed("Bad"), args);
  std::string err = testing::internal::GetCapturedStderr();
  EXPECT_NE(err.find("Bad<int>"), std::string::npos);
  EXPECT_EQ(Cpp::Declare("int after_bad = 1;"), 0);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetClassTemplateArgs) {
  std::vector<Decl*> Decls;
  std::string code = R"(
        template<typename _Signature>
        class function;

        template<typename _Res, typename... _ArgTypes>
        class function<_Res(_ArgTypes...)> {};

        function<int(int)> f;
    )";

  GetAllTopLevelDecls(code, Decls);

  Cpp::DeclRef f = Cpp::GetScopeFromType(Cpp::GetVariableType(Decls.back()));
  EXPECT_TRUE(f);

  std::vector<Cpp::TemplateArgInfo> tmpl_args;
  Cpp::GetClassTemplateArgs(f, tmpl_args);
  EXPECT_EQ(tmpl_args.size(), 1);

  EXPECT_EQ(Cpp::GetTypeAsString(tmpl_args[0].m_Type), "int (int)");

  tmpl_args.clear();
  Cpp::GetClassTemplateInstantiationArgs(f, tmpl_args);
  EXPECT_EQ(tmpl_args.size(), 2);

  EXPECT_EQ(Cpp::GetTypeAsString(tmpl_args[0].m_Type), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(tmpl_args[1].m_Type), "int");
}

TYPED_TEST(CPPINTEROP_TEST_MODE,
           ScopeReflection_GetClassTemplateInstantiationArgs) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    template<typename ...T> struct __Cppyy_AppendTypesSlow {};
    __Cppyy_AppendTypesSlow<int, float, double> v1;
    __Cppyy_AppendTypesSlow<int> v2;
    __Cppyy_AppendTypesSlow<> v3;
  )";

  GetAllTopLevelDecls(code, Decls);

  auto v1 = Cpp::GetNamed("v1");
  auto v2 = Cpp::GetNamed("v2");
  auto v3 = Cpp::GetNamed("v3");
  EXPECT_TRUE(v1 && v2 && v3);

  auto v1_class = Cpp::GetScopeFromType(Cpp::GetVariableType(v1));
  auto v2_class = Cpp::GetScopeFromType(Cpp::GetVariableType(v2));
  auto v3_class = Cpp::GetScopeFromType(Cpp::GetVariableType(v3));
  EXPECT_TRUE(v1_class && v2_class && v3_class);

  std::vector<Cpp::TemplateArgInfo> instance_types;

  Cpp::GetClassTemplateInstantiationArgs(v1_class, instance_types);
  EXPECT_TRUE(instance_types.size() == 3);

  instance_types.clear();

  Cpp::GetClassTemplateInstantiationArgs(v2_class, instance_types);
  EXPECT_TRUE(instance_types.size() == 1);

  instance_types.clear();

  Cpp::GetClassTemplateInstantiationArgs(v3_class, instance_types);
  EXPECT_TRUE(instance_types.size() == 0);

  // Null or non-specialization decls must degrade to "no args", not crash
  // (a silently-failed trampoline instantiation reaches here with null).
  instance_types.clear();
  Cpp::GetClassTemplateInstantiationArgs(nullptr, instance_types);
  EXPECT_TRUE(instance_types.empty());
  Cpp::GetClassTemplateInstantiationArgs(v1, instance_types); // a VarDecl
  EXPECT_TRUE(instance_types.empty());
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_IncludeVector) {
  std::string code = R"(
    #include <vector>
    #include <iostream>
  )";
  std::vector<const char*> interpreter_args = {"-include", "new"};
  TestFixture::CreateInterpreter(interpreter_args);
  Interp->declare(code);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, ScopeReflection_GetOperator) {

  TestFixture::CreateInterpreter();

  std::string code = R"(
    class MyClass {
    public:
        int x;
        MyClass(int x) : x(x) {}
    };

    MyClass operator-(MyClass lhs, MyClass rhs) {
        return MyClass(lhs.x - rhs.x);
    }

    MyClass operator+(MyClass lhs, MyClass rhs) {
        return MyClass(lhs.x + rhs.x);
    }

    namespace extra_ops {

    MyClass operator+(MyClass lhs, int rhs) {
        return MyClass(lhs.x + rhs);
    }

    MyClass operator+(int lhs, MyClass rhs) {
        return MyClass(lhs + rhs.x);
    }

    MyClass operator~(MyClass self) {
        return MyClass(-self.x);
    }

    }
  )";

  Cpp::Declare(code.c_str());

  std::vector<Cpp::FuncRef> ops;

  Cpp::GetOperator(Cpp::GetGlobalScope(), Cpp::Operator::OP_Plus, ops);
  EXPECT_EQ(ops.size(), 1);
  ops.clear();

  Cpp::GetOperator(Cpp::GetGlobalScope(), Cpp::Operator::OP_Minus, ops);
  EXPECT_EQ(ops.size(), 1);
  ops.clear();

  Cpp::GetOperator(Cpp::GetGlobalScope(), Cpp::Operator::OP_Star, ops);
  EXPECT_EQ(ops.size(), 0);
  ops.clear();

  // operators defined within a namespace
  Cpp::GetOperator(Cpp::GetScope("extra_ops"), Cpp::Operator::OP_Plus, ops);
  EXPECT_EQ(ops.size(), 2);
  ops.clear();

  // unary operator
  Cpp::GetOperator(Cpp::GetScope("extra_ops"), Cpp::Operator::OP_Tilde, ops);
  EXPECT_EQ(ops.size(), 1);
  ops.clear();

  Cpp::GetOperator(Cpp::GetScope("extra_ops"), Cpp::Operator::OP_Tilde, ops,
                   Cpp::OperatorArity::kUnary);
  EXPECT_EQ(ops.size(), 1);
  ops.clear();

  Cpp::GetOperator(Cpp::GetScope("extra_ops"), Cpp::Operator::OP_Tilde, ops,
                   Cpp::OperatorArity::kBinary);
  EXPECT_EQ(ops.size(), 0);

  std::string inheritance_code = R"(
  struct Parent {
    int x;
    Parent(int x) : x(x) {}
    Parent operator+(const Parent& other) {
      return Parent(x + other.x);
    }
  };

  struct Child : Parent {
    Child(int x) : Parent(x) {}
    Child operator-(const Child& other) {
      return Child(x - other.x);
    }
  };
  )";
  Cpp::Declare(inheritance_code.c_str());

  ops.clear();
  Cpp::GetOperator(Cpp::GetScope("Child"), Cpp::Operator::OP_Plus, ops);
  EXPECT_EQ(ops.size(), 1);

  ops.clear();
  Cpp::GetOperator(Cpp::GetScope("Child"), Cpp::Operator::OP_Minus, ops);
  EXPECT_EQ(ops.size(), 1);
}
