#include "Utils.h"

#include "CppInterOp/CppInterOp.h"
#include "CppInterOp/CppInterOpTypes.h"

#include "clang/AST/ASTContext.h"
#include "clang/Basic/Version.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Sema/Sema.h"

#include "gtest/gtest.h"

#include <cstdint>

using namespace TestUtils;
using namespace llvm;
using namespace clang;

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetTypeAsString) {
  std::vector<Decl *> Decls;
  std::string code = R"(
    namespace N {
    class C {};
    struct S {};
    }

    N::C c;

    N::S s;

    int i;

    char ch = 'c';
    char & ch_r = ch;
    const char *ch_cp = "Hello!";
    char ch_arr[4];

  )";

  GetAllTopLevelDecls(code, Decls);
  QualType QT1 = llvm::dyn_cast<VarDecl>(Decls[1])->getType();
  QualType QT2 = llvm::dyn_cast<VarDecl>(Decls[2])->getType();
  QualType QT3 = llvm::dyn_cast<VarDecl>(Decls[3])->getType();
  QualType QT4 = llvm::dyn_cast<VarDecl>(Decls[4])->getType();
  QualType QT5 = llvm::dyn_cast<VarDecl>(Decls[5])->getType();
  QualType QT6 = llvm::dyn_cast<VarDecl>(Decls[6])->getType();
  QualType QT7 = llvm::dyn_cast<VarDecl>(Decls[7])->getType();
  EXPECT_EQ(Cpp::GetTypeAsString(QT1.getAsOpaquePtr()),
          "N::C");
  EXPECT_EQ(Cpp::GetTypeAsString(QT2.getAsOpaquePtr()),
          "N::S");
  EXPECT_EQ(Cpp::GetTypeAsString(QT3.getAsOpaquePtr()), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(QT4.getAsOpaquePtr()), "char");
  EXPECT_EQ(Cpp::GetTypeAsString(QT5.getAsOpaquePtr()), "char &");
  EXPECT_EQ(Cpp::GetTypeAsString(QT6.getAsOpaquePtr()), "const char *");
  EXPECT_EQ(Cpp::GetTypeAsString(QT7.getAsOpaquePtr()), "char[4]");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetSizeOfType) {
  std::vector<Decl *> Decls;
  std::string code =  R"(
    struct S {
      int a;
      double b;
    };

    char ch;
    int n;
    double d;
    S s;
    struct FwdDecl;
    FwdDecl *f;
    )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetVariableType(Decls[1])), 1);
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetVariableType(Decls[2])), 4);
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetVariableType(Decls[3])), 8);
  struct B {int a; double b;};
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetVariableType(Decls[4])), sizeof(B));
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetTypeFromScope(Decls[5])), 0);
  EXPECT_EQ(Cpp::GetSizeOfType(Cpp::GetVariableType(Decls[6])),
            sizeof(intptr_t));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetSizeOfTypeEnum) {
  TestFixture::CreateInterpreter();
  ASSERT_EQ(Cpp::Declare(R"(
    enum E { e };
    enum E8 : long long { e8 };
    enum class E1 : char { e1 };
  )"),
            0);
  auto SizeOfEnum = [](const char* Name) {
    return Cpp::GetSizeOfType(Cpp::GetTypeFromScope(Cpp::GetNamed(Name)));
  };
  EXPECT_EQ(SizeOfEnum("E"), sizeof(int));
  EXPECT_EQ(SizeOfEnum("E8"), sizeof(long long));
  EXPECT_EQ(SizeOfEnum("E1"), sizeof(char));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetCanonicalType) {
  std::vector<Decl *> Decls;
  std::string code =  R"(
    typedef int I;
    typedef double D;

    I n;
    D d;
    )";

  GetAllTopLevelDecls(code, Decls);

  auto D2 = Cpp::GetVariableType(Decls[2]);
  auto D3 = Cpp::GetVariableType(Decls[3]);
  auto D4 = nullptr;

  EXPECT_EQ(Cpp::GetTypeAsString(D2), "I");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetCanonicalType(D2)), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(D3), "D");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetCanonicalType(D3)), "double");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetCanonicalType(D4)), "NULL TYPE");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetType) {
  TestFixture::CreateInterpreter();

  std::string code =  R"(
    class A {};
    )";

  Interp->declare(code);

  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("int")), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("double")), "double");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("A")), "A");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("unsigned char")), "unsigned char");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("signed char")),"signed char");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("unsigned short")), "unsigned short");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("unsigned int")), "unsigned int");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("unsigned long")),"unsigned long");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("unsigned long long")), "unsigned long long");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("signed short")),"short");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("signed int")), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("signed long")),"long");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("signed long long")),"long long");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("struct")),"NULL TYPE");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetTypeWithParent) {
  TestFixture::CreateInterpreter();

  Interp->declare(R"(
    namespace NS {
      struct Test {};
      using testptr = Test*;       // alias whose target is Test*, not Test
      using testref = Test&;       // alias whose target is a reference
      typedef Test testtd;         // classic typedef to a class
      class Member {};
    }
  )");

  Cpp::DeclRef ns = Cpp::GetNamed("NS");
  ASSERT_TRUE(ns);

  // Builtin fast-path is independent of parent: `int` resolves
  // identically with and without a scope.
  EXPECT_EQ(Cpp::GetType("int"), Cpp::GetType("int", ns));
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("int", ns)), "int");

  // Direct-member lookup via parent.
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("Test", ns)), "NS::Test");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("Member", ns)), "NS::Member");

  // The motivating case: a type alias whose underlying QualType carries
  // a pointer must round-trip with the pointer intact. GetTypeFromScope
  // routes TypeAliasDecl through TND->getUnderlyingType(), preserving
  // pointer / reference / cv qualifiers.
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("testptr", ns)), "NS::Test *");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("testref", ns)), "NS::Test &");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetType("testtd", ns)), "NS::Test");

  // TU-only lookup (no parent) does NOT see members of NS.
  EXPECT_EQ(Cpp::GetType("testptr"), nullptr)
      << "GetType(name) without a parent must not reach NS members";

  // Negative: name not declared in the parent scope returns nullptr.
  EXPECT_EQ(Cpp::GetType("nope", ns), nullptr);

  // parent==nullptr is the historical behavior: TU-scope lookup,
  // builtins still resolved.
  EXPECT_EQ(Cpp::GetType("int", nullptr), Cpp::GetType("int"));
  EXPECT_EQ(Cpp::GetType("testptr", nullptr), nullptr);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsRecordType) {
  std::vector<Decl *> Decls;

  std::string code = R"(
    const int var0 = 0;
    const int &var1 = var0;
    const int *var2 = &var1;
    const int *&var3 = var2;
    const int var4[] = {};
    const int *var5[] = {var2};
    int var6 = 0;
    int &var7 = var6;
    int *var8 = &var7;
    int *&var9 = var8;
    int var10[] = {};
    int *var11[] = {var8};

    class C {
      public:
        int i;
    };
    const C cvar0{0};
    const C &cvar1 = cvar0;
    const C *cvar2 = &cvar1;
    const C *&cvar3 = cvar2;
    const C cvar4[] = {};
    const C *cvar5[] = {cvar2};
    C cvar6;
    C &cvar7 = cvar6;
    C *cvar8 = &cvar7;
    C *&cvar9 = cvar8;
    C cvar10[] = {};
    C *cvar11[] = {cvar8};
    )";
  GetAllTopLevelDecls(code, Decls);

  auto is_var_of_record_ty = [] (Decl *D) {
    return Cpp::IsRecordType(Cpp::GetVariableType(D));
  };

  EXPECT_FALSE(is_var_of_record_ty(Decls[0]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[1]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[2]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[3]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[4]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[5]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[6]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[7]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[8]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[9]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[10]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[11]));

  EXPECT_TRUE(is_var_of_record_ty(Decls[13]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[14]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[15]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[16]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[17]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[18]));
  EXPECT_TRUE(is_var_of_record_ty(Decls[19]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[20]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[21]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[22]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[23]));
  EXPECT_FALSE(is_var_of_record_ty(Decls[24]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetUnderlyingType) {
  std::vector<Decl *> Decls;

  std::string code = R"(
    const int var0 = 0;
    const int &var1 = var0;
    const int *var2 = &var1;
    const int *&var3 = var2;
    const int var4[] = {};
    const int *var5[] = {var2};
    int var6 = 0;
    int &var7 = var6;
    int *var8 = &var7;
    int *&var9 = var8;
    int var10[] = {};
    int *var11[] = {var8};
    int var12[2][5];
    int ***var13;

    class C {
      public:
        int i;
    };
    const C cvar0{0};
    const C &cvar1 = cvar0;
    const C *cvar2 = &cvar1;
    const C *&cvar3 = cvar2;
    const C cvar4[] = {};
    const C *cvar5[] = {cvar2};
    C cvar6;
    C &cvar7 = cvar6;
    C *cvar8 = &cvar7;
    C *&cvar9 = cvar8;
    C cvar10[] = {};
    C *cvar11[] = {cvar8};
    C cvar12[2][5];
    C ***cvar13;

    enum E { e1, e2 };
    E evar0 = e1;
    )";
  GetAllTopLevelDecls(code, Decls);
  auto get_underly_var_type_as_str = [] (Decl *D) {
    return Cpp::GetTypeAsString(Cpp::GetUnderlyingType(Cpp::GetVariableType(D)));
  };
  EXPECT_EQ(get_underly_var_type_as_str(Decls[0]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[1]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[2]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[3]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[4]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[5]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[6]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[7]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[8]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[9]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[10]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[11]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[12]), "int");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[13]), "int");

  EXPECT_EQ(get_underly_var_type_as_str(Decls[15]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[16]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[17]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[18]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[19]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[20]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[21]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[22]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[23]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[24]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[25]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[26]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[27]), "C");
  EXPECT_EQ(get_underly_var_type_as_str(Decls[28]), "C");

  EXPECT_EQ(get_underly_var_type_as_str(Decls[30]), "E");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsUnderlyingTypeRecordType) {
  std::vector<Decl *> Decls;

  std::string code = R"(
    const int var0 = 0;
    const int &var1 = var0;
    const int *var2 = &var1;
    const int *&var3 = var2;
    const int var4[] = {};
    const int *var5[] = {var2};
    int var6 = 0;
    int &var7 = var6;
    int *var8 = &var7;
    int *&var9 = var8;
    int var10[] = {};
    int *var11[] = {var8};

    class C {
      public:
        int i;
    };
    const C cvar0{0};
    const C &cvar1 = cvar0;
    const C *cvar2 = &cvar1;
    const C *&cvar3 = cvar2;
    const C cvar4[] = {};
    const C *cvar5[] = {cvar2};
    C cvar6;
    C &cvar7 = cvar6;
    C *cvar8 = &cvar7;
    C *&cvar9 = cvar8;
    C cvar10[] = {};
    C *cvar11[] = {cvar8};
    )";
  GetAllTopLevelDecls(code, Decls);

  auto is_var_of_underly_record_ty = [] (Decl *D) {
    return Cpp::IsRecordType(Cpp::GetUnderlyingType(Cpp::GetVariableType(D)));
  };

  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[0]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[1]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[2]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[3]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[4]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[5]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[6]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[7]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[8]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[9]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[10]));
  EXPECT_FALSE(is_var_of_underly_record_ty(Decls[11]));

  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[13]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[14]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[15]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[16]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[17]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[18]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[19]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[20]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[21]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[22]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[23]));
  EXPECT_TRUE(is_var_of_underly_record_ty(Decls[24]));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetComplexType) {
  TestFixture::CreateInterpreter();

  auto get_complex_type_as_string = [&](const std::string &element_type) {
    auto ElementQT = Cpp::GetType(element_type);
    auto ComplexQT = Cpp::GetComplexType(ElementQT);
    return Cpp::GetTypeAsString(Cpp::GetCanonicalType(ComplexQT));
  };

  EXPECT_EQ(get_complex_type_as_string("int"), "_Complex int");
  EXPECT_EQ(get_complex_type_as_string("float"), "_Complex float");
  EXPECT_EQ(get_complex_type_as_string("double"), "_Complex double");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetTypeFromScope) {
  std::vector<Decl*> Decls, SubDecls;

  std::string code = R"(
  namespace N {
    class C {};
    struct S {};
    int a = 10;
  }
    )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetTypeFromScope(Decls[0])), "NULL TYPE");

  GetAllSubDecls(Decls[0], SubDecls);
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetTypeFromScope(SubDecls[0])), "N::C");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetTypeFromScope(SubDecls[1])), "N::S");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetTypeFromScope(SubDecls[2])), "int");
  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetTypeFromScope(nullptr)), "NULL TYPE");
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsTypeDerivedFrom) {
  std::vector<Decl *> Decls;

  std::string code = R"(
      class A {};
      class B : A {};
      class C {};
      class D : B {};
      class E : A {};

      A a;
      B b;
      C c;
      D d;
      E e;
    )";

  GetAllTopLevelDecls(code, Decls);

  Cpp::TypeRef type_A = Cpp::GetVariableType(Decls[5]);
  Cpp::TypeRef type_B = Cpp::GetVariableType(Decls[6]);
  Cpp::TypeRef type_C = Cpp::GetVariableType(Decls[7]);
  Cpp::TypeRef type_D = Cpp::GetVariableType(Decls[8]);
  Cpp::TypeRef type_E = Cpp::GetVariableType(Decls[9]);

  EXPECT_TRUE(Cpp::IsTypeDerivedFrom(type_B, type_A));
  EXPECT_TRUE(Cpp::IsTypeDerivedFrom(type_D, type_B));
  EXPECT_TRUE(Cpp::IsTypeDerivedFrom(type_D, type_A));
  EXPECT_TRUE(Cpp::IsTypeDerivedFrom(type_E, type_A));

  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(type_A, type_B));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(type_C, type_A));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(type_D, type_C));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(type_B, type_D));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(type_A, type_E));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_GetDimensions) {
  std::vector<Decl *> Decls, SubDecls;

  std::string code = R"(
      int a;
      int b[1];
      int c[1][2];
      int d[1][2][3];

      struct S1 {
        char ch[];
      };


      struct S2 {
        char ch[][3][4];
      };

      template <typename T>
      struct S3 {
        typedef T type;
      };
      S3<int[6]>::type arr;
    )";

  GetAllTopLevelDecls(code, Decls);

  std::vector<long int> dims, truth_dims;

  // Variable a
  dims = Cpp::GetDimensions(Cpp::GetVariableType(Decls[0]));
  truth_dims = std::vector<long int>({});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Variable b
  dims = Cpp::GetDimensions(Cpp::GetVariableType(Decls[1]));
  truth_dims = std::vector<long int>({1});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Variable c
  dims = Cpp::GetDimensions(Cpp::GetVariableType(Decls[2]));
  truth_dims = std::vector<long int>({1, 2});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Variable d
  dims = Cpp::GetDimensions(Cpp::GetVariableType(Decls[3]));
  truth_dims = std::vector<long int>({1, 2, 3});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Field S1::ch
  GetAllSubDecls(Decls[4], SubDecls);
  dims = Cpp::GetDimensions(Cpp::GetVariableType(SubDecls[1]));
  truth_dims = std::vector<long int>({Cpp::DimensionValue::UNKNOWN_SIZE});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Field S2::ch
  GetAllSubDecls(Decls[5], SubDecls);
  dims = Cpp::GetDimensions(Cpp::GetVariableType(SubDecls[3]));
  truth_dims = std::vector<long int>({Cpp::DimensionValue::UNKNOWN_SIZE, 3, 4});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }

  // Variable arr
  dims = Cpp::GetDimensions(Cpp::GetVariableType(Decls[7]));
  truth_dims = std::vector<long int>({6});
  EXPECT_EQ(dims.size(), truth_dims.size());
  for (unsigned i = 0; i < truth_dims.size() && i < dims.size(); i++)
  {
    EXPECT_EQ(dims[i], truth_dims[i]);
  }
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsPODType) {
  std::vector<Decl *> Decls;

  std::string code = R"(
    struct A {};
    struct B {
      int x;

     private:
      int y;
    };

    A a;
    B b;
    )";

  GetAllTopLevelDecls(code, Decls);
  EXPECT_TRUE(Cpp::IsPODType(Cpp::GetVariableType(Decls[2])));
  EXPECT_FALSE(Cpp::IsPODType(Cpp::GetVariableType(Decls[3])));
  EXPECT_FALSE(Cpp::IsPODType(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsTemplateParmType) {
  std::vector<Decl*> Decls;

  std::string code = R"(
    template <typename T> void f(T t, const T& r, int i) {}
    )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_TRUE(Cpp::IsTemplateParmType(Cpp::GetFunctionArgType(Decls[0], 0)));
  EXPECT_FALSE(Cpp::IsTemplateParmType(Cpp::GetFunctionArgType(Decls[0], 1)));
  EXPECT_FALSE(Cpp::IsTemplateParmType(Cpp::GetFunctionArgType(Decls[0], 2)));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsPackExpansionType) {
  std::vector<Decl*> Decls;

  std::string code = R"(
    template <typename T, typename... Ts> void f(T t, Ts... ts) {}
    template <typename... Ts> void g(const Ts&... ts) {}
    )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_FALSE(Cpp::IsPackExpansionType(Cpp::GetFunctionArgType(Decls[0], 0)));
  EXPECT_TRUE(Cpp::IsPackExpansionType(Cpp::GetFunctionArgType(Decls[0], 1)));
  EXPECT_TRUE(Cpp::IsPackExpansionType(Cpp::GetFunctionArgType(Decls[1], 0)));
  EXPECT_FALSE(Cpp::IsPackExpansionType(Cpp::GetType("int")));
  EXPECT_FALSE(Cpp::IsPackExpansionType(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsSmartPtrType) {
  std::vector<const char*> interpreter_args = {"-include", "new"};
  TestFixture::CreateInterpreter(interpreter_args);

  Interp->declare(R"(
    #include <memory>

    template<typename T>
    class derived_shared_ptr : public std::shared_ptr<T> {};
    template<typename T>
    class derived_unique_ptr : public std::unique_ptr<T> {};

    class C {};

    // std::auto_ptr<C> smart_ptr1; // Deprecated but passes the checks.
    std::shared_ptr<C> smart_ptr2;
    std::unique_ptr<C> smart_ptr3;
    std::weak_ptr<C> smart_ptr4;
    derived_shared_ptr<C> smart_ptr5;
    derived_unique_ptr<C> smart_ptr6;

    C *raw_ptr;
    C object();
  )");

  auto get_type_from_varname = [&](const std::string& varname) {
    return Cpp::GetVariableType(Cpp::GetNamed(varname));
  };

  //EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr1")));
  EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr2")));
  EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr3")));
  EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr4")));
  EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr5")));
  EXPECT_TRUE(Cpp::IsSmartPtrType(get_type_from_varname("smart_ptr6")));
  EXPECT_FALSE(Cpp::IsSmartPtrType(get_type_from_varname("raw_ptr")));
  EXPECT_FALSE(Cpp::IsSmartPtrType(get_type_from_varname("object")));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsFunctionPointerType) {
  std::vector<const char*> interpreter_args = {"-include", "new"};
  TestFixture::CreateInterpreter(interpreter_args);

  Interp->declare(R"(
    typedef int (*int_func)(int, int);
    int sum(int x, int y) { return x + y; }
    int_func f = sum;
    int i = 2;
  )");

  EXPECT_TRUE(
      Cpp::IsFunctionPointerType(Cpp::GetVariableType(Cpp::GetNamed("f"))));
  EXPECT_FALSE(
      Cpp::IsFunctionPointerType(Cpp::GetVariableType(Cpp::GetNamed("i"))));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_OperatorSpelling) {
  EXPECT_EQ(Cpp::GetSpellingFromOperator(Cpp::OP_Less), "<");
  EXPECT_EQ(Cpp::GetSpellingFromOperator(Cpp::OP_Plus), "+");
  EXPECT_EQ(Cpp::GetOperatorFromSpelling("->"), Cpp::OP_Arrow);
  EXPECT_EQ(Cpp::GetOperatorFromSpelling("()"), Cpp::OP_Call);
  EXPECT_EQ(Cpp::GetOperatorFromSpelling("invalid"), Cpp::OP_None);
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_TypeQualifiers) {
  TestFixture::CreateInterpreter();
  Cpp::Declare(R"(
    int *a;
    int *__restrict__ b;
    int *const c = 0;
    int *volatile d;
    int *const volatile e = nullptr;
    int *__restrict__ const f = nullptr;
    int *__restrict__ volatile g;
    int *__restrict__ const volatile h = nullptr;
  )");

  Cpp::TypeRef a = Cpp::GetVariableType(Cpp::GetNamed("a"));
  Cpp::TypeRef b = Cpp::GetVariableType(Cpp::GetNamed("b"));
  Cpp::TypeRef c = Cpp::GetVariableType(Cpp::GetNamed("c"));
  Cpp::TypeRef d = Cpp::GetVariableType(Cpp::GetNamed("d"));
  Cpp::TypeRef e = Cpp::GetVariableType(Cpp::GetNamed("e"));
  Cpp::TypeRef f = Cpp::GetVariableType(Cpp::GetNamed("f"));
  Cpp::TypeRef g = Cpp::GetVariableType(Cpp::GetNamed("g"));
  Cpp::TypeRef h = Cpp::GetVariableType(Cpp::GetNamed("h"));

  EXPECT_FALSE(Cpp::HasTypeQualifier(nullptr, Cpp::QualKind::Const));
  EXPECT_FALSE(Cpp::RemoveTypeQualifier(nullptr, Cpp::QualKind::Const));
  EXPECT_FALSE(Cpp::AddTypeQualifier(nullptr, Cpp::QualKind::Const));

  EXPECT_FALSE(Cpp::HasTypeQualifier(a, Cpp::QualKind::Const));
  EXPECT_FALSE(Cpp::HasTypeQualifier(a, Cpp::QualKind::Volatile));
  EXPECT_FALSE(Cpp::HasTypeQualifier(a, Cpp::QualKind::Restrict));
  EXPECT_TRUE(Cpp::HasTypeQualifier(b, Cpp::QualKind::Restrict));
  EXPECT_TRUE(Cpp::HasTypeQualifier(c, Cpp::QualKind::Const));
  EXPECT_TRUE(Cpp::HasTypeQualifier(d, Cpp::QualKind::Volatile));
  EXPECT_TRUE(
      Cpp::HasTypeQualifier(e, Cpp::QualKind::Const | Cpp::QualKind::Volatile));
  EXPECT_TRUE(
      Cpp::HasTypeQualifier(f, Cpp::QualKind::Const | Cpp::QualKind::Restrict));
  EXPECT_TRUE(Cpp::HasTypeQualifier(g, Cpp::QualKind::Volatile |
                                           Cpp::QualKind::Restrict));
  EXPECT_TRUE(Cpp::HasTypeQualifier(h, Cpp::QualKind::Const |
                                           Cpp::QualKind::Volatile |
                                           Cpp::QualKind::Restrict));

  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(b, Cpp::QualKind::Restrict));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(c, Cpp::QualKind::Const));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(d, Cpp::QualKind::Volatile));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(e, Cpp::QualKind::Const |
                                               Cpp::QualKind::Volatile));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(f, Cpp::QualKind::Const |
                                               Cpp::QualKind::Restrict));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(g, Cpp::QualKind::Volatile |
                                               Cpp::QualKind::Restrict));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(h, Cpp::QualKind::Const |
                                               Cpp::QualKind::Volatile |
                                               Cpp::QualKind::Restrict));
  EXPECT_EQ(e, Cpp::RemoveTypeQualifier(h, Cpp::QualKind::Restrict));
  EXPECT_EQ(b, Cpp::RemoveTypeQualifier(h, Cpp::QualKind::Const |
                                               Cpp::QualKind::Volatile));

  // QualKind::All removes all qualifiers at once
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(h, Cpp::QualKind::All));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(e, Cpp::QualKind::All));
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(b, Cpp::QualKind::All));
  // Already unqualified type is unchanged
  EXPECT_EQ(a, Cpp::RemoveTypeQualifier(a, Cpp::QualKind::All));

  EXPECT_EQ(c, Cpp::AddTypeQualifier(a, Cpp::QualKind::Const));
  EXPECT_EQ(d, Cpp::AddTypeQualifier(a, Cpp::QualKind::Volatile));
  EXPECT_EQ(b, Cpp::AddTypeQualifier(a, Cpp::QualKind::Restrict));
  EXPECT_EQ(h, Cpp::AddTypeQualifier(a, Cpp::QualKind::Const |
                                            Cpp::QualKind::Volatile |
                                            Cpp::QualKind::Restrict));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsIntegerType) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    int a;
    int *b;
    double c;
    enum A { x, y };
    A evar = x;
    char k;
    long int l;
    unsigned int m;
    unsigned long n;
  )";

  GetAllTopLevelDecls(code, Decls);

  Cpp::Signedness sign;
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[0])));
  EXPECT_FALSE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[1])));
  EXPECT_FALSE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[2])));
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[4])));
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[5])));
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[6])));

  // Check signedness via out parameter
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[0]), &sign));
  EXPECT_EQ(sign, Cpp::Signedness::kSigned); // int
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[7]), &sign));
  EXPECT_EQ(sign, Cpp::Signedness::kUnsigned); // unsigned int
  EXPECT_TRUE(Cpp::IsIntegerType(Cpp::GetVariableType(Decls[8]), &sign));
  EXPECT_EQ(sign, Cpp::Signedness::kUnsigned); // unsigned long
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsFloatingType) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    float a;
    double b;
    long double c;
    int d;
    char e;
  )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_TRUE(Cpp::IsFloatingType(Cpp::GetVariableType(Decls[0])));
  EXPECT_TRUE(Cpp::IsFloatingType(Cpp::GetVariableType(Decls[1])));
  EXPECT_TRUE(Cpp::IsFloatingType(Cpp::GetVariableType(Decls[2])));
  EXPECT_FALSE(Cpp::IsFloatingType(Cpp::GetVariableType(Decls[3])));
  EXPECT_FALSE(Cpp::IsFloatingType(Cpp::GetVariableType(Decls[4])));
  EXPECT_FALSE(Cpp::IsFloatingType(nullptr));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsVoidPointerType) {
  std::vector<Decl*> Decls;
  std::string code = R"(
    class A {};
    using VoidPtrType = void*;
    VoidPtrType a = nullptr;
    void * b = nullptr;
    A *pa = nullptr;
  )";

  GetAllTopLevelDecls(code, Decls);

  EXPECT_EQ(Cpp::GetTypeAsString(Cpp::GetVariableType(Decls[2])),
            "VoidPtrType");
  EXPECT_TRUE(Cpp::IsVoidPointerType(Cpp::GetVariableType(Decls[2])));
  EXPECT_TRUE(Cpp::IsVoidPointerType(Cpp::GetVariableType(Decls[3])));
  EXPECT_FALSE(Cpp::IsVoidPointerType(Cpp::GetVariableType(Decls[4])));
}

TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_IsSameType) {
  std::vector<Decl*> Decls;

  std::string code = R"(
    #include <cstdarg>

    typedef std::va_list VaListAlias;
    std::va_list va1;
    VaListAlias va2;
    const int ci = 0;
    int const ic = 0;
    signed int si1 = 0;
    int si2 = 0;
    void *x;
  )";

  GetAllTopLevelDecls(code, Decls);
  ASTContext& Ctxt = Interp->getCI()->getASTContext();
  Decls.assign(Decls.end() - 8, Decls.end());

  EXPECT_TRUE(
      Cpp::IsSameType(Cpp::GetType("bool"), Ctxt.BoolTy.getAsOpaquePtr()));
  EXPECT_TRUE(
      Cpp::IsSameType(Cpp::GetType("float"), Ctxt.FloatTy.getAsOpaquePtr()));
  EXPECT_TRUE(
      Cpp::IsSameType(Cpp::GetType("long"), Ctxt.LongTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetType("long long"),
                              Ctxt.LongLongTy.getAsOpaquePtr()));
  EXPECT_TRUE(
      Cpp::IsSameType(Cpp::GetType("short"), Ctxt.ShortTy.getAsOpaquePtr()));
  EXPECT_TRUE(
      Cpp::IsSameType(Cpp::GetType("char"), Ctxt.CharTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetType("unsigned char"),
                              Ctxt.UnsignedCharTy.getAsOpaquePtr()));
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetType("unsigned int"),
                              Ctxt.UnsignedIntTy.getAsOpaquePtr()));

  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetVariableType(Decls[7]),
                              Ctxt.VoidPtrTy.getAsOpaquePtr()));

  // Expect the typedef to std::va_list to be the same type
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetVariableType(Decls[1]),
                              Cpp::GetVariableType(Decls[2])));
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetVariableType(Decls[3]),
                              Cpp::GetVariableType(Decls[4])));
  EXPECT_TRUE(Cpp::IsSameType(Cpp::GetVariableType(Decls[5]),
                              Cpp::GetVariableType(Decls[6])));
}

// A null type is of no kind and has no related type.
TYPED_TEST(CPPINTEROP_TEST_MODE, TypeReflection_NullType) {
  TestFixture::CreateInterpreter();
  Cpp::TypeRef Null = nullptr;
  Cpp::TypeRef Int = Cpp::GetType("int");
  EXPECT_FALSE(Cpp::IsPointerType(Null));
  EXPECT_FALSE(Cpp::IsReferenceType(Null));
  EXPECT_FALSE(Cpp::IsRecordType(Null));
  EXPECT_FALSE(Cpp::IsEnumType(Null));
  EXPECT_FALSE(Cpp::IsSmartPtrType(Null));
  EXPECT_FALSE(Cpp::IsFunctionPointerType(Null));
  EXPECT_FALSE(Cpp::IsFunctionProtoType(Null));
  EXPECT_FALSE(Cpp::IsLambdaClass(Null));
  EXPECT_FALSE(Cpp::IsTemplateParmType(Null));
  EXPECT_FALSE(Cpp::IsBuiltin(Null));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(Null, Int));
  EXPECT_FALSE(Cpp::IsTypeDerivedFrom(Int, Null));
  EXPECT_EQ(Cpp::GetValueKind(Null), Cpp::ValueKind::None);
  EXPECT_FALSE(Cpp::GetPointerType(Null));
  EXPECT_FALSE(Cpp::GetReferencedType(Null));
  EXPECT_FALSE(Cpp::GetComplexType(Null));
  EXPECT_FALSE(Cpp::GetScopeFromType(Null));
  EXPECT_EQ(Cpp::GetSizeOfType(Null), 0U);
  std::vector<Cpp::TypeRef> sig;
  Cpp::GetFnTypeSignature(Null, sig);
  EXPECT_TRUE(sig.empty());
}
