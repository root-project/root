ROOTTEST_GENERATE_DICTIONARY(
  test_auto_ptr_v2_dict
  TestAutoPtr_v2.hxx
  LINKDEF TestAutoPtr_v2_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  write_autoptr
  write_autoptr.cxx test_auto_ptr_v2_dict.cxx
  LIBRARIES Core RIO Tree
  DEPENDS test_auto_ptr_v2_dict)

ROOTTEST_ADD_TEST(write_autoptr
                  EXEC ./write_autoptr
                  FIXTURES_SETUP root-io-autoptr-write_autoptr-fixture)

ROOTTEST_GENERATE_DICTIONARY(
  test_auto_ptr_v3_dict
  TestAutoPtr_v3.hxx
  LINKDEF TestAutoPtr_v3_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  evolve_autoptr
  evolve_autoptr.cxx test_auto_ptr_v3_dict.cxx
  LIBRARIES Core RIO Tree
  DEPENDS test_auto_ptr_v3_dict)

ROOTTEST_ADD_TEST(evolve_autoptr
                  EXEC ./evolve_autoptr
                  FIXTURES_REQUIRED root-io-autoptr-write_autoptr-fixture)
