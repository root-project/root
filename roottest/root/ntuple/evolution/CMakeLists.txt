ROOTTEST_GENERATE_DICTIONARY(
  ntplevolv_v2_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/NtplEvolv_v2.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/NtplEvolv_v2_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  write_ntplevolv
  write_ntplevolv.cxx ntplevolv_v2_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS ntplevolv_v2_dict)

ROOTTEST_ADD_TEST(write_ntplevolv
                  EXEC ./write_ntplevolv
                  FIXTURES_SETUP write_ntplevolv_done)

ROOTTEST_GENERATE_DICTIONARY(
  ntplevolv_v3_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/NtplEvolv_v3.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/NtplEvolv_v3_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  read_ntplevolv
  read_ntplevolv.cxx ntplevolv_v3_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS ntplevolv_v3_dict)

ROOTTEST_ADD_TEST(read_ntplevolv
                  EXEC ./read_ntplevolv
                  FIXTURES_REQUIRED write_ntplevolv_done)
