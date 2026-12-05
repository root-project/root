ROOTTEST_GENERATE_DICTIONARY(
  ntplhit_old_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/NtplHit_Old.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/NtplHit_Old_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  write_ntplhit
  write_ntplhit.cxx ntplhit_old_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS ntplhit_old_dict)

ROOTTEST_ADD_TEST(write_ntplhit
                  EXEC ./write_ntplhit
                  FIXTURES_SETUP write_ntplhit_done)

ROOTTEST_GENERATE_DICTIONARY(
  ntplhit_new_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/NtplHit_New.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/NtplHit_New_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  read_ntplhit
  read_ntplhit.cxx ntplhit_new_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS ntplhit_new_dict)

ROOTTEST_ADD_TEST(read_ntplhit
                  EXEC ./read_ntplhit
                  FIXTURES_REQUIRED write_ntplhit_done)
