ROOTTEST_GENERATE_DICTIONARY(
  event_v2_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/Event_v2.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/Event_v2_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  write_event
  write_event.cxx event_v2_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS event_v2_dict)

ROOTTEST_ADD_TEST(write_event
                  EXEC ./write_event
                  FIXTURES_SETUP streamerfield_written_event)

ROOTTEST_GENERATE_DICTIONARY(
  event_v3_dict
  ${CMAKE_CURRENT_SOURCE_DIR}/Event_v3.hxx
  LINKDEF ${CMAKE_CURRENT_SOURCE_DIR}/Event_v3_LinkDef.h
  NO_ROOTMAP NO_CXXMODULE
)

ROOTTEST_GENERATE_EXECUTABLE(
  read_event
  read_event.cxx event_v3_dict.cxx
  LIBRARIES Core RIO ROOTNTuple
  DEPENDS event_v3_dict)

ROOTTEST_ADD_TEST(read_event
                  EXEC ./read_event
                  FIXTURES_REQUIRED streamerfield_written_event)
