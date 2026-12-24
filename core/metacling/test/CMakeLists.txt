# Copyright (C) 1995-2022, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

include_directories(
  ../res
  ../../clingutils/res
  ../../foundation/res
  ${CLING_INCLUDE_DIRS}
  )

if(root7)
  set(ROOT7SRC TClingDataMemberInfoTestsROOT7.cxx)
endif()

ROOT_ADD_GTEST(
  TClingTest

  TClingTests.cxx
  TClingCallFuncTests.cxx
  TClingDataMemberInfoTests.cxx
  ${ROOT7SRC}
  TClingMethodInfoTests.cxx

  LIBRARIES
  Core
  RIO
  GTest::gmock
)

ROOT_ADD_GTEST(TClingLoadUnloadFile TClingLoadUnloadFileTests.cxx LIBRARIES Core RIO)

if(APPLE)
  # A library that restricts which binaries may link against it (LC_SUB_CLIENT), so the linker refuses to link
  # against it. The test loads it at runtime, it cannot link against it either.
  add_library(RestrictedClientsDylib SHARED RestrictedDylib.cxx)
  target_link_options(RestrictedClientsDylib PRIVATE LINKER:-allowable_client,NoSuchClient)

  ROOT_ADD_GTEST(TClingRestrictedDylibs TClingRestrictedDylibsTests.cxx LIBRARIES Core)
  add_dependencies(TClingRestrictedDylibs RestrictedClientsDylib)
  target_compile_definitions(TClingRestrictedDylibs PRIVATE
    RESTRICTED_CLIENTS_DYLIB="$<TARGET_FILE:RestrictedClientsDylib>")
endif()

if(pyroot)
  ROOT_ADD_PYUNITTEST(MetaClingTests MetaClingTests.py)
endif()
