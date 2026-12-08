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

if(pyroot)
  ROOT_ADD_PYUNITTEST(MetaClingTests MetaClingTests.py)
endif()

# The C++ and the C library headers come from the bundle in etc/cling/sysheaders.
if(bundle_system_headers)
  ROOT_ADD_TEST(core-metacling-bundledSystemHeaders
                COMMAND $<TARGET_FILE:root.exe> -l -b -q ${CMAKE_CURRENT_SOURCE_DIR}/bundledSystemHeaders.C
                PASSREGEX "-cxx-isystem\n[^\n]*/etc/cling/sysheaders/.*-extern-c-isystem\n[^\n]*/etc/cling/sysheaders/"
                FAILREGEX "error|Warning in <TCling::CheckSystemHeaders>")
endif()
