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

# Skips its checks when ROOT_CLING_EXTRA_ARGS does not define or undefine macros.
ROOT_ADD_GTEST(TClingExtraArgs TClingExtraArgsTests.cxx LIBRARIES Core INCLUDE_DIRS ${CMAKE_BINARY_DIR}/ginclude)
target_compile_definitions(TClingExtraArgs PRIVATE ROOTCLING_EXECUTABLE="$<TARGET_FILE:rootcling>")
add_dependencies(TClingExtraArgs rootcling)

if(pyroot)
  ROOT_ADD_PYUNITTEST(MetaClingTests MetaClingTests.py)
endif()
