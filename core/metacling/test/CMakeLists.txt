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

# GH #24555. Only ELF platforms have the global symbol scope this is about.
if(UNIX AND NOT APPLE)
  # The same toy LAPACK twice, with 32-bit and with 64-bit integers
  foreach(bits 32 64)
    add_library(toylapack${bits} MODULE toylapack.c toylapack_roundup.c)
    target_compile_definitions(toylapack${bits} PRIVATE TOYINT=int${bits}_t TOY_LWORK_QUERY=toy${bits}_lwork_query)
    set_target_properties(toylapack${bits} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  endforeach()

  ROOT_ADD_GTEST(TClingSharedLibScope TClingSharedLibScopeTests.cxx LIBRARIES Core ${CMAKE_DL_LIBS})
  target_compile_definitions(TClingSharedLibScope PRIVATE
    TOYLAPACK32="$<TARGET_FILE:toylapack32>"
    TOYLAPACK64="$<TARGET_FILE:toylapack64>")
  # Hist because the test loads it at runtime
  add_dependencies(TClingSharedLibScope toylapack32 toylapack64 Hist)
endif()

if(pyroot)
  ROOT_ADD_PYUNITTEST(MetaClingTests MetaClingTests.py)
endif()
