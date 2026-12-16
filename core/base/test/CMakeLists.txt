# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

ROOT_ADD_GTEST(CoreBaseTests
  TNamedTests.cxx
  TObjectTests.cxx
  TQObjectTests.cxx
  TExceptionHandlerTests.cxx
  TStringTest.cxx
  TUrlTest.cxx
  TBitsTests.cxx
  TRefTests.cxx
  TROOTTests.cxx
  LIBRARIES RIO Core)

# For TROOTTests.cxx:
if(ROOT_NEED_STDCXXFS)
    target_link_libraries(CoreBaseTests PRIVATE stdc++fs)
endif()
target_compile_options(CoreBaseTests PRIVATE -DEXPECTED_SHARED_LIBRARY_DIR="${localruntimedir}")
target_compile_options(CoreBaseTests PRIVATE -DEXPECTED_INCLUDE_DIR="${CMAKE_BINARY_DIR}/include")
# The test starts a ROOT process
add_dependencies(CoreBaseTests root.exe)

ROOT_ADD_GTEST(CoreEnvTests TEnvTests.cxx LIBRARIES Core)

ROOT_ADD_GTEST(CoreErrorTests TErrorTests.cxx LIBRARIES Core)

ROOT_ADD_GTEST(CoreSystemTests TSystemTests.cxx LIBRARIES Core)

ROOT_ADD_GTEST(CompileMacroPcmTest CompileMacroPcmTest.cxx LIBRARIES Core)
if(ROOT_NEED_STDCXXFS)
    target_link_libraries(CompileMacroPcmTest PRIVATE stdc++fs)
endif()

ROOT_ADD_GTEST(CoreCryptoRandomTest CryptoRandomTest.cxx LIBRARIES Core)

ROOT_ADD_GTEST(CoreColorTests TColorTests.cxx LIBRARIES Core)

ROOT_ADD_GTEST(CoreTimeStampTests TTimeStampTests.cxx LIBRARIES Core RIO)

configure_file(Foo.C Foo.C COPYONLY)
ROOT_ADD_GTEST(IncludePathTest IncludePathTest.cxx LIBRARIES Core)

ROOT_ADD_GTEST(UUIDTest UUIDTest.cxx LIBRARIES Core)
