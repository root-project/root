# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

############################################################################
# CMakeLists.txt file for building ROOT rootfit/histfactory package
# @author Carsten Burgard, CERN
############################################################################

# The RooFit-independent part is compiled as a separate object library, so we
# don't accidentally include RooFit again without getting compiler errors.
add_library(hs3cpp OBJECT
  src/HS3Document.cxx
  src/HS3Parser.cxx
  src/HS3Upgrade.cxx
  src/HS3Validate.cxx
  src/HS3Variates.cxx
  src/HS3Writer.cxx
  src/JSONInterface.cxx
)
set_target_properties(hs3cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

# JSONInterface.cxx writes doubles with std::to_chars where the standard library
# has it for them: GCC 11 and later, libc++ for macOS 13.3 and later.
CHECK_CXX_SOURCE_COMPILES("#include <charconv>
int main() { char buf[32]; std::to_chars(buf, buf + 32, 1.5, std::chars_format::scientific); return 0; }" found_double_to_chars)
if(found_double_to_chars)
  target_compile_definitions(hs3cpp PRIVATE R__HS3_HAS_DOUBLE_TO_CHARS)
endif()

set (ROOFITHS3_HEADERS
  RooFit/Detail/JSONInterface.h
  RooFitHS3/JSONIO.h
  RooFitHS3/RooJSONFactoryWSTool.h
)

ROOT_STANDARD_LIBRARY_PACKAGE(RooFitHS3
  HEADERS
    ${ROOFITHS3_HEADERS}
  SOURCES
    src/JSONIO.cxx
    src/RooJSONFactoryWSTool.cxx
    src/JSONFactories_RooFitCore.cxx
    src/JSONFactories_HistFactory.cxx
    src/JSONIOUtils.cxx
  DICTIONARY_OPTIONS
    "-writeEmptyRootPCM"
  DEPENDENCIES
    HistFactory
    RooFit
    RooFitCore
)
target_sources(RooFitHS3 PRIVATE $<TARGET_OBJECTS:hs3cpp>)

set(RELATIVE_INC_HEADERS ${ROOFITHS3_HEADERS})
list(TRANSFORM RELATIVE_INC_HEADERS PREPEND inc/)
target_sources(
    RooFitHS3
    PRIVATE
    FILE_SET private_header_files
    TYPE HEADERS
    BASE_DIRS inc/ src/
    FILES
        ${RELATIVE_INC_HEADERS}
        # LinkDef.h # seemingly not being used by ROOT_STANDARD_LIBRARY_PACKAGE call
        src/HS3Builder.h
        src/HS3Document.h
        src/HS3Schema.h
        src/JSONIOUtils.h
        src/JSONReadRecorder.h
)

# workaround to include privately headers that are not public, from a "friend" target
get_target_property(RooFitCore_Friend_Dirs RooFitCore HEADER_DIRS_friend_header_files)
if(RooFitCore_Friend_Dirs)
  target_include_directories(RooFitHS3 PRIVATE ${RooFitCore_Friend_Dirs})
endif()

ROOT_ADD_TEST_SUBDIRECTORY(test)
