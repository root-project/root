# Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

############################################################################
# CMakeLists.txt file for building the RNTuple S3 storage backend
############################################################################

# The S3 backend is a separate library, loaded through the plugin manager, so that ROOTNTuple does not
# link libcurl.
ROOT_STANDARD_LIBRARY_PACKAGE(ROOTNTupleS3
HEADERS
  ROOT/RPageStorageS3.hxx
SOURCES
  src/RPageStorageS3.cxx
LINKDEF
  LinkDef.h
DEPENDENCIES
  ROOTNTuple
  RCurlHttp
)

target_sources(ROOTNTupleS3
PRIVATE
  FILE_SET private_header_files
  TYPE HEADERS
  BASE_DIRS inc/
  FILES
    inc/ROOT/RPageStorageS3.hxx
    inc/LinkDef.h
)

target_link_libraries(ROOTNTupleS3 PRIVATE nlohmann_json::nlohmann_json xxHash::xxHash)
