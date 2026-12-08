# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

############################################################################
# CMakeLists.txt file for building ROOT net/net package
############################################################################

set(NET_HEADERS_NO_DEPRECATED
  RRemoteProtocol.h
  TApplicationRemote.h
  TApplicationServer.h
  TFileStager.h
  TGrid.h
  TGridCollection.h
  TGridJDL.h
  TGridJob.h
  TGridJobStatus.h
  TGridJobStatusList.h
  TGridResult.h
  TMessage.h
  TMonitor.h
  TParallelMergingFile.h
  TPServerSocket.h
  TPSocket.h
  TServerSocket.h
  TSocket.h
  TSQLColumnInfo.h
  TSQLMonitoring.h
  TSQLResult.h
  TSQLRow.h
  TSQLServer.h
  TSQLStatement.h
  TSQLTableInfo.h
  TUDPSocket.h
)

set(NET_HEADERS
  NetErrors.h
  ${NET_HEADERS_NO_DEPRECATED}
)

ROOT_STANDARD_LIBRARY_PACKAGE(Net
  HEADERS
    ${NET_HEADERS_NO_DEPRECATED} # use those for the dictionary and PCM/PCH
  SOURCES
    src/NetErrors.cxx
    src/TApplicationRemote.cxx
    src/TApplicationServer.cxx
    src/TGrid.cxx
    src/TGridJDL.cxx
    src/TGridJob.cxx
    src/TGridJobStatus.cxx
    src/TGridJobStatusList.cxx
    src/TGridResult.cxx
    src/TFileStager.cxx
    src/TMessage.cxx
    src/TMonitor.cxx
    src/TParallelMergingFile.cxx
    src/TPServerSocket.cxx
    src/TPSocket.cxx
    src/TServerSocket.cxx
    src/TSocket.cxx
    src/TSQLColumnInfo.cxx
    src/TSQLMonitoring.cxx
    src/TSQLResult.cxx
    src/TSQLRow.cxx
    src/TSQLServer.cxx
    src/TSQLStatement.cxx
    src/TSQLTableInfo.cxx
    src/TUDPSocket.cxx
  DICTIONARY_OPTIONS
    -writeEmptyRootPCM
  DEPENDENCIES
    RIO
  LIBRARIES
    ${ROOT_ATOMIC_LIBS}
)
# Suppress deprecation warnings across compilation units and during dictionary generation, remove with NetErrors.h
target_compile_definitions(Net PRIVATE ROOT_NetErrors_cxx)

set(RELATIVE_INC_HEADERS ${NET_HEADERS})
list(TRANSFORM RELATIVE_INC_HEADERS PREPEND inc/)
target_sources(Net
PRIVATE
  FILE_SET private_header_files
  TYPE HEADERS
  BASE_DIRS inc/
  FILES
    ${RELATIVE_INC_HEADERS}
    inc/LinkDef.h
)


ROOT_ADD_TEST_SUBDIRECTORY(test)
