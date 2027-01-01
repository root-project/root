cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

project(PostInstall)

find_package(ROOT REQUIRED)

add_executable(readHSimple readHSimple.cxx)
target_link_libraries(readHSimple PUBLIC ROOT::Hist ROOT::RIO)

include(CTest)

if(BUILD_TESTING)
  add_test(NAME run-hsimple
    COMMAND ${ROOT_BINDIR}/root.exe -b -q -e ".x ${CMAKE_SOURCE_DIR}/../../tutorials/hsimple.C" -e "return"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
  add_test(NAME read-hsimple
    COMMAND $<TARGET_FILE:readHSimple>
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
  set_tests_properties(run-hsimple   PROPERTIES FIXTURES_SETUP    HSIMPLE)
  set_tests_properties(read-hsimple  PROPERTIES FIXTURES_REQUIRED HSIMPLE)

  # Add a test to check root-config gives the right compiler invocation flags
  execute_process(
    COMMAND ${ROOT_BINDIR}/root-config --cflags --libs
    OUTPUT_VARIABLE ROOT_CONFIG_OUTPUT_STR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  # Pass a list to the compiler invocation to avoid errors such as "invalid library name" when passing the quoted string
  # output from root-config
  string(REPLACE " " ";" ROOT_CONFIG_OUTPUT "${ROOT_CONFIG_OUTPUT_STR}")
  # On MacOS, we might have to provide the SDK include paths if we work with a compiler from the SDK:
  execute_process(COMMAND xcrun --show-sdk-path
    OUTPUT_VARIABLE SDK_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE XCRUN_RESULT
    ERROR_QUIET
 )
  if(XCRUN_RESULT EQUAL 0)
    set(SDK_ARGUMENT -isysroot ${SDK_PATH})
  endif()
  add_test(NAME read-hsimple-root-config-build
    COMMAND ${CMAKE_CXX_COMPILER} ${SDK_ARGUMENT} -o readHSimple-root-config ${CMAKE_SOURCE_DIR}/readHSimple.cxx ${ROOT_CONFIG_OUTPUT}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
  add_test(NAME read-hsimple-root-config-run
    COMMAND readHSimple-root-config
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
  set_tests_properties(read-hsimple-root-config-build   PROPERTIES FIXTURES_SETUP    HSIMPLE-ROOT-CONFIG)
  set_tests_properties(read-hsimple-root-config-run     PROPERTIES FIXTURES_REQUIRED "HSIMPLE;HSIMPLE-ROOT-CONFIG")

  if(ROOT_runtime_cxxmodules_FOUND)
    # Modules listed in the global module index (modules.idx) are loaded on
    # demand, so the interpreter of an installed ROOT must not preload them at
    # startup. The index is generated in the build tree; check that this still
    # holds once the module files have moved.
    add_test(NAME gmi-no-preload
      COMMAND ${ROOT_BINDIR}/root.exe -l -b -q)
    set_tests_properties(gmi-no-preload PROPERTIES
      ENVIRONMENT ROOTDEBUG=3
      PASS_REGULAR_EXPRESSION "Preloading module Core\\."
      FAIL_REGULAR_EXPRESSION "Preloading module (Physics|Tree)\\.")
  endif()

  if(ROOT_pyroot_FOUND)

    # FindPython only accepts interpreters whose ABI matches Python3_FIND_ABI, a
    # list of four flags: pydebug, pymalloc, unicode and gil_disabled. On POSIX the
    # default is ANY;ANY;ANY;OFF, so a free-threaded interpreter is skipped even
    # when it comes first in PATH or is the active virtual environment. Allow
    # gil_disabled too (the flag exists since CMake 3.30). The regular interpreter
    # is still tried first within the same location.
    # See https://cmake.org/cmake/help/latest/module/FindPython.html#hints
    if(NOT DEFINED Python3_FIND_ABI AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.30)
      set(Python3_FIND_ABI "ANY" "ANY" "ANY" "ANY")
    endif()
    find_package(Python3 3.10 REQUIRED)
    # Need to duplicate the import ROOT test because the PASS_REGULAR_EXPRESSION
    # property will disable checking the exit code of the test so import ROOT
    # might fail but ctest would not report it
    add_test(NAME python-import-root
      COMMAND ${Python3_EXECUTABLE} -c "import ROOT"
    )
    set_tests_properties(python-import-root
      PROPERTIES ENVIRONMENT PYTHONPATH=${ROOT_LIBRARY_DIR}
    )
    add_test(NAME python-create-histo
      COMMAND ${Python3_EXECUTABLE} -c "import ROOT; h = ROOT.TH1D(\"myHistoName\",\"h\", 100, -5, 5); print(h.GetName());"
    )
    set_tests_properties(python-create-histo
      PROPERTIES ENVIRONMENT PYTHONPATH=${ROOT_LIBRARY_DIR}
                 PASS_REGULAR_EXPRESSION "myHistoName"
    )
    add_test(NAME python-package-metadata
      COMMAND ${Python3_EXECUTABLE} -c "import importlib.metadata as meta, ROOT; meta.version(\"ROOT\")"
    )
    set_tests_properties(python-package-metadata
      PROPERTIES ENVIRONMENT PYTHONPATH=${ROOT_LIBRARY_DIR}
    )

    # Test ACLiC can be run from Python after installation
    configure_file(post_install_test_ACLiC.C ${CMAKE_CURRENT_BINARY_DIR} COPYONLY)
    configure_file(post_install_test_ACLiC.py ${CMAKE_CURRENT_BINARY_DIR} COPYONLY)
    add_test(NAME python-post-install-ACLiC
      COMMAND ${Python3_EXECUTABLE} post_install_test_ACLiC.py
    )
    set_tests_properties(python-post-install-ACLiC
      PROPERTIES
      ENVIRONMENT PYTHONPATH=${ROOT_LIBRARY_DIR}
      FIXTURES_REQUIRED python-post-install-ACLiC-fixture
    )
    add_test(NAME python-post-install-ACLiC-cleanupfiles
      COMMAND ${CMAKE_COMMAND} -P ${CMAKE_SOURCE_DIR}/post_install_test_ACLiC_cleanup.cmake
    )
    set_tests_properties(python-post-install-ACLiC-cleanupfiles
      PROPERTIES FIXTURES_CLEANUP python-post-install-ACLiC-fixture
    )

  endif()

  if(TARGET ROOT::ROOTVecOps)
    add_executable(RVec testRVec.cxx)
    target_link_libraries(RVec PUBLIC ROOT::ROOTVecOps)
    add_test(NAME RVec COMMAND $<TARGET_FILE:RVec>)
  endif()

  # Dictionary generated from header file sets: the classes come from the default HEADERS set,
  # the LinkDef from a private set.
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
    add_library(FileSetDict SHARED dictFromFileSet/FileSetDictData.cxx)
    target_sources(FileSetDict
      PUBLIC FILE_SET HEADERS BASE_DIRS dictFromFileSet/include
        FILES dictFromFileSet/include/fsd/FileSetDictData.hxx
      PRIVATE FILE_SET linkdef TYPE HEADERS BASE_DIRS dictFromFileSet
        FILES dictFromFileSet/FileSetDictLinkDef.h)
    target_link_libraries(FileSetDict PUBLIC ROOT::RIO)
    ROOT_GENERATE_DICTIONARY(G__FileSetDict FILE_SET HEADERS linkdef MODULE FileSetDict)

    add_executable(testFileSetDict dictFromFileSet/testFileSetDict.cxx)
    target_link_libraries(testFileSetDict PRIVATE FileSetDict)
    add_test(NAME dictionary-from-file-set COMMAND $<TARGET_FILE:testFileSetDict>)
  endif()
endif()
