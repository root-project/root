# Do not depend on CMake scripts from the rest of the ROOT build
set(CMAKE_MODULE_PATH "")

#--- Check if we need to build llvm and clang ------------------------------------------------------
if (builtin_llvm AND NOT builtin_clang)
  message(FATAL_ERROR "Cannot enable builtin LLVM, but provide external Clang")
endif()

if (NOT builtin_clang)
  message(WARNING "Due to ROOT-specific patches you need a special version of clang. You cannot use vanilla clang.")
endif()

#--Set the LLVM version required for ROOT-----------------------------------------------------------
set(ROOT_LLVM_VERSION_REQUIRED_MAJOR 22)

#---Define the way we want to build and what of llvm/clang/cling------------------------------------
set(LLVM_ENABLE_RTTI ON CACHE BOOL "")
set(LLVM_APPEND_VC_REV OFF CACHE BOOL "")
set(LLVM_ENABLE_BINDINGS OFF CACHE BOOL "")
set(LLVM_ENABLE_FFI OFF CACHE BOOL "")
set(LLVM_ENABLE_OCAMLDOC OFF CACHE BOOL "")
set(LLVM_ENABLE_Z3_SOLVER OFF CACHE BOOL "")
set(LLVM_ENABLE_WARNINGS OFF CACHE BOOL "")

# When ROOT provides zlib as a builtin, disable it in the bundled LLVM so it
# cannot discover and link the *system* copy (mixing two versions in one
# process). We cannot point LLVM at the zlib builtin instead: it probes it with
# a configure-time compile check, but the builtin library is only produced
# later at build time, so the check would always fail. For symmetry and to
# preserve historic behavior, also disable ZSTD if we use the ROOT builtin,
# even though LLVM doesn't do the configure-time compile check there. If no
# builtins are used, we remove unnecessary degrees of freedom from the build by
# setting the zlib/zstd flags to FORCE_ON, because zlib and zstd are hard
# requirements of ROOT that are available anyway.
if(builtin_zlib)
  set(LLVM_ENABLE_ZLIB OFF CACHE STRING "Disabled because ROOT uses builtin zlib" FORCE)
else()
  set(LLVM_ENABLE_ZLIB FORCE_ON CACHE STRING "Always enabled because it's already a dependency of ROOT" FORCE)
endif()
if(builtin_zstd)
  set(LLVM_ENABLE_ZSTD OFF CACHE STRING "Disabled because ROOT uses builtin zstd" FORCE)
else()
  set(LLVM_ENABLE_ZSTD FORCE_ON CACHE STRING "Always enabled because it's already a dependency of ROOT" FORCE)
endif()
set(CLANG_ENABLE_STATIC_ANALYZER OFF CACHE BOOL "")
set(LLVM_INCLUDE_TESTS OFF CACHE BOOL "")
set(LLVM_INCLUDE_BENCHMARKS OFF CACHE BOOL "")
set(CLANG_INCLUDE_TESTS OFF CACHE BOOL "")
set(LLVM_INCLUDE_EXAMPLES OFF CACHE BOOL "")
set(CLANG_BUILD_TOOLS OFF CACHE BOOL "")
# It looks like that turning off CLANG_BUILD_TOOLS is not enough.
set(CLANG_TOOL_ARCMT_TEST_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_CHECK_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_FORMAT_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_FORMAT_VS_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_FUZZER_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_IMPORT_TEST_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_OFFLOAD_BUNDLER_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_RENAME_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_C_ARCMT_TEST_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_C_INDEX_TEST_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_DIAGTOOL_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_LIBCLANG_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_SCAN_BUILD_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_SCAN_VIEW_BUILD OFF CACHE BOOL "")
set(LLVM_BUILD_TOOLS OFF CACHE BOOL "")
set(LLVM_TOOL_LLVM_AR_BUILD OFF CACHE BOOL "")
set(CLANG_TOOL_CLANG_OFFLOAD_BUNDLER_BUILD OFF CACHE BOOL "")
set(LLVM_FORCE_USE_OLD_TOOLCHAIN ON CACHE BOOL "")

# With the Visual Studio generators, MSBuild re-assembles MASM sources whenever
# their .vcxproj is newer than the object file. The first regeneration after the
# initial configure rewrites the .vcxproj of the BLAKE3 MASM files of LLVMSupport
# (x64 only), because the modules read by enable_language(ASM_MASM) drop out of
# its list of CMake inputs. This relinks the tablegen executables, which then
# rewrite all their outputs (LLVM does not pass --write-if-changed to tablegen
# with these generators), so most of LLVM, Clang, Cling and ROOT is recompiled,
# e.g. in every incremental CI build that regenerates. Use the portable C
# implementation of BLAKE3 instead, as is already the case for 32-bit builds.
if(CMAKE_GENERATOR MATCHES "Visual Studio")
  set(LLVM_DISABLE_ASSEMBLY_FILES ON CACHE BOOL "")
endif()

# Prevent Clang from finding CUDA just to determine the architecture for OpenMP
# offloading, which we are not interested in. If the CUDA package was already
# found before (because the user turned on cuda or tmva-gpu), this will not have
# an effect, which is fine.
# (Note that the option is very counter-intuitive: We turn *on* disabling it...)
# Except when we want to build cling with adaptiveCpp, in which case adaptiveCpp
# needs to find CUDA in order to build the backend.
if(NOT experimental_adaptivecpp)
  set(CMAKE_DISABLE_FIND_PACKAGE_CUDA ON)
endif()

if (clad)
  set(CLING_BUILD_PLUGINS ON)
endif()

# We only use llvm/clang through TCling which is (with the help of core/meta) already taking a lock
# to serialize access to llvm.  We can later review how to make this finer grained by using llvm's own locking
# mechanism.
set(LLVM_ENABLE_THREADS OFF CACHE BOOL "")

set(CMAKE_REQUIRED_QUIET 1)  # Make the configuration of LLVM quiet

# LLVM targets that libCling links and initialises: "Native", "all" or a list of
# LLVM target names. Can be set by the user, e.g. -DROOT_CLING_TARGET=all.
if(NOT DEFINED ROOT_CLING_TARGET)
  set(ROOT_CLING_TARGET "Native")
  if(cuda)
    string(APPEND ROOT_CLING_TARGET ";NVPTX")
  endif()
endif()

if(MSVC)
  # FIXME: since Visual Studio v16.4.0 the /O2 optimization flag make many (25%) of the tests failing
  # Try to re-enable /O2 after the upgrade of llvm & clang
  if (MSVC_VERSION GREATER_EQUAL 1924 AND MSVC_VERSION LESS 1929)
    string(REPLACE "-O2" "-O1 -Oi" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "-O2" "-O1 -Oi" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
  endif()
  # replace dashes in the -EH* and -GR* flags with slashes (/EH* /GR*)
  string(REPLACE " -EH" " /EH" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  string(REPLACE " -GR" " /GR" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} /ignore:4049,4206,4217,4221")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} /ignore:4049,4206,4217,4221")
  set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} /ignore:4049,4206,4217,4221")
endif()

set(LLVM_TARGETS_TO_BUILD ${ROOT_CLING_TARGET} CACHE STRING "Semicolon-separated list of targets to build, or \"all\".")

if(clingtest)
  message("-- cling test suite enabled: llvm / clang symbols in libCling will be visible!")
  set(CLING_INCLUDE_TESTS ON CACHE BOOL "" FORCE)
  # The path to cling passed through environment variable only relevant when building
  # against external llvm. In that case, cling's testsuite cannot deduce the binary
  # of cling relatively to the llvm tools folder.
  if (NOT builtin_llvm)
    set(CLINGTEST_EXECUTABLE CLING=${CMAKE_CURRENT_BINARY_DIR}/llvm-project/llvm/${CMAKE_CFG_INTDIR}/bin/cling)
  endif()
  ROOT_ADD_TEST(clingtest-check-cling COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target check-cling
                                       ENVIRONMENT ${CLINGTEST_EXECUTABLE})
else()
  #---Build LLVM/Clang with symbol visibility=hidden--------------------------------------------------
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
endif()
if (NOT MSVC AND NOT APPLE)
  # Allow the compiler to optimize knowing that symbols defined in libCling.so
  # are not interposed.
  ROOT_ADD_CXX_FLAG(CMAKE_CXX_FLAGS "-fno-semantic-interposition")
endif()
set(CMAKE_VISIBILITY_INLINES_HIDDEN "ON")

if(gcctoolchain)
  ROOT_ADD_CXX_FLAG(CMAKE_CXX_FLAGS --gcc-toolchain=${gcctoolchain})
endif()

# We will not fix llvm or clang.
string(REPLACE "-Werror " "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ")
# Turn off coverage - we don't need this for llvm.
string(REPLACE "${GCC_COVERAGE_COMPILE_FLAGS}" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")


if(LLVM_SHARED_LINKER_FLAGS)
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${LLVM_SHARED_LINKER_FLAGS}")
endif()
if(LLVM_EXE_LINKER_FLAGS)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${LLVM_EXE_LINKER_FLAGS}")
endif()

# Explicitly disable -Wmisleading-indentation for GCC: Some LLVM source files
# are too large.
set(cxx_flags_prev ${CMAKE_CXX_FLAGS})
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-misleading-indentation")
endif()

if(builtin_llvm)
  # Since debug builds of LLVM are quite large, we want to be able
  # to control the build types of ROOT and LLVM independently. The
  # logic below is to make that possible. LLVM is built in Release
  # mode unless a different build type is chosen via LLVM_BUILD_TYPE.

  if(NOT DEFINED LLVM_BUILD_TYPE)
    set(LLVM_BUILD_TYPE Release CACHE STRING "Build type used for LLVM")
  endif()

  message(STATUS "Building LLVM in '${LLVM_BUILD_TYPE}' mode.")

  if(NOT DEFINED LLVM_ENABLE_ASSERTIONS)
    if(CMAKE_BUILD_TYPE MATCHES "Debug"
     OR LLVM_BUILD_TYPE MATCHES "(Debug|RelWithDebInfo)")
      set(LLVM_ENABLE_ASSERTIONS TRUE)
      if(NOT DEFINED LLVM_ENABLE_DUMP)
        set(LLVM_ENABLE_DUMP TRUE)
      endif()
    else()
      set(LLVM_ENABLE_ASSERTIONS FALSE)
      set(LLVM_ENABLE_DUMP FALSE)
    endif()
  endif()

  # Regardless of LLVM_BUILD_TYPE and LLVM_ENABLE_ASSERTIONS, we never want to
  # "optimize llvm_unreachable() as undefined behavior" but trap if we hit this
  # in production builds.
  set(LLVM_UNREACHABLE_OPTIMIZE FALSE)

  set(_build_type ${CMAKE_BUILD_TYPE})

  # Multi-configuration generators ignore CMAKE_BUILD_TYPE, so
  # in that case we set the flags for all configurations to the
  # flags of the build type assigned to LLVM_BUILD_TYPE.

  if(MSVC OR XCODE)
    string(TOUPPER ${LLVM_BUILD_TYPE} LLVM_BUILD_TYPE)
    set(LLVM_C_FLAGS ${CMAKE_C_FLAGS_${LLVM_BUILD_TYPE}})
    set(LLVM_CXX_FLAGS ${CMAKE_CXX_FLAGS_${LLVM_BUILD_TYPE}})
    # On Windows, use the same compiler flags than ROOT and not
    # the other way around
    if(NOT MSVC)
      foreach(CONFIG ${CMAKE_CONFIGURATION_TYPES})
        string(TOUPPER ${CONFIG} CONFIG)
        set(CMAKE_C_FLAGS_${CONFIG} ${LLVM_C_FLAGS})
        set(CMAKE_CXX_FLAGS_${CONFIG} ${LLVM_CXX_FLAGS})
      endforeach()
    endif()
  elseif(NOT LLVM_BUILD_TYPE STREQUAL CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE ${LLVM_BUILD_TYPE})
  endif()

  set(BUILD_SHARED_LIBS FALSE)

  #---Remove the inherited include_directories()
  set_directory_properties(PROPERTIES INCLUDE_DIRECTORIES "")

  set(LLVM_ENABLE_PROJECTS "clang" CACHE STRING "")

  if(experimental_adaptivecpp)
    # Register AdaptiveCpp as an external project
    set(LLVM_EXTERNAL_PROJECTS "AdaptiveCpp" CACHE STRING "")
    set(LLVM_EXTERNAL_ADAPTIVECPP_SOURCE_DIR "${ADAPTIVE_CPP_SOURCE_DIR}" CACHE STRING "")
    set(LLVM_ADAPTIVECPP_LINK_INTO_TOOLS ON CACHE BOOL "") # To force-link the plugin into clang
  endif()

  # Always build LLVM with C++17. It is not necessary to compile with the same
  # C++ standard as the rest of ROOT and sometimes it doesn't even work.
  set(_cxx_standard ${CMAKE_CXX_STANDARD})
  set(CMAKE_CXX_STANDARD 17)

  #---Reduce log level to suppress STATUS messages from LLVM
  if(NOT DEFINED CMAKE_MESSAGE_LOG_LEVEL)
    set(CMAKE_MESSAGE_LOG_LEVEL "NOTICE")
    set(_unset_log_level TRUE)
  endif()

  #---Add the sub-directory excluding all the targets from all-----------------------------------------
  if(CMAKE_GENERATOR MATCHES "Xcode")
    add_subdirectory(llvm-project/llvm)
  else()
    add_subdirectory(llvm-project/llvm EXCLUDE_FROM_ALL)
  endif()

  if(DEFINED _unset_log_level)
    unset(CMAKE_MESSAGE_LOG_LEVEL)
  endif()

  set(CMAKE_CXX_STANDARD ${_cxx_standard})
  set(CMAKE_BUILD_TYPE ${_build_type})

  # Needed to make Cling plugins (clad) find LLVM.
  set(LLVM_DIR "${CMAKE_CURRENT_BINARY_DIR}/llvm-project/llvm")
  set(LLVM_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/llvm-project/llvm/include
    ${CMAKE_CURRENT_BINARY_DIR}/llvm-project/llvm/include
    CACHE STRING "LLVM include directories."
    )
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/llvm-project/llvm/cmake/modules")
  #---Set into parent scope LLVM_VERSION_MAJOR --------------------------------------------------------
  get_directory_property(_llvm_version_major DIRECTORY llvm-project/llvm DEFINITION LLVM_VERSION_MAJOR)
  set(LLVM_VERSION_MAJOR "${_llvm_version_major}" PARENT_SCOPE)
  #---Forward LLVM_TARGET_TRIPLE for check-cling-------------------------------------------------------
  get_directory_property(LLVM_TARGET_TRIPLE DIRECTORY llvm-project/llvm DEFINITION LLVM_TARGET_TRIPLE)
  #---Get back the potentially updated LLVM_TARGETS_TO_BUILD (expanding all/host/Native)---------------
  get_directory_property(LLVM_TARGETS_TO_BUILD DIRECTORY llvm-project/llvm DEFINITION LLVM_TARGETS_TO_BUILD)

  if(MSVC)
    if(CMAKE_GENERATOR MATCHES Ninja)
      set(LLVM_TABLEGEN_EXE "${LLVM_BINARY_DIR}/bin/llvm-tblgen.exe")
    else()
      set(LLVM_TABLEGEN_EXE "${LLVM_BINARY_DIR}/$<CONFIG>/bin/llvm-tblgen.exe")
    endif()
  else()
    set(LLVM_TABLEGEN_EXE "${LLVM_BINARY_DIR}/bin/llvm-tblgen")
  endif()
else()
  find_package(LLVM ${ROOT_LLVM_VERSION_REQUIRED_MAJOR}.1 REQUIRED CONFIG)
  message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_CMAKE_DIR}")

  separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
  add_definitions(${LLVM_DEFINITIONS_LIST})
  include_directories(${LLVM_INCLUDE_DIRS})

  # Make some LLVM variables globally available.
  set(LLVM_INCLUDE_DIRS ${LLVM_INCLUDE_DIRS} CACHE PATH "Path to llvm/include")
  set(LLVM_LIBRARY_DIR ${LLVM_LIBRARY_DIR} CACHE PATH "Path to llvm/lib")
  set(LLVM_LIBDIR_SUFFIX ${LLVM_LIBDIR_SUFFIX} CACHE STRING "Suffix of library directory name")

  find_program(LLVM_TABLEGEN_EXE "llvm-tblgen" ${LLVM_TOOLS_BINARY_DIR}
    NO_DEFAULT_PATH)

  # We already FORCE-d the CACHE value to OFF, but LLVMConfig.cmake might have
  # set the variable to ON again...
  set(LLVM_ENABLE_WARNINGS OFF)

  # They are used as destination of target generators.
  # We try to keep these locations consistent with the builtin_llvm. This is important
  # for the LLVMRES target.
  # FIXME: In longer term, we do not really need this and may want to adjust LLVMRES.
  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_CURRENT_BINARY_DIR}/llvm-project/llvm/${CMAKE_CFG_INTDIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_CURRENT_BINARY_DIR}/llvm-project/llvm/${CMAKE_CFG_INTDIR}/lib)

  if(WIN32 OR CYGWIN)
    # DLL platform -- put DLLs into bin.
    set(LLVM_SHLIB_OUTPUT_INTDIR ${LLVM_RUNTIME_OUTPUT_INTDIR})
  else()
    set(LLVM_SHLIB_OUTPUT_INTDIR ${LLVM_LIBRARY_OUTPUT_INTDIR})
  endif()

  option(LLVM_INSTALL_TOOLCHAIN_ONLY
    "Only include toolchain files in the 'install' target." OFF)

  option(LLVM_FORCE_USE_OLD_HOST_TOOLCHAIN
    "Set to ON to force using an old, unsupported host toolchain." OFF)
  option(CLANG_ENABLE_BOOTSTRAP "Generate the clang bootstrap target" OFF)

  include(AddLLVM)
  include(TableGen)
  include(HandleLLVMOptions)
  include(VersionFromVCS)

  if (NOT DEFINED LLVM_INCLUDE_TESTS)
    set(LLVM_INCLUDE_TESTS ON)
  endif()

  if(LLVM_INCLUDE_TESTS OR clingtest)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)

    # Check prebuilt llvm/utils.
    if(EXISTS ${LLVM_TOOLS_BINARY_DIR}/FileCheck${CMAKE_EXECUTABLE_SUFFIX}
        AND EXISTS ${LLVM_TOOLS_BINARY_DIR}/count${CMAKE_EXECUTABLE_SUFFIX}
        AND EXISTS ${LLVM_TOOLS_BINARY_DIR}/not${CMAKE_EXECUTABLE_SUFFIX})
      set(LLVM_UTILS_PROVIDED ON)
    endif()
    set(ROOT_LLVM_MAIN_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llvm-project/llvm/")
    if(EXISTS ${ROOT_LLVM_MAIN_SRC_DIR}/utils/lit/lit.py)
      # Note: path not really used, except for checking if lit was found
      set(LLVM_LIT ${ROOT_LLVM_MAIN_SRC_DIR}/utils/lit/lit.py CACHE PATH "The location of the lit test runner.")
      if(NOT LLVM_UTILS_PROVIDED)
        add_subdirectory(${ROOT_LLVM_MAIN_SRC_DIR}/utils/FileCheck utils/FileCheck)
        add_subdirectory(${ROOT_LLVM_MAIN_SRC_DIR}/utils/count utils/count)
        add_subdirectory(${ROOT_LLVM_MAIN_SRC_DIR}/utils/not utils/not)
        set(LLVM_UTILS_PROVIDED ON)
        set(CLANG_TEST_DEPS FileCheck count not)
      endif()
      # We do not run llvm tests in ROOT.
      #set(UNITTEST_DIR ${ROOT_LLVM_MAIN_SRC_DIR}/utils/unittest)
      #if(EXISTS ${UNITTEST_DIR}/googletest/include/gtest/gtest.h
      #    AND NOT EXISTS ${LLVM_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}gtest${CMAKE_STATIC_LIBRARY_SUFFIX}
      #    AND EXISTS ${UNITTEST_DIR}/CMakeLists.txt)
      #  add_subdirectory(${UNITTEST_DIR} utils/unittest)
      #endif()
    else()
      # Seek installed Lit.
      find_program(LLVM_LIT
                   NAMES llvm-lit lit.py lit
                   PATHS "${ROOT_LLVM_MAIN_SRC_DIR}/utils/lit"
                   DOC "Path to lit.py")
    endif()

    if(LLVM_LIT)
      # Define the default arguments to use with 'lit', and an option for the user
      # to override.
      set(LIT_ARGS_DEFAULT "-sv")
      if (MSVC OR XCODE)
        set(LIT_ARGS_DEFAULT "${LIT_ARGS_DEFAULT} --no-progress-bar")
      endif()
      set(LLVM_LIT_ARGS "${LIT_ARGS_DEFAULT}" CACHE STRING "Default options for lit")
      set(LIT_COMMAND "${LLVM_LIT}" CACHE STRING "Path to the LLVM LIT.")

      # On Win32 hosts, provide an option to specify the path to the GnuWin32 tools.
      if( WIN32 AND NOT CYGWIN )
        set(LLVM_LIT_TOOLS_DIR "" CACHE PATH "Path to GnuWin32 tools")
      endif()
    else()
      set(LLVM_INCLUDE_TESTS OFF)
    endif()
  endif()

  # We checked above that LLVM_VERSION is what we require in ROOT_LLVM_VERSION_REQUIRED_MAJOR.
  # To simplify code, just forward that requirement to the rest of ROOT, for example to
  # construct the resource directory in core/clingutils.
  set(LLVM_VERSION_MAJOR ${ROOT_LLVM_VERSION_REQUIRED_MAJOR} PARENT_SCOPE)

  # We are in the case of NOT builtin_llvm
  set(CLANG_BUILT_STANDALONE TRUE)
  if (builtin_clang)
    # remove clang-cpp from CLANG_LINKS_TO_CREATE to avoid clashes with
    # install-clang-cpp target defined by LLVM's cmake module
    set(CLANG_LINKS_TO_CREATE clang++ clang-cl)

    # Clang defaults this to LLVM_LINK_LLVM_DYLIB, which LLVMConfig.cmake may set to
    # ON; ROOT links no Clang tool against libclang-cpp.
    set(CLANG_LINK_CLANG_DYLIB OFF CACHE BOOL "Link Clang tools against libclang-cpp")

    # Always build LLVM with C++17. It is not necessary to compile with the same
    # C++ standard as the rest of ROOT and sometimes it doesn't even work.
    set(_cxx_standard ${CMAKE_CXX_STANDARD})
    set(CMAKE_CXX_STANDARD 17)

    add_subdirectory(llvm-project/clang EXCLUDE_FROM_ALL)
    
    set(CMAKE_CXX_STANDARD ${_cxx_standard})
  endif(builtin_clang)

  set(BACKEND_PACKAGE_STRING "LLVM ${LLVM_PACKAGE_VERSION}") # Used by cling
endif(builtin_llvm)

if (builtin_clang)
  if (builtin_llvm)
    set(CLANG_BINARY_DIR "${LLVM_BINARY_DIR}/tools/clang/")
  else()
    set(CLANG_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/llvm-project/clang/")
  endif()
  set(CLANG_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/llvm-project/clang/include
    ${CLANG_BINARY_DIR}/include
    CACHE STRING "Clang include directories.")
  if(builtin_llvm)
    set(CLANG_CMAKE_DIR "${LLVM_BINARY_DIR}/lib${LLVM_LIBDIR_SUFFIX}/cmake/clang/")
  else()
    set(CLANG_CMAKE_DIR "${CMAKE_BINARY_DIR}/lib${LLVM_LIBDIR_SUFFIX}/cmake/clang/")
  endif()
else()
  find_package(Clang REQUIRED CONFIG)
  message(STATUS "Found Clang ${CLANG_PACKAGE_VERSION} in ${CLANG_CMAKE_DIR}")

  # Forward CLANG_INSTALL_PREFIX and CLANG_INCLUDE_DIRS for use by core/clingutils/CMakeLists.txt
  set(CLANG_INSTALL_PREFIX ${CLANG_INSTALL_PREFIX} PARENT_SCOPE)
  set(CLANG_INCLUDE_DIRS ${CLANG_INCLUDE_DIRS} PARENT_SCOPE)
endif()

if(NOT builtin_llvm)
  # LLVMConfig.cmake (also included by ClangConfig.cmake) sets LLVM_TARGETS_TO_BUILD to
  # all targets of the external LLVM. Restrict it to ROOT_CLING_TARGET, so that cling
  # links and initialises only those.
  if(NOT "all" IN_LIST ROOT_CLING_TARGET)
    set(_cling_targets)
    foreach(_target ${ROOT_CLING_TARGET})
      set(_arch ${_target})
      if(_target STREQUAL "Native" OR _target STREQUAL "host")
        set(_arch "${LLVM_NATIVE_ARCH}")
      endif()
      if(_arch AND _arch IN_LIST LLVM_TARGETS_TO_BUILD)
        list(APPEND _cling_targets ${_arch})
      else()
        message(WARNING "LLVM target '${_target}' from ROOT_CLING_TARGET is not available in LLVM ${LLVM_PACKAGE_VERSION}")
      endif()
    endforeach()
    if(NOT _cling_targets)
      message(FATAL_ERROR "None of the LLVM targets in ROOT_CLING_TARGET (${ROOT_CLING_TARGET}) is available in LLVM ${LLVM_PACKAGE_VERSION} (${LLVM_TARGETS_TO_BUILD})")
    endif()
    list(REMOVE_DUPLICATES _cling_targets)
    set(LLVM_TARGETS_TO_BUILD ${_cling_targets})
  endif()
  message(STATUS "Cling will use the LLVM targets: ${LLVM_TARGETS_TO_BUILD}")
endif()

# Reset the compiler flags after compiling LLVM and Clang
set(CMAKE_CXX_FLAGS ${cxx_flags_prev})
unset(cxx_flags_prev)

add_custom_target(CLING)
set(CLING_LIBRARIES clingInterpreter;clingMetaProcessor;clingUtils CACHE STRING "")
if (builtin_cling)

  # Extract the compilation flags from LLVM and make them public to the
  # rest of ROOT so that we can compile against LLVM with matching flags.

  # LLVM doesn't really give us a API to get this with an in-source build
  # so we just use the normal way of doing this and read the llvm directory
  # compilation properties.
  if (builtin_llvm)
    get_directory_property(LLVM_DEFS DIRECTORY llvm-project/llvm COMPILE_DEFINITIONS)
    # Turns DEFINE1;DEFINE2 to -DDEFINE1 -DDEFINE2
    string (REPLACE ";" " -D" LLVM_DEFS ";${LLVM_DEFS}")
  endif()

  # FIXME: Reduce the usage of CLING_CXXFLAGS by adding a cmake routine in
  # RootMacros.cmake for all cling-dependent libraries
  if(MSVC)
    set(CLING_CXXFLAGS " ${LLVM_DEFS} -DNOMINMAX -D_XKEYCHECK_H")
  else()
    # FIXME: Work hard to remove -Wno-shadow and -Wno-unused-parameter
    set(CLING_CXXFLAGS " ${LLVM_DEFS} -fno-strict-aliasing -Wwrite-strings -Wno-shadow -Wno-unused-parameter")
  endif()

  # Set the flags in the parent scope for the rest of the cling-based libraries in ROOT.
  set(CLING_CXXFLAGS ${CLING_CXXFLAGS} PARENT_SCOPE)

  string(APPEND CMAKE_CXX_FLAGS ${CLING_CXXFLAGS})
  if (LLVM_ENABLE_PIC AND NOT MSVC)
    # FIXME: LLVM_ENABLE_PIC is ON by default, however not propagated to cling.
    # FIXME: fPIC is required by the linker for libCling. Can we do that using
    # cmake: set_property(TARGET clingInterpreter PROPERTY POSITION_INDEPENDENT_CODE ON)?
    string(APPEND CMAKE_CXX_FLAGS " -fPIC")
    string(APPEND CMAKE_C_FLAGS " -fPIC")
  endif(LLVM_ENABLE_PIC AND NOT MSVC)
  # Avoid cling being installed under ROOTSYS/include.
  set(CLING_ROOT_BUILD ON)
  # ROOT only consumes the cling libraries (see CLING_LIBRARIES); skip the
  # cling driver, libcling and the Jupyter kernel.
  set(CLING_MINIMAL ON CACHE BOOL "" FORCE)
  add_subdirectory(cling EXCLUDE_FROM_ALL)
  add_dependencies(CLING ${CLING_LIBRARIES})



  #---These are the libraries that we link ROOT with CLING---------------------------
  if (builtin_llvm)
    add_dependencies(CLING intrinsics_gen)
  endif()
  if (builtin_clang)
    add_dependencies(CLING clang-headers clang-resource-headers)
    # Windows (and some other LLVM setups) do not have that target available.
    if (TARGET clang-cmake-exports)
      add_dependencies(CLING clang-cmake-exports)
    endif()
  endif()
else()
  set(Cling_DIR ${LLVM_BINARY_DIR}/lib/cmake/cling/)
  find_package(Cling REQUIRED CONFIG PATHS ${Cling_DIR} "${Cling_DIR}/lib/cmake/cling" "${Cling_DIR}/cmake" NO_DEFAULT_PATH)
  find_package(Clang REQUIRED CONFIG PATHS ${Cling_DIR} "${Cling_DIR}/lib/cmake/clang" "${Cling_DIR}/cmake" NO_DEFAULT_PATH)

  # We need to consider not just the direct link dependencies, but also the
  # transitive link dependencies. Do this by starting with the set of direct
  # dependencies, then the dependencies of those dependencies, and so on.
  set(new_libs "clingMetaProcessor")
  set(link_libs ${new_libs})
  while(NOT "${new_libs}" STREQUAL "")
    foreach(lib ${new_libs})
      if(TARGET ${lib})
        get_target_property(lib_type ${lib} TYPE)
        if("${lib_type}" STREQUAL "STATIC_LIBRARY")
          list(APPEND static_libs ${lib})
        else()
          list(APPEND other_libs ${lib})
        endif()
        get_target_property(transitive_libs ${lib} INTERFACE_LINK_LIBRARIES)
        if (NOT transitive_libs)
          continue()
        endif()
        foreach(transitive_lib ${transitive_libs})
          list(FIND link_libs ${transitive_lib} idx)
          #if(TARGET ${transitive_lib} AND idx EQUAL -1)
          if(idx EQUAL -1)
            list(APPEND newer_libs ${transitive_lib})
            list(APPEND link_libs ${transitive_lib})
          endif()
        endforeach(transitive_lib)
      endif()
    endforeach(lib)
    set(new_libs ${newer_libs})
    set(newer_libs "")
  endwhile()
  set(CLING_DEPEND_LIBS ${link_libs} CACHE STRING "")
endif(builtin_cling)



#---Avoid to dependencies to system (e.g. atomic) libraries without modifying the LLVM code----------
if(CMAKE_SYSTEM_NAME STREQUAL Darwin)
  get_target_property(__libs LLVMSupport INTERFACE_LINK_LIBRARIES)
  list(REMOVE_ITEM __libs atomic)
  set_target_properties(LLVMSupport PROPERTIES INTERFACE_LINK_LIBRARIES "${__libs}")
endif()

#---Mark the LLVM/CLANG variables as advanced--------------------------------------------------------
get_cmake_property(variables CACHE_VARIABLES)
foreach(var ${variables})
  if(var MATCHES "^(CLANG|LLVM|CLING)_")
    mark_as_advanced(FORCE ${var})
  endif()
endforeach()
mark_as_advanced(FORCE BUG_REPORT_URL BUILD_CLANG_FORMAT_VS_PLUGIN BUILD_SHARED_LIBS BUILD_TESTING
                       C_INCLUDE_DIRS DEFAULT_SYSROOT FFI_INCLUDE_DIR FFI_LIBRARY_DIR
                       GCC_INSTALL_PREFIX LIBCLANG_BUILD_STATIC TOOL_INFO_PLIST)
mark_as_advanced(CLEAR LLVM_ENABLE_ASSERTIONS LLVM_BUILD_TYPE)

##################### CPPINTEROP ###########################

# Set InterOp to build with Cling, can be toggled to use Clang-REPL
set(CPPINTEROP_USE_CLING ON CACHE BOOL "" FORCE)
set(CPPINTEROP_USE_REPL OFF CACHE BOOL "" FORCE)

# Suppress CppInterOps install rules: ROOT ships CppInterOps public headers
# under $ROOTSYS/etc/cppinterop and does not install any build artifacts.
# This option adds clangCppInterOp with BUILDTREE_ONLY (add_llvm_library)
set(CPPINTEROP_INSTALL OFF CACHE BOOL "" FORCE)

# Disable testing on InterOp if ROOT's testing is OFF (enabled by default)
if(testing)
  set(CPPINTEROP_ENABLE_TESTING ON CACHE BOOL "Enable gtest in CppInterOp" FORCE)
else()
  set(CPPINTEROP_ENABLE_TESTING OFF CACHE BOOL "Enable gtest in CppInterOp" FORCE)
endif()


add_subdirectory(CppInterOp)
if(TARGET CppInterOpUnitTests)
  set_target_properties(CppInterOpUnitTests PROPERTIES EXCLUDE_FROM_ALL OFF)
endif()

# Stage CppInterOp's public headers + tblgen-generated .inc files into
# ${CMAKE_BINARY_DIR}/etc/cppinterop/CppInterOp/. Based on how
# core/clingutils ships Cling runtime headers into etc/cling/
set(cppinterop_etcdir ${CMAKE_BINARY_DIR}/etc/cppinterop/CppInterOp)
set(cppinterop_gen_dir ${CMAKE_BINARY_DIR}/interpreter/CppInterOp/include/CppInterOp)
set(cppinterop_src_files
  ${CMAKE_CURRENT_SOURCE_DIR}/CppInterOp/include/CppInterOp/CppInterOp.h
  ${CMAKE_CURRENT_SOURCE_DIR}/CppInterOp/include/CppInterOp/CppInterOpTypes.h
  ${CMAKE_CURRENT_SOURCE_DIR}/CppInterOp/include/CppInterOp/Dispatch.h
  ${CMAKE_CURRENT_SOURCE_DIR}/CppInterOp/include/CppInterOp/Box.h
  ${cppinterop_gen_dir}/BuildInfo.inc
  ${cppinterop_gen_dir}/CppInterOpAPI.inc
  ${cppinterop_gen_dir}/CppInterOpDecl.inc
)
set(cppinterop_staged_files)
foreach(src ${cppinterop_src_files})
  get_filename_component(name ${src} NAME)
  list(APPEND cppinterop_staged_files ${cppinterop_etcdir}/${name})
endforeach()

add_custom_command(
  OUTPUT ${cppinterop_staged_files}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${cppinterop_etcdir}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${cppinterop_src_files} ${cppinterop_etcdir}/
  DEPENDS ${cppinterop_src_files} CppInterOpTableGen
  COMMENT "Staging CppInterOp headers into etc/cppinterop/CppInterOp/")
add_custom_target(CppInterOpEtc DEPENDS ${cppinterop_staged_files})
add_dependencies(clangCppInterOp CppInterOpEtc)

install(FILES ${cppinterop_staged_files}
        DESTINATION ${CMAKE_INSTALL_SYSCONFDIR}/cppinterop/CppInterOp)
