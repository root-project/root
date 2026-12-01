# Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

# **PLEASE UPDATE ALSO THE FOLLOWING LINE WHEN UPDATING THE VERSION**
# 22 July 2024, https://github.com/lz4/lz4/releases/tag/v1.10.0
set(ROOT_LZ4_VERSION 1.10.0)
set(ROOT_LZ4_HASH "537512904744b35e232912055ccf8ec66d768639ff3abe5788d90d792ec5f48b")

project(LZ4 C)

set(ROOT_LZ4_PREFIX ${CMAKE_BINARY_DIR}/builtins/LZ4-prefix)
set(ROOT_LZ4_LIBRARY ${ROOT_LZ4_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}lz4${CMAKE_STATIC_LIBRARY_SUFFIX})

if(MSVC)
    # In the MSVC case, we forward the default C++ configuration flags because
    # they are changed by ROOT in SetUpWindows.cmake.
    set(lz4_extra_cmake_args
        -DCMAKE_CXXFLAGS_RELWITHDEBINFO=${CMAKE_CXX_FLAGS_RELWITHDEBINFO}
        -DCMAKE_CXXFLAGS_RELEASE=${CMAKE_CXX_FLAGS_RELEASE}
        -DCMAKE_CXXFLAGS_DEBUG=${CMAKE_CXX_FLAGS_DEBUG})
    if(NOT CMAKE_GENERATOR MATCHES Ninja)
        if(winrtdebug)
            set(ROOT_LZ4_BUILD_COMMAND_FLAGS "--config Debug")
        else()
            set(ROOT_LZ4_BUILD_COMMAND_FLAGS "--config $<IF:$<CONFIG:Debug,RelWithDebInfo>,RelWithDebInfo,Release>")
        endif()
    endif()
endif()

ExternalProject_Add(
    BUILTIN_LZ4
    DOWNLOAD_DIR ${ROOT_DOWNLOAD_DIR}
    URL ${lcgpackages}/lz4-${ROOT_LZ4_VERSION}.tar.gz
        https://github.com/lz4/lz4/releases/download/v${ROOT_LZ4_VERSION}/lz4-${ROOT_LZ4_VERSION}.tar.gz
    URL_HASH SHA256=${ROOT_LZ4_HASH}
    PREFIX ${ROOT_LZ4_PREFIX}
    SOURCE_SUBDIR "build/cmake"
    CMAKE_ARGS -G ${CMAKE_GENERATOR}
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_LIBDIR=<INSTALL_DIR>/lib
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DCMAKE_CXX_VISIBILITY_PRESET=hidden
    -DCMAKE_C_VISIBILITY_PRESET=hidden
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_STATIC_LIBS=ON
    ${lz4_extra_cmake_args}
    BUILD_COMMAND ${CMAKE_COMMAND} --build "<SOURCE_DIR>/<SOURCE_SUBDIR>" ${ROOT_LZ4_BUILD_COMMAND_FLAGS}
    INSTALL_COMMAND ${CMAKE_COMMAND} --install  "<SOURCE_DIR>/<SOURCE_SUBDIR>" ${ROOT_LZ4_BUILD_COMMAND_FLAGS}
    LOG_DOWNLOAD 1 LOG_CONFIGURE 1 LOG_BUILD 1 LOG_INSTALL 1 LOG_OUTPUT_ON_FAILURE 1
    BUILD_IN_SOURCE 1
    BUILD_BYPRODUCTS ${ROOT_LZ4_LIBRARY}
    TIMEOUT 600
)


set(LZ4_INCLUDE_DIR ${ROOT_LZ4_PREFIX}/include)
file(MAKE_DIRECTORY ${LZ4_INCLUDE_DIR})

add_library(LZ4::LZ4 STATIC IMPORTED GLOBAL)
add_dependencies(LZ4::LZ4 BUILTIN_LZ4)
target_include_directories(LZ4::LZ4 INTERFACE ${LZ4_INCLUDE_DIR})
set_target_properties(LZ4::LZ4 PROPERTIES IMPORTED_LOCATION ${ROOT_LZ4_LIBRARY})

# Set the canonical output of find_package according to
# https://cmake.org/cmake/help/latest/manual/cmake-developer.7.html#standard-variable-names
set(LZ4_INCLUDE_DIRS ${LZ4_INCLUDE_DIR} PARENT_SCOPE)
set(LZ4_LIBRARIES ${ROOT_LZ4_LIBRARY} PARENT_SCOPE)
set(LZ4_FOUND TRUE PARENT_SCOPE)
set(LZ4_VERSION ${ROOT_LZ4_VERSION} PARENT_SCOPE)

set_property(GLOBAL APPEND PROPERTY ROOT_EXTERNAL_PROJECTS BUILTIN_LZ4)
