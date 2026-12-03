# Check that every openui5 module and library referenced by ROOT's web GUIs
# is present in the (trimmed) openui5 runtime.
#
# Usage: cmake -DOPENUI5_DIR=<distribution directory> -DUI5_DIR=<ROOT's ui5/>
#              [-DJSROOT_DIR=<JSROOT's modules/>] -P CheckOpenUI5.cmake
#
# JSROOT_DIR is optional: without builtin_jsroot, JSROOT is not in the build
# tree and only ROOT's own sources are checked.
#
# References are found as string literals: module paths like
# 'sap/m/Button' (sap.ui.define, sap.ui.require), and library or namespace
# names like sap.ui.table in XML view namespaces, openui5libs lists and
# loadLibrary() calls.

cmake_minimum_required(VERSION 3.26)

set(resources "${OPENUI5_DIR}/resources")
if(NOT IS_DIRECTORY "${resources}")
  message(FATAL_ERROR "OPENUI5_DIR='${OPENUI5_DIR}' does not contain a resources directory")
endif()

set(files)
set(dirs "${UI5_DIR}")
if(DEFINED JSROOT_DIR)
  list(APPEND dirs "${JSROOT_DIR}")
endif()
foreach(dir IN LISTS dirs)
  if(NOT IS_DIRECTORY "${dir}")
    message(FATAL_ERROR "'${dir}' is not a directory")
  endif()
  file(GLOB_RECURSE found "${dir}/*.js" "${dir}/*.mjs" "${dir}/*.xml" "${dir}/*.html" "${dir}/*.htm")
  list(APPEND files ${found})
endforeach()
if(NOT files)
  list(JOIN dirs "' and '" dirs)
  message(FATAL_ERROR "No sources found in '${dirs}'")
endif()

set(modules)
set(names)
set(dynamic)
foreach(f IN LISTS files)
  # Skip openui5 itself if a source directory happens to contain it
  if(f MATCHES "/openui5/|/distribution/resources/")
    continue()
  endif()
  file(READ "${f}" text)
  # Module paths: "sap/m/Button", 'sap/ui/core/mvc/Controller'
  string(REGEX MATCHALL "[\"']sap/[A-Za-z0-9_./-]+[\"']" found "${text}")
  foreach(m IN LISTS found)
    string(REGEX REPLACE "^[\"'](.*)[\"']$" "\\1" m "${m}")
    list(APPEND modules "${m}")
  endforeach()
  # Module paths built at runtime cannot be checked; report them
  string(REGEX MATCHALL "[\"'`]sap/[A-Za-z0-9_./-]*[\"'`] *\\+|`sap/[^`]*\\$\\{" found "${text}")
  foreach(m IN LISTS found)
    list(APPEND dynamic "${f}: ${m}")
  endforeach()
  # Libraries and namespaces by name: XML view namespaces (xmlns:m="sap.m"),
  # openui5libs lists ("sap.m, sap.ui.layout") and loadLibrary("sap.m")
  string(REGEX MATCHALL "xmlns(:[A-Za-z0-9_]+)?=[\"']sap\\.[A-Za-z0-9_.]+[\"']" found "${text}")
  string(REGEX MATCHALL "openui5libs[^\"']*[\"'][^\"']*[\"']" libs "${text}")
  string(REGEX MATCHALL "loadLibrary\\( *[\"']sap\\.[A-Za-z0-9_.]+[\"']" loads "${text}")
  foreach(s IN LISTS found libs loads)
    string(REGEX MATCHALL "sap\\.[A-Za-z0-9_]+(\\.[A-Za-z0-9_]+)*" ns "${s}")
    list(APPEND names ${ns})
  endforeach()
endforeach()
list(REMOVE_DUPLICATES modules)
list(REMOVE_DUPLICATES names)

set(missing)
foreach(m IN LISTS modules)
  if(NOT EXISTS "${resources}/${m}.js" AND NOT EXISTS "${resources}/${m}")
    list(APPEND missing "module ${m}")
  endif()
endforeach()
foreach(n IN LISTS names)
  string(REPLACE "." "/" p "${n}")
  # A library or namespace is a directory; a dotted name can also be a module
  if(NOT IS_DIRECTORY "${resources}/${p}" AND NOT EXISTS "${resources}/${p}.js")
    list(APPEND missing "namespace ${n}")
  endif()
endforeach()

list(LENGTH modules n_modules)
list(LENGTH names n_names)
message(STATUS "Checked ${n_modules} openui5 module paths and ${n_names} dotted names")
if(dynamic)
  list(JOIN dynamic "\n  " dynamic)
  message(WARNING "openui5 module names built at runtime cannot be checked:\n  ${dynamic}")
endif()
if(missing)
  list(JOIN missing "\n  " missing)
  message(FATAL_ERROR "Referenced by ROOT but missing from ${OPENUI5_DIR}:\n  ${missing}")
endif()
