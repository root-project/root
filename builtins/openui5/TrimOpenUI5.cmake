# Remove the parts of the openui5 runtime that ROOT's web GUIs do not use.
#
# The runtime archive contains every openui5 library, all themes and texts in
# every language, plus a debug copy and a source map of each script; installed
# as is, it takes about 450 MB. Keep only the libraries used by ROOT (and the
# ones they depend on), the themes ROOT uses, English texts, and no debug
# sources, which brings it down to about 120 MB.
#
# Usage: cmake -DOPENUI5_DIR=<distribution directory> -P TrimOpenUI5.cmake

cmake_minimum_required(VERSION 3.26)

if(NOT IS_DIRECTORY "${OPENUI5_DIR}/resources")
  message(FATAL_ERROR "OPENUI5_DIR='${OPENUI5_DIR}' does not contain a resources directory")
endif()
set(resources "${OPENUI5_DIR}/resources")

# Libraries used by ROOT's ui5/ and js/ code; their dependencies are kept too.
set(keep_libraries
  sap.m
  sap.tnt
  sap.ui.codeeditor
  sap.ui.commons
  sap.ui.core
  sap.ui.layout
  sap.ui.table
  sap.ui.unified
  sap.uxap
)
set(keep_themes base sap_fiori_3 sap_fiori_3_dark sap_horizon sap_horizon_dark)

# Find all libraries and their dependencies from their manifest.json
file(GLOB_RECURSE manifests "${resources}/*/manifest.json")
set(all_libraries)
foreach(manifest IN LISTS manifests)
  file(READ "${manifest}" json)
  string(JSON type ERROR_VARIABLE err GET "${json}" "sap.app" "type")
  if(err OR NOT type STREQUAL "library")
    continue()
  endif()
  string(JSON name GET "${json}" "sap.app" "id")
  get_filename_component(dir "${manifest}" DIRECTORY)
  set(lib_dir_${name} "${dir}")
  set(lib_deps_${name})
  # Lazy dependencies are kept as well, they may be loaded at runtime
  string(JSON libs ERROR_VARIABLE err GET "${json}" "sap.ui5" "dependencies" "libs")
  if(NOT err)
    string(JSON n LENGTH "${libs}")
    if(n GREATER 0)
      math(EXPR last "${n} - 1")
      foreach(i RANGE ${last})
        string(JSON dep MEMBER "${libs}" ${i})
        list(APPEND lib_deps_${name} ${dep})
      endforeach()
    endif()
  endif()
  list(APPEND all_libraries ${name})
endforeach()

set(keep)
set(todo ${keep_libraries})
while(todo)
  list(POP_FRONT todo name)
  if(name IN_LIST keep)
    continue()
  endif()
  if(NOT name IN_LIST all_libraries)
    message(FATAL_ERROR "openui5 library ${name} is needed by ROOT but not part of the runtime")
  endif()
  list(APPEND keep ${name})
  list(APPEND todo ${lib_deps_${name}})
endwhile()
list(SORT keep)
message(STATUS "Keeping openui5 libraries: ${keep}")

# Remove the libraries that are not kept, unless a kept library lives inside
foreach(name IN LISTS all_libraries)
  if(name IN_LIST keep)
    continue()
  endif()
  set(dir "${lib_dir_${name}}")
  set(contains_kept FALSE)
  foreach(k IN LISTS keep)
    string(FIND "${lib_dir_${k}}/" "${dir}/" pos)
    if(pos EQUAL 0)
      set(contains_kept TRUE)
    endif()
  endforeach()
  if(NOT contains_kept)
    file(REMOVE_RECURSE "${dir}")
  endif()
endforeach()

# Remove the themes that are not used
file(GLOB_RECURSE entries LIST_DIRECTORIES TRUE "${resources}/*")
foreach(dir IN LISTS entries)
  get_filename_component(parent "${dir}" DIRECTORY)
  get_filename_component(parent_name "${parent}" NAME)
  get_filename_component(theme "${dir}" NAME)
  if(IS_DIRECTORY "${dir}" AND parent_name STREQUAL "themes" AND NOT theme IN_LIST keep_themes)
    file(REMOVE_RECURSE "${dir}")
  endif()
endforeach()

# Remove debug sources, source maps, and texts in languages other than English
file(GLOB_RECURSE files "${resources}/*")
foreach(f IN LISTS files)
  get_filename_component(name "${f}" NAME)
  if(name MATCHES "-dbg\\." OR name MATCHES "\\.map$"
     OR (name MATCHES "^messagebundle_" AND NOT name MATCHES "^messagebundle_en")
     OR (f MATCHES "/cldr/" AND NOT name STREQUAL "en.json"))
    file(REMOVE "${f}")
  endif()
endforeach()

# Remove the bootstrap variants other than sap-ui-core.js, which is the one
# JSROOT loads, and the test frameworks
file(GLOB bootstraps "${resources}/sap-ui-*.js")
foreach(f IN LISTS bootstraps)
  get_filename_component(name "${f}" NAME)
  if(NOT name STREQUAL "sap-ui-core.js")
    file(REMOVE "${f}")
  endif()
endforeach()
file(REMOVE_RECURSE "${resources}/sap/ui/test" "${resources}/sap/ui/qunit")
file(GLOB_RECURSE pseudo_locales "${resources}/messagebundle_en_US_sap*.properties")
file(REMOVE ${pseudo_locales})

# Keep only the ACE editor modes that RBrowser uses (see setType() calls in
# ui5/browser/controller/Browser.controller.js), the themes that
# sap.ui.codeeditor uses, and the extensions for completion and search
set(ace "${resources}/sap/ui/codeeditor/js/ace")
set(ace_modes c_cpp css fortran html javascript json latex markdown plain_text python sh xml)
set(ace_workers base css html javascript json xml)
set(ace_extensions language_tools beautify searchbox)
file(GLOB ace_files "${ace}/*.js" "${ace}/snippets/*.js")
foreach(f IN LISTS ace_files)
  get_filename_component(name "${f}" NAME_WE)
  get_filename_component(dir "${f}" DIRECTORY)
  if(dir STREQUAL "${ace}/snippets")
    set(keep FALSE)
    if(name IN_LIST ace_modes)
      set(keep TRUE)
    endif()
  elseif(name STREQUAL "ace")
    set(keep TRUE)
  elseif(name MATCHES "^(mode|worker|ext|theme)-(.+)$")
    set(kind "${CMAKE_MATCH_1}")
    set(what "${CMAKE_MATCH_2}")
    set(keep FALSE)
    if((kind STREQUAL "mode" AND what IN_LIST ace_modes)
       OR (kind STREQUAL "worker" AND what IN_LIST ace_workers)
       OR (kind STREQUAL "ext" AND what IN_LIST ace_extensions)
       OR (kind STREQUAL "theme" AND what MATCHES "^tomorrow"))
      set(keep TRUE)
    endif()
  else()
    # keybinding-*.js and anything else at the top level of ace/
    set(keep FALSE)
  endif()
  if(NOT keep)
    file(REMOVE "${f}")
  endif()
endforeach()

# Remove the directories left empty, deepest first
file(GLOB_RECURSE entries LIST_DIRECTORIES TRUE "${resources}/*")
set(dirs)
foreach(e IN LISTS entries)
  if(IS_DIRECTORY "${e}")
    list(APPEND dirs "${e}")
  endif()
endforeach()
list(SORT dirs ORDER DESCENDING)
foreach(dir IN LISTS dirs)
  file(GLOB children "${dir}/*")
  if(NOT children)
    file(REMOVE "${dir}")
  endif()
endforeach()
