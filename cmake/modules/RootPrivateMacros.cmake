# Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

#---------------------------------------------------------------------------------------------------
#  RootPrivateMacros.cmake
#  Macros and functions used to configure ROOT itself: checking the internet connection, and the
#  source archives that the build would download.
#---------------------------------------------------------------------------------------------------

#----------------------------------------------------------------------------
# macro ROOT_CHECK_CONNECTION(option)
# Try to download a file to check internet connection.
# If fail-on-missing=ON is set, a failed connection check will cause a fatal
# configuration error.
# Input variables:
#    option:
#        A hint to the user on which option to set to avoid the part of the
#        configuration that requested the connection check.
# Output variables:
#    NO_CONNECTION:
#        This variable is set based on the result of the connection check:
#          - FALSE: An active internet connection was found.
#          - TRUE: No internet connection was found or the download failed.
# Note: if the value of NO_CONNECTION is already FALSE, when calling the
#       macro, the connection check will not run again.
# Note: if ROOT_DOWNLOAD_DIR already contains archives, the check is skipped:
#       the archives of the builtins are taken from there, so the build is
#       expected to work without network access (see RootBuildOptions.cmake).
#----------------------------------------------------------------------------
macro(ROOT_CHECK_CONNECTION option)
  # Do something only if connection check is not already done
  if(NOT DEFINED NO_CONNECTION)
    file(GLOB _root_downloaded_archives
         "${ROOT_DOWNLOAD_DIR}/*.tar.gz" "${ROOT_DOWNLOAD_DIR}/*.tgz"
         "${ROOT_DOWNLOAD_DIR}/*.tar.bz2" "${ROOT_DOWNLOAD_DIR}/*.zip")
    if(forbid_downloads)
      # Nothing is downloaded: ROOT_CHECK_DOWNLOADS() checks that the archives
      # are all in ROOT_DOWNLOAD_DIR instead.
      set(NO_CONNECTION FALSE)
    elseif(_root_downloaded_archives)
      message(STATUS "ROOT_DOWNLOAD_DIR already contains archives, skipping the internet connectivity check")
      set(NO_CONNECTION FALSE)
    elseif(NOT check_connection)
      # If the connection check is disabled, just assume there is internet
      # connection
      set(NO_CONNECTION FALSE)
    else()
      message(STATUS "Checking internet connectivity")
      file(DOWNLOAD https://root.cern/files/cmake_connectivity_test.txt ${CMAKE_CURRENT_BINARY_DIR}/cmake_connectivity_test.txt
        TIMEOUT 10 STATUS DOWNLOAD_STATUS
      )
      # Get the status code from the download status
      list(GET DOWNLOAD_STATUS 0 STATUS_CODE)
      # Check if download was successful.
      if(${STATUS_CODE} EQUAL 0)
        # Success
        message(STATUS "Checking internet connectivity - found")
        # Now let's delete the file
        file(REMOVE ${CMAKE_CURRENT_BINARY_DIR}/cmake_connectivity_test.txt)
        set(NO_CONNECTION FALSE)
      else()
        # Error
        if(fail-on-missing)
          message(FATAL_ERROR "No internet connection. Please check your connection, set '-D${option}' or disable 'fail-on-missing' to automatically disable options requiring internet access. You can also bypass the connection check with -Dcheck_connection=OFF.")
        endif()
        message(STATUS "Checking internet connectivity - failed: will not automatically download external dependencies. You can bypass the connection check with -Dcheck_connection=OFF.")
        set(NO_CONNECTION TRUE)
      endif()
    endif()
    unset(_root_downloaded_archives)
  endif()
endmacro()

#----------------------------------------------------------------------------
# function _root_check_archive(<result> <label> <file> <hash> <url>...)
# Set <result> to an explanation if <file> is missing or does not match <hash>
# (<ALGO>=<hex>, as in URL_HASH), i.e. if it would be downloaded from <url>...,
# and to an empty string otherwise.
#----------------------------------------------------------------------------
function(_root_check_archive result label file hash)
  string(REPLACE ";" "\n      " _urls "${ARGN}")
  set(_problem "")
  if(NOT hash MATCHES "^([A-Z0-9_]+)=([0-9A-Fa-f]+)$")
    # ExternalProject downloads again an archive without a hash.
    set(_problem "\n  ${label}: ${file} has no URL_HASH, it would always be downloaded from\n      ${_urls}")
  elseif(NOT EXISTS "${file}")
    set(_problem "\n  ${label}: ${file} is missing, it would be downloaded from\n      ${_urls}")
  else()
    set(_algo "${CMAKE_MATCH_1}")
    string(TOLOWER "${CMAKE_MATCH_2}" _expected)
    file(${_algo} "${file}" _actual)
    if(NOT _actual STREQUAL _expected)
      # ExternalProject would remove it and download it again.
      set(_problem "\n  ${label}: ${file} has the wrong hash, it would be downloaded again from\n      ${_urls}\n    expected ${_algo}=${_expected}\n    found    ${_algo}=${_actual}")
    endif()
  endif()
  set(${result} "${_problem}" PARENT_SCOPE)
endfunction()

#----------------------------------------------------------------------------
# function ROOT_CHECK_DOWNLOAD(<name> FILE <file> URL_HASH <hash> URLS <url>...)
# For downloads that happen while configuring (FetchContent), which
# ROOT_CHECK_DOWNLOADS() runs too late to catch: with forbid_downloads=ON, stop
# the configuration if <file> is missing or does not match <hash>.
#----------------------------------------------------------------------------
function(ROOT_CHECK_DOWNLOAD name)
  if(NOT forbid_downloads)
    return()
  endif()
  cmake_parse_arguments(ARG "" "FILE;URL_HASH" "URLS" ${ARGN})
  _root_check_archive(_problem ${name} "${ARG_FILE}" "${ARG_URL_HASH}" ${ARG_URLS})
  if(_problem)
    message(FATAL_ERROR "forbid_downloads is ON, but the configuration would download:${_problem}\n"
      "Provide the archive in ROOT_DOWNLOAD_DIR (${ROOT_DOWNLOAD_DIR}), disable the options "
      "requiring it, or set -Dforbid_downloads=OFF to allow the download.")
  endif()
endfunction()

#----------------------------------------------------------------------------
# function ROOT_CHECK_DOWNLOADS()
# For the external projects registered in the ROOT_EXTERNAL_PROJECTS global
# property, list the source archives that are not in their DOWNLOAD_DIR
# (ROOT_DOWNLOAD_DIR for the builtins) with the expected URL_HASH, i.e. that
# the build will download, and the repositories it will clone. With
# forbid_downloads=ON, stop the configuration if there are any. To be called
# once all the subdirectories are added.
#----------------------------------------------------------------------------
function(ROOT_CHECK_DOWNLOADS)
  get_property(_projects GLOBAL PROPERTY ROOT_EXTERNAL_PROJECTS)
  set(_missing)
  set(_urls_missing)
  set(_n_archives 0)
  foreach(_target IN LISTS _projects)
    # ExternalProject_Add() keeps its arguments in the _EP_<ARGUMENT>
    # properties of its target. They are read with get_property() rather than
    # ExternalProject_Get_Property(), which fails for arguments not given.
    foreach(_vcs GIT HG SVN CVS)
      get_property(_repository TARGET ${_target} PROPERTY _EP_${_vcs}_REPOSITORY)
      if(_repository)
        string(APPEND _missing "\n  ${_target}: clones ${_repository}")
        list(APPEND _urls_missing "${_repository}")
      endif()
    endforeach()
    get_property(_urls TARGET ${_target} PROPERTY _EP_URL)
    if(NOT _urls MATCHES "^[a-z]+://" OR _urls MATCHES "^file://")
      continue() # nothing to download, or a local file
    endif()
    # The name of the downloaded file, as ExternalProject computes it.
    get_property(_name TARGET ${_target} PROPERTY _EP_DOWNLOAD_NAME)
    if(NOT _name)
      list(GET _urls 0 _name)
    endif()
    get_property(_no_extract TARGET ${_target} PROPERTY _EP_DOWNLOAD_NO_EXTRACT)
    if(_name MATCHES "([^/\\?#]+(\\.|=)(7z|tar|tar\\.bz2|tar\\.gz|tar\\.xz|tbz2|tgz|txz|zip))([/?#].*)?$")
      set(_name "${CMAKE_MATCH_1}")
    elseif(_no_extract)
      get_filename_component(_name "${_name}" NAME)
    else()
      set(_name "archive.tar")
    endif()
    get_property(_download_dir TARGET ${_target} PROPERTY _EP_DOWNLOAD_DIR)
    get_property(_hash TARGET ${_target} PROPERTY _EP_URL_HASH)
    get_property(_md5 TARGET ${_target} PROPERTY _EP_URL_MD5)
    if(NOT _hash AND _md5)
      set(_hash "MD5=${_md5}")
    endif()
    math(EXPR _n_archives "${_n_archives} + 1")
    _root_check_archive(_problem ${_target} "${_download_dir}/${_name}" "${_hash}" ${_urls})
    if(_problem)
      string(APPEND _missing "${_problem}")
      list(GET _urls 0 _url)
      list(APPEND _urls_missing "${_url}")
    endif()
  endforeach()
  if(_missing AND forbid_downloads)
    message(FATAL_ERROR "forbid_downloads is ON, but the build would download:${_missing}\n"
      "Provide the missing archives in ROOT_DOWNLOAD_DIR (${ROOT_DOWNLOAD_DIR}), disable the options "
      "requiring them, or set -Dforbid_downloads=OFF to allow the downloads.")
  elseif(_urls_missing)
    message(STATUS "Following packages will be downloaded to ${ROOT_DOWNLOAD_DIR} directory")
    foreach(_url IN LISTS _urls_missing)
      message("       ${_url}")
    endforeach()
    message("")
  elseif(_n_archives GREATER 0)
    message(STATUS "All ${_n_archives} source archives found in ${ROOT_DOWNLOAD_DIR} with the expected hash, nothing to download")
  endif()
endfunction()

#----------------------------------------------------------------------------
# macro ROOT_CHECK_CONNECTION_AND_DISABLE_OPTION(option_name)
# Check internet connection. If no connection, either disable the option or
# stop the configuration with a FATAL_ERROR in case of fail-on-missing=ON.
#----------------------------------------------------------------------------
macro(ROOT_CHECK_CONNECTION_AND_DISABLE_OPTION option_name)
  ROOT_CHECK_CONNECTION("${option_name}=OFF")
  if(NO_CONNECTION)
    message(STATUS "No internet connection, disabling '${option_name}' option")
    set(${option_name} OFF CACHE BOOL "Disabled because there is no internet connection" FORCE)
  endif()
endmacro()
