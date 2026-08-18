# Copyright (C) 1995-2021, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

set(root_build_options)

#---------------------------------------------------------------------------------------------------
#---ROOT_BUILD_OPTION( name defvalue [description] )
#---------------------------------------------------------------------------------------------------
function(ROOT_BUILD_OPTION opt defvalue)
  if(ARGN)
    set(description ${ARGN})
  else()
    set(description " ")
  endif()
  set(${opt}_defvalue    ${defvalue} PARENT_SCOPE)
  set(${opt}_description ${description} PARENT_SCOPE)
  set(root_build_options  ${root_build_options} ${opt} PARENT_SCOPE )
endfunction()

#---------------------------------------------------------------------------------------------------
#---ROOT_APPLY_OPTIONS()
#---------------------------------------------------------------------------------------------------
function(ROOT_APPLY_OPTIONS)
  foreach(opt ${root_build_options})
     option(${opt} "${${opt}_description}" ${${opt}_defvalue})
  endforeach()
endfunction()

#---------------------------------------------------------------------------------------------------
#---ROOT_GET_OPTIONS(result ENABLED)
#---------------------------------------------------------------------------------------------------
function(ROOT_GET_OPTIONS result)
  CMAKE_PARSE_ARGUMENTS(ARG "ENABLED" "" "" ${ARGN})
  set(enabled)
  foreach(opt ${root_build_options})
    if(ARG_ENABLED)
      if(${opt})
        set(enabled "${enabled} ${opt}")
      endif()
    else()
      set(enabled "${enabled} ${opt}")
    endif()
  endforeach()
  set(${result} "${enabled}" PARENT_SCOPE)
endfunction()

#---------------------------------------------------------------------------------------------------
#---ROOT_SHOW_ENABLED_OPTIONS()
#---------------------------------------------------------------------------------------------------
function(ROOT_SHOW_ENABLED_OPTIONS)
  set(enabled_opts)
  ROOT_GET_OPTIONS(enabled_opts ENABLED)
  foreach(opt ${enabled_opts})
    message(STATUS "Enabled support for: ${opt}")
  endforeach()
endfunction()

#---------------------------------------------------------------------------------------------------
#---ROOT_WRITE_OPTIONS(file )
#---------------------------------------------------------------------------------------------------
function(ROOT_WRITE_OPTIONS file)
  file(WRITE ${file} "#---Options enabled for the build of ROOT-----------------------------------------------\n")
  foreach(opt ${root_build_options})
    if(${opt})
      file(APPEND ${file} "set(${opt} ON)\n")
    else()
      file(APPEND ${file} "set(${opt} OFF)\n")
    endif()
  endforeach()
endfunction()

#--------------------------------------------------------------------------------------------------
#---Full list of options with their descriptions and default values
#   The default value can be changed as many times as we wish before calling ROOT_APPLY_OPTIONS()
#--------------------------------------------------------------------------------------------------

ROOT_BUILD_OPTION(arrow OFF "Enable support for Apache Arrow")
ROOT_BUILD_OPTION(asimage ON "Enable support for image processing via libAfterImage")
ROOT_BUILD_OPTION(asserts OFF "Enable asserts (defaults to ON for CMAKE_BUILD_TYPE=Debug and/or dev=ON)")
ROOT_BUILD_OPTION(builtin_bvh ON "Build bvh from an in-built source tarball (does not require network)")
ROOT_BUILD_OPTION(builtin_cdt ON "Build CDT from an in-built source tarball (does not require network)")
ROOT_BUILD_OPTION(builtin_cfitsio OFF "Build CFITSIO from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_clang ON "Build bundled copy of Clang (advanced option)")
MARK_AS_ADVANCED(builtin_clang)
ROOT_BUILD_OPTION(builtin_cling ON "Build bundled copy of Cling. Only build with an external cling if you know what you are doing: associating ROOT commits with cling commits is tricky. (advanced option)")
MARK_AS_ADVANCED(builtin_cling)
ROOT_BUILD_OPTION(builtin_civetweb OFF "Build civetweb from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_fftw3 OFF "Build FFTW3 from an automatically downloaded source tarball (requires network) [GPL]")
ROOT_BUILD_OPTION(builtin_freetype OFF "Build freetype from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_ftgl OFF "Build FTGL from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_gif OFF "Build libgif from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_gl2ps OFF "Build gl2ps from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_glu OFF "Build libtess-GLU from an internal source tarball (does not require network)")
ROOT_BUILD_OPTION(builtin_gsl OFF "Build GSL from an automatically downloaded source tarball (requires network) [GPL]")
ROOT_BUILD_OPTION(builtin_gtest OFF "Build googletest from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_jpeg OFF "Build libjpeg from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_llvm ON "Build bundled copy of LLVM (advanced option)")
MARK_AS_ADVANCED(builtin_llvm)
ROOT_BUILD_OPTION(builtin_lz4 OFF "Build lz4 from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_lzma OFF "Build lzma from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_mathtext ON "Build mathtext from an in-built source tarball (does not require network)")
ROOT_BUILD_OPTION(builtin_nlohmannjson OFF "Build nlohmann/json from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_openssl OFF "Build OpenSSL from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_jsroot ON "Install JSROOT to run webgui widgets and THttpServer UI (requires network)")
ROOT_BUILD_OPTION(builtin_mathjax ON "Install mathjax package for TMathText rendering in JSROOT (requires network)")
ROOT_BUILD_OPTION(builtin_openui5 ON "Install openui5 package to run webgui widgets (requires network)")
ROOT_BUILD_OPTION(builtin_rendercore ON "Install RenderCore to run the REve event display (requires network)")
ROOT_BUILD_OPTION(builtin_pcre OFF "Build PCRE2 from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_png OFF "Build libpng from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_tbb OFF "Build TBB from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_tiff OFF "Build libtiff from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_unuran OFF "Build unuran from an automatically downloaded source tarball (requires network) [GPL]")
ROOT_BUILD_OPTION(builtin_vdt OFF "Build VDT from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_xrootd OFF "Build XRootD from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_xxhash OFF "Build xxHash from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_zlib OFF "Build zlib from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(builtin_zstd OFF "Build zstd from an automatically downloaded source tarball (requires network)")
ROOT_BUILD_OPTION(ccache OFF "Enable ccache usage for speeding up builds")
ROOT_BUILD_OPTION(cefweb OFF "Enable support for CEF (Chromium Embedded Framework) web-based display")
ROOT_BUILD_OPTION(check_connection ON "Fail the configuration step if there is no internet connection, but it's required for the build")
ROOT_BUILD_OPTION(clad ON "Build clad, the cling automatic differentiation plugin (requires network, or existing source directory indicated with -DCLAD_SOURCE_DIR=<clad_src_path>)")
ROOT_BUILD_OPTION(cocoa OFF "Use native Cocoa/Quartz graphics backend (MacOS X only)")
ROOT_BUILD_OPTION(coverage OFF "Enable compile flags for coverage testing")
ROOT_BUILD_OPTION(cuda OFF "Enable support for CUDA (requires CUDA toolkit >= 7.5)")
ROOT_BUILD_OPTION(curl ON "Enable support for HTTP(S) through libcurl")
ROOT_BUILD_OPTION(daos OFF "Enable RNTuple support for Intel DAOS")
ROOT_BUILD_OPTION(daos_mock OFF "Use libdaos_mock for RNTuple, use only for testing. Mutually exclusive with daos")
ROOT_BUILD_OPTION(dataframe ON "Enable ROOT RDataFrame")
ROOT_BUILD_OPTION(davix ON "Enable support for Davix (HTTP/WebDAV access)")
ROOT_BUILD_OPTION(dcache OFF "Enable support for dCache (requires libdcap from DESY)")
ROOT_BUILD_OPTION(dev OFF "Enable recommended developer compilation flags, reduce exposed includes")
ROOT_BUILD_OPTION(distcc OFF "Enable distcc usage for speeding up builds (ccache is called first if enabled)")
ROOT_BUILD_OPTION(experimental_adaptivecpp OFF "Build AdaptiveCPP for SYCL support")
ROOT_BUILD_OPTION(experimental_genvectorx OFF "Build GenvectorX (requires SYCL support)")
ROOT_BUILD_OPTION(fcgi OFF "Enable FastCGI support in HTTP server")
ROOT_BUILD_OPTION(fftw3 OFF "Enable support for FFTW3 [GPL]")
ROOT_BUILD_OPTION(fitsio ON "Enable support for reading FITS images")
ROOT_BUILD_OPTION(fortran OFF "Build Fortran components of ROOT, stemming from cernlib")
ROOT_BUILD_OPTION(gdml ON "Enable support for GDML (Geometry Description Markup Language)")
ROOT_BUILD_OPTION(geom ON "Enable support for the geometry library. Disabling this will also disable Eve and gviz3d.")
ROOT_BUILD_OPTION(geombuilder OFF "Enable support for the geombuilder library")
ROOT_BUILD_OPTION(gnuinstall OFF "Perform installation following the GNU guidelines")
ROOT_BUILD_OPTION(gviz OFF "Enable support for Graphviz (graph visualization software)")
ROOT_BUILD_OPTION(http ON "Enable support for HTTP server")
ROOT_BUILD_OPTION(imt ON "Enable support for implicit multi-threading via Intel® Thread Building Blocks (TBB)")
ROOT_BUILD_OPTION(libcxx OFF "Build using libc++")
ROOT_BUILD_OPTION(llvm13_broken_tests OFF "Enable broken tests with LLVM 13 on Windows")
ROOT_BUILD_OPTION(macos_native OFF "Disable looking for libraries, includes and binaries in locations other than a native installation (MacOS only)")
ROOT_BUILD_OPTION(mathmore OFF "Build libMathMore extended math library (requires GSL) [GPL]")
ROOT_BUILD_OPTION(memory_termination OFF "Free internal ROOT memory before process termination (experimental, used for leak checking)")
ROOT_BUILD_OPTION(minuit2_mpi OFF "Enable support for MPI in Minuit2")
ROOT_BUILD_OPTION(minuit2_omp OFF "Enable support for OpenMP in Minuit2")
ROOT_BUILD_OPTION(opengl ON "Enable support for OpenGL (requires libGL and libGLU)")
ROOT_BUILD_OPTION(pyroot ON "Enable support for automatic Python bindings (PyROOT)")
ROOT_BUILD_OPTION(pythia8 OFF "Enable support for Pythia 8.x [GPL]")
ROOT_BUILD_OPTION(qt6canv OFF "Enable Qt6 canvas (requires Qt6::Gui)")
ROOT_BUILD_OPTION(gtk4canv OFF "Enable GTK4 canvas (requires GTK4)")
ROOT_BUILD_OPTION(qt6web OFF "Enable support for Qt6 web-based display (requires Qt6::WebEngineCore and Qt6::WebEngineWidgets)")
ROOT_BUILD_OPTION(roofit ON "Build the advanced fitting package RooFit, and RooStats for statistical tests. If xml is available, also build HistFactory.")
ROOT_BUILD_OPTION(root7 ON "Build ROOT 7 experimental components of ROOT")
ROOT_BUILD_OPTION(runtime_cxxmodules ON "Enable runtime support for C++ modules")
ROOT_BUILD_OPTION(shared ON "Use shared 3rd party libraries if possible (OFF not supported on Windows)")
ROOT_BUILD_OPTION(soversion OFF "Set version number in sonames for shared libraries. Not recommended, as the pcm and rootmap files do not (yet) support versioning and always point to the non-versioned shared libraries.")
ROOT_BUILD_OPTION(spectrum ON "Enable support for TSpectrum")
ROOT_BUILD_OPTION(sqlite ON "Enable support for SQLite")
ROOT_BUILD_OPTION(ssl ON "Enable support for SSL encryption via OpenSSL")
ROOT_BUILD_OPTION(test_distrdf_dask OFF "Enable distributed RDataFrame tests that use dask")
ROOT_BUILD_OPTION(test_distrdf_pyspark OFF "Enable distributed RDataFrame tests that use pyspark")
ROOT_BUILD_OPTION(testsupport OFF "Build the ROOT::TestSupport library required to use all features of ROOT_ADD_GTEST and similar macros (requires gtest at build time)")
ROOT_BUILD_OPTION(thisroot_scripts ON "Build scripts like thisroot.{sh, fish, etc.} that set environment paths for using ROOT. Usually not needed when building ROOT for the distribution with a package manager.")
ROOT_BUILD_OPTION(tmva ON "Build TMVA multi variate analysis library")
ROOT_BUILD_OPTION(tmva-cpu OFF "Build TMVA with CPU support for deep learning (requires BLAS) (deprecated)")
ROOT_BUILD_OPTION(tmva-cudnn ON "Enable support for cuDNN (default when CUDA is enabled) (deprecated)")
ROOT_BUILD_OPTION(tmva-gpu OFF "Build TMVA with GPU support for deep learning (requires CUDA) (deprecated)")
ROOT_BUILD_OPTION(tpython ON "Build the TPython class that allows you to run Python code from C++")
ROOT_BUILD_OPTION(unfold OFF "Enable the unfold package [GPL]")
ROOT_BUILD_OPTION(unuran OFF "Enable support for UNURAN (package for generating non-uniform random numbers) [GPL]")
ROOT_BUILD_OPTION(uring OFF "Enable support for io_uring (requires liburing. Actual kernel support is detected at runtime)")
ROOT_BUILD_OPTION(use_gsl_cblas OFF "Use the CBLAS library from GSL [GPL] instead of finding a more optimized BLAS library automatically with FindBLAS (the GSL CBLAS is less performant but more portable) (deprecated)")
ROOT_BUILD_OPTION(vdt ON "Enable support for VDT (fast and vectorisable mathematical functions)")
ROOT_BUILD_OPTION(vecgeom OFF "Enable support for VecGeom vectorized geometry library")
ROOT_BUILD_OPTION(webgui ON "Build Web-based UI components of ROOT")
ROOT_BUILD_OPTION(win_broken_tests OFF "Enable broken tests on Windows")
ROOT_BUILD_OPTION(winrtdebug OFF "Link against the Windows debug runtime library")
ROOT_BUILD_OPTION(x11 ON "Enable support for X11/Xft")
ROOT_BUILD_OPTION(xml ON "Enable support for XML (requires libxml2)")
ROOT_BUILD_OPTION(xrootd ON "Enable support for XRootD file server and client")

option(all "Enable all optional components by default" OFF)
option(clingtest "Enable cling tests (Note: that this makes llvm/clang symbols visible in libCling)" OFF)
option(forbid_downloads "Fail at configure time if the build would download anything, instead of taking the source archives from ROOT_DOWNLOAD_DIR" OFF)
option(fail-on-missing "Fail at configure time if a required package cannot be found" OFF)
option(gminimal "Enable only required options by default, but include X11/Cocoa" OFF)
option(minimal "Enable only required options by default" OFF)
option(rootbench "Build rootbench if rootbench exists in root or if it is a sibling directory (implies testing=ON)" OFF)
option(roottest "Build roottest (implies testing=ON)" OFF)
option(test_roofit_hs3testsuite "Setup and use the HS3 conformance test suite (requires network)" OFF)
option(test_tmva_sofie "Enable SOFIE tests (requires BLAS library that can be found with CMake's FindBLAS)" ON)
option(testing "Enable testing with CTest" OFF)
option(asan "Build ROOT with address sanitizer instrumentation (see core/sanitizer for details)" OFF)
option(_wheel_build "ROOT is being packaged as a wheel, do not install .dist-info metadata" OFF)

set(gcctoolchain "" CACHE PATH "Set path to GCC toolchain used to build llvm/clang")

# The source archives of the builtin_* options are downloaded during the build,
# into ROOT_DOWNLOAD_DIR: it is passed as DOWNLOAD_DIR to the ExternalProject_Add
# call of each archive builtin. An archive that is already there, named as on
# the CERN mirror (${lcgpackages}/<archive>, the first URL listed by each
# builtin), is checked against URL_HASH and not downloaded again. This allows to
# build ROOT without network access: point ROOT_DOWNLOAD_DIR to a directory with
# the pre-downloaded archives, or copy them into the default location. When the
# directory already contains archives, the internet connectivity check in
# SearchInstalledSoftware.cmake is skipped. With forbid_downloads=ON, the
# configuration fails if an archive is missing there or has the wrong hash,
# instead of downloading it during the build (see ROOT_CHECK_DOWNLOADS()).
set(ROOT_DOWNLOAD_DIR "${CMAKE_BINARY_DIR}/download" CACHE PATH
    "Directory the source archives of the builtin_* packages are downloaded to; archives already present are used as they are without downloading")
if(NOT ROOT_DOWNLOAD_DIR)
  message(FATAL_ERROR "ROOT_DOWNLOAD_DIR must not be empty")
elseif(EXISTS "${ROOT_DOWNLOAD_DIR}" AND NOT IS_DIRECTORY "${ROOT_DOWNLOAD_DIR}")
  message(FATAL_ERROR "ROOT_DOWNLOAD_DIR is not a directory: ${ROOT_DOWNLOAD_DIR}")
endif()

if(all AND minimal)
  message(FATAL_ERROR "The 'all' and 'minimal' options are mutually exclusive")
endif()

#--- The 'all' option switches ON major options---------------------------------------------------
if(all)
 set(arrow_defvalue ON)
 set(asimage_defvalue ON)
 set(cefweb_defvalue ON)
 set(clad_defvalue ON)
 set(curl_defvalue ON)
 set(dataframe_defvalue ON)
 set(davix_defvalue ON)
 set(dcache_defvalue ON)
 set(fftw3_defvalue ON)
 set(fitsio_defvalue ON)
 set(fortran_defvalue ON)
 set(gdml_defvalue ON)
 set(gviz_defvalue ON)
 set(http_defvalue ON)
 set(fcgi_defvalue ON)
 set(imt_defvalue ON)
 set(mathmore_defvalue ON)
 set(opengl_defvalue ON)
 set(pythia8_defvalue ON)
 set(pyroot_defvalue ON)
 set(qt6canv_defvalue ON)
 set(gtk4canv_defvalue ON)
 set(qt6web_defvalue ON)
 set(r_defvalue ON)
 set(roofit_defvalue ON)
 set(webgui_defvalue ON)
 set(root7_defvalue ON)
 set(sqlite_defvalue ON)
 set(ssl_defvalue ON)
 set(tmva_defvalue ON)
 set(unuran_defvalue ON)
 set(vdt_defvalue ON)
 set(vecgeom_defvalue ON)
 set(x11_defvalue ON)
 set(xml_defvalue ON)
 set(xrootd_defvalue ON)
endif()

#--- The 'builtin_all' option switches ON all the built in options but GPL-------------------------------
if(builtin_all)
  set(builtin_bvh_defvalue ON)
  set(builtin_cdt_defvalue ON)
  set(builtin_cfitsio_defvalue ON)
  set(builtin_civetweb_defvalue ON)
  set(builtin_clang_defvalue ON)
  set(builtin_cling_defvalue ON)
#  set(builtin_fftw3_defvalue ON) (GPL)
  set(builtin_freetype_defvalue ON)
  set(builtin_ftgl_defvalue ON)
  set(builtin_gif_defvalue ON)
  set(builtin_gl2ps_defvalue ON)
  set(builtin_glu_defvalue ON)
#  set(builtin_gsl_defvalue ON) (GPL)
  set(builtin_gtest_defvalue ON)
  set(builtin_jpeg_defvalue ON)
  set(builtin_llvm_defvalue ON)
  set(builtin_lz4_defvalue ON)
  set(builtin_lzma_defvalue ON)
  set(builtin_mathtext_defvalue ON)
  set(builtin_nlohmannjson_defvalue ON)
  if(APPLE)
    set(builtin_openssl_defvalue ON)
  endif()
  set(builtin_jsroot_defvalue ON)
  set(builtin_mathjax_defvalue ON)
  set(builtin_openui5_defvalue ON)
  set(builtin_rendercore_defvalue ON)
  set(builtin_pcre_defvalue ON)
  set(builtin_png_defvalue ON)
  set(builtin_tbb_defvalue ON)
  set(builtin_tiff_defvalue ON)
#  set(builtin_unuran_defvalue ON) (GPL)
  set(builtin_vdt_defvalue ON)
  set(builtin_xrootd_defvalue ON)
  set(builtin_xxhash_defvalue ON)
  set(builtin_zlib_defvalue ON)
  set(builtin_zstd_defvalue ON)
endif()

#---Changes in defaults due to platform-------------------------------------------------------
if(WIN32)
  set(davix_defvalue OFF)
  set(roottest_defvalue OFF)
  set(runtime_cxxmodules_defvalue OFF)
  set(testing_defvalue OFF)
  set(vdt_defvalue OFF)
  set(x11_defvalue OFF)
  set(xrootd_defvalue OFF)
elseif(APPLE)
  set(cocoa_defvalue ON)
  set(x11_defvalue OFF)
endif()

# builtin_openssl is only supported on macOS
if(builtin_openssl AND NOT APPLE)
    message(FATAL_ERROR ">>> Option 'builtin_openssl' is only supported on macOS.")
endif()

#---Options depending of CMake Generator-------------------------------------------------------
if( CMAKE_GENERATOR STREQUAL Ninja)
   set(fortran_defvalue OFF)
endif()

#---Apply minimal or gminimal------------------------------------------------------------------
foreach(opt ${root_build_options})
  if(NOT opt MATCHES "builtin_llvm|builtin_bvh|builtin_cdt|builtin_clang|builtin_cling|builtin_mathtext|shared|runtime_cxxmodules|thisroot_scripts")
    if(minimal)
      set(${opt}_defvalue OFF)
    elseif(gminimal AND NOT opt MATCHES "x11|cocoa")
      set(${opt}_defvalue OFF)
    endif()
  endif()
endforeach()

#---webgui by default always build together with root7-----------------------------------------
set(webgui_defvalue ${root7_defvalue})

#---Enable asserts for Debug builds and for the dev mode---------------------------------------
if(_BUILD_TYPE_UPPER STREQUAL DEBUG OR dev)
  set(asserts_defvalue ON)
endif()

#---Define at moment the options with the selected default values------------------------------
ROOT_APPLY_OPTIONS()

#---roottest/rootbench options require testing and testsupport
if(roottest OR rootbench)
  if (NOT testing OR NOT testsupport)
    message(SEND_ERROR "-Droottest=ON or -Drootbench=ON requires -Dtesting=ON -Dtestsupport=ON")
    list(APPEND HOTFIX_BUILD_FLAGS '-Dtesting=ON')
    list(APPEND HOTFIX_BUILD_FLAGS '-Dtestsupport=ON')
  endif()
endif()

#---testing requires testsupport
if(testing)
  if (NOT testsupport)
    message(SEND_ERROR "-Dtesting=ON requires -Dtestsupport=ON")
    list(APPEND HOTFIX_BUILD_FLAGS '-Dtestsupport=ON')
  endif()
endif()

#---running HS3 test suite requires both testing and pyroot, but testing globally disables tests
if(testing AND test_roofit_hs3testsuite AND NOT pyroot)
  message(SEND_ERROR "-Dtest_roofit_hs3testsuite=ON requires both -Dtesting=ON and -Dpyroot=ON)")
  list(APPEND HOTFIX_BUILD_FLAGS '-Dpyroot=ON')
endif()

if(unfold AND NOT xml)
  message(SEND_ERROR "Cannot enable unfold without enabling -Dxml=ON.")
  list(APPEND HOTFIX_BUILD_FLAGS '-Dxml=ON')
endif()

if (NOT builtin_cling)
  if (builtin_clang OR builtin_llvm)
    message(WARNING "No need to build internal llvm or clang. Consider turning builtin_clang=Off and builtin_llvm=Off")
    list(APPEND HOTFIX_BUILD_FLAGS '-Dbuiltin_clang=OFF')
    list(APPEND HOTFIX_BUILD_FLAGS '-Dbuiltin_llvm=OFF')
  endif()
endif(NOT builtin_cling)

if(NOT http AND webgui)
   message(SEND_ERROR "Cannot build WebGui components without HTTP: enable -Dhttp=ON or set -Dwebgui=OFF.")
   list(APPEND HOTFIX_BUILD_FLAGS '-Dwebgui=OFF')
endif()

if(NOT webgui)
    if(qt6web)
        message(SEND_ERROR "Cannot build qt6web without webgui and http: enable -Dwebgui=ON -Dhttp=ON or set -Dqt6web=OFF.")
        list(APPEND HOTFIX_BUILD_FLAGS '-Dqt6web=OFF')
    endif()
    if(qt6web)
        message(SEND_ERROR "Cannot build cefweb without webgui and http: enable -Dwebgui=ON -Dhttp=ON or set -Dcefweb=OFF.")
        list(APPEND HOTFIX_BUILD_FLAGS '-Dcefweb=OFF')
    endif()
endif()

#---Removed options------------------------------------------------------------
# Please notify SPI when adding to this list
foreach(opt afdsmgrd afs alien bonjour builtin_afterimage builtin_davix builtin_vc builtin_veccore
        castor chirp compression_default cxx11 cxx14 cxx17 cxxmodules exceptions
        geocad gfal glite globus gsl_shared hdfs html ios jemalloc krb5
        ldap memstat minuit2 monalisa oracle proof pyroot-python2 pyroot_legacy
        pythia6 pythia6_nolink python qt qtgsi qt5web rfio ruby sapdb srp table
        tcmalloc vmc xproofd mysql odbc pgsql builtin_cppzmq builtin_zeromq
        r rpath tmva-rmva vc veccore tmva-pymva mpi)
  if(${opt})
    message(FATAL_ERROR ">>> '${opt}' is no longer part of ROOT ${ROOT_VERSION} build options.")
  endif()
endforeach()

#---Deprecated options------------------------------------------------------------------------
foreach(opt roofit_multiprocess shadowpw)
  if(DEFINED ${opt})
    message(DEPRECATION ">>> The option '${opt}' has no effect and can be removed.")
  endif()
endforeach()

# The build options of the TMVA deep learning methods. 'tmva-cudnn' is ON by
# default, but has no effect without 'tmva-gpu'.
set(deprecated_options tmva-cpu tmva-gpu use_gsl_cblas)
if(tmva-gpu)
  list(APPEND deprecated_options tmva-cudnn)
endif()
foreach(opt ${deprecated_options})
  if(${opt})
    message(DEPRECATION ">>> The option '${opt}' is deprecated and will be removed in the next release of ROOT. Please contact root-dev@cern.ch should you still need it.")
  endif()
endforeach()

foreach(opt minuit2_mpi)
  if(${opt})
      message(WARNING "The option '${opt}' can only be used to minimise thread-safe functions in Minuit2. It cannot be used for Histogram/Graph fitting and for RooFit. If you want to use Minuit2 with MPI support, it is better to build Minuit2 as a standalone library.")
  endif()
endforeach()

#---Avoid creating dependencies to 'non-standard' header files -------------------------------
include_regular_expression("^[^.]+$|[.]h$|[.]icc$|[.]hxx$|[.]hpp$")

#---Add Installation Variables------------------------------------------------------------------
include(RootInstallDirs)

#---RPATH options-------------------------------------------------------------------------------

# add to RPATH any directories outside the project that are in the linker search path
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

#---deal with the DCMAKE_IGNORE_PATH------------------------------------------------------------
if(macos_native)
  if(APPLE)
    set(CMAKE_IGNORE_PATH)
    foreach(_prefix /sw /opt/local /usr/local /opt/homebrew) # Fink installs in /sw, and MacPort in /opt/local and Brew in /usr/local (x86-64) and /opt/homebrew (arm64)
      list(APPEND CMAKE_IGNORE_PATH ${_prefix}/bin ${_prefix}/include ${_prefix}/lib)
    endforeach()
  else()
    message(STATUS "Option 'macos_native' is only for MacOS systems. Ignoring it.")
  endif()
endif()


#---distributed RDataFrame pyspark tests require both dataframe and pyroot----------------------------------
if(test_distrdf_pyspark OR test_distrdf_dask AND (NOT dataframe OR NOT pyroot))
    message(FATAL_ERROR "Running the tests for distributed RDataFrame requires both RDataFrame and PyROOT to be enabled (build with -Ddataframe=ON and -Dpyroot=ON)")
endif()

#---TPython requires PyROOT
if(tpython AND NOT pyroot)
    message(FATAL_ERROR "-Dtpython=ON requires -Dpyroot=ON)")
endif()
