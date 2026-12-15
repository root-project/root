# The part of RooFitHS3 that is independent of ROOT is tested without RooFit.
ROOT_ADD_GTEST(testHS3cpp testHS3cpp.cxx LIBRARIES hs3cpp)
target_include_directories(testHS3cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../inc ${CMAKE_CURRENT_SOURCE_DIR}/../src)
ROOT_ADD_GTEST(testRooFitHS3 testRooFitHS3.cxx LIBRARIES RooFitCore RooFit RooFitHS3 RooStats HistFactory)
ROOT_ADD_GTEST(testHS3AuxiliaryMeasurements testHS3AuxiliaryMeasurements.cxx LIBRARIES RooFitCore RooFit RooFitHS3 RooStats HistFactory)

if(test_roofit_hs3testsuite)
    include(FetchContent)
    # Download a tarball instead of cloning: GitHub sometimes answers anonymous
    # git clones with 401, which breaks the configure step. It is kept in
    # ROOT_DOWNLOAD_DIR like the builtins' archives.
    set(_hs3_commit b2e5f19023025d03b7d2239154a02e69f43a1374)
    set(_hs3_archive HS3TestSuite-${_hs3_commit}.tar.gz)
    set(_hs3_url https://github.com/hep-statistics-serialization-standard/HS3TestSuite/archive/${_hs3_commit}.tar.gz)
    set(_hs3_hash SHA256=913ac4a1aad1ad5975f545887e4842a2b11709e8b7cf8b1b71d57158fdf9cf7b)
    if(NOT FETCHCONTENT_SOURCE_DIR_HS3TESTSUITE)
        ROOT_CHECK_DOWNLOAD(HS3TestSuite FILE ${ROOT_DOWNLOAD_DIR}/${_hs3_archive}
                            URL_HASH ${_hs3_hash} URLS ${_hs3_url})
    endif()
    FetchContent_Declare(
        hs3testsuite
        URL ${_hs3_url}
        URL_HASH ${_hs3_hash}
        DOWNLOAD_DIR ${ROOT_DOWNLOAD_DIR}
        DOWNLOAD_NAME ${_hs3_archive}
    )
    FetchContent_MakeAvailable(hs3testsuite)
    ROOT_ADD_PYUNITTEST(hs3-suite test_hs3_suite.py 
        PYTHON_DEPS jsonschema 
        ENVIRONMENT HS3TESTSUITE_ROOT=${hs3testsuite_SOURCE_DIR}
        COPY_TO_BUILDDIR hs3testsuite_roofit_backend.py
        )
endif()
