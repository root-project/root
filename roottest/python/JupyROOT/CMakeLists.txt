# Do not run with classic build or if tests are vetoed
if (pyroot AND NOT ROOT_CLASSIC_BUILD)

set(MODULES_LOCATION ${ROOT_LIBRARY_DIR}/ROOT/_jupyroot/helpers)
set(NBDIFFUTIL ${CMAKE_CURRENT_SOURCE_DIR}/nbdiff.py )
set(DOCTEST_LAUNCHER ${CMAKE_CURRENT_SOURCE_DIR}/doctest_launcher.py)

# List of notebook files
# TODO: To be extended with the list of downloaded notebooks used in the
# documentation and as tutorials.
set(NOTEBOOKS importROOT.ipynb
              simpleCppMagic.ipynb
              thread_local.ipynb
              ROOT_kernel.ipynb)

# Test all modules with doctest. All new tests will be automatically picked up.
# The modules are listed from the source tree: the copies in the build tree,
# which the tests run on, don't exist yet when a new build tree is configured.
file(GLOB pyfiles CONFIGURE_DEPENDS
     ${ROOT_SOURCE_DIR}/bindings/pyroot/pythonizations/python/ROOT/_jupyroot/helpers/*.py)
foreach(pyfile ${pyfiles})
  get_filename_component(SHORTPYFILE ${pyfile} NAME_WE)
  if (NOT ${SHORTPYFILE} STREQUAL "__init__")
    ROOTTEST_ADD_TEST(${SHORTPYFILE}_doctest
                      COMMAND ${Python3_EXECUTABLE} ${DOCTEST_LAUNCHER} ${MODULES_LOCATION}/${SHORTPYFILE}.py
                      PYTHON_DEPS IPython)
  endif()
endforeach()

ROOTTEST_ADD_TEST(static_paths_config
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/static_paths_config.py
                          ${CMAKE_BINARY_DIR}/etc/notebook/jupyter_notebook_config.py
                  PYTHON_DEPS traitlets)

# Test all notebooks available
foreach(NOTEBOOK ${NOTEBOOKS})
  get_filename_component(NOTEBOOKBASE ${NOTEBOOK} NAME_WE)
  ROOTTEST_ADD_TEST(${NOTEBOOKBASE}_notebook
                    COPY_TO_BUILDDIR ${NOTEBOOK}
                    COMMAND ${Python3_EXECUTABLE} ${NBDIFFUTIL} ${NOTEBOOK}
                    RUN_SERIAL
                    PYTHON_DEPS jupyter)
endforeach()

if(imt)
  # No need to compare output here, just check it runs with no error
  set(IMT_NB Cpp_IMT_Canvas.ipynb)
  get_filename_component(NOTEBOOKBASE ${IMT_NB} NAME_WE)
  ROOTTEST_ADD_TEST(${NOTEBOOKBASE}_notebook
                    COPY_TO_BUILDDIR ${IMT_NB}
                    COMMAND ${Python3_EXECUTABLE} ${NBDIFFUTIL} ${IMT_NB} "OFF"
                    RUN_SERIAL
                    PYTHON_DEPS jupyter)
endif()

# Regression test for https://github.com/root-project/root/issues/20018 :
# TColor.DefinedColors(1) followed by drawing a canvas inline used to segfault.
# This notebook draws a canvas, so its output (unique div ids, random data) is
# not reproducible - just check that it runs without error ("OFF", no compare).
set(TCOLOR_NB tcolor_definedcolors.ipynb)
get_filename_component(NOTEBOOKBASE ${TCOLOR_NB} NAME_WE)
ROOTTEST_ADD_TEST(${NOTEBOOKBASE}_notebook
                  COPY_TO_BUILDDIR ${TCOLOR_NB}
                  COMMAND ${Python3_EXECUTABLE} ${NBDIFFUTIL} ${TCOLOR_NB} "OFF"
                  RUN_SERIAL
                  PYTHON_DEPS jupyter)

endif()
