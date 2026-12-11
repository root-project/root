# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

# The vendored cppjit tree builds through ROOT-owned CMake files inside it
# (src/, python/, test/); upstream's own top-level CMakeLists.txt is vendored
# but unreferenced.
add_subdirectory(cppjit/src)
add_subdirectory(cppjit/python)
ROOT_ADD_TEST_SUBDIRECTORY(cppjit/test)

add_subdirectory(pythonizations)

# In a wheel, the libraries that depend on the Python version have it in their file name
if(_wheel_build AND NOT MSVC)
  set_target_properties(cpyrt cppjit ROOTPythonizations PROPERTIES SUFFIX ".${Python3_SOABI}${libsuffix}")
endif()
