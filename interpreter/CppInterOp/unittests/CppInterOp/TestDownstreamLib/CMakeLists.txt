add_llvm_library(TestDownstreamLib
  SHARED
  DISABLE_LLVM_LINK_LLVM_DYLIB
  BUILDTREE_ONLY
  TestDownstreamLib.cpp)
add_dependencies(TestDownstreamLib CppInterOpTableGen)
# Dispatch.h calls dlopen/dlsym, which require libdl with older glibc sysroots.
if(CMAKE_DL_LIBS)
  target_link_libraries(TestDownstreamLib PRIVATE ${CMAKE_DL_LIBS})
endif()

set_output_directory(TestDownstreamLib
  BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/../bin/$<CONFIG>/
  LIBRARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/../bin/$<CONFIG>/
)

set_target_properties(TestDownstreamLib PROPERTIES FOLDER "Tests")
