ROOT_GENERATE_DICTIONARY(MyDict1 ${CMAKE_CURRENT_SOURCE_DIR}/MyClass1.h)
ROOT_GENERATE_DICTIONARY(MyDict2 ${CMAKE_CURRENT_SOURCE_DIR}/MyClass2.h)
ROOT_GENERATE_DICTIONARY(MyDict3 ${CMAKE_CURRENT_SOURCE_DIR}/MyClass3.h)

# This is a compile-time test
ROOT_LINKER_LIBRARY(stldictTest NOINSTALL MyClass1.cpp MyClass2.cpp MyClass3.cpp
                    MyDict1.cxx MyDict2.cxx MyDict3.cxx
                    LIBRARIES ROOT::Core)
ROOT_SET_OUTPUT_DIRECTORIES(stldictTest)
add_dependencies(stldictTest MyDict1 MyDict2 MyDict3)
