if(NOT MSVC)
  set(warnopt -Wno-delete-non-virtual-dtor)
endif()

ROOTTEST_GENERATE_DICTIONARY(libForeignCArray
                             MyClasses.h
                             LINKDEF LinkDef.h
                             COMPILE_OPTIONS ${warnopt}
                             NO_ROOTMAP NO_CXXMODULE)

ROOTTEST_GENERATE_EXECUTABLE(TestForeignCArray
                             mytest.cxx
                             LIBRARIES Core RIO libForeignCArraylibgen)

ROOTTEST_ADD_TEST(mytest
                  COMMAND ./TestForeignCArray
                  OUTREF mytest.ref)
