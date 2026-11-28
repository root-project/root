ROOTTEST_GENERATE_DICTIONARY(libRoottestIoNewdelete
                             Classes.h
                             LINKDEF LinkDef.h
                             SOURCES Classes.cxx
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_ADD_TEST(run
                  MACRO runClasses.C
                  OUTREF good.output)