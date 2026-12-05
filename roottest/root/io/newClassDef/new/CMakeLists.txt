ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewInheritMulti
                             InheritMulti.h
                             LINKDEF InheritMultilinkdef.h
                             SOURCES InheritMulti.C
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewnamespace
                             namespace.h
                             LINKDEF namespacelinkdef.h
                             SOURCES namespace.C
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewtemplate
                             template.h
                             LINKDEF templatelinkdef.h
                             SOURCES template.C
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewnstemplate
                             nstemplate.h
                             LINKDEF nstemplatelinkdef.h
                             SOURCES nstemplate.C
                             NO_ROOTMAP
                             NO_CXXMODULE)


ROOTTEST_ADD_TEST(run
                  MACRO Run.C
                  OUTREF newTest.ref
                  LABELS longtest)

# Issue 10240
ROOTTEST_ADD_TEST(oldNewIOMix
                  MACRO oldNewIOMix.C+)
