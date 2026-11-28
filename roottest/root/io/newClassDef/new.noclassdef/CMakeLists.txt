ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewNoDefnamespace
                             namespace.h
                             LINKDEF namespacelinkdef.h
                             SOURCES namespace.C
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewNoDeftemplate
                             template.h
                             LINKDEF templatelinkdef.h
                             SOURCES template.C
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_GENERATE_DICTIONARY(libIoNewClassNewNoDefnstemplate
                             nstemplate.h
                             LINKDEF nstemplatelinkdef.h
                             SOURCES nstemplate.C
                             COMPILE_OPTIONS ${_opt}
                             NO_ROOTMAP
                             NO_CXXMODULE)

ROOTTEST_ADD_TEST(run
                  MACRO Run.C)
