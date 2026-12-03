# ACLiC links a library against all the libraries loaded in the process, but
# the library must only depend on the ones it uses: script2.C uses single.C,
# script1.C does not.

ROOTTEST_ADD_TEST(build
                  MACRO link.C
                  FIXTURES_SETUP root-aclic-nolinkdep-build-fixture)

ROOTTEST_ADD_TEST(script1
                  MACRO assertSingleLoaded.C
                  MACROARG "\"script1_C\", false"
                  FIXTURES_REQUIRED root-aclic-nolinkdep-build-fixture)

ROOTTEST_ADD_TEST(script2
                  MACRO assertSingleLoaded.C
                  MACROARG "\"script2_C\", true"
                  FIXTURES_REQUIRED root-aclic-nolinkdep-build-fixture)
