ROOTTEST_GENERATE_DICTIONARY(lessyDict       lessy.h       LINKDEF lessyLinkDef.h)

ROOTTEST_ADD_TEST(execLessyTest
                  MACRO execLessyTest.C
                  LABELS roottest regression cling)
