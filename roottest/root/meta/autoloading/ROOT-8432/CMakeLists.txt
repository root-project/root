ROOTTEST_GENERATE_REFLEX_DICTIONARY(cmswrapper
                                    cmswrapper.h
                                    SELECTION sel.xml)

ROOTTEST_ADD_TEST(cmsWrapper
                  MACRO execcmsWrapper.C)

