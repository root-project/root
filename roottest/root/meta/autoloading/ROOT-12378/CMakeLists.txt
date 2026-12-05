ROOTTEST_GENERATE_REFLEX_DICTIONARY(libatlas00
                                    classes00.hh
                                    SELECTION sel00.xml)

ROOTTEST_GENERATE_REFLEX_DICTIONARY(libatlas01
                                    classes01.hh
                                    SELECTION sel01.xml)

ROOTTEST_GENERATE_REFLEX_DICTIONARY(libatlas02
                                    classes02.hh
                                    SELECTION sel02.xml)

ROOTTEST_ADD_TEST(testtypedef
                  MACRO exec_testtypedef.C)
