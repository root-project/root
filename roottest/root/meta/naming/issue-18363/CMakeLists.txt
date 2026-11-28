ROOTTEST_GENERATE_REFLEX_DICTIONARY(templateDict
                                    Objects.h
                                    SELECTION selection.xml)

ROOTTEST_ADD_TEST(templateName
                  MACRO templateNameTest.C
                  OUTREF templateNameTest.ref)
