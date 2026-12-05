ROOTTEST_GENERATE_REFLEX_DICTIONARY(classes
                                    classes.h
                                    SELECTION classes_selection.xml)

ROOTTEST_ADD_TEST(exec5627
                  MACRO exec5627.C
                  OUTREF exec5627.ref)
