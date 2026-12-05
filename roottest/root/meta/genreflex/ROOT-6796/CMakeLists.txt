ROOTTEST_GENERATE_REFLEX_DICTIONARY(attributesFromTypedef
                                    attributesFromTypedef.h
                                    SELECTION attributesFromTypedef_selection.xml)

ROOTTEST_ADD_TEST(attributesFromTypedef
                  MACRO execattributesFromTypedef.C
                  OUTREF execattributesFromTypedef.ref)
