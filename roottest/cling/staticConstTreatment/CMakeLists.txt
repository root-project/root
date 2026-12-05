ROOTTEST_GENERATE_REFLEX_DICTIONARY(myClass myClass.h SELECTION myClass_selection.xml)

ROOTTEST_GENERATE_REFLEX_DICTIONARY(Odin Odin.h SELECTION Odin_selection.xml)

ROOTTEST_ADD_TEST(execStaticConst
                  MACRO execStaticConst.C
                  OUTREF execStaticConst.ref
                  WILLFAIL
                  LABELS roottest regression cling)
