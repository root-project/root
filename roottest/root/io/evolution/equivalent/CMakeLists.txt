ROOTTEST_GENERATE_REFLEX_DICTIONARY(ioReadRuleEquivalentCode
                                    ioReadRuleEquivalentCode.h
                                    SELECTION ioReadRuleEquivalentCode_selection.xml)

ROOTTEST_ADD_TEST(ioReadRuleEquivalentCode
                  MACRO execioReadRuleEquivalentCode.C
                  OUTREF execioReadRuleEquivalentCode.ref
                  COPY_TO_BUILDDIR ioReadRuleEquivalentCode.root
                  LABELS longtest io)
