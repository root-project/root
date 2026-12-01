ROOTTEST_ADD_TEST(writeV1
                  MACRO writeV1.C+
                  FIXTURES_SETUP root-io-ruleMultiVersionSource-writeV1-fixture)

ROOTTEST_ADD_TEST(writeV2
                  MACRO writeV2.C+
                  FIXTURES_SETUP root-io-ruleMultiVersionSource-writeV2-fixture)

ROOTTEST_ADD_TEST(read
                  MACRO readMultiVersion.C+
                  FIXTURES_REQUIRED root-io-ruleMultiVersionSource-writeV1-fixture
                                    root-io-ruleMultiVersionSource-writeV2-fixture)

ROOTTEST_ADD_TEST(readV2First
                  MACRO readMultiVersion.C+
                  MACROARG true
                  DEPENDS read
                  FIXTURES_REQUIRED root-io-ruleMultiVersionSource-writeV1-fixture
                                    root-io-ruleMultiVersionSource-writeV2-fixture)
