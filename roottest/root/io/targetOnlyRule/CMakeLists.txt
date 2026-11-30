ROOTTEST_ADD_TEST(write
                  MACRO writeTargetOnlyRule.C+
                  FIXTURES_SETUP root-io-targetOnlyRule-write-fixture)

ROOTTEST_ADD_TEST(read
                  MACRO readTargetOnlyRule.C+
                  FIXTURES_REQUIRED root-io-targetOnlyRule-write-fixture)
