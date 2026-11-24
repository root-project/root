ROOTTEST_ADD_TEST(write
                  MACRO writeMissingOffset.C
                  FIXTURES_SETUP root-io-emulatedMissingOffset-write-fixture)

ROOTTEST_ADD_TEST(read
                  MACRO readMissingOffset.C
                  FIXTURES_REQUIRED root-io-emulatedMissingOffset-write-fixture)
