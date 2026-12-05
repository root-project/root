ROOTTEST_GENERATE_DICTIONARY(libMapPairName
                             MapPairName.h
                             LINKDEF MapPairNameLinkDef.h
                             NO_ROOTMAP NO_CXXMODULE)

ROOTTEST_ADD_TEST(mapPairName
                  MACRO mapPairName.C)
