
ROOTTEST_ADD_TEST(ArrayCompress
                  MACRO runArrayCompress.C
                  OUTREF ArrayCompress.ref)

ROOTTEST_ADD_TEST(PolyMarker
                  MACRO runPolyMarker.C
                  OUTREF PolyMarker.ref)

ROOTTEST_GENERATE_DICTIONARY(libJsonTestClasses
                  test_classes.h
                  LINKDEF LinkDef.h
                  NO_ROOTMAP NO_CXXMODULE)

ROOTTEST_ADD_TEST(BasicTypes
                  MACRO runBasicTypes.C
                  OUTREF BasicTypes.ref)

ROOTTEST_ADD_TEST(Objects
                  MACRO runObjects.C
                  OUTREF Objects.ref)

ROOTTEST_ADD_TEST(RootClasses
                  MACRO runRootClasses.C
                  OUTREF RootClasses.ref)

ROOTTEST_ADD_TEST(STL
                  MACRO runSTL.C
                  OUTREF STL.ref)

ROOTTEST_ADD_TEST(STL0
                  MACRO runSTL0.C
                  OUTREF STL0.ref)

ROOTTEST_ADD_TEST(STL1
                  MACRO runSTL1.C
                  OUTREF STL1.ref)

ROOTTEST_ADD_TEST(StreamerLoop
                  MACRO runStreamerLoop.C
                  OUTREF StreamerLoop.ref)

ROOTTEST_ADD_TEST(Map
                  MACRO runMap.C
                  OUTREF Map.ref)

ROOTTEST_ADD_TEST(String
                  MACRO runString.C
                  OUTREF String.ref)
