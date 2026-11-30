ROOT_EXECUTABLE(recursivewarning recursivewarning.cxx LIBRARIES Core)

ROOTTEST_ADD_TEST(recursivewarning
                  EXEC ./recursivewarning
                  OUTREF test_recursivewarning.ref
                  COPY_TO_BUILDDIR fakelib.rootmap)

