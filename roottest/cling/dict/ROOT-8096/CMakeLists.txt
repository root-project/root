# ROOT-8096: cling's forward declaration printer, which genreflex uses to write
# the dictionary's forward declarations, did not handle template argument packs
# like the one in Packing<float,int,Packing<int,double>>. The main point of this
# test is that genreflex succeeds on definitions.h. load.C then instantiates one
# of the selected classes, which loads the library through the rootmap.

# NO_ROOTMAP only disables the macro's default rootmap, which is named after the
# dictionary and points to lib<dictionary>_dictrflx rather than to LIBNAME. The
# OPTIONS ask genreflex for a rootmap that points to the library actually built.
ROOTTEST_GENERATE_REFLEX_DICTIONARY(dict definitions.h
                                    SELECTION selection.xml
                                    LIBNAME libROOT-8096
                                    NO_ROOTMAP
                                    OPTIONS --rootmap=libROOT-8096.rootmap --rootmap-lib=libROOT-8096${libsuffix})

ROOTTEST_ADD_TEST(load
                  MACRO load.C
                  OUTREF load.ref
                  FIXTURES_REQUIRED ${GENERATE_REFLEX_TEST}-fixture)
