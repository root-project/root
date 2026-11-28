if(xrootd)
  ROOTTEST_GENERATE_DICTIONARY(libRoottestIoPrefetching
                               atlasFlushed/atlasFlushedProjectHeaders.h
                               LINKDEF atlasFlushed/atlasFlushedLinkDef.h
                               SOURCES atlasFlushed/atlasFlushedProjectSource.cxx
                               NO_CXXMODULE NO_ROOTMAP)
  ROOTTEST_ADD_TEST(run
                    MACRO runPrefetchReading.C+
                    OUTREF PrefetchReading.ref
                    LABELS longtest)
endif()