if(broken_tests)
  ROOTTEST_GENERATE_DICTIONARY(normal
    TFileInfo.h
    LINKDEF LinkDef.h)

  ROOTTEST_GENERATE_DICTIONARY(old
    TFileInfo.h
    LINKDEF oldLinkDef.h)
  add_dependencies(old normal)
endif()