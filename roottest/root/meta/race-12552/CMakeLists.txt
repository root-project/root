if(NOT MSVC)
  ROOTTEST_GENERATE_REFLEX_DICTIONARY(libUser
                                      User.hpp
                                      SELECTION User.xml
                                      LIBNAME libUser
                                      NO_ROOTMAP)

  ROOTTEST_ADD_TEST(dlopenrace
                    MACRO exec_dlopenrace.C)
endif()

