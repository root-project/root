# Issue #24552: the $clingAutoload$ annotations of the forward declarations must
# not depend on the order of the headers given to rootcling. data/DataA.hpp
# includes "DataB.hpp" relative to its own directory, which is also on the
# include path, so that spelling would be found while generating the dictionary.
foreach(order AB BA)
  if(order STREQUAL "AB")
    set(headers data/DataA.hpp data/DataB.hpp)
  else()
    set(headers data/DataB.hpp data/DataA.hpp)
  endif()
  ROOTTEST_ADD_TEST(rootcling${order}
                    COMMAND ${ROOT_rootcling_CMD} -f autoloadHeaderOrder${order}.cxx
                            -I${CMAKE_CURRENT_SOURCE_DIR}/data -I${CMAKE_CURRENT_SOURCE_DIR}
                            ${headers} ${CMAKE_CURRENT_SOURCE_DIR}/LinkDef.h
                    FIXTURES_SETUP root-meta-rootcling-autoloadHeaderOrder${order}-fixture)
endforeach()

ROOTTEST_ADD_TEST(check
                  MACRO checkAutoloadHeaderOrder.C
                  FIXTURES_REQUIRED root-meta-rootcling-autoloadHeaderOrderAB-fixture
                                    root-meta-rootcling-autoloadHeaderOrderBA-fixture)
