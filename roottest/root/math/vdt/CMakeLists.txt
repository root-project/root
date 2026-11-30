if (vdt AND NOT ROOT_CLASSIC_BUILD AND NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")

  set (testname stressVdt)
  set(additional_compile_flags "-O3")

  ROOT_EXECUTABLE(${testname}
                  ${testname}.cxx
                  ADDITIONAL_COMPILE_FLAGS ${additional_compile_flags}
                  LIBRARIES Core Hist Gpad MathCore VDT::VDT)

  ROOTTEST_ADD_TEST(${testname}
                    EXEC ./${testname}
                    FAILREGEX "too inaccurate"
                    LABELS longtest)
endif()
