# SPDX-License-Identifier: MIT

add_executable(test_spline_extrapolation
    main.cpp
    across_the_origin.cpp
)

target_link_libraries(test_spline_extrapolation
    PUBLIC
        GTest::gmock
        gslx::math_tools
        gslx::utils
        gyselax::spline_extrapolation
        DDC::core
)

gtest_discover_tests(test_spline_extrapolation
    DISCOVERY_MODE PRE_TEST
)

