# SPDX-License-Identifier: MIT

add_executable(test_spline_helpers
    main.cpp
    across_the_origin.cpp
)

target_link_libraries(test_spline_helpers
    PUBLIC
        GTest::gmock
        gyselalibxx::math_tools
        gyselalibxx::utils
        gyselax::spline_helpers
        DDC::core
)

gtest_discover_tests(test_spline_helpers
    DISCOVERY_MODE PRE_TEST
    DISCOVERY_TIMEOUT 1000
)

