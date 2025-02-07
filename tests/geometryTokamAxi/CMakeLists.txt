# SPDX-License-Identifier: MIT

include(GoogleTest)

add_subdirectory(test_readwrite)

add_executable(unit_tests_geometryTokamAxi
    test_tokamaxi_fluidmoments.cpp
    test_tokamaxi_readwrite.cpp
    ../main.cpp
)
target_link_libraries(unit_tests_geometryTokamAxi
    PUBLIC
        GTest::gtest
        GTest::gmock
        gslx::quadrature
        gslx::utils
        gyselax::fluidmoments_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::initialization_tokamaxi
)

gtest_discover_tests(unit_tests_geometryTokamAxi DISCOVERY_MODE PRE_TEST)
