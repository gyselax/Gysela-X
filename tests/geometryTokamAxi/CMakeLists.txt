# SPDX-License-Identifier: MIT

include(GoogleTest)

add_executable(unit_tests_geometryTokamAxi
    test_tokamaxi_fluidmoments.cpp
    ../main.cpp
)
target_link_libraries(unit_tests_geometryTokamAxi
    PUBLIC
        GTest::gtest
        GTest::gmock
        gslx::quadrature
        gslx::utils
        gyselax::bstar_tokamaxi
        gyselax::fluidmoments_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::initialisation_tokamaxi
)

add_subdirectory(test_readwrite)
add_subdirectory(test_metrictensor)

gtest_discover_tests(unit_tests_geometryTokamAxi DISCOVERY_MODE PRE_TEST)
