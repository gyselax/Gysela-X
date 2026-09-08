# SPDX-License-Identifier: MIT

include(GoogleTest)

add_executable(unit_tests_geometryTokamAxi
    ../main.cpp
)
target_link_libraries(unit_tests_geometryTokamAxi
    PUBLIC
        GTest::gtest
        GTest::gmock
        gyselalibxx::utils
        gyselax::geometry_tokamaxi
	    gyselax::gyrokinetic
        gyselax::initialisation_tokamaxi
)

add_subdirectory(test_metrictensor)

gtest_discover_tests(unit_tests_geometryTokamAxi 
	DISCOVERY_MODE PRE_TEST
	DISCOVERY_TIMEOUT 1000
	)
