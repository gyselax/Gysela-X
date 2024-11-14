# SPDX-License-Identifier: MIT

include(GoogleTest)

add_executable(unit_tests_common
    main.cpp
    species_info.cpp
)
target_link_libraries(unit_tests_common
    PUBLIC
        GTest::gmock
        gslx::speciesinfo
)

gtest_discover_tests(unit_tests_common DISCOVERY_MODE PRE_TEST)

add_subdirectory(geometryTokamAxi)
