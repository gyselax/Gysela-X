# SPDX-License-Identifier: MIT

add_executable(test_magnetconfig_tokamaxi
    test_magnetconfig_tokamaxi.cpp
)

target_link_libraries(test_magnetconfig_tokamaxi
    PUBLIC
        DDC::pdi
        gyselalibxx::utils
        gyselax::coord_transformations_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::io_helpers
        gyselax::magnetconfig_tokamaxi
)

install(TARGETS test_magnetconfig_tokamaxi)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestTokamAxiMagnetConfig
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_magnetconfig_tokamaxi.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_magnetconfig_tokamaxi>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestTokamAxiMagnetConfig PROPERTY TIMEOUT 200)
set_property(TEST TestTokamAxiMagnetConfig PROPERTY COST 100)

