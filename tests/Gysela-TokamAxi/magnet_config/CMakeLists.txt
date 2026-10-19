# SPDX-License-Identifier: MIT

add_executable(test_tokamaxi_magnetconfig
    tokamaxi_magnetconfig.cpp
)

target_link_libraries(test_tokamaxi_magnetconfig
    PUBLIC
        DDC::pdi
        gyselalibxx::utils
        gyselax::coord_transformations_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::io_helpers
        gyselax::magnetconfig_tokamaxi
)

install(TARGETS test_tokamaxi_magnetconfig)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestTokamAxiMagnetConfig
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_tokamaxi_magnetconfig.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_tokamaxi_magnetconfig>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestTokamAxiMagnetConfig PROPERTY TIMEOUT 200)
set_property(TEST TestTokamAxiMagnetConfig PROPERTY COST 100)

