# SPDX-License-Identifier: MIT

add_executable(test_tokamaxi_metrictensor
    tokamaxi_metrictensor.cpp
)

target_link_libraries(test_tokamaxi_metrictensor
    PUBLIC
        DDC::pdi
        gyselalibxx::utils
        gyselax::coord_transformations_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::io_helpers
)

install(TARGETS test_tokamaxi_metrictensor)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestTokamAxiMetricTensor
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_tokamaxi_metrictensor.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_tokamaxi_metrictensor>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestTokamAxiMetricTensor PROPERTY TIMEOUT 200)
set_property(TEST TestTokamAxiMetricTensor PROPERTY COST 100)

