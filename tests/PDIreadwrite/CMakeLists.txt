# SPDX-License-Identifier: MIT

add_executable(test_pdi_readwriteRZ
    pdi_readwriteRZ.cpp
)

target_link_libraries(test_pdi_readwriteRZ
    PUBLIC
        gslx::utils
        gyselax::geometry_tokamaxi
)

install(TARGETS test_pdi_readwriteRZ)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestPdiReadWrite
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_pdi_readwriteRZ.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_pdi_readwriteRZ>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestPdiReadWrite PROPERTY TIMEOUT 200)
set_property(TEST TestPdiReadWrite PROPERTY COST 100)

