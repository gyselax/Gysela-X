# SPDX-License-Identifier: MIT


find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestGyselaTokamak_RH
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/ctest_Gysela-Tokamak_RH.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:Gysela-Tokamak>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestGyselaTokamak_RH PROPERTY TIMEOUT 300)
set_property(TEST TestGyselaTokamak_RH PROPERTY COST 100)
