# SPDX-License-Identifier: MIT

add_executable(test_tokamaxi_readwrite
    tokamaxi_readwrite.cpp
)

target_link_libraries(test_tokamaxi_readwrite
    PUBLIC
        GTest::gmock
        gslx::utils
        gyselax::geometry_tokamaxi
)

install(TARGETS test_tokamaxi_readwrite)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestTokamAxiReadWrite
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_tokamaxi_readwrite.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_tokamaxi_readwrite>"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestTokamAxiReadWrite PROPERTY TIMEOUT 200)
set_property(TEST TestTokamAxiReadWrite PROPERTY COST 100)

