# SPDX-License-Identifier: MIT

add_executable(test_pdi_readwriteRZ
    pdi_readwriteRZ.cpp
)

target_link_libraries(test_pdi_readwriteRZ
    PUBLIC
        GTest::gmock
        gslx::utils
        gyselax::geometry_tokamaxi
)

install(TARGETS test_pdi_readwriteRZ)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_test(NAME TestPdiReadWriteNetcdf
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_pdi_readwriteRZ.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_pdi_readwriteRZ>"
	"${CMAKE_CURRENT_SOURCE_DIR}/pdi_readwriteRZ_netcdf.yml"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestPdiReadWriteNetcdf PROPERTY TIMEOUT 200)

add_test(NAME TestPdiReadWriteHdf5
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_pdi_readwriteRZ.sh"
        "${PROJECT_SOURCE_DIR}"
        "$<TARGET_FILE:test_pdi_readwriteRZ>"
	"${CMAKE_CURRENT_SOURCE_DIR}/pdi_readwriteRZ_hdf5.yml"
        "$<TARGET_FILE:Python3::Interpreter>")
set_property(TEST TestPdiReadWriteHdf5 PROPERTY TIMEOUT 200)
