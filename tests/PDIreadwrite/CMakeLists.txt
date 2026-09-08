# SPDX-License-Identifier: MIT

add_executable(test_pdi_readwriteRZ
    pdi_readwriteRZ.cpp
)

target_link_libraries(test_pdi_readwriteRZ
    PUBLIC
        DDC::pdi
        gyselalibxx::utils
        gyselax::geometry_tokamaxi
        gyselax::io_helpers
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


add_executable(pdi_debug_example pdi_debug.cpp)

target_link_libraries(pdi_debug_example
    PUBLIC
        DDC::pdi
        gyselalibxx::utils
        gyselalibxx::io
        gyselax::geometry_tokamaxi
        gyselax::initialisation_tokamaxi
        gyselax::io_helpers
)

add_test(
  NAME TestPdiDebug
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/pdi_debug.sh
            ${PROJECT_SOURCE_DIR}
            $<TARGET_FILE:pdi_debug_example>
            ${CMAKE_CURRENT_SOURCE_DIR}/pdi_debug.yaml
            ${CMAKE_CURRENT_SOURCE_DIR}/pdi_debug_gysconf.yaml
            ${CMAKE_CURRENT_SOURCE_DIR}/pdi_debug_input.yaml
            $<TARGET_FILE:Python3::Interpreter>
)
set_property(TEST TestPdiDebug PROPERTY TIMEOUT 200)
