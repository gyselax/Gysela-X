# SPDX-License-Identifier: MIT

add_library(krook_gyselax INTERFACE)
target_include_directories(krook_gyselax
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries(krook_gyselax INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
	gyselalibxx::utils
	gyselax::geometry_gyselax
)
add_library(gyselax::krook ALIAS krook_gyselax)
