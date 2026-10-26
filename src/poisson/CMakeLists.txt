# SPDX-License-Identifier: MIT

add_library(poisson_gyselax INTERFACE)
target_include_directories(poisson_gyselax
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries(poisson_gyselax INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
	gyselalibxx::utils
	gyselax::geometry_gyselax
)
add_library(gyselax::poisson ALIAS poisson_gyselax)

