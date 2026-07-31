# SPDX-License-Identifier: MIT

add_library(geometry_gyselax INTERFACE)
target_include_directories(geometry_gyselax
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries(geometry_gyselax INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
)
add_library(gyselax::geometry_gyselax ALIAS geometry_gyselax)

