# SPDX-License-Identifier: MIT

add_library("coord_transformations_gyselax" INTERFACE)

target_include_directories("coord_transformations_gyselax"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("coord_transformations_gyselax"
    INTERFACE
        DDC::core
        gyselalibxx::coord_transformations
        gyselalibxx::data_types
        gyselalibxx::math_tools
        gyselalibxx::utils
)

add_library("gyselax::coord_transformations_gyselax" ALIAS "coord_transformations_gyselax")

