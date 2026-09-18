# SPDX-License-Identifier: MIT

add_library("coord_transformations_stellarator" INTERFACE)

target_include_directories("coord_transformations_stellarator"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("coord_transformations_stellarator"
    INTERFACE
        DDC::core
        gyselalibxx::coord_transformations
        gyselalibxx::data_types
        gyselalibxx::math_tools
        gyselalibxx::utils
        gyselax::coord_transformations_gyselax
        gyselax::geometry_stellarator
)

add_library("gyselax::coord_transformations_stellarator" ALIAS "coord_transformations_stellarator")


