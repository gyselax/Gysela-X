# SPDX-License-Identifier: MIT

add_library("operators_stellarator" INTERFACE)

target_include_directories("operators_stellarator"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)

target_link_libraries("operators_stellarator" INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
    gyselax::coord_transformations_stellarator
    gyselax::geometry_stellarator
    gyselax::gyrokinetic
)

add_library("gyselax::operators_stellarator" ALIAS "operators_stellarator")
