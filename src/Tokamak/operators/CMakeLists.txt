# SPDX-License-Identifier: MIT

add_library("operators_tokamak" INTERFACE)

target_include_directories("operators_tokamak"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)

target_link_libraries("operators_tokamak" INTERFACE
    DDC::core
    gyselalibxx::advection
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
    gyselax::coord_transformations_tokamaxi
    gyselax::geometry_tokamak
    gyselax::gyrokinetic
    gyselax::vlasov_gyselax
)

add_library("gyselax::operators_tokamak" ALIAS "operators_tokamak")
