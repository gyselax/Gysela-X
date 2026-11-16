# SPDX-License-Identifier: MIT

add_library("operators_tokamaxi" INTERFACE)

target_include_directories("operators_tokamaxi"
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)

target_link_libraries("operators_tokamaxi" INTERFACE
    DDC::core

    gyselalibxx::data_types
    gyselalibxx::speciesinfo
    gyselalibxx::advection

    gyselax::gyrokinetic
    gyselax::krook
    gyselax::vlasov_gyselax

    gyselax::coord_transformations_tokamaxi
    gyselax::geometry_tokamaxi
)

add_library("gyselax::operators_tokamaxi" ALIAS "operators_tokamaxi")
