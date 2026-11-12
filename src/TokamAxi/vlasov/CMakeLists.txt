# SPDX-License-Identifier: MIT

add_library("vlasov_tokamaxi" STATIC
    tor2dvpar_vlasovsolver_tokamaxi.cpp
)

target_include_directories("vlasov_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("vlasov_tokamaxi"
    PUBLIC
    DDC::core
    gyselalibxx::advection
    gyselalibxx::data_types
    gyselalibxx::coord_transformations
    gyselalibxx::speciesinfo
    gyselalibxx::timestepper
    gyselalibxx::utils
    gyselax::coord_transformations_gyselax
    gyselax::coord_transformations_tokamaxi
    gyselax::geometry_tokamaxi
    gyselax::operators_tokamaxi
    gyselax::timers_gyselax
    gyselax::vlasov_gyselax
)

add_library("gyselax::vlasov_tokamaxi" ALIAS "vlasov_tokamaxi")
