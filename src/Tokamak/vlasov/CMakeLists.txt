# SPDX-License-Identifier: MIT

add_library("vlasov_tokamak" STATIC
    tor2dtor3vpar_vlasovsolver_tokamak.cpp
)

target_include_directories("vlasov_tokamak"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("vlasov_tokamak"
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
    gyselax::geometry_tokamak
    gyselax::operators_tokamak
    gyselax::timers_gyselax
    gyselax::vlasov_gyselax
)

add_library("gyselax::vlasov_tokamak" ALIAS "vlasov_tokamak")
