# SPDX-License-Identifier: MIT

add_library("vlasov_stellarator" STATIC
    tor3Dvpar_vlasovsolver.cpp
)

target_include_directories("vlasov_stellarator"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("vlasov_stellarator"
    PUBLIC
    DDC::core
    gyselalibxx::advection
    gyselalibxx::data_types
    gyselalibxx::coord_transformations
    gyselalibxx::speciesinfo
    gyselalibxx::timestepper
    gyselalibxx::utils
    gyselax::coord_transformations_gyselax
    gyselax::coord_transformations_stellarator
    gyselax::geometry_stellarator
    gyselax::operators_stellarator
    gyselax::timers_gyselax
    gyselax::vlasov_gyselax
)

add_library("gyselax::vlasov_stellarator" ALIAS "vlasov_stellarator")
