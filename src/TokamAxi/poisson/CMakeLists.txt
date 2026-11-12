# SPDX-License-Identifier: MIT

add_library("poisson_tokamaxi" STATIC
    charge_density_tokamaxi.cpp
    fke_qnsolver_tokamaxi.cpp
    nullqnsolver_tokamaxi.cpp
)

target_include_directories("poisson_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("poisson_tokamaxi"
    PUBLIC
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::coord_transformations
    gyselalibxx::gyroaverage
    gyselalibxx::pde_solvers
    gyselalibxx::speciesinfo
    gyselalibxx::utils
    gyselax::geometry_tokamaxi
    gyselax::gyrokinetic
    gyselax::operators_tokamaxi
    gyselax::timers_gyselax
)

add_library("gyselax::poisson_tokamaxi" ALIAS "poisson_tokamaxi")
