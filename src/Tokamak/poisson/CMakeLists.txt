# SPDX-License-Identifier: MIT

add_library("poisson_tokamak" STATIC
    charge_density_tokamak.cpp
    fke_qnsolver_tokamak.cpp
    nullqnsolver_tokamak.cpp
)

target_include_directories("poisson_tokamak"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("poisson_tokamak"
    PUBLIC
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::coord_transformations
    gyselalibxx::gyroaverage
    gyselalibxx::pde_solvers
    gyselalibxx::speciesinfo
    gyselalibxx::utils
    gyselax::geometry_tokamak
    gyselax::gyrokinetic
    gyselax::operators_tokamak
    gyselax::timers_gyselax
)

add_library("gyselax::poisson_tokamak" ALIAS "poisson_tokamak")
