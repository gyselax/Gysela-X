# SPDX-License-Identifier: MIT

add_executable(Gysela-Tokamak
    gysela_tokamak.cpp
)

target_link_libraries(Gysela-Tokamak PUBLIC
    DDC::core
    DDC::pdi
    gyselalibxx::advection
    gyselalibxx::collisions
    gyselalibxx::coord_transformations
    gyselalibxx::gyroaverage
    gyselalibxx::interpolation
    gyselalibxx::io
    gyselalibxx::mpi_parallelisation
    gyselalibxx::paraconfpp
    gyselalibxx::pde_solvers
    gyselalibxx::quadrature
    gyselalibxx::speciesinfo
    gyselalibxx::timestepper
    gyselalibxx::utils
    gyselax::fluidmoments_gyselax
    gyselax::gyrokinetic
    gyselax::io_helpers
    gyselax::timers_gyselax
    gyselax::collisions_tokamak
    #gyselax::coord_transformations_tokamak
    gyselax::diagnostics_gyselax
    gyselax::geometry_tokamak
    #gyselax::gyrokinetics_tokamak
    #gyselax::math_tools_tokamak
    gyselax::magnetconfig_tokamaxi
    gyselax::magnetconfig_tokamak
    gyselax::poisson
    gyselax::poisson_tokamak
    gyselax::time_integration_tokamak
    gyselax::vlasov_tokamak

    PDI::PDI_C
    paraconf::paraconf
)

install(TARGETS Gysela-Tokamak)

