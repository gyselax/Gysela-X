# SPDX-License-Identifier: MIT

add_executable(Gysela-TokamAxi
    gysela_tokamaxi.cpp
)

target_link_libraries(Gysela-TokamAxi PUBLIC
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
    gyselax::geometry_collisions_tokamaxi
    gyselax::coord_transformations_tokamaxi
    gyselax::fluidmoments_gyselax
    gyselax::geometry_tokamaxi
    gyselax::gyrokinetic
    gyselax::gyrokinetics_tokamaxi
    gyselax::math_tools_tokamaxi
    gyselax::magnetconfig_tokamaxi
    gyselax::poisson_tokamaxi
    gyselax::time_integration_tokamaxi
    gyselax::vlasov_tokamaxi
    gyselax::io_helpers
    gyselax::timers_gyselax
    gyselax::buffer_regions_tokamaxi
    PDI::PDI_C
    paraconf::paraconf
)

install(TARGETS Gysela-TokamAxi)

