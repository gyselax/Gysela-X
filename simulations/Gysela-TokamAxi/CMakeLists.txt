# SPDX-License-Identifier: MIT

add_executable(Gysela-TokamAxi
    mapping_tokamaxi.cpp
    gysela_tokamaxi.cpp
)

target_link_libraries(Gysela-TokamAxi PUBLIC
    DDC::core
    DDC::pdi
    gslx::advection
    gslx::collisions
    gslx::coord_transformations
    gslx::interpolation
    gslx::io
    gslx::mpi_parallelisation
    gslx::paraconfpp
    gslx::pde_solvers
    gslx::quadrature
    gslx::speciesinfo
    gslx::timestepper
    gslx::utils
    gyselax::collisions_tokamaxi
    gyselax::coord_transformations_tokamaxi
    gyselax::fluidmoments_gyselax
    gyselax::geometry_tokamaxi
    gyselax::gyrokinetic_tokamaxi
    gyselax::math_tools_tokamaxi
    gyselax::poisson_tokamaxi
    gyselax::time_integration_tokamaxi
    gyselax::vlasov_tokamaxi
    gyselax::io_helpers
    gyselax::timers_gyselax

    PDI::PDI_C
    paraconf::paraconf
)

install(TARGETS Gysela-TokamAxi)

