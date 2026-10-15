# SPDX-License-Identifier: MIT

add_executable(Gysela-TokamAxi
    magnetconfig_tokamaxi.cpp
    mapping_tokamaxi.cpp
    mesh_tokamaxi.cpp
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
    gyselax::collisions_tokamaxi
    gyselax::coord_transformations_tokamaxi
    gyselax::fluidmoments_gyselax
    gyselax::geometry_tokamaxi
    gyselax::gyrokinetic
    gyselax::gyrokinetics_tokamaxi
    gyselax::poisson_tokamaxi
    gyselax::time_integration_tokamaxi
    gyselax::vlasov_tokamaxi
    gyselax::io_helpers
    gyselax::timers_gyselax

    PDI::PDI_C
    paraconf::paraconf
)

install(TARGETS Gysela-TokamAxi)

