# SPDX-License-Identifier: MIT

add_library("time_integration_tokamak" STATIC
    pred_corr_tokamak.cpp
)

target_include_directories("time_integration_tokamak"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("time_integration_tokamak"
    PUBLIC
    DDC::core
    DDC::pdi
    gyselalibxx::mpi_parallelisation
    gyselalibxx::speciesinfo
    gyselalibxx::utils
    gyselax::collisions_tokamak
    gyselax::fluidmoments_gyselax
    gyselax::diagnostics_gyselax
    gyselax::gyrokinetic
    gyselax::poisson_tokamak
    gyselax::timers_gyselax
    gyselax::vlasov_tokamak
)

add_library("gyselax::time_integration_tokamak" ALIAS "time_integration_tokamak")

