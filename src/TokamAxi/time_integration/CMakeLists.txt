# SPDX-License-Identifier: MIT

add_library("time_integration_tokamaxi" STATIC
    pred_corr.cpp
)

target_include_directories("time_integration_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("time_integration_tokamaxi"
    PUBLIC
        DDC::core
        DDC::pdi
        gslx::mpi_parallelisation
        gslx::speciesinfo
        gslx::utils
        gyselax::collisions_tokamaxi
        gyselax::fluidmoments_gyselax
        gyselax::diagnostics_gyselax
        gyselax::gyrokinetic_tokamaxi
        gyselax::poisson_tokamaxi
        gyselax::vlasov_tokamaxi
)

add_library("gyselax::time_integration_tokamaxi" ALIAS "time_integration_tokamaxi")

