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
    gyselalibxx::mpi_parallelisation
    gyselalibxx::speciesinfo
    gyselalibxx::utils
    gyselax::geometry_collisions_tokamaxi
    gyselax::buffer_regions_tokamaxi
    gyselax::fluidmoments_gyselax
    gyselax::diagnostics_gyselax
    gyselax::gyrokinetic
    gyselax::poisson_tokamaxi
    gyselax::timers_gyselax
    gyselax::vlasov_tokamaxi
)

add_library("gyselax::time_integration_tokamaxi" ALIAS "time_integration_tokamaxi")

