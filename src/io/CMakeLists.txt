# SPDX-License-Identifier: MIT

add_library(gyselax_io_helpers io_helpers.cpp)

target_include_directories(gyselax_io_helpers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(gyselax_io_helpers
    PUBLIC
        DDC::core
        DDC::pdi
        gslx::mpi_parallelisation
        gslx::utils
        gyselax::geometry_tokamaxi

        PDI::PDI_C
)

add_library(gyselax::io_helpers ALIAS gyselax_io_helpers)
